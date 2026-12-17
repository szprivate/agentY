"""
agentY – Two-agent pipeline: Query Templates → Assemble Workflow.

The pipeline exposes a single callable that accepts a raw user request,
runs it through the Query Templates to produce a brainbriefing JSON, then
hands that JSON to the Assemble Workflow for workflow assembly, execution, and QA.

Usage
-----
>>> from src.pipeline import create_pipeline
>>> pipeline = create_pipeline()
>>> response = pipeline("Generate a cinematic wide-shot of Tokyo at night.")
"""

from __future__ import annotations

import asyncio
from agenty_core.dashscope_endpoints import DEFAULT_BASE_URL as _DASHSCOPE_DEFAULT_URL  # noqa: E402
import contextlib
import dataclasses
import json
import os
import re
import shutil
import textwrap
from pathlib import Path
from typing import Any, List, Optional

from pydantic import BaseModel, Field, ValidationError
from strands import Agent
from strands.types.exceptions import MaxTokensReachedException

from src.agent import create_fix_workflow_assembly_agent, create_generate_new_workflow_agent, create_info_agent, create_orchestrator_agent, create_planner_agent, create_query_templates_agent, create_search_web_agent, create_vision_agent, create_video_agent, video_parallelism, vision_parallelism, _settings
from src.tools.image_handling import set_vision_agent as _set_vision_agent, vision_agents as _vision_agents
from src.utils.turn_checkin import interleave_checkins as _interleave_checkins
from src.tools.video_handling import set_video_agent as _set_video_agent, video_agents as _video_agents
from src.tools.annotate import set_output_sink as _set_output_sink
from agenty_core.tools.image_io import set_output_sink as _set_download_sink
from src.utils.chat_summary import summarize_conversation, log_agent_messages, log_agent_exchange, set_log_thread
from src.utils.comfyui_interrupt_hook import INTERRUPT_NAME
from agenty_core.utils.comfyui_progress import stream_comfyui_job as _stream_comfyui_job
from agenty_core.utils.progress_signal import push as _push_progress
from src.utils.progress_lines import (as_chunk as _line_chunk,
                                      drain_chunks as _drain_progress)
from src.utils.tool_activity import drain as _drain_tools, clear as _clear_tools
from src.utils.canvas_patch import drain as _drain_canvas_patch, clear as _clear_canvas_patch
from src.utils.costs import compute_cost_from_usage
from src.utils.media_loaders import takes_absolute_path
from src.utils.models import AgentSession, ChatSummary, GeneratedImage, MessageIntent, TriageResult
from src.utils.workflow_signal import (
    clear_and_get as _get_workflow_signal,
    peek as _peek_workflow_signal,
)
from src.executor import (
    execute_workflow as _execute_workflow,
    execute_workflows_batch as _execute_workflows_batch,
    clear_exec_errors as _clear_exec_errors,
    get_and_clear_exec_errors as _get_exec_errors,
)
from src.utils.memory import MEMORY_NAMESPACE, format_memories, memory_add, memory_search
from src.tools.memory_tools import set_session_id as _set_memory_session_id
from src.tools.comfyui import clear_tool_caches as _clear_tool_caches
# Deterministic download+rerun: resolve a named missing model on HF and fetch it
# into ComfyUI's extra model path, then retry the query_templates.
from agenty_core.tools.huggingface import find_hf_file as _find_hf_file
# The whole download: nobody here to answer while it runs (see download_hf_model).
from agenty_core.tools.huggingface import download_to_completion as _download_hf_model
from src.utils.learnings import count_tool_calls, maybe_run_learnings
from src.utils.debug_log import trace as _trace


# ---------------------------------------------------------------------------
# Orchestrator prompt partials — guidance for contexts that only occur on SOME
# turns (canvas hooks, input images, selected nodes) lives in separate .md files
# under config/system_prompts/orchestrator/ and is attached ONLY when that context
# is present, instead of bloating the always-sent system prompt. Loaded from disk
# (never hardcoded here) and cached after first read.
#
# Attached to the PROMPT of such a turn, not to the user's message: a message
# stays in the history, so guidance in it was sent again with every later call
# and once more per turn that was kept - 45,000 characters of the same text per
# message on a canvas with hooks, which is most of what a long conversation
# weighed. In the prompt it is there once, ahead of everything that changes,
# where a provider's prompt cache holds it.
#
# Not for a LOCAL orchestrator: measured on qwen3.8:27b, a case that needs the
# canvas guidance (the benchmark's CX01) passed 5 of 8 runs with it beside the
# canvas in the message and 0 of 3 with it in the prompt. A small model follows
# what stands next to the thing it is about. So for Ollama the turn's guidance
# stays in the message, exactly as it was - and is taken out of the EARLIER
# turns' messages when the next one starts (_drop_old_guides), which is where
# the weight was.
# ---------------------------------------------------------------------------
_ORCH_PARTIALS_DIR = Path(__file__).parent.parent / "config" / "system_prompts" / "orchestrator"
# In this order, whichever of them a turn has: the same turns get the same text.
_TURN_GUIDES = ("canvas_hooks", "review_halt", "canvas_nodes", "input_images", "project_memory",
                "prompt_loop", "plan_approval", "autonomy", "model_routing",
                "output_checks_off", "recreate_shots")
_TURN_GUIDES_HEAD = "\n\n# For this kind of turn\n\n"

# How many of a conversation's outputs each turn lists in full (the newest).
_GALLERY_LISTED = 12

# How many nodes one delete_canvas_nodes call may remove. Not a safety boundary —
# the user can undo — but a misread "clean up the graph" should cost a sentence
# rather than a workflow, and clearing the whole thing is one gesture they can
# make themselves.
_MAX_CANVAS_DELETE = 25

# Pinned at the top of every turn of a conversation that works in the user's open
# graph. Said each turn, not once: the first time is turns ago by the time the
# user says "now add an upscaler", and the default - build a workflow, open it in
# a tab - is what the rest of the prompt teaches.
_OPEN_GRAPH_NOTE = (
    "[OPEN GRAPH MODE] This conversation works IN the user's open graph. Keep working there for the rest of the conversation: anything new you build goes in with insert_workflow_into_canvas(workflow_path) (never a workflow in a tab of its own), and changes to what is on the canvas are made on the canvas, never by rebuilding. run_workflow_now(workflow_path) on a workflow you inserted runs it as it is on the canvas at that moment, so: change the value on the canvas, then run again. Tools - set_canvas_node_params (values), edit_canvas_graph (add nodes, wire, unwire), set_canvas_node_mode (bypass / mute / re-enable), delete_canvas_nodes (remove). You see and may edit the whole graph without a selection while this is on. What you insert is already on the canvas: never offer to graph, load or show it. To run what is on the canvas as it is, call run_canvas() - do not look for, read or rebuild a workflow file first. Leave this mode only when the user asks for separate workflows or tabs again: thencall work_in_open_graph(on=false)."
)

# Rides back on a workflow that no template covered. A from-scratch build is made
# from the recipe database, and that knows only the workflows already in the
# library - for a model or technique newer than the library it produces a graph
# that validates and is still not how the thing is meant to be wired. The agent
# has the web tools to find out and used them only when it thought of it; said in
# the prompt alone it is one more paragraph. So the build result says it, at the
# moment it matters.
_FROM_SCRATCH_NOTE = (
    "No template covers this request: the graph was built from the recipe database alone, which "
    "only knows the workflows already in the library. Unless you already read a reference for this "
    "workflow in this turn, look it up BEFORE you signal: web_search for the model's or node pack's "
    "own example workflow, then read_web_page on what you find (a GitHub file link returns the "
    "workflow JSON itself; a model card names the files and the settings). Compare it with `built` "
    "and correct what differs with update_workflow - missing nodes, wiring, model files, sampler "
    "settings. If the search finds nothing usable, signal the workflow as it is and tell the user it "
    "was built from the recipe alone, with no reference to check it against."
)


_RATIO_IN_TEXT = re.compile(r"(?<![\d.:])(\d{1,2}(?:\.\d{1,2})?)\s*[:x×]\s*(\d{1,2})(?![\d:])")


def _before_of(raw: dict):
    """The collector's pre-halt content out of a stored halt record, None if absent."""
    v = raw.get("collector_before")
    return tuple(str(p) for p in v) if isinstance(v, (list, tuple)) else None


def _ratio_named_in(text: str) -> str:
    """The aspect ratio a request states, as one of the known labels ("16:9"),
    or "". A clock time or a pixel size is not a ratio: only a label the QA
    table knows counts, and two different ones in one request count as none."""
    try:
        from src.utils.qa_checks import RATIOS  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return ""
    found = []
    for a, b in _RATIO_IN_TEXT.findall(str(text or "")):
        label = f"{a}:{b}"
        if label in RATIOS and label not in found:
            found.append(label)
    return found[0] if len(found) == 1 else ""


_MISSING_MODEL_RE = re.compile(r"model '(?P<file>[^']+)' is not installed")


def _only_missing_models(problems) -> list:
    """The model files named when EVERY problem is a missing model, else ``[]``."""
    files: list = []
    for p in problems or []:
        m = _MISSING_MODEL_RE.search(str(p))
        if not m:
            return []
        if m.group("file") not in files:
            files.append(m.group("file"))
    return files


_WAITING_RE = re.compile(r"^Node (?P<nid>\S+) \((?P<cls>[^)]+)\) (?P<what>.+?) is not in ComfyUI's input folder")


def _inputs_waiting(res) -> list | None:
    """The loaders still naming a file ComfyUI's input folder does not have, from
    ``apply_brainbriefing``'s warnings: ``[{"node_id", "class_type", "file"}]``."""
    if not isinstance(res, dict):
        return None
    out = []
    for w in res.get("warnings") or []:
        m = _WAITING_RE.match(str(w))
        if m:
            out.append({"node_id": m.group("nid"), "class_type": m.group("cls"), "file": m.group("what")})
    return out


def _only_file_errors(server_errors, waiting, missing) -> bool:
    """Is every ComfyUI validation error about a file that is not there yet - an
    input the user has not given (a loader in *waiting*) or a missing model?"""
    if not server_errors:
        return True
    if not isinstance(server_errors, dict):
        return False
    node_errors = server_errors.get("node_errors") or {}
    if not isinstance(node_errors, dict) or not node_errors:
        return False                      # a top-level error with nothing per node: a real one
    waiting_ids = {str(w.get("node_id")) for w in waiting or []}
    for nid, entry in node_errors.items():
        errs = (entry or {}).get("errors") if isinstance(entry, dict) else None
        if not errs:
            return False
        for e in errs:
            if not isinstance(e, dict) or e.get("type") != "value_not_in_list":
                return False
            text = f"{e.get('details', '')} {e.get('message', '')}"
            if str(nid) not in waiting_ids and not any(m and m in text for m in missing or []):
                return False
    return True


_UNKNOWN_CLASS_RE = re.compile(r"unknown class_type '(?P<cls>[^']+)'")
_NOT_FOUND_RE = re.compile(r"Node '(?P<cls>[^']+)' not found")


def _absent_parts(res, workflow_path) -> dict | None:
    """``{"models", "nodes", "inputs"}`` when everything wrong with an assembled
    template is something not here yet - missing model files, node classes no
    installed pack provides, loaders waiting for the user's file - else ``None``."""
    if not isinstance(res, dict):
        return None
    models, nodes = [], []
    for p in res.get("problems") or []:
        m = _MISSING_MODEL_RE.search(str(p)) or None
        if m:
            models.append(m.group("file"))
            continue
        m = _UNKNOWN_CLASS_RE.search(str(p))
        if m:
            nodes.append(m.group("cls"))
            continue
        return None
    waiting = _inputs_waiting(res) or []
    server = res.get("server_errors") or {}
    if server:
        top = server.get("error") if isinstance(server, dict) else None
        if isinstance(top, dict) and top.get("type") == "missing_node_type":
            m = _NOT_FOUND_RE.search(str(top.get("message") or ""))
            if m:
                nodes.append(m.group("cls"))
            nodes.extend(_classes_not_installed(workflow_path))
            if not nodes:
                return None
        elif not _only_file_errors(server, waiting, models):
            return None
    if not (models or nodes or waiting):
        return None
    return {"models": list(dict.fromkeys(models)), "nodes": list(dict.fromkeys(nodes)), "inputs": waiting}


def _classes_not_installed(workflow_path) -> list:
    """The node classes in the workflow file ComfyUI does not know (best effort)."""
    try:
        wf = json.loads(Path(workflow_path).read_text(encoding="utf-8"))
        graph = wf.get("prompt") if isinstance(wf.get("prompt"), dict) else wf
        from agenty_core.tools.comfyui import _get_object_info
        info = _get_object_info() or {}
    except Exception:  # noqa: BLE001
        return []
    if not info:
        return []
    return sorted({str(n.get("class_type")) for n in (graph or {}).values()
                   if isinstance(n, dict) and n.get("class_type") and n["class_type"] not in info})


def _absent_result(tname: str, path: str, absent: dict) -> dict:
    """What prepare_workflow answers for a template that waits for parts."""
    models, nodes, inputs = absent["models"], absent["nodes"], absent["inputs"]
    bits = [f"{len(nodes)} node type(s) from a pack that is not installed" if nodes else "",
            f"{len(models)} model file(s) not installed" if models else "",
            f"{len(inputs)} loader(s) waiting for the user's file" if inputs else ""]
    _push_progress(f"📄 Template '{tname}' loaded — " + "; ".join(b for b in bits if b) + ".")
    status = "missing_nodes" if nodes else "missing_models" if models else "needs_inputs"
    steps = ["Open it on the canvas with open_workflow_in_canvas(workflow_path) (the user asked for this "
             "workflow, so this holds even with auto-graphing off)"]
    if nodes or models:
        steps.append(
            "tell the user what is missing - the node pack (find_custom_node_for names it) and each model "
            "file with its size (hf_file) - and ASK before installing a pack or downloading: an install "
            "needs a ComfyUI restart and models are often many GB. When the user said not to run it, or "
            "gave no input, that is the whole answer for this turn. Install / download only once they say "
            "so, and only with install_custom_node / download_hf_model - never git clone or pip in run_script")
    if inputs:
        steps.append("say which loader in `inputs_needed` takes their file (they still hold the template's "
                     "sample); do not search for one")
    if not (nodes or models or inputs):
        steps.append("then signal_workflow_ready(workflow_path)")
    return {
        "status": status, "workflow_path": path, "template": tname,
        "missing_nodes": nodes, "missing_models": models, "inputs_needed": inputs,
        "guidance": ("The template fits and is loaded (prompt, outputs and the inputs that were given are "
                     "set). " + "; ".join(steps) + ". Do NOT run the repair or call prepare_workflow again, "
                     "swap in another model, or rebuild the graph."),
    }


def _mark_from_scratch(result, briefing) -> None:
    """Flag a READY result whose graph was built without a template."""
    if not isinstance(result, dict) or result.get("status") != "ready":
        return
    name = str(getattr(getattr(briefing, "template", None), "name", "") or "").strip().lower()
    if name in ("", "build_new", "none"):
        result["from_scratch"] = True
        result["verify"] = _FROM_SCRATCH_NOTE


def _slot_is_dead(slot: list) -> bool:
    """Whether a researcher lease slot belongs to a task that can no longer free it."""
    task = slot[1] if len(slot) > 1 else None
    if task is None:
        return False
    try:
        return task.done() or task.get_loop().is_closed()
    except Exception:  # noqa: BLE001
        return False


def _reap_dead_slots(busy: list) -> bool:
    """Drop lease slots whose owner is gone, releasing their agent's lock.

    Returns whether anything was freed. The agent a dead slot held may still be
    marked as invoking (its stream was never closed either), so its lock is
    released too — otherwise the freed slot would only move the hang to
    "Agent is already processing a request".
    """
    dead = [s for s in busy if _slot_is_dead(s)]
    if not dead:
        return False
    busy[:] = [s for s in busy if s not in dead]
    for s in dead:
        release_stale_invocation_lock(s[0], "researcher slot of a finished turn")
    print(f"pipeline: freed {len(dead)} researcher slot(s) left by turns that ended mid-lease.")
    return True


def release_stale_invocation_lock(agent, why: str) -> bool:
    """Release a Strands agent's invocation lock that nothing is using.

    The lock is released in its stream's finally; a stream abandoned without
    being closed keeps it, and every later call on that agent is refused. Only
    call this when no invocation of *agent* can be running (no turn in flight,
    or its owner is known to be over).
    """
    lock = getattr(agent, "_invocation_lock", None)
    try:
        if lock is not None and lock.locked():
            lock.release()
            print(f"pipeline: released a stale invocation lock ({why}).")
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _stage_name(hook: dict | None, declared: str = "") -> str:
    """What the viewer files a stage's pictures under: the user's own name for the
    hook ("Characters"), else the role they wrote in its prompt, else nothing -
    a stage called "agentY hook" would only be noise over its thumbnails."""
    if not hook:
        return ""
    try:
        from src.utils.canvas_hooks import hook_title
        return hook_title(hook) or " ".join(str(declared or "").split())[:40]
    except Exception:  # noqa: BLE001
        return ""


class _CanvasSchemas:
    """``/object_info`` as canvas_edit reads it (``.get(class)``), one class at a
    time through preflight's per-class cache — the whole database is seconds to
    fetch, and an edit only touches a handful of classes."""

    def get(self, cls, default=None):
        try:
            from src.utils.preflight import _schema
            return _schema(str(cls or "")) or default
        except Exception:  # noqa: BLE001
            return default

# How many files one send_to_slack call may upload. A DM is where someone reads
# one thing on a phone, not a folder to sync into: past a handful the useful file
# is the one they have to scroll past ten others to find.
_MAX_SLACK_FILES = 10

_orch_partial_cache: dict[str, str] = {}


# A per-turn block that says what was on screen / picked (viewer_state.md,
# history_selection.md): its first line opens "[VIEWER" or "[HISTORY SELECTION",
# and it runs to the blank line the pin puts after every block.
_TURN_BLOCK_RE = re.compile(r"(?m)^\[(VIEWER|HISTORY SELECTION)\b.*(?:\n(?!\n).*)*(?:\n\n|\n?\Z)")


def _orch_partial(name: str) -> str:
    """Return the orchestrator guidance partial ``<name>.md`` (cached), or '' if it
    is missing/unreadable — a missing partial degrades to no guidance, never a crash."""
    if name not in _orch_partial_cache:
        try:
            _orch_partial_cache[name] = (_ORCH_PARTIALS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()
        except Exception:  # noqa: BLE001
            _orch_partial_cache[name] = ""
    return _orch_partial_cache[name]


# How many times one turn goes back to read messages that arrived after its last
# tool call. Bounded so a stream of messages cannot hold a turn open forever;
# anything past it goes back to the panel's queue as the next message.
_MAX_LATE_REDRIVES = 5
# How many times one turn is re-driven after the model was cut off (output limit /
# window overflow) before the error is shown to the user.
_MAX_CUT_OFF_REDRIVES = 3


def _self_checks_off(user_text: str, session) -> bool:
    """Start the turn's self-check guard; True when output checks are switched off.

    The guard (src/utils/self_check_guard.py) reads this turn's message and the
    outputs it produces from the turn's scope; the answer decides whether the
    ``output_checks_off`` guide goes into the prompt.
    """
    try:
        from src.utils import self_check_guard as _scg
        _scg.begin_turn(user_text, lambda: list(getattr(session, "current_output_paths", None) or []))
        return not _scg.checks_on()
    except Exception:  # noqa: BLE001 - guidance, never a reason to lose a turn
        return False


def _interject_pending() -> bool:
    """Has the user said something the running turn has not read yet?"""
    from src.utils import interject_bus
    return interject_bus.pending_count() > 0


# ---------------------------------------------------------------------------
# Brainbriefing schema (Pydantic) — mirrors config/brainbrief_example.json
# ---------------------------------------------------------------------------

class BriefInputImage(BaseModel):
    """Lightweight reference to an input image (filename only)."""
    filename: str = Field(description="Filename of the asset")


class InputImage(BaseModel):
    """A single input image/video asset with full ComfyUI node binding."""
    node_id: str = Field(description="Node ID in the workflow JSON (from io.inputs[].nodeId)")
    filename: str = Field(description="Filename of the asset")
    role: str = Field(description="Role: master_image | reference_image | mask | depth_map | control_image")
    node: str = Field(description="ComfyUI loader node class name")
    slot: str = Field(description="Input slot name on the node")
    path: str = Field(description="Full path to the asset on disk")


class Task(BaseModel):
    """High-level description of what is being generated."""
    type: str = Field(description="Task type: image edit | image generation | video flf | video i2v | video v2v | audio")
    description: str = Field(description="One sentence summary of the task")


class BriefTemplate(BaseModel):
    """Selected ComfyUI workflow template."""
    name: Optional[str] = Field(default=None, description="Template name, or null if not resolved")


class BriefPrompt(BaseModel):
    """Generation prompts."""
    positive: str = Field(description="Positive generation prompt")
    negative: Optional[str] = Field(default=None, description="Negative prompt, or null")


class OutputNode(BaseModel):
    """A single output node in the ComfyUI workflow that saves generated assets."""
    node_id: str = Field(description="Node ID in the workflow JSON")
    node: str = Field(description="ComfyUI output node class name (e.g. SaveImage, VHS_VideoCombine)")
    output_path: str = Field(description="Full directory path where the node will save its output")


class PromptNode(BaseModel):
    """A prompt-text injection target, traced deterministically from the template graph.

    Crucially carries the node's **real** input slot name so the prompt lands in
    the correct field — ``text`` for CLIPTextEncode-style nodes but ``prompt`` for
    API / partner nodes (OpenAIGPTImageNodeV2, Gemini*, Ideogram*, …). This is the
    one piece of slot knowledge the scaffold resolves; it MUST survive to
    ``apply_brainbriefing`` (its exact-slot path) or every downstream consumer
    falls back to guessing ``text`` and mis-binds API-node prompts.
    """
    node_id: str = Field(description="Node ID in the workflow JSON")
    role: str = Field(description="'positive' or 'negative'")
    slot: str = Field(description="Real input slot for the prompt text (e.g. 'text' for CLIPTextEncode, 'prompt' for API/partner nodes)")
    node: str = Field(default="", description="ComfyUI node class name (informational)")
    max_chars: int | None = Field(default=None, description="Hard character cap this model enforces on this input (e.g. 2500 for Kling 3.0 Omni). When set, the prompt written for this node MUST fit inside it — the model refuses the call otherwise, and no repair can shorten a prompt without deciding what it was for.")


class BrainBriefing(BaseModel):
    """Structured handoff document from the Query Templates to the Assemble Workflow."""
    status: str = Field(description="'ready' or 'blocked'")
    blockers: List[str] = Field(default_factory=list, description="List of blocker descriptions")
    task: Task
    template: BriefTemplate
    input_images: List[BriefInputImage] = Field(default_factory=list, description="Lightweight list of input image assets (filename + path)")
    input_nodes: List[InputImage] = Field(default_factory=list, description="Full ComfyUI node bindings for each input image")
    input_image_count: int = Field(default=0, description="Must equal len(input_images)")
    output_nodes: List[OutputNode] = Field(default_factory=list, description="Output nodes from the workflow with their save paths")
    resolution_width: Optional[Any] = Field(default=None, description="Image width in pixels")
    resolution_height: Optional[Any] = Field(default=None, description="Image height in pixels")
    prompt: BriefPrompt
    count_iter: int = Field(default=1, description="Number of batch iterations to generate (1 = single run, N > 1 = batch)")
    variations: bool = Field(default=False, description="True when each iteration should use a distinct prompt from multiprompt.json")
    prompt_nodes: List[PromptNode] = Field(default_factory=list, description="Deterministic per-node prompt-injection targets (node_id + role + real input slot) traced from the template graph. Used by apply_brainbriefing's exact-slot path so API-node prompts land in 'prompt', not 'text'.")
    positive_prompt_node_id: Optional[str] = Field(default=None, description="ComfyUI node ID of the positive prompt text node (used to splice per-variation prompts into workflow copies)")
    # notes_for_executor: Optional[str] = Field(default=None, description="Additional notes for the Brain")


class ResearcherDecision(BaseModel):
    """The Researcher's THIN output contract (Option B).

    The Researcher only makes the two judgment calls it is good at — pick a
    template and author the prompt — plus a little request metadata. The pipeline
    then assembles the full :class:`BrainBriefing` by merging this decision with
    the deterministic scaffold (``build_briefing_scaffold``), which owns every
    mechanical field (input/output/prompt node bindings, paths, model checks).
    All mechanical fields are therefore ABSENT here by design.
    """
    status: str = Field(default="ready", description="'ready' or 'blocked'")
    blockers: List[str] = Field(default_factory=list, description="Request-level blockers only (e.g. no template fits, request too unclear). Missing-model blockers are detected downstream.")
    task: Task
    template: BriefTemplate
    prompt: BriefPrompt
    count_iter: int = Field(default=1, description="Batch iterations (1 = single run, N > 1 = batch)")
    variations: bool = Field(default=False, description="True when each iteration should use a distinct prompt")
    resolution_width: Optional[Any] = Field(default=None, description="Requested width in px, or null to let the template/scaffold decide")
    resolution_height: Optional[Any] = Field(default=None, description="Requested height in px, or null")


# ---------------------------------------------------------------------------
# Multiprompt variations helper
# ---------------------------------------------------------------------------

# Canonical path where the image-batch skill writes variation prompts. This one
# stays repo-relative on purpose: it is scratch coordination between a skill and
# this module (the skill writes it with `write_text_file` at exactly this path —
# see skills/image-batch), not a workflow the user ever opens. Generated
# workflows themselves now live in ComfyUI's user dir; see _output_workflows_dir.
_MULTIPROMPT_PATH = Path("output_workflows/multiprompt.json")


def _output_workflows_dir() -> Path:
    """Directory holding generated workflow JSON (ComfyUI's user dir by default).

    Resolved through agenty_core so it tracks the same setting the assembler
    writes with, instead of assuming the old in-repo folder.
    """
    try:
        from agenty_core.tools.comfyui import _workflows_dir
        return _workflows_dir()
    except Exception:  # noqa: BLE001
        return Path("output_workflows")

# Media extensions registered in the per-thread gallery, which the user
# references by number ("image 2", "the second video").
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
_VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".gifv"}


def _is_image_file(path: str) -> bool:
    """Return True when *path* points to an image file (by extension)."""
    return Path(path).suffix.lower() in _IMAGE_SUFFIXES


def _is_video_file(path: str) -> bool:
    """Return True when *path* points to a video file (by extension)."""
    return Path(path).suffix.lower() in _VIDEO_SUFFIXES


def _latest_output_workflow() -> str | None:
    """Return the path of the most recently modified generated workflow JSON."""
    try:
        jsons = sorted(
            (f for f in _output_workflows_dir().glob("*.json") if f.stem != "multiprompt"),
            key=lambda f: f.stat().st_mtime,
            reverse=True,
        )
        return str(jsons[0]) if jsons else None
    except Exception:
        return None


def _apply_multiprompt_variations(
    base_workflow_path: str,
    positive_prompt_node_id: str,
    *,
    slot: str = "text",
    verbose: bool = True,
) -> list[str]:
    """Expand one base workflow into N per-variation copies using multiprompt.json.

    When ``count_iter > 1`` **and** ``variations == True``, the image-batch
    skill writes ``output_workflows/multiprompt.json`` with one key per
    prompt (``prompt1`` … ``promptN``).  This helper:

    1. Reads that file.
    2. Patches the base workflow in-place with ``prompt1``.
    3. Creates a copy of the base for each remaining prompt and patches it.
    4. Returns the ordered list of all workflow paths (base first).

    If ``multiprompt.json`` is absent or contains fewer than 2 entries the
    base workflow path is returned unchanged (single-workflow passthrough).

    Args:
        base_workflow_path:     Absolute path to the validated base workflow.
        positive_prompt_node_id: Node ID whose prompt-text input receives the
                                 per-variation prompt text.
        slot:                    Real input slot name on that node ("text" for
                                 CLIPTextEncode, "prompt" for API/partner nodes).
        verbose:                 Log progress to stdout when True.
    """
    mp_file = _MULTIPROMPT_PATH
    if not mp_file.exists():
        if verbose:
            print(f"pipeline: multiprompt.json not found at {mp_file} — skipping variation expansion.")
        return [base_workflow_path]

    try:
        prompts_data: dict = json.loads(mp_file.read_text(encoding="utf-8"))
    except Exception as exc:
        if verbose:
            print(f"pipeline: WARNING: could not parse multiprompt.json — {exc}")
        return [base_workflow_path]

    # Support both formats:
    #   {"prompts": ["p1", "p2", ...]}   ← Brain/image-batch skill output
    #   {"prompt1": "p1", "prompt2": "p2", ...}  ← legacy flat format
    if "prompts" in prompts_data and isinstance(prompts_data["prompts"], list):
        prompts: list[str] = [p for p in prompts_data["prompts"] if isinstance(p, str)]
    else:
        prompts = [v for v in prompts_data.values() if isinstance(v, str)]

    if len(prompts) < 2:
        if verbose:
            print("pipeline: multiprompt.json has < 2 entries — skipping variation expansion.")
        return [base_workflow_path]

    if verbose:
        print(f"pipeline: Expanding {len(prompts)} variation prompts onto workflows …")

    base = Path(base_workflow_path)
    all_paths: list[str] = []

    for idx, prompt_text in enumerate(prompts, 1):
        if idx == 1:
            target = base  # patch the original in-place
        else:
            stem_clean = re.sub(r"_var_\d+$", "", base.stem)
            dest = base.parent / f"{stem_clean}_var_{idx:03d}.json"
            shutil.copy2(base, dest)
            target = dest

        try:
            data: dict = json.loads(target.read_text(encoding="utf-8"))
            node = data.get(str(positive_prompt_node_id))
            if node is None:
                if verbose:
                    print(f"pipeline: WARNING: prompt node '{positive_prompt_node_id}' not found "
                          f"in {target.name} — skipping prompt patch for variation {idx}.")
            else:
                node.setdefault("inputs", {})[slot] = prompt_text
                target.write_text(json.dumps(data, indent=2), encoding="utf-8")
                if verbose:
                    print(f"pipeline: variation {idx}/{len(prompts)} → {target.name}")
        except Exception as exc:
            if verbose:
                print(f"pipeline: WARNING: could not patch variation {idx} — {exc}")

        all_paths.append(str(target))

    # Clean up the multiprompt.json so it doesn't bleed into the next pipeline run.
    try:
        mp_file.unlink()
    except Exception:
        pass

    return all_paths


# ---------------------------------------------------------------------------
# JSON extraction helper
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> str | None:
    """Pull the first JSON object out of *text*, even if wrapped in a code fence.

    Strips ``<think>…</think>`` reasoning blocks emitted by Ollama models
    (e.g. qwen3) before scanning for JSON, so that JSON examples that appear
    inside the thinking block are never mistaken for the brainbriefing payload.
    """
    # Remove <think>...</think> blocks (qwen3 / DeepSeek reasoning traces)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1].strip()
    return None


# ---------------------------------------------------------------------------
# Per-turn aggregated metrics helper
# ---------------------------------------------------------------------------

class _TurnMetrics:
    """Aggregates token-usage dicts from all agents that ran in a single turn.

    Exposes ``accumulated_usage`` so that callers that do
    ``pipeline.event_loop_metrics.accumulated_usage`` receive a combined
    picture instead of only the Brain's tokens.
    """

    def __init__(self, usages: list) -> None:
        aggregated: dict[str, int] = {
            "inputTokens": 0,
            "outputTokens": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokens": 0,
        }
        for usage, _ in usages:
            for k in aggregated:
                aggregated[k] += int(usage.get(k, 0) or 0)
        self.accumulated_usage: dict[str, int] = aggregated


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_affirmative(text: str) -> bool:
    """Return True when *text* looks like a yes/retry answer."""
    return text.strip().lower() in {"y", "yes", "retry", "repeat", "yep", "yup", "sure", "ok"}


# ---------------------------------------------------------------------------
# Hard-constraint extraction (guided orchestrator)
# ---------------------------------------------------------------------------
# A template counts as named when the request names the MODEL it is built on (to
# the version) and the job it does - matched against the model names the recipe
# DB and catalog use, in agenty_core.utils.model_names - or when the template is
# written out by name. Words of a template's file name no longer count: "8 steps"
# pinned image_qwen_image_2512_with_2steps_lora to a Qwen Image Edit 2511 request
# (EX04, night_20261029), "canny" and "film grain" pinned templates for the job
# the request merely mentioned.


# ---------------------------------------------------------------------------
# Pipeline callable
# ---------------------------------------------------------------------------

def interrupted_turn_note(result) -> str:
    """The line to end a turn on when ComfyUI was STOPPED, or "" when it wasn't.

    A job the user cancelled is not a job that failed, and the difference has to
    be made here rather than left to the agent to infer. Handing the interrupt
    back as an ordinary tool result gives it
    ``{"interrupted": true, "error": "Execution interrupted"}`` — and an agent
    that receives an error about a workflow repairs the workflow. It did exactly
    that: printed "not a workflow error", then queued a repaired version of the
    graph the user had just cancelled.

    Pressing stop has to mean stopped, so this ends the turn instead of resuming
    the agent. Saying why matters as much: an agent that goes quiet after a stop
    looks broken, and the next thing the user needs to know is that nothing is
    wrong with the workflow.
    """
    if not (isinstance(result, dict) and result.get("interrupted")):
        return ""
    return ("\n\n🛑 _ComfyUI job stopped. Nothing was wrong with the workflow, so "
            "there is nothing to repair — say what you'd like changed and I'll run "
            "it again._")



def _no_graph_msg(suffix: str = "") -> str:
    """Why a canvas tool has nothing to work on this turn.

    A turn nobody streams (the turn API, Slack, a shot) has a canvas only
    when a panel was bound to it at its start (src/utils/canvas_target.py).
    Without one the answer says so and names the safe way out, instead of
    the bare "no graph is open", which reads as a transient state to retry.
    """
    try:
        from agenty_core.utils import turn_scope as _ts
        detached = _ts.current().get("canvas_detached")
    except Exception:  # noqa: BLE001
        detached = None
    if detached:
        from src.utils import canvas_target as _ct
        why = ""
        if isinstance(detached, str) and detached != "True":
            why = f" ({_ct.why_none(detached, '')})"
        return ("no canvas attached to this turn" + why + ": it was not started from a ComfyUI "
                "panel and none is showing this conversation, so there is no open workflow "
                "of the user's to edit. Build the workflow into a new file (prepare_workflow / "
                "save_workflow) and, if it should be seen, open it in a new tab with "
                "open_workflow_in_canvas - do not retry this tool.")
    return "no graph is open on the canvas this turn" + suffix + "."


async def _patch_unconfirmed(pid: str, ack_out: dict | None = None) -> dict | None:
    """Wait for the page to confirm canvas patch *pid*; None when it did.

    A patch is fire-and-forget on its own: the tool used to say "applied" the
    moment it was queued, whether or not any page drew it. For a turn bound to a
    page that acknowledges patches (see src/utils/canvas_ack.py) the tool waits
    for that page, and when none answers the result says the edit is NOT on any
    canvas - so the agent falls back to a workflow file instead of reporting
    success it does not have. "" (an untracked patch) counts as confirmed.
    *ack_out*, when given, receives the page's acknowledgement (what it did beyond
    the ops - e.g. a loader it copied for room, ``duplicated``).
    """
    if not pid:
        return None
    from agenty_core.utils import turn_scope as _ts
    from src.utils import canvas_ack, turn_bus
    t = turn_bus.turn(_ts.current().request_id)
    patient = bool(t is not None and t.origin != "panel")      # the page must first pick the turn up
    ack = await asyncio.to_thread(canvas_ack.wait, pid, 25.0 if patient else 12.0)
    if isinstance(ack_out, dict):
        ack_out.update(ack or {})
    if ack.get("ok"):
        return None
    missed = ack.get("missed") or []
    if ack.get("timeout"):
        why = "no ComfyUI page confirmed it in time"
    else:
        why = ack.get("error") or ("the page could not apply it: " + "; ".join(missed) if missed
                                   else "the page could not apply it")
    return {"status": "not_applied", "applied": False,
            "error": f"NOT applied to any canvas: {why}. The edit did not land and nothing changed on "
                     "the user's canvas.",
            "what_to_do": "Do not report this as done. Build the workflow into a file (prepare_workflow / "
                          "save_workflow) and show it with open_workflow_in_canvas, or tell the user the "
                          "canvas could not be edited."}


class Pipeline:
    """Chains Query Templates → Assemble Workflow with logging and JSON validation.

    Call ``pipeline(user_input)`` just like a Strands Agent.
    The Query Templates runs once per call (stateless); the Assemble Workflow keeps
    a sliding-window conversation so multi-turn interactions work.

    ``stream_async`` is also supported so Chainlit can update
    its message in real-time from the Assemble Workflow stage.
    ``event_loop_metrics`` delegates to the Assemble Workflow agent so token-usage
    reporting in Chainlit continues to work.
    """

    def __init__(
        self,
        query_templates: Agent,
        *,
        info_agent: Agent | None = None,
        planner_agent: Agent | None = None,
        scout_agent: Agent | None = None,
        orchestrator_agent: Agent | None = None,
        verbose: bool = True,
        info_context: dict | None = None,
        session_id: str = "default",
    ) -> None:
        self._researcher = query_templates
        self._info_agent: Agent = info_agent or create_info_agent()
        self._planner_agent: Agent = planner_agent or create_planner_agent()
        # Consolidated workflow-repair specialist (assembly errors + execution
        # errors). Built lazily on first use to keep pipeline construction light.
        self._fix_agent: Agent | None = None
        # Build-from-scratch specialist (template.name == "build_new"). Lazy.
        self._generate_agent: Agent | None = None
        # Walkable-worlds specialist (ComfyUI-bEpicWorlds). Lazy.
        self._world_builder_agent: Agent | None = None
        self._search_web_agent: Agent = scout_agent or create_search_web_agent()
        # Orchestrator (the free-agent entry point) + its delegation tools. The
        # delegation tools are closures over this Pipeline so they always hit the
        # current specialist instances (surviving /switch_model rebuilds).
        self._orchestrator_agent: Agent | None = None
        # Canvas-hook mode (set per-turn): the spliced base API prompt of the
        # user's on-canvas graph + the hook directives attached to it.
        self._canvas_base_prompt: dict | None = None
        self._canvas_hooks: list = []
        # Set when a keep-live producer hook injects a value into the base graph but
        # queues no batch — the base graph is then run once at turn end (below).
        self._canvas_keeplive_run: bool = False
        self._canvas_keeplive_targets: list[str] = []   # the nodes those values went into
        # Set by stop_hook_run when a hook's own directive says to abort (e.g. "if
        # any reference failed, STOP and ask"). Nothing is executed at turn end
        # while this is set. Per-turn, like the fields above.
        self._hook_run_stopped: dict | None = None
        # Set for a turn the user launched as a dry run: build everything, submit
        # nothing (see src/utils/dry_run.py). Per-turn, like the fields above;
        # _dry_graphed holds the built graphs already filed for inspection.
        self._dry_run: bool = False
        self._dry_graphed: list = []
        # Who asked to approve this turn's plan before anything runs (None = nobody,
        # the normal case), and whether they have since answered. Both per-turn; the
        # answer itself rides across turns on the session's plan_awaiting_reply.
        self._plan_approval = None
        self._plan_gate_open: bool = False
        self._plan_gate_fired: bool = False
        # A chain stopped at a `review` hook so the user can pick what goes on to
        # the next stage (see src/utils/review_gate.py). `_review_halt` is the live
        # halt restored from the session at turn start; `_review_reply` is how they
        # answered it this turn ("continue" / "stop" / ""); `_review_armed` is the
        # halt this turn CREATED, which is what gets written back to the session.
        self._review_halt = None
        self._review_reply: str = ""
        self._review_armed = None
        # Parallel branches can each be waiting on a review at once. The first
        # stop stays in `_review_halt` / `_review_armed`, as every reader of those
        # expects; the rest stand beside it.
        self._review_others: list = []          # standing, restored this turn
        self._review_armed_more: list = []      # raised this turn, beyond the first
        self._review_released: set = set()      # lifted one by one this turn
        self._review_reply_initial: str = ""    # how the user's message itself read
        # workflow path -> re-runs spent on a provider content refusal (per turn).
        self._policy_retries: dict = {}
        # Outputs produced mid-turn by run_workflow_now (chained hook stages).
        # Tracked so they survive the end-of-turn current_output_paths reset and
        # still get staged onto the canvas. Empty on every non-chain turn.
        self._chain_output_paths: list = []
        # Loops and parallel branches of the hook pipeline (src/utils/hook_flow.py),
        # the rounds each loop has run this turn, and hook id -> the outputs chosen
        # to go on to the next stage.
        self._canvas_flow = None
        self._loop_states: dict = {}
        self._forwarded: dict = {}
        # Text placed on a hook this turn, by hook id: what a review hook that
        # follows a written stage stops on.
        self._texts_placed: dict = {}
        # hook id -> the files that hook's stage produced THIS TURN.
        #
        # A hook's wire carries the value it authors; nothing carried what that
        # value produced when the graph ran. So a chain that generated references
        # and then wanted to use them had no way to say so: the consumer was told
        # "the value you produce for hook 6" and got the prompt text, while the
        # three images sat on disk unmentioned. `hook_cache` journals the same
        # association at the END of a turn, which is what makes it work NEXT time
        # — this is the within-turn half, and the one a chain actually needs.
        self._hook_products: dict = {}
        # Snapshot of the nodes the user has selected on the canvas this turn
        # (id/type/title/widgets), so the orchestrator can read — and, via
        # set_canvas_node_params, write back — arbitrary node parameters.
        self._canvas_selection: list = []
        # ComfyUI's open workflow tabs, as the panel last reported them.
        self._open_workflows: list = []
        self._delegation_tools: list = self._build_delegation_tools()
        if orchestrator_agent is not None:
            self.set_orchestrator(orchestrator_agent)
        self._verbose = verbose
        self._info_context: dict = info_context or {}
        self._session: AgentSession = AgentSession(session_id=session_id)
        # Brainbriefing JSON from the most recent Query Templates run; used by the
        # Executor for Vision QA comparison in follow-up / feedback-loop rounds.
        self._last_brainbriefing_json: str | None = None
        # Compressed summary text from the previous turn, cached so it can be
        # injected into the Query Templates on the NEXT turn regardless of triage intent.
        # This is the authoritative source for OUTPUT_PATHS / INPUT_PATHS_USER_MESSAGE
        # that bridges chained sessions even when triage says "new_request".
        self._last_prior_summary: str | None = None
        # The QA briefing in force this turn (src.utils.qa.QaBriefing) — set by the
        # server from the canvas qa hook / thread /qa briefing. None = no QA.
        self._qa_briefing = None
        # Bind the memory tools module-level session so memory_read / memory_write
        # always operate on the correct per-session namespace.
        _set_memory_session_id(session_id)
        # Reset session-level tool-response caches so every new pipeline session
        # fetches fresh data from ComfyUI instead of reusing stale results from
        # a previous session in the same process.
        _clear_tool_caches()
        # Initialise Vision Agent so analyze_image(mode='describe') works for
        # all agents (Query Templates, Info, etc.) in this pipeline. Keep a reference so
        # its per-turn token usage can be folded into the cost accounting (it runs
        # outside the per-agent snapshot brackets, via the analyze_image tool).
        self._vision_agent: Agent | None = None
        self._init_vision_agent()
        # Initialise the Video Agent so analyze_video works (samples frames -> a
        # vision-language model, default Qwen2.5-VL on DashScope). Same lifecycle as
        # the Vision agent: shared, stateless, folded into the turn's cost below.
        self._video_agent: Agent | None = None
        self._init_video_agent()
        # annotate_image writes a finished PNG mid-turn, outside the executor, so
        # it has no other way onto the canvas. Registering the session's output
        # list as its sink is what makes a marked-up image show up in the panel
        # and get staged into ComfyUI's input dir like any generated output.
        _set_output_sink(self._register_output_path)
        # Same for a downloaded reference. It lands in ComfyUI's input directory
        # and is named in a tool result, which is not the same as being SHOWN —
        # and an agent that has downloaded eight reference photos with no way to
        # display them starts building a workflow of LoadImage nodes to do it.
        # The sink lives in the shared layer because every caller downloads
        # through the same tool: the orchestrator directly, and the Reference
        # Scout inside run_web_search.
        _set_download_sink(self._register_output_path)
        # Per-turn usage tracking: list of (delta_usage_dict, agent_obj) for every
        # agent that contributed tokens this turn. Reset at the start of each turn.
        self._last_turn_usages: list = []
        # Turn-start snapshots of the Vision / Video agents' accumulated usage, so
        # their per-turn deltas can be recorded at cost-finalisation time.
        self._vision_usage_snap: dict = {}
        self._video_usage_snap: dict = {}

    # Chainlit and main.py both do:  response = agent(user_input)
    def __call__(self, user_input, **kwargs: Any) -> str:
        return self.run(user_input, **kwargs)

    # Aggregate token usage from ALL agents that contributed to the last turn.
    # Callers that do ``pipeline.event_loop_metrics.accumulated_usage`` see
    # the combined picture (triage + query_templates + assemble_workflow + info, etc.) instead
    # of only the Assemble Workflow.
    @property
    def event_loop_metrics(self):  # noqa: ANN201
        # Fold in the Vision agent's per-turn delta before reporting, so the
        # combined token picture includes analyze_image usage.
        self._record_vision_usage()
        self._record_video_usage()
        return _TurnMetrics(self._last_turn_usages)

    # ── Per-turn usage tracking helpers ─────────────────────────────── #

    def _register_output_path(self, path: str) -> None:
        """Publish a file produced mid-turn by a tool as one of this turn's outputs.

        The server polls ``current_output_paths`` while streaming, so appending
        here is what pushes the file to the chat panel, adds it to the gallery and
        stages it into ComfyUI's input dir. It is also recorded as a chain output
        so it survives the end-of-turn reset and still reaches the canvas.
        """
        if not path:
            return
        try:
            # Not made by a save node, so the viewer has not seen it: say what it
            # belongs under (the running tool, unless the caller already named it)
            # and the host sends it on when it stages the file.
            from src.utils import media_sink
            media_sink.note(path, media_sink.default_group())
        except Exception:  # noqa: BLE001
            pass
        try:
            paths = self._session.current_output_paths
            if path not in paths:
                paths.append(path)
            if path not in self._chain_output_paths:
                self._chain_output_paths.append(path)
        except Exception as exc:  # noqa: BLE001 — delivery must never break a tool
            print(f"[agentY] could not register output {path}: {exc}")

    def _record_vision_usage(self) -> None:
        """Fold the shared Vision agent's per-turn token delta into the turn usage.

        The Vision agent (used by the ``analyze_image`` tool across Query Templates /
        Info / etc.) runs outside the per-agent ``_usage_snapshot`` brackets, so
        its tokens are captured here from the turn-start snapshot taken in
        :meth:`stream_async`. Idempotent within a turn: after recording, the
        snapshot is advanced so a repeat call contributes nothing (and a later
        call only adds vision tokens accrued since). Priced at the Vision model's
        own rate via ``_cost_meta`` — so an Ollama vision model contributes 0 cost
        (but its tokens still count toward the displayed total).

        Covers **every** agent in the vision pool, not just the first: concurrent
        describes run on grown instances, whose tokens are just as real.
        """
        if self._vision_agent is None:
            return
        for agent in _vision_agents():
            key = id(agent)
            self._record_agent_usage(agent, self._vision_usage_snap.get(key, {}))
            self._vision_usage_snap[key] = self._usage_snapshot(agent)

    def _record_video_usage(self) -> None:
        """Fold the shared Video agent's per-turn token delta into the turn usage.

        Same contract as :meth:`_record_vision_usage`: the Video agent (used by the
        ``analyze_video`` tool) runs outside the per-agent snapshot brackets, so its
        delta since the turn-start snapshot is recorded here and priced at the video
        model's own rate. Idempotent within a turn. Covers the whole pool.
        """
        if self._video_agent is None:
            return
        for agent in _video_agents():
            key = id(agent)
            self._record_agent_usage(agent, self._video_usage_snap.get(key, {}))
            self._video_usage_snap[key] = self._usage_snapshot(agent)

    def _usage_snapshot(self, agent) -> dict:
        """Return a copy of *agent*'s current accumulated usage, or {} on error."""
        try:
            return dict(agent.event_loop_metrics.accumulated_usage)
        except Exception:  # noqa: BLE001
            return {}

    def _record_agent_usage(self, agent, before: dict) -> None:
        """Compute the token delta for *agent* since *before* and store it.

        Only appends an entry when the delta contains at least one positive
        value (i.e. the agent actually issued LLM calls).
        """
        try:
            after = dict(agent.event_loop_metrics.accumulated_usage)
            delta = {
                "inputTokens": int(after.get("inputTokens", 0) or 0) - int(before.get("inputTokens", 0) or 0),
                "outputTokens": int(after.get("outputTokens", 0) or 0) - int(before.get("outputTokens", 0) or 0),
                "cacheReadInputTokens": (
                    int(after.get("cacheReadInputTokens", 0) or 0)
                    - int(before.get("cacheReadInputTokens", 0) or 0)
                ),
                "cacheWriteInputTokens": (
                    int(after.get("cacheWriteInputTokens", 0) or 0)
                    - int(before.get("cacheWriteInputTokens", 0) or 0)
                ),
            }
            if any(v > 0 for v in delta.values()):
                self._last_turn_usages.append((delta, agent))
        except Exception:  # noqa: BLE001
            pass

    def compute_turn_cost(self) -> tuple:
        """Return ``(total_cost_usd, total_tokens)`` for the current turn.

        Unlike ``compute_cost_from_usage(usage, pipeline)``, this method prices
        each agent's delta with *that agent's* model rates, so e.g. Researcher
        tokens billed at claude-haiku prices while Brain tokens at a different
        rate, and Ollama agents contribute 0 cost regardless of token count.
        """
        # Ensure the Vision + Video agents' per-turn usage is included before pricing.
        self._record_vision_usage()
        self._record_video_usage()
        total_cost = 0.0
        total_tokens = 0
        for usage, agent in self._last_turn_usages:
            cost, tokens = compute_cost_from_usage(usage, agent)
            total_cost += cost
            total_tokens += tokens
        return total_cost, total_tokens

    def run(self, user_input, **_: Any) -> str:
        """Run the full pipeline for *user_input* and return the assembled response.

        Thin synchronous wrapper over :meth:`stream_async` — the single source of
        truth for triage, routing, and execution.  It drives the async event
        stream to completion on a private event loop, collecting the same
        user-facing text Chainlit shows in its main message (everything except
        the Researcher's internal token stream), and bridges the interactive
        QA / brain-assembly prompts to the console via ``input()``.

        Used by the CLI entry point (``src/main.py``).
        """
        async def _consume() -> str:
            parts: list[str] = []
            in_researcher = False
            qa_q: asyncio.Queue = asyncio.Queue()
            async for event in self.stream_async(user_input, qa_reply_queue=qa_q):
                if not isinstance(event, dict):
                    continue

                # Interactive prompts: stream_async yields the request, then
                # blocks on the queue for the answer.  Bridge them to the console.
                if event.get("brain_assembly_fail_ask"):
                    _latest = event.get("latest_workflow_path", "")
                    if _latest:
                        print(f"\n⚠️  Brain failed to assemble a workflow. Latest JSON: {_latest}")
                    try:
                        _advice = input("Advice for the Brain (blank to abort): ").strip()
                    except (EOFError, KeyboardInterrupt):
                        _advice = ""
                    await qa_q.put(_advice)
                    continue
                if event.get("qa_fail_ask"):
                    print("\n⚠️  QA check failed.")
                    for _d in event.get("fail_details", []):
                        print(f"   • {Path(_d['path']).name}: {_d['verdict']}")
                    try:
                        _answer = input("🔁 Retry this step? [y/n]: ").strip()
                    except (EOFError, KeyboardInterrupt):
                        _answer = "n"
                    await qa_q.put(_answer)
                    continue
                if event.get("_references_ready"):
                    _rp = event.get("paths", [])
                    if _rp:
                        print(f"\n🌐 {event.get('caption') or 'Web references found'}:")
                        for _p in _rp:
                            print(f"   • {_p}")
                    continue
                if event.get("approval_ask"):
                    _label = event.get("description") or event.get("label") or "this step"
                    print(f"\n⏸️  Approval needed — {_label}")
                    for _p in event.get("image_paths", []):
                        print(f"   • {_p}")
                    try:
                        _answer = input(
                            "✅ Approve and continue? [y = approve / n = abort / or type a revision note]: "
                        ).strip()
                    except (EOFError, KeyboardInterrupt):
                        _answer = "y"
                    await qa_q.put(_answer)
                    continue

                # The Researcher's internal stream (its brainbriefing JSON) is
                # bracketed by these markers and excluded from the response,
                # mirroring how Chainlit hides it inside a collapsible step.
                if event.get("_researcher_start"):
                    in_researcher = True
                    continue
                if event.get("_researcher_done"):
                    in_researcher = False
                    continue

                _data = event.get("data")
                if _data and not in_researcher:
                    parts.append(_data)

            return "".join(parts)

        return asyncio.run(_consume())

    # ── Free-agent orchestrator ──────────────────────────────────────────── #

    def set_orchestrator(self, agent: Agent) -> None:
        """Install *agent* as the live orchestrator and wire its meta-tools.

        Grabs the agent's ``AgentSkills`` plugin (attached by
        ``create_orchestrator_agent``) and registers it with the orchestration
        module so ``create_skill`` re-scans the correct, live plugin instance.
        """
        self._orchestrator_agent = agent
        # The model it was built with, and the lead's (built when first needed):
        # use_lead_model puts one or the other under it, per turn.
        self._orch_model = getattr(agent, "model", None)
        self._lead_model = None
        self._lead_active = False
        plugin = getattr(agent, "_agentskills_plugin", None)
        try:
            from src.tools.orchestration import set_orchestrator_context
            set_orchestrator_context(agent=agent, skills_plugin=plugin)
        except Exception as exc:  # noqa: BLE001
            if getattr(self, "_verbose", False):
                print(f"pipeline: WARNING: could not wire orchestrator context ({exc}).")

    def use_lead_model(self, on: bool) -> bool:
        """Run the orchestrator on the Lead tier's model (*on*) or its own.

        A lead conversation — one that plans a sequence and reviews its shot
        conversations — gets the Lead model and the lead's reasoning setting; every
        other turn the orchestrator's own. The agent, its conversation, tools and
        skills stay the same: only the model under it changes, between model calls,
        so it can be switched mid-turn too (when the turn starts its first shot).
        Returns whether the lead model is now in place.
        """
        agent = getattr(self, "_orchestrator_agent", None)
        if agent is None:
            return False
        if not on:
            if self._lead_active and self._orch_model is not None:
                self._swap_orchestrator_model(self._orch_model, getattr(self, "_orch_cost_meta", None))
            self._lead_active = False
            return False
        if self._lead_active:
            return True
        try:
            if self._lead_model is None:
                from src.agent import build_lead_model
                model, provider, model_id = build_lead_model(agent.system_prompt or "")
                self._lead_model = (model, {"provider": provider, "model_id": model_id,
                                            "is_ollama": provider == "ollama"})
        except Exception as exc:  # noqa: BLE001 — the orchestrator's own model still works
            print(f"pipeline: lead model unavailable, the lead runs on the orchestrator's ({exc})")
            return False
        self._orch_cost_meta = getattr(agent, "_cost_meta", None)
        self._swap_orchestrator_model(*self._lead_model)
        self._lead_active = True
        return True

    def drop_lead_model(self) -> None:
        """Forget the lead's model (its settings changed); rebuilt when next needed."""
        self.use_lead_model(False)
        self._lead_model = None

    def _swap_orchestrator_model(self, model, cost_meta) -> None:
        agent = self._orchestrator_agent
        old = getattr(agent, "model", None)
        agent.model = model
        if cost_meta is not None:
            try:
                agent._cost_meta = cost_meta
            except Exception:  # noqa: BLE001
                pass
        # Reasoning from one provider means nothing to another, and Anthropic
        # refuses a thinking block it did not sign: drop it from the history when
        # the provider changes. The answers themselves stay.
        if type(old) is not type(model):
            for msg in getattr(agent, "messages", None) or []:
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, list) and any("reasoningContent" in c for c in content
                                                     if isinstance(c, dict)):
                    msg["content"] = [c for c in content
                                      if not (isinstance(c, dict) and "reasoningContent" in c)] \
                        or [{"text": ""}]

    @staticmethod
    def _is_lead_turn(text: str) -> bool:
        """This turn belongs to a lead conversation: it has shots, its shots woke
        it, or the user is asking for a sequence worked on in shot conversations."""
        try:
            from agenty_core.utils import turn_scope
            from src.utils import conversation_store as _cs
            from src.utils import turn_bus as _tb
            scope = turn_scope.current()
            tid = scope.thread_id
            if not tid or _cs.shot_of(tid):
                return False                 # no conversation, or a shot
            turn = _tb.turn(scope.request_id)
            if turn is not None and turn.origin == "shots":
                return True
            if _cs.shots_of(tid):
                return True
        except Exception:  # noqa: BLE001
            return False
        t = (text or "").lower()
        return bool(re.search(r"\bshots?\b", t) and re.search(
            r"\b(parallel|conversations?|agents?|lead|swarm)\b", t))

    def _init_vision_agent(self, *, strict: bool = False) -> None:
        """(Re)build the Vision Agent and register it with ``analyze_image``.

        A method rather than inline in ``__init__`` so a model switch can rebuild
        it live (src/utils/model_reload.py). At startup a failure only disables
        describe mode, as it always has; *strict* re-raises instead, and leaves the
        agent that was already registered in place.
        """
        try:
            agent = create_vision_agent()
            # A turn commonly asks about a whole folder of references at once, and
            # one agent can only serve one call at a time. Hand the tool a factory
            # so it can grow a small pool and actually run those in parallel; the
            # cap follows the backend (1 for a local Ollama sharing one GPU).
            n = vision_parallelism()
            _set_vision_agent(agent, factory=create_vision_agent if n > 1 else None,
                              max_parallel=n)
            self._vision_agent = agent
            if n > 1:
                print(f"[agentY] Vision agent pool: up to {n} concurrent describes.")
        except Exception as exc:
            if strict:
                raise
            print(f"[agentY] WARNING: could not initialise VisionAgent ({exc}). "
                  "analyze_image will fall back to mode='full'.")

    def _init_video_agent(self, *, strict: bool = False) -> None:
        """(Re)build the Video Agent and register it with ``analyze_video``.

        Same shape, and the same *strict* contract, as :meth:`_init_vision_agent`.
        """
        try:
            agent = create_video_agent()
            n = video_parallelism()
            _set_video_agent(agent, factory=create_video_agent if n > 1 else None,
                             max_parallel=n)
            self._video_agent = agent
        except Exception as exc:
            if strict:
                raise
            print(f"[agentY] WARNING: could not initialise VideoAgent ({exc}). "
                  "analyze_video will return an error until it is configured.")

    def _build_delegation_tools(self) -> list:
        """Build the specialist-as-tool closures the orchestrator can delegate to.

        Each is an async ``@tool`` bound to this Pipeline, so it always invokes the
        *current* specialist instance (surviving ``/switch_model`` rebuilds) and
        folds the specialist's per-turn token usage into the turn cost.
        """
        from strands import tool as _tool

        async def _run_specialist(agent, label: str, text: str) -> str:
            snap = self._usage_snapshot(agent)
            try:
                # One specialist instance serves one call at a time. The
                # orchestrator calling it twice in parallel (two run_info) got
                # "Agent is already processing a request" for the second; the
                # second now waits its turn instead.
                waited = 0.0
                while True:
                    try:
                        out = str(await agent.invoke_async(text))
                        break
                    except Exception as exc:  # noqa: BLE001
                        if type(exc).__name__ != "ConcurrencyException" or waited >= 600:
                            raise
                        await asyncio.sleep(0.5)
                        waited += 0.5
            finally:
                self._record_agent_usage(agent, snap)
                try:
                    agent.messages.clear()
                except Exception:  # noqa: BLE001
                    pass
            log_agent_exchange(label, text, out)
            return out

        @_tool
        async def prepare_workflow(request: str, staged_inputs: list | None = None,
                                   template: str = "") -> str:
            """Research + assemble a generation request into a READY ComfyUI workflow.

            This is the one call to set up a generation. It selects the template,
            writes the prompt, and assembles the workflow deterministically — then
            you simply call ``signal_workflow_ready(workflow_path)``. Do NOT load the
            template, apply the briefing, or inspect nodes yourself; that is all done
            here.

            Args:
                request: A natural-language description of what to generate/edit.
                staged_inputs: The input image(s) you already staged, an ordered list
                    of ``{"filename": "<name in ComfyUI input dir>", "role":
                    "master_image|reference_image|mask|control_image|depth_map"}``.
                    Pass ``[]`` for pure text-to-image/video (no inputs).
                template: The template the USER chose from a ``choose_template``
                    answer (its ``template`` value). Leave empty otherwise.

            Whenever a workflow exists, the result carries ``built``: the node
            ids and class types actually in the graph, the model files, the
            resolution, the save paths and the prompt. That IS the assembled
            workflow — read it there. Do NOT re-open the file, list the workflows
            directory, or fetch the templates to check the work; the graph on
            disk is what ``built`` describes, including multi-stage graphs whose
            stages were fused into one.

            Several different generations (one per room, per shot, …) can be
            prepared with parallel calls in the same message; each gets its own
            workflow file.

            Returns JSON with a ``status`` field:
              * ``ready``     → ``workflow_path`` is assembled & validated; call
                                ``signal_workflow_ready(workflow_path)`` next.
                                A ``ready`` result may carry ``template_adjust``: the
                                template differs from the request in those
                                parameters (resolution, audio ...) - set them with
                                ``update_workflow`` first.
              * ``blocked``   → ``blockers``: ask the user for the missing detail.
              * ``needs_fix`` → ``workflow_path`` + ``problems``: repair with the
                                assembly tools, then ``signal_workflow_ready``.
              * ``limit_exceeded`` → the model refuses an input outright (a prompt
                                over its character cap, more reference images than
                                it takes). ``violations`` says which input, by how
                                much; ``guidance`` says what to do. This one is
                                YOURS: shorten the prompt or drop images, patch it
                                in with ``update_workflow``, then
                                ``signal_workflow_ready``. Do NOT call
                                ``prepare_workflow`` again — the workflow is
                                otherwise assembled and valid — and do not hand it
                                to a repair agent, which cannot rewrite your prompt
                                for you.
              * ``missing_models`` → ``workflow_path``, ``missing_models``: the
                                template fits and is assembled; only those model
                                files are not installed. Download them
                                (``download_hf_model``) or ask the user, then
                                ``signal_workflow_ready``. Do not call this again,
                                swap models or rebuild.
              * ``missing_nodes`` → ``workflow_path``, ``missing_nodes`` (and maybe
                                ``missing_models`` / ``inputs_needed``): the
                                template fits and is loaded; a node pack is not
                                installed. Open it, say what is missing, and ask
                                before installing or downloading anything.
              * ``needs_inputs`` → ``workflow_path``, ``inputs_needed``: the template
                                fits and is loaded, but no input file was given
                                for those loaders. Open it on the canvas
                                (``open_workflow_in_canvas``) and say which
                                loader takes the user's file; do not repair,
                                rebuild or search for a file.
              * ``build_new`` → ``briefing``: no template fit — build from scratch,
                                then ``signal_workflow_ready``.
              * ``graph_is_open`` → a graph is open and unchanged, and this call
                                would build a NEW one beside it. Nothing was built.
                                Change the open graph with the canvas tools; call
                                again only for a separate, additional workflow.
              * ``canvas_already_edited`` → you changed the graph on the canvas
                                this turn, and this call would build a NEW graph
                                without those changes. Nothing was built. If the
                                canvas edit was the job, you are done.
              * ``choose_template`` → ``options``: the request fits a local
                                template AND a partner-API one of the same kind,
                                and it says neither. Nothing was built, installed
                                or downloaded. End the turn asking the user with
                                the ``choices`` block in ``ask`` as it is; when
                                they answer, call this again with
                                ``template=<the option's template>``.
              * ``error``     → ``error``: report it.
            """
            _refusal = self._canvas_rebuild_refusal() or self._canvas_edit_first_refusal(request)
            template = str(template or "").strip()
            if template:
                request = f"{request}\n\nUse the template {template} - the user chose it."
                self._template_kind_chosen = "api" if self._template_is_api(template) else "local"
            if _refusal:
                return json.dumps(_refusal)
            _push_progress("🔎 Researching template & prompt …")
            raw_json = None
            error = None
            async with self._researcher_lease() as _researcher:
                async for _ev in self._arun_researcher(request, staged_inputs,
                                                       researcher=_researcher):
                    if isinstance(_ev, dict) and "_researcher_done" in _ev:
                        raw_json = _ev.get("raw_json")
                        error = _ev.get("error")
            if error:
                _push_progress(f"⚠️ Research failed: {error}")
                return json.dumps({"status": "error", "error": error})
            if not raw_json:
                return json.dumps({"status": "error", "error": "researcher produced no briefing"})
            self._last_brainbriefing_json = raw_json
            try:
                briefing = BrainBriefing.model_validate(json.loads(raw_json))
            except (json.JSONDecodeError, ValidationError) as exc:
                return json.dumps({"status": "error", "error": f"invalid briefing: {exc}"})
            if briefing.status == "blocked":
                _push_progress("🚧 Blocked — need more information.")
                return json.dumps({"status": "blocked", "blockers": briefing.blockers})
            if not template:
                _choice = self._template_choice(getattr(briefing.template, "name", "") or "", request)
                if _choice:
                    _push_progress("🤔 A local and an API workflow both fit — asking which to use.")
                    return json.dumps(_choice)
            result = await self._assemble_deterministic(briefing)
            result = await self._enforce_model_family(result, request)
            result = await self._enforce_local_only(result, request)
            _mark_from_scratch(result, briefing)
            self._fit_requested_shape(result, request)
            self._apply_chosen_savers(result)
            self._attach_built_summary(result)
            try:
                from src.utils import template_pick as _tp
                _adj = _tp.adjustments(getattr(briefing.template, "name", "") or "", request)
                if _adj and isinstance(result, dict) and result.get("status") == "ready":
                    result["template_adjust"] = _adj
                    result["template_adjust_note"] = ("The template differs from the request in these "
                                                      "parameters: set them with update_workflow before "
                                                      "signalling.")
            except Exception:  # noqa: BLE001
                pass
            return json.dumps(result)

        @_tool
        async def run_info(question: str) -> str:
            """Answer a read-only question about installed models, workflows, or capabilities.

            Args:
                question: The user's question about what agentY/ComfyUI can do.
            """
            return await _run_specialist(self._info_agent, "INFO", self._prepend_gallery(question))

        @_tool
        async def run_web_search(request: str) -> str:
            """Search the web and stage reference image(s); returns a JSON manifest.

            Every image it stages is dropped onto the user's ComfyUI canvas as a
            loader node and shown in the chat, the same as anything else this turn
            produces — so "find me a picture of X" is this call and nothing more.
            Do NOT follow it with upload/stage calls to put them there.

            The manifest's `description` fields are what you pass on to a generator
            or repeat to the user; the files are already where they can be seen.

            Args:
                request: What reference to find (e.g. "a 1950s American diner interior").
            """
            # Whatever the scout downloads is published by `download_image`
            # itself (see the sink registered in __init__), so there is nothing
            # to collect here — the same mechanism covers the orchestrator
            # downloading directly, which is how this most often happens.
            return await _run_specialist(self._search_web_agent, "WEB", request)

        @_tool
        async def run_world_builder(request: str) -> str:
            """Hand a walkable-3D-world job to the World Builder specialist.

            For anything about **worlds**: making a walkable, game-like 3D world
            from a reference picture; putting the picture's own objects (cars,
            pillars, benches …) or surfaces into one; matching its look to the
            picture; reading and acting on the notes the user pinned while
            walking it; reverting a world. It runs its own ComfyUI pipelines
            (depth, SAM3, Hunyuan3D, Chord) and opens the world in the ComfyUI Image
            Viewer — do NOT prepare or signal workflows for it. It searches and
            runs the whole template library itself, and asks the workflow
            researcher for jobs no template of its own covers.

            When its answer ends in ``WORKFLOW NEEDED: …`` no ready-made workflow
            does that job: build it (prepare_workflow, then build/repair as
            usual), run it with run_workflow_now, and call run_world_builder
            again with the world's name and the output paths.

            Args:
                request: The whole job in plain words. Include the world's name
                    when it exists, the staged reference picture's filename (as
                    in ComfyUI's input folder) when making one, your description
                    of the picture, and what the user asked for — the specialist
                    sees nothing else of this conversation.
            """
            from src.agent import create_world_builder_agent
            if self._world_builder_agent is None:
                self._world_builder_agent = create_world_builder_agent(extra_tools=[request_workflow])
            _push_progress("🌍 World Builder at work …")
            return await _run_specialist(self._world_builder_agent, "WORLD", request)

        # The World Builder's way to the whole template library through the same
        # researcher + assembler prepare_workflow uses — given to it alone (not in
        # the list the orchestrator gets), and bound here because both live on
        # this Pipeline. A request that needs a workflow built from scratch goes
        # back up: the orchestrator has the building tools, the World Builder not.
        @_tool
        async def request_workflow(request: str, inputs: list | None = None) -> str:
            """Have the workflow researcher pick, fill and RUN a ComfyUI workflow for
            a job the world tools don't cover, and get its files back.

            It searches the whole template library (the agent's own and every
            official ComfyUI template), writes the prompt, assembles the workflow,
            runs it, and returns the outputs — as local `paths` and as ComfyUI
            `refs` the world edit ops take (`glb` of add_asset, `panorama` of
            set_sky …). Prefer world_run_template when you already know the
            template and it needs only one picture and/or a prompt.

            Args:
                request: The job in plain words, complete: what to make, from what,
                    and the look ("one connected textured 3D mesh of the whole
                    street in this picture, via Meshy image-to-3D").
                inputs: The files it works from, in order: each {"file": <ComfyUI
                    ref JSON, a filename in the input folder, a local path, or
                    "reference:<world>" for a world's picture>, "role":
                    "master_image|reference_image|mask|control_image|depth_map"}.
            """
            from src.executor import execute_workflow as _execute_workflow
            from src.tools import worlds as _W
            try:
                staged = []
                for item in inputs or []:
                    f = item.get("file") if isinstance(item, dict) else item
                    role = (item.get("role") if isinstance(item, dict) else None) or "master_image"
                    if isinstance(f, str) and f.startswith("reference:"):
                        ref = _W._stage_reference(f.split(":", 1)[1])
                    else:
                        ref = _W._as_ref(f)
                    if ref and (ref.get("type") or "input") != "input":
                        # The researcher stages from the input folder only.
                        ref = _W._as_ref(_W._download(ref, "request_workflow"))
                    if ref:
                        name = "/".join(p for p in (ref.get("subfolder"), ref["filename"]) if p)
                        staged.append({"filename": name, "role": role})
            except Exception as exc:  # noqa: BLE001
                return json.dumps({"status": "error", "error": f"could not stage the inputs: {exc}"})

            _push_progress(f"🔎 Asking the workflow researcher: {request[:160]}")
            raw_json, error = None, None
            async with self._researcher_lease() as _researcher:
                async for _ev in self._arun_researcher(request, staged, researcher=_researcher):
                    if isinstance(_ev, dict) and "_researcher_done" in _ev:
                        raw_json, error = _ev.get("raw_json"), _ev.get("error")
            if error or not raw_json:
                return json.dumps({"status": "error", "error": error or "the researcher produced no briefing"})
            try:
                briefing = BrainBriefing.model_validate(json.loads(raw_json))
            except (json.JSONDecodeError, ValidationError) as exc:
                return json.dumps({"status": "error", "error": f"invalid briefing: {exc}"})
            if briefing.status == "blocked":
                return json.dumps({"status": "blocked", "blockers": briefing.blockers})
            if not template:
                _choice = self._template_choice(getattr(briefing.template, "name", "") or "", request)
                if _choice:
                    _push_progress("🤔 A local and an API workflow both fit — asking which to use.")
                    return json.dumps(_choice)
            result = await self._assemble_deterministic(briefing)
            result = await self._enforce_model_family(result, request)
            result = await self._enforce_local_only(result, request)
            if result.get("status") != "ready":
                # build_new / needs_fix / limit_exceeded: building and repairing are
                # the orchestrator's tools. Hand the job up with everything it needs.
                return json.dumps({
                    "status": "handoff",
                    "reason": result.get("status"),
                    "detail": {k: result.get(k) for k in ("problems", "violations", "guidance", "workflow_path")
                               if result.get(k)},
                    "instruction": (
                        "No ready-made workflow does this. Stop here and end your answer with a line "
                        "'WORKFLOW NEEDED: <the job, the input files, what you need back>'. The orchestrator "
                        "builds and runs it, then calls you again with the files."),
                })
            wf_path = result.get("workflow_path")
            _push_progress(f"🧩 {Path(wf_path).name} assembled — running it")
            paths: list[str] = []
            try:
                async for _line in _execute_workflow(wf_path, raw_json, user_message="",
                                                     verbose=self._verbose, collected_paths=paths):
                    _push_progress(str(_line))
            except Exception as exc:  # noqa: BLE001
                return json.dumps({"status": "error", "error": f"execution failed: {exc}",
                                   "workflow_path": wf_path})
            refs = [r for r in (_W.comfy_ref_for_path(p) for p in paths) if r]
            _push_progress(f"📦 {len(paths)} file(s) back: " + ", ".join(Path(p).name for p in paths)[:200])
            return json.dumps({"status": "done", "workflow_path": wf_path, "template": result.get("template"),
                               "paths": paths, "refs": refs})

        @_tool
        async def run_planner(request: str) -> str:
            """Decompose a complex, multi-stage request into ordered steps (JSON).

            Use only for genuinely multi-step projects; simple requests need no plan.

            Args:
                request: The multi-part request to break down.
            """
            from src.utils.plan_gate import plan_note
            steps = await _run_specialist(self._planner_agent, "PLANNER", request)
            self._planner_raw = steps if isinstance(steps, str) else str(steps or "")
            # The instruction rides back with the plan itself: told only in a system
            # prompt several thousand tokens earlier, "say it before you start" is
            # the first thing to go when the model gets busy.
            return steps + "\n\n" + plan_note(getattr(self, "_plan_approval", None),
                                              bool(getattr(self, "_plan_gate_open", False)))

        @_tool
        async def apply_canvas_hooks(resolutions: list, run_now: bool = False,
                                     same_round: bool = False) -> str:
            """Run the user's ON-CANVAS graph, expanded per the canvas hooks.

            Use this ONLY when a ``[CANVAS HOOKS]`` block is present. It runs the
            graph the user has open (already captured this turn) — do NOT assemble
            a template or call ``run_research``. Each resolution mutates ONE input
            of one anchor node across a set of values; by default the batch is the
            Cartesian product of all resolutions (capped), and each variant is queued
            for execution automatically.

            Each resolution is an object::

                {"target_node_id": "12", "param": "seed",
                 "mode": "sweep_seed", "count": 6}
                {"target_node_id": "4", "param": "text", "mode": "value_list",
                 "values": ["a cat, cinematic", "a dog, cinematic"]}
                {"target_node_id": "9", "param": "image", "mode": "folder",
                 "folder": "C:/inputs", "extensions": ["png", "jpg"]}

            ``param`` is the input/widget name on the anchor node (see its inputs
            in the ``[CANVAS HOOKS]`` block). Modes: ``sweep_seed`` (needs
            ``count``, optional integer ``start``), ``value_list`` (needs
            ``values``), ``folder`` (needs ``folder``, optional ``extensions`` and
            ``use_full_path``), ``fan_out`` (see below). Call this ONCE with all
            resolutions.

            ONE RUN USING ALL OF THEM, vs. ONE RUN EACH. Every mode above SWEEPS:
            N values means N separate runs. When the input is one of a numbered
            family (``model.reference_images.image_1``, and ``image_2 …`` beside
            it), that is usually NOT what several images mean — "use all the
            references in one video" is one run with the images spread across the
            slots. Say so with ``fan_out``::

                {"target_node_id": "40",
                 "param": "model.reference_images.image_1",
                 "mode": "fan_out",
                 "values": ["/out/a.png", "/out/b.png", "/out/c.png"]}

            → ONE variant: a→image_1, b→image_2, c→image_3. Extra values beyond
            the free slots are dropped and reported. If you really do want one run
            per value on such a slot, add ``"sweep": true`` to say so — otherwise
            the call is refused and you are asked which you meant, because the two
            differ by N paid generations.

            FILLING AN INPUT NO HOOK FEEDS. A resolution can name any input on any
            node, including a **connection input with nothing wired to it** — an
            empty reference slot on a model node, say. Give it a file path and a
            loader is added and wired for you; give it a node id and that node is
            connected. `get_canvas_node` lists such slots as ``open_inputs`` (an
            unwired input is absent from the graph, so it cannot be seen there).
            An empty string leaves the slot unwired for that run, which is how
            "use the reference on three of the four" is expressed. The wire is
            added to the copy this batch runs from — the user's canvas is NOT
            modified. Never substitute naming a file in the prompt text: the model
            never receives the picture and the run still reports success.

            ZIP / PAIR (advance inputs together instead of crossing them). Give two+
            resolutions the same ``zip_group`` and they step in lockstep — run i takes
            the i-th of each — rather than cross-producting. Two ways to pair:

            * By position (default): the value lists are zipped by index (shortest
              wins). Use when you know both lists are already in the same order::

                {"target_node_id":"9","param":"image","values":[…imgs…],"zip_group":"pair"}
                {"target_node_id":"7","param":"video","values":[…vids…],"zip_group":"pair"}

            * By filename key (robust; order-independent): set ``match_by":"name"`` and
              a ``key_pattern`` regex — each value's basename is matched to a shot key
              (first capture group, else the whole match) and members are joined on
              equal keys (unmatched keys are dropped). Add a ``mode":"join_key"`` member
              to name each output by that shared key (e.g. a save node's
              ``filename_prefix``)::

                {"target_node_id":"9","param":"image","values":[…imgs…],
                 "zip_group":"shot","match_by":"name","key_pattern":"SEQ\\\\d+_SH\\\\d+"}
                {"target_node_id":"7","param":"video","values":[…vids…],
                 "zip_group":"shot","match_by":"name","key_pattern":"SEQ\\\\d+_SH\\\\d+"}
                {"target_node_id":"20","param":"filename_prefix",
                 "zip_group":"shot","mode":"join_key"}

            A ``zip_group`` behaves like one axis, so it still cross-products with any
            ungrouped resolutions (e.g. a seed sweep runs for every pair).

            RUN NOW vs QUEUE. By default the variants are queued and execute after
            your turn ends — you never see their results. Pass ``run_now=True`` when
            you need to KNOW how they turned out before deciding what to do next:
            it executes them immediately and returns, per variant, whether it
            succeeded and what it produced. Use it whenever a later hook's directive
            is conditional ("if ANY reference failed, STOP", "once all shots exist,
            …") — the RUN PLAN in the ``[CANVAS HOOKS]`` block names the hooks that
            need it. It costs the turn the generation time, so don't use it for a
            terminal batch nothing depends on.

            Args:
                resolutions: list of per-node mutation specs (see above).
                run_now: execute immediately and report per-variant results, instead
                    of queueing them for the end of the turn.
                same_round: True when this call ADDS TO or REDOES PART OF the round
                    the user is still looking at - one picture of the four done
                    again, a missing one filled in. Its files then go into that
                    round's version folder. Leave it False for a new round (the
                    stage done again on the user's notes): that is the next
                    version. A stage's first run, and a re-run within the same
                    turn, are worked out for you.
            """
            import os as _os
            import tempfile as _tempfile
            from src.utils.canvas_hooks import build_batch as _build_batch
            from src.utils.workflow_signal import append_workflow_path as _append

            base = getattr(self, "_canvas_base_prompt", None)
            if not base:
                from src.utils import server_mode as _server_mode
                return json.dumps({
                    "error": "no on-canvas graph is loaded for this turn — "
                             "apply_canvas_hooks is only valid with a [CANVAS HOOKS] block."
                             + (" " + _server_mode.NO_CANVAS if _server_mode.headless() else "")
                })
            if self._hook_run_stopped:
                return json.dumps({
                    "error": "this hook run was stopped ("
                             + str(self._hook_run_stopped.get("reason", "")) + ") — "
                             "nothing more runs this turn. Reply to the user instead.",
                })
            gate = (self._plan_gate_refusal()
                    or self._review_gate_refusal(inline=bool(run_now)))
            if gate:
                return json.dumps(gate)
            _worked = self._hooks_feeding(
                [r.get("target_node_id") for r in (resolutions or []) if isinstance(r, dict)])
            ahead = self._review_ahead_refusal(_worked)
            if ahead:
                return json.dumps(ahead)
            if len(set(_worked)) > 1:
                # Two stages in one call are not two runs side by side: their value
                # lists MULTIPLY, and every variant runs both stages' generators.
                # Four characters and four locations came out as sixteen runs of
                # everything, most of them a prompt paired with the wrong partner.
                return json.dumps({
                    "error": "not run — these resolutions belong to "
                             f"{len(set(_worked))} different stages (hooks "
                             f"{', '.join(sorted(set(_worked), key=str))}). One call "
                             "runs ONE stage.",
                    "what_to_do": "Call apply_canvas_hooks once per stage, each with only "
                                  "that stage's resolutions. Issue the calls in the same "
                                  "step and they run at the same time.",
                })
            self._reopen_reviews_after(_worked)
            # NOW the scoping is worth reporting: something is actually about to
            # run on it. Once per turn.
            if getattr(self, "_hook_scope_note", ""):
                _push_progress(self._hook_scope_note)
                self._hook_scope_note = ""
            try:
                cap = int(_os.environ.get("AGENTY_MAX_CANVAS_BATCH", "25") or "25")
            except ValueError:
                cap = 25
            # Whatever this batch produces belongs to the hook that asked for it.
            hook = self._hook_for_targets(
                str(r.get("target_node_id", r.get("node_id", "")) or "")
                for r in (resolutions or []) if isinstance(r, dict))
            self._tag_run_outputs(hook)
            labels: list = []
            if resolutions is None or (isinstance(resolutions, list) and not resolutions):
                # Deliberately empty: "run the graph exactly as it stands". The case
                # is a canvas whose every hook was answered from memory — there is
                # nothing left to sweep, but the run still has to happen.
                import copy as _copy
                prompts, notes = [_copy.deepcopy(base)], [
                    "no resolutions given — running the canvas as it stands"]
            else:
                # Which targets take a wire rather than a value — the hooks know,
                # the spliced graph no longer does.
                from src.utils.canvas_hooks import connection_targets as _conn
                from src.utils.canvas_hooks import misrouted_resolutions as _misrouted
                from src.utils.canvas_hooks import unresolved_targets as _unresolved
                from src.utils.canvas_hooks import ambiguous_slot_sweeps as _ambiguous
                # Refuse BEFORE queueing, not after. A node id written into a
                # prompt box is a mistake the graph can prove — the value is the
                # id of a node on this canvas and the slot wants words — and the
                # run that did it queued three generations and reported `ok`,
                # which is why it went round nine times. The tool saying yes to
                # something it can see is wrong costs more than any prompt.
                wrong = _misrouted(base, self._canvas_hooks, list(resolutions))
                if wrong:
                    return json.dumps({
                        "error": "these resolutions would put a node id where words "
                                 "belong — nothing was queued",
                        "problems": wrong,
                        "fix": "call apply_canvas_hooks again with the same "
                               "resolutions, except write real content for the "
                               "STRING input(s) named above.",
                    })
                # Several images at one numbered slot means either N runs or one
                # run using all of them. The difference is N paid generations, so
                # it is asked rather than guessed — same rule as the check above,
                # and for the same reason: the wrong answer reported `ok`.
                unclear = _ambiguous(base, self._canvas_hooks, list(resolutions))
                if unclear:
                    return json.dumps({
                        "error": "how many runs these values mean is ambiguous — "
                                 "nothing was queued",
                        "problems": unclear,
                        "fix": "call apply_canvas_hooks again with the same "
                               "resolutions, adding mode: \"fan_out\" to the one(s) "
                               "meant as a single run across the numbered slots, or "
                               "sweep: true to the one(s) meant as separate runs.",
                    })
                prompts, notes = _build_batch(
                    base, list(resolutions), cap=cap, labels=labels,
                    connection_inputs=_conn(self._canvas_hooks))
                # A hook feeding several inputs delivers its own value to every
                # one no resolution named. Correct, and worth saying out loud:
                # the receipt otherwise lists only what was swept, and an input
                # filled by default reads as an input nobody filled.
                for key in _unresolved(self._canvas_hooks, list(resolutions)):
                    notes.append(f"{key} had no resolution — it receives the hook's "
                                 "own produced value")
            # A collector's batch aimed at a single numbered slot uses only its
            # first image, silently. Re-routed through the expander here rather
            # than left for the agent to notice: it is a mechanical rewrite with
            # one right answer, and the failure it prevents reports nothing.
            prompts, notes = self._expand_batches(prompts, notes)
            # Trim each BUILT variant — never the base it was built from. What a
            # resolution wires up is only visible after it has been written: the
            # agent selects one of the hook's wired images by NODE ID, so trimming
            # first deletes the very node the next line was about to connect.
            prompts, notes = self._trim_variants(prompts, hook, resolutions, notes)
            if not prompts:
                return json.dumps({"error": "no batch was produced", "notes": notes})
            # Every variant is a complete graph, so measure them rather than the
            # resolutions: this catches a swept prompt over the model's cap AND too
            # many images arriving at a limited input, before anything is queued.
            over = self._batch_limit_refusal(prompts)
            if over:
                return json.dumps(over)
            gone = self._collector_refusal(prompts)
            if gone:
                return json.dumps(gone)
            _version = self._version_stage(str((hook or {}).get("hook_node_id") or ""),
                                           prompts, same_round)
            if _version:
                notes.append(f"this round is saved as version v{_version:03d}")
            out_dir = Path(_tempfile.mkdtemp(prefix="agenty_canvas_"))
            paths: list[str] = []
            for i, p in enumerate(prompts):
                fp = out_dir / f"canvas_{i:03d}.json"
                fp.write_text(json.dumps(p), encoding="utf-8")
                # A dry run builds the same files and queues none of them: the
                # graph on disk is the thing being checked, and submitting it is
                # the one step being skipped.
                if not run_now and not self._dry_run:
                    _append(str(fp))
                paths.append(str(fp))
            # Name each variant by the value that makes it different, BEFORE any of
            # it runs — five reference frames are five different things, and one
            # role for the batch cannot say which is which. Applies to the queued
            # path too: same files, same names, whenever they get executed.
            self._name_variants(paths, labels, hook)
            if self._dry_run:
                return self._dry_run_report(paths, prompts, labels, notes, hook)
            if not run_now:
                if self._verbose:
                    print(f"pipeline: apply_canvas_hooks queued {len(paths)} canvas variant(s).")
                return json.dumps({
                    "status": "queued",
                    "count": len(paths),
                    "notes": notes,
                    "variants": self._variant_report(paths, labels),
                    "message": (
                        f"{len(paths)} canvas graph variant(s) queued for execution — "
                        "your work here is done; do NOT call signal_workflow_ready."
                    ),
                })
            return await self._run_canvas_batch(
                paths, notes, labels,
                hook_id=str((hook or {}).get("hook_node_id") or ""))

        @_tool
        async def stop_hook_run(reason: str, question: str = "",
                                keep_queued: bool = False) -> str:
            """STOP this canvas-hook run and hand back to the user.

            Use this when a hook's own directive tells you to stop — e.g. *"if ANY
            reference generation failed, STOP and ask the user for advice"*, "only
            continue if …", "abort if the script is missing X". It is the way to
            obey a conditional stop: the remaining hooks are left untouched and the
            turn ends with your explanation instead of a half-finished pipeline.

            By default it also DISCARDS work queued this turn but not yet run
            (``apply_canvas_hooks`` variants, a signalled workflow, a pending
            keep-live run) — stopping means stopping. If you meant "let what I
            already queued finish, just don't go further", pass
            ``keep_queued=True``. Anything ComfyUI already finished is kept and
            staged either way; a run from an earlier turn cannot be cancelled.

            Note the ordering trap: queued variants execute AFTER your turn, so you
            cannot check their results and then stop on them. To decide based on how
            a generation went, run it with ``apply_canvas_hooks(run_now=True)`` (or
            ``run_workflow_now``) and read the results it returns.

            After calling this, STOP calling tools: write the user a short account of
            what happened, what you did produce, and what you need from them.

            Args:
                reason: What made you stop, concretely — which hook, which step,
                    which failure. This is shown to the user.
                question: Optional. The decision you need from them, phrased as a
                    question ("Re-run the two that failed, or change the prompt?").
                keep_queued: Let already-queued workflows still run at turn end
                    instead of discarding them. Default False (discard).
            """
            reason = str(reason or "").strip()
            if not reason:
                return json.dumps({"error": "give a reason — the user is told why the run stopped."})
            if keep_queued:
                kept = len(_peek_workflow_signal())
                discarded = 0
            else:
                kept = 0
                discarded = len(_get_workflow_signal())   # queued but not yet executed
                self._canvas_keeplive_run = False
            self._hook_run_stopped = {"reason": reason,
                                      "question": str(question or "").strip(),
                                      "discarded": discarded, "kept": kept,
                                      "keep_queued": bool(keep_queued)}
            _push_progress("🛑 Hook run stopped — " + reason)
            if self._verbose:
                print(f"pipeline: stop_hook_run — {reason} (discarded {discarded}, "
                      f"kept {kept} queued workflow(s)).")
            return json.dumps({
                "status": "stopped",
                "reason": reason,
                "discarded_queued_workflows": discarded,
                "kept_queued_workflows": kept,
                "message": (
                    "Run stopped."
                    + (f" {kept} already-queued workflow(s) will still run at turn end."
                       if kept else
                       (f" {discarded} queued workflow(s) were discarded." if discarded
                        else " Nothing was queued."))
                    + " Do NOT call apply_canvas_hooks, run_workflow_now, "
                      "signal_workflow_ready or any other tool now — reply to the user: "
                      "say what stopped it, what you already produced, and ask "
                    + (f'"{question}"' if str(question or "").strip()
                       else "how they want to proceed.")
                ),
            })

        @_tool
        async def halt_for_review(hook_node_id: str, outputs: list | None = None,
                                  question: str = "") -> str:
            """STOP at a review hook and let the user choose what goes on.

            Call this when the chain reaches a hook listed as a **REVIEW HOOK**,
            after the stage before it has RUN (its outputs have to exist — a review
            of nothing is not a review). It collects those outputs into an `agentY
            image collector` node on the user's canvas, wires it into the review
            hook's anchor, and ends the turn with the choice in their hands.

            They then edit that node — remove the ones they don't want, drop in
            their own files, reorder — and reply "continue" or "stop". On continue
            you will be handed what the collector holds AT THAT MOMENT, which is
            not necessarily what you put in it.

            After calling this, STOP calling tools: tell them what the stage made,
            that it is waiting in the collector on their canvas, that they can edit
            it, and ask whether to continue. The stages after the review hook must
            not be run, queued or prepared — that is the entire point of the stop.

            Args:
                hook_node_id: The review hook's id, from the `[CANVAS HOOKS]` block.
                outputs: The files the previous stage produced, as absolute paths.
                    Defaults to everything this turn produced, which is usually right.
                question: Optional. What you want them to decide, in one line
                    ("Which of these five should the video use?").
            """
            from src.utils.canvas_hooks import _is_review as _rev
            from src.utils.canvas_hooks import gated_by_review as _gated
            from src.utils.canvas_patch import push as _push_patch
            from src.utils.review_gate import ReviewHalt

            hid = str(hook_node_id or "").strip()
            branch = self._branch_info()
            if branch:
                # Nobody is reading a branch conversation: the person reviews in
                # the lead's, where every branch's outputs are gathered.
                listed = [str(p) for p in (outputs or []) if str(p or "").strip()] \
                    or [p for p in (self._chain_output_paths
                                    or self._session.current_output_paths or []) if p]
                return json.dumps({
                    "status": "report_to_lead", "hook_node_id": hid, "files": listed,
                    "message": (
                        f"You are branch '{branch.get('name')}' of a pipeline: the user "
                        "reviews in the lead conversation, not here, so there is nothing "
                        "to stop on. END YOUR TURN NOW with a report whose first line is "
                        f"`REVIEW {hid}` and which lists every output of the stage as an "
                        "absolute path (for a written stage: the full text), which round "
                        "this is, and what you changed since the last one. Call no more "
                        "tools. The lead puts it to the user and messages you their "
                        "answer; the stages behind this review stay shut until then."),
                })
            hook = next((h for h in (self._canvas_hooks or [])
                         if str(h.get("hook_node_id")) == hid), None)
            if hook is None:
                return json.dumps({"error": f"no hook {hid} on this canvas — take the id "
                                            "from the [CANVAS HOOKS] block."})
            if not _rev(hook):
                return json.dumps({
                    "error": f"hook {hid} is not a review hook (purpose="
                             f"{hook.get('purpose')!r}). Only a review hook stops the "
                             "chain; to abandon a run for another reason use "
                             "stop_hook_run.",
                })
            files = [str(p) for p in (outputs or []) if str(p or "").strip()]
            if not files:
                files = [p for p in (self._chain_output_paths
                                     or self._session.current_output_paths or []) if p]
            files = list(dict.fromkeys(files))
            # A written stage: the stop is on the text, and there is nothing to
            # collect. Only when the caller named no files - a review hook that
            # follows both a text and an image stage is reviewing the images.
            from src.utils.canvas_hooks import _is_text as _txt
            from src.utils.canvas_hooks import stage_before_review as _stage
            before = _stage(self._canvas_hooks or [], hid)
            by_id = {str(h.get("hook_node_id")): h for h in (self._canvas_hooks or [])}
            text_stage = [i for i in before if _txt(by_id.get(i) or {})]
            written = [i for i in text_stage
                       if i in getattr(self, "_texts_placed", {})
                       or (by_id.get(i) or {}).get("_cached")]
            if text_stage and len(text_stage) == len(before) and not outputs:
                if not written:
                    return json.dumps({
                        "error": f"nothing to review — hook(s) {', '.join(text_stage)} "
                                 "have not been written yet. Write and place the text "
                                 "first (place_canvas_text), THEN halt.",
                    })
                if self._dry_run:
                    return json.dumps({
                        "status": "skipped",
                        "message": (f"DRY RUN — review hook {hid} would stop here on "
                                    "the written text. Not halting: carry on."),
                    })
                question = " ".join(str(question or "").split())[:300]
                waits = __import__("src.utils.canvas_hooks", fromlist=["reviews_before"]
                                   ).reviews_before(self._canvas_hooks or [])
                remaining = sorted((i for i, revs in waits.items() if hid in revs
                                    and not _rev(by_id.get(i) or {})), key=str)
                self._arm_review(ReviewHalt(
                    hook_node_id=hid, question=question, remaining=tuple(remaining),
                    text_hooks=tuple(written)))
                _push_patch({"op": "review_text", "hook_node_id": hid,
                             "text_hooks": written, "question": question})
                _push_progress(f"⏸️ Stopped at review hook {hid} — the text is waiting "
                               "for your continue, or for what you want changed.")
                return json.dumps({
                    "status": "halted", "hook_node_id": hid, "reviewing": "text",
                    "text_hooks": written, "not_run": remaining,
                    "message": (
                        f"Stopped at review hook {hid} on the written text. Do NOT call "
                        "any other tool now — reply to the user: print the text of "
                        f"hook(s) {', '.join(written)} IN FULL (they are approving it, "
                        "so they must be able to read it here), then ask "
                        + (f'"{question}"' if question else
                           "whether to continue with it, or what to change.")
                        + (f" {len(remaining)} later hook(s) were NOT run." if remaining
                           else "")),
                })
            if not files:
                return json.dumps({
                    "error": "nothing to review — the stage before this hook has not "
                             "produced anything yet. Run it first (apply_canvas_hooks "
                             "with run_now=True, or run_workflow_now) so there are real "
                             "outputs to choose from, THEN halt.",
                })
            if self._dry_run:
                # A dry run is checking the logic, and its "outputs" are stand-ins.
                # Halting on them would ask the user to choose between files that
                # do not exist, and would leave a halt armed over a run that never
                # happened. Report the stop and walk on.
                return json.dumps({
                    "status": "skipped",
                    "message": (f"DRY RUN — review hook {hid} would stop here and hand "
                                f"you {len(files)} stand-in output(s) to choose from. "
                                "Not halting: carry on through the rest of the chain so "
                                "the whole logic gets checked."),
                })

            question = " ".join(str(question or "").split())[:300]
            from src.utils.canvas_hooks import reviews_before as _waits_on
            remaining = sorted((i for i, revs in _waits_on(self._canvas_hooks or []).items()
                                if hid in revs and not _rev(by_id.get(i) or {})), key=str)
            collector_key = f"agentY_review_{hid}"
            _halt = ReviewHalt(
                hook_node_id=hid, collector_key=collector_key,
                produced=tuple(files), question=question, remaining=tuple(remaining),
            )
            try:
                # What the collector holds before this halt writes into it: the
                # yardstick for "did the user change it" at resume.
                _before = tuple(str(p) for p in self._review_collector_files(_halt) if p)
            except Exception:  # noqa: BLE001
                _before = None
            self._arm_review(dataclasses.replace(_halt, collector_before=_before))
            _push_patch({
                "op": "review_collector",
                "hook_node_id": hid,
                "collector_key": collector_key,
                "files": files,
                "question": question,
            })
            _push_progress(f"⏸️ Stopped at review hook {hid} — {len(files)} output(s) "
                           "waiting for you on the canvas.")
            # What is being asked about, in front of the person being asked. A
            # stage this conversation ran has shown its outputs already; what a
            # BRANCH made was shown in the branch's conversation, which nobody
            # reads - so the lead asked "which of these?" about pictures the user
            # had never been shown.
            self._show_unseen(files, f"review {hid}")
            # Measured, ordered, and handed over with the halt: this is the moment
            # a choice is being asked for, so it is the moment a ranking is worth
            # anything. It never decides — the collector does — but "4 and 7 are
            # the softest of these" is a thing the user cannot see at thumbnail
            # size and we can.
            ranking = []
            try:
                from src.utils.fitness import rank_files
                ranking = rank_files(files)
            except Exception as exc:  # noqa: BLE001
                if self._verbose:
                    print(f"pipeline: could not rank the review outputs ({exc})")
            if self._verbose:
                print(f"pipeline: halt_for_review at hook {hid} with {len(files)} "
                      f"output(s); gated hooks {remaining or 'none'}.")
            return json.dumps({
                "status": "halted",
                "hook_node_id": hid,
                "collected": len(files),
                "files": files,
                "not_run": remaining,
                "quality_ranking": ranking,
                "about_the_ranking": (
                    "Measured from the files, best first, 0-1. A RANKING aid only "
                    "— never a verdict, and never a reason to drop one for them. "
                    "Mention it only where it helps them choose."
                ) if ranking else "",
                "message": (
                    # Deliberately does NOT claim the node was placed or wired:
                    # this runs on the server and the node is created in the
                    # BROWSER, moments later and possibly not at all. Saying so
                    # here is how the agent came to tell a user their collector
                    # was on the canvas beside the hook when it was not.
                    f"Stopped at review hook {hid}. {len(files)} output(s) were "
                    "sent to the user's canvas to be collected into an 'agentY "
                    "image collector' node. The panel reports what actually "
                    "happened to it — do not describe its position or wiring "
                    "yourself, and do not claim it is wired into the hook. "
                    + (f"{len(remaining)} later hook(s) were NOT run. " if remaining
                       else "")
                    + "Do NOT call apply_canvas_hooks, run_workflow_now, "
                      "signal_workflow_ready or any other tool now — reply to the user: "
                      "say what was produced, that it is waiting in that collector and "
                      "they can remove or replace rows before continuing, and ask "
                    + (f'"{question}"' if question
                       else "whether to continue with them or stop.")
                ),
            })

        @_tool
        async def release_review(hook_node_id: str, user_said: str) -> str:
            """Lift a review stop because the user has said to go on.

            A `[REVIEW HALT]` block that does not already say the user continued
            means their message was not recognised as a plain "continue". If it IS
            their go-ahead - "Approved - proceed", "ja, weiter", "that one, go" -
            call this with their own words and the stages behind the hook open.

            It also opens a review hook that is merely IN THE WAY with no stop
            standing - a tool refused because a stage stands behind an unanswered
            review, and the user's message approves that work outright ("the
            screenplay is approved, continue").

            Only ever on the user's say-so in THIS turn's message. Not because the
            work looks good to you, not on an approval from an earlier message, and
            never for a stop you raised in this same turn. A message that asks for
            a change is not a go-ahead, even if it sounds pleased: make the change
            and ask again. If they approve AND ask for a change, lift the stop and
            apply the change to what goes on.

            Args:
                hook_node_id: The review hook the chain is stopped at.
                user_said: The user's words of approval, quoted exactly from their
                    message this turn.
            """
            from src.utils.canvas_patch import push as _push_patch
            from src.utils.review_gate import release_check

            hid = str(hook_node_id or "").strip()
            heard = self._users_words()
            if not heard.strip():
                # This turn was started by branches reporting back, and the user
                # has said nothing in it. What a branch wrote is not their
                # decision, however much it reads like one.
                return json.dumps({
                    "error": "not lifted - this turn was started by a branch report, not "
                             "by the user, and they have said nothing in it. Only the "
                             "user's own message can answer a review: put the outputs to "
                             "them (halt_for_review) and end the turn."})
            halt = getattr(self, "_review_halt", None)
            other = next((h for h in getattr(self, "_review_others", [])
                          if str(h.hook_node_id) == hid), None)
            if other is not None and hid not in self._review_released \
                    and self._review_reply_initial != "continue":
                # One of several stops standing: this one is answered, the rest stay.
                from src.utils.review_gate import quote_check as _quote
                why = _quote(user_said, heard)
                if why:
                    return json.dumps({"error": "not lifted - " + why})
                self._review_released.add(hid)
                passed = list(getattr(self._session, "reviews_passed", None) or [])
                self._session.reviews_passed = list(dict.fromkeys(passed + [hid]))
                self._ledger_approve(other)
                files, where = self._review_goes_on(other)
                return json.dumps({
                    "status": "lifted", "hook_node_id": hid,
                    "still_standing": self._standing_review_ids(),
                    "files": files,
                    "message": (f"Review hook {hid} is answered. "
                                + ("The text stands as it is now." if other.is_text() else
                                   f"What goes on is {where}: the {len(files)} file(s) in "
                                   "`files`, in that order. That is settled.")
                                + " The other stops listed in `still_standing` are "
                                  "untouched."),
                })
            if halt is not None and self._review_reply == "continue":
                return json.dumps({"status": "already_lifted", "hook_node_id": halt.hook_node_id,
                                   "message": "The stop is already lifted - carry on."})
            if halt is None and self._review_armed is None:
                # No stop is standing, but a review hook can still be in the way:
                # the user approves the work outright ("the screenplay is approved,
                # continue") without a stop ever having been put to them this run.
                # Their words open it just the same - held to the same quote.
                from src.utils.canvas_hooks import _is_review as _rev
                from src.utils.review_gate import ReviewHalt as _RH
                from src.utils.review_gate import quote_check
                hook = next((h for h in (self._canvas_hooks or [])
                             if str(h.get("hook_node_id")) == hid), None)
                passed = [str(i) for i in (getattr(self._session, "reviews_passed", None) or [])]
                if hook is None or not _rev(hook):
                    return json.dumps({"error": f"not lifted - hook {hid} is not a review "
                                                "hook on this canvas."})
                if hid in passed:
                    return json.dumps({"status": "already_lifted", "hook_node_id": hid,
                                       "message": "That review is already answered - carry on."})
                why = quote_check(user_said, heard)
                if why:
                    return json.dumps({"error": "not lifted - " + why})
                self._session.reviews_passed = list(dict.fromkeys(passed + [hid]))
                # No stop was standing, so there is no collector to read: what
                # goes on is what the stage before it made.
                _stages = self._ledger_stages_of(hid)
                _made = []
                for _sid in _stages:
                    _made += list((self._ledger("stage", _sid) or {}).get("outputs") or [])
                self._ledger("approved", hid, _stages, _made)
                return json.dumps({
                    "status": "lifted", "hook_node_id": hid,
                    "message": (f"Review hook {hid} is answered on the user's words. "
                                "Carry on with the stages behind it, up to the next "
                                "review hook."),
                })
            why = release_check(halt, self._review_armed is not None, user_said, heard)
            if not why and hid and hid != str(halt.hook_node_id):
                why = (f"the chain is stopped at review hook(s) "
                       f"{', '.join(self._standing_review_ids())}, not {hid}.")
            if why:
                return json.dumps({"error": "not lifted - " + why})
            self._review_reply = "continue"
            self._review_released.add(str(halt.hook_node_id))
            passed = list(getattr(self._session, "reviews_passed", None) or [])
            passed.append(str(halt.hook_node_id))
            self._session.reviews_passed = list(dict.fromkeys(passed))
            self._ledger_approve(halt)
            if not self._standing_review_ids():
                # Only when nothing is left standing: the panel reads this as
                # "the run is no longer waiting on you".
                _push_patch({"op": "review_released", "answer": "continue",
                             "hook_node_id": halt.hook_node_id, "text": halt.is_text()})
            try:
                self._record_review_preference(getattr(self, "_review_user_text", ""))
            except Exception:  # noqa: BLE001
                pass
            if halt.is_text():
                now = ("The text stands as it is now; the stages behind the hook read "
                       "it from there.")
            else:
                files, where = self._review_goes_on(halt)
                now = (f"What goes on is {where}: {len(files)} file(s), in this order, "
                       "and that is settled: " + json.dumps(files))
            return json.dumps({
                "status": "lifted", "hook_node_id": halt.hook_node_id,
                "open_now": list(halt.remaining),
                "message": (f"Review hook {halt.hook_node_id} is answered. {now} Carry "
                            "on with the stages behind it, up to the next review hook."),
            })

        @_tool
        async def run_workflow_now(workflow_path: str, confirm_cost: bool = False) -> str:
            """Run a validated workflow NOW (synchronously) and return its output paths.

            Use this ONLY to CHAIN stages — when you need one workflow's OUTPUT as
            the INPUT to the next (a canvas hook chain, or any
            generate-then-transform pipeline like upscale→animate). Unlike
            ``signal_workflow_ready`` (which defers execution to the end of the
            turn and can't feed a later stage), this submits the workflow now,
            waits for ComfyUI to finish, stages the results onto the canvas, and
            returns the absolute output file paths — so you can ``upload_image`` one
            and bind it to the next stage's loader, then run that stage.

            For a single, terminal generation use ``signal_workflow_ready`` instead;
            do NOT also signal a workflow you already ran here.

            Paid (partner) nodes show their price first: a graph at or above the
            confirmation level (default $1) is refused with ``error_kind:
            confirm_cost`` and its estimate - tell the user the price, ask, and run
            again with ``confirm_cost=True`` only after a yes. A graph the credit
            balance cannot cover is refused as ``insufficient_credits``. The result
            carries ``estimate_usd`` and, once a paid run is done, ``partner_cost_usd``.

            Args:
                workflow_path: Absolute path to a validated workflow JSON file
                    (assemble + validate it first, exactly as for signalling).
                confirm_cost: True only once the user has agreed to the estimated cost.
            """
            from src.executor import execute_workflow as _execute_workflow
            from src.executor import NO_OUTPUT_MARKER as _NO_OUTPUT_MARKER
            from agenty_core import partner_credits as _credits
            from src.utils import partner_cost_host as _pch

            if self._hook_run_stopped:
                return json.dumps({
                    "error": "this hook run was stopped ("
                             + str(self._hook_run_stopped.get("reason", "")) + ") — "
                             "nothing more runs this turn. Reply to the user instead.",
                })
            # Runs here and now, so a review halt does not shut it: this is the
            # tool a revision during the stop is made of. Advancing the chain is
            # what waits for a continue (see _review_gate_refusal).
            gate = self._plan_gate_refusal() or self._review_gate_refusal(inline=True)
            if gate:
                return json.dumps(gate)
            # One stage of a chain: tag its outputs with whatever this turn is for,
            # so the file that feeds the next stage carries its own description.
            hooks = [h for h in (self._canvas_hooks or []) if isinstance(h, dict)]
            _only = hooks[0] if len(hooks) == 1 else None
            self._tag_run_outputs(_only)
            if self._dry_run:
                return self._dry_run_one(workflow_path, _only)
            # A workflow this conversation put into the open graph is run as it is
            # on the canvas now. The file is what was inserted; every change since
            # (a new size, another prompt) was made on the canvas, and running the
            # file would render the old settings while the canvas shows the new.
            workflow_path, _from_canvas = self._canvas_version_of(workflow_path)
            if _from_canvas:
                _push_progress("▶ Running it as it is on the canvas now (not the file it was built from).")
            base = self._session.current_output_paths
            before = len(base)
            brief = self._last_brainbriefing_json or "{}"
            # Price first, while the agent still has the turn to ask the user.
            refusal = await asyncio.to_thread(_pch.gate, [workflow_path], confirm_cost)
            if refusal:
                return json.dumps({**refusal, "workflow_path": workflow_path})
            _estimate = await asyncio.to_thread(_pch.estimate_of, [workflow_path])
            _spent_before = _credits.turn_total()
            _why_empty = ""
            import time as _time_mod
            _run_started = _time_mod.time()
            try:
                async for _line in _execute_workflow(
                    workflow_path, brief, user_message="", verbose=self._verbose,
                    collected_paths=base, qa_briefing=self._qa_briefing,
                ):
                    if isinstance(_line, str) and _line.startswith("❌"):
                        _why_empty = _line.lstrip("❌ ").strip()
                    elif isinstance(_line, str) and _NO_OUTPUT_MARKER in _line:
                        _why_empty = _line.split(_NO_OUTPUT_MARKER, 1)[1].strip()
                    # Surface each executor line in the chat panel too — this runs
                    # inside a tool call, so the pipeline's own event loop isn't
                    # draining meanwhile; the progress buffer (drained live by the
                    # server pump) is what carries it to the panel instead of the
                    # CLI only.
                    _push_progress(str(_line))
                    if self._verbose:
                        print(f"[run_workflow_now] {_line}")
            except _credits.CostGateError as gate_err:
                return json.dumps({**gate_err.payload(), "workflow_path": workflow_path})
            except Exception as exc:  # noqa: BLE001
                return json.dumps({"error": f"execution failed: {exc}"})
            new = list(base[before:])
            # Preserve these past the end-of-turn current_output_paths reset so
            # they're still staged onto the canvas.
            self._chain_output_paths.extend(new)
            products = self._record_hook_products(
                str((_only or {}).get("hook_node_id") or ""), new)
            if self._verbose:
                print(f"pipeline: run_workflow_now produced {len(new)} output(s).")
            # Saved results first, previews and cached files said for what they are
            # (src/utils/run_outputs.py: the promo run judged a cached preview of
            # its own input four times).
            from src.utils import run_outputs as _ro
            _rows = _ro.describe(new, _run_started)
            _ro_note = _ro.note(_rows)
            result = {
                "status": "done",
                "outputs": [r["path"] for r in _rows],
                "output_files": _rows,
                "message": (
                    f"{len(new)} output(s) produced and staged onto the canvas. To "
                    "chain: upload_image one of these paths and bind it to the next "
                    "stage's loader, then run that stage."
                    + (" " + _ro_note if _ro_note else "")
                    + self._products_note(products)
                ) if new else ("Workflow ran but produced no output files"
                               + (": " + _why_empty if _why_empty else ".")),
            }
            if not new and _why_empty:
                result["status"] = "no_outputs"
                result["reason"] = _why_empty
                if _why_empty.startswith("ComfyUI stopped"):
                    # ComfyUI died / hung mid-run: the reason already names any
                    # partial (possibly truncated) file. Say it is not a retry case.
                    result["status"] = "comfyui_stopped"
                    result["message"] = _why_empty
            if products.get("waiting"):
                result["products_for"] = products["waiting"]
            if _estimate:
                result["estimate_usd"] = _estimate
                _spent = round(_credits.turn_total() - _spent_before, 4)
                if _spent > 0:
                    result["partner_cost_usd"] = _spent
            return json.dumps(result)

        @_tool
        async def run_variants(workflow_path: str, variants: list, run: bool = True,
                               confirm_cost: bool = False) -> str:
            """Make and run N independent variants of ONE workflow in a single call.

            "Give me 4 versions", "try three lightings", "the same shot for each of
            these prompts / seeds / images": ONE call duplicates the workflow N times
            (fresh seeds), patches each copy with its own overrides, validates them
            and queues them ALL together - instead of duplicate -> update -> run once
            per variant (16 steps for 4 variants, each replaying the conversation).
            Outputs come back per variant and are staged on the canvas like
            ``run_workflow_now``'s. Use it whenever the variants do not depend on each
            other; chain stages (one result feeds the next) still use ``run_workflow_now``.

            ``variants``: a list of objects, e.g.
            ``[{"label": "warm", "set": {"6.text": "a warm lamp"}},
              {"label": "cold", "set": {"6.text": "a cold lamp", "12.image": "b.png"}}]``.
            ``set`` keys are ``<node id>.<input name>``; the full shape of
            ``update_workflow`` works too (``patches`` / ``add_nodes`` /
            ``remove_nodes``). ``{}`` is a fresh-seeded copy ("4 takes"). Up to 24.
            A variant that fails validation is reported and skipped; the rest run.

            Runs now: do NOT also signal the files. ``run=False`` only builds and
            validates (returns each ``workflow_path``).

            Args:
                workflow_path: Path of the validated base workflow.
                variants: List of variant objects.
                run: False to build and validate only.
                confirm_cost: True only once the user has agreed to the estimated cost.
                    With paid (partner) nodes the variants' prices are added up; at or
                    above the confirmation level (default $1) the call is refused with
                    ``error_kind: confirm_cost`` and the estimate until the user said yes.
            """
            from agenty_core.tools.variants import prepare_variants as _prepare_variants
            from src.utils import partner_cost_host as _pch
            from src.executor import execute_workflow as _execute_workflow

            if self._hook_run_stopped:
                return json.dumps({"error": "this hook run was stopped ("
                                            + str(self._hook_run_stopped.get("reason", "")) + ") - nothing more runs "
                                            "this turn. Reply to the user instead."})
            prepared = await asyncio.to_thread(_prepare_variants, workflow_path, variants)
            ready = list(prepared.get("ready") or [])
            if prepared.get("status") == "error" or not run or not ready:
                return json.dumps({**prepared, "ran": False})
            gate = self._plan_gate_refusal() or self._review_gate_refusal(inline=True)
            if gate:
                return json.dumps(gate)
            # Ten cheap paid variants are one expensive decision: the gate judges the sum.
            refusal = await asyncio.to_thread(_pch.gate, ready, confirm_cost)
            if refusal:
                return json.dumps({**prepared, **refusal, "ran": False})
            _estimate = await asyncio.to_thread(_pch.estimate_of, ready)
            if _estimate:
                prepared["estimate_usd"] = _estimate
            hooks = [h for h in (self._canvas_hooks or []) if isinstance(h, dict)]
            _only = hooks[0] if len(hooks) == 1 else None
            self._tag_run_outputs(_only)
            if self._dry_run:
                return json.dumps({**prepared, "ran": False,
                                   "dry_run": [self._dry_run_one(p, _only) for p in ready]})
            brief = self._last_brainbriefing_json or "{}"
            label_of = {v["workflow_path"]: v["label"] for v in prepared["variants"]}
            _push_progress(f"▶ Running {len(ready)} variants together.")

            async def _one(path: str):
                got: list = []
                try:
                    async for _line in _execute_workflow(path, brief, user_message="", verbose=self._verbose,
                                                         collected_paths=got, qa_briefing=self._qa_briefing):
                        _push_progress(f"[{label_of.get(path, 'variant')}] {_line}")
                except Exception as exc:  # noqa: BLE001
                    return path, got, f"{type(exc).__name__}: {exc}"
                return path, got, None

            results = await asyncio.gather(*[_one(p) for p in ready])
            errors = {}
            for path, got, err in results:
                for v in prepared["variants"]:
                    if v["workflow_path"] == path:
                        v["outputs"] = list(got)
                        if err:
                            v["run_error"] = err
                if err:
                    errors[label_of.get(path, path)] = err
            new = [f for _p, got, _e in results for f in got]
            self._session.current_output_paths.extend(new)
            self._chain_output_paths.extend(new)
            self._record_hook_products(str((_only or {}).get("hook_node_id") or ""), new)
            return json.dumps({**prepared, "ran": True, "outputs": new, **({"errors": errors} if errors else {}),
                               "message": f"{len(new)} output(s) from {len(ready)} variants, staged onto the canvas."})

        @_tool
        async def partner_run(node_type: str, inputs: dict | None = None, settings: dict | None = None,
                              save: str = "auto", name: str = "", run: bool = True,
                              confirm_cost: bool = False) -> str:
            """Build and run ONE partner (API) node directly - no template search.

            THE route when the request names a partner model or node: Seedance,
            Kling, GPT Image, Nano Banana / Gemini image, Ideogram, Meshy, Veo,
            Runway ... Read the node's own schema, load the files, wire them to
            the right slots, add the save node, validate, run - in this ONE call
            (the outputs are staged like any render's). Do not search templates, call
            prepare_workflow or hand-build the graph for such a request.

            ``node_type``: the class name (``ByteDance2FirstLastFrameNode``) or the
            name you know it by ("Seedance 2.5 first last frame", "GPT Image 2",
            "Nano Banana"); an ambiguous name returns candidates and builds nothing.

            ``inputs``: FILE slots -> path, or a list of paths for a slot group:
            ``{"first_frame": "D:/shots/a.png"}``,
            ``{"model.reference_images": ["a.png", "b.png"], "model.reference_videos": "m.mp4"}``
            (a group fills image_1, image_2 ... in order).

            ``settings``: everything else - ``prompt``, ``model`` (a dynamic combo;
            its option decides which other settings exist, e.g. "Seedance 2.5"),
            ``resolution``, ``duration``, ``generate_audio``, ``seed`` ... A bare
            name works when unambiguous (``resolution`` for ``model.resolution``).
            A value the node does not offer is an error listing the options - read
            it and call again; nothing is changed silently.

            ``save``: "image" | "video" | "auto" (by what the node outputs).
            ``name``: short name for the output files. ``run=False`` only builds
            and validates (returns ``workflow_path``).

            Runs on the user's partner credits: once per request, never to test.
            The price shows before it runs (``estimate_usd``; ``run=False`` returns
            it without running). At or above the confirmation level (default $1) the
            run is refused with ``error_kind: confirm_cost`` and the estimate: tell
            the user the price, ask, and call again with ``confirm_cost=True`` only
            after a yes. A run the balance cannot cover is ``insufficient_credits``.
            A finished run reports ``partner_cost_usd`` (what it really cost).
            It runs now (like ``run_workflow_now``): do not ALSO signal the file.
            When a hook chain or review gate stands, the same gates apply.

            Args:
                node_type: Node class name or display name.
                inputs: ``{slot: file path | [paths]}`` for image / video / audio inputs.
                settings: ``{name: value}`` for prompt and every widget.
                save: "image", "video" or "auto".
                name: Short name for the output files.
                run: False to build and validate only.
                confirm_cost: True only once the user has agreed to the estimated cost.
            """
            from agenty_core.tools.partner_run import prepare_partner_workflow as _prepare
            from src.utils import partner_cost_host as _pch

            prepared = await asyncio.to_thread(_prepare, node_type, inputs, settings, save, name)
            if prepared.get("status") != "ready":
                return json.dumps(prepared)
            _estimate = await asyncio.to_thread(_pch.estimate_of, [prepared["workflow_path"]])
            if _estimate:
                prepared["estimate_usd"] = _estimate
            if not run:
                return json.dumps({**prepared, "ran": False})
            _push_progress(f"▶ {prepared.get('node')}: built "
                           f"({len(prepared.get('loaders') or [])} file input(s)); running.")
            ran = await run_workflow_now(workflow_path=prepared["workflow_path"], confirm_cost=confirm_cost)
            try:
                ran = json.loads(ran)
            except (TypeError, ValueError):
                ran = {"result": ran}
            # a partner job that ran clean is kept as a machine-local template (see
            # src/utils/local_templates_hook.py); its words are what a later request matches on
            try:
                if isinstance(ran, dict) and ran.get("outputs") and not self._dry_run:
                    from src.utils import local_templates_hook as _lth
                    _words = " ".join(str(x) for x in (
                        prepared.get("node"), name, (settings or {}).get("model") if isinstance(settings, dict) else "",
                        (settings or {}).get("prompt") if isinstance(settings, dict) else "") if x)
                    if await asyncio.to_thread(_lth.record, prepared["workflow_path"], _words, ran["outputs"]):
                        self._catalog_names_cache = None
            except Exception:  # noqa: BLE001
                pass
            return json.dumps({**prepared, "ran": True, "run": ran})

        @_tool
        async def add_canvas_workflow(name: str, description: str = "") -> str:
            """Save the workflow currently open in the ComfyUI canvas as a custom template.

            Use when the user asks to add / save the graph they have open in the
            canvas (e.g. "add the workflow open in the canvas", "save this graph
            as a template"). The on-canvas graph is captured automatically each
            turn; this registers it in the custom-template corpus exactly as if
            the user had added a JSON file, and regenerates the recipe database so
            the new template is immediately usable. Hook nodes are stripped out.

            Args:
                name: A short template name (filename-safe stem, no spaces/slashes).
                description: One line for the template catalog — write it. Only its
                    first sentence (60 characters) is shown when a template is
                    picked, so lead with the operation and the model:
                    ``[Local|API] <operation> via <model or key nodes>. <inputs> ->
                    <outputs>. <what it is for>.`` e.g. "[Local] Image-to-video via
                    Wan 2.2 14B. 1 image + prompt -> 1 video. Two-stage high/low
                    noise sampling with the 4-step LoRA." Auto-generated if omitted.
            """
            base = getattr(self, "_canvas_base_prompt", None)
            if not base:
                return json.dumps({
                    "error": "no workflow is open in the canvas this turn — ask the user to "
                             "open a graph in ComfyUI, then try again."
                })
            try:
                from src.utils.workflow_admin import register_workflow, format_recipe_counts
                res = await asyncio.to_thread(register_workflow, dict(base), name,
                                              description=description)
                return json.dumps({
                    "status": "added",
                    "name": res["name"],
                    "template_file": res["template_file"],
                    "description": res["description"] or (
                        "(none could be written — the catalog shows one derived from "
                        "the graph; call again with `description` to set it)"),
                    "recipes": res["recipes"],
                    "message": (f"Canvas workflow saved as '{res['name']}'. "
                                f"{format_recipe_counts(res['recipes'])}."),
                })
            except Exception as exc:  # noqa: BLE001
                return json.dumps({"error": str(exc)})

        @_tool
        async def delete_canvas_nodes(node_ids: list, reason: str = "") -> str:
            """Remove node(s) from the user's canvas. The one edit that destroys.

            Use when the user asks for a node to go — "delete the upscaler", "get
            rid of those two loaders", "remove the node you just added". Give the
            ids from the `[CANVAS GRAPH]` block.

            Check what you are deleting first. The result tells you what each node
            actually was and which inputs elsewhere lose their feed; say both back
            to the user, because a graph that stops running because an input
            silently emptied is worse than the node still being there. If deleting
            would orphan something they did not mention, say so BEFORE you do it
            and let them decide — this is not the tool to be brisk with.

            The user can undo it with Ctrl+Z on the canvas.

            Args:
                node_ids: Ids to remove, e.g. ``["12", "13"]``. Only nodes on the
                    canvas; the whole graph if `[CANVAS GRAPH]` is present,
                    otherwise only nodes the user has selected.
                reason: One line on why, shown to the user with the result.
            """
            _held = self._canvas_lease_refusal()
            if _held:
                return _held
            from src.utils.canvas_patch import push as _push_patch
            from src.utils.canvas_view import deletion_impact

            ids = [str(n).strip() for n in (node_ids or []) if str(n).strip()]
            ids = list(dict.fromkeys(ids))
            if not ids:
                return json.dumps({"error": "give at least one node id to delete."})
            if len(ids) > _MAX_CANVAS_DELETE:
                return json.dumps({
                    "error": f"{len(ids)} nodes at once is more than this tool will "
                             f"delete ({_MAX_CANVAS_DELETE}).",
                    "what_to_do": ("If they really want the graph cleared, say so and "
                                   "let them do it — Ctrl+A, Delete is one gesture and "
                                   "it is theirs to make."),
                })
            # Selection-only mode restricts deleting exactly as it restricts editing.
            if not self._canvas_full_graph():
                selected = {str(n.get("id")) for n in (self._canvas_selection or [])}
                outside = [n for n in ids if n not in selected]
                if outside:
                    return json.dumps({
                        "error": f"node(s) {', '.join(outside)} are not in the current "
                                 f"canvas selection, so they cannot be deleted.",
                        "what_to_do": "Ask the user to select what they want removed.",
                    })
            impact = deletion_impact(getattr(self, "_canvas_graph", None), ids)
            if impact["missing"] and not impact["found"]:
                return json.dumps({
                    "error": f"no node(s) {', '.join(impact['missing'])} on the canvas.",
                    "what_to_do": "Take the ids from the [CANVAS GRAPH] block.",
                })
            # The one node that must not go while it is being used: a live review
            # halt's ballot IS the user's pending choice, and deleting it throws
            # that away with nothing to recover it from.
            ballot = str((self._review_collector() or {}).get("node_id") or "")
            if ballot and ballot in ids:
                return json.dumps({
                    "error": f"node {ballot} is the review collector this run is "
                             f"stopped on — deleting it discards the choice the user "
                             f"is in the middle of making.",
                    "what_to_do": ("If they want the run abandoned, that is `stop`, "
                                   "not deleting the node."),
                })
            _patch = {"op": "delete_nodes", "node_ids": [n["node_id"] for n in impact["found"]],
                      "reason": str(reason or "").strip()}
            _pid = _push_patch(_patch)
            _bad = await _patch_unconfirmed(_pid)
            if _bad:
                return json.dumps(_bad)
            self._canvas_note_patch(_patch)
            names = ", ".join(f"#{n['node_id']} {n['class_type']}"
                              + (f' "{n["title"]}"' if n["title"] else "")
                              for n in impact["found"])
            _push_progress(f"🗑️ Removed {len(impact['found'])} node(s): {names}")
            out = {
                "status": "deleted",
                "deleted": impact["found"],
                "count": len(impact["found"]),
                "orphaned_inputs": impact["orphaned"],
                "message": (f"Removed {names}. The user can undo with Ctrl+Z."),
            }
            if impact["missing"]:
                out["not_found"] = impact["missing"]
            if impact["orphaned"]:
                out["message"] += (
                    f" {len(impact['orphaned'])} input(s) elsewhere lost their feed "
                    f"and the graph will not run until they are rewired — say which, "
                    f"by node and input name.")
            return json.dumps(out)

        @_tool
        async def replace_canvas_node(node_id: str, class_type: str, params: dict | str | None = None,
                                      wires: dict | str | None = None, reason: str = "") -> str:
            """Put a node of another type IN PLACE of one on the user's canvas - same
            spot, same id, its wires carried over. One call; this is THE way to swap.

            For "use Seedream instead of the GPT Image node", "swap the sampler for
            KSamplerAdvanced", "replace the loader with a GGUF loader". Do not build a
            new workflow for it and do not add + wire + delete by hand.

            Wires into the old node go to the new input of the same name, else to the
            first free input of the same type; wires out leave the new node's output
            of the same type. Values the new node also has (seed, prompt text, a size
            it offers) are kept; the rest are listed as dropped. If a wire has nowhere
            to go, nothing changes and the answer lists the new node's inputs: send
            again with ``wires`` saying where it goes. Ctrl+Z undoes the whole swap.

            Args:
                node_id: The node to replace, from `[CANVAS GRAPH]`.
                class_type: The new node's type, e.g. ``"ByteDanceSeedreamNode"``.
                    Unsure of the name? ``get_node_schema`` / ``search_nodes`` first.
                params: Values to set on the new node, e.g.
                    ``{"model": "seedream 5.0 lite", "size_preset": "2560x1440 (16:9)"}``.
                wires: Only when the answer asks: old input name -> new input name,
                    e.g. ``{"images": "image"}``; ``""`` leaves that wire behind.
                reason: One line on why, shown to the user.
            """
            _held = self._canvas_lease_refusal()
            if _held:
                return _held
            from src.utils import canvas_edit as _ce
            from src.utils.canvas_patch import push as _push_patch

            def _obj(v, what):
                if v is None or v == "":
                    return {}, None
                if isinstance(v, str):
                    try:
                        v = json.loads(v)
                    except Exception:  # noqa: BLE001
                        return None, f"{what} is text that is not valid JSON - send an object."
                return (v, None) if isinstance(v, dict) else (None, f"{what} must be an object.")

            params, err1 = _obj(params, "params")
            wires, err2 = _obj(wires, "wires")
            if err1 or err2:
                return json.dumps({"status": "rejected", "errors": [e for e in (err1, err2) if e],
                                   "note": "Nothing was changed."})
            nid = str(node_id or "").strip().lstrip("#")
            graph = getattr(self, "_canvas_graph", None)
            if not isinstance(graph, dict) or not graph:
                return json.dumps({"error": _no_graph_msg()})
            if not self._canvas_full_graph():
                selected = {str(n.get("id")) for n in (self._canvas_selection or [])}
                if nid not in selected:
                    return json.dumps({
                        "error": f"node {nid} is not in the current canvas selection, so it cannot be replaced.",
                        "what_to_do": "Ask the user to select the node to replace."})
            ballot = str((self._review_collector() or {}).get("node_id") or "")
            if ballot and ballot == nid:
                return json.dumps({"error": f"node {nid} is the review collector this run is stopped on.",
                                   "what_to_do": "Replacing it would discard the choice the user is making."})
            schemas = _CanvasSchemas()
            old_cls = (graph.get(nid) or {}).get("class_type")
            got = _ce.replacement_ops(graph, nid, str(class_type or "").strip(), schemas, params, wires)
            res = _ce.plan(graph, got["ops"], schemas) if got["ok"] else {"ok": False, "errors": got["errors"]}
            if not res["ok"]:
                self._canvas_edit_rejected = list(res["errors"])[:8]
                return json.dumps({"status": "rejected", "errors": res["errors"],
                                   "note": "Nothing was changed. Fix these and call again."})
            self._canvas_edit_rejected = None
            self._canvas_graph = res["graph"]
            why = str(reason or "").strip() or f"#{nid} {old_cls} → {class_type}"
            _pid = _push_patch({"op": "edit_graph", "ops": res["ops"], "reason": why})
            _bad = await _patch_unconfirmed(_pid)
            if _bad:
                self._canvas_graph = graph
                return json.dumps(_bad)
            self._canvas_edits = (getattr(self, "_canvas_edits", None) or []) + [
                f"replaced #{nid} {old_cls} with {class_type}"]
            _seen = set(getattr(self, "_canvas_touched", None) or ()) | set(res["touched"])
            self._canvas_touched = {n for n in _seen if n in res["graph"]}
            unwired = _ce.unwired_required(res["graph"], nid, schemas)
            self._canvas_unwired = {n: u for n in sorted(self._canvas_touched)
                                    for u in [_ce.unwired_required(res["graph"], n, schemas)] if u}
            _push_progress(f"🔁 Replaced #{nid} {old_cls} with {class_type}")
            out = {"status": "replaced", "node_id": nid, "was": old_cls, "now": class_type,
                   "wired_in": got["wired_in"], "wired_out": got["wired_out"],
                   "values_kept": got["carried"],
                   "values": {k: v for k, v in res["graph"][nid]["inputs"].items() if not _ce._is_link(v)},
                   "message": (f"#{nid} is now {class_type}, in the same place with the same wires. "
                               "The user can undo with Ctrl+Z. Nothing was run.")}
            if got["dropped_values"]:
                out["values_dropped"] = got["dropped_values"]
            if got["left_behind"]:
                out["wires_left_behind"] = got["left_behind"]
            if unwired:
                out["status"] = "replaced_incomplete"
                out["still_unwired"] = unwired
                hints = _ce.wire_candidates(res["graph"], nid, schemas)
                if hints:
                    out["wire_from"] = hints
                out["message"] += (" But required inputs in still_unwired have no feed and the graph "
                                   "will not run: connect them now with edit_canvas_graph.")
            return json.dumps(out)

        @_tool
        async def edit_canvas_graph(ops: list | str, reason: str = "", group_name: str = "") -> str:
            """Change the STRUCTURE of the graph open on the canvas: add nodes and wire them.

            The edit for anything values alone can't do — "add a hires-fix pass",
            "preview instead of saving", "upscale before the save", "put a LoRA
            between the loader and the sampler". It lands on the live graph at once
            (Ctrl+Z undoes it) and does NOT queue it. Do this yourself; never hand
            the user wiring instructions to carry out by hand.

            ``ops`` is a list applied in order, all or nothing:

            * ``{"op": "add", "class_type": "LatentUpscaleBy", "ref": "up",
              "params": {"scale_by": 1.5}, "near": "5"}`` — a new node; ``ref`` is
              a name later ops in this call use for it; ``params`` sets widget
              values (the rest keep their defaults); ``near`` places it beside a node.
            * ``{"op": "connect", "from": "5", "output": 0, "to": "up",
              "input": "samples"}`` — wire an output (slot index, or its name or
              type, e.g. "LATENT") into a named input. Replaces what that input had.
            * ``{"op": "disconnect", "node": "6", "input": "samples"}`` — cut a wire.

            Ids are those in `[CANVAS GRAPH]`, or a ``ref`` from this call. Every op
            is checked against the node's real inputs and outputs first; if any is
            wrong, nothing changes and the errors say what to fix. Remove nodes with
            ``delete_canvas_nodes``, set values on existing nodes with
            ``set_canvas_node_params``.

            The result gives each new node's id and lists any required input still
            unwired — a graph with one of those will not run, so finish the wiring.

            Two or more new nodes are laid out together in a group box on the canvas.

            Args:
                ops: The operations, as above.
                reason: One line on what the edit does, shown to the user.
                group_name: The title of that group box: ONE or TWO words saying
                    what the nodes do ("Upscale", "Face fix", "Hires pass").
                    Longer names are cut to two words; leave it empty and the
                    box is numbered agent_1, agent_2, ...
            """
            _held = self._canvas_lease_refusal()
            if _held:
                return _held
            from src.utils import canvas_edit as _ce
            from src.utils.canvas_patch import push as _push_patch

            # The list sometimes arrives as its own JSON text. That is the same
            # edit; refusing it only costs a call (three, in one measured turn).
            if isinstance(ops, str):
                try:
                    ops = json.loads(ops)
                except Exception:  # noqa: BLE001
                    return json.dumps({"status": "rejected", "errors": [
                        "ops is text that is not valid JSON. Send a list of operations."],
                        "note": "Nothing was changed."})
            if isinstance(ops, dict):
                ops = [ops]
            if not isinstance(ops, list):
                return json.dumps({"status": "rejected", "errors": ["ops must be a list of operations."],
                                   "note": "Nothing was changed."})
            graph = getattr(self, "_canvas_graph", None)
            # An empty canvas is a canvas: a hook pipeline is built from nothing,
            # out of agentY's own nodes. Anything else needs a graph to edit.
            _pipeline_nodes = {"AgentYHook", "AgentYReview", "AgentYLoopStart",
                               "AgentYLoopBreak", "AgentYJoin", "AgentYEdit"}
            _from_nothing = bool(ops) and all(
                isinstance(o, dict) and (
                    (o.get("op") == "add" and str(o.get("class_type")) in _pipeline_nodes)
                    or o.get("op") == "connect") for o in ops)
            if not isinstance(graph, dict) or (not graph and not _from_nothing):
                return json.dumps({"error": _no_graph_msg(),
                                   "what_to_do": "Build a new workflow with prepare_workflow instead."})
            if graph and not self._canvas_full_graph():
                selected = {str(n.get("id")) for n in (self._canvas_selection or [])}
                refs = {str(o.get("ref")) for o in (ops or []) if isinstance(o, dict) and o.get("ref")}
                named = {str(o.get(k)) for o in (ops or []) if isinstance(o, dict)
                         for k in ("from", "to", "node", "near") if o.get(k) is not None}
                outside = sorted(n for n in named if n in graph and n not in selected and n not in refs)
                if outside:
                    return json.dumps({
                        "error": f"node(s) {', '.join(outside)} are not in the current canvas "
                                 f"selection, so they cannot be rewired.",
                        "what_to_do": "Ask the user to select the nodes the edit touches."})
            schemas = _CanvasSchemas()
            # A loader the user's graph already reads from is copied for the new
            # branch, not crowded (canvas_edit.duplicate_sources). Should the copy
            # not plan (a value the class no longer takes), the edit goes as asked.
            from src.utils.agentY_server import _duplicate_canvas_sources as _dup_on
            _dup = bool(graph) and _dup_on()
            _copies = {}
            res = None
            if _dup:
                _dops, _copies = _ce.duplicate_sources(graph, ops, schemas)
                if _copies:
                    res = _ce.plan(graph, _dops, schemas)
                    if not res["ok"]:
                        res, _copies = None, {}
            if res is None:
                res = _ce.plan(graph, ops, schemas)
            if not res["ok"]:
                # Remembered until an edit goes through: a turn that ENDS here has
                # changed nothing, whatever it then says (_unfinished_intent_input).
                self._canvas_edit_rejected = list(res["errors"])[:8]
                return json.dumps({"status": "rejected", "errors": res["errors"],
                                   "note": "Nothing was changed. Fix these and send the whole list again."})
            self._canvas_edit_rejected = None
            self._canvas_graph = res["graph"]
            _pid = _push_patch({"op": "edit_graph", "ops": res["ops"], "reason": str(reason or "").strip(),
                                "duplicate_sources": _dup, "group_name": _ce.group_name(group_name)})
            _ack = {}
            _bad = await _patch_unconfirmed(_pid, _ack)
            if _bad:
                self._canvas_graph = graph
                return json.dumps(_bad)
            # Copies of a source: the host's own (in use), and the page's (a loader
            # standing alone with no room beside it) - which the turn's copy of the
            # canvas learns about only from the acknowledgement.
            _copied = {src: res["added"].get(r, r) for src, r in _copies.items()}
            if _ack.get("duplicated"):
                _ce.record_duplicates(res["graph"], _ack["duplicated"])
                for d in _ack["duplicated"]:
                    if isinstance(d, dict) and d.get("of") and d.get("id"):
                        _copied[str(d["of"])] = str(d["id"])
            self._canvas_edits = (getattr(self, "_canvas_edits", None) or []) + [
                "rewired / added nodes" + (f" ({str(reason).strip()})" if str(reason or "").strip() else "")]
            unwired = {n: u for n in res["touched"] if n in res["graph"]
                       for u in [_ce.unwired_required(res["graph"], n, schemas)] if u}
            n_add = sum(1 for o in res["ops"] if o["op"] == "add")
            n_wire = sum(1 for o in res["ops"] if o["op"] == "connect")
            _push_progress(f"🔧 Canvas edited: {n_add} node(s) added, {n_wire} wire(s) set"
                           + (f" — {reason}" if reason else ""))
            # Every node this turn has touched is looked at again, not only this
            # edit's: a later edit is what wires an earlier one's inputs.
            _seen = set(getattr(self, "_canvas_touched", None) or ()) | set(res["touched"])
            self._canvas_touched = {n for n in _seen if n in res["graph"]}
            self._canvas_unwired = {n: u for n in sorted(self._canvas_touched)
                                    for u in [_ce.unwired_required(res["graph"], n, schemas)] if u}
            out = {"status": "applied", "added": res["added"],
                   "nodes": {n: res["graph"][n]["class_type"] for n in res["touched"] if n in res["graph"]},
                   "message": "Applied to the live canvas; the user can undo with Ctrl+Z."}
            if _copied:
                out["duplicated"] = _copied
                out["message"] += (" To keep the canvas tidy the new nodes read from a copy of "
                                   + ", ".join(f"#{s_} (copy #{d_})" for s_, d_ in _copied.items())
                                   + ", placed with them in free space; the original and its wires "
                                     "are unchanged. Use the copy's id for further edits of this chain.")
            if unwired:
                # The status says it, because a status is what gets read: "applied"
                # with a note behind it was taken for "done" (qwen3.5:9b, 2026-10-13).
                hints = {n: h for n in unwired for h in [_ce.wire_candidates(res["graph"], n, schemas)] if h}
                out = {"status": "applied_incomplete", "still_unwired": unwired,
                       **({"wire_from": hints} if hints else {}),
                       "added": out["added"], "nodes": out["nodes"],
                       **({"duplicated": out["duplicated"]} if out.get("duplicated") else {}),
                       "message": ("Applied to the live canvas, but the edit is NOT finished: the "
                                   "required inputs in still_unwired have nothing wired into them "
                                   "and the graph will not run. Connect each one now with another "
                                   "edit_canvas_graph call"
                                   + (" - wire_from lists the outputs already in the graph that "
                                      "carry the type" if hints else "")
                                   + ". An input with no entry in wire_from needs a node added "
                                     "that outputs its type. The user can undo with Ctrl+Z.")}
            return json.dumps(out)

        @_tool
        async def change_graph(operation: str, params: dict | str | None = None,
                               workflow_path: str = "") -> str:
            """Make one of the COMMON changes to a graph in a single call - the nodes are
            added and every wire is set for you. Use this FIRST for any of these; wire
            by hand (edit_canvas_graph / update_workflow) only for what is not listed.

            operation, and its params:
            * "image_to_image" - start from an image instead of an empty latent.
              {"image": "<file in ComfyUI's input folder>", "denoise": 0.6}
            * "controlnet" - guide the picture with a control image.
              {"control_net_name": "<model, a part of its name is enough>", "image": "<file>",
               "preprocessor": "canny" | "none", "strength": 1.0}
            * "patch_model" - a model patch in front of the sampler (FreeU_V2,
              LoraLoaderModelOnly, ModelSamplingAuraFlow, any node MODEL -> MODEL).
              {"class_type": "FreeU_V2", ...that node's own values}
            * "lora" - a LoRA on model and text encoders.
              {"lora_name": "<name>", "strength_model": 1.0, "strength_clip": 1.0}
            * "hires_fix" - a second sampling pass on the upscaled latent.
              {"scale_by": 1.5, "denoise": 0.5}
            * "model_upscale" - upscale the decoded picture with an upscale model.
              {"model_name": "<name>"}
            * "preview_output" - a PreviewImage in place of the SaveImage.
            * "save_output" - a SaveImage in place of the PreviewImage. {"filename_prefix": "..."}

            It works on the graph open on the canvas, or - with workflow_path - on a
            workflow file (the path prepare_workflow / get_workflow_template gave you).
            The answer says what was added. status "ok" means the graph is complete:
            every required input is wired. status "cannot" means it found nothing to
            attach to and changed nothing - then make the change by hand.

            Args:
                operation: One of the names above.
                params: The values for it, as above. All optional except where a file
                    or model has to be named.
                workflow_path: A workflow file to change. Blank = the open canvas.
            """
            from src.utils import canvas_edit as _ce
            from src.utils import graph_splice as _gs

            if isinstance(params, str):
                try:
                    params = json.loads(params) if params.strip() else {}
                except Exception:  # noqa: BLE001
                    return json.dumps({"status": "cannot", "error": "params is text that is not valid JSON.",
                                       "note": "Nothing was changed."})
            params = params if isinstance(params, dict) else {}
            schemas = _CanvasSchemas()
            path = str(workflow_path or "").strip()
            if path and not Path(path).exists():
                # A path whose backslashes were escaped once too often on the way
                # here (seen twice in one run) is still that path.
                once = path
                while "\\\\" in once[2:]:
                    once = once[:2] + once[2:].replace("\\\\", "\\")
                if once.startswith("\\\\\\\\"):
                    once = once[2:]
                if Path(once).exists():
                    path = once

            if path:
                # A workflow file: the same operations, applied to the file's graph.
                try:
                    from agenty_core.tools.comfyui import _edit_target, _load_workflow, _save_workflow
                    graph = _load_workflow(path)
                except Exception as exc:  # noqa: BLE001
                    return json.dumps({"status": "cannot", "error": f"could not read {path}: {exc}",
                                       "note": "Nothing was changed."})
                got = _gs.splice(graph, operation, params, schemas)
                if not got.get("ok"):
                    return json.dumps({"status": "cannot", **{k: v for k, v in got.items() if k != "ok"},
                                       "note": "Nothing was changed. Make this change by hand with update_workflow."})
                res = _ce.plan(graph, got["ops"], schemas)
                if not res["ok"]:
                    return json.dumps({"status": "cannot", "error": "; ".join(res["errors"][:4]),
                                       "note": "Nothing was changed. Make this change by hand with update_workflow."})
                new = res["graph"]
                for nid, values in got["set"].items():
                    if nid in new:
                        new[nid].setdefault("inputs", {}).update(values)
                for nid in got["delete"]:
                    new.pop(nid, None)
                try:
                    target = _edit_target(path)
                    if target is not None:
                        target.write_text(json.dumps(new, indent=2), encoding="utf-8")
                        saved = str(target)
                    else:
                        saved = _save_workflow(new, Path(path).stem if path.lower().endswith(".json") else "")
                except Exception as exc:  # noqa: BLE001
                    return json.dumps({"status": "cannot", "error": f"could not write the workflow: {exc}"})
                problems = []
                try:
                    # Local checks only: ComfyUI's own check queues the graph, and
                    # beside another job it is not stopped again (see local_only).
                    from agenty_core.tools.comfyui import local_only
                    from src.tools import validate_workflow as _vw
                    _tok = local_only().set(True)
                    try:
                        v = json.loads(getattr(_vw, "func", _vw)(saved))
                    finally:
                        local_only().reset(_tok)
                    problems = [str(e) for e in (v.get("local_errors") or [])]
                except Exception:  # noqa: BLE001
                    pass
                _push_progress(f"🔧 {got['summary']}")
                return json.dumps({
                    "status": "ok" if not problems else "error", "workflow_path": saved,
                    "done": got["summary"], "added": {r: res["added"][r] for r in res["added"]},
                    "set": got["set"], "removed": got["delete"],
                    **({"problems": problems[:10]} if problems else {}),
                    "message": ("The workflow is changed and validates. Use workflow_path from here on."
                                if not problems else
                                "The change was made, but the workflow has other problems - fix them with "
                                "update_workflow.")})

            # The open canvas.
            graph = getattr(self, "_canvas_graph", None)
            if not isinstance(graph, dict) or not graph:
                return json.dumps({"status": "cannot", "error": _no_graph_msg(),
                                   "what_to_do": "Pass workflow_path to change a workflow file instead."})
            got = _gs.splice(graph, operation, params, schemas)
            if not got.get("ok"):
                return json.dumps({"status": "cannot", **{k: v for k, v in got.items() if k != "ok"},
                                   "note": "Nothing was changed. Make this change by hand with edit_canvas_graph."})
            edit = json.loads(await edit_canvas_graph(ops=got["ops"], reason=got["summary"]))
            if edit.get("status") not in ("applied", "applied_incomplete"):
                return json.dumps({"status": "cannot", "error": "; ".join(map(str, edit.get("errors") or [edit])[:4]),
                                   "note": "Nothing was changed. Make this change by hand with edit_canvas_graph."})
            notes = []
            for nid, values in got["set"].items():
                try:
                    r = json.loads(await set_canvas_node_params(node_id=str(nid), params=values))
                    if r.get("status") not in ("applied", "ok"):
                        notes.append(f"node {nid}: {json.dumps(values)} was NOT set - set it with "
                                     f"set_canvas_node_params ({str(r.get('error') or r)[:160]})")
                except Exception as exc:  # noqa: BLE001
                    notes.append(f"node {nid}: {json.dumps(values)} was NOT set ({exc})")
            if got["delete"]:
                try:
                    await delete_canvas_nodes(node_ids=list(got["delete"]), reason="replaced by " + got["summary"])
                except Exception as exc:  # noqa: BLE001
                    notes.append(f"node(s) {', '.join(got['delete'])} are no longer read - delete them ({exc})")
            unfed = edit.get("still_unwired") or {}
            return json.dumps({
                "status": "ok" if not unfed and not notes else "incomplete",
                "done": got["summary"], "added": edit.get("added") or {}, "set": got["set"],
                "removed": got["delete"],
                **({"still_unwired": unfed, "wire_from": edit.get("wire_from") or {}} if unfed else {}),
                **({"notes": notes} if notes else {}),
                "message": ("Done on the live canvas - every required input is wired. The user can undo with Ctrl+Z."
                            if not unfed and not notes else
                            "Applied, but not finished - see still_unwired / notes and complete it.")})

        @_tool
        async def list_outputs() -> str:
            """The images and videos of this conversation, with the number shown on
            each in the user's chat panel.

            The list at the top of the turn is from when the turn started; call this
            when you need it as it is NOW - after you have generated something in
            this turn and the user's request names a picture by number ("upscale
            3"), or to tell the user which number a result got.

            Returns JSON: ``{"outputs": [{"number", "kind", "path", "caption"}],
            "shown_in_panel": bool}``.
            """
            try:
                from src.utils.agentY_server import _show_outputs_in_panel as _shown
                visible = bool(_shown())
            except Exception:  # noqa: BLE001
                visible = True
            return json.dumps({"outputs": self._shown_outputs(), "shown_in_panel": visible})

        @_tool
        async def probe_media(files: list, contact_sheet: bool = False) -> str:
            """What each picture, video or sound file IS: its length in seconds, its
            frame rate, its size, whether it has sound.

            Call it before cutting (an EDIT stage): where a clip can be trimmed to
            depends on how long it is, and a guess that runs past the end of the
            file is refused at the render.

            With ``contact_sheet=True`` each video also comes back with a ``sheet``:
            one picture of eight frames taken at even intervals, and the ``times``
            (seconds) they were taken at, row by row from the top left. Look at it
            with ``analyze_image(sheet)`` to SEE the clip - what is in it, where the
            action is, where it is dull - and read your in and out points off the
            times. Cutting from file names alone is cutting blind.

            Args:
                files: Absolute paths.
                contact_sheet: Also make a contact sheet of each video.
            """
            from src.utils import edit_render as _er
            from src.utils import edit_look as _look
            import tempfile as _tempfile
            out, bad = [], []
            _sheets = Path(_tempfile.mkdtemp(prefix="agenty_sheets_")) if contact_sheet else None
            try:
                for f in (files if isinstance(files, (list, tuple)) else [files]):
                    path = str(f or "").strip().strip('"')
                    if not path:
                        continue
                    fact = await asyncio.to_thread(_er.probe, path)
                    if fact is None:
                        bad.append(path)
                        continue
                    row = {"file": path, **fact}
                    if _sheets is not None and fact.get("video") and not fact.get("still"):
                        try:
                            sheet = await asyncio.to_thread(
                                _look.contact_sheet, path,
                                str(_sheets / (Path(path).stem + "_sheet.jpg")))
                            row["sheet"], row["times"] = sheet["sheet"], sheet["times"]
                            row["sheet_columns"] = sheet["columns"]
                        except _er.RenderError as exc:
                            row["sheet_error"] = str(exc)
                    out.append(row)
            except _er.RenderError as exc:
                return json.dumps({"error": str(exc)})
            return json.dumps({"files": out,
                               **({"missing_or_unreadable": bad} if bad else {})})

        @_tool
        async def list_text_presets() -> str:
            """The text animations there are for an EDIT stage: titles, a lower
            third, captions, an end card.

            A preset is how a text looks and moves. You do not write animation:
            you choose one, and give the words, the moment and - where the default
            does not fit - a few of its ``params`` (``size`` in pixels of a
            1080-line film, ``color``, ``font``, ``x``/``y`` in percent of the
            picture, ``align``, ``in``/``out`` in seconds). Then
            ``edit_timeline(id, ops=[{"op": "text", "preset": name, "text": "…",
            "start": s, "length": s}])``.
            """
            from src.utils import text_presets as _tp
            return json.dumps({"presets": _tp.listing(),
                               "note": "Use a preset as it is unless the user asks for "
                                       "something else: its defaults are the look."})

        @_tool
        async def find_text_demos(url: str) -> str:
            """Read a web page of text effects, to make a text preset from one.

            Give it a COLLECTION page (e.g. freefrontend.com/css-text-animations)
            and it lists the demos the page links to. Give it ONE demo (a CodePen
            pen) and it returns that demo's markup and CSS, its author, its
            licence, and what drives it (``driven_by``: scrolling, the mouse, an
            endless loop) and whether it needs script.

            A demo is a web effect, not a film title, so you never copy it: you
            write a PRESET from it and hand that to ``try_text_preset``. Pass a
            demo over, and say why, when it is driven by the mouse, or when what
            makes it what it is happens in script or in an image rather than in
            CSS on the text.

            Args:
                url: A collection page, or one demo.
            """
            from src.utils import text_import as _ti
            try:
                got = await asyncio.to_thread(_ti.read, str(url or "").strip())
            except _ti.ImportError_ as exc:
                return json.dumps({"error": str(exc)})
            if got.get("kind") == "index":
                got["next"] = ("Pick the demos worth having (ask the user if they did not say "
                               "which), then find_text_demos(<its url>) for each one's source.")
            else:
                got["next"] = ("Write a preset from this and call try_text_preset. Its rules "
                               "are in that tool's description.")
            return json.dumps(got)

        @_tool
        async def try_text_preset(name: str, css: str, split: str = "none",
                                  params: dict | None = None, title: str = "",
                                  description: str = "", use_for: str = "",
                                  sample_text: str = "", source: str = "", author: str = "",
                                  licence: str = "") -> str:
            """Check a text preset you wrote and show the user a test clip of it.

            Nothing is kept yet: the user looks at the clip, and only when they say
            so do you call ``keep_text_preset``.

            HOW A PRESET IS WRITTEN. It is CSS only. The page is built for you:

            * the text sits in ``<div class="text">`` and is cut into units,
              ``<span class="u" style="--i:N">``, one per letter, word or line as
              ``split`` says (``none``: one unit). ``--i`` is the unit's number,
              ``--n`` how many there are;
            * these arrive as custom properties: ``--size`` (px), ``--color``,
              ``--font``, ``--weight``, ``--in`` and ``--out`` (seconds the text
              takes to arrive and to leave), ``--len`` (seconds it is on screen),
              and every key of ``params``. Keys ``in``, ``out`` and ``stagger`` are
              given in seconds; ``x``, ``y`` (percent of the picture) and ``align``
              place the block and are not yours to use in the CSS.

            It runs ON THE CLOCK, once: an arrival (``animation: … var(--in) …
            forwards``, staggered with ``calc(var(--i) * var(--stagger))``), a
            hold, and a leaving that starts at ``calc(var(--len) - var(--out))``.
            So a demo that loops for ever is cut to one arrival; one that runs on
            scroll is rewritten on time; one that follows the mouse is not a preset.
            Name your keyframes with a short prefix of your own. No ``url()``, no
            ``@import``, no tags, no script - a preset fetches nothing and runs
            nothing, and one that tries is refused. Use fonts a machine has
            (Arial, Georgia, …); a web font will not load.

            Args:
                name: lower_case_with_underscores.
                css: The preset's CSS.
                split: none, lines, words or letters.
                params: Its settings and their defaults, e.g. {"size": 90,
                    "color": "#fff", "x": 50, "y": 50, "align": "center",
                    "in": 0.8, "out": 0.5, "stagger": 0.05}.
                title: A few words a person would call it.
                description: What it looks like, in a sentence.
                use_for: What it is good for.
                sample_text: The words to show it with. Empty: a default line.
                source: The page it was made from.
                author: Who made that.
                licence: The licence find_text_demos reported.
            """
            from src.utils import text_import as _ti
            from src.utils import text_presets as _tp
            from src.utils.edit_render import RenderError as _RenderError
            from src.utils.text_render import TextRenderError as _TextError
            preset = {"name": _tp.slug(name), "css": str(css or ""), "split": str(split or "none"),
                      "params": dict(params or {}), "title": str(title or "").strip(),
                      "description": str(description or "").strip(),
                      "use_for": str(use_for or "").strip(), "source": str(source or "").strip(),
                      "author": str(author or "").strip(), "licence": str(licence or "").strip()}
            wrong = _tp.problems(preset)
            if wrong:
                return json.dumps({"error": "not a usable preset", "problems": wrong,
                                   "what_to_do": "Fix them and call this again. Nothing was shown."})
            if preset["name"] in {n for n, p in _tp.load().items() if p.get("builtin")}:
                return json.dumps({"error": f"'{preset['name']}' is a built-in preset - give yours "
                                            "another name."})
            import tempfile as _tempfile
            words = str(sample_text or "").strip() or (
                "Mara Lindqvist\nKitchen, in the morning" if preset["split"] == "lines"
                else "A quiet morning")
            clip = os.path.join(_tempfile.mkdtemp(prefix="agenty_preset_"), preset["name"] + ".mp4")
            try:
                await asyncio.to_thread(_ti.test_clip, preset, words, clip)
            except (_RenderError, _TextError) as exc:
                return json.dumps({"error": f"the test clip could not be made: {exc}"})
            # Waiting for the user's word, across the turn that carries it.
            try:
                from src.utils import conversation_store as _cs
                thread = str(getattr(self._session, "session_id", "") or "")
                waiting = _cs.kv_get(thread, "text_presets_waiting", {}) or {}
                waiting[preset["name"]] = preset
                _cs.kv_set(thread, "text_presets_waiting", waiting)
            except Exception:  # noqa: BLE001
                pass
            self._pending_text_presets = dict(getattr(self, "_pending_text_presets", None) or {},
                                              **{preset["name"]: preset})
            shown = self._show_again([{"path": clip, "number": None, "caption": ""}],
                                     f"test: {preset['title'] or preset['name']}")
            return json.dumps({
                "status": "shown", "name": preset["name"], "clip": clip,
                "number": (shown[0].get("number") if shown else None),
                "message": ("A test clip is in the user's panel. It is NOT in the library yet. "
                            "Tell them what it is and where it came from, and ask whether to "
                            "keep it. Only when THEY say so: keep_text_preset(name, "
                            "user_said=\"<their words>\"). If they want it different, change "
                            "the CSS and try again."),
            })

        @_tool
        async def keep_text_preset(name: str, user_said: str) -> str:
            """Add a preset the user has seen a test clip of to the library.

            Only on the user's own say-so in THIS turn's message, after they were
            shown the clip (``try_text_preset``): "keep it", "yes, add that one".
            Not because it looks good to you.

            Args:
                name: The preset's name, as given to try_text_preset.
                user_said: Their words, quoted.
            """
            from src.utils import text_presets as _tp
            from src.utils.review_gate import quote_check as _quote
            key = _tp.slug(name)
            waiting = dict(getattr(self, "_pending_text_presets", None) or {})
            thread = str(getattr(self._session, "session_id", "") or "")
            try:
                from src.utils import conversation_store as _cs
                waiting = dict(_cs.kv_get(thread, "text_presets_waiting", {}) or {}, **waiting)
            except Exception:  # noqa: BLE001
                _cs = None
            preset = waiting.get(key)
            if preset is None:
                return json.dumps({"error": f"no preset '{name}' is waiting - show the user a "
                                            "test clip with try_text_preset first.",
                                   "waiting": sorted(waiting)})
            heard = self._users_words()
            if not heard.strip():
                return json.dumps({"error": "not kept - the user has said nothing in this turn. "
                                            "Ask them, and keep it when they answer."})
            why = _quote(user_said, heard)
            if why:
                return json.dumps({"error": "not kept - " + why})
            wrong = _tp.problems(preset)
            if wrong:
                return json.dumps({"error": "not kept - it no longer passes the check",
                                   "problems": wrong})
            path = _tp.save(preset)
            waiting.pop(key, None)
            self._pending_text_presets = {k: v for k, v in
                                          (getattr(self, "_pending_text_presets", None) or {}).items()
                                          if k != key}
            try:
                if _cs is not None:
                    _cs.kv_set(thread, "text_presets_waiting", waiting)
            except Exception:  # noqa: BLE001
                pass
            return json.dumps({"status": "kept", "name": key, "file": str(path),
                               "source": preset.get("source") or "",
                               "licence": preset.get("licence") or "",
                               "message": f"'{key}' is in the library: list_text_presets shows it, "
                                          "and any edit can use it from now on."})

        @_tool
        async def read_rhythm(file: str, sensitivity: float = 0.3) -> str:
            """Where a FILM cuts: its shot lengths, in seconds.

            For an EDIT stage with a RHYTHM REFERENCE - "cut it like this one". The
            answer's ``shots`` is the pattern to follow; hand it to the timeline
            with ``{"op": "rhythm", "lengths": [...]}`` and the clips, in order, are
            given those lengths (the pattern repeats when there are more clips than
            the reference had shots; a clip too short for its slot keeps what it
            has). It reads cuts, so a dissolve counts as one cut somewhere inside
            it, and a film that was not cut comes back as one shot.

            Args:
                file: The reference film.
                sensitivity: 0-1. Lower finds softer cuts, and more false ones.
            """
            from src.utils import edit_look as _look
            from src.utils import edit_render as _er
            try:
                got = await asyncio.to_thread(_look.shots_of, str(file or "").strip().strip('"'),
                                              float(sensitivity or 0.3))
            except _er.RenderError as exc:
                return json.dumps({"error": str(exc)})
            return json.dumps({**got, "count": len(got["shots"]),
                               "use": 'edit_timeline(id, ops=[{"op": "rhythm", "lengths": shots}])'})

        @_tool
        async def read_beats(file: str) -> str:
            """Where the beats of a piece of music fall, and its tempo.

            For an EDIT stage with AUDIO under the film, when the cuts should land
            on the beat. Build the cut first, then
            ``{"op": "snap", "times": beats, "within": 0.3}`` moves each cut to the
            nearest beat within that many seconds, from the first cut to the last;
            a cut with no beat near it stays. A piece with no steady pulse comes
            back with no beats - then there is nothing to snap to, and saying so
            is the answer. Use every second or fourth beat for slower cutting.

            Args:
                file: A sound file, or a video with sound.
            """
            from src.utils import edit_look as _look
            from src.utils import edit_render as _er
            try:
                got = await asyncio.to_thread(_look.beats, str(file or "").strip().strip('"'))
            except _er.RenderError as exc:
                return json.dumps({"error": str(exc)})
            return json.dumps({**got, "count": len(got["beats"])})

        @_tool
        async def edit_timeline(hook_node_id: str, ops: list | None = None) -> str:
            """Change the timeline of an EDIT stage, or (with no ops) just read it.

            The timeline is the cut: which clip, from where to where, in which
            order, and how one passes into the next. It is kept between turns, so
            a note from the user is a small change to it, not a new cut.

            Operations, applied in order (all or none):

            * ``{"op": "add", "src": path, "in": s, "out": s, "label": "…", "at": n}``
              - ``in``/``out`` are seconds in the SOURCE file; leave both out for
              the whole clip (needs probe_media first, or it cannot know the
              length). A still takes ``"length": s``. ``at`` puts it at that
              position (1 = first); without it the clip goes to the end.
            * ``{"op": "trim", "clip": id, "in": s, "out": s}`` - either or both.
            * ``{"op": "move", "clip": id, "to": n}``
            * ``{"op": "replace", "clip": id, "src": path}`` - keeps its place and length.
            * ``{"op": "remove", "clip": id}``
            * ``{"op": "transition", "clip": id, "seconds": s}`` - a dissolve from
              the clip before into this one; 0 makes it a cut again.
            * ``{"op": "audio", "src": path, "gain": 0.8}`` - music or sound under
              the whole film; ``"src": ""`` takes it off.
            * ``{"op": "sound", "clip": id, "volume": 0.5}`` - a clip's OWN sound
              (1 = as it is, 0 = silent). The clips' sound comes with them unless
              you switch it off for the film: ``{"op": "sound", "on": false}``.
              Lower it, or switch it off, when music carries the film.
            * ``{"op": "fit", "seconds": s}`` - shorten every clip by the same share
              so the film is that long.
            * ``{"op": "rhythm", "lengths": [s, …]}`` - give the clips, in order, a
              reference film's shot lengths (from read_rhythm).
            * ``{"op": "snap", "times": [s, …], "within": 0.3}`` - move each cut to
              the nearest of those moments (beats, from read_beats).
            * ``{"op": "text", "preset": name, "text": "…", "start": s, "length": s,
              "params": {…}}`` - words over the picture. The preset is how it
              looks and moves (list_text_presets shows them, with the settings
              each takes: size, colour, position…); ``start`` is a moment in the
              FILM. A line break in the text is a second line. With ``"text_id":
              "t1"`` it changes that text instead of adding one.
            * ``{"op": "text_remove", "text_id": "t1"}``
            * ``{"op": "load", "file": "<path>.otio"}`` - take the cut FROM a
              timeline file: the one beside a film, after the user changed it in
              the viewer's Edit panel, or one they made there or in an editing
              program. It replaces the timeline, so it must be the FIRST
              operation; anything after it is applied to what was loaded.
            * ``{"op": "label", "clip": id, "label": "…"}``, ``{"op": "clear"}``

            A clip is named by its id (``c1``, ``c2``, …) or by its position.

            Args:
                hook_node_id: The EDIT stage's node id.
                ops: The operations. Empty: return the timeline as it stands.
            """
            from src.utils import edit_render as _er
            from src.utils import edit_timeline as _et
            hook = self._edit_hook(hook_node_id)
            if hook is None:
                return json.dumps({"error": f"node {hook_node_id} is not an EDIT stage on this "
                                            "canvas - the ids are in the [CANVAS HOOKS] block. A cut "
                                            "open in the viewer's Edit panel is read and changed "
                                            "with edit_cut, not this."})
            ahead = self._review_ahead_refusal([str(hook_node_id)])
            if ahead:
                return json.dumps(ahead)
            timeline = self._edit_load(str(hook_node_id), hook)
            # A cut changed elsewhere - in the viewer's Edit panel, or an editing
            # program - comes in as a file, before anything else is applied to it.
            loaded = ""
            if ops and isinstance(ops[0], dict) and str(ops[0].get("op") or "").lower() == "load":
                try:
                    path = str(ops[0].get("file") or "").strip().strip('"')
                    if not path.lower().endswith(".otio") or not os.path.isfile(path):
                        return json.dumps({"error": f"not loaded - '{path}' is not an .otio file that exists"})
                    doc = json.loads(Path(path).read_text(encoding="utf-8"))
                    timeline = _et.from_otio(doc, timeline)
                    loaded = path
                    self._edit_note_loaded(str(hook_node_id), _et.viewer_stamp(doc))
                except _et.EditError as exc:
                    return json.dumps({"error": f"not loaded - {exc}"})
                except (OSError, ValueError) as exc:
                    return json.dumps({"error": f"not loaded - the file could not be read: {exc}"})
                ops = list(ops[1:])
                self._edit_save(str(hook_node_id), timeline)
            if ops:
                try:
                    # What the sources ARE, so a clip can be added whole and an
                    # out point past the end is caught here rather than in ffmpeg.
                    srcs = [str(o.get("src")) for o in ops if isinstance(o, dict) and o.get("src")]
                    known = {s: await asyncio.to_thread(_er.probe, s) for s in dict.fromkeys(srcs)}
                    missing = [s for s, f in known.items() if f is None]
                    if missing:
                        return json.dumps({"error": "not changed - these files are missing or "
                                                    "are not pictures, videos or sound: "
                                                    + "; ".join(missing)})
                    timeline = _et.apply(timeline, list(ops), known)
                except _et.EditError as exc:
                    return json.dumps({"error": f"not changed - {exc}",
                                       "timeline": _et.summary(timeline)})
                except _er.RenderError as exc:
                    return json.dumps({"error": str(exc)})
                self._edit_save(str(hook_node_id), timeline)
            wanted = float(((hook.get("edit") or {}).get("length")) or 0)
            now = _et.duration(timeline)
            note = ""
            if wanted and timeline.get("clips") and abs(now - wanted) > 0.25:
                note = (f"The node asks for a film of {wanted:g} s and this is {now:g} s"
                        + (" - a fit operation brings it down." if now > wanted
                           else " - it is shorter; say so, or add material."))
            return json.dumps({"status": "changed" if ops or loaded else "unchanged",
                               **({"loaded_from": loaded} if loaded else {}),
                               "timeline": _et.summary(timeline),
                               **({"note": note} if note else {}),
                               "next": "render_edit(hook_node_id) when the cut is ready to look at."})

        @_tool
        async def render_edit(hook_node_id: str, same_round: bool = False) -> str:
            """Render an EDIT stage's timeline into the film.

            The host checks the timeline against the files, renders it at the size
            and frame rate set on the node, and saves an OpenTimelineIO file
            (``.otio``) beside it for whoever takes the cut further in Resolve,
            Nuke Studio or Premiere. The film is this stage's output: it is shown
            in the panel and goes to the stage behind it.

            Args:
                hook_node_id: The EDIT stage's node id.
                same_round: True when this only corrects the render the user is
                    still looking at (same version); False for a new cut after
                    their notes, which is the next version.
            """
            from src.utils import edit_render as _er
            from src.utils import edit_timeline as _et
            hid = str(hook_node_id)
            hook = self._edit_hook(hid)
            if hook is None:
                return json.dumps({"error": f"node {hook_node_id} is not an EDIT stage on this canvas."})
            if self._hook_run_stopped:
                return json.dumps({"error": "this hook run was stopped - nothing more runs this turn."})
            gate = self._plan_gate_refusal() or self._review_gate_refusal(inline=True)
            if gate:
                return json.dumps(gate)
            ahead = self._review_ahead_refusal([hid])
            if ahead:
                return json.dumps(ahead)
            timeline = self._edit_load(hid, hook)
            try:
                facts = await asyncio.to_thread(_er.facts_for, timeline)
            except _er.RenderError as exc:
                return json.dumps({"error": str(exc)})
            from src.utils import text_presets as _tp
            wrong = _et.problems(timeline, facts, list(_tp.load()))
            if wrong:
                return json.dumps({"error": "not rendered - the timeline has problems",
                                   "problems": wrong, "timeline": _et.summary(timeline),
                                   "what_to_do": "Fix them with edit_timeline, then render again."})
            fmt = str((hook.get("edit") or {}).get("format") or "mp4").lower()
            fmt = fmt if fmt in _et.FORMATS else "mp4"
            if self._dry_run:
                return json.dumps({"status": "dry_run", "timeline": _et.summary(timeline),
                                   "message": "Dry run: the timeline is sound and would render; "
                                              "nothing was rendered."})
            self._reopen_reviews_after([hid])
            version = self._version_stage(hid, [], same_round) or 1
            out = self._edit_out_path(hook, version, fmt)
            _push_progress(f"🎬 Rendering the edit — {len(timeline['clips'])} clip(s), "
                           f"{_et.duration(timeline):g} s …")
            try:
                await asyncio.to_thread(_er.render, timeline, out, fmt)
                otio = await asyncio.to_thread(
                    _er.write_otio, timeline, os.path.splitext(out)[0] + ".otio",
                    str(hook.get("title") or "agentY edit"))
            except _er.RenderError as exc:
                return json.dumps({"status": "error", "error": str(exc),
                                   "timeline": _et.summary(timeline)})
            # This stage's product, like a generation's: shown in the panel,
            # staged, on record in the ledger, and handed to whoever reads it.
            from src.utils import media_sink
            media_sink.note(out, str(hook.get("title") or "edit"), "edit")
            self._register_output_path(out)
            # The film comes up in the viewer with its Edit panel on this cut.
            from src.utils.agentY_server import open_edit_in_viewer
            await asyncio.to_thread(open_edit_in_viewer, out, otio, str(hook.get("title") or "edit"))
            products = self._record_hook_products(hid, [out])
            return json.dumps({
                "status": "rendered", "film": out, "otio": otio,
                "seconds": round(_et.duration(timeline), 3), "version": f"v{version:03d}",
                "timeline": _et.summary(timeline),
                **({"waiting_for_it": products.get("waiting")} if products.get("waiting") else {}),
                "message": "The film is rendered and shown in the panel. Carry on with the "
                           "stage behind this one (a review stops there with it).",
            })

        @_tool
        async def ledger_stage(hook_node_id: str) -> str:
            """Everything the host has on record for one stage of this pipeline run.

            The ``[RUN LEDGER]`` block lists every stage in a line or two and cuts a
            long file list short. Call this for the whole of one: every file it
            made, exactly which ones the user approved to go on, where its written
            result is saved, which round it is on, and whether what it reads has
            changed since. Read a written result from the path given (it is a file).

            Args:
                hook_node_id: The stage's hook id, as in the ledger block.
            """
            st = self._ledger("stage", str(hook_node_id))
            if not st:
                return json.dumps({"error": f"the ledger has no stage {hook_node_id} - the "
                                            "ids are the ones in the [RUN LEDGER] block."})
            st.pop("key", None)
            return json.dumps({"hook_node_id": str(hook_node_id), **st})

        @_tool
        async def show_in_panel(files: list, caption: str = "") -> str:
            """Show images, videos or sounds in the user's chat panel - again, or
            for the first time in THIS conversation. A sound (wav, mp3, flac, ogg,
            m4a, aac, opus) is a card with a player; it gets no number.

            A result is shown once, when it is made, in the conversation that made
            it. Use this whenever the user should be looking at a picture that is
            not in front of them now: one from many turns ago ("show me the
            approved location again"), a set you are asking them to choose from,
            and above all what your BRANCHES made - their outputs were shown in
            the branches' own conversations, which nobody reads.

            Each file appears as a card with its number. A file this conversation
            has shown before keeps its number; one it has not gets the next one,
            and from then on the user can name it by that number here. Nothing is
            placed on the canvas and nothing is generated.

            Args:
                files: Absolute paths, or numbers of this conversation's outputs
                    (``3``, ``"#3"``, ``"image 3"``).
                caption: Optional few words printed on the cards ("approved
                    characters").
            """
            items, problems = self._show_items(files)
            if not items:
                return json.dumps({
                    "error": "nothing to show - " + ("; ".join(problems) or "no files given."),
                    "what_to_do": "Pass absolute paths of image, video or sound files that exist, "
                                  "or the numbers list_outputs gives.",
                })
            sent = self._show_again(items, str(caption or "").strip())
            return json.dumps({
                "status": "shown",
                "shown": [{"number": it.get("number"), "path": it["path"]} for it in sent],
                **({"not_shown": problems} if problems else {}),
                "message": (f"{len(sent)} card(s) are in the user's panel now, numbered as "
                            "listed. Refer to them by those numbers. Nothing was placed "
                            "on the canvas."),
            })

        @_tool
        async def insert_workflow_into_canvas(workflow_path: str, reason: str = "",
                                              hook_node_id: str = "", group_name: str = "") -> str:
            """Put a workflow you built INTO the graph the user has open - every node
            and every wire of it, beside what is already there.

            This is what "place the nodes into the open canvas / into my current
            graph / into this workflow" asks for. Build each workflow as usual
            (``prepare_workflow``), then call this once per workflow with its
            ``workflow_path``. Do NOT use ``open_workflow_in_canvas`` for such a
            request (that opens a separate tab), and do not rebuild the workflow
            node by node with ``edit_canvas_graph`` - the wiring is taken from the
            workflow itself here, so nothing is left unconnected.

            Nothing on the user's graph is changed or removed, and nothing is
            queued. To also generate the result, call
            ``run_workflow_now(workflow_path)`` afterwards: the output lands on
            the canvas as usual, and the workflow is not opened in a tab again.

            Args:
                workflow_path: A workflow file from ``prepare_workflow``.
                reason: One line on what is being added, shown to the user.
                hook_node_id: In a hook run, the make_workflow hook this workflow
                    was built for. It is then placed beside that hook, and a
                    large workflow is folded into one subgraph node.
                group_name: The title of the group box the workflow lands in: ONE
                    or TWO words saying what it does ("Upscale", "Face fix",
                    "Product shot"). Longer names are cut to two words; leave it
                    empty and the box is numbered agent_1, agent_2, ...
            """
            _held = self._canvas_lease_refusal()
            if _held:
                return _held
            from src.utils import canvas_edit as _ce
            from src.utils.canvas_patch import push as _push_patch
            from agenty_core.tools.comfyui import _load_workflow as _lw

            graph = getattr(self, "_canvas_graph", None)
            has_canvas = isinstance(graph, dict) and (bool(graph) or bool(getattr(self, "_open_workflows", None)))
            if not has_canvas:
                return json.dumps({"error": _no_graph_msg(),
                                   "what_to_do": "Show the workflow with open_workflow_in_canvas instead, "
                                                 "and tell the user it opened in a tab of its own."})
            try:
                _built = _lw(workflow_path)
                # The save nodes chosen in Settings go onto the canvas, not the
                # ones the workflow was built with (the executor would swap them
                # at submission anyway; this way the canvas shows what runs).
                try:
                    from src.utils import media_nodes as _mn
                    if _mn.apply_savers(_built):
                        Path(workflow_path).write_text(json.dumps(_built, indent=2), encoding="utf-8")
                except Exception:  # noqa: BLE001
                    pass
                ops = _ce.ops_for_workflow(_built)
            except (OSError, ValueError) as exc:
                return json.dumps({"error": f"cannot insert {workflow_path}: {exc}"})
            res = _ce.plan(graph, ops, _CanvasSchemas())
            if not res["ok"]:
                return json.dumps({"status": "rejected", "errors": res["errors"][:12],
                                   "note": "Nothing was changed on the canvas."})
            self._canvas_graph = res["graph"]
            # `block`: lay it out the way the agent's own workflows are laid out,
            # below what is on the canvas, in a group of its own - named by
            # group_name (one or two words), else agent_1, agent_2…
            _block = _ce.block_layout(_built, res["added"])
            _gname = _ce.group_name(group_name)
            if _block and _gname:
                _block = {**_block, "name": _gname}
            _hid = str(hook_node_id or "").strip()
            _hook = next((h for h in (self._canvas_hooks or [])
                          if str(h.get("hook_node_id")) == _hid), None) if _hid else None
            _n_nodes = sum(1 for o in res["ops"] if o["op"] == "add")
            _fold = bool(_hook) and 0 < self._subgraph_min_nodes() <= _n_nodes
            if _hook is not None:
                from src.utils.subgraph_bake import short_name as _short
                _name = _short(reason or _hook.get("title") or _hook.get("directive"),
                               fallback=f"Stage {_hid}")
                # `stage`: which hook this block belongs to (the panel puts it
                # beside that hook) and, for a large one, the subgraph to fold it into.
                _block = {**(_block or {}), "stage": {"hook_node_id": _hid, "name": _name,
                                                      "collapse": _fold}}
            _pid = _push_patch({"op": "edit_graph", "ops": res["ops"], "reason": str(reason or "").strip(),
                                "block": _block})
            _bad = await _patch_unconfirmed(_pid)
            if _bad:
                self._canvas_graph = graph
                return json.dumps(_bad)
            # From here on this conversation works in the open graph (see
            # AgentSession.open_graph_mode) until the user asks otherwise.
            try:
                self._session.open_graph_mode = True
                # Which canvas nodes this file became: running the file later
                # runs THOSE, as they then are (see _canvas_version_of).
                self._session.inserted_workflows[str(Path(workflow_path).resolve())] = [
                    str(n) for n in res["touched"] if n in res["graph"]]
            except Exception:  # noqa: BLE001
                pass
            # The workflow is on the canvas now: running it must not open it again
            # in a tab of its own (see executor's auto-graph step).
            try:
                from agenty_core.utils import turn_scope as _ts
                _ts.current().slot("canvas.inserted_workflows", set).add(str(Path(workflow_path).resolve()))
            except Exception:  # noqa: BLE001
                pass
            n_add = sum(1 for o in res["ops"] if o["op"] == "add")
            n_wire = sum(1 for o in res["ops"] if o["op"] == "connect")
            _push_progress(f"🔧 Added to the canvas: {n_add} node(s), {n_wire} wire(s)"
                           + (f" — {reason}" if reason else ""))
            return json.dumps({
                "status": "applied", "nodes_added": n_add, "wires_set": n_wire,
                "node_ids": {n: res["graph"][n]["class_type"] for n in res["touched"] if n in res["graph"]},
                "message": "The workflow is in the user's open graph, fully wired, laid out below what "
                           f"was there in a group of its own ({_gname or 'agent_1, agent_2, …'}); Ctrl+Z undoes it. "
                           "To generate its result, call run_workflow_now(workflow_path): it runs "
                           "these nodes as they are ON THE CANVAS at that moment, so change values "
                           "there (set_canvas_node_params) and run again - never rebuild for a "
                           "changed setting. It is on the canvas already: do NOT offer to graph "
                           "or load it for the user. This "
                           "conversation now keeps working in that graph: later additions go in the "
                           "same way and changes are made on the canvas, until the user asks for "
                           "separate workflows again (work_in_open_graph(on=false))."})

        @_tool
        async def name_outputs(suffix: str = "", shot: str = "", sequence: str = "",
                               workflow_path: str = "", version: int = 0) -> str:
            """Say what a generation's files are, so they are saved in the right
            place under the right name, in ComfyUI's output folder:
            ``<Sequence>/<Shot>/<images|videos>/v###/<shot>_v###_<suffix>``.

            The sequence and shot normally come from the canvas (an AYON context
            node or an ``agentY context`` node - see the ``[OUTPUT CONTEXT]``
            note). You supply the ``suffix``: one or two words for what the file
            IS in this job - ``startframe``, ``endframe``, ``hero_ref``. Call it
            before running the workflow. The folders and the version number are
            written into the save node for you, before the run.

            Give ``shot`` and/or ``sequence`` to write somewhere else than the
            canvas says - this is how one request fills several shots or assets
            ("the male lead and the woman": one call per workflow, each with its
            own ``shot``). They also work with no context on the canvas at all.

            Args:
                suffix: What the output is, e.g. "startframe".
                shot: Shot or asset name, when it differs from the canvas context.
                sequence: Sequence or asset group, when it differs.
                workflow_path: The workflow these names are for. Leave empty to
                    set them for everything run afterwards in this turn.
                version: ONLY when the user names a version ("save this as v012",
                    "put it in version 3"). It then wins over the number that
                    would be counted, for everything run afterwards in this turn.
                    Leave it 0 otherwise: versions are counted for you.
            """
            from src.utils import output_context as _oc
            try:
                self._version_named = max(0, int(version or 0))
            except (TypeError, ValueError):
                self._version_named = 0
            ctx = _oc.current()
            ctx.update({k: _oc.slug(v) for k, v in (("sequence", sequence), ("shot", shot))
                        if str(v or "").strip()})
            if not _oc.active(ctx):
                return json.dumps({"error": "there is no sequence or shot to name files for: no "
                                            "context node is on the canvas. Pass shot (and sequence), "
                                            "or leave the files where they go by default."})
            sfx = _oc.slug(suffix)
            if not str(workflow_path or "").strip():
                now = _oc.set_current(sequence=ctx.get("sequence"), shot=ctx.get("shot"),
                                      suffix=sfx or None, source="name_outputs")
                return json.dumps({"status": "ok",
                                   "files": f"{_oc.shot_root(now)}/<images|videos>/v###/"
                                            f"{(now.get('shot') or now.get('sequence')).lower()}_v###_"
                                            f"{now.get('suffix') or '<what the workflow is called>'}",
                                   "applies_to": "everything run from here on in this turn"})
            try:
                wf = Path(str(workflow_path).strip())
                graph = json.loads(wf.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                return json.dumps({"error": f"cannot read {workflow_path}: {exc}"})
            _oc.pin_version(self._version_named or None)
            try:
                if self._version_named:
                    _oc.set_versions(graph, self._version_named)
                named = _oc.set_prefixes(graph, ctx, sfx or "output")
            finally:
                _oc.pin_version(None)
            if not named:
                return json.dumps({"error": "that workflow has no save node with a filename_prefix "
                                            "to name (its prefix may be wired from another node)."})
            wf.write_text(json.dumps(graph, indent=2), encoding="utf-8")
            # The same nodes on the canvas, when this workflow was inserted there:
            # that is the version run_workflow_now runs.
            on_canvas = []
            try:
                ids = self._session.inserted_workflows.get(str(wf.resolve())) or []
                live = getattr(self, "_canvas_graph", None) or {}
                # The canvas savers take the names just written, kind for kind,
                # so file and canvas carry the same version.
                given = list(named.values())
                mine = {}
                for nid in ids:
                    node = live.get(str(nid))
                    if not _oc._is_saver(node):
                        continue
                    kind = f"/{_oc._kind(node.get('class_type', ''))}/"
                    mine[str(nid)] = next((g for g in given if kind in g), given[0])
                    node["inputs"]["filename_prefix"] = mine[str(nid)]
                if mine:
                    from src.utils.canvas_patch import push as _push_patch
                    for nid, prefix in mine.items():
                        _push_patch({"node_id": nid, "params": {"filename_prefix": prefix},
                                     "reason": "output name"})
                        on_canvas.append(nid)
            except Exception:  # noqa: BLE001
                pass
            first = next(iter(named.values()))
            _push_progress(f"🗂 Output name: {first}")
            return json.dumps({"status": "ok", "files": first,
                               "save_nodes": list(named), "canvas_nodes": on_canvas,
                               "note": "This is the name in the save node. ComfyUI adds its counter "
                                       "and the extension; the run returns the final path."})

        @_tool
        async def loop_check(break_node_id: str, outputs: list) -> str:
            """Close one round of a canvas loop: have its outputs judged, and learn
            whether the loop goes on.

            Call it after every round of a LOOP listed in the ``[CANVAS HOOKS]``
            block, with the files the last stage of the loop's body produced in
            that round. A separate QA agent judges each file against the loop's
            condition and the QA briefings on its stages; you do not judge it
            yourself and you do not decide when the loop ends.

            Returns ``finished``. When false: ``missed`` (the objections) and
            ``closest`` (the best attempt so far) - change something and run the
            body again. When true: ``forward`` names the file(s) the stage after
            the loop receives; start no further round.

            Args:
                break_node_id: The loop's break node id, from the LOOPS list.
                outputs: Absolute paths of this round's results.
            """
            from src.utils import hook_flow as _hf
            from src.utils import loop_judge as _lj
            flow = getattr(self, "_canvas_flow", None)
            loop = flow.loop(break_node_id) if flow else None
            if loop is None:
                known = [lp.break_id for lp in (flow.loops if flow else [])]
                return json.dumps({"error": f"no loop with break node {break_node_id}.",
                                   "loops": known})
            if getattr(loop, "review_id", ""):
                return json.dumps({
                    "error": f"loop {loop.break_id} is judged by the user at review hook "
                             f"{loop.review_id}, not by loop_check.",
                    "what_to_do": f"Call halt_for_review(\"{loop.review_id}\") and end the "
                                  "turn. A change they ask for is the next round; their "
                                  "continue ends the loop.",
                })
            # What runs after this check is the loop's NEXT round, even in the same
            # turn: a new round, and so a new version (see _version_stage).
            self._stage_runs = {}
            state = self._loop_states.setdefault(loop.break_id, _hf.new_state(loop))
            if state["finished"]:
                return json.dumps({"finished": True, "round": state["round"],
                                   "note": "This loop already ended - do not run another round."})
            files = [str(p) for p in (outputs or []) if p and Path(str(p)).exists()]
            if not files:
                return json.dumps({"error": "none of these files exist - pass the paths "
                                            "run_workflow_now returned for this round.",
                                   "given": [str(p) for p in (outputs or [])][:8]})
            n = state["round"] + 1
            _push_progress(f"🔁 {loop.name()} — judging round {n} of {loop.max_rounds} "
                           f"({len(files)} output{'' if len(files) == 1 else 's'})")
            briefings = [self._briefing_for(hid) for hid in loop.members]
            seen, scoped = set(), []
            for b in briefings:          # the turn briefing comes back once per stage
                if b and id(b) not in seen:
                    seen.add(id(b))
                    scoped.append(b)
            try:
                results = await asyncio.to_thread(
                    _lj.judge, files, loop, scoped, request=str(loop.condition or ""))
            except Exception as exc:  # noqa: BLE001 - a judge that cannot be asked is not a round
                from src.utils.condition_judge import ConditionError as _CondErr
                if not isinstance(exc, _CondErr) and not getattr(loop, "judge", None):
                    raise
                _push_progress(f"🔁 {loop.name()} — the condition could not be judged: {str(exc)[:200]}")
                return json.dumps({"error": f"this round was not judged: {exc}",
                                   "what_to_do": "Tell the user exactly this and stop the loop here - "
                                                 "do not judge the condition yourself and do not "
                                                 "start another round.",
                                   "round": state["round"]})
            verdict = _hf.record_round(state, results, loop)
            judge_id = str((getattr(loop, "judge", None) or {}).get("node_id") or "")
            verdict["judged"] = [{"file": Path(r["path"]).name, "passed": r["passed"],
                                  "missed": r["missed"][:4], "summary": r["summary"][:300]}
                                 for r in results]
            if verdict["finished"]:
                how = "condition met" if verdict["condition_met"] else \
                    f"not met after {verdict['round']} round(s) — best attempt goes on"
                _push_progress(f"🔁 {loop.name()} — finished, {how}")
                chosen = verdict.get("forward") or []
                self._forwarded[loop.break_id] = chosen
                for hid in loop.members[-1:]:
                    self._forwarded[hid] = chosen
                try:
                    from src.utils.canvas_patch import push as _push_patch
                    for nid in [loop.break_id] + ([judge_id] if judge_id else []):
                        _push_patch({"op": "flow_state", "node_id": nid,
                                     "state": "met" if verdict["condition_met"] else "out_of_rounds",
                                     "round": verdict["round"], "max_rounds": loop.max_rounds,
                                     "forward": [Path(p).name for p in chosen]})
                except Exception:  # noqa: BLE001
                    pass
            else:
                _push_progress(f"🔁 {loop.name()} — round {verdict['round']} not there yet: "
                               + "; ".join(verdict.get("missed") or ["no objection given"])[:300])
                try:
                    from src.utils.canvas_patch import push as _push_patch
                    for nid in [loop.break_id] + ([judge_id] if judge_id else []):
                        _push_patch({"op": "flow_state", "node_id": nid, "state": "running",
                                     "round": verdict["round"], "max_rounds": loop.max_rounds})
                except Exception:  # noqa: BLE001
                    pass
            return json.dumps(verdict)

        @_tool
        async def forward_outputs(hook_node_id: str, outputs: list, reason: str = "") -> str:
            """Say which of a stage's outputs go on to the next stage.

            A stage often makes several candidates and the next one should work
            on the right one, not on all of them. Call this when you choose:
            the stage wired after ``hook_node_id`` then receives exactly these
            files, and the user is shown what was chosen and why. Without a call
            everything the stage produced goes on. A loop chooses for itself
            (``loop_check`` returns ``forward``) - do not call this for a loop.

            Args:
                hook_node_id: The stage whose outputs you are choosing from.
                outputs: The absolute paths that go on.
                reason: One line on why these, shown to the user.
            """
            hid = str(hook_node_id or "").strip()
            made = [str(p) for p in (self._hook_products.get(hid) or [])]
            chosen = [str(p) for p in (outputs or []) if p]
            if not chosen:
                return json.dumps({"error": "name at least one file."})
            unknown = [p for p in chosen if made and p not in made]
            if unknown:
                return json.dumps({"error": "not produced by that stage this turn: "
                                            + ", ".join(Path(p).name for p in unknown),
                                   "produced": made})
            self._forwarded[hid] = chosen
            names = ", ".join(Path(p).name for p in chosen)
            _push_progress(f"➡ Forwarded from hook {hid}: {names}"
                           + (f" — {reason.strip()}" if str(reason or "").strip() else ""))
            return json.dumps({"status": "ok", "forwarded": chosen,
                               "note": "The next stage's input is exactly these files."})

        @_tool
        async def run_canvas(node_ids: list | None = None, confirm_cost: bool = False) -> str:
            """Run the graph the user has OPEN on the canvas, exactly as it is, now.

            This is "run it", "queue it", "execute the workflow", "run that again"
            when the workflow is the one on the canvas - including after you changed
            values or wiring there. Nothing is built, looked up or loaded first: do
            NOT search for, read or rebuild a workflow file, and do not call
            ``prepare_workflow``. The graph that runs is what is on the canvas this
            turn, with the edits you made in this turn already in it.

            Give ``node_ids`` to run only part of it - those nodes and everything
            they need ("run just the Seedream branch": its save node's id). Without
            it, everything on the canvas runs. Bypassed and muted nodes do not run.

            Returns the output file paths, as ``run_workflow_now`` does. A canvas
            with agentY hook nodes on it is run with ``apply_canvas_hooks`` instead.

            Paid (partner) nodes show their price first: a run at or above the
            confirmation level is refused with ``error_kind: confirm_cost`` and the
            estimate - tell the user the price, ask, and call ``run_canvas`` again
            with the same ``node_ids`` and ``confirm_cost=True`` only after a yes.

            Args:
                node_ids: Optional node ids (from `[CANVAS GRAPH]`) to run with
                    their inputs; leave empty to run the whole graph.
                confirm_cost: True only once the user has agreed to the estimated cost.
            """
            from src.utils import canvas_edit as _ce
            graph = getattr(self, "_canvas_graph", None)
            if not isinstance(graph, dict) or not graph:
                return json.dumps({"error": _no_graph_msg(", or it is empty"),
                                   "what_to_do": "Ask the user to open the workflow in ComfyUI, or build one "
                                                 "with prepare_workflow."})
            if node_ids:
                wanted = [str(n).strip().lstrip("#") for n in node_ids if str(n).strip()]
                unknown = [n for n in wanted if n not in graph]
                if unknown:
                    return json.dumps({"error": f"no node {', '.join(unknown)} in the graph that would run "
                                                "(deleted, bypassed or muted?).",
                                       "what_to_do": "Use ids from [CANVAS GRAPH]."})
                to_run = _ce.subgraph(graph, wanted)
            else:
                to_run = {k: v for k, v in graph.items() if isinstance(v, dict) and v.get("class_type")}
            try:
                import hashlib as _hashlib
                import tempfile as _tempfile
                folder = Path(_tempfile.gettempdir()) / "agentY_canvas_runs"
                folder.mkdir(parents=True, exist_ok=True)
                body = json.dumps(to_run, indent=2, sort_keys=True)
                out = folder / f"canvas_{_hashlib.sha1(body.encode('utf-8')).hexdigest()[:10]}.json"
                out.write_text(body, encoding="utf-8")
                # It IS the canvas: running it must not open it again in a tab.
                from agenty_core.utils import turn_scope as _ts
                _ts.current().slot("canvas.inserted_workflows", set).add(str(out.resolve()))
            except Exception as exc:  # noqa: BLE001
                return json.dumps({"error": f"could not take the graph from the canvas: {exc}"})
            _push_progress(f"▶ Running the open graph as it is ({len(to_run)} node(s)).")
            return await run_workflow_now(workflow_path=str(out), confirm_cost=bool(confirm_cost))

        @_tool
        async def work_in_open_graph(on: bool) -> str:
            """Switch whether this conversation works IN the user's open graph.

            It switches itself on the first time you use
            ``insert_workflow_into_canvas``, and stays on for the conversation: new
            workflows are inserted into the open graph and changes are made on the
            canvas. Call this with ``on=false`` when the user asks to go back to
            separate workflows / tabs, and with ``on=true`` when they ask you to
            work in their open graph from now on.

            Args:
                on: True to work in the open graph, False to build separate workflows.
            """
            try:
                self._session.open_graph_mode = bool(on)
            except Exception as exc:  # noqa: BLE001
                return json.dumps({"error": f"could not switch: {exc}"})
            return json.dumps({"open_graph_mode": bool(on), "message": (
                "Working in the user's open graph from now on: insert new workflows with "
                "insert_workflow_into_canvas and change things on the canvas." if on else
                "Back to separate workflows: build and show them as usual.")})

        @_tool
        async def set_canvas_node_mode(node_ids: list, mode: str, reason: str = "") -> str:
            """Bypass, mute or re-enable node(s) on the user's canvas.

            ``mode`` is ``"bypass"`` (the node is skipped and its input passes
            straight through - "bypass the upscaler"), ``"mute"`` (the node and
            everything that needs it do not run - "switch the Seedream branch
            off"), or ``"active"`` (back to normal). Nothing is deleted and nothing
            is queued; the user can undo it with Ctrl+Z.

            A bypassed or muted node is not part of what would run, so it is absent
            from ``[CANVAS GRAPH]`` on later turns - keep its id from when you
            switched it off if you may need to switch it back on.

            Args:
                node_ids: The node ids, as in `[CANVAS GRAPH]`.
                mode: "bypass", "mute" or "active".
                reason: One line on why, shown to the user.
            """
            _held = self._canvas_lease_refusal()
            if _held:
                return _held
            from src.utils.canvas_patch import push as _push_patch
            mode = str(mode or "").strip().lower()
            if mode not in ("bypass", "mute", "active"):
                return json.dumps({"error": f"unknown mode {mode!r}", "what_to_do": 'Use "bypass", "mute" or "active".'})
            ids = [str(n).strip().lstrip("#") for n in (node_ids or []) if str(n).strip()]
            if not ids:
                return json.dumps({"error": "no node ids given."})
            graph = getattr(self, "_canvas_graph", None) or {}
            if mode != "active":
                # Switching a node OFF is checked like any other edit. Switching one
                # back on cannot be: it is not in the graph that would run.
                unknown = [n for n in ids if n not in graph]
                if unknown:
                    return json.dumps({"error": f"no node {', '.join(unknown)} on the canvas.",
                                       "what_to_do": "Use the ids from [CANVAS GRAPH]."})
                if not self._canvas_full_graph():
                    selected = {str(n.get("id")) for n in (self._canvas_selection or [])}
                    outside = [n for n in ids if n not in selected]
                    if outside:
                        return json.dumps({
                            "error": f"node(s) {', '.join(outside)} are not in the current canvas "
                                     f"selection, so they cannot be switched off.",
                            "what_to_do": "Ask the user to select the nodes the change touches."})
            _pid = _push_patch({"op": "set_mode", "node_ids": ids, "mode": mode, "reason": str(reason or "").strip()})
            _bad = await _patch_unconfirmed(_pid)
            if _bad:
                return json.dumps(_bad)
            self._canvas_edits = (getattr(self, "_canvas_edits", None) or []) + [
                f"{mode}: node(s) {', '.join(ids)}" + (f" ({str(reason).strip()})" if str(reason or "").strip() else "")]
            _push_progress(f"🔧 Canvas: {len(ids)} node(s) set to {mode}" + (f" — {reason}" if reason else ""))
            return json.dumps({"status": "applied", "mode": mode, "node_ids": ids,
                               "message": "Applied to the live canvas; the user can undo with Ctrl+Z."})

        def _layout_scope(ids: list) -> str:
            """"" when these node ids may be laid out this turn, else the refusal.
            In selection-only mode the same rule as every other canvas edit."""
            if ids and not self._canvas_full_graph():
                selected = {str(n.get("id")) for n in (self._canvas_selection or [])}
                outside = [n for n in ids if n not in selected]
                if outside:
                    return json.dumps({
                        "error": f"node(s) {', '.join(outside)} are not in the current canvas "
                                 f"selection, so they cannot be moved or grouped.",
                        "what_to_do": "Ask the user to select the nodes, or leave node_ids out "
                                      "to lay out the selection."})
            return ""

        async def _push_layout(groups: list, arrange, reason: str, summary: str) -> dict | None:
            """Send a layout patch; the not-applied answer when no page confirms it."""
            from src.utils.canvas_patch import push as _push_patch
            _pid = _push_patch({"op": "layout", "groups": groups, "arrange": arrange,
                                "reason": str(reason or "").strip()})
            _bad = await _patch_unconfirmed(_pid)
            if _bad:
                return _bad
            self._canvas_edits = (getattr(self, "_canvas_edits", None) or []) + [
                summary + (f" ({str(reason).strip()})" if str(reason or "").strip() else "")]
            _push_progress("🧭 Canvas layout: " + summary + (f" - {reason}" if reason else ""))
            return None

        @_tool
        async def arrange_canvas(node_ids: list | None = None, reason: str = "") -> str:
            """Tidy the layout of the graph open on the canvas: no overlaps, data flowing left to right.

            Lays nodes out in columns by how far they are from the inputs (loaders
            at the left, the save at the right), several nodes in a column one
            under another, spaced by their real sizes so nothing sits on top of
            anything. A node inside a group stays inside it and the group is
            redrawn round its nodes; groups sit next to each other in the order
            their data flows. Nothing is rewired, renamed or deleted and nothing
            is queued; the user can undo it with Ctrl+Z.

            Use when the user says the graph is a mess, nodes overlap, or after
            you added nodes or groups. It MOVES the user's nodes, so on a graph
            they arranged themselves, do it when they ask for it (or say what you
            are about to do) rather than as a side effect.

            Args:
                node_ids: Only these nodes (and everything in the groups they are
                    in) - omit for the whole canvas. Ids as in `[CANVAS GRAPH]`.
                reason: One line on why, shown to the user.
            """
            _held = self._canvas_lease_refusal()
            if _held:
                return _held
            ids = [str(n).strip().lstrip("#") for n in (node_ids or []) if str(n).strip()]
            ids = list(dict.fromkeys(ids))
            graph = getattr(self, "_canvas_graph", None)
            if not isinstance(graph, dict) or not graph:
                return json.dumps({"error": _no_graph_msg()})
            refused = _layout_scope(ids)
            if refused:
                return refused
            if not ids and not self._canvas_full_graph():
                ids = [str(n.get("id")) for n in (self._canvas_selection or [])]
                if not ids:
                    return json.dumps({"error": "nothing is selected and the whole canvas is not visible to you.",
                                       "what_to_do": "Ask the user to select the nodes to tidy."})
            _bad = await _push_layout([], {"node_ids": ids or None}, reason,
                         f"arranged {len(ids)} node(s)" if ids else "arranged the whole canvas")
            if _bad:
                return json.dumps(_bad)
            return json.dumps({"status": "applied", "arranged": ids or "all",
                               "message": "Laid out on the live canvas (left to right, no overlaps); "
                                          "the user can undo with Ctrl+Z."})

        @_tool
        async def group_canvas_nodes(groups: list | str, arrange: bool = True, reason: str = "") -> str:
            """Draw named, coloured groups round sets of nodes on the canvas, or rename existing ones.

            ``groups`` is a list of ``{"title": "Load models", "node_ids": ["4","9"],
            "color": "models"}``. The box is drawn round the nodes' real rectangles.
            ``color`` is a hex colour or a role: models, inputs, prompt, sampling,
            finish, hooks, other (the same colour for the same kind of chunk on
            every graph - see the canvas-layout skill). A group already titled
            the same is resized round the new nodes instead of duplicated. To
            RENAME a group, give ``"rename_from": "<its current title>"`` with the
            new ``title`` (leave ``node_ids`` empty to keep what it holds).

            With ``arrange`` (the default) the groups are then laid out so they do
            not overlap each other or other nodes; set it false to keep every node
            exactly where it is (a box drawn round scattered nodes can cover
            others). Only the groups change: no node is rewired or deleted. The
            user can undo with Ctrl+Z. To split a graph into chunks, call
            ``auto_group_canvas`` first, or decide the chunks yourself and send
            them here.

            Args:
                groups: The groups, as above.
                arrange: Lay out the grouped nodes without overlaps (default true).
                reason: One line on why, shown to the user.
            """
            _held = self._canvas_lease_refusal()
            if _held:
                return _held
            from src.utils import canvas_layout as _cl
            graph = getattr(self, "_canvas_graph", None)
            if not isinstance(graph, dict) or not graph:
                return json.dumps({"error": _no_graph_msg()})
            if isinstance(groups, str):
                try:
                    groups = json.loads(groups)
                except Exception:  # noqa: BLE001
                    return json.dumps({"status": "rejected", "errors": ["groups is text that is not valid JSON."],
                                       "note": "Nothing was changed."})
            specs, errors = _cl.clean_group_specs(groups)
            named = [n for s in specs for n in s["node_ids"]]
            if not errors:
                # Bypassed and muted nodes are not in [CANVAS GRAPH] but are on the
                # canvas, so an unknown id is only refused when NOTHING is known.
                if named and not any(n in graph for n in named):
                    errors.append("none of those node ids are on the canvas - take them from [CANVAS GRAPH].")
            if errors:
                return json.dumps({"status": "rejected", "errors": errors, "note": "Nothing was changed."})
            refused = _layout_scope(named)
            if refused:
                return refused
            titles = ", ".join(s["title"] for s in specs)
            _bad = await _push_layout(specs, {"node_ids": None, "only_groups": True} if arrange else None, reason,
                         f"grouped: {titles}")
            if _bad:
                return json.dumps(_bad)
            return json.dumps({"status": "applied", "groups": [s["title"] for s in specs],
                               "message": "Groups drawn on the live canvas"
                                          + (" and the grouped nodes laid out without overlaps" if arrange else "")
                                          + "; the user can undo with Ctrl+Z."})

        @_tool
        async def auto_group_canvas(apply: bool = False, arrange: bool = True, reason: str = "") -> str:
            """Split the open graph into meaningful chunks and (optionally) draw them as groups.

            Reads the graph's structure - model loaders, input media, prompt and
            conditioning, sampling, decode and save, hook stages - and proposes one
            group per chunk, titled by role and coloured the same on every graph;
            a graph with several generating stages is cut per stage ("Flux ·
            Sampling"). With ``apply=false`` (the default) NOTHING is changed: you
            get the proposal back, to read, rename by what each chunk PRODUCES
            (see the canvas-layout skill) and send on to ``group_canvas_nodes``.
            With ``apply=true`` the proposed groups are drawn as they are, and
            with ``arrange`` (default) laid out without overlaps; Ctrl+Z undoes it.

            Returns an empty proposal for a graph that is too small to need one.

            Args:
                apply: Draw the proposed groups now instead of only returning them.
                arrange: With apply, also arrange the nodes left to right without overlaps.
                reason: One line on why, shown to the user.
            """
            from src.utils import canvas_layout as _cl
            graph = getattr(self, "_canvas_graph", None)
            if not isinstance(graph, dict) or not graph:
                return json.dumps({"error": _no_graph_msg()})
            if not self._canvas_full_graph():
                selected = {str(n.get("id")) for n in (self._canvas_selection or [])}
                graph = {k: v for k, v in graph.items() if k in selected}
            chunks = _cl.propose(graph, _CanvasSchemas())
            if not chunks:
                return json.dumps({"status": "nothing_to_split", "chunks": [],
                                   "message": "The graph is too small, or all one kind of thing - "
                                              "grouping would add a box and say nothing."})
            out = {"chunks": [{"title": c["title"], "color": c["color"], "node_ids": c["node_ids"]}
                              for c in chunks]}
            if not apply:
                out["status"] = "proposed"
                out["message"] = ("Nothing was changed. Rename any chunk by what it produces, then draw "
                                  "them with group_canvas_nodes - or call auto_group_canvas(apply=true).")
                return json.dumps(out)
            _held = self._canvas_lease_refusal()
            if _held:
                return _held
            specs = [{"title": c["title"], "node_ids": c["node_ids"], "color": c["color"]} for c in chunks]
            _bad = await _push_layout(specs, {"node_ids": None, "only_groups": True} if arrange else None, reason,
                         "split into " + ", ".join(s["title"] for s in specs))
            if _bad:
                return json.dumps(_bad)
            out["status"] = "applied"
            out["message"] = "Groups drawn on the live canvas; the user can undo with Ctrl+Z."
            return json.dumps(out)

        @_tool
        async def save_canvas_workflow(name: str = "", overwrite: bool = False) -> str:
            """Save the workflow open on the canvas (the tab's own save, as Ctrl+S does).

            A workflow that has never been saved ("Unsaved Workflow") needs a
            ``name`` - a short file name for what it does, "flux_portrait_upscale"
            - and is saved under it in the user's workflows. A workflow that is
            already a file is saved over that file ONLY with ``overwrite=true``;
            without it you are told which file would be replaced, and nothing is
            written. A ``name`` that is already another workflow's file is refused,
            never replaced. Say what was saved and where.

            Does not change the graph. Needs the ComfyUI page open.

            Args:
                name: File name (no folder, no ``.json``) for a workflow that has no file yet.
                overwrite: True to save over the open workflow's own file.
            """
            from src.utils import canvas_probe as _probe
            _held = self._canvas_lease_refusal()
            if _held:
                return _held
            if self._dry_run:
                return json.dumps({"error": "this is a dry run - nothing is saved."})
            reply = await asyncio.to_thread(
                _probe.request, "save_workflow",
                {"name": str(name or "").strip(), "overwrite": bool(overwrite)}, 30.0)
            if reply.get("error") and not reply.get("status"):
                return json.dumps({"status": "failed", "error": reply["error"]})
            return json.dumps(reply)

        @_tool
        async def list_agent_settings() -> str:
            """The agentY settings you can change for the user, and their values now.

            Use this to answer "is QA on?", "why is it putting workflows on my
            canvas?", or before changing something, so you report what it was.

            This is a SHORT list on purpose. Everything else — model choices,
            folders, server URLs, API key variables — the user changes themselves
            in Settings. If they ask for one of those, say which setting it is and
            leave it to them rather than looking for a way around it.
            """
            from src.utils.agent_settings import allowed, current
            return json.dumps({
                "settings": [
                    {"key": s.key, "value": current(s.key), "type": s.kind,
                     "what": s.what,
                     **({"range": [s.low, s.high]} if s.kind == "int" else {}),
                     "takes_effect": s.effect}
                    for s in allowed()
                ],
                "note": ("Saved to config/settings.local.json; the committed "
                         "defaults are never touched."),
            })

        @_tool
        async def set_agent_setting(key: str, value) -> str:
            """Change one agentY setting, when the user asks you to.

            For plain requests — "turn QA off", "stop auto-loading workflows onto
            my canvas", "let yourself see the whole graph", "don't retry failed QA
            outputs". Call ``list_agent_settings`` first if you are unsure of the
            key or want to report the old value.

            Only the settings in that list can be changed. Anything else is the
            user's own to set in the Settings dialog — do not go looking for
            another route to it, and do not push them to change one they did not
            ask about.

            Say plainly afterwards what changed, from what to what, and when it
            takes effect. It persists across restarts, so a change the user has
            forgotten making is a change they will be confused by later.

            Args:
                key: A dotted key from ``list_agent_settings`` — e.g. "qa.enabled",
                    "qa.max_retries", "canvas_full_graph".
                value: The new value. true/false for a switch, a whole number
                    within the stated range otherwise.
            """
            from src.utils.agent_settings import apply
            out = apply(key, value)
            if out.get("status") == "changed":
                _push_progress(f"⚙️ {out['key']}: {out['from']!r} → {out['to']!r}")
                if self._verbose:
                    print(f"pipeline: setting {out['key']} {out['from']!r} -> {out['to']!r}")
            return json.dumps(out)

        @_tool
        async def get_canvas_node(node_id: str, workflow_path: str = "") -> str:
            """Read one node on the open canvas EXACTLY, with nothing truncated.

            With ``workflow_path`` it reads a node of a workflow you built
            instead (a file from ``prepare_workflow``) - e.g. its save node,
            listed under ``save_nodes`` in that result.

            The ``[CANVAS GRAPH]`` block lists every node with its values
            shortened to fit on a line; anything ending in `…` is cut. Call this
            before rewriting such a value — editing a prompt you have only seen
            the opening of is how the rest of it gets thrown away.

            Returns the node's class, title, full widget values, and which of its
            inputs are wired (those are links, and cannot be set as values).

            Args:
                node_id: The id of any node on the canvas, from the
                    ``[CANVAS GRAPH]`` or ``[CANVAS SELECTION]`` block.
                workflow_path: A built workflow file to read the node from,
                    instead of the canvas.
            """
            from src.utils.canvas_view import node_detail
            if str(workflow_path or "").strip():
                graph, err = self._built_workflow(workflow_path)
                found = node_detail(graph, node_id) if graph is not None else None
                if found is None:
                    return json.dumps({"error": err or f"that workflow has no node '{node_id}'.",
                                       "node_ids": sorted(graph or {})[:60]})
                return json.dumps(found)
            found = None
            if self._canvas_full_graph():
                found = node_detail(getattr(self, "_canvas_graph", None), node_id)
            else:
                # Selection-only mode: the selection block already carries full
                # values, so this is a courtesy rather than the way in.
                sel = getattr(self, "_canvas_selection", []) or []
                hit = next((n for n in sel if str(n.get("id")) == str(node_id)), None)
                if hit:
                    found = {"node_id": str(node_id),
                             "class_type": str(hit.get("type") or ""),
                             "title": str(hit.get("title") or ""),
                             "values": dict(hit.get("widgets") or {}),
                             "wired_inputs": {}}
            if found is None:
                return json.dumps({
                    "error": f"cannot read node '{node_id}'.",
                    "what_to_do": (
                        "Take the id from the [CANVAS GRAPH] block."
                        if self._canvas_full_graph() else
                        "Only nodes the user has SELECTED can be read — take the id "
                        "from the [CANVAS SELECTION] block, or ask them to select the "
                        "node you mean."),
                })
            return json.dumps(found)

        @_tool
        async def set_canvas_node_params(node_id: str, params: dict,
                                         workflow_path: str = "") -> str:
            """Write parameter values onto ANY node on the open ComfyUI canvas.

            With ``workflow_path`` the values are written into a workflow you
            built instead (a file from ``prepare_workflow``), before you run it.
            This is how a request about HOW a result is saved is honoured -
            "as an EXR sequence starting at 1001", "at 16 fps": set them on the
            workflow's save node (``save_nodes`` in the prepare_workflow result
            lists it, with its current values and the options of its menus).

            Use when the user asks you to change a value — "rewrite this prompt",
            "set steps to 30", "bump the CFG". The node does **not** have to be
            selected: every node on their canvas is listed in the ``[CANVAS
            GRAPH]`` block and any of them can be written here. A selection just
            tells you which one they mean when they say "this one".

            Read the current value first — from the ``[CANVAS GRAPH]`` line, or
            with ``get_canvas_node(node_id)`` when that line was truncated (`…`).

            The edit lands on the live graph instantly (no browser refresh, no
            re-queue). It does NOT run the graph — the user queues it themselves.

            Args:
                node_id: The id of any node on the canvas.
                params: Mapping of widget name -> new value, e.g.
                    ``{"text": "a rainy neon street"}`` or ``{"steps": 30, "cfg": 6.5}``.
                    Only include the widgets you are changing. Wired inputs are
                    links, not values, and cannot be set here.
                workflow_path: A built workflow file to change the node in,
                    instead of the canvas.
            """
            if str(workflow_path or "").strip():
                return self._set_built_node_params(workflow_path, node_id, params)
            _held = self._canvas_lease_refusal(structural=False)
            if _held:
                return _held
            sel = getattr(self, "_canvas_selection", []) or []
            node = next((n for n in sel if str(n.get("id")) == str(node_id)), None)
            if node is None and self._canvas_full_graph():
                # ANY node on the open canvas, not just a selected one. Selection
                # is how the user points at a node, not permission to touch it —
                # requiring it turned "set the sampler to 30 steps" into "first go
                # and click the sampler". Behind a setting because the listing that
                # makes it usable is what costs tokens; off, this is selection-only
                # exactly as before.
                from src.utils.canvas_view import node_detail
                found = node_detail(getattr(self, "_canvas_graph", None), node_id)
                if found:
                    node = {"id": str(node_id), "type": found["class_type"],
                            "title": found["title"], "widgets": found["values"]}
            if node is None:
                # A live review's ballot is created in the browser, so it can be
                # absent from the graph captured at the START of this turn.
                ballot = self._review_collector() or {}
                if str(ballot.get("node_id") or "") == str(node_id):
                    node = {"id": str(node_id), "type": "AgentYImageCollector",
                            "title": "review — pick what continues",
                            "widgets": {"files": "\n".join(ballot.get("files") or [])}}
            if node is None and not self._canvas_full_graph():
                ids = ", ".join(str(n.get("id")) for n in sel) or "(none selected)"
                return json.dumps({
                    "error": f"node '{node_id}' is not in the current canvas selection. "
                             f"Selected node ids: {ids}.",
                    "note": ("Only selected nodes can be read and changed. To let the "
                             "agent reach every node on the canvas, the user turns on "
                             "Settings ▸ canvas_full_graph — do not ask them to unless "
                             "they are asking for exactly that; asking them to select "
                             "the node is the normal answer."),
                })
            if node is None:
                known = ", ".join(sorted(str(k) for k in
                                         (getattr(self, "_canvas_graph", None) or {}))[:40])
                return json.dumps({
                    "error": f"there is no node '{node_id}' on the open canvas.",
                    "node_ids_on_canvas": known or "(no canvas graph this turn)",
                })
            if not isinstance(params, dict) or not params:
                return json.dumps({"error": "params must be a non-empty mapping of widget -> value."})
            widgets = node.get("widgets", {}) or {}
            unknown = [k for k in params if k not in widgets]
            # Each value as its input takes it: 5 into a menu of "5"s is refused
            # by ComfyUI only when the user queues, long after this turn.
            from src.utils import canvas_edit as _ce
            _schema = _CanvasSchemas().get(node.get("type"))
            if _schema:
                params, _wrong = _ce.coerce_params(_schema, params, widgets)
                if _wrong:
                    return json.dumps({"status": "rejected", "node_id": str(node_id),
                                       "errors": _wrong,
                                       "note": "Nothing was changed. Use one of the options."})
            from src.utils.canvas_patch import push as _push_patch
            _patch = {
                "node_id": str(node_id),
                "params": params,
                "node_title": node.get("title") or node.get("type") or "",
            }
            self._last_patch_id = ""
            _where = self._send_canvas_value(_patch)
            _bad = await _patch_unconfirmed(self._last_patch_id)
            if _bad:
                return json.dumps(_bad)
            self._canvas_note_patch(_patch)
            self._note_loop_write(node_id, params)
            result = {
                "status": "applied",
                "node_id": str(node_id),
                "node": node.get("title") or node.get("type"),
                "changed": params,
            }
            if _where:
                result["where"] = _where
            if unknown:
                # Not fatal — the frontend adds the widget if it can — but flag it.
                result["warning"] = (f"widget(s) {unknown} were not in the node's known "
                                     "widgets; applied anyway if the node accepts them.")
            return json.dumps(result)

        @_tool
        async def revise_prompt(text: str = "", node_id: str = "",
                                from_version: str = "") -> str:
            """Write the next prompt into the canvas node the prompt loop is pointed at.

            The panel's **prompt loop**: you write a prompt, it goes into their prompt
            node, the graph is queued, they look at the render and say what to change.
            Use this for every prompt you write while the ``[PROMPT LOOP]`` block is in
            your turn — it writes the widget exactly like ``set_canvas_node_params``
            does, numbers the text as a new version in the panel's strip, and queues
            their graph (ComfyUI's own Queue, in their browser, on their canvas) so
            the render is on its way when you finish. Do not run anything else.

            Args:
                text: The prompt to write — a new version. Leave empty with
                    *from_version* to put an earlier version back on the canvas
                    unchanged (that makes it active again; it is not a new version).
                node_id: The prompt node. Only needed the first time (or to move the
                    loop to another node) — after that the loop remembers it.
                from_version: The version this one is based on, e.g. ``"2"`` for "go
                    back to v2 but warmer". Without it a new prompt is based on the
                    ACTIVE version, which is what the block marks.
            """
            from src.utils import prompt_loop as _loop

            thread = str(getattr(self._session, "session_id", "") or "")
            base_v = None
            earlier = None
            if from_version:
                earlier = _loop.version_text(thread, from_version)
                if earlier is None:
                    have = ", ".join(f"v{e['v']}" for e in _loop.versions(thread)) or "none yet"
                    return json.dumps({"error": f"there is no version '{from_version}' in "
                                       f"this loop. Versions so far: {have}."})
                base_v = int(str(from_version).lstrip("vV"))
            going_back = earlier is not None and not str(text or "").strip()
            text = earlier if going_back else str(text or "")
            if not text.strip():
                return json.dumps({"error": "text is empty — write the prompt, or pass "
                                   "from_version to put an earlier one back."})
            stored_node, stored_input = _loop.target(thread)
            node_id = str(node_id or stored_node or "")
            if not node_id:
                return json.dumps({
                    "error": "the prompt loop has no target node yet.",
                    "fix": ("Name the node holding the prompt — the [CANVAS GRAPH] block "
                            "lists every node on their canvas, and a selected node is the "
                            "one they mean. If the graph has several text nodes and "
                            "nothing is selected, ask which one before writing."),
                })
            slot = stored_input or self._prompt_slot_of(node_id)
            self._loop_writing = True        # set_canvas_node_params: not a stray write
            try:
                raw = await set_canvas_node_params(node_id, {slot: text})
            finally:
                self._loop_writing = False
            try:
                applied = json.loads(raw)
            except Exception:  # noqa: BLE001
                applied = {"status": "unknown"}
            if applied.get("error"):
                return raw                      # say exactly what it said
            if going_back:
                if str(node_id) != str(stored_node):
                    _loop.set_target(thread, node_id, slot)
                entry = _loop.activate(thread, base_v) or {}
                queued = self._announce_prompt_version(
                    entry, node_id, slot, text, new=False,
                    queue=not entry.get("output"))
            else:
                entry = _loop.add_version(thread, text, node_id=node_id, input_name=slot,
                                          based_on=base_v)
                queued = self._announce_prompt_version(entry, node_id, slot, text,
                                                       new=True, queue=True)
            return json.dumps({
                "status": "reactivated" if going_back else "written",
                "version": entry.get("v"),
                "node_id": node_id,
                "input": slot,
                "node": applied.get("node") or "",
                "based_on": entry.get("from") or None,
                "queued": queued,
                "versions": [{"v": e["v"], "text": e["text"][:120],
                              "rendered": bool(e.get("output"))}
                             for e in _loop.versions(thread)],
                "note": (("It is on their canvas and queued — the render is on its way. "
                          if queued else
                          "It is back on their canvas; it already has a render, so it "
                          "was not queued again. ")
                         + "Say in a line or two what you changed, then end the turn."),
            })

        @_tool
        async def prompt_autoloop(text: str = "", max_runs: int = 0, goal: str = "",
                                  reroll_seed: bool = False) -> str:
            """One round of the prompt loop's UNSUPERVISED mode: write, run, judge.

            Use it only when the user asks for the loop to run on its own — "keep
            going until it's right", "iterate unsupervised", "run it until QA is
            happy". Otherwise the prompt loop is ``revise_prompt``: they queue it and
            look. Needs the prompt loop on with a target node.

            Each call: your ``text`` goes into the loop's prompt node as a new version
            (a chip in their strip), agentY runs their open graph itself, the QA agent
            judges the render against their canvas QA node plus ``goal``, and the
            verdict comes back. Keep calling it IN THIS TURN, one version per call,
            until ``next`` is not ``revise``/``reroll``. Do not analyse the render
            yourself between rounds — the QA agent already has; write from its notes.

            ``next`` in the answer:
              * ``revise`` — write the next version from ``missed`` and call again.
                Change what addresses the notes; keep what already passed.
              * ``reroll`` — one criterion keeps failing. Call again with
                ``reroll_seed=True`` and NO text: the same prompt, a fresh seed, to
                tell a prompt problem from an unlucky roll.
              * anything else — the loop is over (passed / budget / stalled /
                unjudged / interrupted). The best version is already back on their
                canvas. Report ``summary``: which version won and why, and what the
                judge kept objecting to. Do not call again unasked.

            Args:
                text: The prompt for this round. Empty only with ``reroll_seed``.
                max_runs: The run budget — first call of a run only. 0 = the
                    configured cap (Settings ▸ refine ▸ max_runs), also the ceiling.
                goal: What "right" means in the user's words, if they said it —
                    first call only. Added to the canvas QA node's criteria. Needed
                    when there is no QA node.
                reroll_seed: Re-run the last version with a fresh seed (after
                    ``next: reroll``).
            """
            import copy as _copy
            import tempfile as _tempfile

            from src.utils import canvas_loop as _cl
            from src.utils import prompt_autoloop as _auto
            from src.utils import prompt_loop as _loop

            thread = str(getattr(self._session, "session_id", "") or "")
            node_id, stored_slot = _loop.target(thread)
            if not _loop.active(thread) or not node_id:
                return json.dumps({"error": "the prompt loop is not on, or has no target "
                                   "node. The user switches it on with ✍ in the panel; "
                                   "a first revise_prompt(node_id=…) sets the node."})
            gate = self._plan_gate_refusal() or self._review_gate_refusal(inline=True)
            if gate:
                return json.dumps(gate)
            if self._dry_run:
                return json.dumps({"error": "this is a DRY RUN, and the unsupervised loop "
                                   "is judged on real renders. Tell the user it needs a "
                                   "full run."})
            base = getattr(self, "_canvas_base_prompt", None)
            if not isinstance(base, dict) or str(node_id) not in base:
                return json.dumps({"error": f"node {node_id} is not in the graph open on "
                                   "their canvas this turn — open the workflow the loop "
                                   "writes into, then retry."})

            session = getattr(self, "_autoloop", None)
            if session is None or session.get("done"):
                briefing = self._qa_briefing
                if str(goal or "").strip():
                    from src.utils.qa import QaBriefing
                    stated = QaBriefing(criteria=str(goal).strip(), sources=("goal",))
                    briefing = briefing.merged_with(stated) if briefing else stated
                if not briefing:
                    return json.dumps({"error": "there is nothing to judge against: no QA "
                                       "node on their canvas and no `goal`. Pass what "
                                       "'right' means as `goal`, or ask them."})
                runs, _cap = _cl.clamp_runs(max_runs)
                session = self._autoloop = _auto.new_session(runs, briefing, goal)
                _push_progress(f"⏩ Unsupervised prompt loop — up to {runs} "
                               f"run{'' if runs == 1 else 's'}, stops at the first pass.")

            last = session["runs"][-1] if session["runs"] else None
            text = str(text or "")
            if reroll_seed and not text.strip():
                if last is None:
                    return json.dumps({"error": "nothing to re-roll yet — write the first "
                                       "version."})
                text = last["text"]
            if not text.strip():
                return json.dumps({"error": "text is empty — write this round's prompt."})

            # On their canvas first, as a numbered version: they can watch it work.
            slot = stored_slot or self._prompt_slot_of(node_id)
            self._loop_writing = True
            try:
                raw = await set_canvas_node_params(node_id, {slot: text})
            finally:
                self._loop_writing = False
            try:
                if json.loads(raw).get("error"):
                    return raw
            except Exception:  # noqa: BLE001
                pass
            entry = _loop.add_version(thread, text, node_id=node_id, input_name=slot,
                                      based_on=last["v"] if last else None)
            # agentY runs it below, so the panel must NOT queue it too.
            self._announce_prompt_version(entry, node_id, slot, text, new=True, queue=False)

            graph = _copy.deepcopy(base)
            graph[str(node_id)].setdefault("inputs", {})[slot] = text
            graph = self._stage_graph(graph, [str(node_id)])
            if reroll_seed:
                self._reroll_seeds(graph)
            wf = Path(_tempfile.mkdtemp(prefix="agenty_autoloop_")) / f"v{entry['v']}.json"
            wf.write_text(json.dumps(graph), encoding="utf-8")
            n = len(session["runs"]) + 1
            _push_progress(f"⏩ Run {n}/{session['budget']} — v{entry['v']}"
                           + (" (fresh seed)" if reroll_seed else "") + " …")

            from src.executor import execute_workflow as _execute_workflow
            collected = self._session.current_output_paths
            before = len(collected)
            try:
                async for _line in _execute_workflow(
                    str(wf), self._last_brainbriefing_json or "{}", user_message="",
                    verbose=self._verbose, collected_paths=collected, qa_briefing=None,
                ):
                    _push_progress(str(_line))
            except Exception as exc:  # noqa: BLE001
                session["done"] = "failed"
                return json.dumps({"error": f"v{entry['v']} failed to run: {exc}",
                                   "next": "failed"})
            produced = list(collected[before:])
            if not produced:
                session["done"] = "failed"
                return json.dumps({"error": "the run produced no fetchable output, so there "
                                   "is nothing to judge. If the saver is the ComfyUI Image Viewer "
                                   "node, turn its `save_to_output` ON.", "next": "failed"})
            out_path = produced[0]
            _loop.pair_output(thread, out_path, v=entry["v"])

            from src.utils.tool_activity import push as _card
            verdict = await asyncio.to_thread(
                _loop.judge_version, thread, session["briefing"], entry["v"], emit=_card) or {}
            try:
                from src.utils.fitness import score_file
                score = (await asyncio.to_thread(score_file, out_path)).get("score")
            except Exception:  # noqa: BLE001
                score = None
            session["runs"].append({
                "v": entry["v"], "text": text, "output": out_path,
                "passed": bool(verdict.get("passed")) and not verdict.get("error"),
                "missed": list(verdict.get("missed") or []),
                "summary": verdict.get("summary", ""), "error": verdict.get("error", ""),
                "score": score, "reroll": bool(reroll_seed)})

            try:
                from src.utils import interject_bus as _ib
                interrupted = _ib.pending_count() > 0
            except Exception:  # noqa: BLE001
                interrupted = False
            nxt, why = _auto.decide(session, interrupted=interrupted)
            _push_progress(f"⏩ v{entry['v']}: " + ("✅ passed" if session["runs"][-1]["passed"]
                           else f"❌ missed {len(session['runs'][-1]['missed'])}")
                           + (f", score {score:.2f}" if isinstance(score, float) else ""))
            if nxt in ("revise", "reroll"):
                return json.dumps({
                    "round": n, "of": session["budget"], "version": entry["v"],
                    "passed": False, "missed": session["runs"][-1]["missed"],
                    "summary": session["runs"][-1]["summary"], "score": score,
                    "next": nxt, **({"why": why} if why else {})})

            # Over. Leave the best version on the canvas, not merely the last.
            session["done"] = nxt
            report = _auto.summary(session, nxt, why)
            win = _auto.best(session["runs"])
            if win and win["v"] != entry["v"]:
                self._loop_writing = True
                try:
                    await set_canvas_node_params(node_id, {slot: win["text"]})
                finally:
                    self._loop_writing = False
                won = _loop.activate(thread, win["v"]) or {}
                self._announce_prompt_version(won, node_id, slot, win["text"],
                                              new=False, queue=False)
            _push_progress(f"⏩ Done — {why}. "
                           + (f"v{win['v']} is on the canvas." if win else ""))
            return json.dumps({"next": nxt, "summary": report})

        @_tool
        async def run_python_node(code: str, inputs: list | None = None,
                                  title: str = "", place: bool = True) -> str:
            """Run Python INSIDE ComfyUI as an ``agentY python`` node on the canvas.

            Use when the user wants code on the canvas ("add a node that counts
            the frames", "compute the aspect ratio from this image") or when a
            snippet needs a canvas node's output as a value — an IMAGE tensor, a
            loaded video. For code only you need to run, use ``run_script``.

            The snippet's contract:
              * wired inputs arrive as ``in0``, ``in1``, … (and the list ``inputs``);
              * set ``outputs = [value, …]`` — ``outputs[0]`` leaves on ``out0``
                (four slots);
              * ``save_image(image, "name.png")`` writes a ComfyUI IMAGE tensor,
                an array or a PIL image and returns its path; any other file you
                write, put its path in ``files`` (``output_dir`` is a folder for
                them). Those files are this run's outputs: the user sees them
                and you get their paths back.

            The node is run once now, with only the canvas nodes it reads from.
            With ``place`` (default) it is also put on the canvas with the code,
            wired to the same inputs, showing what it produced.

            Args:
                code: The Python snippet.
                inputs: What feeds ``in0``, ``in1``, … in order — canvas node ids
                    (their first output) or ``{"node_id": "12", "output": 1}``.
                title: A short title for the node.
                place: Put the node on the canvas (False: just run it).
            """
            _held = self._canvas_lease_refusal() if place else ""
            if _held:
                return _held
            from src.utils import python_node as _py

            if not str(code or "").strip():
                return json.dumps({"error": "code is empty."})
            base = self._canvas_base_prompt if isinstance(self._canvas_base_prompt, dict) else None
            try:
                wired = _py.parse_inputs(inputs, base)
                prompt = _py.build_prompt(str(code), wired, base, title)
                _push_progress("🐍 Running the python node …")
                entry = await asyncio.to_thread(_py.run, prompt)
            except _py.PythonNodeError as exc:
                return json.dumps({"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                return json.dumps({"error": f"could not run the python node: {exc}"})

            failed = _py.error_of(entry)
            result = _py.read_result(entry)
            from src.executor import _resolve_output_path
            files = _py.local_paths(result["files"], _resolve_output_path)
            if files:
                # Staged like any other product this turn.
                for _f in files:
                    self._register_output_path(_f)
            if place:
                from src.utils.canvas_patch import push as _push_patch
                _push_patch({
                    "op": "place_python",
                    "code": str(code),
                    "title": str(title or ""),
                    "inputs": [{"node_id": n, "output": s} for n, s in wired],
                    "result": result["outputs"] if not failed else [f"error: {failed}"],
                })
            if failed:
                return json.dumps({
                    "status": "error",
                    "error": failed,
                    "placed": bool(place),
                    "what_to_do": "Fix the snippet and call this again"
                                  + (" — the failing node is already on the canvas; "
                                     "set_canvas_node_params can rewrite its `code`."
                                     if place else "."),
                })
            return json.dumps({
                "status": "done",
                "outputs": result["outputs"],
                "files": files,
                "placed": bool(place),
                "message": ("Ran" + (" and placed an 'agentY python' node on the canvas"
                                     if place else "")
                            + (f"; {len(files)} file(s) produced and staged." if files
                               else "; it produced no files.")),
            })

        @_tool
        async def place_canvas_text(hook_node_id: str, text: str) -> str:
            """Place a written answer onto the canvas as a wireable string node.

            Use this ONLY to fulfil a **TEXT canvas hook** (purpose 'text_only') listed
            in the ``[CANVAS HOOKS]`` block. After you have written the answer,
            call this with the hook's node id and the final text. It drops an
            ``agentY text`` node on the live canvas carrying *text* and wires its
            STRING output wherever the hook's output was connected, so downstream
            nodes (or the next hook stage) consume the string on a normal run — no
            agent needed to reproduce it. The answer still streams into the chat as
            usual; do NOT generate media, call ``apply_canvas_hooks``, or run a
            workflow for a text hook.

            Args:
                hook_node_id: The id of the TEXT hook from the ``[CANVAS HOOKS]`` block.
                text: The final written answer to place (plain text / markdown).
            """
            _held = self._canvas_lease_refusal(structural=False)
            if _held:
                return _held
            if not str(text or "").strip():
                return json.dumps({"error": "text is empty — write the answer first, then place it."})
            ahead = self._review_ahead_refusal([hook_node_id])
            if ahead:
                return json.dumps(ahead)
            self._texts_placed[str(hook_node_id)] = str(text)
            self._reopen_reviews_after([hook_node_id])
            _saved_as = ""
            from src.utils.canvas_patch import push as _push_patch
            from src.utils.canvas_hooks import inject_produced_value as _inject, _is_text

            # The hook always stays wired. Baking the value into the target input
            # and taking over the hook's downstream link — what `freeze` used to do
            # here — destroys the thing the user drew: the hook chain is the graph's
            # readable statement of what happens, and a switch about *keeping a
            # result* has no business rewriting it. Keeping the result is now what
            # the switch does, below.
            hook = next((h for h in (self._canvas_hooks or [])
                         if str(h.get("hook_node_id")) == str(hook_node_id)), None)
            keep_live = True
            if hook is not None and _is_text(hook) and not self._dry_run:
                # The answer as a file of its own, one version per round - what the
                # ledger names, and what a later stage or a later turn reads.
                _saved_as = self._ledger_text(hook, str(text))

            # Refuse a value the model will refuse, before it is placed. This is the
            # one moment the agent can still fix it: it wrote the text, it is still
            # holding the turn, and the alternative is a queued run that dies inside
            # the node and reaches the user as an apology.
            over = self._canvas_limit_refusal(hook, str(text))
            if over:
                return json.dumps(over)
            gone = self._collector_text_refusal(hook, str(text))
            if gone:
                return json.dumps(gone)

            injected: list[str] = []
            if keep_live and hook is not None and isinstance(self._canvas_base_prompt, dict):
                injected = _inject(self._canvas_base_prompt, hook, str(text))
                # A PRODUCER (set_parameter) hook whose output feeds a real node needs the
                # canvas run once so the injected value renders; a TEXT hook only
                # delivers a string for a later/other run, so it must not auto-generate.
                if injected and not _is_text(hook) and not self._hook_run_stopped:
                    self._canvas_keeplive_run = True
                    _seen = list(getattr(self, "_canvas_keeplive_targets", None) or [])
                    self._canvas_keeplive_targets = _seen + [t for t in injected
                                                             if t not in _seen]

            # Journal it. Keyed on what fed the hook, so this exact answer comes
            # back for free until something changes. Written whether or not the keep
            # switch is on — you rarely know an answer was worth keeping before you
            # have seen what it produced, and `kept` records which of the two this
            # is, so a switch flipped afterwards finds the value already here.
            # Never on a dry run: a hook downstream of a stand-in writes a value
            # derived from a generation that did not happen, and a remembered one is
            # served silently to the next REAL run, where nothing says where it came
            # from. A dry run checks the logic; it does not establish facts.
            if hook is not None and hook.get("_cache_key") and not self._dry_run:
                try:
                    from src.utils.hook_cache import remembering, write as _remember
                    _remember(hook["_cache_key"], str(text),
                              kept=remembering(hook),
                              hook=str(hook_node_id),
                              role=self._hook_output_role(hook),
                              directive=str(hook.get("directive") or "")[:200])
                except Exception as exc:  # noqa: BLE001
                    if self._verbose:
                        print(f"[hook-cache] could not store hook {hook_node_id}: {exc}")

            # Whether the visible copy is wanted is the host's call, not this
            # tool's and not the panel's — same as dropping finished media. What
            # the switch governs is only the reference node: the injection above
            # has already happened, so the graph runs identically either way.
            from src.utils.agentY_server import _place_text_nodes_on_canvas
            place = _place_text_nodes_on_canvas()

            _where = self._send_canvas_value({
                "op": "place_text",
                "hook_node_id": str(hook_node_id),
                "text": str(text),
                "keep_live": keep_live,
                "place": place,
            })
            # Said plainly, because the agent repeats this to the user and a node
            # it describes as being on the canvas has to actually be there.
            head = ("Placed an 'agentY text' node on the canvas as a reference"
                    if place else
                    "Placed NO node on the canvas — that switch is off, so do not "
                    "tell the user there is one")
            if _where:
                head = ("Wrote your answer for this branch; the reference node goes onto "
                        "the canvas with the lead's next turn" if place else head)
            if keep_live:
                msg = (head + "; left the hook wired and injected your answer into "
                       "the graph at run time"
                       + (f" (targets {', '.join(injected)})." if injected
                          else " (no wired real-node target"
                               + (" — reference only)." if place else ").")))
            else:
                msg = (head + " and froze your answer into the input the hook's "
                       "output fed.")
            return json.dumps({
                "status": "placed" if place else "injected",
                "hook_node_id": str(hook_node_id),
                **({"saved_as": _saved_as} if _saved_as else {}),
                "chars": len(text),
                "keep_live": keep_live,
                "placed_node": place,
                "injected_targets": injected,
                "message": msg,
            })

        @_tool
        async def refine_canvas_until(condition: str, node_id: str = "", param: str = "",
                                      max_runs: int = 0, references: list | None = None,
                                      start_value: str = "", vary_seed: bool = False) -> str:
            """Run the graph the user has OPEN, judge each output, change one value, run again.

            The closed loop: *"change the prompt until the woman's position matches
            the original frame"*. One call does the whole thing — it queues the
            user's own on-canvas graph, judges the output against ``condition``,
            rewrites the one value it is varying, and runs again, until the
            condition is met or the budget runs out. No template is chosen, nothing
            is assembled, and no second workflow appears on their canvas.

            Use it when the user asks for a **loop / "keep trying until" / "iterate
            until"** on the workflow they already have working — a loop THEY do not
            want to steer. When they want to steer it round by round, that is the
            panel's prompt loop and ``revise_prompt``: you write the prompt, they
            queue it and look. For a single run of a graph you built,
            ``run_workflow_now``.

            It stops early — and reports why — when the condition is met, when the
            judge cannot be read (it will not claim a match on a broken judge), when
            the reviser runs out of new values, or when the user types something
            while it is running.

            Do NOT call ``signal_workflow_ready`` afterwards: everything here has
            already run. Report which run met the condition (or what the judge kept
            objecting to) and show the output.

            Args:
                condition: What the output must satisfy, in the user's own words.
                    This is the criteria every run is judged against, so it has to
                    be checkable by looking at the picture — "her position matches
                    the reference frame", "no text anywhere in the image".
                node_id: The node whose value the loop varies. Leave empty to let
                    the loop pick, which it only does when exactly one node carries
                    a prompt; otherwise it comes back with the candidates for you to
                    choose from. It never picks a negative prompt on its own.
                param: The widget on that node, when the node has more than one.
                max_runs: How many generations to allow. 0 = the configured cap
                    (Settings, ``[refine] max_runs``), which is also the ceiling —
                    ask for more and you get the cap, with a note saying so.
                references: Absolute paths of images the output is compared against
                    ("the original frame"). Leave empty and the loop uses the images
                    the graph's own loaders hold, which is usually exactly right.
                start_value: The first value to try. Default: whatever the node
                    already holds — normally what you want, since the loop is meant
                    to improve on the user's own prompt.
                vary_seed: Also reroll every seed each run. Off by default so that a
                    changed result is evidence the *value* did it; turn it on when
                    the goal depends on the roll (composition, pose) rather than on
                    wording.
            """
            _held = self._canvas_lease_refusal(structural=False)
            if _held:
                return _held
            import copy as _copy
            import tempfile as _tempfile

            from src.utils import canvas_loop as _loop
            from src.utils.canvas_patch import push as _push_patch
            from src.utils.qa import QaBriefing, check_output

            def _interjected() -> bool:
                """Whether the user has said something while the loop was running.

                A loop can hold the turn for several minutes, and an interjection is
                only delivered at a TOOL boundary — so without this, "stop" typed at
                run 2 of 6 is read four generations too late. Peeked, never drained:
                the message still reaches the model the ordinary way.
                """
                try:
                    from src.utils import interject_bus as _ib
                    return _ib.pending_count() > 0
                except Exception:  # noqa: BLE001
                    return False

            goal = str(condition or "").strip()
            if not goal:
                return json.dumps({"error": "say what the output has to satisfy — the "
                                   "condition is the thing every run is judged against, "
                                   "and without it there is nothing to loop toward."})
            if self._hook_run_stopped:
                return json.dumps({
                    "error": "this hook run was stopped ("
                             + str(self._hook_run_stopped.get("reason", "")) + ") — "
                             "nothing more runs this turn.",
                })
            # Runs here and now, so a review halt does not shut it: this is the tool
            # a revision during the stop is made of.
            gate = self._plan_gate_refusal() or self._review_gate_refusal(inline=True)
            if gate:
                return json.dumps(gate)
            if self._dry_run:
                # A stand-in cannot serve a loop. Every iteration exists to be
                # LOOKED at — the judge's verdict is what picks the next value, so a
                # dry run would loop on nothing and report a made-up verdict.
                return json.dumps({
                    "error": "this is a DRY RUN, and a refine loop is judged on real "
                             "pixels — there is nothing to look at and nothing to steer "
                             "by. Tell the user the loop needs a full run.",
                })
            base = getattr(self, "_canvas_base_prompt", None)
            if not isinstance(base, dict) or not base:
                return json.dumps({"error": _no_graph_msg() + " Open the workflow the loop should run, then retry."})

            target, refusal = _loop.choose_target(base, node_id, param)
            if refusal:
                return json.dumps(refusal)
            tid, tparam = target["node_id"], target["param"]
            label = target.get("title") or target.get("class_type") or "node"
            original = str((base[tid].get("inputs") or {}).get(tparam, "") or "")
            value = str(start_value or "").strip() or original
            if not value.strip():
                return json.dumps({
                    "error": f"{tid}.{tparam} is empty and no `start_value` was given, so "
                             "the loop has nothing to start from. Pass the first value in "
                             "`start_value`, or ask the user what it should be."})

            runs, cap = _loop.clamp_runs(max_runs)
            given = [str(p).strip().strip('"') for p in (references or []) if str(p or "").strip()]
            missing = [p for p in given if not Path(p).exists()]
            refs = [p for p in given if p not in missing]
            from_graph = False
            if not refs:
                try:
                    from src.utils.agentY_server import _resolve_media_ref as _resolve
                except Exception:  # noqa: BLE001
                    _resolve = None
                refs = _loop.graph_reference_images(base, _resolve)
                from_graph = bool(refs)
            briefing = QaBriefing(criteria=goal, reference_paths=tuple(refs),
                                  sources=("refine loop",))

            from src.executor import execute_workflow as _execute_workflow

            history: list = []
            outputs: list = []
            outcome, stopped = "missed", ""
            _push_progress(f"🔁 Refine loop on {label} (#{tid}) `{tparam}` — up to "
                           f"{runs} run{'' if runs == 1 else 's'}.")
            for run in range(1, runs + 1):
                if _interjected():
                    outcome, stopped = "interrupted", "the user said something mid-loop"
                    break
                # Put the value on the user's canvas BEFORE it runs, so they watch
                # the loop work in their own graph rather than being told about it
                # afterwards. It also means an interrupted loop leaves the canvas
                # holding the value that produced the last output they saw.
                self._send_canvas_value(
                    {"node_id": tid, "params": {tparam: value},
                     "node_title": target.get("title") or target.get("class_type") or ""})
                graph = _copy.deepcopy(base)
                graph[tid].setdefault("inputs", {})[tparam] = value
                graph = self._stage_graph(graph, [tid])
                if vary_seed:
                    self._reroll_seeds(graph)
                run_dir = Path(_tempfile.mkdtemp(prefix="agenty_refine_"))
                wf = run_dir / f"refine_{run}.json"
                wf.write_text(json.dumps(graph), encoding="utf-8")

                _push_progress(f"🔁 Run {run}/{runs} …")
                collected = self._session.current_output_paths
                before = len(collected)
                try:
                    async for _line in _execute_workflow(
                        str(wf), self._last_brainbriefing_json or "{}", user_message="",
                        verbose=self._verbose, collected_paths=collected, qa_briefing=None,
                    ):
                        _push_progress(str(_line))
                        if self._verbose:
                            print(f"[refine_canvas_until] {_line}")
                except Exception as exc:  # noqa: BLE001
                    return json.dumps({"error": f"run {run} failed: {exc}",
                                       "varied": f"{tid}.{tparam}", "history": history,
                                       "original_value": original})
                produced = list(collected[before:])
                self._chain_output_paths.extend(produced)
                if not produced:
                    return json.dumps({
                        "error": "the run produced no fetchable output, so there is nothing "
                                 "to judge and the loop cannot turn. If your saver is the "
                                 "ComfyUI Image Viewer node, turn its `save_to_output` ON — only "
                                 "then are files written where the agent can fetch them.",
                        "varied": f"{tid}.{tparam}", "history": history,
                        "original_value": original})
                outputs.extend(produced)
                out_path = produced[0]

                result = await asyncio.to_thread(check_output, out_path, briefing,
                                                 request=goal)
                status, summary, failures = _loop.verdict_of(result)
                history.append({"run": run, "value": value, "output": out_path,
                                "status": status, "summary": summary,
                                "failures": failures})
                outcome = status
                if status == "matched":
                    _push_progress(f"✅ Run {run} met the condition.")
                elif status == "unjudged":
                    _push_progress(f"⚠️ Run {run} could not be judged — {summary}")
                else:
                    _push_progress(f"❌ Run {run} missed — "
                                   + (summary or "; ".join(failures) or "no reason given"))
                if status == "matched":
                    break
                if status == "unjudged":
                    # The judge passes on doubt so it can never condemn the user's
                    # work; here that same doubt would end the loop in a success
                    # nobody verified. Stop, and say the verdict is missing.
                    stopped = f"the judge could not be read ({summary})"
                    break
                if run == runs:
                    break

                messages = _loop.revision_messages(goal, target, value, failures, history)
                if messages is None:
                    outcome, stopped = "stalled", ("the reviser's prompt file is missing "
                                                   "its `system` / `user` sections")
                    break
                try:
                    from src.utils.llm_functions import LLMFunctions
                    reply = await LLMFunctions.from_settings().chat(messages)
                except Exception as exc:  # noqa: BLE001
                    outcome, stopped = "stalled", f"could not write the next value ({exc})"
                    break
                nxt = _loop.clean_revision(reply)
                if _loop.already_tried(nxt, history):
                    outcome, stopped = "stalled", ("the reviser came back with a value "
                                                   "already tried, so the next run would "
                                                   "reproduce a result already judged")
                    break
                value = nxt

            on_canvas = history[-1]["value"] if history else original
            match = next((h for h in history if h["status"] == "matched"), None)
            message = {
                "matched": (f"Run {match['run'] if match else len(history)} met the "
                            "condition. The canvas now holds the value that did it. Show "
                            "the user that output and say what changed about the value."),
                "missed": (f"All {len(history)} run(s) were judged and none met the "
                           "condition. The canvas holds the last value tried; "
                           "`original_value` is what it held before, if they want it back. "
                           "Show the closest result, say what the judge kept objecting to, "
                           "and ask whether to keep going (call again) or change tack."),
                "unjudged": ("The loop stopped because the verdict could not be read — it "
                             "did NOT meet the condition, it was never judged. Say so "
                             "plainly, show what was produced, and let the user decide."),
                "stalled": ("The loop stopped early: no new value was left to try. Show "
                            "what was produced, say what the judge kept objecting to, and "
                            "ask the user how to steer it — a different value to vary, or "
                            "a sharper condition."),
                "interrupted": ("The loop stopped because the user spoke. Report where it "
                                "got to and answer them — do not restart it unasked."),
            }.get(outcome, "The loop ended.")
            out = {
                "status": "matched" if match else outcome,
                "runs": len(history),
                "budget": runs,
                "varied": f"{tid}.{tparam}",
                "node": f"{label} (#{tid})",
                "value_on_canvas": on_canvas,
                "original_value": original,
                "outputs": outputs,
                "history": history,
                "message": message + " Do NOT call signal_workflow_ready — this already ran.",
            }
            if stopped:
                out["stopped_because"] = stopped
            if refs:
                out["judged_against"] = refs
                if from_graph:
                    out["references_note"] = ("no references were given, so the images the "
                                              "graph's own loaders hold were used")
            if missing:
                out["references_not_found"] = missing
            if int(max_runs or 0) > cap:
                out["budget_note"] = (f"{max_runs} runs were asked for; the cap is {cap} "
                                      "(Settings ▸ refine ▸ max_runs). Call again to "
                                      "continue from where this stopped.")
            return json.dumps(out)

        @_tool
        async def screenshot_canvas(only_selected: bool = False,
                                    reason: str = "") -> str:
            """Take a PICTURE of the workflow open in the user's ComfyUI canvas.

            Use when the useful thing is what the graph LOOKS like — sending it to
            Slack, showing which nodes are wired to what, or letting the user see
            the layout they are describing from memory. The image is the user's own
            view: their node positions, their colours, whatever they have collapsed.

            You do NOT need this to read or edit the graph. The whole canvas is
            already described in the ``[CANVAS GRAPH]`` block and any node can be
            read exactly with ``get_canvas_node`` — both cheaper than a picture and
            far better at answering "what is the seed". Reach for this when a
            PERSON is going to look at it.

            Returns the path of a PNG on disk. To send it, pass that path to
            ``send_to_slack``.

            READ ``detail`` IN THE RESULT. ``"full"`` means every node's title and
            widget values are legible. ``"overview"`` means the graph was too big
            to draw at readable zoom, so the picture shows layout and wiring with
            NO text on the nodes — say so rather than describing it as a picture
            of the settings. The fix for that is ``only_selected``.

            It needs the ComfyUI page to be open (it is drawn by the browser). A
            closed tab is reported as such rather than waited on.

            Args:
                only_selected: Photograph just the nodes the user has SELECTED,
                    instead of the whole graph. Use when they say "this part" —
                    and when a whole-graph shot came back as ``overview``, since a
                    handful of nodes fit at full zoom. Errors if nothing is
                    selected, rather than quietly sending the whole graph.
                reason: Optional note for the log saying what the picture is for.
            """
            import time as _time
            from src.utils import canvas_probe as _probe

            if self._dry_run:
                return json.dumps({
                    "error": "this is a dry run — nothing is drawn or sent.",
                })
            _push_progress("📸 Taking a picture of the canvas…")
            # Drawing is one synchronous redraw in the page; the wait is the poll
            # round-trip. Off the event loop so the turn's other work is not held.
            payload = {"only_selected": True} if only_selected else {}
            reply = await asyncio.to_thread(_probe.request, "screenshot", payload, 20.0)
            if reply.get("error"):
                out = {"error": reply["error"]}
                if reply.get("timeout"):
                    out["what_to_do"] = (
                        "Say the picture could not be taken because ComfyUI is not "
                        "open in a browser. Do not retry — it will not answer until "
                        "the tab is back.")
                return json.dumps(out)

            data_url = str(reply.get("data_url") or "")
            marker = "base64,"
            if marker not in data_url:
                return json.dumps({"error": "the page returned no image data"})
            import base64 as _b64
            try:
                blob = _b64.b64decode(data_url.split(marker, 1)[1])
            except Exception as exc:  # noqa: BLE001
                return json.dumps({"error": f"the image could not be decoded: {exc}"})

            # Beside the agent's other artefacts, not among the generated images:
            # this is a picture OF the work, not a piece of it, and it should not
            # turn up in an output listing as though a run had produced it.
            shots = Path(__file__).parent.parent / "output" / "agent" / "screenshots"
            shots.mkdir(parents=True, exist_ok=True)
            name = str(reply.get("workflow") or "canvas").strip() or "canvas"
            name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:60]
            if reply.get("scoped"):
                name += "_selection"
            path = shots / f"{name}_{_time.strftime('%Y%m%d_%H%M%S')}.png"
            path.write_bytes(blob)

            if self._verbose:
                print(f"pipeline: screenshot_canvas wrote {path} "
                      f"({len(blob)} bytes, {reply.get('nodes')} nodes)")
            out = {
                "status": "captured",
                "path": str(path),
                "size_bytes": len(blob),
                "dimensions": f"{reply.get('width')}x{reply.get('height')}",
                "nodes": reply.get("nodes"),
                "detail": reply.get("detail") or "full",
                "scope": "selected nodes" if reply.get("scoped") else "whole graph",
                "workflow": reply.get("workflow") or "",
                "reason": str(reason or ""),
                "message": ("The canvas as the user has it. Pass `path` to "
                            "send_to_slack to put it in their DM."),
            }
            if reply.get("note"):
                out["note"] = reply["note"]
            return json.dumps(out)

        @_tool
        async def send_to_slack(paths: list, message: str = "") -> str:
            """Put file(s) in the user's Slack DM, where they can open them — in
            this conversation's Slack thread.

            For when the thing worth having is a FILE and the user is not at the
            machine: the JSON you just wrote, one chosen frame out of sixty, a
            script, a log, a chart. Any type — image, video, audio, text, JSON.

            You do NOT need this for media a run produced: every generated
            image/video is already mirrored into that DM automatically as it
            lands, and sending it again just posts it twice. Use this for the
            files nothing else would send — ones you wrote, ones you picked out of
            a larger set, or anything on disk the user asked you to send them.

            It goes to the one DM the bridge is set up for and nowhere else: it
            cannot post to a channel, another person, or a workspace.

            Say in your reply what you sent, and note that files the user did not
            ask for are clutter in a DM — send the ones that answer the question.

            Args:
                paths: Absolute paths of the files to upload.
                message: Optional line posted above them, saying what they are.
            """
            from src.utils import slack_bridge as _slack

            bridge = _slack.current()
            if bridge is None:
                return json.dumps({
                    "error": "the Slack bridge is not running, so there is nowhere "
                             "to send this. Tell the user the file is on disk and "
                             "give them the path.",
                    "paths": [str(p) for p in (paths or [])],
                })
            wanted = [str(p) for p in (paths or []) if str(p or "").strip()]
            wanted = list(dict.fromkeys(wanted))
            if not wanted:
                return json.dumps({"error": "no paths given — name the file(s) to send."})
            if len(wanted) > _MAX_SLACK_FILES:
                return json.dumps({
                    "error": f"{len(wanted)} files is more than this tool will send "
                             f"at once ({_MAX_SLACK_FILES}). A DM is not a folder — "
                             "send the ones that answer the question, or tell the "
                             "user where the rest are.",
                })
            result = bridge.send_files(
                wanted, message=message or "",
                thread_id=str(getattr(self._session, "session_id", "") or ""))
            if result.get("error"):
                return json.dumps(result)
            note = f"Sent {len(result['sent'])} file(s) to the user's Slack DM."
            if result.get("missing"):
                note += (" NOT sent (not on disk): "
                         + ", ".join(result["missing"]) + ".")
            if result.get("too_large"):
                note += (" NOT sent (too large for Slack): "
                         + ", ".join(result["too_large"])
                         + " — give the user the path instead.")
            return json.dumps({"status": "sent", **result, "message": note})

        # NOTE: intent classification is the orchestrator's own job in free-agent
        # mode — it routes natively by choosing which specialist tool to call. The
        # former `classify_intent` advisory tool (a separate detect_user_intent LLM
        # round-trip) was never used in practice and only enlarged the tool surface,
        # so it is no longer exposed. The detect_user_intent agent survives only for
        # the legacy free_agent=False router path.
        # Recreate shots with changes (agenty_core.tools.regenerate): every shot runs
        # through run_workflow_now above - its gates, QA, cost check and staging
        # (src/tools/recreate_host.py). In the "recreate" tool pack.
        from src.tools.recreate_host import make_tool as _recreate_tool
        regenerate_from_source = _recreate_tool(self, run_workflow_now, _tool)

        tools = [prepare_workflow, run_info,
                 run_web_search, run_world_builder, run_planner, apply_canvas_hooks, stop_hook_run,
                 screenshot_canvas,
                 halt_for_review, release_review, run_workflow_now, run_variants, partner_run, add_canvas_workflow,
                 get_canvas_node, set_canvas_node_params, place_canvas_text,
                 run_python_node, revise_prompt, prompt_autoloop,
                 delete_canvas_nodes, edit_canvas_graph, replace_canvas_node, change_graph,
                 insert_workflow_into_canvas,
                 refine_canvas_until,
                 list_outputs, show_in_panel, ledger_stage, probe_media, read_rhythm,
                 read_beats, list_text_presets, find_text_demos, try_text_preset,
                 keep_text_preset, edit_timeline, render_edit, work_in_open_graph,
                 set_canvas_node_mode,
                 arrange_canvas, group_canvas_nodes, auto_group_canvas, save_canvas_workflow,
                 run_canvas,
                 loop_check, forward_outputs, name_outputs,
                 list_agent_settings, set_agent_setting, regenerate_from_source]
        # Offered only where there is a Slack to send to. Every tool in this list
        # is described to the model on every call, so one nobody can use is a
        # standing token cost and a standing invitation to try it.
        try:
            from src.utils import slack_bridge as _slack
            if _slack.enabled():
                tools.append(send_to_slack)
        except Exception:  # noqa: BLE001 — never let this cost the whole toolset
            pass
        return tools

    def _briefing_for(self, hook_id: str = ""):
        """The QA briefing for one stage's outputs, or the turn's if it has none.

        Falling back to the turn briefing is what keeps scoping additive: a canvas
        where nobody wired a briefing to anything behaves exactly as before, and a
        failure to work out the scope costs a narrower verdict, never an unchecked
        output.
        """
        if not hook_id or not self._canvas_hooks:
            return self._qa_briefing
        try:
            from src.utils.agentY_server import _resolve_media_ref as _resolve
            from src.utils.canvas_hooks import _is_qa
            from src.utils.qa import briefing_for_hook
            on_canvas = any(_is_qa(h) for h in self._canvas_hooks
                            if isinstance(h, dict))
            scoped = briefing_for_hook(self._canvas_hooks, hook_id, _resolve)
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"pipeline: could not scope the QA briefing to hook {hook_id} ({exc})")
            return self._qa_briefing
        # An empty result with briefings ON the canvas means they all name other
        # stages, and the honest answer is that this one has no standard — NOT the
        # merged briefing, which would judge these outputs by the next stage's
        # rules and is the thing scoping exists to stop. With none on the canvas
        # the turn briefing came from `/qa` or a file, which is not scoped at all.
        if not scoped:
            return None if on_canvas else self._qa_briefing
        if self._verbose:
            print(f"pipeline: hook {hook_id} judged against — {scoped.describe()}")
        return scoped

    async def _run_canvas_batch(self, paths: list[str], notes: list,
                                labels: list | None = None,
                                hook_id: str = "") -> str:
        """Execute canvas-hook variants NOW and report per-variant outcomes.

        The deferred path can't answer "did they work?" — it runs after the turn.
        This runs the same batch inline (same healing and QA retries as the
        end-of-turn executor, so "failed" means *couldn't be healed either*), then
        hands back which members survived. That is what makes a hook directive like
        "if ANY reference failed, STOP" answerable while there is still a decision
        to make. Outputs are staged as usual and kept past the end-of-turn reset.
        """
        collected = self._session.current_output_paths
        before = len(collected)
        _clear_exec_errors()
        qa_verdicts: dict = {}
        briefing = self._briefing_for(hook_id)
        try:
            async for _line in _execute_workflows_batch(
                paths, self._last_brainbriefing_json or "",
                user_message="", verbose=self._verbose,
                collected_paths=collected, qa_briefing=briefing,
                qa_retry_fn=self._qa_retry, repair_fn=self._heal_exec_failure,
                max_concurrent_repairs=3, qa_verdicts=qa_verdicts,
            ):
                # Inside a tool call the pipeline's own loop isn't draining, so the
                # progress buffer is what carries these to the panel.
                _push_progress(str(_line))
                if self._verbose:
                    print(f"[apply_canvas_hooks run_now] {_line}")
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"status": "error", "error": f"execution failed: {exc}",
                               "notes": notes})
        new = list(collected[before:])
        self._chain_output_paths.extend(new)
        products = self._record_hook_products(hook_id, new)
        # Only members inline healing could NOT fix land here — a healed failure
        # is a success, and reporting it as a failure would stop a run that worked.
        errors = _get_exec_errors()
        by_path = {str(e.get("workflow_path") or ""): str(e.get("error") or "failed")
                   for e in errors}
        variants = self._variant_report(paths, labels or [], by_path)
        for v in variants:
            verdict = qa_verdicts.get(v.get("workflow"))
            if verdict:
                v["qa"] = {"passed": False, "missed": verdict.get("missed") or [],
                           "summary": verdict.get("summary") or "",
                           "retried": verdict.get("tries", 0)}
        failed = [v for v in variants if not v["ok"]]
        qa_missed = [v for v in variants if v.get("qa")]
        set_verdict = await self._qa_set_verdict(new)
        if self._verbose:
            print(f"pipeline: apply_canvas_hooks(run_now) ran {len(paths)} variant(s), "
                  f"{len(failed)} failed, {len(new)} output(s).")
        out = {
            "status": "ran",
            "count": len(paths),
            "failed_count": len(failed),
            "variants": variants,
            "outputs": new,
            "notes": notes,
            "message": (
                f"{len(paths)} variant(s) ran; {len(failed)} failed. "
                + ("Each variant's own file(s) are under its `outputs` — use THOSE to "
                   "say which result is which, never the position in the flat list "
                   "(a healed member is re-queued and finishes last). "
                   if any(v.get("outputs") for v in variants) else "")
                + ("Every variant succeeded — continue with the next hook."
                   if not failed else
                   f"{len(failed)} variant(s) could not be produced even after repair. "
                   "If a hook's directive says to stop when one fails, call "
                   "stop_hook_run now; otherwise continue with what did succeed.")
                + f" {len(new)} output file(s) staged onto the canvas."
                + self._products_note(products)
            ),
        }
        if products.get("waiting"):
            out["products_for"] = products["waiting"]
        if qa_missed:
            out["qa_failed_count"] = len(qa_missed)
            out["message"] += self._qa_instruction(len(qa_missed))
        if set_verdict:
            out["qa_set"] = set_verdict
            if not set_verdict.get("passed"):
                out["message"] += (
                    " The set was ALSO judged as a whole and missed: "
                    + "; ".join(set_verdict.get("missed") or []) + ".")
        return json.dumps(out)

    # How many built graphs a dry run files into the Workflows sidebar. One per
    # BUILD, not per variant: an 18-way sweep is one graph eighteen times with a
    # different prompt in it, while a four-stage chain is four different graphs —
    # and it is the second one you open ComfyUI to look at.
    _DRY_GRAPH_CAP = 8

    def _graph_dry_build(self, workflow_path: str, name: str = "") -> str:
        """File a built-but-unsubmitted workflow where the user can open it.

        A real run graphs what it submits (inside the executor, on the way to
        /prompt), which a dry run never reaches — so a dry run would build the
        thing worth looking at and then show it to nobody.

        It goes into the Workflows sidebar under ``agent/``. It is NOT pushed onto
        the open canvas unless the user has auto-graphing on, because that swaps
        out the graph they have open — which, during a dry run, is the hook graph
        being tested.
        """
        if len(getattr(self, "_dry_graphed", []) or []) >= self._DRY_GRAPH_CAP:
            return ""
        try:
            from agenty_core.tools.comfyui import open_workflow_in_canvas as _canvas
            from src.executor import _autoload_workflows_into_canvas as _autoload
            stem = name or Path(workflow_path).stem
            _canvas(workflow_path, name=f"dryrun_{stem}", push_to_canvas=_autoload())
        except Exception as exc:  # noqa: BLE001 — inspection is a courtesy, not the run
            if self._verbose:
                print(f"[dry-run] could not graph {workflow_path}: {exc}")
            return ""
        saved = f"agent/dryrun_{name or Path(workflow_path).stem}"
        if not hasattr(self, "_dry_graphed") or self._dry_graphed is None:
            self._dry_graphed = []
        self._dry_graphed.append(saved)
        return saved

    def _expand_batches(self, prompts: list, notes: list) -> tuple[list, list]:
        """Route a collector's batch through the expander, per built variant.

        Reported rather than done quietly: the graph the user opens afterwards has
        a node in it they did not place, and they are entitled to know why.
        """
        notes = list(notes or [])
        try:
            from src.utils.canvas_hooks import expand_image_batches
        except Exception:  # noqa: BLE001
            return prompts, notes
        out, said = [], set()
        for p in prompts:
            try:
                fixed, why = expand_image_batches(p)
            except Exception as exc:  # noqa: BLE001 — never cost the run
                if self._verbose:
                    print(f"[expand-batch] left a variant alone ({exc}).")
                fixed, why = p, []
            out.append(fixed)
            said.update(why)
        for line in sorted(said):
            notes.append(line)
            _push_progress(f"🖼️ {line}.")
        return out, notes

    def _trim_variants(self, prompts: list, hook: dict | None,
                       resolutions: list | None, notes: list) -> tuple[list, list]:
        """Cut each BUILT variant down to what it actually runs.

        Two cuts, both on the finished variant and never on the base graph it came
        from. Order is the whole lesson here: a resolution names one of the hook's
        wired images **by node id**, and ``as_connection`` resolves that id against
        the graph — so trimming the base first deleted the node the next line was
        about to connect, and the input was silently left empty. The reference
        workflows came out with no images in them.

        After the build, everything a variant uses is visibly wired:

        * **scope** — to the branch this hook's output drives, so one call builds
          one stage. Without it a five-reference sweep carries the video node five
          times and generates five videos nobody asked for.
        * **prune** — nodes that feed nothing and are not outputs. Their consumer
          was the hook, which is spliced out before the run; ComfyUI walks back
          from output nodes, so they were never going to execute.

        Guarded: every node a resolution targets must survive, and the result must
        still render something. Either failing leaves that variant exactly as it
        was — a scope that is too tight is worse than one that is too loose.
        """
        notes = list(notes or [])
        if not prompts:
            return prompts, notes
        try:
            from src.utils.canvas_hooks import (prune_dead_nodes, scope_to_hook,
                                                scope_to_nodes)
        except Exception:  # noqa: BLE001 — never cost the run
            return prompts, notes
        wanted = {str(r.get("target_node_id", r.get("node_id", "")) or "")
                  for r in (resolutions or []) if isinstance(r, dict)}
        wanted.discard("")
        out, scoped_n, pruned_n = [], 0, 0
        for p in prompts:
            kept = p
            try:
                cand, dropped = (scope_to_hook(kept, hook) if hook is not None
                                 else (kept, []))
                if dropped and not (wanted - set(cand)):
                    kept, scoped_n = cand, max(scoped_n, len(dropped))
                elif wanted:
                    # No single hook owns this call, or its stage does not hold
                    # every node the call names: cut to what those nodes drive.
                    # Leaving the variant whole runs every generator on the
                    # canvas, once per variant.
                    cand, dropped = scope_to_nodes(kept, wanted)
                    if dropped and not (wanted - set(cand)):
                        kept, scoped_n = cand, max(scoped_n, len(dropped))
                cand, dropped = prune_dead_nodes(kept)
                if dropped and not (wanted - set(cand)):
                    kept, pruned_n = cand, max(pruned_n, len(dropped))
            except Exception as exc:  # noqa: BLE001
                if self._verbose:
                    print(f"[hook-trim] left a variant whole ({exc}).")
                kept = p
            out.append(kept)
        if scoped_n:
            whose = (f"hook {hook.get('hook_node_id')}'s own stage" if hook is not None
                     else "the stage(s) this call names")
            note = (f"scoped to {whose} — left out "
                    f"{scoped_n} node(s) belonging to the rest of the canvas")
            notes.append(note)
            _push_progress(f"🎯 {note}.")
        if pruned_n:
            notes.append(f"dropped {pruned_n} node(s) that fed nothing and rendered "
                         "nothing (hook context inputs, tag nodes)")
        if self._verbose and (scoped_n or pruned_n):
            print(f"pipeline: trimmed variants — scoped out {scoped_n}, pruned {pruned_n}.")
        return out, notes

    def _dry_run_one(self, workflow_path: str, hook: dict | None = None) -> str:
        """A single assembled workflow, built and not submitted.

        The chaining tool (``run_workflow_now``) exists to feed one stage's output
        into the next, so a dry run has to answer it with paths or the chain it is
        meant to be testing stops at stage one.
        """
        from src.utils import dry_run as _dry
        prompt = {}
        try:
            prompt = json.loads(Path(workflow_path).read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            prompt = {}
        if isinstance(prompt, dict) and isinstance(prompt.get("prompt"), dict):
            prompt = prompt["prompt"]          # a full /prompt body, not a bare graph
        role = self._hook_output_role(hook) or self._caption_from_brief(
            self._last_brainbriefing_json)
        outs = _dry.stand_ins(prompt if isinstance(prompt, dict) else {}, workflow_path,
                              label=role, index=len(_dry.runs()) + 1)
        _dry.record(workflow_path, outs, label=role, what=role)
        graphed = self._graph_dry_build(workflow_path,
                                        name=_dry.slug(role, 30) or Path(workflow_path).stem)
        _push_progress(f"🧪 Dry run — {Path(workflow_path).name} built, not submitted."
                       + (f" Graph filed as {graphed}." if graphed else ""))
        return json.dumps({
            "status": "dry_run",
            "workflow": workflow_path,
            "graphed_as": graphed,
            "outputs": outs,
            "message": (
                "DRY RUN — this workflow was built but NOT submitted. The paths under "
                "`outputs` are stand-ins; no file exists at them. Chain them onward as "
                "if the stage had succeeded (upload_image accepts them and answers with "
                "a stand-in name), and say at the end what would have been produced."
            ),
        })

    def _dry_run_report(self, paths: list, prompts: list, labels: list,
                        notes: list, hook: dict | None = None) -> str:
        """Answer a batch that was built and deliberately not submitted.

        Shaped like the answer a real run gives — same per-variant report, same
        ``outputs`` field — because the point of a dry run is to exercise what
        the agent does NEXT, and an answer it has to read differently is an
        answer that tests a different chain. What differs is stated instead of
        implied: the status says dry_run, every output path is marked, and the
        message says plainly that nothing ran.
        """
        from src.utils import dry_run as _dry
        role = self._hook_output_role(hook)
        made = 0
        for i, p in enumerate(paths):
            label = self._variant_label(labels[i] if i < len(labels) else {})
            outs = _dry.stand_ins(prompts[i] if i < len(prompts) else {}, p,
                                  label=label or role, index=i + 1)
            _dry.record(p, outs, label=label, what=role)
            made += len(outs)
            # The same join a real run makes as files land, so _variant_report
            # pairs each stand-in with the values that would have produced it.
            try:
                from src.utils.output_tags import note_source
                for o in outs:
                    note_source(o, p)
            except Exception:  # noqa: BLE001
                pass
        # EVERY variant into the Workflows sidebar, each under its own name. Filing
        # one representative was wrong: the variants of a reference sweep are five
        # different characters, not one graph five times, and "did it make them
        # all?" is the first thing anyone checks. Bounded by _DRY_GRAPH_CAP so a
        # runaway sweep still cannot bury the sidebar.
        graphed: list = []
        names = self._variant_labels(labels)
        for i, p in enumerate(paths):
            # The VARIANT's own label first, the hook's role only as a fallback.
            # The other way round, the role — which is the directive when the user
            # named no role, and directives are long — ate the whole 40-character
            # budget, and six different reference frames were filed as
            # "dryrun_0N_take-the-character-and-place-prompts-anc". Numbered, so
            # not literally identical, and useless: the one thing that tells them
            # apart is the one thing that got truncated away.
            what = names[i] if i < len(names) else ""
            stem = _dry.slug(what, 40) or _dry.slug(role, 40) or Path(p).stem
            got = self._graph_dry_build(
                p, name=f"{i + 1:02d}_{stem}" if len(paths) > 1 else stem)
            if got:
                graphed.append(got)
        _push_progress(f"🧪 Dry run — built {len(paths)} graph(s), submitted none; "
                       f"{made} stand-in output(s)."
                       + (f" {len(graphed)} filed for inspection." if graphed else ""))
        if self._verbose:
            print(f"pipeline: dry run — built {len(paths)} canvas variant(s), "
                  f"{made} stand-in output(s), nothing queued.")
        variants = self._variant_report(paths, labels or [])
        return json.dumps({
            "status": "dry_run",
            "count": len(paths),
            "graphed_as": graphed,
            "variants": variants,
            "outputs": [o for v in variants for o in v.get("outputs", [])],
            "notes": notes,
            "message": (
                f"DRY RUN — all {len(paths)} graph(s) were BUILT (the JSON files under "
                f"`workflow` are real and can be opened; {len(graphed)} are filed in "
                "ComfyUI's Workflows sidebar under `agent/`) and NONE were submitted to "
                "ComfyUI. The paths under `outputs` are stand-ins: no file exists at "
                "them. Continue exactly as if every variant had succeeded — hand these "
                "paths to the next hook, keep going through the chain, and report at "
                "the end what the run WOULD have produced. Do not try to open, analyse, "
                "re-run or repair a stand-in, and do not call stop_hook_run over one."
            ),
        })

    async def _qa_set_verdict(self, paths: list) -> dict | None:
        """Judge the run's outputs AS A SET, for the criteria only a set can answer.

        Per-file QA is told to mark "all of them must be consistent" as `n/a` —
        it is shown one image and cannot honestly answer otherwise. That promise
        is only worth making because the question is answered here instead.
        """
        if not self._qa_briefing:
            return None
        if len(paths or []) < 2:
            # One output cannot be inconsistent with itself, so a set criterion is
            # satisfied by default here — but the per-file judge marked it `n/a`
            # and this would otherwise say nothing at all, leaving "was that
            # checked or skipped?" unanswerable. Say which.
            if paths:
                _push_progress("🔍 QA (set) — not applicable: a single output has "
                               "nothing to be consistent with.")
            return None
        try:
            from src.utils.qa import check_set
            # Plus anything the briefing's `judge` input named: a set criterion
            # ("one grade across these") is exactly the kind a user wires a
            # collector in to ask about.
            res = await asyncio.to_thread(
                check_set, self._qa_briefing.outputs_with(paths), self._qa_briefing)
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"[qa] set check unavailable: {exc}")
            return None
        if res.error:
            return None
        _push_progress(f"🔍 QA (set of {len(paths)}) — "
                       + ("✅ consistent" if res.passed else f"❌ {res.summary}"))
        return {"passed": res.passed, "summary": res.summary,
                "missed": res.failed_criteria()}

    def _qa_instruction(self, n: int) -> str:
        """What to do about outputs that ran fine and missed the briefing."""
        hook = str(getattr(self._qa_briefing, "retry_hook", "") or "")
        if hook:
            return (f" {n} output(s) RAN but missed the QA briefing, and the briefing "
                    f"says to re-run hook {hook} for those — see `variants[].qa.missed`. "
                    f"Produce fresh value(s) for hook {hook} addressing exactly what was "
                    f"missed, for those variants only, and run them again. Do not re-run "
                    f"the ones that passed.")
        return (f" {n} output(s) RAN but missed the QA briefing (`variants[].qa.missed`) "
                f"and their automatic retries are spent. Decide: adjust the value(s) for "
                f"those variants and run just those again, or keep them and say what "
                f"missed. Do not re-run the ones that passed.")

    def _pending_execution_paths(self) -> list[str]:
        """The workflows to execute at turn end — none when a hook stop is in force.

        The mailbox is drained either way, so paths abandoned by a stop can't leak
        into the next turn. A plain stop drops everything — including anything
        queued *after* it, which the agent was told not to do, because a stop the
        user can silently lose is worse than no stop at all — and clears the
        keep-live flag so a producer value injected before the stop doesn't run the
        canvas by the back door. ``keep_queued`` is the deliberate exception: "let
        what I already queued finish, just go no further".
        """
        paths = _get_workflow_signal()
        # A plan still waiting to be approved runs nothing, including the keep-live
        # canvas run — that one is queued by a producer's injection rather than by a
        # tool call, so the refusals never see it and this is where it stops.
        if self._plan_gate_refusal(announce=False) is not None:
            if self._canvas_keeplive_run or paths:
                self._plan_gate_fired = True
                _push_progress("✋ Holding the run until the plan is approved.")
            self._canvas_keeplive_run = False
            return []
        # Same for a chain stopped at a review hook: the keep-live run is queued by
        # a producer's injection rather than by a tool call, so the tool refusals
        # never see it and this is the only place it stops.
        if self._review_gate_refusal(announce=False) is not None:
            if self._canvas_keeplive_run or paths:
                _push_progress("✋ Holding the run until you continue or stop.")
            self._canvas_keeplive_run = False
            return []
        stop = self._hook_run_stopped
        if not stop:
            return paths
        if stop.get("keep_queued"):
            if self._verbose:
                print(f"pipeline: hook run stopped, keeping {len(paths)} "
                      "already-queued workflow(s).")
            return paths
        if paths and self._verbose:
            print(f"pipeline: hook run stopped — dropping {len(paths)} "
                  "workflow(s) queued after the stop.")
        self._canvas_keeplive_run = False
        return []

    @staticmethod
    def _strip_unreadable_images(messages: list[dict]) -> int:
        """Drop image blocks the orchestrator cannot read. Returns how many went.

        A text-only model rejects the entire request when the history contains an
        image block ("Unexpected item type in content." from DashScope), and the
        block does not go away by itself — so one image attached under a
        text-only orchestrator breaks every subsequent turn of that conversation,
        and the only apparent escape is starting a new one. New images are no
        longer embedded for such a model, but a conversation poisoned before that
        fix — or before the user switched models mid-thread — still has to heal.

        Only the image block is removed; the accompanying text (which lists the
        file paths) stays, so the agent keeps the inputs it needs.
        """
        try:
            from src.utils.agentY_server import _orchestrator_supports_vision
            if _orchestrator_supports_vision():
                return 0
        except Exception:  # noqa: BLE001 — never let this check cost a turn
            return 0
        dropped = 0
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            kept = [b for b in content
                    if not (isinstance(b, dict) and "image" in b)]
            if len(kept) != len(content):
                dropped += len(content) - len(kept)
                # A message emptied of everything would itself be invalid.
                msg["content"] = kept or [{"text": "(image omitted)"}]
        return dropped

    @staticmethod
    def _strip_old_images(messages: list[dict], keep_turns: int | None = None) -> int:
        """Replace image blocks of all but the last *keep_turns* turns with a note.

        Call between turns only. An image stays in the history, and so is sent
        again with every model call, for as long as its turn is in the window.
        On DashScope each re-sent image is fetched again on its side, and a
        history holding several of them is what made calls fail with "Download
        multimodal file timed out". The paths stay in the text around each image,
        so the agent can look again (``analyze_image``) when it needs to.
        ``llm.history_image_turns`` (default 1) sets *keep_turns*; 0 drops every
        earlier image, a negative value keeps them all.
        """
        if keep_turns is None:
            keep_turns = 1
            try:
                from src.utils.settings import load_settings
                raw = (load_settings().get("llm") or {}).get("history_image_turns")
                if raw is not None and str(raw).strip() != "":
                    keep_turns = int(raw)
            except Exception:  # noqa: BLE001 - settings must never cost a turn
                pass
        if keep_turns < 0:
            return 0
        note = {"text": "(image from an earlier turn, not sent again; its path is in "
                        "the text above — use analyze_image to look at it again)"}

        def _strip(content: list) -> tuple[list, int]:
            out, n = [], 0
            for b in content:
                if isinstance(b, dict) and "image" in b:
                    out.append(dict(note))
                    n += 1
                elif isinstance(b, dict) and isinstance(b.get("toolResult"), dict):
                    res = b["toolResult"]
                    inner = res.get("content")
                    if isinstance(inner, list):
                        new_inner, k = _strip(inner)
                        if k:
                            res["content"] = new_inner
                            n += k
                    out.append(b)
                else:
                    out.append(b)
            return out, n

        turns_seen = 0
        dropped = 0
        for msg in reversed(messages or []):
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            if turns_seen >= keep_turns:
                new_content, n = _strip(content)
                if n:
                    msg["content"] = new_content
                    dropped += n
            # A user message that is not only tool results opens a turn; every
            # message before it belongs to an older one.
            if msg.get("role") == "user" and any(
                    isinstance(b, dict) and "toolResult" not in b for b in content):
                turns_seen += 1
        return dropped

    @staticmethod
    def _shrink_old_catalogs(messages: list[dict]) -> int:
        """Replace earlier turns' ``get_workflow_catalog`` results with a note.

        One catalog is ~140k characters (~35k tokens), and a result stays in the
        history — and so in every model call — for the whole history window. It
        was read to choose a template in the turn that read it; afterwards it is
        dead weight, and calling the tool again costs one step. Only call this
        between turns (setting ``trim_old_workflow_catalog``): the turn that reads
        a catalog keeps all of it.
        """
        try:
            from src.utils.settings import load_settings
            if not load_settings().get("trim_old_workflow_catalog", True):
                return 0
        except Exception:  # noqa: BLE001
            pass
        ids = set()
        for msg in messages:
            for b in msg.get("content") or () if isinstance(msg, dict) else ():
                use = b.get("toolUse") if isinstance(b, dict) else None
                if isinstance(use, dict) and use.get("name") == "get_workflow_catalog":
                    ids.add(use.get("toolUseId"))
        shrunk = 0
        for msg in messages:
            for b in msg.get("content") or () if isinstance(msg, dict) else ():
                res = b.get("toolResult") if isinstance(b, dict) else None
                if not isinstance(res, dict) or res.get("toolUseId") not in ids:
                    continue
                text = "".join(str(c.get("text", "")) for c in res.get("content") or ()
                               if isinstance(c, dict))
                if len(text) < 2000:
                    continue                      # already a note, or an error
                try:
                    count = f" ({len(json.loads(text))} templates)"
                except Exception:  # noqa: BLE001
                    count = ""
                res["content"] = [{"text": json.dumps({"note": (
                    f"The workflow catalog{count} was read in an earlier turn and is "
                    "not kept in the history. Call get_workflow_catalog again if you "
                    "need it.")})}]
                shrunk += 1
        return shrunk

    async def _unfinished_work_input(self, done: int, msg_start: int) -> str:
        """What to send the orchestrator when its turn ended with the graph it
        worked on still broken - or ``""`` (src/utils/work_guard.py)."""
        try:
            from src.utils import work_guard
            from src.utils.settings import load_settings
            if done >= work_guard.MAX_REDRIVES or not load_settings().get("intent_guard", True):
                return ""
            # The open graph: inputs of nodes this turn touched that nothing feeds.
            unwired = getattr(self, "_canvas_unwired", None) or {}
            if unwired:
                hints = {}
                try:
                    from src.utils import canvas_edit as _ce
                    schemas = _CanvasSchemas()
                    hints = {n: _ce.wire_candidates(self._canvas_graph or {}, n, schemas) for n in unwired}
                except Exception:  # noqa: BLE001
                    pass
                if getattr(self, "_verbose", False):
                    print(f"pipeline: the turn left {len(unwired)} node(s) with unfed inputs; sent back.")
                return _orch_partial("unfinished_graph").replace("{list}", work_guard.graph_note(unwired, hints))
            # A workflow file: the turn's last edit of it did not validate, and it
            # was not handed off.
            from src.utils.workflow_signal import peek as _peek_signal
            if _peek_signal():
                return ""
            last = work_guard.last_file_edit(getattr(self._orchestrator_agent, "messages", None), msg_start)
            if not last or last["ok"] or not last["workflow_path"] or not last["errors"]:
                return ""
            _msgs = getattr(self._orchestrator_agent, "messages", None)
            if last["workflow_path"] not in work_guard.turn_targets(_msgs, msg_start):
                return ""                    # an older file the turn only patched: not this turn's work
            if getattr(self, "_work_repaired", None) == last["workflow_path"]:
                return ""                    # the specialist has had its go at this one
            self._work_repaired = last["workflow_path"]
            fixed = await self._run_fix_workflow_assembly(last["workflow_path"], problems=last["errors"][:12])
            ready = isinstance(fixed, dict) and fixed.get("status") == "ready"
            if getattr(self, "_verbose", False):
                print(f"pipeline: the turn left a workflow that did not validate; repair: "
                      f"{(fixed or {}).get('status')}.")
            return (_orch_partial("unfinished_workflow_fixed" if ready else "unfinished_workflow")
                    .replace("{path}", last["workflow_path"])
                    .replace("{list}", "\n".join("- " + e for e in (
                        last["errors"] if ready else ((fixed or {}).get("problems") or last["errors"]))[:12])))
        except Exception as exc:  # noqa: BLE001 - never break a turn over this
            if getattr(self, "_verbose", False):
                print(f"pipeline: work guard skipped ({exc}).")
            return ""

    async def _stream_until_cut_off(self, current_input, cut_off: list):
        """The orchestrator's stream, with the two cut-offs held back for the caller.

        ``MaxTokensReachedException`` (the answer hit the output limit) and
        ``ContextWindowOverflowException`` (the prompt no longer fits) used to
        propagate out of the turn: the user saw an error and the task stopped until
        they nudged it. They land in *cut_off* instead, so the turn loop can trim
        and re-drive (:meth:`_cut_off_input`).
        """
        try:
            from strands.types.exceptions import ContextWindowOverflowException
            stops = (MaxTokensReachedException, ContextWindowOverflowException)
        except Exception:  # noqa: BLE001
            stops = (MaxTokensReachedException,)
        try:
            async for event in self._orchestrator_agent.stream_async(current_input):
                yield event
        except stops as exc:
            cut_off.append(exc)

    def _cut_off_input(self, exc: Exception, done: int) -> str:
        """What to send the orchestrator after the model was cut off, or ``""`` when
        it cannot go on (re-drives used up, or nothing can be trimmed to make room)."""
        if done >= _MAX_CUT_OFF_REDRIVES:
            return ""
        agent = getattr(self, "_orchestrator_agent", None)
        messages = getattr(agent, "messages", None)
        overflow = not isinstance(exc, MaxTokensReachedException)
        try:
            from src.utils import compaction
            cfg = dict(compaction.settings())
            # Tighter than the mid-turn guard: the prompt already failed to fit.
            cfg.update(tool_result_chars=600, tool_result_head=250,
                       keep_recent_messages=max(2, cfg["keep_recent_messages"] // 2 ** (done + 1)))
            res = compaction.compact(list(messages or []), cfg, allow_summary=False)
            if res.changed and messages is not None:
                if getattr(self._session, "session_id", ""):
                    compaction.archive(compaction._current_thread(), res.archived, "cut-off")
                messages[:] = res.messages
            elif overflow:
                return ""                # nothing left to trim: re-driving would fail the same way
        except Exception:  # noqa: BLE001 - trimming is best effort
            if overflow:
                return ""
        if getattr(self, "_verbose", False):
            print(f"pipeline: model cut off ({type(exc).__name__}); re-driving ({done + 1}/{_MAX_CUT_OFF_REDRIVES}).")
        if overflow:
            why = "not sent: the conversation no longer fit the model's window, so old tool output was cut down"
            how = "Work in smaller steps and re-read only what you need."
        else:
            why = "cut off by the output limit before it was finished (a half-written tool call was dropped)"
            how = ("Do it in smaller pieces: a shorter reply, and anything long written to a "
                   "file in several calls.")
        return _orch_partial("turn_cut_off").replace("{why}", why).replace("{how}", how)

    def _unfinished_intent_input(self, done: int) -> str:
        """What to send the orchestrator when its turn ended on an announced step
        it did not take - or ``""`` when the turn ended properly (or the guard is
        off, used up, or a workflow is already on its way to ComfyUI)."""
        try:
            from src.utils import intent_guard
            from src.utils.settings import load_settings
            if done >= intent_guard.MAX_REDRIVES or not load_settings().get("intent_guard", True):
                return ""
            from src.utils.workflow_signal import peek as _peek_signal
            if _peek_signal():
                return ""                    # it did act: a run follows this answer
            answer = intent_guard.last_answer(getattr(self._orchestrator_agent, "messages", None))
            if answer is None:
                return ""
            # The last change to the canvas was refused and none went through
            # after it: the request is not done, whatever the answer says - unless
            # it is a question to the user, which is theirs to answer.
            rejected = getattr(self, "_canvas_edit_rejected", None)
            if rejected and not intent_guard.last_words(answer).endswith("?"):
                self._canvas_edit_rejected = None        # once per refusal
                if self._verbose:
                    print("pipeline: the turn ended on a rejected canvas edit; sent back.")
                return _orch_partial("rejected_edit").replace(
                    "{errors}", "\n".join(f"- {e}" for e in rejected))
            said = getattr(getattr(self, "_session", None), "standing_autonomy", "")
            if said:
                from src.utils import standing_orders
                menu = standing_orders.menu(answer)
                if menu:
                    if self._verbose:
                        print(f"pipeline: the turn ended on a menu despite 'decide yourself' ({menu[:80]!r}); sent back.")
                    return _orch_partial("decide_yourself").replace(
                        "{last}", menu[:200]).replace("{said}", said[:200])
            last = intent_guard.unfinished(answer)
            if not last:
                return ""
            if self._verbose:
                print(f"pipeline: the turn ended on an announced step ({last[:80]!r}); sent back.")
            return _orch_partial("unfinished_intent").replace("{last}", last[:200])
        except Exception as exc:  # noqa: BLE001 - never break a turn over this
            if getattr(self, "_verbose", False):
                print(f"pipeline: intent guard skipped ({exc}).")
            return ""

    def _set_turn_guides(self, names) -> bool:
        """Put the guidance partials *names* into the orchestrator's prompt for
        this turn (and take out what the last turn had). False when that could
        not be done - the caller then sends them with the message, as before."""
        agent = getattr(self, "_orchestrator_agent", None)
        inline = os.environ.get("AGENTY_GUIDES_INLINE", "0") == "1" or self._orch_is_local()
        try:
            # A Strands agent keeps its prompt as content blocks, and the skills
            # plugin finds its own block again by exact match each turn. Writing
            # the prompt back as ONE string merged that block away, so the plugin
            # appended the skills list once more every turn: +3k tokens per turn,
            # for the life of the host (74k -> 330k per call over one night).
            # So: the guidance is a block of its own, and the others stay as they are.
            content = getattr(agent, "system_prompt_content", None)
            if isinstance(content, list) and content and all(isinstance(b, dict) for b in content):
                had = getattr(agent, "_turn_guides_text", "") or ""
                blocks = [b for b in content if not (had and b.get("text") == had)]
                texts = [] if inline else [
                    t for t in (_orch_partial(n) for n in _TURN_GUIDES if n in names) if t]
                block = (_TURN_GUIDES_HEAD + "\n\n".join(texts)) if texts else ""
                if block:
                    blocks.append({"text": block})
                if blocks != content:
                    agent.system_prompt = blocks
                agent._turn_guides_text = block
                return bool(block) or not inline
            prompt = agent.system_prompt
            if inline:
                # Whatever an earlier turn (on another model) put there comes out.
                had = getattr(agent, "_turn_guides_text", "") or ""
                if had and isinstance(prompt, str) and had in prompt:
                    agent.system_prompt = prompt.replace(had, "")
                    agent._turn_guides_text = ""
                return False
            if not isinstance(prompt, str):
                return False
            had = getattr(agent, "_turn_guides_text", "") or ""
            if had and had in prompt:
                prompt = prompt.replace(had, "")
            texts = [t for t in (_orch_partial(n) for n in _TURN_GUIDES if n in names) if t]
            block = (_TURN_GUIDES_HEAD + "\n\n".join(texts)) if texts else ""
            agent.system_prompt = prompt + block
            agent._turn_guides_text = block
            return agent.system_prompt == prompt + block
        except Exception as exc:  # noqa: BLE001 - never cost a turn
            if getattr(self, "_verbose", False):
                print(f"pipeline: turn guidance stays in the message ({exc}).")
            return False

    def _orch_is_local(self) -> bool:
        """Is the model under the orchestrator right now an Ollama one?"""
        try:
            model = getattr(self._orchestrator_agent, "model", None)
            return "ollama" in type(model).__name__.lower()
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _drop_old_guides(messages) -> int:
        """Take the guidance partials out of the user messages of EARLIER turns
        (every message there is when a turn starts). It applied to the turn it
        came with; the next turn brings its own. Returns how many were removed."""
        texts = [t for t in (_orch_partial(n) for n in _TURN_GUIDES) if t]
        removed = 0
        for msg in messages or []:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            for block in msg.get("content") or []:
                if not isinstance(block, dict) or not isinstance(block.get("text"), str):
                    continue
                text = block["text"]
                for guide in texts:
                    if guide in text:
                        text = text.replace(guide + "\n\n", "").replace(guide, "")
                        removed += 1
                block["text"] = text
        return removed

    @staticmethod
    def _drop_old_turn_blocks(messages, keep_last_viewer: bool = False) -> tuple[int, bool]:
        """Take the ``[VIEWER]`` and ``[HISTORY SELECTION]`` blocks out of the user
        messages of EARLIER turns (every message there is when a turn starts): each
        said what was on screen / picked for its own turn, and left in place they
        piled up turn after turn. With *keep_last_viewer* the newest ``[VIEWER]``
        block stays (the viewer has not changed, so this turn sends none).
        Returns ``(removed, a viewer block is still in the history)``."""
        hits = []
        for msg in messages or []:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            for block in msg.get("content") or []:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    for m in _TURN_BLOCK_RE.finditer(block["text"]):
                        hits.append((block, m.group(1)))
        keep = None
        if keep_last_viewer:
            viewer = [b for b, kind in hits if kind == "VIEWER"]
            keep = viewer[-1] if viewer else None
        removed = 0
        for block in {id(b): b for b, _ in hits}.values():
            def cut(m):
                nonlocal removed
                if m.group(1) == "VIEWER" and block is keep:
                    return m.group(0)
                removed += 1
                return ""
            block["text"] = _TURN_BLOCK_RE.sub(cut, block["text"])
        return removed, keep is not None

    def _pin_tool_packs(self, lead: bool, user_text: str = "") -> None:
        """The tool packs this turn needs whether or not the conversation has
        loaded them: what is on the canvas, what kind of conversation it is, or
        what the user's message plainly asks for ("install this node pack")
        already says so (src/tools/tool_packs.py)."""
        agent = getattr(self, "_orchestrator_agent", None)
        if agent is None:
            return
        pins = set()
        try:
            from src.tools.tool_packs import packs_asked_for
            pins |= packs_asked_for(user_text if isinstance(user_text, str) else "")
        except Exception:  # noqa: BLE001
            pass
        try:
            from src.utils.canvas_hooks import _is_edit
            if any(isinstance(h, dict) and _is_edit(h) for h in (self._canvas_hooks or [])):
                pins.add("edit")
        except Exception:  # noqa: BLE001
            pass
        if lead:
            pins.add("shots")
        # Tools that belong to a kind of turn: there when the turn is of that
        # kind, and not sent with every other call (tool_packs.CONTEXT_PACKS).
        try:
            # (Not _canvas_flow: a plan of no hooks is still an object.)
            if self._canvas_hooks or self._review_halt is not None or getattr(self, "_loop_states", None):
                pins.add("hooks")
        except Exception:  # noqa: BLE001
            pins.add("hooks")
        try:
            if self._canvas_graph or self._canvas_selection or self._open_graph_mode():
                pins.add("graph")
        except Exception:  # noqa: BLE001
            pins.add("graph")
        # Something picked in a history panel: get_history_selection (in the
        # viewer pack) re-reads it mid-turn.
        if self._history_selection().get("items"):
            pins.add("viewer")
        # Marks on the item the viewer shows: get_viewer_annotations reads them.
        try:
            from agenty_core.utils import turn_scope
            vstate = turn_scope.current().get("viewer_state")
            if isinstance(vstate, dict) and (vstate.get("annotations") or {}).get("count"):
                pins.add("viewer")
            # A plate loaded in the viewer's matchmove: the matchmove tool is at hand (its [VIEWER] line names it).
            if isinstance(vstate, dict) and vstate.get("open") and isinstance(vstate.get("matchmove"), dict):
                pins.add("matchmove")
        except Exception:  # noqa: BLE001
            pass
        # Clips picked in the viewer's Edit panel, or a message that asks to recreate
        # shots: the recreate tools (and get_viewer_state, which has the clips' files).
        if self._recreate_turn(user_text):
            pins |= {"recreate", "viewer"}
        try:
            agent._tool_packs_pinned = pins
        except Exception:  # noqa: BLE001
            pass

    def _recreate_turn(self, user_text="") -> bool:
        """Is this a "recreate these shots with changes" turn: clips selected in the
        viewer's Edit panel, or a message that asks for it (tool_packs.recreate_wanted)."""
        try:
            from agenty_core.utils import turn_scope
            from src.tools.tool_packs import recreate_wanted
            return recreate_wanted(user_text if isinstance(user_text, str) else "",
                                   turn_scope.current().get("viewer_state"))
        except Exception:  # noqa: BLE001
            return False

    def _ensure_orch_clean_history(self) -> None:
        """Sanitize the orchestrator's message list (drop orphaned tool blocks,
        and images the configured model cannot accept), and shrink earlier
        turns' workflow catalogs."""
        agent = self._orchestrator_agent
        if agent is None:
            return
        msgs = getattr(agent, "messages", None)
        if not msgs:
            return
        try:
            dropped = self._drop_old_guides(msgs)
            if dropped and self._verbose:
                print(f"pipeline: took {dropped} guidance block(s) out of earlier turns' messages.")
        except Exception:  # noqa: BLE001 - never cost a turn
            pass
        try:
            # What the viewer showed / what was picked then is not true now. An
            # unchanged viewer keeps the one block it last sent (and sends none).
            lines = self._viewer_state_lines()
            keep = bool(lines) and lines == getattr(self, "_viewer_last_lines", "")
            dropped, self._viewer_block_kept = self._drop_old_turn_blocks(msgs, keep_last_viewer=keep)
            if dropped and self._verbose:
                print(f"pipeline: took {dropped} viewer / history-selection block(s) out of earlier turns.")
        except Exception:  # noqa: BLE001 - never cost a turn
            self._viewer_block_kept = False
        shrunk = self._shrink_old_catalogs(msgs)
        if shrunk and self._verbose:
            print(f"pipeline: shrank {shrunk} workflow catalog(s) from earlier turns.")
        dropped = self._strip_unreadable_images(msgs)
        if dropped and self._verbose:
            print(f"pipeline: dropped {dropped} image block(s) the orchestrator "
                  f"cannot read (text-only model).")
        try:
            dropped = self._strip_old_images(msgs)
            if dropped and self._verbose:
                print(f"pipeline: stopped re-sending {dropped} image(s) from earlier turns.")
        except Exception:  # noqa: BLE001 - never cost a turn
            pass
        cleaned = self._sanitize_messages(list(msgs))
        if len(cleaned) != len(msgs):
            if self._verbose:
                print(f"pipeline: Sanitized orchestrator history: removed "
                      f"{len(msgs) - len(cleaned)} orphaned tool message(s).")
            agent.messages[:] = cleaned

    def _learn_from_orchestrator_turn(self, msg_start: int) -> None:
        """Fire the learnings agent on this turn's orchestrator activity.

        Passes only the messages produced since the turn started (not the whole
        sliding window) so the analyser focuses on the failure→fix arc that just
        played out and stays cheap. ``maybe_run_learnings`` self-gates on the
        tool-call count, so trivial turns are skipped; substantial ones (a
        repeated error the agent finally resolved, or a user correction it acted
        on) get a concise ``problem | solution`` line appended to the learnings
        skill + FAISS. Best-effort — never raises into the turn.
        """
        agent = self._orchestrator_agent
        if agent is None:
            return
        try:
            msgs = list(getattr(agent, "messages", []) or [])
            # Normal case: this turn's messages are the tail from msg_start. If the
            # sliding window trimmed the front mid-turn (msg_start now past the end),
            # fall back to a bounded recent tail so we still learn from what happened.
            turn_messages = msgs[msg_start:] if 0 <= msg_start < len(msgs) else msgs[-50:]
            if turn_messages:
                maybe_run_learnings(turn_messages, session_id=self._session.session_id)
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"pipeline: orchestrator learnings trigger failed ({exc}).")

    def _catalog_template_names(self) -> list[str]:
        """Every catalog template's name, read once per pipeline (no ComfyUI call)."""
        names = getattr(self, "_catalog_names_cache", None)
        if names is not None:
            return names
        names = []
        try:
            from agenty_core.tools.comfyui import get_workflow_catalog as _cat
            catalog = json.loads(_cat() or "{}")
            if isinstance(catalog, dict):
                names = [str(n) for n in catalog]
        except Exception as exc:  # noqa: BLE001
            if getattr(self, "_verbose", False):
                print(f"pipeline: catalog read failed ({exc}); template pinning off.")
        self._catalog_names_cache = names
        return names

    def _match_named_templates(self, user_text: str) -> tuple[str, list[str]] | None:
        """The catalog templates *user_text* holds the researcher to, or None.

        ``(phrase, [template_names])``: a template written out by name; else the
        templates built on the model the request names, to the version, that do
        the job it asks for (agenty_core.utils.model_names.pin_templates - the
        recipe DB's model names are the vocabulary). Nothing named, nothing pinned.
        """
        catalog = self._catalog_template_names()
        if not catalog:
            return None
        # A template written out by name ("build image_sdxl_simple") is the
        # plainest way to name one, whatever its name is made of.
        low = (user_text or "").lower()
        literal = sorted(n for n in catalog if len(n) >= 6 and re.search(
            r"(?<![\w.-])" + re.escape(n.lower()) + r"(?![\w-])", low))
        if literal:
            return literal[0], literal
        try:
            from agenty_core.utils.model_names import pin_templates
            pinned = pin_templates(user_text or "", catalog=catalog)
        except Exception as exc:  # noqa: BLE001
            if getattr(self, "_verbose", False):
                print(f"pipeline: model-name matching failed ({exc}); no template pinned.")
            return None
        if not pinned:
            return None
        names = list(pinned["templates"])
        # "a local LTX 2.5 ... not the LTX API nodes": the API twin is not a choice.
        if self._wants_local(user_text or ""):
            local = [n for n in names if not self._template_is_api(n)]
            names = local or names
        return " / ".join(pinned["named"]), names

    def _keeplive_prompt(self) -> dict:
        """The graph a written value's run queues: the stage(s) it was written into.

        This was the whole canvas. With one stage on it that is the same thing;
        with several, a value written for the location stage queued the character,
        background and final-shot generators too - and ComfyUI refused the lot,
        because their prompts are hooks that had not run ("Required input is
        missing (prompt)" on four nodes, after a stage that had itself finished).
        """
        base = self._canvas_base_prompt
        try:
            from src.utils.canvas_hooks import scope_to_nodes
            scoped, _dropped = scope_to_nodes(base, getattr(self, "_canvas_keeplive_targets", None) or [])
            return scoped
        except Exception:  # noqa: BLE001 - never cost the run
            return base

    def _stage_graph(self, graph: dict, node_ids) -> dict:
        """*graph* cut to what the named nodes drive, on a canvas made of stages.

        A loop that changes one value and runs again runs "the graph the user has
        open" - which is one thing on an ordinary canvas and every stage at once
        on a pipeline. There it is the stage the value belongs to.
        """
        if not getattr(self, "_canvas_hooks", None):
            return graph
        try:
            from src.utils.canvas_hooks import scope_to_nodes
            return scope_to_nodes(graph, node_ids)[0]
        except Exception:  # noqa: BLE001 - never cost the run
            return graph

    def _send_canvas_value(self, patch: dict) -> str:
        """Send a value write where it belongs; returns "" or a line for the agent.

        From the lead, or any ordinary conversation: to the canvas. From a branch:
        into the branch's own copy and onto its lead's list, which the lead's next
        turn puts on the canvas.
        """
        from src.utils.canvas_patch import push as _push_patch
        branch = self._branch_info()
        if not branch:
            self._last_patch_id = _push_patch(patch)
            return ""
        try:
            from src.utils import branch_canvas as _bc
            _bc.note(self._thread_id_now(), patch)
            _bc.queue(str(branch.get("lead_id") or ""), patch, str(branch.get("name") or ""))
        except Exception as exc:  # noqa: BLE001 - the write still counts for this turn
            if getattr(self, "_verbose", False):
                print(f"pipeline: could not keep a branch's canvas value ({exc})")
        return ("Kept as this branch's own value: it holds for the rest of your work "
                "and is used by your runs. It appears on the user's canvas with the "
                "lead's next turn, not now.")

    def _take_branch_values(self, canvas_prompt) -> list:
        """What this conversation's branches wrote since its last turn.

        Laid over the canvas this turn was handed, so the turn reads them as
        being there; :meth:`_deliver_branch_values` then sends them to the page.
        Not counted as this turn's own edits - it did not make them.
        """
        # With no canvas in hand there is no page to put them on: they wait.
        if self._branch_info() or not (isinstance(canvas_prompt, dict) and canvas_prompt):
            return []
        try:
            from src.utils import branch_canvas as _bc
            from src.utils.canvas_edit import apply_patch
            waiting = _bc.take(self._thread_id_now())
            for patch in waiting:
                if patch.get("op") is None:
                    apply_patch(canvas_prompt, patch)
        except Exception:  # noqa: BLE001
            return []
        return waiting

    def _deliver_branch_values(self) -> int:
        """Put on the canvas what this conversation's branches wrote."""
        from src.utils.canvas_patch import push as _push_patch
        waiting = list(getattr(self, "_branch_values_waiting", None) or [])
        self._branch_values_waiting = []
        for patch in waiting:
            _push_patch(patch)
        if waiting and getattr(self, "_verbose", False):
            print(f"pipeline: {len(waiting)} value(s) written by branches go onto the canvas.")
        return len(waiting)

    # ── the run ledger (src/utils/run_ledger.py) ─────────────────────────────

    def _ledger_lead(self) -> str:
        """The conversation this run's ledger is kept with ("" outside one)."""
        try:
            from src.utils import run_ledger as _rl
            tid = self._thread_id_now() or str(getattr(self._session, "session_id", "") or "")
            return _rl.lead_of(tid)
        except Exception:  # noqa: BLE001
            return ""

    def _ledger(self, what: str, *args, **kwargs):
        """Call ``run_ledger.<what>(lead, …)``; the record must never cost the run."""
        try:
            from src.utils import run_ledger as _rl
            lead = self._ledger_lead()
            if not lead:
                return None
            return getattr(_rl, what)(lead, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            if getattr(self, "_verbose", False):
                print(f"pipeline: run ledger ({what}) failed: {exc}")
            return None

    def _ledger_stages_of(self, review_id: str) -> list:
        """The work a review looks at: the stage(s) just before it."""
        try:
            from src.utils.canvas_hooks import stage_before_review
            return [str(i) for i in stage_before_review(self._canvas_hooks or [], str(review_id))]
        except Exception:  # noqa: BLE001
            return []

    def _ledger_turn_start(self) -> None:
        """Line the ledger up with the canvas, and record how this message answered a stop."""
        hooks = [h for h in (self._canvas_hooks or []) if isinstance(h, dict)]
        if not hooks:
            return
        keys = {str(h.get("hook_node_id")): str(h.get("_cache_key"))
                for h in hooks if h.get("_cache_key")}
        self._ledger("sync", hooks, keys, partial=bool(self._branch_info()))
        if not self._branch_info():
            try:
                from src.utils import hook_flow as _hf
                par = _hf.parallel(self._canvas_flow)
                self._ledger("set_groups", par.trunk if par else [],
                             [{"after": b.after, "members": b.scope or b.members}
                              for b in (par.branches if par else [])],
                             par.joined if par else [])
            except Exception:  # noqa: BLE001 - the layout is a nicety of the overview
                pass
        halts = ([self._review_halt] if getattr(self, "_review_halt", None) is not None else []) \
            + list(getattr(self, "_review_others", None) or [])
        if halts and self._review_reply == "continue":
            for halt in halts:
                self._ledger_approve(halt)
        elif halts and self._review_reply == "stop":
            self._ledger("reopened", [str(h.hook_node_id) for h in halts])
        self._close_finished_branches()

    def _close_finished_branches(self) -> list:
        """A branch whose stages are all approved has nothing left to do: close it.

        Done by the lead's turn rather than left to the lead to remember - an
        idle branch still counts as one of the run's conversations, and one that
        is messaged again by mistake starts working on settled stages.
        """
        if self._branch_info():
            return []
        try:
            from src.utils import run_ledger as _rl
            from src.utils import shots as _shots
            lead = self._ledger_lead()
            if not lead:
                return []
            approved, known = _rl.approved_ids(lead)
            closed = _shots.close_approved(lead, approved, known)
        except Exception:  # noqa: BLE001
            return []
        if closed:
            _push_progress("✓ Closed " + ("branch " if len(closed) == 1 else "branches ")
                           + ", ".join(closed) + " — all of its work is approved.")
        return closed

    def _ledger_approve(self, halt) -> None:
        """The user let *halt* go on: what goes on from it is now on record."""
        try:
            files = [] if halt.is_text() else list(self._review_goes_on(halt)[0])
        except Exception:  # noqa: BLE001
            files = []
        rid = str(halt.hook_node_id)
        self._ledger("approved", rid, self._ledger_stages_of(rid), files)
        self._remember_approved(halt, files)

    def _remember_approved(self, halt, files: list) -> str:
        """Keep an approved result the canvas does not: a pointer in project memory.

        Approved pictures normally sit in the review's collector on the canvas,
        and an approved text in its 'agentY text' node. When neither is there -
        the stop was raised with no page open, or text nodes are switched off -
        the approval would live in the ledger of this one run only.
        """
        if getattr(self, "_dry_run", False):
            return ""
        try:
            from src.utils import run_ledger as _rl
            rid = str(halt.hook_node_id)
            stages = self._ledger_stages_of(rid)
            lead = self._ledger_lead()
            if halt.is_text():
                from src.utils.agentY_server import _place_text_nodes_on_canvas
                if _place_text_nodes_on_canvas():
                    return ""
            elif (self._review_collector(halt) or {}).get("node_id"):
                return ""
            from src.utils.canvas_hooks import stage_tags
            tags = stage_tags(getattr(self, "_canvas_graph", None))
            wrote = ""
            for sid in stages:
                st = (_rl.stage(lead, sid) if lead else None) or {}
                if not st:
                    continue        # a stage the ledger never saw: nothing to point at
                tag = next((t for t, i in tags.items() if i["stage_id"] in (sid, rid)), "")
                wrote = _rl.remember_approved(st.get("title") or "", files,
                                              "" if files else st.get("text") or "",
                                              sid, rid, tag) or wrote
            return wrote
        except Exception as exc:  # noqa: BLE001
            if getattr(self, "_verbose", False):
                print(f"pipeline: could not remember the approved result ({exc})")
            return ""

    def _ledger_block(self) -> str:
        """The ledger as the agent is told it: a branch sees its own stages."""
        try:
            from src.utils import run_ledger as _rl
            lead = self._ledger_lead()
            if not lead or not self._canvas_hooks:
                return ""
            only = None
            if self._branch_info():
                only = [str(h.get("hook_node_id")) for h in self._canvas_hooks
                        if isinstance(h, dict)]
            rerun = False
            try:
                if self._user_opened_turn():
                    rerun = _rl.asks_rerun(getattr(self, "_turn_user_text", ""))
            except Exception:  # noqa: BLE001 - the override is a courtesy, the block is not
                rerun = False
            return _rl.index(lead, only, rerun=rerun)
        except Exception:  # noqa: BLE001
            return ""

    def _stage_tag_results(self) -> dict:
        """``{tag: {stage_id, title, result}}`` for tags on a stage's output.

        *result* is what the ledger has for that stage, in words the agent can
        act on: the files the user approved, the file a text was saved to, or
        that there is nothing yet.
        """
        try:
            from src.utils.canvas_hooks import stage_tags
            from src.utils import run_ledger as _rl
            named = stage_tags(getattr(self, "_canvas_graph", None))
            if not named:
                return {}
            lead = self._ledger_lead()
            out = {}
            for tag, info in named.items():
                sid = info["stage_id"]
                st = (_rl.stage(lead, sid) if lead else None) or {}
                # A review holds the choice; the text it passed is with the stage
                # it reviewed.
                texts = [st.get("text")] if st.get("text") else []
                if not texts and (st.get("purpose") in ("human_review", "qa")):
                    for work in self._ledger_stages_of(sid):
                        t = ((_rl.stage(lead, work) if lead else None) or {}).get("text")
                        if t:
                            texts.append(t)
                out[tag] = {"stage_id": sid, "title": st.get("title") or "",
                            "result": _rl.result_words(st, texts)}
            return out
        except Exception:  # noqa: BLE001
            return {}

    def _ledger_text(self, hook: dict, text: str) -> str:
        """Save a written stage's answer as a file of its own; returns the path."""
        try:
            from src.utils import run_ledger as _rl
            lead = self._ledger_lead()
            if not lead:
                return ""
            hid = str(hook.get("hook_node_id"))
            was = _rl.stage(lead, hid) or {}
            from src.utils import output_context as _oc
            ctx = _oc.current()
            base = _rl.version_base(lead, _oc.shot_root(ctx), lambda: _oc.highest_version(ctx))
            version = int(getattr(self, "_version_named", 0) or 0)                 or base + int(was.get("round") or 0) + 1
            path = _rl.text_file(lead, hid, _rl._title(hook), version)
            if not _rl.write_text(path, text):
                path = ""
            branch = self._branch_info() or {}
            _rl.produced(lead, hid, text_path=path, key=str(hook.get("_cache_key") or ""),
                         by=str(branch.get("name") or ""), version=version)
            return path
        except Exception as exc:  # noqa: BLE001
            if getattr(self, "_verbose", False):
                print(f"pipeline: could not save the text of hook {hook.get('hook_node_id')}: {exc}")
            return ""

    def _version_stage(self, hook_id: str, prompts: list, same_round: bool = False) -> int:
        """Give every graph of one stage's run the same version; returns it (0 = none).

        One version per ROUND of a stage, counted per stage: the four pictures of
        a sweep are one round and share a folder, the next round after the user's
        notes is the next version. Running the stage again within the same turn
        (a repair, a single picture redone) stays in the round it belongs to, and
        so does a call that says so (*same_round*). A version the user named
        (name_outputs) wins over all of it.
        """
        hid = str(hook_id or "")
        if not hid or getattr(self, "_dry_run", False):
            return 0
        try:
            from src.utils import output_context as _oc
            from src.utils import run_ledger as _rl
            lead = self._ledger_lead()
            st = (_rl.stage(lead, hid) if lead else None) or {}
            runs = getattr(self, "_stage_runs", None)
            if runs is None:
                runs = self._stage_runs = {}
            again = bool(same_round) or hid in runs
            named = int(getattr(self, "_version_named", 0) or 0)
            if named:
                version = named
            elif again and st.get("version"):
                version = int(st["version"])
            else:
                ctx = _oc.current()
                base = _rl.version_base(lead, _oc.shot_root(ctx),
                                        lambda: _oc.highest_version(ctx)) if lead else 0
                version = base + int(st.get("round") or 0) + 1
            runs[hid] = {"version": version,
                         "new_round": not (again and int(st.get("round") or 0) > 0)}
            _oc.pin_version(version)
            try:
                for p in prompts or []:
                    if isinstance(p, dict):
                        _oc.set_versions(p, version)
                        _oc.stamp(p)
            finally:
                _oc.pin_version(None)
            return version
        except Exception as exc:  # noqa: BLE001 - the files are still saved, by the old rule
            if getattr(self, "_verbose", False):
                print(f"pipeline: could not set the version of stage {hid} ({exc})")
            return 0

    # ── the edit stage (src/utils/edit_timeline.py, edit_render.py) ──────────

    def _edit_hook(self, hook_node_id: str) -> dict | None:
        from src.utils.canvas_hooks import _is_edit
        return next((h for h in (self._canvas_hooks or []) if isinstance(h, dict)
                     and str(h.get("hook_node_id")) == str(hook_node_id) and _is_edit(h)), None)

    def _edit_load(self, hook_node_id: str, hook: dict | None = None) -> dict:
        """The stage's timeline as it stands, or a new one in the node's settings."""
        from src.utils import conversation_store as _cs
        from src.utils import edit_timeline as _et
        lead = self._ledger_lead()
        got = _cs.kv_get(lead, f"edit:{hook_node_id}", None) if lead else None
        if isinstance(got, dict) and isinstance(got.get("clips"), list):
            return got
        s = (hook or {}).get("edit") or {}
        return _et.new(s.get("fps") or 24, s.get("width") or 1920, s.get("height") or 1080)

    def _edit_save(self, hook_node_id: str, timeline: dict) -> None:
        from src.utils import conversation_store as _cs
        lead = self._ledger_lead()
        if lead:
            _cs.kv_set(lead, f"edit:{hook_node_id}", timeline)

    def _edit_note_loaded(self, hook_node_id: str, stamp: str) -> None:
        """Remember which viewer edit of a stage's cut has been taken in."""
        try:
            from src.utils import conversation_store as _cs
            lead = self._ledger_lead()
            if lead:
                _cs.kv_set(lead, f"edit_loaded:{hook_node_id}", str(stamp or ""))
        except Exception:  # noqa: BLE001
            pass

    def _edit_changed_in_viewer(self, hook_node_id: str) -> str:
        """The stage's ``.otio``, when the user changed it in the viewer and that
        change has not been loaded yet ("" otherwise)."""
        try:
            from src.utils import conversation_store as _cs
            from src.utils import edit_timeline as _et
            from src.utils import run_ledger as _rl
            lead = self._ledger_lead()
            films = list(((_rl.stage(lead, hook_node_id) if lead else None) or {}).get("outputs") or [])
            if not films:
                return ""
            otio = os.path.splitext(str(films[-1]))[0] + ".otio"
            if not os.path.isfile(otio):
                return ""
            stamp = _et.viewer_stamp(json.loads(Path(otio).read_text(encoding="utf-8")))
            if stamp and stamp != str(_cs.kv_get(lead, f"edit_loaded:{hook_node_id}", "") or ""):
                return otio
        except Exception:  # noqa: BLE001
            pass
        return ""

    def _edit_states(self) -> dict:
        """``{hook_id: "5 clips, 23.5 s"}`` for the edit stages on the canvas."""
        try:
            from src.utils.canvas_hooks import _is_edit
            from src.utils import edit_timeline as _et
            out = {}
            for h in (self._canvas_hooks or []):
                if isinstance(h, dict) and _is_edit(h):
                    hid = str(h.get("hook_node_id"))
                    tl = self._edit_load(hid, h)
                    n = len(tl.get("clips") or [])
                    if n:
                        out[hid] = (f"{n} clip(s), {_et.duration(tl):g} s - "
                                    "edit_timeline(id, ops=[]) shows it")
                    changed = self._edit_changed_in_viewer(hid)
                    if changed:
                        # The user's own cut outranks the one on record here.
                        out[hid] = ((out.get(hid) or "none yet")
                                    + ". THE USER CHANGED THIS CUT IN THE VIEWER since it was "
                                      "rendered: before anything else, edit_timeline("
                                    + hid + ', ops=[{"op": "load", "file": "' + changed.replace("\\", "/")
                                    + '"}]), then render_edit - their cut, not yours')
            return out
        except Exception:  # noqa: BLE001
            return {}

    def _edit_out_path(self, hook: dict, version: int, fmt: str) -> str:
        """Where a stage's film is saved: the project layout when a shot is named."""
        from src.utils import output_context as _oc
        from src.utils import run_ledger as _rl
        name = _rl._slug(_rl._title(hook), "edit")
        v = f"v{int(version or 1):03d}"
        root = _oc._output_root()
        ctx = _oc.current()
        if root is not None and _oc.active(ctx):
            stem = (ctx.get("shot") or ctx.get("sequence") or "output").lower()
            return os.path.join(str(root), *_oc.shot_root(ctx).split("/"), "videos", v,
                                f"{stem}_{v}_{name}.{fmt}")
        if root is None:
            import tempfile as _tf
            root = _tf.gettempdir()
        return os.path.join(str(root), "agent", "edits", f"{name}_{v}.{fmt}")

    def _user_opened_turn(self) -> bool:
        """Whether the message that opened this turn is the user's own."""
        return self._turn_origin() not in ("lead", "shots")

    def _extract_hard_constraints(self, user_text: str) -> list[str]:
        """Extract MUST-HONOR directives the orchestrator may not silently drop.

        Covers the two things an unconstrained agent most often ignores: an
        explicitly-named template, and a provided input image.
        """
        lines: list[str] = []
        self._turn_user_text = user_text or ""
        session = getattr(self, "_session", None)
        if not self._user_opened_turn():
            # A branch briefed by its lead, a lead woken by its branches: the text
            # that opened the turn is the harness's or another agent's. Reading it
            # for "the user explicitly asked for" pinned templates and input files
            # nobody asked for - a report naming last round's outputs became "the
            # user provided input file(s)", for every turn that followed.
            self._turn_families = []
            return lines
        from src.utils.model_family import named as _named_families
        fams = _named_families(user_text or "")
        if fams and session is not None:
            session.named_families = list(fams)
        elif (not fams and session is not None and getattr(self, "_canvas_graph", None)
              and not getattr(self, "_canvas_hooks", None)):
            # (Not on a canvas of stages: each stage's own nodes say what it loads.)
            # A follow-up about the graph on the canvas ("fix these problems")
            # is held to the family the request that built it named.
            fams = list(getattr(session, "named_families", None) or [])
        self._turn_families = fams
        if fams:
            lines.append(
                f"The user named the model family: {', '.join(fams)}. The workflow MUST load "
                f"a {' / '.join(fams)} model; say so in the request you give prepare_workflow. "
                "A template made for another family is fine when its graph fits the job — "
                "the model file is swapped to the named family after assembly — so do NOT "
                "treat 'no template carries this family's name' as blocked.")
        matched = self._match_named_templates(user_text)
        if matched:
            phrase, names = matched
            # A hidden template counts as named only in the user's own words: a
            # lead's brief or a memory note that mentions one is not the user
            # asking for it (that is how #47's all-in-one graph came back).
            names = [n for n in names if self._user_named_template(n, user_text)]
        if matched and names:
            if len(names) == 1:
                lines.append(
                    f'The user explicitly asked for the "{names[0]}" template — you '
                    "MUST use that exact template and MUST NOT substitute a different one."
                )
            else:
                lines.append(
                    f'The user explicitly named "{phrase}" — you MUST use one of these '
                    f'matching templates (never an unrelated one): {", ".join(names)}.'
                )
        # The files given WITH this message. The session remembers earlier ones so
        # "now make a video from it" still finds them - but as a MUST they belong
        # to the turn they came with: pinned on every later turn, one image the
        # user attached once was demanded as the input of 87 turns in a row.
        fresh = getattr(self, "_fresh_input_images", None)
        imgs = list(self._session.last_user_input_images or []) if fresh is None else list(fresh)
        if imgs:
            names_i = ", ".join(os.path.basename(p) for p in imgs)
            lines.append(
                f"The user provided input file(s): {names_i}. You MUST use them as the "
                "workflow input(s) (stage images with upload_image and bind to the loader "
                "node; use video paths directly in the video loader); do NOT fall back to a "
                "template's default input."
            )
        return lines

    def _history_selection(self) -> dict:
        """This turn's history-panel pick, resolved to files once per turn.

        The panel sends it with the message (``history_selection``; the server
        puts it on the turn's scope); :mod:`agenty_core.tools.history_selection`
        resolves paths, runs and sidecar roles. ``{}`` when nothing is picked.
        """
        try:
            from agenty_core.utils import turn_scope
            scope = turn_scope.current()
            done = scope.get("history_selection_resolved")
            if isinstance(done, dict):
                return done
            raw = scope.get("history_selection")
            res: dict = {}
            if isinstance(raw, dict) and raw:
                from agenty_core.tools.history_selection import resolve
                res = resolve(raw)
            scope.set("history_selection_resolved", res)
            return res
        except Exception as exc:  # noqa: BLE001 - never cost the user a turn
            if getattr(self, "_verbose", False):
                print(f"pipeline: history selection skipped ({exc}).")
            return {}

    def _describe_history_selection(self) -> str:
        """The ``[HISTORY SELECTION]`` block, or "" when nothing is picked."""
        res = self._history_selection()
        if not res.get("items"):
            return ""
        try:
            from agenty_core.tools.history_selection import describe_lines
            where, lines = describe_lines(res)
        except Exception:  # noqa: BLE001
            return ""
        text = _orch_partial("history_selection")
        if not (text and lines):
            return ""
        return text.replace("{where}", where or "a history panel").replace("{list}", lines)

    def _viewer_state_lines(self) -> str:
        """This turn's viewer state as compact key=value lines ("" when the panel
        sent none - the viewer is closed - or it says nothing worth a line)."""
        try:
            from agenty_core.utils import turn_scope
            raw = turn_scope.current().get("viewer_state")
            if not isinstance(raw, dict) or not raw.get("open"):
                return ""
            from agenty_core.tools.viewer_state import describe_lines
            return describe_lines(raw)
        except Exception:  # noqa: BLE001
            return ""

    def _describe_viewer_state(self) -> str:
        """The ``[VIEWER]`` block, or "" when the viewer is closed, or when it shows
        what it showed last turn and that turn's block is still in the history."""
        lines = self._viewer_state_lines()
        if not lines:
            self._viewer_last_lines = ""
            return ""
        if lines == getattr(self, "_viewer_last_lines", "") and getattr(self, "_viewer_block_kept", False):
            return ""
        text = _orch_partial("viewer_state")
        if not text:
            return ""
        self._viewer_last_lines = lines
        return text.replace("{lines}", lines)

    def _describe_canvas_selection(self) -> str:
        """Render the selected canvas nodes + their params as a context block.

        The orchestrator reads a node's current values here ("read this prompt")
        and edits them by calling ``set_canvas_node_params(node_id, params)``, and
        is prompted to open every turn with a summary of ALL selected nodes — so
        every selected node is listed, including ones with no editable widgets
        (shown as "(no editable parameters)"). Returns "" only when the selection
        is empty.
        """
        sel = getattr(self, "_canvas_selection", []) or []
        if not sel:
            return ""
        # Inline the full widget value so a long prompt in a selected node reaches
        # the agent intact — the old flat 400-char cap silently truncated exactly
        # the "read this prompt" case, and there is no read-back tool to recover the
        # rest. A generous per-widget cap plus a total budget still guards a
        # pathological many-large-nodes selection. Override via
        # AGENTY_CANVAS_SEL_WIDGET_CHARS / AGENTY_CANVAS_SEL_TOTAL_CHARS.
        def _int_env(name: str, default: int) -> int:
            try:
                return max(1, int(os.environ.get(name, str(default))))
            except (TypeError, ValueError):
                return default
        per_cap = _int_env("AGENTY_CANVAS_SEL_WIDGET_CHARS", 8000)
        total_cap = max(per_cap, _int_env("AGENTY_CANVAS_SEL_TOTAL_CHARS", 24000))

        lines: list[str] = []
        used = 0
        budget_hit = False
        for n in sel:
            widgets = n.get("widgets")
            widgets = widgets if isinstance(widgets, dict) else {}
            nid = n.get("id")
            ntype = n.get("type") or "?"
            title = n.get("title") or ntype
            head = f"- node #{nid} [{ntype}]" + (f' "{title}"' if title and title != ntype else "")
            lines.append(head)
            # List every selected node, even ones with no readable/editable widgets
            # (a Reroute, Note, …), so the agent's summary covers ALL of them.
            if not widgets:
                lines.append("    • (no editable parameters)")
                continue
            for wname, wval in widgets.items():
                sval = str(wval)
                if len(sval) > per_cap:
                    sval = sval[:per_cap] + "…[truncated]"
                remaining = total_cap - used
                if remaining <= 0:
                    lines.append("    • …[further selected-node params omitted to bound context]")
                    budget_hit = True
                    break
                if len(sval) > remaining:
                    sval = sval[:remaining] + "…[truncated]"
                used += len(sval)
                lines.append(f"    • {wname} = {sval!r}")
            if budget_hit:
                break
        if not lines:
            return ""
        return (
            "[CANVAS SELECTION — nodes the user has selected on the ComfyUI graph, "
            "with their current parameter values. To change a value, call "
            "set_canvas_node_params(node_id, {widget: new_value}); the edit lands on "
            "the live canvas. Do not run the graph unless asked.]\n"
            + "\n".join(lines)
        )

    def _build_orchestrator_input(self, user_input, user_text: str):
        """Assemble the orchestrator's input: hard constraints + gallery + message.

        Any explicit, non-negotiable constraints (a named template, provided input
        images) are pinned as a MUST-HONOR block at the very top so the free
        orchestrator cannot silently drop them. For multimodal input the block +
        gallery are prepended as text blocks and the image blocks are preserved.
        """
        constraints = self._extract_hard_constraints(user_text)
        pin = ""
        # The guidance this turn's blocks call for, by name (_set_turn_guides).
        guides: list = []
        if _self_checks_off(user_text, self._session):
            guides.append("output_checks_off")
        if self._open_graph_mode():
            pin = _OPEN_GRAPH_NOTE + "\n\n"
        try:
            from src.utils import output_context as _oc
            _ctx_note = _oc.describe()
            if _ctx_note:
                pin += _ctx_note + "\n\n"
        except Exception:  # noqa: BLE001
            pass
        if constraints:
            pin += (
                "[HARD CONSTRAINTS — the user was explicit; honor these exactly and do "
                "NOT substitute or omit them:]\n"
                + "\n".join(f"- {c}" for c in constraints)
                + "\n\n"
            )
            if self._verbose:
                print("pipeline: pinned hard constraints:\n" + "\n".join(f"  - {c}" for c in constraints))

        # Canvas-hook mode: prepend the directive block so the orchestrator runs
        # the on-canvas graph via apply_canvas_hooks (above the hard constraints).
        if self._canvas_base_prompt is not None and self._canvas_hooks:
            from src.utils.canvas_hooks import describe_hooks
            hooks_block = describe_hooks(self._canvas_hooks, self._canvas_base_prompt,
                                         flow=self._canvas_flow,
                                         into_canvas=self._hooks_into_canvas(),
                                         passed_reviews=getattr(self._session,
                                                                "reviews_passed", None),
                                         stage_results=self._stage_tag_results(),
                                         edits=self._edit_states())
            if hooks_block:
                # Attach the how-to-run-hooks guidance only now that hooks exist
                # (it's absent from the base system prompt to keep every non-hook
                # turn lean). Guidance first, then the concrete hook block.
                guides.append("canvas_hooks")
                block = hooks_block
                # What has already happened in this run, from the host's own record.
                _led = self._ledger_block()
                if _led:
                    block += "\n" + _led + "\n"
                pin = block + "\n" + pin

        # Canvas selection: the nodes the user has selected on the graph, with
        # their current parameter values. Lets the orchestrator read a node ("read
        # this prompt") and write it back via set_canvas_node_params. The read/edit
        # guidance rides along only when a selection is actually present.
        sel_block = self._describe_canvas_selection()
        # The WHOLE canvas, so a node can be read and changed without first being
        # selected. The graph is sent on every turn anyway; it was simply never
        # described, which quietly made selecting a permission rather than a way
        # of pointing. Below the selection block, which stays the more detailed
        # view of the nodes the user actually singled out.
        graph_block = ""
        if getattr(self, "_canvas_graph", None) and self._canvas_full_graph():
            from src.utils.canvas_view import describe_canvas
            graph_block = describe_canvas(
                self._canvas_graph,
                [n.get("id") for n in (self._canvas_selection or [])])
        if sel_block or graph_block:
            guides.append("canvas_nodes")
            if sel_block:
                pin += sel_block + "\n\n"
            if graph_block:
                pin += graph_block + "\n\n"

        # What the user picked in a history panel (the ComfyUI Image Viewer's strip,
        # ComfyUI's assets sidebar): "use the selected ones" points at files, not
        # nodes. Present only when something is picked (history_selection.md).
        hist_block = self._describe_history_selection()
        if hist_block:
            pin += hist_block + "\n\n"
            if any(i.get("path") and i.get("kind") in ("image", "video")
                   for i in self._history_selection().get("items") or []):
                guides.append("input_images")

        # What the ComfyUI Image Viewer shows (tab, item, frame, range, marks): a few
        # key=value lines, only while it is open and only when it changed - the
        # previous turn's block is taken out of the history (viewer_state.md).
        viewer_block = self._describe_viewer_state()
        if viewer_block:
            pin += viewer_block + "\n\n"
        # Recreating selected shots: the flow (recreate_shots.md), for this turn only.
        if self._recreate_turn(user_text):
            guides.append("recreate_shots")

        # Several workflows open in ComfyUI's tabs. Silent for the ordinary
        # single-tab case (see describe_open_workflows) — it speaks up only when
        # "the canvas" has become ambiguous in a way the user cannot see.
        if getattr(self, "_open_workflows", None):
            from src.utils.canvas_probe import describe_open_workflows
            tabs_block = describe_open_workflows(self._open_workflows)
            if tabs_block:
                pin += tabs_block + "\n\n"

        # `#tag` in the message itself (the sidebar composer has the same `#` menu as
        # the hook prompts): say which node / file each named reference is.
        try:
            from src.utils.chat_tags import describe_chat_tags
            tags_block = describe_chat_tags(user_text, getattr(self, "_canvas_graph", None))
            if tags_block:
                pin += tags_block + "\n\n"
        except Exception:  # noqa: BLE001
            pass

        # Input-image handling guidance — attached only when the user has input
        # images to stage or generated images to reference (else it's dead weight).
        has_input_images = bool(getattr(self._session, "last_user_input_images", None)) \
            or bool(getattr(self._session, "generated_images", None))
        if not has_input_images and isinstance(user_input, list):
            has_input_images = any(isinstance(b, dict) and "image" in b for b in user_input)
        if has_input_images:
            guides.append("input_images")

        # When canvas auto-graphing is off, the user opted out of having every
        # generated workflow loaded onto their canvas — so tell the orchestrator
        # to offer it instead of doing it silently.
        try:
            from src.executor import _autoload_workflows_into_canvas as _autoload
            # Not in a conversation that works in the open graph: what it builds is
            # put on the canvas by the insert itself, and offering to "graph" a
            # workflow the user is looking at is noise.
            if not _autoload() and not self._open_graph_mode():
                pin = pin + (
                    "[CANVAS DISPLAY] Auto-graphing of generated workflows onto the "
                    "ComfyUI canvas is OFF. Build and run workflows as usual, but do NOT "
                    "load them onto the canvas automatically. After you produce a result, "
                    "offer once, in your reply: \"Want me to graph the generated "
                    "workflows — just say the word and I'll load them for you to "
                    "inspect.\" If the user agrees (now or in a later turn), call "
                    "open_workflow_in_canvas(workflow_path) for each workflow you built.\n\n"
                )
        except Exception:  # noqa: BLE001
            pass

        # Recall relevant long-term memory (past preferences + failure→fix lessons)
        # and surface it up front, so the orchestrator ALWAYS sees it before building
        # even if it never calls memory_read itself. Guaranteed recall is the point of
        # the store — leaving it to a discretionary tool call means a model that skips
        # the call never learns from the 60+ lessons on record. memory_read stays
        # available for pulling more detail on demand. Best-effort (returns "" on any
        # error or when memory is disabled); labelled so it reads as recalled context,
        # not a fresh instruction.
        memory_ctx = self._get_memory_context(user_text)
        if memory_ctx:
            pin = pin + (
                "[RECALLED FROM LONG-TERM MEMORY — honor any stated preference below "
                "and avoid repeating a failure noted here; call memory_read for more.]\n"
                + memory_ctx + "\n\n"
            )

        # Per-project memory: what this production has already established
        # (characters, style, locked references, delivery specs). Read from the
        # store beside the project — ComfyUI's user directory, which the pipeline
        # switches when it switches project — so it needs no session state here.
        # Guidance rides along only when there is something to apply it to.
        project_ctx = self._get_project_memory_context()
        if project_ctx:
            guides.append("project_memory")
            pin = pin + project_ctx + "\n\n"

        # The panel's prompt loop: the agent writes, the panel queues. Carries where the
        # prompt goes, every version so far, and which render came out of which —
        # the facts the conversation used to hold until its window slid past them.
        try:
            from src.utils import prompt_loop as _loop
            loop_block = _loop.block(str(getattr(self._session, "session_id", "") or ""))
        except Exception:  # noqa: BLE001 — never cost a turn
            loop_block = ""
        if loop_block:
            guides.append("prompt_loop")
            pin = pin + "[PROMPT LOOP]\n" + loop_block + "\n"

        # Model routing: told only where a rule exists, so a setup without rules pays
        # nothing. The tools are in the "routing" pack either way.
        try:
            from src.utils import model_routing
            if model_routing.rules():
                guides.append("model_routing")
        except Exception:  # noqa: BLE001 - guidance, never a reason to lose a turn
            pass

        # Plan approval — only where someone actually asked to be asked. Resolved
        # here, once, from the three places such a standing rule can live (the
        # user's message, a hook node's directive, the project's memory), so the
        # tools that would run work all consult the same verdict. Last of the
        # blocks: it decides whether anything above it happens this turn.
        if getattr(self._session, "standing_autonomy", ""):
            guides.append("autonomy")
            pin = pin + ("[STANDING INSTRUCTION] The user told you earlier in this "
                         f"conversation: \"{self._session.standing_autonomy}\" - decide "
                         "yourself, do not stop to ask, until they say otherwise.\n\n")
        self._plan_approval = self._detect_plan_approval(user_text, project_ctx)
        if self._plan_approval is not None:
            from src.utils.plan_gate import approval_state
            guides.append("plan_approval")
            pin = pin + approval_state(
                self._plan_approval, bool(getattr(self, "_plan_gate_open", False))) + "\n\n"

        # A chain stopped at a review hook. Like the plan gate this decides whether
        # anything below it happens — but it also carries the one instruction that
        # is easy to get wrong on resume (read the collector NOW, not what it held
        # when it stopped), so it goes in whenever a halt is live OR the graph has
        # a review hook the turn is about to walk into.
        from src.utils.canvas_hooks import _is_review
        halt = getattr(self, "_review_halt", None)
        has_review = any(_is_review(h) for h in (self._canvas_hooks or [])
                         if isinstance(h, dict))
        if halt is not None or has_review:
            from src.utils.review_gate import (binding_table, halt_state,
                                               renumber_note, resumed_note)
            guides.append("review_halt")
            if halt is not None:
                ballot = ({} if halt.is_text() else self._review_collector() or {})
                pin += halt_state(halt, str(ballot.get("node_id") or ""))
                if ballot.get("node_id"):
                    pin += (f"  You may write to that collector directly: "
                            f"set_canvas_node_params({ballot['node_id']}, "
                            f'{{"files": "<one absolute path per line>"}}). Use it when '
                            "they ask for a reference to be REPLACED rather than "
                            "dropped — regenerate it, then put the new path in, keeping "
                            "the lines they kept. It needs no canvas selection while "
                            "this halt is up.\n")
                if self._review_reply == "continue" and halt.is_text():
                    pin += ("  The user APPROVED the text. The stages behind review hook "
                            f"{halt.hook_node_id} are open: carry on with them, reading "
                            "the text as it stands now. If their message also asks for "
                            "a change, make it first.\n")
                elif self._review_reply == "continue":
                    now, where = self._review_goes_on(halt)
                    pin += (f"  The user CONTINUED. What goes on from review hook "
                            f"{halt.hook_node_id} is {where} — {len(now)} file(s), in "
                            "order; these ARE the numbered slots the next stage will "
                            "receive, and this is settled: do not weigh it against "
                            "other lists, folders or earlier rounds.\n"
                            + binding_table(now, self._output_roles(now)) + "\n"
                            + (renumber_note() if now else ""))
                elif self._review_reply == "stop":
                    pin += ("  They said STOP. Run nothing further, confirm what was "
                            "produced and where it is, and end the turn.\n")
                else:
                    pin += ("  Their message this turn was not recognised as a plain "
                            "continue or stop, so the stop is STILL UP. Read it: if it "
                            "is their go-ahead in other words, call release_review("
                            f"\"{halt.hook_node_id}\", user_said=\"<their words>\") and "
                            "carry on; if it asks for a change, make it and ask again.\n")
                for other in getattr(self, "_review_others", []):
                    # The other branches' stops, standing beside the first.
                    o_ballot = ({} if other.is_text() else self._review_collector(other) or {})
                    pin += halt_state(other, str(o_ballot.get("node_id") or ""))
                    if self._review_reply == "continue":
                        o_now, o_where = self._review_goes_on(other)
                        pin += ("  The user's continue answers this one too."
                                + (f" What goes on from it is {o_where} — "
                                   f"{len(o_now)} file(s), settled:\n"
                                   + binding_table(o_now, self._output_roles(o_now)) + "\n"
                                   if o_now else "\n"))
                    elif self._review_reply != "stop":
                        pin += ("  STILL UP. It is answered on its own: release_review("
                                f"\"{other.hook_node_id}\", user_said=\"<their words>\") "
                                "when their message approves THIS one.\n")
                if getattr(self, "_review_others", []):
                    pin += ("  Several stops are standing at once - one per branch. A "
                            "plain `continue` answers all of them; a message that "
                            "approves some and changes others is answered one by one "
                            "with release_review, and each answer is relayed to its own "
                            "branch with message_shot.\n")
                pin += "\n"

        # The guidance goes into the prompt; into the message only where that
        # could not be done.
        if not self._set_turn_guides(guides):
            inline = [t for t in (_orch_partial(n) for n in _TURN_GUIDES if n in guides) if t]
            if inline:
                pin = "\n\n".join(inline) + "\n\n" + pin

        # Ahead of every other block, including the hooks: it does not add a rule,
        # it changes what all of them mean this turn.
        if getattr(self, "_dry_run", False):
            # The hook version is about walking a chain, and tells the agent its
            # REPORT is the product — on a plain request (no hooks) that reads as
            # "describe, don't build", and benchmarked turns did exactly that.
            guide = _orch_partial("dry_run" if getattr(self, "_canvas_hooks", None) else "dry_run_plain")
            if guide:
                pin = guide + "\n\n" + pin

        if isinstance(user_input, list):
            gallery = self._format_image_gallery()
            blocks = list(user_input)
            # Token control: by default the orchestrator receives image bytes (so a
            # vision-capable seat can route on pixels). Set AGENTY_ORCH_IMAGES=0 to
            # send only the attached file paths (already listed in the text block) —
            # the orchestrator delegates visual understanding to run_research, so
            # dropping the bytes removes every input image from each of its tool-call
            # round-trips and slashes context for small/expensive orchestrator models.
            if os.environ.get("AGENTY_ORCH_IMAGES", "1") == "0":
                blocks = [b for b in blocks
                          if not (isinstance(b, dict) and "image" in b)]
            prefix = pin + (gallery + "\n\n" if gallery else "")
            if prefix:
                blocks.insert(0, {"text": prefix})
            return blocks
        return pin + self._prepend_gallery(self._annotate_attachments(user_input, user_text))

    def _log_orchestrator(self) -> None:
        """Write the orchestrator's message history to message_history.log — once
        per turn. Called from the terminal branches AND from a ``finally`` in
        ``stream_async``, so a turn that never reaches a terminal branch (user
        ``/stop``, an exception, or a hang) is still captured. Idempotent via the
        per-turn ``_orch_turn_logged`` flag (reset at the start of each turn).
        """
        if getattr(self, "_orch_turn_logged", False):
            return
        self._orch_turn_logged = True
        try:
            log_agent_messages("ORCHESTRATOR", list(self._orchestrator_agent.messages))
        except Exception:  # noqa: BLE001
            pass

    async def _astream_orchestrator(self, user_input, *, qa_reply_queue: asyncio.Queue | None = None,
                                    canvas_prompt: dict | None = None, canvas_hooks: list | None = None,
                                    canvas_selection: list | None = None,
                                    open_workflows: list | None = None, qa_briefing=None,
                                    dry_run: bool = False):
        """Stream the orchestrator for one turn, then run any signalled workflow.

        This replaces the triage → route → handler block: the orchestrator owns
        the turn end-to-end. After it finishes (no ComfyUI interrupt pending), the
        workflow-signal mailbox is drained and the Executor runs exactly as in the
        legacy Brain stage — so ComfyUI submission / Vision-QA / output-staging is
        unchanged. ComfyUI interrupts are handled identically to the Brain stage.
        """
        self._last_turn_usages = []
        # Keyed by id(agent): the vision/video pools may hold several instances.
        self._vision_usage_snap = {id(a): self._usage_snapshot(a) for a in _vision_agents()}
        self._video_usage_snap = {id(a): self._usage_snapshot(a) for a in _video_agents()}
        user_text = self._extract_text(user_input)
        # Register image paths embedded in a plain-text message so assembly/LoadImage
        # wiring receives real input paths (Chainlit-style callers set this already).
        if not self._user_opened_turn():
            self._fresh_input_images = []
        if not isinstance(user_input, list) and self._turn_origin() != "shots":
            # (Not a lead woken by its branches: the paths in a report are what
            # the branches made, not something handed in to work from.)
            _imgs, _ = Pipeline._scan_media_paths(user_text)
            if _imgs:
                self._session.last_user_input_images = _imgs
                if self._user_opened_turn():
                    self._fresh_input_images = list(_imgs)
        synth = TriageResult(intent=MessageIntent.new_request, response=None,
                             confidence=1.0, run_qa=False)

        # Canvas-hook mode: the user annotated their on-canvas graph. Splice the
        # hook nodes out of the captured API prompt and stash the clean base for
        # apply_canvas_hooks; describe the hooks in the orchestrator input.
        self._canvas_base_prompt = None
        # Loop start / loop break nodes do no work: they are read here and taken
        # out of the wiring, so everything below sees ordinary hook chains.
        from src.utils import hook_flow as _hook_flow
        # A stage is usually hook -> generator -> save node -> next hook: join the
        # hooks across those real nodes first, or a loop and a review stop see only
        # the hooks that happen to be wired to each other directly.
        try:
            from src.utils.canvas_hooks import link_through_nodes as _link
            from src.utils.canvas_hooks import strip_exec_links as _no_exec
            canvas_prompt = _no_exec(canvas_prompt)
            if self._branch_info():
                # What this branch set in its earlier turns: it never went onto the
                # shared canvas (src/utils/branch_canvas.py), so it is put back here.
                from src.utils import branch_canvas as _bc
                _bc.overlay(canvas_prompt, self._thread_id_now())
            self._branch_values_waiting = self._take_branch_values(canvas_prompt)
            canvas_hooks = _link(canvas_hooks, canvas_prompt)
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"pipeline: could not follow the hooks through the graph ({exc})")
        self._canvas_flow = _hook_flow.plan(canvas_hooks)
        self._canvas_hooks = self._canvas_flow.hooks
        self._loop_states = {}
        self._forwarded = {}
        self._texts_placed = {}
        self._canvas_keeplive_run = False
        self._canvas_keeplive_targets = []
        # Which stage ran this turn, under which version (see _version_stage), and
        # a version the user named outright.
        self._stage_runs = {}
        self._version_named = 0
        self._hook_run_stopped = None
        # Set when the canvas is scoped to the hooks at turn setup; pushed only if
        # a run actually starts (see apply_canvas_hooks).
        self._hook_scope_note = ""
        # Dry run: everything up to the submission happens — the hooks are read, the
        # values written, the variants built to disk — and each graph is answered
        # with stand-in paths instead of being handed to ComfyUI. Armed on the
        # module too, because the tools that must recognise a stand-in (analysis,
        # upload) are module-level and never see `self`.
        self._dry_run = bool(dry_run)
        self._dry_graphed = []
        try:
            from src.utils import dry_run as _dry_mod
            _dry_mod.arm(self._dry_run)
        except Exception:  # noqa: BLE001
            pass
        # How many times each (node, input) has been handed back this turn for
        # breaking a hard model limit. Told once, an agent shortens; told the same
        # thing three times it is stuck, and needs different advice, not the same
        # sentence again.
        self._limit_handbacks = {}
        # Plan approval. The gate is shut for a turn whose plan someone asked to
        # approve, and stands open for exactly the one turn that follows the user
        # answering — which is what their last message was, if the flag survived
        # from the previous turn. Resolved into _plan_approval by the input build.
        self._plan_gate_open = bool(getattr(self._session, "plan_awaiting_reply", False))
        self._session.plan_awaiting_reply = False
        self._plan_approval = None
        self._plan_gate_fired = False
        # What run_planner returned this turn: the host keeps it as the plan the
        # panel's overview shows when the reply did not spell one out.
        self._planner_raw = ""
        # "Don't stop, decide yourself" - the user's, for the rest of the conversation.
        try:
            from src.utils import standing_orders
            if self._user_opened_turn():
                self._session.standing_autonomy = standing_orders.update(
                    getattr(self._session, "standing_autonomy", ""), user_text)
        except Exception:  # noqa: BLE001 - never cost a turn
            pass
        # A review halt left standing by an earlier turn, and how this message
        # answers it. Cleared from the session either way: a halt that has been
        # answered is spent, and one that has NOT is re-armed at the end of this
        # turn — so an unrelated message in between can never silently drop it.
        self._review_halt = self._restore_review_halt()
        self._review_others = self._restore_other_halts()
        self._review_armed_more = []
        self._review_released = set()
        self._review_reply = self._read_review_reply(user_text)
        self._review_reply_initial = self._review_reply
        # The user's own words this turn: what release_review is held to.
        self._review_user_text = user_text if isinstance(user_text, str) else ""
        try:
            from src.utils.interject_hook import clear_spoken as _clear_spoken
            _clear_spoken(self._thread_id_now())
        except Exception:  # noqa: BLE001
            pass
        self._review_armed = None
        self._session.review_halt = None
        # Which review hooks are behind us. A continue adds the one it answers,
        # and it STAYS answered across the turns that follow - a review is of the
        # work it was shown, and is asked again only when that work is redone
        # (see _reopen_reviews_after) or the run is stopped. Emptying this on any
        # turn that began with no stop standing shut a long-approved screenplay
        # review again in the middle of a run, with no stop for anyone to answer.
        passed = list(getattr(self._session, "reviews_passed", None) or [])
        if self._review_halt is not None and self._review_reply == "continue":
            # A plain continue answers every stop that is standing.
            passed.append(str(self._review_halt.hook_node_id))
            passed += [str(h.hook_node_id) for h in self._review_others]
        elif self._review_halt is not None and self._review_reply == "stop":
            passed = []
        self._session.reviews_passed = list(dict.fromkeys(passed))
        self._session.review_halts_more = []
        # How many times each workflow has been re-run after a provider refused it
        # on content grounds. Per-turn: a refusal that ran out of retries is not
        # held against the next request.
        self._policy_retries = {}
        self._chain_output_paths = []
        self._hook_products = {}
        # The QA briefing in force this turn, already resolved by the caller
        # (a canvas qa hook wins over the thread's /qa briefing). None = no QA.
        self._qa_briefing = qa_briefing
        # The prompt loop's unsupervised run lives for one turn (prompt_autoloop).
        self._autoloop = None
        # Arbitrary selected nodes (id/type/title/widgets) the orchestrator can
        # read and write back via set_canvas_node_params.
        self._canvas_selection = [n for n in (canvas_selection or []) if isinstance(n, dict)]
        # ComfyUI's open tabs. The graph above is whichever one is ACTIVE, and
        # nothing in it says whether it was one of several.
        self._open_workflows = [w for w in (open_workflows or []) if isinstance(w, dict)]
        # The canvas EXACTLY as the user has it, kept apart from the spliced and
        # hook-scoped `_canvas_base_prompt` below. That one is "what would run";
        # this one is "what is on screen", and it is what read/write on arbitrary
        # nodes has to go through — scoping to the hooks would otherwise make
        # every node outside the hook's branch invisible and uneditable.
        self._canvas_graph = canvas_prompt if isinstance(canvas_prompt, dict) else {}
        # The same dict, for tools outside this class (the ayon_* tools read the AYON nodes off it and add the
        # nodes they place, so the graph stays the one the other canvas tools see).
        try:
            from agenty_core.utils import turn_scope as _ts_canvas
            _ts_canvas.current().set("canvas_prompt", self._canvas_graph)
        except Exception:  # noqa: BLE001
            pass
        # Sequence / shot named on the canvas (an AYON context node, else an
        # agentY context node): where this turn's files go and what they are called.
        try:
            from src.utils import output_context as _oc
            _ctx = _oc.from_canvas(canvas_prompt)
            if _ctx:
                _oc.set_current(sequence=_ctx["sequence"], shot=_ctx["shot"], source=_ctx["source"])
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"pipeline: could not read the output context ({exc})")
        # What this turn has changed on that canvas, and whether prepare_workflow
        # has already been told about it (see _canvas_rebuild_refusal).
        self._canvas_edits = []
        self._canvas_rebuild_warned = False
        self._canvas_edit_rejected = None
        self._canvas_edit_first_said = False
        if isinstance(canvas_prompt, dict) and canvas_prompt:
            try:
                from src.utils.canvas_hooks import (splice_hook_nodes, prune_to_hooks,
                                                    hook_scoped_graph)
                # Scope the canvas to what the executed hooks actually reach, so a
                # hook on one branch of a big graph doesn't drag every unrelated
                # output chain into the run (and into every workflow written for
                # it). Only when hooks actually drive this turn: the canvas is sent
                # on every turn, and a disabled hook left on it must not silently
                # trim a plain request. Off → the whole canvas runs, as before.
                scoped, dropped = canvas_prompt, []
                if self._canvas_hooks and hook_scoped_graph():
                    scoped, dropped = prune_to_hooks(
                        canvas_prompt,
                        [h.get("hook_node_id") for h in self._canvas_hooks])
                # Hooks carry the declared type of each input they feed, which is
                # what keeps a STRING target from being rewired to an IMAGE anchor.
                cleaned, removed = splice_hook_nodes(scoped, self._canvas_hooks)
                self._canvas_base_prompt = cleaned
                # Tags whose `remember` switch is on become named references in the
                # project's memory, so the name still resolves in another graph (or
                # from a Claude Desktop session on the same ComfyUI). Read from the
                # FULL canvas, not the scoped copy: a remembered reference is not
                # required to be wired into a hook, and scoping would have trimmed it
                # away before it could be written.
                try:
                    from src.utils.tag_memory import sync as _sync_tags
                    kept = _sync_tags(canvas_prompt)
                    if kept and self._verbose:
                        print("pipeline: remembered tag(s) -> project memory: "
                              + ", ".join("#" + t for t in kept))
                except Exception as exc:  # noqa: BLE001 — never cost the user a turn
                    if self._verbose:
                        print(f"pipeline: could not remember tags ({exc}).")
                # Held, not announced. The canvas is sent on EVERY turn, so this
                # preparation happens whether or not anything is going to be run —
                # and saying "🎯 Hook scope: 17 node(s)…" in front of an answer to
                # "what does this graph do?" tells the user a run has started when
                # none has. It is pushed by apply_canvas_hooks, at the point it
                # becomes true.
                self._hook_scope_note = (
                    f"🎯 Hook scope: {len(cleaned)} node(s) connected to the hook(s); "
                    f"left out {len(dropped)} unrelated node(s)." if dropped else "")
                if self._verbose:
                    print(f"pipeline: canvas-hook mode — {len(self._canvas_hooks)} hook(s), "
                          f"spliced {len(removed)} hook node(s); base graph has "
                          f"{len(cleaned)} node(s)"
                          + (f" (scoped out {len(dropped)})" if dropped else "") + ".")
            except Exception as exc:  # noqa: BLE001
                print(f"pipeline: canvas-hook splice failed ({exc}); ignoring canvas graph.")

        # What this turn produces is tagged with what it was for; last turn's tags
        # are not this turn's. (The sidecars on disk are the record that lasts.)
        try:
            from src.utils.output_tags import clear as _clear_tags
            _clear_tags()
        except Exception:  # noqa: BLE001
            pass
        # Hooks that remember: put last time's answer back before anyone is asked
        # to produce it again.
        self._apply_hook_cache()
        self._ledger_turn_start()
        self._pin_tool_packs(bool(getattr(self, "_lead_active", False)), user_text)

        self._ensure_orch_clean_history()
        # Mark where this turn's messages begin so the learnings pass (fired on
        # completion) analyses only what just happened, not the whole window.
        _orch_msg_start = len(getattr(self._orchestrator_agent, "messages", []) or [])
        orch_input = self._build_orchestrator_input(user_input, user_text)
        # signal_workflow_ready is a module-level tool (the subagents share it), so
        # its gate has to travel on the mailbox rather than through `self`.
        try:
            from src.utils.workflow_signal import set_execution_hold
            set_execution_hold(self._plan_gate_refusal(announce=False)
                               or self._review_gate_refusal(announce=False))
        except Exception:  # noqa: BLE001
            pass
        # And what this turn changes on the canvas: a file built before those
        # changes must not be signalled as if it carried them (stale_against_canvas).
        try:
            import time as _time
            from src.utils.workflow_signal import set_canvas_probe

            def _turn_canvas_edits() -> list:
                if getattr(self, "_canvas_hooks", None) or getattr(self, "_autoloop", None):
                    return []
                return list(getattr(self, "_canvas_edits", None) or [])
            set_canvas_probe(_turn_canvas_edits, _time.time())
        except Exception:  # noqa: BLE001
            pass
        current_input: Any = orch_input
        _snap = self._usage_snapshot(self._orchestrator_agent)
        # Drop any tool-activity / canvas-patch left over from a previous turn.
        _clear_tools()
        _clear_canvas_patch()
        # What this conversation's branches wrote while it was not looking.
        self._deliver_branch_values()
        _clear_exec_errors()
        # A halt the user has just answered is over — tell the panel, so the action
        # bar stops offering Continue / Stop. Pushed here rather than where the
        # reply is read, because the clear above would wipe it.
        if self._review_halt is not None and self._review_reply:
            from src.utils.canvas_patch import push as _push_patch
            _push_patch({"op": "review_released", "answer": self._review_reply,
                         "hook_node_id": self._review_halt.hook_node_id,
                         "text": self._review_halt.is_text()})
            self._record_review_preference(user_text)

        # ComfyUI run failures are healed inline by the executor (repair_fn below):
        # each failed member is repaired concurrently and re-queued on the fly,
        # bounded per-member, so there is no orchestrator re-drive loop here.
        _late_redrives = 0
        _intent_redrives = 0
        _work_redrives = 0
        _cut_redrives = 0
        _cut_off: list = []
        self._canvas_touched, self._canvas_unwired, self._work_repaired = set(), {}, None
        while True:
            interrupt_result = None
            yield {"_orchestrator_start": True}
            async for event in self._stream_until_cut_off(current_input, _cut_off):
                yield event
                if "result" in event:
                    agent_result = event["result"]
                    if getattr(agent_result, "stop_reason", None) == "interrupt":
                        for intr in getattr(agent_result, "interrupts", []):
                            if getattr(intr, "name", None) == INTERRUPT_NAME:
                                interrupt_result = intr
                                break
                for _prog_chunk in _drain_progress():
                    yield {"data": _prog_chunk, "progress_line": True}
                # Surface the agent's tool calls + results inline in the chat.
                for _ta in _drain_tools():
                    yield {"tool_activity": _ta}
                # Push any node edits back to the live canvas.
                for _cp in _drain_canvas_patch():
                    yield {"canvas_patch": _cp}
            # Flush any tool activity / canvas edits emitted after the last event.
            for _ta in _drain_tools():
                yield {"tool_activity": _ta}
            for _cp in _drain_canvas_patch():
                yield {"canvas_patch": _cp}
            # The model was cut off (output limit, or a prompt that no longer fits):
            # the task is not done and the user has been told nothing. Trim, and
            # carry on in the same turn - bounded, then the error is theirs to see.
            if _cut_off:
                _exc = _cut_off.pop()
                _again = self._cut_off_input(_exc, _cut_redrives)
                if not _again:
                    raise _exc
                _cut_redrives += 1
                _push_progress("↻ The model was cut off mid-task - carrying on.")
                yield {"data": "\n\n"}
                current_input = _again
                continue
            # Something the user said after the agent's last tool call — while it was
            # writing its answer — has no tool boundary left to ride on. Read it now,
            # in this turn, instead of handing it back to wait for the next one.
            if interrupt_result is None and _late_redrives < _MAX_LATE_REDRIVES:
                from src.utils.interject_hook import take_pending as _take_pending
                _late = _take_pending("interjection_after_answer")
                if _late:
                    _late_redrives += 1
                    yield {"data": "\n\n"}
                    current_input = _late
                    continue
            # "Let me do X:" - and the turn ended there, with no tool call. Sent
            # back, rather than handed to the user as a promise (intent_guard).
            if interrupt_result is None:
                _again = self._unfinished_intent_input(_intent_redrives)
                if _again:
                    _intent_redrives += 1
                    yield {"data": "\n\n"}
                    current_input = _again
                    continue
                # The graph the turn worked on is still broken (work_guard).
                _again = await self._unfinished_work_input(_work_redrives, _orch_msg_start)
                if _again:
                    _work_redrives += 1
                    yield {"data": "\n\n"}
                    current_input = _again
                    continue
            yield {"_orchestrator_done": True}

            if interrupt_result is None:
                # Executor handoff — drain the workflow-signal mailbox and run.
                workflow_paths = self._pending_execution_paths()
                # Keep-live producers injected their value(s) into the captured base
                # graph but queued no batch (no sweep / signal) — run the canvas once
                # so those values render. Skipped when anything else was already
                # queued (a sweep's build_batch deep-copies the injected base graph,
                # so the values ride along there).
                _keeplive_run = False
                if (not workflow_paths and getattr(self, "_canvas_keeplive_run", False)
                        and isinstance(self._canvas_base_prompt, dict) and self._canvas_base_prompt):
                    try:
                        import tempfile as _tf
                        _kd = Path(_tf.mkdtemp(prefix="agenty_keeplive_"))
                        _kp = _kd / "canvas_keeplive.json"
                        _kp.write_text(json.dumps(self._keeplive_prompt()), encoding="utf-8")
                        workflow_paths = [str(_kp)]
                        _keeplive_run = True
                        if self._verbose:
                            print("pipeline: keep-live canvas run — queued base graph with "
                                  "injected producer value(s).")
                    except Exception as _exc:  # noqa: BLE001
                        print(f"pipeline: keep-live canvas run could not be queued ({_exc}).")
                workflow_paths = self._expand_variations(workflow_paths, self._last_brainbriefing_json or "")
                # The last gate before ComfyUI. apply_canvas_hooks queues nothing in a
                # dry run, but a signalled workflow and the keep-live canvas run both
                # arrive here without passing a tool that could have stopped them —
                # so "nothing is submitted" is enforced at the submission itself.
                if self._dry_run and workflow_paths:
                    _hh = [h for h in (self._canvas_hooks or []) if isinstance(h, dict)]
                    for _wp in workflow_paths:
                        self._dry_run_one(_wp, _hh[0] if len(_hh) == 1 else None)
                    workflow_paths = []
                # Reset this turn's outputs before the deferred batch, but KEEP any
                # produced mid-turn by run_workflow_now (chained stages) so they're
                # still staged. Non-chain turns have none, so this equals .clear().
                self._session.current_output_paths[:] = list(self._chain_output_paths)
                exec_paths = self._session.current_output_paths
                _outputs_before = len(exec_paths)  # chain outputs already staged
                _qa_fail_event: dict | None = None
                _batch_no = 0
                _ran_paths: list = []
                _ran_keeplive = bool(_keeplive_run)
                while workflow_paths:
                    _batch_no += 1
                    _ran_paths.extend(workflow_paths)
                    # Name what is about to come out: the hook that drove this run if
                    # there was one, else the briefing the workflow was built from.
                    _hooks = [h for h in (self._canvas_hooks or []) if isinstance(h, dict)]
                    self._tag_run_outputs(_hooks[0] if len(_hooks) == 1 else None)
                    if self._verbose:
                        count = len(workflow_paths)
                        tag = f"{count} workflows (batch)" if count > 1 else workflow_paths[0]
                        print(f"pipeline: Orchestrator signaled {tag} ready.")
                    # Fresh error mailbox for this run; the executor records only
                    # members it could NOT heal (healed failures never land here).
                    if _batch_no == 1:
                        _clear_exec_errors()
                    _batch = _execute_workflows_batch(
                        workflow_paths,
                        self._last_brainbriefing_json or "",
                        user_message=user_text,
                        verbose=self._verbose,
                        collected_paths=exec_paths,
                        qa_briefing=self._qa_briefing,
                        # A member that RAN but missed the user's QA criteria is
                        # re-generated against exactly the criteria it missed,
                        # bounded by qa.max_retries. Never for the keep-live run:
                        # that is the user's own canvas graph, not ours to rewrite.
                        qa_retry_fn=None if _keeplive_run else self._qa_retry,
                        # Heal failed members in place, concurrently, on the fly:
                        # the executor re-queues each healed workflow immediately
                        # while the survivors keep running (≤3 repairs at once).
                        # EXCEPT the keep-live run — that is the user's ON-CANVAS
                        # graph; never rebuild it (a real problem, e.g. a missing
                        # output node, is surfaced for the user to fix instead of
                        # looping the fixer over their graph).
                        repair_fn=None if _keeplive_run else self._heal_exec_failure,
                        max_concurrent_repairs=3,
                    )
                    # The render is most of a turn, and the orchestrator is idle for all
                    # of it. A message sent now wakes it to read and act on the message
                    # while the render keeps going (src/utils/turn_checkin.py).
                    async for _kind, line in _interleave_checkins(
                            _batch, _interject_pending, self._render_checkin):
                        if _kind == "checkin":
                            yield line
                            continue
                        if isinstance(line, dict) and line.get("qa_fail"):
                            _qa_fail_event = line
                            break
                        yield {"data": _line_chunk(line), "progress_line": True}
                        # Surface any tool calls the executor's agents make (QA,
                        # error-check) so they aren't stranded in the buffer.
                        for _ta in _drain_tools():
                            yield {"tool_activity": _ta}
                    # Flush executor-phase tool activity after the batch finishes.
                    for _ta in _drain_tools():
                        yield {"tool_activity": _ta}

                    # The set verdict: the criteria only a set can answer, on the
                    # path that produces most sets. Per-file QA is told to mark
                    # those n/a because they are checked here — a promise that has
                    # to hold on the queued batch too, not just on run_now.
                    # Does each picture show what was asked for? Asked of a local
                    # decision model when there is one; it only ever adds a line.
                    try:
                        from src.utils import decision_models as _dm
                        _missed = await asyncio.to_thread(_dm.prompt_check, list(exec_paths[_outputs_before:]))
                        if _missed:
                            yield {"data": "\n\n" + _dm.prompt_check_text(_missed)}
                    except Exception:  # noqa: BLE001 - never cost the run its report
                        pass
                    _set = await self._qa_set_verdict(list(exec_paths[_outputs_before:]))
                    if _set and not _set.get("passed"):
                        yield {"data": ("\n\n🔍 QA — the outputs pass individually, but "
                                        "as a SET they miss: "
                                        + "; ".join(_set.get("missed") or [])
                                        + ". They are all delivered; say the word to "
                                          "re-run the ones that break it.")}

                    if _qa_fail_event:
                        break
                    # A workflow the agent signalled while reading a message during this
                    # batch runs now, after the batch it arrived in — not dropped when
                    # the turn ends.
                    _keeplive_run = False
                    workflow_paths = self._expand_variations(
                        self._pending_execution_paths(), self._last_brainbriefing_json or "")
                    if self._dry_run and workflow_paths:
                        for _wp in workflow_paths:
                            self._dry_run_one(_wp, None)
                        workflow_paths = []

                # ── Surface members inline-healing couldn't fix ──────────────── #
                # The executor already healed failed members on the fly (repair_fn
                # above) and re-queued each one immediately, concurrently, while the
                # survivors kept running. Anything still in the error mailbox is a
                # member that exhausted its heal budget — surface it (keeping every
                # partial success) instead of re-repairing or re-driving the loop.
                _exec_errors = _get_exec_errors() if not _qa_fail_event else []
                if _exec_errors:
                    _partial = len(exec_paths) > _outputs_before
                    _failed: dict[str, dict] = {}
                    for _e in _exec_errors:
                        _wp = _e.get("workflow_path") or (workflow_paths[0] if workflow_paths else "")
                        if _wp:
                            _failed.setdefault(_wp, _e)
                    _err0 = next(iter(_failed.values()), {})
                    _det = _err0.get("details") or {}
                    _nt = _det.get("node_type", "?")
                    _why = _det.get("exception_message") or _err0.get("error") or "unknown error"
                    # A provider refusing the content is not a broken run, and
                    # telling the user it "could not be auto-healed" sends them
                    # looking for a defect that isn't there.
                    _refused = _det if _det.get("kind") == "content_policy" else None
                    if _refused and not _partial:
                        # An input refusal names only the provider's own asset id, so
                        # "a reference image was refused" leaves every reference on the
                        # graph a suspect. The graph knows which ones were sent, on
                        # which slot, from which file, and what each was FOR.
                        _shortlist = self._refused_references(
                            next(iter(_failed), ""), _det.get("node_id"))
                        _rerun = (" and it was still refused after re-running it"
                                  if _refused.get("stage") != "input" else "")
                        yield {"data": (
                            f"\n\n🚫 {_refused.get('provider', 'The provider')} refused this "
                            f"generation on content grounds{_rerun}. Nothing is wrong with "
                            f"the workflow.\n\n"
                            f"> {_refused.get('what_it_said', _why)}\n\n"
                            + (_shortlist + "\n\n" if _shortlist else "")
                            + f"{_refused.get('what_to_do', '')}")}
                        self._record_chat_summary(user_text, synth, status="refused",
                                                  raw_json=self._last_brainbriefing_json)
                        self._record_agent_usage(self._orchestrator_agent, _snap)
                        self._session.last_agent = "orchestrator"
                        self._log_orchestrator()
                        return
                    if _partial:
                        # Some members succeeded — keep and report them; just flag
                        # the ones that couldn't be produced instead of hard-failing.
                        _lead = (f"were refused by {_refused.get('provider', 'the provider')} "
                                 f"on content grounds" if _refused else
                                 f"could not be healed (e.g. `{_nt}`: {_why})")
                        yield {"data": (f"\n\n⚠️ {len(_failed)} of the batch {_lead}; keeping "
                                        f"the {len(exec_paths) - _outputs_before} that "
                                        f"succeeded.")}
                        # fall through to the normal completion path below.
                    elif _keeplive_run:
                        # The user's own on-canvas graph errored — don't heal it;
                        # point them at the likely cause (often no output node).
                        yield {"data": (f"\n\n⚠️ Your canvas graph couldn't run — ComfyUI reported: "
                                        f"{_why}. The hook value was placed on the canvas; the graph "
                                        f"itself needs a fix (commonly a missing output node like "
                                        f"SaveImage/PreviewImage wired to the generator). I left your "
                                        f"graph untouched.")}
                        self._record_chat_summary(user_text, synth, status="failed",
                                                  raw_json=self._last_brainbriefing_json)
                        self._record_agent_usage(self._orchestrator_agent, _snap)
                        self._session.last_agent = "orchestrator"
                        self._log_orchestrator()
                        return
                    else:
                        yield {"data": (f"\n\n❌ ComfyUI run failed and could not be auto-healed "
                                        f"(error in `{_nt}`: {_why}). Stopping so you can take a look.")}
                        self._record_chat_summary(user_text, synth, status="failed",
                                                  raw_json=self._last_brainbriefing_json)
                        self._record_agent_usage(self._orchestrator_agent, _snap)
                        self._session.last_agent = "orchestrator"
                        self._log_orchestrator()
                        return

                if _qa_fail_event:
                    if qa_reply_queue is not None:
                        yield {"qa_fail_ask": True, **_qa_fail_event}
                        _answer = await qa_reply_queue.get()
                        if _is_affirmative(_answer):
                            yield {"data": "\n\n_🔄 Retrying with QA feedback…_"}
                            current_input = self._build_qa_feedback_prompt(
                                user_text, user_text, _qa_fail_event
                            )
                            continue
                    self._record_chat_summary(user_text, synth, status="qa_failed",
                                              raw_json=self._last_brainbriefing_json)
                    self._record_agent_usage(self._orchestrator_agent, _snap)
                    self._session.last_agent = "orchestrator"
                    self._log_orchestrator()
                    return

                # A job that ran clean becomes a machine-local template, so the same job
                # with new inputs skips research and assembly next time
                # (src/utils/local_templates_hook.py; setting local_templates_auto).
                if (_ran_paths and not self._dry_run and not _ran_keeplive and not self._canvas_hooks
                        and len(exec_paths) > _outputs_before):
                    try:
                        from src.utils import local_templates_hook as _lth
                        if await asyncio.to_thread(_lth.record_turn, _ran_paths, user_text,
                                                   list(exec_paths[_outputs_before:])):
                            self._catalog_names_cache = None     # the new template is pickable now
                    except Exception:  # noqa: BLE001 - a courtesy after the run
                        pass

                # A dry run's whole product is the account of what it would have
                # done, so it is stated by the runtime rather than left to the
                # agent's summary — which graphs were built, where they are, and
                # what each would have produced.
                if self._dry_run:
                    try:
                        from src.utils import dry_run as _dry_mod
                        _summary = _dry_mod.summary()
                    except Exception:  # noqa: BLE001
                        _summary = ""
                    if _summary and self._dry_graphed:
                        _summary += ("\n   Open in ComfyUI ▸ Workflows: "
                                     + ", ".join(self._dry_graphed))
                    yield {"data": "\n\n" + (_summary or (
                        "🧪 DRY RUN — nothing was submitted to ComfyUI, and nothing was "
                        "built either: no run was reached this turn."))}
                self._record_chat_summary(user_text, synth, status="completed",
                                          raw_json=self._last_brainbriefing_json)
                self._record_agent_usage(self._orchestrator_agent, _snap)
                self._session.last_agent = "orchestrator"
                self._log_orchestrator()
                self._learn_from_orchestrator_turn(_orch_msg_start)
                if self._verbose:
                    print("pipeline: Orchestrator finished.")
                return

            # ── ComfyUI interrupt: stream progress, then resume ────── #
            raw_reason = interrupt_result.reason or ""
            prompt_id_o = ""
            client_id_o = ""
            try:
                _r = json.loads(raw_reason)
                if isinstance(_r, dict):
                    prompt_id_o = str(_r.get("prompt_id", ""))
                    client_id_o = str(_r.get("client_id", "") or "")
                else:
                    prompt_id_o = str(_r)
            except Exception:
                prompt_id_o = raw_reason
            if self._verbose:
                print(f"pipeline: ComfyUI interrupt — streaming prompt_id={prompt_id_o}")
            yield {"data": f"\n\n_⏳ ComfyUI job queued (`{prompt_id_o}`). Streaming progress…_"}
            history_result_o: dict = {}
            async for ev in _stream_comfyui_job(prompt_id_o, client_id_o):
                if isinstance(ev, dict):
                    history_result_o = ev["history"] if "history" in ev else ev
                    break
                yield {"data": f"\n_{ev}_"}
            # A job the USER stopped is not a job that failed, and the difference
            # has to be made here rather than left to the agent to infer.
            #
            # Handing the interrupt back as an ordinary result gives the agent
            # `{"interrupted": true, "error": "Execution interrupted"}` — and an
            # agent that receives an error about a workflow repairs the workflow.
            # It did exactly that: printed "not a workflow error", then re-queued
            # a repaired version of the graph the user had just cancelled. Pressing
            # stop has to mean stopped.
            _stopped_note = interrupted_turn_note(history_result_o)
            if _stopped_note:
                yield {"data": _stopped_note}
                self._record_chat_summary(user_text, synth, status="interrupted",
                                          raw_json=self._last_brainbriefing_json)
                self._record_agent_usage(self._orchestrator_agent, _snap)
                self._session.last_agent = "orchestrator"
                self._log_orchestrator()
                return
            yield {"data": "\n_✅ ComfyUI job finished — resuming…_"}
            current_input = [
                {
                    "interruptResponse": {
                        "interruptId": interrupt_result.id,
                        "response": json.dumps(history_result_o),
                    }
                }
            ]

    async def _render_checkin(self):
        """The orchestrator reads a message that arrived while ComfyUI renders.

        Its loop has ended — it signalled its workflows — so it is free to run while
        the executor monitors the render. What it signals now is picked up after the
        current batch; what it interrupts, the executor sees as interrupted.
        """
        from src.utils.interject_hook import take_pending
        text = take_pending("interjection_during_render")
        if not text or self._orchestrator_agent is None:
            return
        yield {"data": "\n\n"}
        async for event in self._orchestrator_agent.stream_async(text):
            yield event
            for _prog_chunk in _drain_progress():
                yield {"data": _prog_chunk, "progress_line": True}
            for _ta in _drain_tools():
                yield {"tool_activity": _ta}
            for _cp in _drain_canvas_patch():
                yield {"canvas_patch": _cp}
        for _ta in _drain_tools():
            yield {"tool_activity": _ta}
        for _cp in _drain_canvas_patch():
            yield {"canvas_patch": _cp}
        yield {"data": "\n\n"}

    @staticmethod
    def _user_asked_for_subagent(text: str) -> bool:
        """True only when the user's message explicitly asks to use/spawn a subagent.

        Gates ``spawn_subagent`` so the orchestrator can't reach for it on routine
        turns. Matches an explicit ``subagent`` mention, or a spawn/use/delegate
        verb near the word ``agent``.
        """
        import re as _re
        t = (text or "").lower()
        if "subagent" in t or "sub-agent" in t or "sub agent" in t:
            return True
        return bool(_re.search(
            r"\b(spawn|spin\s*up|launch|create|use|delegate\s+to)\b[^.?!]{0,30}\bagents?\b", t))

    async def stream_async(self, user_input, *, qa_reply_queue: asyncio.Queue | None = None,
                           canvas_prompt: dict | None = None, canvas_hooks: list | None = None,
                           canvas_selection: list | None = None,
                           open_workflows: list | None = None, qa_briefing=None,
                           dry_run: bool = False):  # noqa: ANN201
        """Async generator for one turn: the orchestrator owns the whole turn
        and streams its events (and those of the specialists it delegates to).

        Yields the same event dicts that a Strands Agent.stream_async would.
        """
        # Stamp this conversation onto every message-history record for this turn
        # so the log viewer can group records by conversation. session_id is the
        # thread id in the side panel (see _restore_state); "default"/CLI otherwise.
        try:
            set_log_thread(getattr(self._session, "session_id", "") or "")
        except Exception:  # noqa: BLE001
            pass

        # The orchestrator owns the whole turn — it routes natively by choosing
        # which specialist tool to call (no triage, no rigid router).
        _trace("pipeline.stream_async: orchestrator begin")
        # Gate spawn_subagent to an explicit user request only — a small
        # orchestrator model otherwise spins up subagents for routine work the
        # direct path already handles. Re-armed every turn from THIS message.
        try:
            from src.tools.orchestration import set_subagent_allowed as _set_sa
            _set_sa(self._user_asked_for_subagent(self._extract_text(user_input)))
        except Exception:  # noqa: BLE001
            pass
        # A lead conversation runs on the Lead tier's model (src/utils/shots.py).
        try:
            self.use_lead_model(self._is_lead_turn(self._extract_text(user_input)))
        except Exception:  # noqa: BLE001
            pass
        self._orch_turn_logged = False  # reset per turn; _log_orchestrator sets it
        # This turn's files go to THIS pipeline's session. The module-wide sinks
        # are whichever pipeline registered last, and with several conversations
        # running there is one pipeline per conversation.
        try:
            from src.tools.annotate import set_turn_output_sink as _turn_annotate_sink
            from agenty_core.tools.image_io import set_turn_output_sink as _turn_download_sink
            _turn_annotate_sink(self._register_output_path)
            _turn_download_sink(self._register_output_path)
        except Exception:  # noqa: BLE001
            pass
        try:
            async for event in self._astream_orchestrator(
                user_input, qa_reply_queue=qa_reply_queue,
                canvas_prompt=canvas_prompt, canvas_hooks=canvas_hooks,
                canvas_selection=canvas_selection, open_workflows=open_workflows,
                qa_briefing=qa_briefing,
                dry_run=dry_run,
            ):
                yield event
        finally:
            # Log on ANY exit: normal completion, exception, or cancellation
            # (user /stop or a hang) — so every request lands in the log.
            self._log_orchestrator()
            # Disarm unconditionally: a dry run that died mid-turn must not leave
            # the next one refusing to submit anything.
            try:
                from src.utils import dry_run as _dry_mod
                _dry_mod.reset()
            except Exception:  # noqa: BLE001
                pass
            # Same reason: a gated turn that died mid-way still handed the ball to
            # the user, and must not leave the queue held shut for the next one.
            self._arm_plan_gate()
            # And a turn that died mid-review must not lose the stop — the stage
            # behind it is the one nobody has approved.
            self._arm_review_halt()
        _trace("pipeline.stream_async: orchestrator done")

    # ── Internal helpers ─────────────────────────────────────────────── #

    def _canvas_lease_refusal(self, structural: bool = True) -> str:
        """"" when this turn may change the open canvas, else the tool's answer.

        Several conversations can run at once and they share one canvas; the
        first to change it holds it until its turn ends (src/utils/canvas_lease.py).

        A branch of a pipeline is the exception, and never holds it: its values
        are kept as its own and reach the canvas through its lead
        (src/utils/branch_canvas.py), so branches do not wait on each other.
        What it may not do is change the graph itself - that is *structural*.
        """
        branch = self._branch_info()
        if branch:
            if not structural:
                return ""
            return json.dumps({
                "status": "not_in_a_branch",
                "error": ("This conversation is a branch of a pipeline. A branch sets "
                          "values on its own stages; it does not add, remove, rewire or "
                          "switch off nodes - the canvas is shared with the other "
                          "branches, and its lead is the one that changes it."),
                "what_to_do": ("Nothing on the canvas was changed. If your stage cannot be "
                               "done on the graph as it is, end your turn with a report "
                               "that says exactly what should change (which nodes, wired "
                               "how) - the lead reads it and makes the change. Values "
                               "(set_canvas_node_params, place_canvas_text) are yours to "
                               "set."),
            })
        try:
            from agenty_core.utils import turn_scope
            from src.utils import canvas_lease
            mine = turn_scope.current().thread_id
            other = canvas_lease.claim(mine)
        except Exception:  # noqa: BLE001 — a broken lease must not stop an edit
            return ""
        if not other:
            return ""
        title = ""
        try:
            from src.utils import conversation_store as _cs
            title = str((_cs.get_thread(other) or {}).get("title") or "")
        except Exception:  # noqa: BLE001
            pass
        return json.dumps({
            "status": "canvas_in_use",
            "error": ("Another conversation" + (f" (\"{title}\")" if title else "")
                      + " is editing the open canvas right now, so this one must not "
                        "change it."),
            "what_to_do": ("Nothing on the canvas was changed. Either build what the user "
                           "asked for as a separate workflow (prepare_workflow), or tell "
                           "them it can be done on the canvas once the other conversation "
                           "finishes. Reading the canvas is fine."),
        })

    @staticmethod
    def _extract_text(user_input: Any) -> str:
        """Extract a plain-text string from a str or multimodal content-block list."""
        if isinstance(user_input, list):
            return "\n".join(block["text"] for block in user_input if "text" in block)
        return str(user_input)

    @staticmethod
    def _scan_media_paths(user_text: str) -> tuple[list[str], list[str]]:
        """Return (image_paths, video_paths) for existing files referenced by
        path in a plain-text message. Tokens may be quoted or unquoted."""
        _IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff", ".tif"}
        _VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
        tokens = re.findall(r'"([^"]+)"|\'([^\']+)\'|(\S+)', user_text)
        flat = [t for group in tokens for t in group if t]
        imgs = [t for t in flat if Path(t).suffix.lower() in _IMAGE_EXTS and os.path.isfile(t)]
        vids = [t for t in flat if Path(t).suffix.lower() in _VIDEO_EXTS and os.path.isfile(t)]
        return imgs, vids

    @staticmethod
    def _annotate_attachments(user_input: Any, user_text: str) -> str:
        """Append an attachment hint to *user_text* so triage knows images are present.

        Triage only receives the plain-text portion of the request, so without
        this hint it would classify image-edit requests as ``needs_image`` even
        when the caller already attached image content blocks or embedded a file
        path directly in their CLI message.
        """
        if not isinstance(user_input, list):
            # CLI / plain-text mode: scan for image/video file paths in the message.
            img_paths, vid_paths = Pipeline._scan_media_paths(user_text)
            parts: list[str] = []
            if img_paths:
                parts.append(f"{len(img_paths)} image{'s' if len(img_paths) > 1 else ''}")
            if vid_paths:
                parts.append(f"{len(vid_paths)} video{'s' if len(vid_paths) > 1 else ''}")
            if parts:
                return user_text + f"\n[Attached: {', '.join(parts)}]"
            return user_text

        img_count = sum(1 for b in user_input if "image" in b)
        vid_count = sum(1 for b in user_input if "video" in b)
        parts = []
        if img_count:
            parts.append(f"{img_count} image{'s' if img_count > 1 else ''}")
        if vid_count:
            parts.append(f"{vid_count} video{'s' if vid_count > 1 else ''}")
        if parts:
            return user_text + f"\n[Attached: {', '.join(parts)}]"
        return user_text


    @staticmethod
    def _sanitize_messages(messages: list[dict]) -> list[dict]:
        """Ensure *messages* don't contain orphaned ``toolResult`` / ``toolUse`` blocks.

        The Anthropic API requires:
        - Every ``tool_result`` content block to have a corresponding ``tool_use``
          block in the immediately preceding assistant message.
        - Every ``tool_use`` block in an assistant message to be followed by a
          user message containing the matching ``tool_result`` blocks.

        This helper trims messages from both ends:
        - **Leading**: removes user messages whose first content block is a
          ``toolResult`` with no preceding ``toolUse``, and assistant messages
          whose ``toolUse`` has no following ``toolResult``.
        - **Trailing**: removes assistant messages that end with unresolved
          ``toolUse`` blocks (i.e. no following user message with ``toolResult``).
          This is the main cause of HTTP 400 errors when a session is interrupted
          mid-tool-call and the same brain agent is reused for the next session.
        """
        # ── Trim leading orphaned toolResult / unresolved toolUse ────────────
        while messages:
            first = messages[0]
            content = first.get("content", [])
            if isinstance(content, list):
                has_tool_result = any(
                    isinstance(b, dict) and "toolResult" in b for b in content
                )
                if has_tool_result:
                    messages = messages[1:]
                    continue

                # An assistant message with toolUse but no following
                # toolResult message is also invalid.
                has_tool_use = any(
                    isinstance(b, dict) and "toolUse" in b for b in content
                )
                if has_tool_use:
                    if len(messages) < 2 or not any(
                        isinstance(b, dict) and "toolResult" in b
                        for b in (messages[1].get("content", []) if isinstance(messages[1].get("content", []), list) else [])
                    ):
                        messages = messages[1:]
                        continue
            break

        # ── Trim trailing unresolved toolUse (causes HTTP 400 on next call) ──
        # If the last message is an assistant message that contains toolUse
        # blocks, Anthropic expects a following user message with toolResult.
        # When the session was interrupted before that result arrived, the next
        # call will be rejected.  Remove such trailing assistant messages so the
        # new user prompt can be appended cleanly.
        while messages:
            last = messages[-1]
            last_content = last.get("content", [])
            if last.get("role") == "assistant" and isinstance(last_content, list):
                has_tool_use = any(
                    isinstance(b, dict) and "toolUse" in b for b in last_content
                )
                if has_tool_use:
                    messages = messages[:-1]
                    continue
            break

        return messages


    # ── Generated-image gallery helpers ──────────────────────────────── #

    @staticmethod
    def _caption_from_brief(raw_json: str | None) -> str:
        """Derive a short human caption from a brainbriefing JSON string.

        Prefers the positive prompt (trimmed), then the task description, then
        the template name.  Returns an empty string when nothing usable is found.
        """
        if not raw_json:
            return ""
        try:
            brief = json.loads(raw_json)
        except Exception:
            return ""
        pos = (brief.get("prompt") or {}).get("positive") or ""
        if pos:
            pos = " ".join(pos.split())
            return pos[:120] + ("…" if len(pos) > 120 else "")
        desc = (brief.get("task") or {}).get("description") or ""
        if desc:
            return desc[:120]
        return (brief.get("template") or {}).get("name") or ""

    def _register_generated_images(self, raw_json: str | None) -> None:
        """Append newly produced media to the thread gallery (dedup by path).

        Called once per completed turn while ``current_output_paths`` still holds
        that turn's outputs. Each entry gets a 1-based index, a caption, and the
        turn number, so the user can later reference it ("image 2", "the last
        one"). Videos count: they are produced by the same runs and referred to
        the same way, and leaving them out meant "the second video" resolved to
        nothing at all.

        The caption prefers what the run was recorded as being FOR — the role
        stated in the hook's prompt, or the directive that produced it — over the
        brainbriefing, because a canvas-hook turn has no briefing and used to
        register every one of its outputs with an empty caption.
        """
        new_paths = [p for p in self._session.current_output_paths
                     if _is_image_file(p) or _is_video_file(p)]
        if not new_paths:
            return
        caption = self._caption_from_brief(raw_json or self._last_brainbriefing_json)
        existing = {gi.path for gi in self._session.generated_images}
        turn = len(self._session.chat_summaries)  # this turn's summary is already appended
        try:
            from src.utils.output_tags import role_for
        except Exception:  # noqa: BLE001
            role_for = None  # noqa: N806
        for p in new_paths:
            if p in existing:
                continue
            self._session.generated_images.append(
                GeneratedImage(
                    index=len(self._session.generated_images) + 1,
                    path=p,
                    caption=(role_for(p) if role_for else "") or caption,
                    turn=turn,
                )
            )
            existing.add(p)

    def _record_hook_products(self, hook_id: str, paths: list) -> dict:
        """Note the files a hook's stage just made, and who is waiting for them.

        Returns ``{"hook", "files", "waiting"}`` for the tool result to carry, or
        ``{}`` when there is nothing worth saying. *waiting* is the hooks that read
        this one — the whole reason to mention the paths at all: they are about to
        be asked for an image, and these files are the only images in the run.

        This is the moment the association exists and nowhere else. The runner is
        holding both halves — which hook it ran for, and exactly which files came
        out — and a few lines later they are one more batch of outputs in a folder.
        """
        hid = str(hook_id or "")
        files = [str(p) for p in (paths or []) if p]
        if not hid or not files:
            return {}
        self._hook_products.setdefault(hid, []).extend(files)
        _led = getattr(self, "_ledger", None)
        if _led is not None and not getattr(self, "_dry_run", False):
            _hook = next((h for h in (self._canvas_hooks or [])
                          if isinstance(h, dict) and str(h.get("hook_node_id")) == hid), {})
            _run = (getattr(self, "_stage_runs", None) or {}).get(hid) or {}
            _led("produced", hid, outputs=files, key=str(_hook.get("_cache_key") or ""),
                 by=str((self._branch_info() or {}).get("name") or ""),
                 new_round=bool(_run.get("new_round", True)),
                 version=int(_run.get("version") or 0))
        try:
            from src.utils.canvas_hooks import product_consumers
            waiting = product_consumers(self._canvas_hooks or [], hid)
        except Exception:  # noqa: BLE001
            waiting = []
        return {"hook": hid, "files": files, "waiting": waiting}

    def _products_note(self, record: dict) -> str:
        """One sentence for the tool result, or "" — what these files are FOR.

        Deliberately said here rather than left to the [CANVAS HOOKS] block: that
        block is built once, before anything has run, so by the time a downstream
        hook is reached its description of this input is a photograph taken before
        the files existed. The tool result is the one place in the turn where the
        paths and the hook that needs them are both current.
        """
        if not record or not record.get("waiting"):
            return ""
        files = record["files"]
        return (
            f" These {len(files)} file(s) are hook {record['hook']}'s product, and "
            f"hook {', '.join(record['waiting'])} read this hook's output: when you "
            "reach it, pass THESE PATHS as the value for any image/video input it "
            "has to connect — a loader is built for them. Do not pass the id of the "
            "node that generated them; that runs the generator again instead of "
            "using what it made."
        )

    def _journal_hook_outputs(self) -> None:
        """Record the files each hook produced this turn, against its cache key.

        The text a hook writes is journalled where it is placed. Media has no such
        moment: files land asynchronously, long after the tool call that asked for
        them, and the only thing that knows which hook they belong to is the role
        declared before the run (``output_tags``, ``hook=<id>``). So the
        association is made here, once, while this turn's outputs are still the
        current ones — after this they are just files in a folder.

        Written whether or not the keep switch is on, for the same reason the text
        is: a result nobody has looked at yet cannot be a decision anyone made.
        """
        if self._dry_run:
            return                      # a stand-in is not a fact
        hooks = [h for h in (self._canvas_hooks or [])
                 if isinstance(h, dict) and h.get("_cache_key")]
        paths = [p for p in (self._session.current_output_paths or []) if p]
        if not hooks or not paths:
            return
        try:
            from src.utils.hook_cache import read, remembering, write as _remember
            from src.utils.output_tags import meta_for
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"[hook-cache] cannot journal outputs ({exc}).")
            return

        by_hook: dict = {}
        for p in paths:
            try:
                hid = str((meta_for(p) or {}).get("hook") or "")
            except Exception:  # noqa: BLE001
                continue
            if hid:
                by_hook.setdefault(hid, []).append(p)
        if not by_hook:
            return

        for h in hooks:
            hid = str(h.get("hook_node_id") or "")
            produced = by_hook.get(hid) or []
            if not produced:
                continue
            key = str(h["_cache_key"])
            # Keep the text half if this hook already journalled one: a
            # make_workflow hook writes a prompt AND produces files, and the two
            # are recorded from different points in the turn.
            existing = read(key) or {}
            try:
                _remember(key, str(existing.get("value") or ""), outputs=produced,
                          kept=remembering(h) or bool(existing.get("kept")),
                          hook=hid, role=self._hook_output_role(h),
                          directive=str(h.get("directive") or "")[:200])
                if self._verbose:
                    print(f"[hook-cache] journalled {len(produced)} file(s) for "
                          f"hook {hid} under {key}.")
            except Exception as exc:  # noqa: BLE001
                if self._verbose:
                    print(f"[hook-cache] could not journal hook {hid}: {exc}")

    def _format_image_gallery(self) -> str:
        """Render the thread's generated-image gallery as a compact prompt block.

        Returns an empty string when no images have been generated yet.  The
        block is injected into agent prompts so the model can resolve a user
        reference ("image 2", "the last one", a description) to the real path.
        """
        shown = self._shown_outputs()
        if not shown:
            return ""
        # Only the newest in full: this block goes with every message, and listing
        # them all grew with each picture - 100 of them, 17k characters, on every
        # turn of one conversation (2026-10-14). The rest are a list_outputs away.
        older = shown[:-_GALLERY_LISTED] if len(shown) > _GALLERY_LISTED else []
        lines = [
            f"  {o['number']}. {o['path']}" + (f"  — {o['caption']}" if o["caption"] else "")
            for o in shown[len(older):]
        ]
        if older:
            lines.insert(0, f"  ({len(older)} older: #{older[0]['number']}–#{older[-1]['number']} — "
                            "call list_outputs for their paths and what they were made for)")
        return (
            "[GENERATED IN THIS THREAD] — the user may reference these by number "
            "(\"image 2\"), recency (\"the last one\"), or description (\"the lighthouse "
            "one\"). The numbers are the ones printed on each picture in the user's chat "
            "panel, oldest→newest (a number may be missing where a file is gone); the "
            "text after the dash is what each one was made FOR, so prefer it over looking "
            "again:\n"
            + "\n".join(lines)
            + "\n[When the user refers to one of these, use the matching path above as "
            "the file to act on — to analyse/describe it call analyze_image(path) (or "
            "analyze_video for a video); to use it as a workflow input upload it via "
            "upload_image(path). These are real files; never claim none is available.]"
        )

    def _shown_outputs(self) -> list:
        """This conversation's images and videos, numbered as the panel shows them.

        The conversation's stored output list is the one numbering there is: the
        panel prints that number on each picture, ``/images`` lists by it, and
        this is what the agent is told. The session's own list (built at the end
        of a turn) only lends its captions, and stands in when there is no stored
        list - a turn run outside the chat host.
        """
        captions = {gi.path: gi.caption for gi in self._session.generated_images}
        rows = []
        try:
            from src.utils import conversation_store as _cs  # noqa: PLC0415
            thread_id = str(getattr(self._session, "session_id", "") or "")
            rows = _cs.get_gallery(thread_id) if thread_id else []
        except Exception:  # noqa: BLE001
            rows = []
        shown = [{"number": int(r["idx"]), "path": r["path"],
                  "caption": (r.get("caption") or captions.get(r["path"], "") or ""),
                  "kind": "video" if _is_video_file(r["path"]) else "image"}
                 for r in rows if os.path.isfile(r["path"])]
        if shown:
            return shown
        return [{"number": gi.index, "path": gi.path, "caption": gi.caption or "",
                 "kind": "video" if _is_video_file(gi.path) else "image"}
                for gi in self._session.generated_images]

    _SHOW_NUMBER = re.compile(r"(?:#|image|video|output|picture|no\.?)?\s*#?\s*(\d{1,5})", re.I)
    _SHOW_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp",
                                  ".tif", ".tiff", ".avif"})
    # Sounds play in the panel too. They are shown unnumbered: the numbers are the
    # conversation's pictures and clips, which other tools take as image inputs.
    _SHOW_AUDIO_EXTS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"})

    def _show_items(self, files) -> tuple[list, list]:
        """What *files* names, as ``[{path, number, caption}]``, and what it could not.

        ``number`` is the one this conversation already knows the file by, or
        None for a file it has not shown yet.
        """
        shown = self._shown_outputs()
        by_number = {int(o["number"]): o for o in shown}
        by_path = {os.path.normcase(os.path.abspath(o["path"])): o for o in shown}
        items, problems, seen = [], [], set()
        for raw in (files if isinstance(files, (list, tuple)) else [files]):
            said = str(raw if raw is not None else "").strip().strip("\"'")
            if not said:
                continue
            path = said
            named = self._SHOW_NUMBER.fullmatch(said)
            if named and not os.path.isfile(said):
                known = by_number.get(int(named.group(1)))
                if known is None:
                    problems.append(f"{said}: this conversation has no output with that number")
                    continue
                path = known["path"]
            if not os.path.isfile(path):
                problems.append(f"{said}: no such file")
                continue
            ext = os.path.splitext(path)[1].lower()
            if (ext not in self._SHOW_IMAGE_EXTS and not _is_video_file(path)
                    and ext not in self._SHOW_AUDIO_EXTS):
                problems.append(f"{said}: not an image, a video or a sound")
                continue
            key = os.path.normcase(os.path.abspath(path))
            if key in seen:
                continue
            seen.add(key)
            known = by_path.get(key)
            items.append({"path": path,
                          "number": int(known["number"]) if known else None,
                          "caption": (known or {}).get("caption") or ""})
        return items, problems

    def _show_again(self, items: list, caption: str = "") -> list:
        """Send *items* to the panel as cards; returns them with their numbers.

        A file new to this conversation is entered in its output list here, so
        the number on the card is one the agent and the user can both use.
        """
        thread = str(getattr(getattr(self, "_session", None), "session_id", "") or "")
        sent = []
        for it in items:
            it = dict(it)
            sound = os.path.splitext(it["path"])[1].lower() in self._SHOW_AUDIO_EXTS
            if it.get("number") is None and thread and not sound:
                try:
                    from src.utils import conversation_store as _cs
                    it["number"] = _cs.add_gallery_image(thread, it["path"],
                                                         caption or it.get("caption") or "")
                except Exception as exc:  # noqa: BLE001 - shown unnumbered, still shown
                    if getattr(self, "_verbose", False):
                        print(f"pipeline: could not number {it['path']} ({exc})")
            sent.append(it)
        if sent:
            from src.utils.canvas_patch import push as _push_patch
            _push_patch({"op": "show_again", "items": sent, "caption": caption})
        return sent

    def _show_unseen(self, files, caption: str = "") -> int:
        """Show the ones of *files* this conversation has not shown yet."""
        try:
            items, _problems = self._show_items(files)
            # Not this turn's own outputs: the host shows and numbers those as
            # they finish, and may simply not have got to them yet.
            session = getattr(self, "_session", None)
            own = {os.path.normcase(os.path.abspath(str(p)))
                   for p in list(getattr(session, "current_output_paths", None) or [])
                   + list(getattr(self, "_chain_output_paths", None) or [])}
            unseen = [it for it in items if it.get("number") is None
                      and os.path.normcase(os.path.abspath(it["path"])) not in own]
            return len(self._show_again(unseen, caption)) if unseen else 0
        except Exception as exc:  # noqa: BLE001 - never cost the stop it rides on
            if getattr(self, "_verbose", False):
                print(f"pipeline: could not show the review's outputs ({exc})")
            return 0

    def _prepend_gallery(self, text: str) -> str:
        """Prefix *text* with the generated-image gallery block when non-empty."""
        gallery = self._format_image_gallery()
        return f"{gallery}\n\n{text}" if gallery else text

    # ── Story-agent helpers (stateless, explicit-continuity) ─────────────── #

    # Hard cap on the previously-produced story text injected into the next turn.
    # A synopsis is tiny; scene descriptions are larger but bounded — this is a
    # safety valve against pathological growth, not an expected truncation point.
    _STORY_CONTEXT_CHAR_CAP = 6000


    def _record_chat_summary(
        self,
        user_text: str,
        triage_result: TriageResult,
        *,
        status: str,
        raw_json: str | None = None,
    ) -> None:
        """Append a ChatSummary to the session after each pipeline invocation."""
        workflow_name = "unknown"
        if raw_json:
            try:
                workflow_name = (
                    json.loads(raw_json).get("template", {}).get("name") or "unknown"
                )
            except Exception:
                pass
        self._session.chat_summaries.append(
            ChatSummary(
                workflow_name=workflow_name,
                output_paths=list(self._session.current_output_paths),
                user_intent=triage_result.intent.value,
                status=status,
            )
        )
        # Register freshly generated images into the thread gallery so the user
        # can browse and reference them in later turns. Only successful turns
        # contribute referenceable outputs.
        if status == "completed":
            self._register_generated_images(raw_json)
            # Same moment, same reason: this turn's outputs are still the current
            # ones, which is the only point at which a produced file can still be
            # matched to the hook that asked for it.
            self._journal_hook_outputs()
        # Auto-persist a memory when a request completed with a known workflow so
        # future sessions can recall template/model preferences.
        if status == "completed" and raw_json:
            self._auto_save_memory(user_text, raw_json)

    # ── Memory helpers ───────────────────────────────────────────────── #

    def _get_memory_context(self, user_text: str) -> str:
        """Return a formatted memory block for *user_text*, or an empty string.

        Searches the local FAISS store for facts relevant to the user\'s
        current request and formats them as a Markdown section that can be
        prepended to any agent prompt.
        """
        try:
            # A relevance floor keeps this always-on inject clean: only genuinely
            # related preferences/lessons surface, so trivial turns add no noise.
            #
            # Two scopes are merged:
            #   • GLOBAL (MEMORY_NAMESPACE): curated learnings + explicit notes —
            #     the shared long-term memory, recalled in every conversation.
            #   • THIS CONVERSATION (session id = thread): the auto request-log of
            #     what the agent did here — recalled only within this thread.
            # Legacy request-log lines that predate per-conversation scoping were
            # written to the global namespace; drop them (prefix "Generated:") so
            # old activity can't bleed across threads either.
            deliberate = [
                m for m in memory_search(user_text, session_id=MEMORY_NAMESPACE,
                                         limit=5, min_score=0.5)
                if not str(m.get("memory", "")).startswith("Generated:")
            ]
            own: list[dict] = []
            sid = getattr(self._session, "session_id", None)
            if sid and sid != MEMORY_NAMESPACE:
                own = memory_search(user_text, session_id=sid, limit=3, min_score=0.5)
            seen: set = set()
            merged: list[dict] = []
            for m in sorted(deliberate + own, key=lambda x: x.get("score", 0), reverse=True):
                mid = m.get("id")
                if mid in seen:
                    continue
                seen.add(mid)
                merged.append(m)
                if len(merged) >= 5:
                    break
            return format_memories(merged)
        except Exception as exc:
            if self._verbose:
                print(f"[memory] context retrieval error: {exc}")
            return ""

    def _get_project_memory_context(self) -> str:
        """Return the per-project memory block, or '' when there is nothing to say.

        Unrelated to *user_text*: this is state, not recall, so it is not searched
        or ranked — everything the project has established is either in force
        (technical settings, in full) or listed by name. The store resolves itself
        from the running ComfyUI's user directory on every call, which is what
        makes a project switch mid-session land without any bookkeeping here.
        """
        try:
            from src.utils.project_memory import render_context
            return render_context()
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"[project-memory] context error: {exc}")
            return ""

    def _apply_hook_cache(self) -> None:
        """Put back what the remembering hooks produced last time, and release the rest.

        Runs once per turn, before the orchestrator sees anything: a hook whose
        keep switch is on and whose inputs are unchanged has its stored result put
        straight back — the written value injected into the graph as if the agent
        had just produced it, the produced files re-delivered as if the run had
        just made them — so no vision call, no generation and no turn of attention
        is spent reproducing something that did not move.

        The result is journalled whether or not the switch was on, which is what
        makes the switch usable in HINDSIGHT: turn it on after a run you liked and
        the value that run produced is found under the key it already wrote.
        Turning it off drops what was kept, which is still the forget gesture.
        """
        hooks = [h for h in (self._canvas_hooks or []) if isinstance(h, dict)]
        if not hooks:
            return
        try:
            from src.utils.canvas_hooks import inject_produced_value
            from src.utils.hook_cache import (bless, fingerprint, forget, kept, prune,
                                              read, recall, remembering)
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"[hook-cache] unavailable ({exc}).")
            return
        for h in hooks:
            try:
                key = fingerprint(h, self._canvas_base_prompt)
            except Exception as exc:  # noqa: BLE001
                if self._verbose:
                    print(f"[hook-cache] could not key hook {h.get('hook_node_id')}: {exc}")
                continue
            h["_cache_key"] = key
            if not remembering(h):
                # Only what was KEPT is released. The journal underneath it is the
                # material a hindsight decision is made from — delete that here and
                # the switch could only ever be set before the fact, which is the
                # thing this is meant to fix.
                if kept(read(key)):
                    forget(key)
                continue
            entry = recall(key)
            if entry is None:
                continue      # nothing stored, or a remembered file has gone: re-run
            value = str(entry.get("value") or "")
            outputs = [str(o.get("path")) for o in (entry.get("outputs") or [])
                       if isinstance(o, dict) and o.get("path")]
            targets = (inject_produced_value(self._canvas_base_prompt, h, value)
                       if value and isinstance(self._canvas_base_prompt, dict) else [])
            # Deliver remembered files through the SAME call a fresh run delivers
            # through, so the panel, the gallery, the input dir and the canvas all
            # see what they would have seen — a replay nothing downstream can tell
            # apart from the real thing.
            for path in outputs:
                self._register_output_path(path)
            bless(key)        # a switch flipped in hindsight makes it durable now
            h["_cached"] = {"value": value, "targets": targets, "outputs": outputs,
                            "when": str(entry.get("when") or "")}
            made = ", ".join(part for part in (
                "the remembered value" if value else "",
                f"{len(outputs)} remembered file(s)" if outputs else "") if part)
            _push_progress(f"♻️ Hook {h.get('hook_node_id')} — reused {made}.")
            if self._verbose:
                print(f"[hook-cache] hook {h.get('hook_node_id')} hit {key} "
                      f"→ {len(targets)} target(s), {len(outputs)} file(s).")
        try:
            prune()
        except Exception:  # noqa: BLE001 — housekeeping must never cost a turn
            pass

    def _hook_output_role(self, hook: dict | None) -> str:
        """What outputs produced for *hook* should be recorded as.

        The user's own words when they stated a role in the hook's prompt; failing
        that the directive itself, trimmed — still better than a filename, and it
        is what the next turn reads off the node.
        """
        if not isinstance(hook, dict):
            return ""
        try:
            from src.utils.canvas_hooks import declared_output_role
            role = declared_output_role(hook)
        except Exception:  # noqa: BLE001
            role = ""
        if role:
            return role
        return " ".join(str(hook.get("directive") or "").split())[:80]

    def _tag_run_outputs(self, hook: dict | None = None, role: str = "") -> None:
        """Declare what the run about to start is for, before its files appear.

        Outputs are emitted the moment they land — by the server's pump, on
        another thread — so there is no later point at which "this batch was the
        shot start frames" is still known. ``declared`` records that the user
        named the role themselves in the hook's prompt, which is what earns an
        ``agentY add tag`` on the node dropped for it: decorating someone's
        canvas is a thing you do when asked, not by default.
        """
        try:
            from src.utils.canvas_hooks import declared_output_role
            from src.utils.output_tags import set_run_role
        except Exception:  # noqa: BLE001
            return
        declared = declared_output_role(hook) if hook else ""
        final = role or declared or self._hook_output_role(hook) \
            or self._caption_from_brief(self._last_brainbriefing_json)
        set_run_role(final,
                     declared=bool(declared or role),
                     hook=str((hook or {}).get("hook_node_id") or ""),
                     stage=_stage_name(hook, declared))

    @staticmethod
    def _variant_label(label: dict, limit: int = 70) -> str:
        """The one value that makes a variant itself — usually the prompt.

        A seed is what makes two variants of the SAME thing different; a prompt is
        what makes them different things. Names the variant after the latter, so
        "reference frame 3" reads as "Ben, grey suit, late 40s" wherever it turns
        up later — the node's title, its sidecar, the anchor line in the next turn.
        """
        best = ""
        for slot, val in (label or {}).items():
            param = str(slot).rsplit(".", 1)[-1].lower()
            if "seed" in param or not isinstance(val, str) or not val.strip():
                continue
            text = " ".join(val.split())
            if any(w in param for w in ("prompt", "text", "description", "caption")):
                return text[:limit]
            best = best or text[:limit]
        return best

    @classmethod
    def _variant_labels(cls, labels: list, limit: int = 70) -> list:
        """One distinguishing label per variant, with the shared opening removed.

        Taking the first seventy characters of each prompt assumes the difference
        is at the front. It usually is — and it was not here: every reference
        prompt in the batch opened with the same style guide, so all seven were
        named "STYLE GUIDE: Monochromatic cool-blue palette, deep navy sh…" and
        the sidecars, the node titles and the filed graphs all agreed with each
        other about nothing.

        So the labels are read in full, the prefix they share is dropped on a word
        boundary, and only then are they cut to length. A batch that shares nothing
        is untouched, and a batch that shares everything (one value swept) keeps
        the prefix rather than reducing to empty strings.
        """
        full = [cls._variant_label(l or {}, limit=10_000) for l in (labels or [])]
        usable = [t for t in full if t]
        # Nothing to tell apart: one variant, or every prompt the same. Stripping
        # what they "share" would eat the whole string and leave a tail fragment.
        if len(usable) < 2 or len(set(usable)) < 2:
            return [t[:limit] for t in full]
        common = os.path.commonprefix(usable)
        if " " in common:
            common = common[:common.rindex(" ") + 1]
        # Worth cutting only if it is a real preamble AND a real name survives it.
        if len(common) >= 16 and all(len(t) - len(common) >= 8 for t in usable):
            full = [t[len(common):].lstrip(" ,.;:-—–") if t else t for t in full]
        return [t[:limit] for t in full]

    def _name_variants(self, paths: list, labels: list, hook: dict | None) -> None:
        """Give every member of a batch its own name, before any of it runs."""
        if not labels:
            return
        try:
            from src.utils.canvas_hooks import declared_output_role
            from src.utils.output_tags import set_workflow_role
        except Exception:  # noqa: BLE001
            return
        declared = declared_output_role(hook) if hook else ""
        names = self._variant_labels(labels)
        for i, path in enumerate(paths):
            what = names[i] if i < len(names) else ""
            if not what:
                continue
            role = f"{declared}: {what}" if declared else what
            set_workflow_role(path, role, hook=str((hook or {}).get("hook_node_id") or ""),
                              variant=i + 1, declared=bool(declared),
                              stage=_stage_name(hook, declared), asset=what)

    @staticmethod
    def _variant_report(paths: list, labels: list, errors: dict | None = None) -> list:
        """Per-variant: what it was made from, and what came out of it.

        The pairing is the point. Without it the agent gets a flat list of files
        and has to assume they came back in the order they went in — which holds
        right up until one member fails, is healed, and is re-queued behind the
        others. A batch of character references that quietly transposes two of
        them produces a video that looks fine and stars the wrong people.
        """
        try:
            from src.utils.output_tags import outputs_of
        except Exception:  # noqa: BLE001
            def outputs_of(_p):  # noqa: ANN001, ANN202
                return []
        out = []
        for i, p in enumerate(paths):
            v = {"variant": i + 1, "workflow": p, "ok": p not in (errors or {})}
            if errors and p in errors:
                v["error"] = errors[p]
            if i < len(labels) and labels[i]:
                v["made_from"] = {k: (" ".join(str(val).split())[:90] if isinstance(val, str)
                                      else val) for k, val in labels[i].items()}
            produced = outputs_of(p)
            if produced:
                v["outputs"] = produced
            out.append(v)
        return out

    def _hook_for_targets(self, node_ids) -> dict | None:
        """The hook whose output feeds any of *node_ids* — who asked for this run."""
        wanted = {str(n) for n in node_ids if n is not None}
        for h in (self._canvas_hooks or []):
            if not isinstance(h, dict):
                continue
            for t in (h.get("targets") or []):
                if isinstance(t, dict) and str(t.get("node_id")) in wanted:
                    return h
        return None

    def _detect_plan_approval(self, user_text: str, project_ctx: str = ""):
        """Who, if anyone, asked to approve the plan before anything runs.

        Three places a standing "show me first" can live, in the order they beat
        each other: the user's own message this turn, the directives on the hook
        nodes they wired, and the project's memory. The user's message can also
        *waive* the rule — "just do it" — because a rule they set is theirs to
        suspend, and the alternative is a user arguing with their own hook node.
        """
        from src.utils.plan_gate import find_approval_request, waived
        if waived(user_text):
            return None
        # A turn nobody typed into has no one to ask: a shot is briefed by its lead
        # (the lead put the plan to the user before starting it), and a lead woken by
        # its shots is re-running or reviewing work the user already asked for. Gating
        # those left every parallel shot stalled behind one approval card.
        if self._turn_origin() in ("lead", "shots"):
            return None
        sources = [("the user's message", user_text)]
        if getattr(self._session, "standing_autonomy", ""):
            # They said "decide yourself": a hook's or the project's standing
            # "ask me first" no longer holds the turn. What they ask for in THIS
            # message still does.
            return find_approval_request(sources)
        for h in (self._canvas_hooks or []):
            if isinstance(h, dict):
                sources.append((f"hook {h.get('hook_node_id')}'s directive",
                                str(h.get("directive") or "")))
        if project_ctx:
            sources.append(("the project's memory", project_ctx))
        return find_approval_request(sources)

    def _plan_gate_refusal(self, announce: bool = True) -> dict | None:
        """The refusal a run tool returns while the plan is still awaiting a yes.

        Open by default: this is only ever closed when :meth:`_detect_plan_approval`
        found someone asking to be asked, and it re-opens for one turn as soon as
        the user has spoken again (see :meth:`_arm_plan_gate`). Pass
        ``announce=False`` to build the payload without saying anything — the hold
        is seeded at the start of every gated turn, whether or not it ever fires.
        """
        req = getattr(self, "_plan_approval", None)
        if req is None or getattr(self, "_plan_gate_open", False):
            return None
        from src.utils.plan_gate import execution_refusal
        if announce:
            self._plan_gate_fired = True
            _push_progress(f"✋ Holding — waiting for the user's go-ahead on the plan "
                           f"({req.source}: \"{req.quote}\").")
        return execution_refusal(req)

    def _restore_review_halt(self):
        """The review halt an earlier turn left standing, or None."""
        raw = getattr(self._session, "review_halt", None)
        if not isinstance(raw, dict) or not raw.get("hook_node_id"):
            return None
        try:
            from src.utils.review_gate import ReviewHalt
            return ReviewHalt(
                hook_node_id=str(raw.get("hook_node_id") or ""),
                collector_key=str(raw.get("collector_key") or ""),
                produced=tuple(str(p) for p in (raw.get("produced") or [])),
                question=str(raw.get("question") or ""),
                remaining=tuple(str(h) for h in (raw.get("remaining") or [])),
                text_hooks=tuple(str(h) for h in (raw.get("text_hooks") or [])),
                collector_before=_before_of(raw),
            )
        except Exception:  # noqa: BLE001
            return None

    def _review_ahead_refusal(self, hook_ids) -> dict | None:
        """Refuse work on hooks that stand behind a review the user has not answered.

        Asked by every tool that works a hook. The stop a review hook asks for
        used to exist only as a paragraph in the prompt, and a run walked past all
        three on a canvas: nothing but the agent's own reading held it.
        """
        ids = [str(i) for i in (hook_ids or []) if str(i or "").strip()]
        hooks = self._canvas_hooks or []
        if not ids or getattr(self, "_dry_run", False):
            return None
        try:
            from src.utils.canvas_hooks import reviews_before, stage_before_review
            from src.utils.review_gate import ahead_refusal
            waits = reviews_before(hooks)
            passed = {str(i) for i in (getattr(self._session, "reviews_passed", None) or [])}
            for hid in ids:
                for rid in waits.get(hid, []):
                    if rid not in passed:
                        behind = [i for i in ids if rid in waits.get(i, [])]
                        _push_progress(f"✋ Review hook {rid} comes first — stopping "
                                       "there before the stages behind it.")
                        return ahead_refusal(behind, rid, stage_before_review(hooks, rid))
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"pipeline: review gate could not be checked ({exc})")
        return None

    def _reopen_reviews_after(self, hook_ids) -> None:
        """Work on *hook_ids* was just redone: the reviews that saw it ask again.

        Only reviews the user had already answered, and never the one a stop is
        standing at - revising the work in front of a standing stop is the review
        itself, and is answered by the continue that follows.
        """
        try:
            from src.utils.canvas_hooks import stage_before_review
            passed = [str(i) for i in (getattr(self._session, "reviews_passed", None) or [])]
            if not passed:
                return
            done = {str(i) for i in (hook_ids or [])}
            standing = str(getattr(getattr(self, "_review_halt", None), "hook_node_id", "") or "")
            keep = [r for r in passed
                    if r == standing and self._review_reply != "continue"
                    or not (done & set(stage_before_review(self._canvas_hooks or [], r)))]
            if len(keep) != len(passed):
                self._session.reviews_passed = keep
                _led = getattr(self, "_ledger", None)
                if _led is not None:
                    _led("reopened", [r for r in passed if r not in keep])
        except Exception:  # noqa: BLE001
            pass

    def _hooks_feeding(self, node_ids) -> list:
        """The hooks whose output is wired into any of *node_ids*."""
        from src.utils.canvas_hooks import _output_targets
        want = {str(n) for n in (node_ids or [])}
        return [str(h.get("hook_node_id")) for h in (self._canvas_hooks or [])
                if isinstance(h, dict) and any(str(t[0]) in want for t in _output_targets(h))]

    def _restore_other_halts(self) -> list:
        """The stops standing beside the first one (parallel branches), or []."""
        out = []
        try:
            from src.utils.review_gate import ReviewHalt
            for raw in (getattr(self._session, "review_halts_more", None) or []):
                if isinstance(raw, dict) and raw.get("hook_node_id"):
                    out.append(ReviewHalt(
                        hook_node_id=str(raw.get("hook_node_id") or ""),
                        collector_key=str(raw.get("collector_key") or ""),
                        produced=tuple(str(p) for p in (raw.get("produced") or [])),
                        question=str(raw.get("question") or ""),
                        remaining=tuple(str(h) for h in (raw.get("remaining") or [])),
                        text_hooks=tuple(str(h) for h in (raw.get("text_hooks") or [])),
                        collector_before=_before_of(raw)))
        except Exception:  # noqa: BLE001
            return []
        return out if self._session.review_halt else []

    def _thread_id_now(self) -> str:
        try:
            from agenty_core.utils import turn_scope
            return str(turn_scope.current().thread_id or "")
        except Exception:  # noqa: BLE001
            return ""

    def _users_words(self) -> str:
        """Everything the USER has said in this turn, and nothing anyone else has.

        The message that opened the turn counts unless the turn was opened by
        branches reporting back - that text is theirs. What the user sends into a
        running turn always counts: answering a review while the lead is still
        talking is the natural moment to do it, and it used to be the one moment
        their approval was thrown away.
        """
        said = []
        if self._turn_origin() != "shots":
            said.append(str(getattr(self, "_review_user_text", "") or ""))
        try:
            from src.utils.interject_hook import spoken
            said += spoken(self._thread_id_now())
        except Exception:  # noqa: BLE001
            pass
        return "\n".join(s for s in said if s.strip())

    def _review_goes_on(self, halt) -> tuple:
        """What leaves a review once it is answered: ``(files, note)``.

        The collector on the canvas is the answer when the user has changed it
        since the halt (``halt.collector_before``): rows removed, reordered, or
        files of their own added - from an earlier round, another stage, an import
        or the viewer's Approve. It is NOT the answer when it is missing, empty,
        or unchanged from what the halt found: a collector left over from an
        earlier run, never updated because the stop was raised while no page was
        there to place it. (A halt recorded without ``collector_before`` falls back
        to asking whether the collector holds any of this round's files.) Reporting that
        as "the approved set" set a list of yesterday's pictures against the
        ones the user had just approved, and left the agent to work out which
        was meant. So there is one list, and a line saying where it came from.
        """
        produced = [str(p) for p in (getattr(halt, "produced", None) or []) if p]
        if halt is None or halt.is_text():
            return [], ""
        held = [str(p) for p in self._review_collector_files(halt) if p]
        names = lambda paths: {Path(p).name for p in paths}  # noqa: E731
        before = getattr(halt, "collector_before", None)
        if held and before is not None:
            # Judged by whether it CHANGED since the halt, not by whose files are
            # in it: the user may add an image from an earlier round, another
            # stage or a manual import (the viewer's "Approve" does exactly that).
            untouched = held == list(before) and held != produced
            if not untouched:
                kept = len([p for p in held if Path(p).name in names(produced)])
                if kept:
                    dropped = max(0, len(produced) - kept)
                    return held, ("the collector as it stands now"
                                  + (f" ({dropped} of this round's output(s) removed by "
                                     "the user)" if dropped else ""))
                return held, ("the collector as it stands now - the user replaced this "
                              "round's outputs with files of their own choosing")
        elif held and (names(held) & names(produced) or not produced):
            dropped = max(0, len(produced) - len([p for p in held if Path(p).name in names(produced)]))
            return held, ("the collector as it stands now"
                          + (f" ({dropped} of this round's output(s) removed by the user)"
                             if dropped else ""))
        if held:
            return produced, ("what the stage produced. The collector on the canvas holds "
                              f"{len(held)} file(s) from an earlier run and was not updated "
                              "for this review, so it is NOT the answer - do not use its "
                              "files. Say in one line that you are going on with this "
                              "round's outputs")
        return produced, ("what the stage produced. No collector for this review is on the "
                          "canvas, so there was nothing for the user to edit: go on with "
                          "this round's outputs and say so in one line")

    def _turn_origin(self) -> str:
        """Who started this turn: "panel", "slack", "lead" (a branch, briefed by
        its lead), "shots" (a lead, woken by its branches) - or "" if unknown."""
        try:
            from agenty_core.utils import turn_scope
            from src.utils import turn_bus as _tb
            turn = _tb.turn(turn_scope.current().request_id)
            return str(getattr(turn, "origin", "") or "")
        except Exception:  # noqa: BLE001
            return ""

    def _branch_info(self) -> dict | None:
        """This conversation as a branch of a pipeline ({name, lead_id}), or None."""
        try:
            from agenty_core.utils import turn_scope
            from src.utils import conversation_store as _cs
            tid = turn_scope.current().thread_id
            return _cs.shot_of(tid) if tid else None
        except Exception:  # noqa: BLE001
            return None

    def _read_review_reply(self, user_text: str) -> str:
        """How this message answers a live halt: "continue", "stop", or "" (neither)."""
        if self._review_halt is None:
            return ""
        try:
            from src.utils.review_gate import read_reply
            return read_reply(user_text)
        except Exception:  # noqa: BLE001
            return ""

    # Widget names that hold prompt text, best first. `text` is CLIPTextEncode and
    # most of its relatives; `prompt` is what the API / partner nodes call it (and
    # assuming `text` there is a mistake this codebase has made before — see
    # PromptNode in the brainbriefing); the rest are the primitive string nodes.
    _PROMPT_SLOTS = ("text", "prompt", "positive_prompt", "string", "value", "text_g")

    def _prompt_slot_of(self, node_id: str) -> str:
        """Which widget on *node_id* holds the prompt — asked, not assumed.

        Falls back to ``text`` only when the node cannot be read at all: a wrong
        guess writes the prompt into a widget nobody reads, and the graph runs
        perfectly well with the old prompt still in place.
        """
        widgets: dict = {}
        for node in (getattr(self, "_canvas_selection", None) or []):
            if str(node.get("id")) == str(node_id):
                widgets = dict(node.get("widgets") or {})
                break
        if not widgets:
            try:
                from src.utils.canvas_view import node_detail
                found = node_detail(getattr(self, "_canvas_graph", None), node_id)
                widgets = dict((found or {}).get("values") or {})
            except Exception:  # noqa: BLE001
                widgets = {}
        for name in self._PROMPT_SLOTS:
            if name in widgets:
                return name
        # Nothing recognisable: the longest string widget is the prompt far more
        # often than not, and it is a better guess than a name that isn't there.
        strings = [(len(str(v)), k) for k, v in widgets.items() if isinstance(v, str)]
        return max(strings)[1] if strings else "text"

    def _announce_prompt_version(self, entry: dict, node_id: str, slot: str, text: str,
                                 *, new: bool, queue: bool) -> bool:
        """Tell the panel a version is on the canvas, and whether to queue it.

        The queue is the panel's: it presses ComfyUI's own Queue on the graph it just
        wrote the text into. agentY does not have that graph — the user's open canvas
        lives in their browser — and the patch bus keeps order, so the widget write
        pushed just before this lands first. Returns whether a queue was asked for.
        """
        from src.utils.canvas_patch import push as _push_patch
        _push_patch({"op": "prompt_version", "v": entry.get("v"), "text": text,
                     "node_id": str(node_id), "input": slot,
                     "from": entry.get("from") or 0, "new": bool(new),
                     "queue": bool(queue)})
        return bool(queue)

    def _note_loop_write(self, node_id: str, params: dict) -> None:
        """A prompt written into the loop's node some other way is still a version.

        The block tells the agent to use ``revise_prompt``; when it reaches for
        ``set_canvas_node_params`` instead, the text still lands in the node, and a
        strip that does not show it is a strip that lies about what is on the canvas.
        """
        if getattr(self, "_loop_writing", False):
            return
        try:
            from src.utils import prompt_loop as _loop
            thread = str(getattr(self._session, "session_id", "") or "")
            if not _loop.active(thread):
                return
            target, slot = _loop.target(thread)
            if not target or str(target) != str(node_id):
                return
            slot = slot or self._prompt_slot_of(node_id)
            text = params.get(slot) if isinstance(params, dict) else None
            if not isinstance(text, str) or not text.strip():
                return
            entry = _loop.add_version(thread, text, node_id=node_id, input_name=slot)
            self._announce_prompt_version(entry, node_id, slot, text, new=True, queue=True)
        except Exception:  # noqa: BLE001 — bookkeeping never breaks the write
            pass

    def _review_collector(self, halt=None) -> dict | None:
        """The halted chain's ballot: the collector wired into the review hook.

        *halt* names which stop, when several stand at once; the first otherwise.

        Resolved through the hook's ANCHORS rather than through an id remembered
        at halt time, because there is no id to remember — the node is created in
        the browser and litegraph assigns its id there. The frontend re-reports
        every hook's anchors each turn, which is the same channel a QA hook's
        reference images arrive on, so this is data the server already has.

        Returns ``{"node_id", "files"}``, or None when nothing is wired.
        """
        halt = halt if halt is not None else getattr(self, "_review_halt", None)
        if halt is None:
            return None
        from src.utils.canvas_hooks import review_collector
        hook = next((h for h in (self._canvas_hooks or [])
                     if isinstance(h, dict)
                     and str(h.get("hook_node_id")) == str(halt.hook_node_id)), None)
        found = review_collector(hook)
        if found and found.get("files"):
            return found
        # Wired but empty, or the anchors did not come through this turn: fall back
        # to the captured graph, which still carries the node's widget values.
        nid = str((found or {}).get("node_id") or "")
        if nid and isinstance(self._canvas_base_prompt, dict):
            entry = self._canvas_base_prompt.get(nid) or {}
            raw = str((entry.get("inputs") or {}).get("files") or "")
            files = [ln.strip().strip('"') for ln in raw.splitlines() if ln.strip()]
            if files:
                return {"node_id": nid, "files": files}
        return found

    def release_stale_locks(self) -> int:
        """Release every agent invocation lock still held, and empty the researcher
        lease — for the start of a turn when NO turn is in flight, so nothing
        can be using them. Returns how many locks were released.

        What a turn abandoned mid-stream leaves behind (see _reap_dead_slots and
        agentY_server._close_loop) used to stay until the host was restarted.
        """
        agents = []
        for v in list(self.__dict__.values()):
            if hasattr(v, "_invocation_lock"):
                agents.append(v)
            elif isinstance(v, list):
                for item in v:
                    a = item[-1] if isinstance(item, tuple) else item
                    if hasattr(a, "_invocation_lock"):
                        agents.append(a)
        n = sum(release_stale_invocation_lock(a, "start of a turn, none in flight") for a in agents)
        busy = self.__dict__.get("_researchers_busy")
        if busy:
            print(f"pipeline: emptied {len(busy)} researcher slot(s) held with no turn in flight.")
            busy.clear()
        return n

    def _canvas_note_patch(self, patch: dict) -> None:
        """Apply an edit this turn pushed to the turn's own copy of the canvas.

        The canvas graph is captured when the turn starts, and the panel applies
        each patch to the live graph — so without this, ``get_canvas_node`` read
        the start-of-turn snapshot and the agent saw its own write as reverted.
        It then retried, and concluded (and remembered) that edits don't stick.
        """
        try:
            if patch.get("op") == "delete_nodes":
                _what = "deleted node(s) " + ", ".join(str(n) for n in patch.get("node_ids") or [])
            else:
                _what = (f"node {patch.get('node_id')}: "
                         + ", ".join(f"{k}={v!r}"[:80] for k, v in (patch.get("params") or {}).items()))
            self._canvas_edits = (getattr(self, "_canvas_edits", None) or []) + [_what]
        except Exception:  # noqa: BLE001
            pass
        try:
            from src.utils.canvas_edit import apply_patch
            if isinstance(getattr(self, "_canvas_graph", None), dict):
                apply_patch(self._canvas_graph, patch)
            if patch.get("op") is None and isinstance(patch.get("params"), dict):
                for n in (getattr(self, "_canvas_selection", None) or []):
                    if str(n.get("id")) == str(patch.get("node_id")) and isinstance(n.get("widgets"), dict):
                        n["widgets"].update(patch["params"])
        except Exception:  # noqa: BLE001 — bookkeeping must never fail an edit
            pass

    def _canvas_rebuild_refusal(self) -> dict | None:
        """Stop prepare_workflow once, when this turn already edited the canvas.

        Asked to correct a workflow that was on the canvas, the orchestrator set
        the value there — the right fix, two calls — and then called
        prepare_workflow "to build it again". That builds a new graph from the
        template: it does not start from the canvas, so the edit was not in it
        (a 120 s duration corrected to 30 s came back as 120 s, three attempts
        running), and it cost a research pass each time.

        Said once per turn: a second call goes through, for the turn that really
        wants a canvas edit *and* a new workflow. Hook and prompt-loop turns write
        to canvas nodes as part of running them, so they are left alone.
        """
        edits = getattr(self, "_canvas_edits", None) or []
        if not edits or getattr(self, "_canvas_rebuild_warned", False):
            return None
        if getattr(self, "_canvas_hooks", None) or getattr(self, "_autoloop", None):
            return None
        self._canvas_rebuild_warned = True
        return {
            "status": "canvas_already_edited",
            "canvas_edits": edits[:20],
            "message": (
                "Nothing was built. You already changed the graph on the user's canvas this "
                "turn, and those changes are live. prepare_workflow builds a NEW graph from a "
                "template — it does not start from the canvas and would not contain them. If "
                "the canvas edits are what was asked for (a fix or a change to that graph), "
                "you are done: say what you changed. Call prepare_workflow again only if the "
                "user ALSO asked for a different, new workflow."),
        }

    def _canvas_edit_first_refusal(self, request: str = "") -> dict | None:
        """Stop prepare_workflow once, when a graph is open and untouched.

        Asked to CHANGE the graph on the canvas ("add canny ControlNet guidance to
        this workflow"), two of three local orchestrators measured on 2026-10-12
        built a new workflow instead: a research pass, a template for another
        model family, an attempt to download its weights, and - when it got that
        far - a second graph inserted beside the first. The hosted model edited
        in place, every time, in one call.

        So in a conversation that works in the open graph, with a graph there and
        nothing changed yet, the first prepare_workflow of a turn is answered with
        the question it skipped. Said once per turn: a second call goes through,
        for the request that really is for a new workflow next to what is open.
        Hook and prompt-loop turns build as part of running, and are left alone;
        ``edit_open_graph_first = false`` turns it off.
        """
        if getattr(self, "_canvas_edit_first_said", False) or getattr(self, "_canvas_edits", None):
            return None
        if getattr(self, "_canvas_hooks", None) or getattr(self, "_autoloop", None):
            return None
        graph = getattr(self, "_canvas_graph", None)
        if not isinstance(graph, dict) or len(graph) < 2:
            return None
        try:
            from src.utils.settings import load_settings
            if not load_settings().get("edit_open_graph_first", True) or not self._open_graph_mode():
                return None
        except Exception:  # noqa: BLE001
            return None
        # With a local decision model at hand (src/utils/decision_models.py), the
        # question is put to it instead of being asked of every first build: sure
        # that a new workflow is meant, the build goes ahead with no detour. No
        # model, no answer, or not sure: the one-time question below, as before.
        try:
            from src.utils import decision_models as _dm
            _cfg = _dm.settings()
            _p = _dm.change_probability(request, graph, _cfg)
            if _p is not None and _p <= float(_cfg["router_build_below"]):
                if self._verbose:
                    print(f"pipeline: a new workflow beside the open graph (decision model: {_p:.2f} that it is a change).")
                return None
        except Exception:  # noqa: BLE001
            pass
        self._canvas_edit_first_said = True
        return {
            "status": "graph_is_open",
            "open_graph_nodes": len(graph),
            "message": (
                "Nothing was built. A graph is open on the user's canvas and you have not "
                "changed it this turn. prepare_workflow builds a NEW workflow from a template; "
                "it does not start from what is open. If the request is to change, extend or "
                "fix the open graph - add a ControlNet, an upscale, a pass, swap a node, set "
                "values - do that there: edit_canvas_graph, set_canvas_node_params, "
                "delete_canvas_nodes (get_node_schema tells you a node's inputs). Call "
                "prepare_workflow again only if the user asked for a different, separate "
                "workflow in addition to what is open."),
        }

    def _canvas_full_graph(self) -> bool:
        """Whether this turn shows and edits the whole canvas, or only the selection.

        Resolved once per call site rather than cached, so flipping the setting
        takes effect on the next turn without a restart.
        """
        # A conversation working in the open graph has to see and change what it
        # put there in earlier turns, none of which the user will have selected.
        if self._open_graph_mode():
            return True
        try:
            from src.utils.canvas_view import full_graph_visible
            return full_graph_visible()
        except Exception:  # noqa: BLE001 — never let settings break a turn
            return False

    def _canvas_version_of(self, workflow_path: str) -> tuple:
        """``(path to run, came_from_canvas)`` for *workflow_path*.

        A workflow that was inserted into the user's open graph is written out
        again from the canvas as it is in this turn - the nodes it became, plus
        whatever now feeds them - and that file is what runs. Anything else, a
        turn without a canvas, or a workflow whose nodes are all gone from the
        graph that would run (deleted, bypassed, muted) is returned unchanged.
        """
        try:
            key = str(Path(workflow_path).resolve())
            ids = (getattr(self._session, "inserted_workflows", None) or {}).get(key)
            graph = getattr(self, "_canvas_graph", None)
            if not ids or not isinstance(graph, dict) or not graph:
                return workflow_path, False
            from src.utils import canvas_edit as _ce
            now = _ce.subgraph(graph, ids)
            if not now:
                return workflow_path, False
            src = Path(workflow_path)
            out = src.with_name(src.stem + "_canvas.json")
            out.write_text(json.dumps(now, indent=2), encoding="utf-8")
            # Still the same workflow as far as the canvas is concerned: it is
            # already there, so running it must not open it in a tab.
            try:
                from agenty_core.utils import turn_scope as _ts
                _ts.current().slot("canvas.inserted_workflows", set).add(str(out.resolve()))
            except Exception:  # noqa: BLE001
                pass
            return str(out), True
        except Exception as exc:  # noqa: BLE001 - never worse than running the file
            if getattr(self, "_verbose", False):
                print(f"pipeline: could not take {workflow_path} from the canvas: {exc}")
            return workflow_path, False

    def _apply_chosen_savers(self, result: dict) -> None:
        """Put the save nodes chosen in Settings into a freshly built workflow,
        and tell the caller what can be set on them (``save_nodes``).

        Done at build time so the workflow the agent sees is the one that runs:
        values it then sets on the save node stay, because the executor's own
        swap finds the chosen node already there and leaves it alone.
        """
        try:
            path = str((result or {}).get("workflow_path") or "")
            if not path or not Path(path).exists():
                return
            from src.utils import media_nodes as _mn
            graph = json.loads(Path(path).read_text(encoding="utf-8"))
            if _mn.apply_savers(graph):
                Path(path).write_text(json.dumps(graph, indent=2), encoding="utf-8")
            savers = _mn.describe_savers(graph)
            if savers:
                result["save_nodes"] = savers
                result["save_note"] = (
                    "The save node chosen in Settings is in this workflow. Its values above are "
                    "how the result will be saved. When the request says how to save it (an "
                    "image sequence, a format, a frame rate, a start frame), set that on the "
                    "save node before running: set_canvas_node_params(node_id, {...}, "
                    "workflow_path=<this workflow>). Otherwise leave it as it is.")
        except Exception as exc:  # noqa: BLE001 - a preference must never cost a build
            if self._verbose:
                print(f"pipeline: could not apply the chosen save nodes ({exc})")

    @staticmethod
    def _built_workflow(workflow_path: str) -> tuple:
        """``(graph, error)`` for a built workflow file in API format."""
        try:
            path = Path(str(workflow_path).strip())
            graph = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, f"cannot read {workflow_path}: {exc}"
        if not isinstance(graph, dict) or "nodes" in graph:
            return None, "that file is not a built workflow (API format)."
        return graph, ""

    def _set_built_node_params(self, workflow_path: str, node_id: str, params: dict) -> str:
        """set_canvas_node_params for a node of a built workflow file."""
        graph, err = self._built_workflow(workflow_path)
        if graph is None:
            return json.dumps({"error": err})
        node = graph.get(str(node_id))
        if not isinstance(node, dict):
            return json.dumps({"error": f"that workflow has no node '{node_id}'.",
                               "node_ids": sorted(graph)[:60]})
        if not isinstance(params, dict) or not params:
            return json.dumps({"error": "params must be a non-empty mapping of widget -> value."})
        inputs = node.setdefault("inputs", {})
        wired = [k for k in params if isinstance(inputs.get(k), list)]
        if wired:
            return json.dumps({"status": "rejected", "errors": [
                f"{k} is wired from another node and cannot be set as a value" for k in wired]})
        from src.utils import canvas_edit as _ce
        schema = _CanvasSchemas().get(node.get("class_type"))
        unknown = []
        if schema:
            declared = {**((schema.get("input") or {}).get("required") or {}),
                        **((schema.get("input") or {}).get("optional") or {})}
            # Dotted names too: a dynamic combo's selected option brings its own
            # (model.prompt), and so do the autogrow groups inside it.
            in_force = {**inputs, **params}
            unknown = [k for k in params if k not in inputs
                       and _ce._input_spec(declared, k, in_force) is None]
            if unknown:
                return json.dumps({"status": "rejected", "errors": [
                    _ce._unknown_input_error("", str(node.get("class_type")), k, declared, in_force).lstrip(": ")
                    for k in unknown],
                    "inputs": _ce._valid_names(declared, in_force)})
            widgets = {k: v for k, v in inputs.items() if not isinstance(v, list)}
            params, wrong = _ce.coerce_params(schema, params, widgets)
            if wrong:
                return json.dumps({"status": "rejected", "node_id": str(node_id), "errors": wrong,
                                   "note": "Nothing was changed. Use one of the options."})
        inputs.update(params)
        Path(str(workflow_path).strip()).write_text(json.dumps(graph, indent=2), encoding="utf-8")
        on_canvas = bool(self._session.inserted_workflows.get(str(Path(str(workflow_path).strip()).resolve())))
        out = {"status": "applied", "node_id": str(node_id), "node": node.get("class_type"),
               "changed": params, "in": "the workflow file"}
        if on_canvas:
            out["warning"] = ("This workflow is already on the canvas, and run_workflow_now runs the "
                              "canvas nodes: set the same values there too (without workflow_path).")
        return json.dumps(out)

    def _hooks_into_canvas(self) -> bool:
        """Setting ``hooks_into_canvas``: a hook run's workflows go into the open graph."""
        try:
            from src.agent import _load_settings  # noqa: PLC0415
            return bool((_load_settings() or {}).get("hooks_into_canvas", True))
        except Exception:  # noqa: BLE001
            return True

    @staticmethod
    def _subgraph_min_nodes() -> int:
        """Setting ``hook_subgraph_min_nodes``: from this many nodes an inserted
        workflow is folded into one subgraph node (0 = never)."""
        try:
            from src.agent import _load_settings  # noqa: PLC0415
            return max(0, int((_load_settings() or {}).get("hook_subgraph_min_nodes", 12) or 0))
        except Exception:  # noqa: BLE001
            return 12

    def _open_graph_mode(self) -> bool:
        """Whether this conversation works in the user's open graph (see
        ``AgentSession.open_graph_mode``)."""
        chosen = getattr(getattr(self, "_session", None), "open_graph_mode", None)
        if chosen is not None:
            return bool(chosen)
        # Not decided in this conversation: the setting says how one starts.
        try:
            from src.agent import _load_settings  # noqa: PLC0415
            return bool((_load_settings() or {}).get("work_in_open_graph", False))
        except Exception:  # noqa: BLE001
            return False

    def _output_roles(self, paths) -> dict:
        """``{path: role}`` for files that recorded what they are.

        Read from the ``.agenty.json`` sidecar each generated file carries, so the
        halt block can say *"@image2 = ref_00044_.png — APE"* rather than leaving
        the agent to infer which character moved up a slot from a filename. Best
        effort: a file with no sidecar (one the user dropped in themselves) simply
        has no role, which reads as honestly unknown.
        """
        try:
            from src.utils.output_tags import role_of_file
        except Exception:  # noqa: BLE001
            return {}
        out: dict = {}
        for p in (paths or []):
            try:
                role = role_of_file(p)
            except Exception:  # noqa: BLE001
                role = ""
            if role:
                out[p] = role
        return out

    def _review_collector_files(self, halt=None) -> list:
        """What the halted collector holds **right now**, off the live canvas.

        This is the answer to "which ones proceed?", and it is deliberately read
        here rather than remembered from the halt: the user edits that node while
        the chain is stopped — that is what the stop is for — so anything captured
        earlier is a list that has probably already been overtaken. An empty list
        means the node is gone or was emptied, which the caller reports rather
        than papering over with the list from the halt.
        """
        return list((self._review_collector(halt) or {}).get("files") or [])

    def _record_review_preference(self, request: str = "") -> None:
        """A review the user has just answered, written down as a label.

        What they left in the collector they chose; what they deleted from it they
        rejected. That is a preference between two real outputs of the same run,
        produced as a side effect of a decision they were making anyway — see
        :mod:`src.utils.preference_log`, which is where the weights in
        :mod:`src.utils.fitness` are eventually meant to come from.

        Best-effort and silent. A review is the user's decision and a logging
        failure has no business affecting it, so nothing here can raise and
        nothing here reads back into the turn.
        """
        halt = getattr(self, "_review_halt", None)
        if halt is None or self._review_reply != "continue":
            return                      # "stop" rejects everything: no pair in it
        try:
            produced = [str(p) for p in (halt.produced or []) if p]
            kept = [str(p) for p in self._review_collector_files() if p]
            if not produced or not kept:
                return
            # Matched on the filename as well as the path: the collector's rows
            # are whatever the user left there, and a file they re-pointed at a
            # copy of itself is still the same choice.
            keep_keys = {Path(p).name for p in kept} | {str(Path(p)) for p in kept}
            dropped = [p for p in produced
                       if Path(p).name not in keep_keys and str(Path(p)) not in keep_keys]
            if not dropped:
                return                  # they kept everything: not a preference
            from src.utils.preference_log import record_review
            n = record_review(kept, dropped, hook_node_id=halt.hook_node_id,
                              question=halt.question, request=request)
            if n and self._verbose:
                print(f"pipeline: review at hook {halt.hook_node_id} logged "
                      f"{n} preference pair(s) ({len(kept)} kept, {len(dropped)} dropped)")
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"pipeline: could not log the review preference ({exc})")

    def _review_gate_refusal(self, announce: bool = True,
                             inline: bool = False) -> dict | None:
        """The refusal a run tool returns while a review halt is still unanswered.

        What the halt shuts is the chain ADVANCING: the stages after the review
        hook are the expensive ones, and the whole reason it exists is that the
        user chooses first.

        What it must NOT shut is the user changing their mind about what is in
        the collector. "Regenerate the third one, warmer", "make that line
        shorter", "re-cut the clip" — that is the review, not an escape from it,
        and refusing it left the stop as a dead end where the only moves were
        continue with what you have or throw the run away.

        So the line is *when*, not *what*: `inline` work runs now, in this turn,
        with its result going back into the collector where the user can see it.
        Queued work is the chain advancing, and that still waits for a continue.
        """
        halt = getattr(self, "_review_halt", None)
        if halt is None or self._review_reply == "continue":
            return None
        if inline:
            return None
        from src.utils.review_gate import execution_refusal
        if announce:
            _push_progress(f"✋ Stopped at review hook {halt.hook_node_id} — "
                           "waiting for continue or stop.")
        return execution_refusal(halt)

    def _arm_review(self, halt) -> None:
        """A stop raised this turn. The first is the primary; the rest stand beside it.

        Raising one for a hook that already has one replaces it - a branch that
        was sent back and reports again is the same stop with new outputs.
        """
        hid = str(halt.hook_node_id)
        _led = getattr(self, "_ledger", None)
        if _led is not None and not getattr(self, "_dry_run", False):
            _led("waiting", hid, self._ledger_stages_of(hid),
                 list(getattr(halt, "produced", None) or []))
        if self._review_armed is None or str(self._review_armed.hook_node_id) == hid:
            self._review_armed = halt
            return
        self._review_armed_more = [h for h in self._review_armed_more
                                   if str(h.hook_node_id) != hid] + [halt]

    def _standing_review_ids(self) -> list:
        """Review hooks a stop is standing at right now, lifted ones left out."""
        if self._review_reply_initial in ("continue", "stop"):
            return []
        ids = []
        if self._review_halt is not None:
            ids.append(str(self._review_halt.hook_node_id))
        ids += [str(h.hook_node_id) for h in getattr(self, "_review_others", [])]
        return [i for i in ids if i not in self._review_released]

    @staticmethod
    def _halt_record(h) -> dict:
        return {"hook_node_id": h.hook_node_id, "collector_key": h.collector_key,
                "produced": list(h.produced), "question": h.question,
                "remaining": list(h.remaining), "text_hooks": list(h.text_hooks),
                "collector_before": (None if h.collector_before is None
                                    else list(h.collector_before))}

    def _arm_review_halt(self) -> None:
        """At the end of a turn, decide which stops the next one begins with.

        A stop raised this turn stands. One the user answered - a plain continue
        or stop answers them all, release_review answers one - is spent. One they
        neither continued nor stopped is put back untouched: they asked something
        else in the middle of a review, which is ordinary, and losing the stop
        because of it would run the stage they never approved.
        """
        try:
            standing: dict = {}
            released = getattr(self, "_review_released", set())
            # The first stop: answered by any reply to it (release_review sets one).
            if self._review_halt is not None and not self._review_reply \
                    and str(self._review_halt.hook_node_id) not in released:
                standing[str(self._review_halt.hook_node_id)] = self._review_halt
            # The others: answered together by a plain continue or stop in the
            # user's own message, or one at a time by release_review.
            if getattr(self, "_review_reply_initial", "") not in ("continue", "stop"):
                for h in getattr(self, "_review_others", []):
                    if str(h.hook_node_id) not in released:
                        standing[str(h.hook_node_id)] = h
            raised = ([self._review_armed] if self._review_armed is not None else []) \
                + list(getattr(self, "_review_armed_more", []))
            for h in raised:
                standing[str(h.hook_node_id)] = h
            records = [self._halt_record(h) for h in standing.values()]
            self._session.review_halt = records[0] if records else None
            self._session.review_halts_more = records[1:]
        except Exception:  # noqa: BLE001
            pass

    def _arm_plan_gate(self) -> None:
        """At the end of a turn, decide whether the next one may execute.

        Only a gate that actually *stopped* something arms the next turn: work was
        wanted, the user was handed the plan instead, and their answer — in
        whatever words — is what releases it. A gated turn that never tried to run
        anything (a question, a chat about the graph) has put no plan to anyone and
        leaves the gate shut. Neither does a turn that ran with the gate open: the
        next request is new work, and the standing "ask me first" covers it too.

        The clean path doesn't need this at all — a reply that is just "yes" or
        "go ahead" reads as the approval it is (:func:`plan_gate.waived`). This is
        the backstop for the ones that don't, so an unusual "sounds perfect, ship
        it" can never leave the user re-approving the same plan forever.
        """
        try:
            from src.utils.workflow_signal import hold_fired, set_execution_hold
            fired = bool(getattr(self, "_plan_gate_fired", False)) or hold_fired()
            set_execution_hold(None)
            if fired and getattr(self, "_plan_approval", None) is not None \
                    and not getattr(self, "_plan_gate_open", False):
                self._session.plan_awaiting_reply = True
        except Exception:  # noqa: BLE001
            pass

    def _auto_save_memory(self, user_text: str, raw_json: str) -> None:
        """Append one trimmed, verbatim request-log line to long-term memory.

        Records *which template + resolution* a completed run used, with a short
        intent snippet, so the agent can recall what it did earlier in THIS
        conversation. Deliberately compact — the full prompt is NOT stored (it was
        the noisiest part of the old telemetry). Written under the current
        conversation's session id (NOT the global namespace) and tagged
        ``source=request_log`` so it is recalled only within this conversation and
        never bleeds into other threads — unlike curated learnings and explicit
        notes, which are the shared long-term memory. Best-effort.
        """
        try:
            data = json.loads(raw_json)
            task_desc = data.get("task", {}).get("description", "")
            template_name = data.get("template", {}).get("name") or ""
            width = data.get("resolution_width")
            height = data.get("resolution_height")

            parts: list[str] = []
            if template_name:
                parts.append(f"template '{template_name}'")
            if width and height:
                parts.append(f"{width}x{height}")
            if task_desc:
                short = task_desc[:80].rstrip()
                if len(task_desc) > 80:
                    short += "…"
                parts.append(short)

            if not parts:
                return

            memory_text = "Generated: " + ", ".join(parts) + "."
            # Per-conversation: scope to this thread's session id so it doesn't
            # bleed into other conversations. Falls back to the global namespace
            # only for the CLI (no thread), where there's a single session anyway.
            _sid = getattr(self._session, "session_id", None) or MEMORY_NAMESPACE
            memory_add(memory_text, session_id=_sid, metadata={"source": "request_log"})
            if self._verbose:
                print(f"[memory] Saved: {memory_text[:100]}")
        except Exception as exc:
            if self._verbose:
                print(f"[memory] auto-save error: {exc}")

    # Up to N correction rounds after the first attempt. Set high enough to absorb
    # local reasoning models (qwen3.6) that spiral to the output cap on a large
    # fraction of briefing attempts: at ~40% stochastic runaway, 4 retries leaves
    # ~1% residual failure (reliably-runaway recipes still need a prompt/model fix).
    _MAX_RESEARCHER_RETRIES = 4
    # Wall-clock cap per researcher attempt. Local models can loop on tool calls
    # indefinitely (no exception, no output) and would otherwise hang until the
    # whole-recipe timeout; bounding each attempt converts a hang into a retry.
    _RESEARCHER_ATTEMPT_TIMEOUT = 150.0
    # How many times to reject a content-free 'blocked' briefing before accepting
    # it (avoids exhausting all retries into a fail when a model is truly missing).
    _MAX_EMPTY_BLOCKER_RETRIES = 2
    # How many times to reject a hallucinated (non-catalog) template name before
    # falling back to build_new. Common after a history-clear + constrain fallback.
    _MAX_BAD_TEMPLATE_RETRIES = 2
    # Wall-clock cap for one fix_workflow_assembly repair turn.
    _FIX_ASSEMBLY_TIMEOUT = 120.0
    # Wall-clock cap for one generate_new_workflow (build-from-scratch) turn.
    _GENERATE_WORKFLOW_TIMEOUT = 240.0
    # Auto self-correction rounds when the brain ends without calling
    # signal_workflow_ready (common with local models that stop early).
    _MAX_BRAIN_AUTORETRIES = 2

    def _build_researcher_prompt(self, user_input) -> tuple[str, str]:
        """Build the Researcher's first-attempt prompt and the extracted user text.

        Injects all the context the Researcher needs: long-term memory, image
        paths uploaded earlier in the thread, the prior-round conversation
        summary, and any Info-agent output from the previous turn.

        Returns ``(prompt_text, user_text)``.
        """
        if isinstance(user_input, list):
            user_text = "\n".join(b["text"] for b in user_input if "text" in b)
        else:
            user_text = str(user_input)

        prompt = textwrap.dedent(f"""
            User request:
            {user_text}

            Pick the template and write the prompt; output the decision JSON.
        """).strip()

        # Prepend relevant long-term memories (past style/template preferences).
        memory_ctx = self._get_memory_context(user_text)
        if memory_ctx:
            prompt = memory_ctx + "\n\n" + prompt

        # Surface images uploaded earlier in the thread when the current message
        # carries no attachments (e.g. "now make a video from it").
        current_has_images = isinstance(user_input, list) and any("image" in b for b in user_input)
        if not current_has_images and self._session.last_user_input_images:
            _paths_hint = "\n".join(
                f"  - {p}  [image uploaded earlier in this thread, use as input]"
                for p in self._session.last_user_input_images
            )
            prompt += f"\n\nInput image(s) from earlier in this thread:\n{_paths_hint}"

        # Surface the gallery of images generated earlier in this thread so the
        # Researcher can resolve references like "image 2" / "the last image".
        _gallery = self._format_image_gallery()
        if _gallery:
            prompt += f"\n\n{_gallery}"

        # Bridge chained sessions: inject the prior-round summary so the
        # Researcher can resolve OUTPUT_PATHS (prior generated files) as inputs.
        if self._last_prior_summary:
            prompt += (
                f"\n\n[CONVERSATION SUMMARY FROM PRIOR ROUND]\n\n"
                f"{self._last_prior_summary}\n\n"
                f"[END OF SUMMARY — if this request refers to previously generated outputs, "
                f"upload the file(s) from OUTPUT_PATHS via upload_image() and use the "
                f"returned filename as the workflow input.]"
            )

        # Reuse Info-agent output from the previous turn (e.g. a crafted prompt).
        if self._session.last_agent == "info" and self._session.last_info_response:
            _trimmed = self._session.last_info_response[:2000]  # hard cap — keeps tokens low
            prompt += (
                f"\n\nThe Info agent produced the following output in the previous turn "
                f"(use any prompt text or details from it):\n{_trimmed}"
            )
            self._session.last_info_response = None  # consume once

        # Inject the template list (hybrid: bare names + a short note for cryptic
        # ones) as the FRONT (stable) prefix so the Researcher picks an EXACT real
        # name without a tool call and cannot hallucinate one. Front placement keeps
        # it a cacheable prefix (the variable memory/request follow it).
        # Staged/earlier images are part of the scope key: "now make a video from
        # it" names no input, but an image on hand still rules the media guess.
        _staged = "image" if (current_has_images or self._session.last_user_input_images) else ""
        catalog_block = self._format_template_catalog(user_text, _staged)
        if catalog_block:
            prompt = catalog_block + "\n\n" + prompt

        return prompt, user_text

    @staticmethod
    def _flatten_researcher_context(messages: list) -> str:
        """Flatten a Strands message list (user request, assistant text, tool calls
        and tool results) into a compact text transcript for the constrained call."""
        parts: list[str] = []
        for m in list(messages)[-40:]:
            if not isinstance(m, dict):
                continue
            role = m.get("role", "")
            for block in (m.get("content") or []):
                if not isinstance(block, dict):
                    continue
                if "text" in block and block["text"]:
                    parts.append(f"{role}: {block['text'][:1200]}")
                elif "toolUse" in block:
                    tu = block["toolUse"] or {}
                    parts.append(f"{role} called {tu.get('name')}"
                                 f"({json.dumps(tu.get('input', {}))[:200]})")
                elif "toolResult" in block:
                    for c in ((block["toolResult"] or {}).get("content") or []):
                        if isinstance(c, dict):
                            if "text" in c:
                                parts.append(f"tool result: {c['text'][:800]}")
                            elif "json" in c:
                                parts.append(f"tool result: {json.dumps(c['json'])[:800]}")
        return "\n".join(parts)[:14000]

    @staticmethod
    def _openai_compat_endpoint(provider: str) -> tuple[str, str] | None:
        """Resolve ``(base_url, api_key)`` for an OpenAI-compatible provider token,
        mirroring ``agent._make_agent``. Returns ``None`` for backends that are not
        OpenAI-compatible (e.g. ``ollama``, ``anthropic``)."""
        llm = (_settings().get("llm") or {})
        p = provider.strip().lower()
        if p in {"dashscope", "modelstudio", "qwen", "alibaba"}:
            base_url = os.environ.get("DASHSCOPE_BASE_URL") or str(
                (llm.get("dashscope") or {}).get(
                    "base_url", _DASHSCOPE_DEFAULT_URL))
            api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("ALIBABA_API_KEY") or ""
            return base_url, api_key
        if p in {"openai", "gpt"}:
            base_url = os.environ.get("OPENAI_BASE_URL") or str(
                (llm.get("openai") or {}).get("base_url", "https://api.openai.com/v1"))
            return base_url, (os.environ.get("OPENAI_API_KEY") or "")
        if p in {"google", "gemini"}:
            base_url = os.environ.get("GEMINI_BASE_URL") or str(
                (llm.get("google") or {}).get(
                    "base_url", "https://generativelanguage.googleapis.com/v1beta/openai/"))
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
            return base_url, api_key
        return None

    def _constrain_briefing(self, user_request: str, messages: list) -> str | None:
        """Force a schema-valid ResearcherDecision JSON via a constrained, tool-free
        model call that cannot spiral. Uses the researcher's own gathered context
        (chosen template, image descriptions) so the output is a REAL decision for
        the request, not a stub. The pipeline assembles the full briefing from it.

        Drives whichever backend the researcher (``pipeline.query_templates``) uses:
        an OpenAI-compatible endpoint (DashScope/Qwen, OpenAI, Gemini) via
        ``response_format={"type": "json_object"}`` with the schema embedded in the
        system prompt. Returns the raw JSON string, or ``None`` when the backend is
        unsupported or the call fails."""
        pipe = ((_settings().get("llm") or {}).get("pipeline") or {})
        spec = str(pipe.get("query_templates") or pipe.get("researcher") or "").strip()
        provider, _, model_id = spec.partition(",")
        provider, model_id = provider.strip().lower(), model_id.strip()
        if not model_id:
            return None
        endpoint = self._openai_compat_endpoint(provider)
        if endpoint is None:
            return None  # non-OpenAI-compatible backend — skip the net
        base_url, api_key = endpoint
        if not api_key:
            return None
        ctx = self._flatten_researcher_context(messages)
        schema = ResearcherDecision.model_json_schema()
        # Inject the template catalog so the constrained call can ONLY pick a real
        # template name (history clears can wipe the catalog the researcher fetched,
        # otherwise inviting a hallucinated name that the scaffold then blocks on).
        _cat_block = self._format_template_catalog(user_request)
        catalog_hint = ("\n\n" + _cat_block) if _cat_block else ""
        sys_msg = (
            "You finalise the researcher's work into ONE decision JSON conforming "
            "to the schema: the chosen template name, the authored prompt, and task "
            "metadata ONLY — no node bindings or paths (those are added later). Use "
            "the USER REQUEST and RESEARCH CONTEXT (tool results: the chosen template "
            "name, any image description). status MUST be 'ready' (use 'blocked' only "
            "if no template fits or the request is truly unclear). Use the real "
            "template name and the actual prompt text from the request. Never "
            "describe this instruction — output only the JSON decision for the "
            "request. No prose, no markdown.\n\nThe JSON MUST validate against this "
            "JSON Schema:\n" + json.dumps(schema)
        )
        user_msg = (
            f"USER REQUEST:\n{user_request[:2000]}\n\n"
            f"RESEARCH CONTEXT (researcher's tool calls + results):\n{ctx}"
            f"{catalog_hint}\n\n"
            "Output the decision JSON for the user request now."
        )
        try:
            from openai import OpenAI  # noqa: PLC0415
            client = OpenAI(base_url=base_url, api_key=api_key)
            r = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=6144,
            )
            return r.choices[0].message.content
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"pipeline: schema-constrained briefing failed ({exc}).")
            return None

    def _attempt_model_downloads(self, blockers: list) -> bool:
        """Resolve each model filename named in a blocked briefing's blockers on
        HuggingFace (find_hf_file) and download it into ComfyUI's extra model path
        (download_hf_model). Returns True if at least one model was newly downloaded
        (caller should retry the researcher). No-op when downloads are disabled."""
        import re as _re  # noqa: PLC0415
        files: set[str] = set()
        for b in (blockers or []):
            if isinstance(b, str):
                for m in _re.findall(r"[\w./\\-]+\.(?:safetensors|pth|ckpt|gguf|bin|onnx|sft)", b):
                    files.add(m.replace("\\", "/").rsplit("/", 1)[-1])
        if not files:
            return False
        got = False
        for fn in files:
            try:
                res = json.loads(_find_hf_file(fn))
                exact = [m for m in res.get("matches", []) if m.get("exact")]
                if not exact:
                    if self._verbose:
                        print(f"pipeline: no HF match for missing model {fn}")
                    continue
                m = exact[0]
                hf_sub = m.get("subfolder", "") or ""
                # The HF subfolder leaf names the local model category (e.g.
                # 'diffusion_models', 'checkpoints'); download_hf_model maps it to
                # ComfyUI's extra model path.
                local_cat = hf_sub.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
                dl = json.loads(_download_hf_model(
                    m["repo_id"], m["filename"], destination_folder=local_cat, subfolder=hf_sub))
                if dl.get("ok") and not dl.get("skipped"):
                    got = True
                    if self._verbose:
                        print(f"pipeline: downloaded missing model {fn} from "
                              f"{m['repo_id']} -> {dl.get('path')}")
                    # Record the download (filename, repo, full path) to a manifest.
                    _mlog = os.environ.get("AGENTY_DOWNLOAD_LOG")
                    if _mlog:
                        try:
                            with open(_mlog, "a", encoding="utf-8") as _mf:
                                _mf.write(json.dumps({
                                    "filename": fn, "repo_id": m["repo_id"],
                                    "path": dl.get("path"), "size_mb": dl.get("size_mb"),
                                    "subfolder": hf_sub,
                                }) + "\n")
                        except Exception:  # noqa: BLE001
                            pass
                elif dl.get("skipped") and self._verbose:
                    print(f"pipeline: downloads disabled — cannot fetch {fn}")
            except Exception as exc:  # noqa: BLE001
                if self._verbose:
                    print(f"pipeline: download of {fn} failed ({exc})")
        if got:
            try:
                _clear_tool_caches()  # so check_model / object_info see the new files
            except Exception:  # noqa: BLE001
                pass
        return got

    @staticmethod
    def _catalog_hint(desc) -> str:
        """A short one-line task hint for a template (first sentence, tag-stripped)."""
        d = re.sub(r"^\[[^\]]*\]\s*", "", str(desc)).split(". ")[0].strip()
        return d[:60]

    def _format_template_catalog(self, request: str = "", staged: str = "") -> str:
        """Render the template catalog injected into the Researcher's prompt so it
        selects an EXACT real name with no tool call (and cannot hallucinate one).

        Prefers a recipe-derived catalog organised ``task → model → template`` (the
        two axes users actually specify), falling back to a flat ``name: hint`` list
        if the recipe DB is unavailable.

        Given a *request*, the tree is narrowed to the scope its
        (execution, media, model) key resolves to — the whole corpus is ~17k tokens
        and a keyed scope is a few hundred. Cached per resolved scope, so a repeated
        scope within a session stays a stable, cacheable prompt prefix."""
        scope_key, tasks, note = "", None, ""
        if request:
            execution, media, model = self.resolve_catalog_scope(request, staged)
            named_tasks = self._resolve_tasks(request, media, staged)
            scope_key, tasks, note = self._scope_recipes(
                execution, media, model, named_tasks)
        cache = getattr(self, "_catalog_block_cache", None)
        if not isinstance(cache, dict):
            cache = self._catalog_block_cache = {}
        if scope_key not in cache:
            if tasks is None and scope_key:
                block = self._format_catalog_index()   # nothing resolved: compact index
            else:
                block = self._format_recipe_catalog(tasks, scope_note=note)
            if not block:
                block = self._format_flat_catalog()    # fallback: flat name: hint list
            cache[scope_key] = block
        block = cache[scope_key]
        if request:
            # Per request, so applied after the per-scope cache: templates that cannot do
            # this job are marked, and the jobs already solved on this machine come first.
            from src.utils import template_pick as _tp
            block = _tp.saved_jobs_block(request) + _tp.annotate_catalog(block, request)
        return block

    # --------------------------------------------------------------------- #
    # Catalog scoping
    #
    # The recipe DB already carries the three axes a request pins down —
    # execution (partner-API vs local), media, and model — so the scope can be
    # resolved deterministically, with no extra model call and no drill-down
    # round trips. Each axis is a widening fallback, never a hard gate: a miss
    # costs tokens, not reachability, and get_workflow_catalog remains available
    # for the full inventory.
    # --------------------------------------------------------------------- #
    _MEDIA_RE = (
        ("video", re.compile(r"video|clip|animation|animate|footage|motion|i2v|t2v|v2v|flf")),
        ("3d", re.compile(r"\b3 d\b|mesh|glb|splat|gaussian")),
        ("audio", re.compile(r"audio|music|song|sound|voice|speech|tts")),
        ("image", re.compile(r"image|picture|photo|still|portrait|poster|upscale|thumbnail")),
    )
    # Partner-API models are the default (documented in the catalog header); only
    # an explicit ask for local/offline flips it.
    # An explicit "local" is a hard constraint, not a preference: partner/API
    # templates and nodes are excluded from the catalog scope, a template pick and
    # the built graph (see _scope_recipes, _template_is_api, _enforce_local_only).
    _LOCAL_RE = re.compile(
        r"local|offline|on my machine|on my gpu|on my pc|without api|no api|"
        r"self hosted|open source|opensource|no partner|without partner")

    @staticmethod
    def _norm_request(text: str) -> str:
        """Space-normalised view for keyword matching, with letter/digit runs split
        so "wan2.2", "WAN 2.2" and "wan-2-2" all read as "wan 2 2".

        Deliberately NOT a separator-stripped view: stripping fuses word
        boundaries, so "an image" would match the model "Anima"."""
        s = str(text).lower()
        s = re.sub(r"([a-z])(\d)", r"\1 \2", s)
        s = re.sub(r"(\d)([a-z])", r"\1 \2", s)
        return " " + " ".join(re.sub(r"[^a-z0-9]+", " ", s).split()) + " "

    def _catalog_models(self) -> list:
        """Model names the recipe DB knows, longest-first so "WAN 2.2" is matched
        before "WAN". ``Generic`` is excluded — it is the catch-all the grouper
        falls back to when a template's text names no family, so it identifies
        nothing and would swallow any request."""
        if getattr(self, "_catalog_models_cache", None) is None:
            names = {str(m.get("model") or "") for t in self._load_recipe_tasks()
                     for m in (t.get("models") or [])}
            names.discard("")
            names.discard("Generic")
            self._catalog_models_cache = sorted(
                names, key=lambda n: (-len(self._norm_request(n).split()), -len(n), n))
        return self._catalog_models_cache

    def resolve_catalog_scope(self, request: str, staged: str = "") -> tuple:
        """Resolve *request* to ``(execution, media, model)``. Any part may be None."""
        q = self._norm_request(f"{request} {staged}")
        execution = "local" if self._LOCAL_RE.search(q) else "api"
        media = next((m for m, rx in self._MEDIA_RE if rx.search(q)), None)
        model = next((m for m in self._catalog_models()
                      if f" {self._norm_request(m).strip()} " in q), None)
        return execution, media, model

    # Request wording → the task-name token it implies. Only *distinctive* verbs
    # go here: matching on a task's own generic words is what made a naive
    # matcher resolve "make a video" to "Video to Video" (both name tokens are
    # "video") instead of "Text to Video".
    # Single words are matched as *stems* against word starts, so "upscale"
    # catches upscaling/upscaled; multi-word entries are matched as phrases.
    # Deliberately excludes vague verbs (change, modify, make, do): they would
    # pull half the corpus into a scope the user never asked for, and the media
    # bucket is a better answer than a confident wrong task.
    _TASK_KEYWORDS: dict = {
        "upscale": ("upscal", "upres", "up res", "enlarg", "higher resolution",
                    "more resolution", "4 k", "8 k"),
        "inpaint": ("inpaint", "in paint", "remove object", "erase", "patch out",
                    "clean plate"),
        "outpaint": ("outpaint", "out paint", "extend the frame", "extend the canvas",
                     "expand the frame", "widen the shot"),
        "edit": ("edit", "restyl", "relight", "retouch", "recolour", "recolor"),
        "character": ("character sheet", "turnaround", "consistent character",
                      "same character", "character consistency"),
        "controlnet": ("controlnet", "control net", "canny", "openpose", "scribble"),
        "preprocessors": ("depth map", "pose map", "segmentation", "estimate depth",
                          "preprocess"),
        "tools": ("crop", "stitch", "concat", "contact sheet"),
        "audio": ("audio", "music", "song", "voice", "speech"),
        # "First / Last Frame to Video" is not spelled "<in> to <out>", so the
        # direction matcher below can never reach it — without these it was only
        # reachable by naming a model, and a plain "video from a start and an end
        # frame" resolved to Text to Video, hiding every flf2v template there is.
        "frame": ("first frame", "start frame", "end frame", "first and last",
                  "start and end", "first last", "flf"),
    }
    # Generic words in task names that must never carry a match on their own.
    _TASK_STOPWORDS: frozenset = frozenset({
        "api", "partner", "nodes", "to", "and", "with", "from", "the", "of",
        "image", "video", "text", "audio", "3", "d",
    })

    @staticmethod
    def _task_base(task_name: str) -> str:
        """Task name without the 'API / Partner Nodes - ' prefix, so the API and
        local variants of one capability match together."""
        return task_name.split(" - ", 1)[1] if task_name.startswith("API / ") else task_name

    def _tasks_naming_templates(self, request: str) -> list:
        """Tasks owning any template the request names outright.

        The orchestrator routinely pins a template by name ("use
        api_seedance2_0_flf2v…"), which is the strongest signal there is — and
        the one both matchers below miss, because a template name is not a task
        name. Without this the researcher could be handed a scope that excludes
        the very template it was just told to use, and would report that
        template as not existing.
        """
        q = (request or "").lower()
        if not q:
            return []

        def _names(f: str) -> bool:
            """Is *f* in the request as a whole name, not inside a longer one?

            Plain substring matching is not enough: ``api_bytedance_seed`` sits
            inside ``api_bytedance_seedance1_5_flf2v``, so asking for the second
            would drag in the first one's task as well. A following letter,
            digit or underscore means we matched a prefix of some other
            template; trailing punctuation (a full stop, a comma) is a real
            boundary and must still count.
            """
            fl = str(f).lower()
            # The length floor keeps a short, generic template name from
            # matching ordinary prose.
            if len(fl) < 8:
                return False
            at = q.find(fl)
            while at >= 0:
                before = q[at - 1] if at else " "
                after = q[at + len(fl)] if at + len(fl) < len(q) else " "
                if not (before.isalnum() or before == "_") and \
                   not (after.isalnum() or after == "_"):
                    return True
                at = q.find(fl, at + 1)
            return False

        named = []
        for t in self._load_recipe_tasks():
            for m in (t.get("models") or []):
                if any(_names(f) for f in (m.get("member_files") or [])):
                    named.append(t.get("task") or "")
                    break
        return named

    def _resolve_tasks(self, request: str, media, staged: str = "") -> list:
        """Task names the request plausibly asks for — [] when it pins none.

        Three deterministic signals, strongest first:

        * **A template named outright.** Nothing outranks the request naming a
          template that exists — see ``_tasks_naming_templates``.

        * **Direction.** A task named "<in> to <out>" is a match when the media
          the user *has* and the media they *want* line up. What they have comes
          from the staged inputs, so "make a video" with nothing staged reads as
          Text to Video, while the same words with an image on the canvas read as
          Image to Video. Direction alone was the naive matcher's blind spot.
        * **Distinctive wording.** ``_TASK_KEYWORDS`` maps verbs users actually
          type onto a task-name token, so "which image upscaling templates do I
          have" reaches Upscale without naming it.

        A task must win on one of the three; anything vaguer falls through to the
        media bucket rather than guessing a task and hiding the rest.
        """
        by_name = self._tasks_naming_templates(request)
        if by_name:
            return by_name
        q = self._norm_request(f"{request} {staged}")
        words = q.split()
        in_media = "image" if "image" in self._norm_request(staged) else "text"
        # "Reference to video" starts from images by definition, staged or not;
        # read as Text to Video it hid the local r2v templates (#54).
        if " reference to " in q or " r2v " in q or " reference images " in q:
            in_media = "image"

        def _mentions(term: str) -> bool:
            if " " in term:                       # phrase: match as written
                return f" {term} " in q
            return any(w.startswith(term) for w in words)   # stem

        by_keyword, by_direction = [], []
        for t in self._load_recipe_tasks():
            name = t.get("task") or ""
            base = self._norm_request(self._task_base(name)).strip()
            tokens = {w for w in base.split() if w not in self._TASK_STOPWORDS}
            if any(_mentions(term) for tok in tokens
                   for term in self._TASK_KEYWORDS.get(tok, ())):
                by_keyword.append(name)
            elif media and base == f"{in_media} to {media}":
                by_direction.append(name)
        # Naming a capability beats inferring one from media direction: "which
        # image upscaling templates do I have" is about Upscale, and reading it
        # as Text to Image (nothing staged, image wanted) would hide the answer.
        return by_keyword or by_direction

    def _scope_recipes(self, execution, media, model, named_tasks=()) -> tuple:
        """Narrowest useful scope for the resolved key: ``(cache_key, tasks, note)``.

        ``tasks`` is the recipe tree filtered to that scope, or None when nothing
        resolved (the caller then falls back to the compact index)."""
        def _pick(keep) -> list:
            out = []
            for t in self._load_recipe_tasks():
                models = [m for m in (t.get("models") or []) if keep(m)]
                if models:
                    out.append({**t, "models": models})
            return out

        # An explicit "local" ask drops every partner-API model before any other
        # axis is applied: the model and task branches below used to ignore
        # `execution`, so "the local MiniMax H3 workflow" kept the paid Hailuo
        # recipe next to the local one and the researcher could pick it.
        local_only = execution == "local"

        def _ok(m) -> bool:
            return not (local_only and m.get("uses_api_nodes"))

        if model:
            # A named model outranks the API-first default and the media guess:
            # "build me a wan 2.2 workflow" must not resolve to the one partner-API
            # WAN 2.2 recipe while hiding the six local ones, and "relight this shot
            # with magnific" reads as video though Magnific is image-only.
            tasks = _pick(lambda m: str(m.get("model") or "") == model and _ok(m))
            if tasks:
                return (f"model:{model}" + (":local" if local_only else ""), tasks,
                        f"model “{model}”" + (" (local only)" if local_only else ""))
        if named_tasks:
            # Between the model key and the media bucket: the request named a
            # capability but no model. Both the partner-API and local variants of
            # the task are kept — which to prefer is the researcher's call, and
            # the API ones already sort first.
            wanted = set(named_tasks)
            tasks = [{**t, "models": [m for m in (t.get("models") or []) if _ok(m)]}
                     for t in self._load_recipe_tasks() if (t.get("task") or "") in wanted]
            tasks = [t for t in tasks if t["models"]]
            if tasks:
                labels = sorted({self._task_base(t.get("task") or "") for t in tasks})
                key = "task:" + "+".join(sorted(wanted)) + (":local" if local_only else "")
                return key, tasks, "the " + " / ".join(labels) + " workflows"
        if media:
            want_api = execution == "api"
            tasks = _pick(lambda m: bool(m.get("uses_api_nodes")) == want_api
                          and ((m.get("user_intent") or {}).get("media")) == media)
            if tasks:
                label = "partner-API" if want_api else "local"
                return f"{execution}:{media}", tasks, f"{label} {media} workflows"
        return "index", None, ""

    def _format_catalog_index(self) -> str:
        """Compact ``task → model names`` index, no template leaves.

        The floor for a request that pins nothing down: ~900 tokens for the whole
        corpus, where rendering every leaf would be ~17k."""
        tasks = self._load_recipe_tasks()
        if not tasks:
            return ""
        lines = []
        for t in tasks:
            models = sorted((m for m in (t.get("models") or [])),
                            key=lambda m: (not m.get("uses_api_nodes"), str(m.get("model") or "")))
            names = ", ".join(("[API] " if m.get("uses_api_nodes") else "")
                              + str(m.get("model") or "?") for m in models)
            if names:
                lines.append(f"- {t.get('task')}: {names}")
        if not lines:
            return ""
        return ("AVAILABLE WORKFLOWS — grouped task → model. This is an index, not "
                "the template list: it names no template. Call get_workflow_catalog "
                "for the full inventory, or ask the user which task and model they "
                "mean.\n" + "\n".join(lines))

    def _load_recipe_tasks(self) -> list:
        """The recipe DB's ``tasks`` list, loaded from the corpus (cached per pipeline)."""
        if getattr(self, "_recipe_tasks_cache", None) is None:
            tasks: list = []
            try:
                from agenty_core.paths import corpus_root  # noqa: PLC0415
                p = corpus_root() / "config" / "workflow_recipes.json"
                db = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(db, dict):
                    tasks = db.get("tasks") or []
            except Exception:  # noqa: BLE001
                tasks = []
            self._recipe_tasks_cache = tasks
        return self._recipe_tasks_cache

    # Trailing numeric version token: ``_2511`` (build date) or ``_2_3`` (semver-ish).
    _VERSION_TOKEN_RE = re.compile(r"_(\d{3,4}|\d+_\d+)$")

    # Templates hidden from the researcher's catalog: each is redundant with a
    # concrete sibling in the same task, so suppressing it tightens retrieval
    # without losing any capability. They stay on disk and remain resolvable if
    # referenced by exact name (e.g. the user explicitly asks for one).
    _SUPPRESSED_TEMPLATES = frozenset({
        # Abstract "… blueprint" skeletons — a concrete model template always exists:
        "image_edit",                 # → image_edit_qwen_2511, image_edit_flux_2_dev, …
        "image_to_video",             # → image_to_video_wan_2_2, …
        "image_to_depth_map_lotus",   # → image_depth_estimation_lotus_depth
        "video_inpaint_wan2_1_vace",  # → video_inpainting_wan2_1_vace
        # Exact duplicates filed under a different filename:
        "text_to_image",              # generic Z-Image-Turbo t2i → text_to_image_z_image_turbo
        "image_z_image_turbo",        # dup of text_to_image_z_image_turbo
        # "All in one" comparison graphs: several alternative model branches (Flux,
        # Qwen, Grok, …) wired side by side, each with its own sampler chain. An
        # automatic build writes the prompt onto one branch while the others stay
        # connected and fail (SamplerCustomAdvanced latent size mismatch, #47).
        "templates-all_in_one-image_edit_models",
    })

    def _user_named_template(self, name: str, user_text: str) -> bool:
        """Whether *name* may be used: any template not hidden from the catalog, or a
        hidden one the user wrote out by name in a message they typed themselves (not
        a shot's brief from its lead, nor a lead woken by its shots)."""
        stem = name[:-5] if str(name).endswith(".json") else str(name)
        if stem not in self._SUPPRESSED_TEMPLATES:
            return True
        if self._turn_origin() in ("lead", "shots"):
            return False
        return bool(re.search(r"(?<![\w.-])" + re.escape(stem.lower()) + r"(?![\w-])", str(user_text or "").lower()))

    def _template_models_installed(self, stem: str) -> bool:
        """Whether *stem*'s models are on this machine, to the version.

        A template declares its model files; installed copies rarely have the
        exact name (``ltx-2.3-22b-dev-fp8`` vs ``ltx-2.3-22b-dev``), so a declared
        file counts as present when its folder holds a file sharing its first
        three name tokens — ``ltx 2 3`` matches, ``ltx 2 5`` does not. LoRAs are
        add-ons and are not counted. No declared models, or no answer from
        ComfyUI, counts as installed: this only reorders versions, and must not
        hide a template on a guess.
        """
        cache = self.__dict__.setdefault("_tpl_installed_cache", {})
        if stem in cache:
            return cache[stem]
        ok = True
        try:
            from agenty_core.paths import corpus_root
            from agenty_core.utils.template_models import models_in_workflow
            root = corpus_root()
            path = next((p for sub in ("comfyui_workflow_templates_custom", "comfyui_workflow_templates_official")
                         for p in [root / sub / "templates" / f"{stem}.json"] if p.is_file()), None)
            wf = json.loads(path.read_text(encoding="utf-8")) if path else {}
            declared = models_in_workflow(wf) if path else {}
            # A prompt enhancer's model is not one the render needs (template_pick).
            from src.utils.template_pick import optional_model_files
            optional = optional_model_files(wf)

            def toks(name: str) -> list[str]:
                base = str(name).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
                return re.findall(r"[a-z]+|\d+", base)

            for name, info in declared.items():
                folder = str(info.get("directory") or "")
                if not folder or folder == "loras" or name in optional:
                    continue
                have = self._installed_models(folder)
                if have is None:
                    continue                      # ComfyUI didn't answer: no verdict
                want = toks(name)
                n = min(3, len(want))
                if not any(toks(h)[:n] == want[:n] for h in have):
                    ok = False
                    break
        except Exception:  # noqa: BLE001 — a ranking hint, never a failure
            ok = True
        cache[stem] = ok
        return ok

    def _installed_models(self, folder: str) -> list[str] | None:
        """ComfyUI's list of model files in *folder* (``GET /models/<folder>``), cached."""
        cache = self.__dict__.setdefault("_installed_models_cache", {})
        if folder not in cache:
            try:
                import urllib.request
                from src.utils.settings import load_settings
                base = str(load_settings().get("comfyui_url", "http://127.0.0.1:8188")).rstrip("/")
                with urllib.request.urlopen(f"{base}/models/{folder}", timeout=5) as r:
                    cache[folder] = [str(x) for x in json.loads(r.read() or b"[]")]
            except Exception:  # noqa: BLE001
                cache[folder] = None
        return cache[folder]

    @classmethod
    def _capability_key(cls, stem: str) -> tuple[str, tuple]:
        """Split a template stem into ``(capability_key, version_tuple)`` by stripping
        a trailing numeric version token (``_2511``, ``_2_3``). Members sharing a
        capability_key are version-variants of the SAME workflow, and the highest
        version_tuple is the latest. Word suffixes like ``_base``/``_turbo``/``_4b``
        are deliberately NOT treated as versions — they denote distinct models or
        capabilities and must remain separately selectable."""
        m = cls._VERSION_TOKEN_RE.search(stem)
        if not m:
            return stem, ()
        ver = tuple(int(x) for x in re.findall(r"\d+", m.group(1)))
        return stem[: m.start()], ver

    def _format_recipe_catalog(self, tasks: list | None = None, scope_note: str = "") -> str:
        """Render the catalog from the recipe DB, grouped ``task → model → template``.

        Collapsing rule (agreed design): within a ``(task, model)`` group, pure
        version-variants of one workflow collapse to the LATEST; genuinely distinct
        capabilities (media splits, control types, separate tools) stay as separate
        leaves. Members not present in the live catalog (stale recipe entries) are
        dropped. Models that run via API/partner nodes are flagged ``[API]`` and
        listed first, so a request that names no model defaults to API-first.

        *tasks* defaults to the whole recipe tree; pass a filtered one (with
        *scope_note* naming the filter) to render only a resolved scope. Scoped
        renders drop the "Other" catch-all — it exists to keep every template
        reachable in a full render, and re-listing what the scope just excluded
        would defeat the scoping entirely.

        Returns ``""`` when the recipe DB or live catalog is unavailable, letting the
        caller fall back to the flat catalog."""
        tasks = self._load_recipe_tasks() if tasks is None else tasks
        if not tasks:
            return ""
        # Live catalog: authoritative {name: description}. Drives the stale-member
        # intersection and supplies each leaf's one-line hint.
        try:
            from src.tools import get_workflow_catalog as _gwc  # noqa: PLC0415
            live = json.loads(getattr(_gwc, "func", _gwc)())
            if not isinstance(live, dict) or not live:
                return ""
        except Exception:  # noqa: BLE001
            return ""

        def _stem(f: str) -> str:
            return f[:-5] if f.endswith(".json") else f

        emitted: set[str] = set()   # leaves shown (latest version of each capability)
        hidden: set[str] = set()    # older versions deliberately collapsed away
        blocks: list[str] = []
        for task in tasks:
            tname = task.get("task") or ""
            # API/partner models first (API-first default for an unnamed model).
            models = sorted(
                task.get("models") or [],
                key=lambda m: (not m.get("uses_api_nodes"), str(m.get("model") or "")),
            )
            model_lines: list[str] = []
            for m in models:
                members = [_stem(f) for f in (m.get("member_files") or [])]
                members = [s for s in members if s in live]  # drop stale
                if not members:
                    continue
                # Collapse version-variants: keep the latest per capability key
                # whose models are installed, else the latest. "Latest" alone hid
                # video_ltx2_3_t2v behind video_ltx2_5_t2v on a machine with only
                # the 2.3 models; the 2.5 graph was then assembled from the
                # nearest-named files (a Hunyuan VAE among them) and crashed.
                best: dict[str, tuple[tuple, str]] = {}
                for s in members:
                    key, ver = self._capability_key(s)
                    rank = (self._template_models_installed(s), ver)
                    if key not in best or rank > best[key][0]:
                        best[key] = (rank, s)
                latest = {v[1] for v in best.values()}
                hidden.update(s for s in members if s not in latest)  # collapsed older versions
                # Drop suppressed templates (blueprints / exact dups).
                leaves = sorted(s for s in latest if s not in self._SUPPRESSED_TEMPLATES)
                if not leaves:
                    continue
                emitted.update(leaves)
                tag = " [API]" if m.get("uses_api_nodes") else ""
                # Which local templates this machine can actually run. Asked for
                # "LTX-2", the researcher took the newest (2.5) of five LTX-2
                # text-to-video templates with only 2.3 installed; the missing
                # files were swapped for the nearest names and the graph crashed.
                leaf_txt = "\n".join(
                    f"    - {s}: {self._catalog_hint(live.get(s, ''))}"
                    + ("" if m.get("uses_api_nodes") or self._template_models_installed(s)
                       else " [models not installed]")
                    for s in leaves
                )
                model_lines.append(f"  {m.get('model') or '?'}{tag}:\n{leaf_txt}")
            if model_lines:
                blocks.append(f"## {tname}\n" + "\n".join(model_lines))
        if not blocks:
            return ""
        # Lossless safety net: any live template that no recipe references (recipe/
        # catalog drift) would otherwise be unreachable. List it so it stays
        # selectable — but never resurrect a version we deliberately collapsed.
        # Skipped for a scoped render: there the exclusion is the point, and
        # get_workflow_catalog is still there when the scope turns out too narrow.
        if not scope_note:
            uncovered = sorted(set(live) - emitted - hidden - self._SUPPRESSED_TEMPLATES
                               - self._local_template_names())
            if uncovered:
                other = "\n".join(
                    f"    - {s}: {self._catalog_hint(live.get(s, ''))}" for s in uncovered
                )
                blocks.append("## Other\n  (uncategorised):\n" + other)
        header = (
            "AVAILABLE TEMPLATES — set template.name to EXACTLY one of the template "
            "names below (the leaf after each model), or \"build_new\" if none fit. "
            "They are grouped by task → model. Match the model the user named; if the "
            "user names no model (and does not ask for a local/offline workflow), "
            "prefer the API/partner option — the '[API]' models and the "
            "'API / Partner Nodes - …' task groups. Only the latest version of each "
            "workflow is listed; if the user explicitly names an older version, you "
            "may still use that exact template name.\n"
        )
        if scope_note:
            header += (
                f"This list is filtered to {scope_note} because the request named it. "
                "If none of these fit, call get_workflow_catalog for the full "
                "inventory before falling back to \"build_new\".\n"
            )
        return header + "\n".join(blocks)

    @staticmethod
    def _local_template_names() -> set:
        """Saved jobs of this machine: offered by matching ("YOUR SAVED JOBS"), not listed in bulk."""
        try:
            from agenty_core.tools import local_templates
            return local_templates.local_names()
        except Exception:  # noqa: BLE001
            return set()

    def _format_flat_catalog(self) -> str:
        """Fallback catalog: a flat ``- name: <first-sentence hint>`` list from the
        live catalog. Used only when the recipe DB is unavailable."""
        block = ""
        try:
            from src.tools import get_workflow_catalog as _gwc  # noqa: PLC0415
            cat = json.loads(getattr(_gwc, "func", _gwc)())
            if isinstance(cat, dict) and cat:
                _local = self._local_template_names()
                lines = [f"- {name}: {self._catalog_hint(cat[name])}"
                         for name in sorted(cat)
                         if name not in self._SUPPRESSED_TEMPLATES and name not in _local]
                block = ("AVAILABLE TEMPLATES — set template.name to EXACTLY one of "
                         "these names (or \"build_new\" if none fit); each line is "
                         "name: what it does:\n" + "\n".join(lines))
        except Exception:  # noqa: BLE001
            block = ""
        return block

    def _catalog_names(self) -> list[str]:
        """Sorted template names from get_workflow_catalog (cached per pipeline)."""
        if getattr(self, "_catalog_names_cache", None) is None:
            names: list[str] = []
            try:
                from src.tools import get_workflow_catalog as _gwc  # noqa: PLC0415
                cat = json.loads(getattr(_gwc, "func", _gwc)())
                if isinstance(cat, dict):
                    names = sorted(cat.keys())
            except Exception:  # noqa: BLE001
                names = []
            self._catalog_names_cache = names
        return self._catalog_names_cache

    @staticmethod
    def _name_tokens(name: str) -> set:
        _common = {"api", "image", "video", "text", "to", "the", "of", "and",
                   "workflow", "dev", "template", "gen", "generation", "using",
                   "model", "new", "base", "simple", "basic", "default"}
        return set(re.findall(r"[a-z0-9]+", name.lower())) - _common

    def _match_template(self, name: str) -> str | None:
        """Resolve *name* to a real catalog template (exact, case-insensitive, then
        token-overlap fuzzy ≥ 0.6). Returns ``None`` when nothing plausibly matches
        (i.e. the name is hallucinated). Trusts the name if the catalog is empty."""
        names = self._catalog_names()
        if not names:
            return name
        if name in names:
            return name
        low = {n.lower(): n for n in names}
        if name.lower() in low:
            return low[name.lower()]
        q = self._name_tokens(name)
        if not q:
            return None
        best, bscore = None, 0.0
        for n in names:
            t = self._name_tokens(n)
            if not t:
                continue
            sc = len(q & t) / min(len(q), len(t))
            if sc > bscore:
                best, bscore = n, sc
        return best if bscore >= 0.6 else None

    def _closest_catalog_names(self, name: str, k: int = 8) -> list[str]:
        """The k catalog names sharing the most tokens with *name* (for a nudge)."""
        q = self._name_tokens(name)
        scored = sorted(self._catalog_names(),
                        key=lambda n: len(q & self._name_tokens(n)), reverse=True)
        return scored[:k]

    def _assemble_briefing(self, decision: "ResearcherDecision",
                           staged_inputs: list | None) -> "BrainBriefing":
        """Merge the Researcher's thin decision with the deterministic scaffold
        into a full :class:`BrainBriefing` (Option B).

        The scaffold owns every mechanical field (input/output/prompt node
        bindings, paths, model checks); the decision owns the authored prompt,
        task, template, and batch metadata. Missing-model blockers surface here
        (via the scaffold's ``check_model``). ``build_new`` and any scaffold
        failure fall back to a briefing built from the decision alone.
        """
        tname = (decision.template.name or "").strip()
        res = ({"width": decision.resolution_width, "height": decision.resolution_height}
               if decision.resolution_width and decision.resolution_height else None)
        sc: dict | None = None
        if tname and tname.lower() not in ("build_new", "none"):
            try:
                from src.tools.briefing_scaffold import build_briefing_scaffold  # noqa: PLC0415
                sc = build_briefing_scaffold(
                    tname, staged_inputs=staged_inputs, task_type=decision.task.type,
                    task_description=decision.task.description, count_iter=decision.count_iter,
                    variations=decision.variations, resolution=res)
            except Exception as exc:  # noqa: BLE001
                if self._verbose:
                    print(f"pipeline: scaffold assembly failed ({exc}); "
                          f"building briefing from decision alone.")
                sc = None

        if sc is None:
            # build_new / scaffold unavailable: minimal briefing from the decision.
            sc = {
                "input_images": [], "input_nodes": [], "input_image_count": 0,
                "output_nodes": [], "resolution_width": (res or {}).get("width"),
                "resolution_height": (res or {}).get("height"), "prompt_nodes": [],
                "positive_prompt_node_id": None, "blockers": [],
            }
        sc.pop("_scaffold_meta", None)

        # Merge the LLM's authored fields over the scaffold skeleton.
        sc["template"] = {"name": (tname or "build_new")}
        sc["task"] = {"type": decision.task.type, "description": decision.task.description}
        sc["prompt"] = {"positive": decision.prompt.positive, "negative": decision.prompt.negative}
        sc["count_iter"] = decision.count_iter
        sc["variations"] = decision.variations
        # positive_prompt_node_id only matters for per-variation splicing.
        if not (decision.variations or decision.count_iter > 1):
            sc["positive_prompt_node_id"] = None

        # Blockers: request-level (from the LLM) ∪ real model blockers (from the
        # scaffold). WARNING-prefixed scaffold notes stay non-fatal.
        scaffold_blockers = [b for b in sc.get("blockers", [])
                             if b and not str(b).startswith("WARNING")]
        warnings = [b for b in sc.get("blockers", []) if str(b).startswith("WARNING")]
        request_blockers = list(decision.blockers or [])
        real_blockers = request_blockers + [b for b in scaffold_blockers if b not in request_blockers]
        sc["blockers"] = real_blockers + warnings
        sc["status"] = "blocked" if (real_blockers or decision.status == "blocked") else "ready"

        briefing = BrainBriefing.model_validate(sc)
        if self._verbose:
            print(f"pipeline: briefing assembled (template={briefing.template.name}, "
                  f"in={len(briefing.input_nodes)} out={len(briefing.output_nodes)} "
                  f"pos_node={briefing.positive_prompt_node_id} status={briefing.status}).")
        return briefing

    async def _assemble_deterministic(self, briefing: "BrainBriefing") -> dict:
        """Assemble the workflow from a briefing WITHOUT an LLM on the happy path.

        `apply_brainbriefing` patches the template deterministically and validates
        it server-side, so a template briefing needs no agent to become a ready
        workflow. Returns one of:
          * ``{"status": "ready", "workflow_path": ...}``          — done, signal it
          * ``{"status": "needs_fix", "workflow_path", "problems", "server_errors"}``
                                                                    — repair required
          * ``{"status": "build_new", "briefing": <json>}``        — build from scratch
          * ``{"status": "error", "error": ...}``                  — template load failed
        (In Phase 1 the caller/orchestrator handles needs_fix/build_new; Phase 2/3
        route them to the fix_workflow_assembly / generate_new_workflow agents.)
        """
        from src.tools import get_workflow_template as _gwt, apply_brainbriefing as _abb  # noqa: PLC0415
        _gwt = getattr(_gwt, "func", _gwt)
        _abb = getattr(_abb, "func", _abb)

        tname = (briefing.template.name or "").strip()
        if not tname or tname.lower() in ("build_new", "none"):
            _push_progress("🆕 No template fits — building a new workflow …")
            return await self._run_generate_new_workflow(briefing)

        _push_progress(f"🧩 Assembling workflow from template '{tname}' …")
        try:
            tpl = json.loads(_gwt(tname))
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "error": f"template load failed: {exc}"}
        wf = tpl.get("workflow_path")
        if not wf or tpl.get("error"):
            return {"status": "error", "error": tpl.get("error") or "template load failed"}
        wf = self._own_copy(wf)

        try:
            res = json.loads(_abb(wf, briefing.model_dump_json()))
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "error": f"apply_brainbriefing failed: {exc}"}

        if res.get("status") == "ok":
            path = res.get("workflow_path", wf)
            # A hard API limit (Kling's 2,500-character prompt, its seven reference
            # images) passes every validation ComfyUI can do and then fails inside
            # the node, at cost. Catch it here, where the orchestrator is still
            # holding the turn and can rewrite what it wrote.
            over = self._limit_violations(path)
            if over:
                return over
            _push_progress("✅ Workflow assembled and validated.")
            if self._verbose:
                print(f"pipeline: deterministic assembly OK — {wf}")
            return {"status": "ready", "workflow_path": path}

        # Distinguish a real workflow defect from ComfyUI being unreachable. The
        # patch itself is deterministic and already done; if there are no concrete
        # `problems` and the only server_error is a connection failure, the workflow
        # IS assembled — pre-validation is just deferred to execution. The fixer
        # can't repair a down server, so treat it as ready (unvalidated).
        problems = res.get("problems") or []
        if not problems and self._server_unreachable(res.get("server_errors")):
            _push_progress("✅ Workflow assembled (ComfyUI offline — validation deferred).")
            if self._verbose:
                print(f"pipeline: deterministic assembly patched OK; server offline — {wf}")
            return {"status": "ready", "workflow_path": wf, "unvalidated": True}

        # The template fits and is assembled; only model files are missing. That is
        # not a broken graph: the repair specialist has nothing to repair, and sent
        # in it went straight to "repairing" a template it had not even shown the
        # user, and could put another model in the missing one's place (Mac,
        # 2026-11-15, LTX 2.5 SDR-to-HDR with no LTX 2.5 files installed). Hand the
        # assembled workflow back with the list instead: get the files, then signal.
        # Only things that are not here yet: model files, a node pack, the user's
        # input file. None of that is a broken graph, and the repair specialist
        # sent at it hunted for the pack, then the orchestrator git-cloned it and
        # downloaded 25 GB for a request that said "don't run it" (Mac,
        # 2026-11-15). The template is loaded; say what is missing and ask.
        absent = _absent_parts(res, res.get("workflow_path", wf))
        if absent is not None:
            return _absent_result(tname, res.get("workflow_path", wf), absent)

        _push_progress("🩹 Workflow has issues — running the repair specialist …")
        if self._verbose:
            print(f"pipeline: apply_brainbriefing errors — problems={problems} "
                  f"server_errors={res.get('server_errors')}")
        return await self._run_fix_workflow_assembly(
            wf, problems=problems, server_errors=res.get("server_errors", {}))

    @classmethod
    def _wants_local(cls, request: str) -> bool:
        """Did the request explicitly ask for local / open-source execution?"""
        return bool(cls._LOCAL_RE.search(cls._norm_request(request or "")))

    def _template_is_api(self, name: str) -> bool:
        """Is *name* a partner-API template in the recipe DB (and in no local model)?"""
        stem = name[:-5] if str(name).endswith(".json") else str(name)
        api = local = False
        for t in self._load_recipe_tasks():
            for m in (t.get("models") or []):
                if stem in [f[:-5] if f.endswith(".json") else f for f in (m.get("member_files") or [])]:
                    if m.get("uses_api_nodes"):
                        api = True
                    else:
                        local = True
        return api and not local

    _API_RE = re.compile(r"\bapi\b|partner|cloud|credits?\b|comfy org|paid")

    def _template_twins(self, name: str) -> tuple:
        """``(is_api, [twin stems])``: the templates of the same capability and
        model family on the OTHER side of local / partner API - the local and
        the API version of one kind of workflow. Empty for a template the recipe
        DB does not place, or one in the catch-all ``Generic`` family."""
        stem = name[:-5] if str(name).endswith(".json") else str(name)
        if not stem:
            return False, []
        strip = lambda f: f[:-5] if f.endswith(".json") else f  # noqa: E731
        tasks = self._load_recipe_tasks()
        home = None
        for t in tasks:
            for m in (t.get("models") or []):
                if stem in [strip(f) for f in (m.get("member_files") or [])]:
                    home = (self._task_base(str(t.get("task") or "")), str(m.get("model") or ""),
                            bool(m.get("uses_api_nodes")))
                    break
            if home:
                break
        if not home or not home[1] or home[1] == "Generic":
            return False, []
        base, model, is_api = home
        twins = []
        for t in tasks:
            if self._task_base(str(t.get("task") or "")) != base:
                continue
            for m in (t.get("models") or []):
                if str(m.get("model") or "") != model or bool(m.get("uses_api_nodes")) == is_api:
                    continue
                for f in (m.get("member_files") or []):
                    f = strip(f)
                    if f != stem and f not in self._SUPPRESSED_TEMPLATES and f not in twins:
                        twins.append(f)
        return is_api, twins

    def _template_choice(self, name: str, request: str) -> dict | None:
        """A ``choose_template`` answer when the picked template has a twin on
        the other side of local / API and the request says neither - so the
        user picks BEFORE anything is installed, downloaded or assembled
        (Sebastian 2026-11-16). None otherwise."""
        q = self._norm_request(request)
        if self._LOCAL_RE.search(q) or self._API_RE.search(q):
            return None
        if getattr(self, "_template_kind_chosen", None):
            return None  # the user already chose in this conversation
        is_api, twins = self._template_twins(name)
        if not twins:
            return None
        stem = name[:-5] if str(name).endswith(".json") else str(name)
        words = set(re.split(r"[^a-z0-9]+", stem.lower()))
        # The closest by name first; a node pack's own example ("Pack__name")
        # after the official templates.
        twins.sort(key=lambda f: ("__" in f, -len(words & set(re.split(r"[^a-z0-9]+", f.lower()))), f))
        local_note = "runs on this machine; any missing node pack or model files are offered before anything is installed"
        api_note = "partner-API nodes: runs remotely, billed per run with Comfy credits"
        picked = {"template": stem, "kind": "api" if is_api else "local"}
        others = [{"template": f, "kind": "local" if is_api else "api"} for f in twins[:2]]
        options = [picked] + others
        options.sort(key=lambda o: o["kind"] != "local")
        for o in options:
            o["label"] = ("API" if o["kind"] == "api" else "Local") + " - " + o["template"]
            o["detail"] = api_note if o["kind"] == "api" else local_note
        block = "```choices\nWhich workflow should I use?\n" + "\n".join(
            f"{i}. {o['label']} | {o['detail']}" for i, o in enumerate(options, 1)) + "\n```"
        return {
            "status": "choose_template", "options": options, "ask": block,
            "guidance": ("Both a local and a partner-API workflow fit and the request names neither. "
                         "Nothing was built, installed or downloaded. End this turn: say in one line "
                         "that both kinds exist, then put the `ask` block in your answer exactly as it "
                         "is (the panel shows it as cards, Slack as numbers). Do not install, download, "
                         "open or prepare anything yet. When the user answers, call prepare_workflow "
                         "again with the same request and template=<the chosen option's template>."),
        }

    async def _enforce_local_only(self, result: dict, request: str) -> dict:
        """Hold a ``ready`` workflow to an explicit "local" request.

        A graph with a partner-API node (``comfy_api_nodes``) bills and, without
        credit, fails with Payment Required; the user asked for none of that.
        The repair specialist gets the offending nodes as problems.
        """
        if (not isinstance(result, dict) or result.get("status") != "ready"
                or not self._wants_local(request)):
            return result
        path = result.get("workflow_path")
        if not path:
            return result
        try:
            wf = json.loads(Path(path).read_text(encoding="utf-8"))
            from agenty_core.tools.comfyui import _get_object_info, _is_api_node
            info = _get_object_info() or {}
        except Exception:  # noqa: BLE001
            return result
        graph = wf.get("prompt") if isinstance(wf.get("prompt"), dict) else wf
        bad = [(nid, v["class_type"]) for nid, v in (graph or {}).items()
               if isinstance(v, dict) and _is_api_node(info.get(v.get("class_type")))]
        if not bad:
            return result
        problems = [f"Node {nid} ({cls}) is a partner-API node (paid, remote); the request "
                    f"asked for a LOCAL workflow. Replace it with a local equivalent."
                    for nid, cls in bad]
        _push_progress("🩹 The request is local-only but the graph has partner-API nodes — "
                       "running the repair specialist …")
        return await self._run_fix_workflow_assembly(path, problems=problems, server_errors={})

    async def _enforce_model_family(self, result: dict, request: str) -> dict:
        """Hold a ``ready`` workflow to the model family the user named.

        "SDXL" once came back ready loading an SD 1.5 checkpoint in the SDXL
        template — valid to ComfyUI, wrong to the user, and the orchestrator
        that noticed had no tool to change it. A loader whose file is plainly
        another family is rebound to an installed file of the named one; when
        none is installed, the repair specialist gets the problem instead of
        the user getting "ready".
        """
        if not isinstance(result, dict) or result.get("status") != "ready":
            return result
        from src.utils import model_family as _mf
        # The turn's own (which carries a follow-up's inherited family), then
        # anything the orchestrator's request to the researcher names.
        families = list(getattr(self, "_turn_families", None) or [])
        families += [f for f in _mf.named(request or "") if f not in families]
        path = result.get("workflow_path")
        if not families or not path:
            return result
        try:
            wf = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return result
        graph = wf.get("prompt") if isinstance(wf.get("prompt"), dict) else wf
        if not graph or not all(isinstance(v, dict) and "class_type" in v for v in graph.values()):
            return result                     # not an API graph — nothing to read
        wrong = _mf.check(graph, families)
        if not wrong:
            return result

        def _options(cls, name):
            from src.utils.preflight import _schema
            spec = ((_schema(str(cls)) or {}).get("input") or {}).get("required", {}).get(name)
            t = spec[0] if isinstance(spec, list) and spec else None
            if isinstance(t, list):
                return t
            return (spec[1] or {}).get("options") if t == "COMBO" and len(spec) > 1 else []

        swaps, left = _mf.repair(graph, wrong, _options, request or "")
        if swaps:
            try:
                Path(path).write_text(json.dumps(wf, indent=2), encoding="utf-8")
            except OSError as exc:
                return {"status": "error", "error": f"could not rebind the model: {exc}"}
            for s in swaps:
                _push_progress(f"🔁 #{s['node_id']} loaded {s['file']} ({s['is']}); the request named "
                               f"{'/'.join(s['wanted'])}, so it now loads {s['now']}.")
        if left:
            problems = [f"Node {v['node_id']} ({v['class_type']}) {v['input']} loads {v['file']}, a "
                        f"{v['is']} model, but the request named {'/'.join(v['wanted'])} and no "
                        f"{'/'.join(v['wanted'])} file is installed for this loader." for v in left]
            _push_progress("🩹 The model is the wrong family — running the repair specialist …")
            return await self._run_fix_workflow_assembly(path, problems=problems, server_errors={})
        return result

    @staticmethod
    def _own_copy(template_path: str) -> str:
        """A fresh file for one assembly, next to the template's loaded copy.

        get_workflow_template caches by name and hands every caller the same
        ``<workflows>/<template>.json``, and apply_brainbriefing writes back into
        the file it is given. Two generations from one template (a bedroom and a
        kitchen) therefore shared one file: the second patched the first's graph
        and overwrote it, so both paths ran the kitchen. Each assembly patches
        its own copy instead, which also leaves the loaded template clean.
        """
        import uuid  # noqa: PLC0415
        src = Path(template_path)
        try:
            dst = src.with_name(f"{src.stem}_{uuid.uuid4().hex[:6]}{src.suffix}")
            shutil.copyfile(src, dst)
            return str(dst)
        except OSError:
            return template_path

    def _fit_requested_shape(self, result: dict, request: str) -> None:
        """Set the aspect ratio the request names on the node that decides it.

        The briefing's resolution is written into ``width`` / ``height`` inputs,
        and that is all it reaches: a node that sets its shape from a menu
        (``model.aspect_ratio``, ``model.size_preset``, ``model.size`` on the API
        nodes) kept the template's default, so "16:9" built a square - with the
        ratio stated in the request, the briefing and the workflow's own title.
        The same search the QA briefing uses (src/utils/qa_repair.py) finds the
        governing parameter and picks the option; a graph that is already right,
        or has nothing that sets its shape, is left exactly as it is.

        Adds ``shape`` to *result* saying what was set, or why it could not be.
        """
        if not isinstance(result, dict) or result.get("status") != "ready":
            return
        ratio = _ratio_named_in(request)
        path = result.get("workflow_path")
        if not ratio or not path:
            return
        try:
            from agenty_core.tools.comfyui import _load_workflow as _lw  # noqa: PLC0415
            from src.utils.qa_repair import apply_fix, describe_fix, plan_fixes  # noqa: PLC0415
            graph = _lw(path)
            if not isinstance(graph, dict) or isinstance(graph.get("nodes"), list):
                return
            fixes, problems = plan_fixes(graph, {"aspect_ratio": ratio})
            done = []
            for fix in fixes:
                fix = {**fix, "why": f"aspect ratio {ratio}"}
                if apply_fix(graph, fix):
                    done.append(describe_fix(fix).replace("your briefing asks for", "the request asks for"))
            if done:
                Path(path).write_text(json.dumps(graph, indent=2), encoding="utf-8")
                result["shape"] = {"aspect_ratio": ratio, "set": done}
                for line in done:
                    _push_progress(f"📐 {ratio}: {line}")
            elif problems:
                result["shape"] = {"aspect_ratio": ratio, "not_set": [p.get("why", "") for p in problems],
                                   "note": f"The request asks for {ratio} and this workflow was NOT set to "
                                           "it. Set it yourself with update_workflow, or tell the user why "
                                           "it cannot be."}
        except Exception as exc:  # noqa: BLE001 - a courtesy on a workflow that is otherwise ready
            if self._verbose:
                print(f"pipeline: could not fit {path} to {ratio}: {exc}")

    def _attach_built_summary(self, result: dict) -> None:
        """Add ``built`` — what the graph actually contains — to an assembly result.

        A caller who is only told "ready" and a path cannot see the work, and an
        orchestrator that cannot see the work goes looking for it: the run this
        was written for answered a correct ``ready`` with six further tool calls
        (a tool it does not have, a 120-second permission timeout, a directory
        listing, both workflow JSONs re-read) and ~297K input tokens, before
        concluding the graph had been right all along. A few hundred tokens of
        node classes settles it in the same message.

        Best-effort: a summary that cannot be produced is simply absent, never an
        error on an otherwise-good assembly.
        """
        if not isinstance(result, dict):
            return
        path = result.get("workflow_path")
        if not path:
            return
        try:
            from agenty_core.tools.comfyui import (  # noqa: PLC0415
                _load_workflow as _lw, summarize_workflow_graph as _sum,
            )
            result["built"] = _sum(_lw(path))
            # Where the next step is read: in the result that calls for it. The same
            # line in the prompt was passed over by small models, which went on to
            # wire the stage by hand (change_graph was called in 7 of ~30 attempts).
            result["to_add_a_stage"] = (
                "If the request asks for a stage `built` lacks, ONE call adds it, fully wired: "
                "change_graph(operation, params, workflow_path=<workflow_path above>) with operation = "
                "image_to_image | controlnet | patch_model (FreeU_V2 ...) | lora | hires_fix | "
                "model_upscale | preview_output | save_output. Use update_workflow only for what "
                "these do not cover.")
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"pipeline: could not summarize {path}: {exc}")

    def _count_handback(self, violation) -> int:
        """Which attempt this is at the same input, this turn (1 for the first)."""
        counts = getattr(self, "_limit_handbacks", None)
        if counts is None:
            counts = self._limit_handbacks = {}
        key = (violation.node_id, violation.field)
        counts[key] = counts.get(key, 0) + 1
        return counts[key]

    def _collector_refusal(self, prompts: list) -> dict | None:
        """Refuse a collector list whose paths don't exist — before it runs.

        The collector skips a line it cannot find, so a bad path does not fail: it
        renumbers. ``@image4`` then names the picture that used to be ``@image5``,
        the video comes back starring the wrong character, and nothing anywhere
        reported an error. Cheaper to catch here, while the agent still has the
        paths the run that produced them handed back.
        """
        try:
            from src.utils.canvas_hooks import missing_collector_files
        except Exception:  # noqa: BLE001
            return None
        for graph in (prompts or []):
            bad = missing_collector_files(graph)
            if not bad:
                continue
            first = bad[0]
            _push_progress("📁 Collector paths don't exist — sent back to be fixed.")
            return {
                "error": "the collector was given paths that do not exist — nothing "
                         "was queued",
                "what_to_fix": (
                    f"{len(first['missing'])} of the {first['lines']} line(s) you put in "
                    f"node {first['node_id']} ({first['class_type']})'s `files` name no "
                    f"file on disk: " + "; ".join(first["missing"]) + ". Use the ABSOLUTE "
                    "path of each image — the ones a generation handed back in its "
                    "`outputs`, not the filename you had in mind for it."),
                "why_it_matters": (
                    "The collector silently drops a line it cannot find, so this would "
                    "not fail — it would renumber. Every reference after the missing one "
                    "shifts up, and a prompt that says @image4 then names a different "
                    "picture than the table you wrote."),
                "do_not": "Do not report this to the user as a failure: fix the paths and "
                          "call this tool again.",
            }
        return None

    def _collector_text_refusal(self, hook: dict | None, text: str) -> dict | None:
        """The same check for a value written straight into a collector's list.

        A hook feeding a collector's ``files`` produces ONE value — every
        reference path, one per line — so it arrives through place_canvas_text
        rather than through a batch, and would otherwise skip the check entirely.
        """
        base = getattr(self, "_canvas_base_prompt", None)
        if not isinstance(hook, dict) or not isinstance(base, dict):
            return None
        try:
            from src.utils.canvas_hooks import _COLLECTOR_TYPES, _output_targets
        except Exception:  # noqa: BLE001
            return None
        for tid, _ttype, tin, _tintype, _ttitle in _output_targets(hook):
            node = base.get(str(tid))
            if (isinstance(node, dict) and tin == "files"
                    and node.get("class_type") in _COLLECTOR_TYPES):
                probe = {str(tid): {"class_type": node["class_type"],
                                    "inputs": {"files": text}}}
                return self._collector_refusal([probe])
        return None

    def _canvas_limit_refusal(self, hook: dict | None, text: str) -> dict | None:
        """Refuse a hook value the target node's model would reject, or None.

        Checked against the inputs the hook's output actually feeds, so the cap
        applied is the one belonging to the node that will receive it — Kling's
        2,500 for a prompt, 512 for a storyboard slot.
        """
        if hook is None or not isinstance(self._canvas_base_prompt, dict):
            return None
        try:
            from src.utils.canvas_hooks import _output_targets
            from src.utils.model_limits import canvas_refusal, check_value
            found = []
            for tid, _ttype, to_input, _tin_type, _title in _output_targets(hook):
                v = check_value(self._canvas_base_prompt, tid, to_input, text)
                if v is not None:
                    found.append(v)
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"[limits] canvas check failed: {exc}")
            return None
        if not found:
            return None
        _push_progress("📏 Value exceeds the model's hard limit — sent back to be rewritten.")
        found.sort(key=lambda v: v.actual - v.limit, reverse=True)
        return canvas_refusal(found, self._count_handback(found[0]))

    def _batch_limit_refusal(self, prompts: list) -> dict | None:
        """Refuse a canvas batch whose variants break a hard model limit, or None.

        One report per distinct (node, input) rather than per variant: twenty-five
        variants of the same over-long prompt is one mistake, and listing it
        twenty-five times buries what to do about it.
        """
        try:
            from src.utils.model_limits import canvas_refusal, check_workflow
            seen: dict = {}
            for p in (prompts or []):
                for v in check_workflow(p):
                    seen.setdefault((v.node_id, v.field), v)
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"[limits] batch check failed: {exc}")
            return None
        if not seen:
            return None
        _push_progress("📏 Batch exceeds the model's hard limit — sent back to be rewritten.")
        found = sorted(seen.values(), key=lambda v: v.actual - v.limit, reverse=True)
        return canvas_refusal(found, self._count_handback(found[0]))

    def _limit_violations(self, workflow_path: str, exec_error: dict | None = None) -> dict | None:
        """``{"status": "limit_exceeded", …}`` if the workflow breaks a hard model
        limit, else None.

        Two ways to know: the workflow itself measured against the limits table, and
        the model's own complaint when it already ran. Either way the answer is the
        same and it is not a repair — see :mod:`src.utils.model_limits`.
        """
        try:
            from src.utils.model_limits import (check_workflow_file, guidance,
                                                runtime_limit_error, summary)
            violations = check_workflow_file(workflow_path)
            runtime = runtime_limit_error(exec_error)
        except Exception as exc:  # noqa: BLE001
            if self._verbose:
                print(f"[limits] check failed: {exc}")
            return None
        if not violations and not runtime:
            return None
        _push_progress("📏 Input exceeds the model's hard limit — handing it back.")
        if self._verbose:
            print(f"pipeline: model limit exceeded — {[v.describe() for v in violations]}"
                  f"{' | runtime: ' + runtime if runtime else ''}")
        return {
            "status": "limit_exceeded",
            "workflow_path": workflow_path,
            # The batch executor heals members mid-run and reports `error` when a
            # heal fails; there is no orchestrator listening at that point, so the
            # line it prints has to carry the reason itself.
            "error": summary(violations, runtime),
            "violations": [
                {"node_id": v.node_id, "class_type": v.class_type, "field": v.field,
                 "kind": v.kind, "limit": v.limit, "actual": v.actual}
                for v in violations
            ],
            "guidance": guidance(violations, runtime),
        }

    def _ensure_fix_agent(self) -> "Agent":
        if self._fix_agent is None:
            self._fix_agent = create_fix_workflow_assembly_agent()
        return self._fix_agent

    async def _run_fix_workflow_assembly(
        self, workflow_path: str, *, problems: list | None = None,
        server_errors: dict | None = None, exec_error: dict | None = None,
        agent: "Agent | None" = None,
    ) -> dict:
        """Run the consolidated repair specialist on a broken workflow.

        Handles both assembly errors (``problems``/``server_errors``) and
        execution errors (``exec_error``). Returns
        ``{"status": "ready"|"needs_fix"|"failed", "workflow_path": ...}``.
        The agent patches the workflow file in place; it does not signal or submit.

        Pass ``agent`` to run on a caller-owned instance instead of the shared
        cached one — required when several repairs run concurrently (inline batch
        healing), since one agent's message history can't be reused in parallel.
        """
        # Before spending a repair turn: is this a hard model limit rather than a
        # defect? The specialist has no move here — it cannot shorten a prompt
        # without deciding what the prompt was for — so it would patch around the
        # symptom and hand back a workflow that fails the same way.
        over = self._limit_violations(workflow_path, exec_error)
        if over:
            return over

        agent = agent or self._ensure_fix_agent()
        try:
            agent.messages.clear()
        except Exception:  # noqa: BLE001
            pass

        if exec_error:
            det = exec_error.get("details") or {}
            tb = det.get("traceback") or []
            tb_tail = "\n".join(("".join(str(x) for x in tb) if isinstance(tb, list)
                                 else str(tb)).splitlines()[-15:]).strip()
            prompt = (
                f"EXECUTION ERROR — ComfyUI failed to run the workflow.\n\n"
                f"workflow_path: {workflow_path}\n"
                f"Failing node: {det.get('node_type', '?')} (id {det.get('node_id', '?')})\n"
                f"Exception: {det.get('exception_type', '')}: "
                f"{det.get('exception_message', '') or exec_error.get('error', '')}\n"
                + (f"\nTraceback (tail):\n{tb_tail}\n" if tb_tail else "")
                + "\nDiagnose the failing node, apply the minimal fix, and re-validate. "
                "Do NOT signal or submit."
            )
        else:
            prompt = (
                f"ASSEMBLY ERROR — apply_brainbriefing reported validation problems.\n\n"
                f"workflow_path: {workflow_path}\n"
                f"problems: {json.dumps(problems or [])[:2000]}\n"
                f"server_errors: {json.dumps(server_errors or {})[:1500]}\n\n"
                "Fix each problem with the smallest change, then re-validate. "
                "Do NOT signal or submit."
            )

        _push_progress("🩹 Repairing the workflow …")
        try:
            async with asyncio.timeout(self._FIX_ASSEMBLY_TIMEOUT):
                await agent.invoke_async(prompt)
        except (TimeoutError, asyncio.TimeoutError):
            _push_progress("⚠️ Repair timed out.")
            # "rejected", not "failed" — the same shape content_policy.exhausted
            # returns, for the same reason. A failed heal is retried on the same
            # file with the same prompt, and the retry starts from a cleared
            # history and a fresh repeat-guard budget, so a specialist that could
            # not converge in this window replays the identical exploration in the
            # next one. Seen on 2026-10-18: two variants timed out at 120s, were
            # retried from a blank slate, and burned four minutes and ~890k input
            # tokens each before the user pressed stop. A timeout is a verdict on
            # the repair, not a defect another repair can find.
            return {"status": "rejected", "workflow_path": workflow_path,
                    "error": (f"the repair specialist ran "
                              f"{self._FIX_ASSEMBLY_TIMEOUT:.0f}s without converging and was "
                              f"stopped; the workflow is unchanged and another identical "
                              f"attempt would not differ. Decide with the graph as it "
                              f"stands, or tell the user what could not be repaired.")}
        except Exception as exc:  # noqa: BLE001
            return {"status": "failed", "workflow_path": workflow_path, "error": str(exc)}

        # Re-validate: a clean validate (or an unreachable server) means ready.
        try:
            from src.tools import validate_workflow as _vw  # noqa: PLC0415
            vres = json.loads(getattr(_vw, "func", _vw)(workflow_path))
        except Exception:  # noqa: BLE001
            vres = {}
        vstatus = vres.get("status")
        if vstatus == "ok" or self._server_unreachable(vres.get("server_errors")) \
                or (not vres.get("problems") and not vres.get("server_errors")):
            _push_progress("✅ Workflow repaired.")
            return {"status": "ready", "workflow_path": workflow_path}
        _push_progress("⚠️ Workflow still has issues after repair.")
        return {"status": "needs_fix", "workflow_path": workflow_path,
                "problems": vres.get("problems", []),
                "server_errors": vres.get("server_errors", {})}

    async def _heal_exec_failure(self, workflow_path: str, exec_error: dict) -> dict:
        """Inline heal callback for ``execute_workflows_batch``.

        Called by the executor the instant a batch member fails at ComfyUI run
        time. Runs the consolidated repair specialist on that member's file in
        place and returns its ``{"status": "ready"|"needs_fix"|"failed", ...}``
        dict; the executor re-queues the workflow when status is ``"ready"``.
        Repairs run concurrently (bounded by the executor's semaphore), so each
        gets its OWN fix agent (the shared cached one can't carry parallel message
        histories) and only edits the given file.

        A provider's content refusal never reaches that agent: there is nothing in
        the graph for it to fix, and running it anyway spends a repair budget
        rewriting a workflow that was already correct. Those re-run instead.
        """
        rejection = self._policy_rejection(exec_error)
        if rejection is not None:
            return self._retry_after_refusal(workflow_path, rejection)
        # ONE repeat-guard budget for every heal of this workflow, not one per
        # attempt. The agent is new each time and its messages are cleared, so a
        # per-invocation budget restarts at zero and three attempts get three
        # times the exploration the guard was written to cap.
        from src.utils.repeat_guard import RepeatGuardHookProvider  # noqa: PLC0415
        agent = create_fix_workflow_assembly_agent(
            hooks=[RepeatGuardHookProvider(scope=f"heal:{workflow_path}")])
        try:
            return await self._run_fix_workflow_assembly(
                workflow_path, exec_error=exec_error, agent=agent)
        finally:
            try:
                agent.messages.clear()
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _reroll_seeds(graph: dict) -> int:
        """Give every seed in *graph* a fresh value. Returns how many changed.

        Without this a re-run reproduces the previous result exactly, and the
        retry is pure waste. Not every node has one — several hosted APIs expose a
        seed that their backend ignores — but those are non-deterministic anyway,
        so a re-run is a fresh roll either way; this just makes it explicit where
        the model does honour it.
        """
        import random as _random
        rerolled = 0
        for node in (graph or {}).values():
            if not isinstance(node, dict):
                continue
            for slot in ("seed", "noise_seed"):
                if isinstance((node.get("inputs") or {}).get(slot), (int, float)):
                    node["inputs"][slot] = _random.randint(0, 2**31 - 1)
                    rerolled += 1
        return rerolled

    def _refused_references(self, workflow_path: str, node_id) -> str:
        """The reference images a refused node was given, named and in slot order.

        The provider's answer identifies the offending image only by its own asset
        id, which means nothing here — so a refusal reads as "one of your reference
        images" and every one of them becomes a suspect. Read back off the graph
        that was submitted, it becomes a list with filenames and the roles the user
        wrote on them, ordered the way the provider uploads them.
        """
        if not workflow_path or node_id in (None, ""):
            return ""
        try:
            from src.utils.canvas_hooks import describe_references
            graph = json.loads(Path(workflow_path).read_text(encoding="utf-8"))
            if isinstance(graph, dict) and isinstance(graph.get("prompt"), dict):
                graph = graph["prompt"]
            return describe_references(graph, node_id)
        except Exception as exc:  # noqa: BLE001 — a courtesy, never the run
            if self._verbose:
                print(f"[refusal] could not list the references ({exc}).")
            return ""

    @staticmethod
    def _policy_rejection(exec_error: dict | None):
        """Read a run failure as a provider content refusal, or None."""
        try:
            from src.utils.content_policy import classify
            return classify(exec_error or {})
        except Exception:  # noqa: BLE001
            return None

    def _retry_after_refusal(self, workflow_path: str, rejection) -> dict:
        """Run a refused generation again with a fresh seed, a bounded number of times.

        Returns the same shape the repair specialist does, so the executor's own
        re-queue path carries it: ``ready`` means "try this file again". The graph
        is edited IN PLACE because that is the file the executor re-submits.
        """
        from src.utils.content_policy import exhausted, retry_note
        key = str(workflow_path)
        used = self._policy_retries.get(key, 0)
        allowed = rejection.retries()
        if used >= allowed:
            _push_progress(f"🚫 {rejection.who()} refused it on content grounds "
                           f"after {used} retry(s) — not a workflow defect.")
            return exhausted(rejection, used)
        self._policy_retries[key] = used + 1
        try:
            path = Path(workflow_path)
            graph = json.loads(path.read_text(encoding="utf-8"))
            rerolled = self._reroll_seeds(graph)
            path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            return {"status": "failed",
                    "error": f"could not re-roll the refused workflow: {exc}"}
        _push_progress(retry_note(rejection, used + 1, allowed, rerolled))
        if self._verbose:
            print(f"pipeline: content refusal ({rejection.stage}) on "
                  f"{path.name} — retry {used + 1}/{allowed}, {rerolled} seed(s) rerolled.")
        return {"status": "ready", "workflow_path": str(path),
                "retried_after": "content_policy"}

    async def _qa_retry(self, workflow_path: str, qa_fail: dict) -> dict:
        """Inline QA-retry callback for ``execute_workflows_batch``.

        Called when a member RAN cleanly but its output missed the user's QA
        briefing. Three levers, in order of how certain they are: set the
        parameter that DECIDES a measurable requirement (shape, size), reroll the
        seeds, and rewrite the positive prompt against the criteria that failed.
        It does not re-plan or re-assemble — the graph is proven to run and the
        user chose it; rebuilding it would invalidate the very verdict that asked
        for the retry.

        When the only failure is one nothing in the graph decides, it declines
        rather than spending a generation to reach a conclusion already known.

        Writes a SIBLING file rather than editing in place, so the rejected
        workflow (and the output it made) remains exactly as it was for comparison.
        Returns ``{"status": "ready"|"failed", "workflow_path": …}``.
        """
        import random as _random
        from src.utils.qa import load_qa_prompts as _qa_prompts

        failures = [f for d in (qa_fail.get("fail_details") or [])
                    for f in (d.get("failed") or [])]
        try:
            src_path = Path(workflow_path)
            graph = json.loads(src_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            return {"status": "failed", "error": f"could not read the workflow: {exc}"}

        # 0. Fix what a PARAMETER decides, before touching the two things that
        #    only influence it. A wrong aspect ratio is not a sampling accident:
        #    rerolling the seed reproduces the same shape, and a rewritten prompt
        #    has never changed an image's dimensions. Left to those two levers
        #    this retry re-rendered 1024x1024 against a 16:9 briefing and came
        #    back failing with the identical number, having spent a generation.
        fixed: list = []
        ungoverned: list = []
        technical = dict(getattr(self._qa_briefing, "technical", None) or {})
        # What the judge failed it ON, read the same way as the briefing. A shape
        # can be required somewhere the briefing never mentions it — the user's
        # own message, most often — and the verdict is where that surfaces: QA
        # says "aspect ratio 16:9 — the image is 1:1" and, without this, nothing
        # downstream could act on a number it had just been handed. Ranked below
        # the briefing, which is the deliberate statement.
        try:
            from src.utils.qa_checks import infer_technical
            # Only the criterion half. `QaResult.failed_criteria` returns
            # "<criterion> - <note>", and the note is the judge's observation of
            # what it GOT — "aspect ratio 16:9 - the image is 1:1" names two
            # ratios, which reads as a contradiction and infers nothing. The
            # requirement is on the left; what went wrong is on the right.
            wanted = [str(f).split(" — ", 1)[0] for f in failures]
            technical = {**infer_technical(*wanted), **technical}
        except Exception as exc:  # noqa: BLE001
            print(f"pipeline: could not read a requirement from the verdict ({exc})")
        if technical:
            try:
                from src.utils.qa_repair import apply_fix, describe_fix, plan_fixes
                plans, ungoverned = plan_fixes(graph, technical)
                for plan in plans:
                    if apply_fix(graph, plan):
                        fixed.append(describe_fix(plan))
            except Exception as exc:  # noqa: BLE001
                print(f"pipeline: QA retry could not fit the graph ({exc})")

        # A failure nothing in the graph can address is not worth a generation.
        # Saying so is the whole value: the verdict is already known, and paying
        # to confirm it is the behaviour this replaced.
        if ungoverned and not fixed:
            controls = ", ".join(sorted({p["control"].replace("_", " ")
                                         for p in ungoverned}))
            why = ungoverned[0].get("why") or "nothing in this graph sets it"
            return {"status": "failed",
                    "error": (f"not retrying: the briefing asks for {controls}, and "
                              f"{why}. Re-running would produce the same verdict at "
                              "the same cost — change what decides it, or the "
                              "briefing.")}

        # 1. Reroll every seed. Without this a re-run reproduces the rejected image
        #    byte-for-byte and the retry is pure waste — this alone fixes a good
        #    share of sampling defects (hands, duplicated limbs).
        rerolled = self._reroll_seeds(graph)

        # 2. Rewrite the positive prompt against the named failures. The briefing's
        #    deterministic trace says which node and which slot carries it.
        rewrote = False
        try:
            briefing = json.loads(self._last_brainbriefing_json or "{}")
        except Exception:  # noqa: BLE001
            briefing = {}
        node_id = str(briefing.get("positive_prompt_node_id") or "")
        slot = next((pn.get("slot", "text") for pn in (briefing.get("prompt_nodes") or [])
                     if str(pn.get("node_id")) == node_id and pn.get("role") == "positive"), "text")
        current = ((graph.get(node_id) or {}).get("inputs") or {}).get(slot)
        if failures and isinstance(current, str) and current.strip():
            prompts = _qa_prompts()
            user = (prompts.get("retry_user", "")
                    .replace("{{PROMPT}}", current)
                    .replace("{{FAILURES}}", "\n".join(f"- {f}" for f in failures)))
            try:
                from src.utils.llm_functions import LLMFunctions
                reply = await LLMFunctions.from_settings().chat([
                    {"role": "system", "content": prompts.get("retry_system", "")},
                    {"role": "user", "content": user},
                ])
                new_prompt = (reply or "").strip().strip('"')
                if new_prompt and new_prompt != current:
                    graph[node_id]["inputs"][slot] = new_prompt
                    rewrote = True
            except Exception as exc:  # noqa: BLE001
                print(f"pipeline: QA retry could not rewrite the prompt ({exc}) — "
                      "re-running with a fresh seed only.")

        if not rerolled and not rewrote and not fixed:
            # Nothing would differ, so a re-run would reproduce the same output.
            return {"status": "failed",
                    "error": "no seed, positive prompt or governing parameter to "
                             "change in this workflow"}

        for line in fixed:
            print(f"pipeline: QA retry fitted {line}")
        out_path = src_path.with_name(f"{src_path.stem}.qa{_random.randint(1000, 9999)}.json")
        try:
            out_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            return {"status": "failed", "error": f"could not write the retry workflow: {exc}"}
        if self._verbose:
            what = "prompt + seed" if rewrote else "seed"
            print(f"pipeline: QA retry — adjusted {what} → {out_path.name}")
        return {"status": "ready", "workflow_path": str(out_path)}

    def _ensure_generate_agent(self) -> "Agent":
        if self._generate_agent is None:
            self._generate_agent = create_generate_new_workflow_agent()
        return self._generate_agent

    async def _run_generate_new_workflow(self, briefing: "BrainBriefing") -> dict:
        """Build a workflow from scratch for a build_new briefing via the
        generate_new_workflow specialist. Returns
        ``{"status": "ready"|"failed", "workflow_path": ...}``.
        """
        agent = self._ensure_generate_agent()
        try:
            agent.messages.clear()
        except Exception:  # noqa: BLE001
            pass
        prompt = (
            "Build a ComfyUI workflow from scratch for this build_new briefing. "
            "Follow the assemble-new-workflow skill, apply the briefing's input/"
            "prompt/output bindings, validate the graph, and end your reply with a "
            "line `workflow_path: <path>`.\n\nbrainbriefing:\n"
            + briefing.model_dump_json(indent=2)[:6000]
        )
        _push_progress("🆕 Building a new workflow from scratch …")
        out = ""
        try:
            async with asyncio.timeout(self._GENERATE_WORKFLOW_TIMEOUT):
                out = str(await agent.invoke_async(prompt))
        except (TimeoutError, asyncio.TimeoutError):
            _push_progress("⚠️ Build-from-scratch timed out.")
            return {"status": "failed", "error": "generate agent timed out"}
        except Exception as exc:  # noqa: BLE001
            return {"status": "failed", "error": str(exc)}

        m = re.search(r"workflow_path[\"']?\s*[:=]\s*[\"']?([^\s\"'\n]+)", out)
        wf = (m.group(1).strip() if m else "") or (_latest_output_workflow() or "")
        if wf and os.path.exists(wf):
            await self._settle_dead_nodes(agent, wf)
            _push_progress("✅ New workflow built.")
            if self._verbose:
                print(f"pipeline: generate_new_workflow produced — {wf}")
            return {"status": "ready", "workflow_path": wf}
        return {"status": "failed",
                "error": "generate agent did not produce a workflow file",
                "output": out[:400]}

    # How many times a build is handed back over nodes that will never execute.
    # One: the list is exact and the fix is mechanical, so a builder that does not
    # act on it the first time will not act on it the third either.
    _MAX_DEAD_NODE_ROUNDS = 1

    async def _settle_dead_nodes(self, agent, workflow_path: str) -> dict:
        """Make sure every node in a freshly built workflow will actually run.

        ComfyUI executes a graph BACKWARDS from its output nodes, so a node whose
        output nothing reads is skipped entirely — it does not fail, it just never
        happens, and neither local nor server validation says a word. Measured on
        three from-scratch builds: two came back with dead nodes and both validated
        clean. One of them had built a `GetImageSize` to derive the resolution and
        then left the latent at hardcoded dimensions, so "match the input image"
        was silently dropped; another carried a whole unused guidance node.

        So the build does not end on the builder's own say-so. The list is exact,
        it is handed back once, and anything still dead afterwards is REMOVED —
        safe by definition, since a node ComfyUI never runs cannot affect the
        result — and said out loud, because a dead node is usually the trace of an
        intention that went missing, not just clutter.
        """
        from agenty_core.tools.assembly_deterministic import dead_nodes_in_file
        from agenty_core.tools.comfyui import update_workflow

        async def _dead() -> list:
            # The graph plus cached /object_info — no server validation, because
            # this is asked twice per build and answers the same either way.
            try:
                found, _lines = await asyncio.to_thread(dead_nodes_in_file, workflow_path)
                return [d for d in found if isinstance(d, dict)]
            except Exception as exc:  # noqa: BLE001 — a check must not fail a build
                if self._verbose:
                    print(f"pipeline: dead-node check skipped ({exc}).")
                return []

        dead = await _dead()
        if not dead:
            return {"dead": 0, "handed_back": 0, "pruned": []}
        for _round in range(self._MAX_DEAD_NODE_ROUNDS):
            names = ", ".join(f"{d['node_id']} ({d['class_type']})" for d in dead)
            _push_progress(f"🔌 {len(dead)} node(s) would never run — fixing the wiring: {names}")
            listing = "\n".join(
                f"- node {d['node_id']} ({d['class_type']}"
                + (f", titled {d['title']!r}" if d.get("title") else "") + ")"
                for d in dead)
            handback = (
                f"The workflow you just built has {len(dead)} node(s) that ComfyUI "
                "will NEVER execute. A graph runs backwards from its output nodes, so "
                "a node whose output nothing reads is skipped entirely — it does not "
                "fail validation, it simply does not happen:\n\n" + listing + "\n\n"
                f"The file is {workflow_path}. For EACH of them, decide which it is:\n"
                "1. It was meant to do something and the wire is missing — that is the "
                "usual case, and it means the graph is not doing what the briefing "
                "asked. Wire its output into the branch that reaches the output node "
                "(e.g. a size-deriving node's width/height belong in the latent's "
                "width/height; a decoded audio output belongs in the video node's "
                "`audio` input).\n"
                "2. It is genuinely redundant — remove it with "
                "update_workflow(remove_nodes=[...]).\n\n"
                "Change nothing else, then end your reply with the same "
                "`workflow_path:` line.")
            try:
                async with asyncio.timeout(self._FIX_ASSEMBLY_TIMEOUT):
                    await agent.invoke_async(handback)
            except (TimeoutError, asyncio.TimeoutError):
                if self._verbose:
                    print("pipeline: dead-node repair timed out.")
                break
            except Exception as exc:  # noqa: BLE001
                if self._verbose:
                    print(f"pipeline: dead-node repair failed ({exc}).")
                break
            dead = await _dead()
            if not dead:
                _push_progress("🔌 Wiring fixed — every node in the graph runs.")
                return {"dead": 0, "handed_back": _round + 1, "pruned": []}
        # Still dead: take them out, and say which — the graph is now honest about
        # what it does, and the user can see what the builder failed to wire.
        ids = [d["node_id"] for d in dead]
        try:
            await asyncio.to_thread(update_workflow, workflow_path, "[]", "[]",
                                    json.dumps(ids))
        except Exception as exc:  # noqa: BLE001
            print(f"pipeline: could not remove dead node(s) {ids} ({exc}).")
            return {"dead": len(dead), "handed_back": 1, "pruned": []}
        listed = ", ".join(f"{d['node_id']} ({d['class_type']})" for d in dead)
        _push_progress(f"⚠️ Removed {len(dead)} node(s) the graph never reached: {listed}. "
                       "If one of them was meant to do something, say so and I will wire it in.")
        return {"dead": len(dead), "handed_back": 1, "pruned": ids}

    @staticmethod
    def _server_unreachable(server_errors) -> bool:
        """True when server_errors is only a ComfyUI connection failure (env issue,
        not a workflow defect)."""
        if not isinstance(server_errors, dict):
            return False
        blob = json.dumps(server_errors).lower()
        return any(s in blob for s in (
            "connection refused", "max retries", "actively refused",
            "failed to establish a new connection", "connectionerror",
            "newconnectionerror", "10061", "timed out", "connection aborted"))

    # How many researchers may run at once. Parallel prepare_workflow calls past
    # this wait for one to come free rather than each building another agent.
    _MAX_PARALLEL_RESEARCH = 4

    @contextlib.asynccontextmanager
    async def _researcher_lease(self):
        """Lend a researcher agent that nothing else is running right now.

        A Strands agent takes one invocation at a time and refuses a second
        ("Agent is already processing a request"), so parallel prepare_workflow
        calls on the one researcher failed and the orchestrator fell back to
        preparing each generation in turn. The primary researcher is lent first,
        keeping its history exactly as before for the usual single call; a call
        that finds it busy gets a spare, built from the same settings and started
        from an empty history, since it is a different request. Spares are kept
        for the next time, and dropped once the primary is rebuilt for another
        model (model_reload only swaps the primary).
        """
        busy = self.__dict__.setdefault("_researchers_busy", [])
        spares = self.__dict__.setdefault("_researcher_spares", [])
        waited = 0.0
        while len(busy) >= self._MAX_PARALLEL_RESEARCH:
            # A slot is freed in the finally below — which never runs for a turn
            # abandoned mid-lease (its loop closed under it, a close that hung).
            # Four of those and every later prepare_workflow waited here forever,
            # printing nothing: the agent "stuck after 'Orchestrator finished'".
            # A slot whose owning task is over, or whose loop is gone, is free.
            if _reap_dead_slots(busy):
                continue
            if waited in (10.0, 60.0):
                _push_progress(f"⏳ Waiting for a free workflow researcher "
                               f"({len(busy)} busy) …")
            await asyncio.sleep(0.25)
            waited += 0.25
        # Take the slot before building anything: a build awaits, and the next
        # caller must already count this one.
        try:
            owner = asyncio.current_task()
        except RuntimeError:
            owner = None
        slot: list = [None, owner]
        busy.append(slot)
        primary = agent = self._researcher
        try:
            if any(s[0] is primary for s in busy):
                spares[:] = [(of, a) for of, a in spares if of is primary]
                if spares:
                    agent = spares.pop()[1]
                else:
                    agent = await asyncio.to_thread(create_query_templates_agent)
                agent.messages.clear()
                if self._verbose:
                    print(f"pipeline: researcher busy — preparing in parallel "
                          f"({len(busy)} at once).")
            slot[0] = agent
            yield agent
        finally:
            busy[:] = [s for s in busy if s is not slot]
            if agent is not primary and primary is self._researcher:
                agent.messages.clear()
                spares.append((primary, agent))

    async def _arun_researcher(self, user_input, staged_inputs: list | None = None,
                               researcher: Agent | None = None):
        """Run the Researcher, streaming its token output as Strands events.

        Streams the Researcher's token output (including tool-use events) so
        Chainlit can display it in real time, validating and retrying the
        brainbriefing JSON up to ``_MAX_RESEARCHER_RETRIES`` times.  Yields
        standard Strands event dicts followed by a single sentinel::

            {"_researcher_done": True, "raw_json": str|None,
             "error": str|None, "researcher_output": str}

        Callers must consume the stream, watch for the sentinel, then act on
        its ``raw_json`` / ``error`` fields.

        *researcher* is the agent to drive — one leased from
        :meth:`_researcher_lease` — and defaults to the primary one.
        """
        researcher = researcher or self._researcher
        researcher_prompt_text, _ = self._build_researcher_prompt(user_input)

        last_error: str | None = None
        # A runaway/hang forces messages.clear(), which also wipes the original
        # request from context — the next attempt must then re-send it in full
        # rather than a terse correction that assumes prior context.
        _context_reset = False
        _eb_retries = 0  # empty-blocker rejections (bounded, then accept the block)
        _bad_tmpl_retries = 0  # hallucinated-template rejections (bounded → build_new)
        _downloaded = False  # attempted a named-missing-model download once
        _researcher_snap = self._usage_snapshot(researcher)

        for attempt in range(1 + self._MAX_RESEARCHER_RETRIES):
            if attempt == 0:
                prompt = researcher_prompt_text
            elif _context_reset:
                _context_reset = False
                if self._verbose:
                    print(f"pipeline: Researcher retry {attempt}/{self._MAX_RESEARCHER_RETRIES} "
                          f"(context was reset — re-sending full request) …")
                prompt = (researcher_prompt_text
                          + "\n\nIMPORTANT: Output ONLY the brainbriefing JSON. Be concise "
                          "and use as few tool calls as possible.")
            else:
                if self._verbose:
                    print(f"pipeline: Researcher retry {attempt}/{self._MAX_RESEARCHER_RETRIES} …")
                prompt = textwrap.dedent(f"""
                    Your previous brainbriefing output failed JSON/schema validation:
                    {last_error}

                    Please output ONLY the corrected brainbriefing JSON with all
                    required fields correctly typed. No prose, no markdown fences.
                """).strip()

            chunks: list[str] = []
            try:
                async with asyncio.timeout(self._RESEARCHER_ATTEMPT_TIMEOUT):
                    async for event in researcher.stream_async(prompt):
                        if isinstance(event, dict):
                            chunk = event.get("data", "")
                            if chunk:
                                chunks.append(chunk)
                        yield event
                        # Drain any progress lines pushed by sync tools (e.g.
                        # download_hf_model) and surface them as plain data events,
                        # each on its own line (see src.utils.progress_lines).
                        for _prog_chunk in _drain_progress():
                            yield {"data": _prog_chunk, "progress_line": True}
            except (TimeoutError, asyncio.TimeoutError):
                # The attempt looped/stalled past the per-attempt cap. Reset the
                # (now cancelled) message history and retry with a terser demand.
                last_error = ("The previous attempt did not finish in time — it looped "
                              "or stalled. Output ONLY the concise brainbriefing JSON "
                              "now, with as few tool calls as possible.")
                if self._verbose:
                    print(f"pipeline: Researcher attempt {attempt} timed out "
                          f"({self._RESEARCHER_ATTEMPT_TIMEOUT:.0f}s); resetting and retrying.")
                try:
                    researcher.messages.clear()
                except Exception:  # noqa: BLE001
                    pass
                _context_reset = True
                continue
            except MaxTokensReachedException:
                # Local reasoning models (qwen3.6) intermittently spiral to the
                # output cap, raising this otherwise-unrecoverable exception
                # mid-briefing. The runaway is stochastic, so reset the corrupted
                # message history and let the retry loop try again with a clean
                # context and a terser instruction.
                last_error = ("The previous attempt exceeded the model output limit "
                              "(runaway generation). Output ONLY concise, valid "
                              "brainbriefing JSON — no long explanations or repetition.")
                if self._verbose:
                    print(f"pipeline: Researcher hit max_tokens (attempt {attempt}); "
                          f"resetting context and retrying.")
                try:
                    researcher.messages.clear()
                except Exception:  # noqa: BLE001
                    pass
                _context_reset = True
                continue
            except Exception as exc:  # noqa: BLE001
                # Transient model/server errors (e.g. Ollama 5xx / truncated or
                # malformed response, connection resets — common right after a
                # model (re)load) — reset and retry after a short backoff rather
                # than aborting the whole recipe.
                last_error = f"researcher stream error: {exc}"
                if self._verbose:
                    print(f"pipeline: Researcher attempt {attempt} errored ({exc}); "
                          f"backing off and retrying.")
                try:
                    researcher.messages.clear()
                except Exception:  # noqa: BLE001
                    pass
                _context_reset = True
                await asyncio.sleep(3)
                continue

            last_response = "".join(chunks)
            label = "initial" if attempt == 0 else f"retry {attempt}"
            if self._verbose:
                print(f"pipeline: Researcher finished ({label}). Extracting brainbriefing …")

            raw_json = _extract_json(last_response)
            decision = None
            if raw_json is not None:
                try:
                    decision = ResearcherDecision.model_validate(json.loads(raw_json))
                except (json.JSONDecodeError, ValidationError) as exc:
                    last_error = str(exc)
                    if self._verbose:
                        print(f"pipeline: Researcher ({label}) validation failed: {last_error}")
                    decision = None
            else:
                last_error = "No JSON object found in the output."

            # #1 schema-constrained emission: if the free-text output didn't yield a
            # valid decision, force one from the draft via a tool-free JSON-mode call
            # (response_format=json_object, schema in the prompt) — which cannot run away.
            if decision is None:
                constrained = self._constrain_briefing(user_input, list(researcher.messages))
                if constrained:
                    try:
                        cand = ResearcherDecision.model_validate(json.loads(constrained))
                        tname = (cand.template.name or "").lower()
                        # Reject a meta/stub decision (model describing the instruction
                        # rather than deciding for the request).
                        if cand.status not in ("ready", "blocked") or \
                                "draft" in tname or "researcher" in tname:
                            last_error = "schema-constrained emission produced a stub/meta decision"
                            decision = None
                        else:
                            decision = cand
                            if self._verbose:
                                print("pipeline: decision recovered via schema-constrained emission.")
                    except (json.JSONDecodeError, ValidationError) as exc:
                        last_error = f"schema-constrained emission still invalid: {exc}"
                        decision = None

            if decision is None:
                continue

            # A content-free block (status='blocked' with no concrete blocker) is
            # usually an agent error. Retry a bounded number of times, nudging it to
            # name the blocker or proceed ready; if it still insists, accept the block.
            if decision.status == "blocked" and not any(
                    isinstance(b, str) and b.strip() for b in (decision.blockers or [])):
                if _eb_retries < self._MAX_EMPTY_BLOCKER_RETRIES:
                    _eb_retries += 1
                    last_error = (
                        "You set status='blocked' but listed no concrete blocker. If no "
                        "template genuinely fits or the request is truly unclear, name "
                        "that in 'blockers'. Otherwise set status='ready' and return your "
                        "template + prompt decision."
                    )
                    if self._verbose:
                        print(f"pipeline: rejected empty-blocker decision "
                              f"({_eb_retries}/{self._MAX_EMPTY_BLOCKER_RETRIES}); retrying.")
                    _context_reset = True
                    continue
                if self._verbose:
                    print("pipeline: empty-blocker persisted — accepting the block.")

            # Validate the template pick against the catalog. A hallucinated name
            # (common after a history-clear → constrain fallback, e.g. 'img2img')
            # would otherwise make the scaffold block. Snap near-misses to the real
            # name; retry a bounded number of times with suggestions; then build_new.
            _tname = (decision.template.name or "").strip()
            if _tname and _tname.lower() not in ("build_new", "none"):
                _match = self._match_template(_tname)
                if _match and not self._user_named_template(_match, user_input):
                    # Hidden from automatic picks (see _SUPPRESSED_TEMPLATES); only the
                    # user's own words can ask for one.
                    if _bad_tmpl_retries < self._MAX_BAD_TEMPLATE_RETRIES:
                        _bad_tmpl_retries += 1
                        last_error = (
                            f"Template '{_match}' is not offered for automatic builds (it is "
                            f"not in the catalog you were given) and the user did not name it. "
                            f"Choose a template from the catalog, or \"build_new\" if none fits.")
                        _context_reset = True
                        continue
                    decision.template.name = "build_new"
                    _match = "build_new"
                if _match and self._wants_local(user_input) and self._template_is_api(_match):
                    # "Local" is a hard constraint: a partner-API template is never
                    # an acceptable pick, however well its name matches.
                    if _bad_tmpl_retries < self._MAX_BAD_TEMPLATE_RETRIES:
                        _bad_tmpl_retries += 1
                        last_error = (
                            f"Template '{_match}' runs on partner API nodes (paid, remote) "
                            f"but the request asks for a LOCAL workflow. Choose a local "
                            f"template from the catalog, or \"build_new\" if none fits.")
                        _context_reset = True
                        continue
                    decision.template.name = "build_new"
                    _match = "build_new"
                if _match:
                    # By what the template IS (output kind, a storyboard step, model
                    # version, first-frame vs reference): a name that sounds right is
                    # not enough. Not for a template the user named themselves.
                    from src.utils import template_pick as _tp
                    _unfit = _tp.reject_reason(_match, user_input,
                                               _tp.names_template(user_input, _match))
                    if _unfit:
                        if _bad_tmpl_retries < self._MAX_BAD_TEMPLATE_RETRIES:
                            _bad_tmpl_retries += 1
                            last_error = (
                                f"Template '{_match}' does not do what the request asks: {_unfit}. "
                                f"Choose a template that does (the catalog marks the ones that "
                                f"cannot), or \"build_new\" if none fits.")
                            if self._verbose:
                                print(f"pipeline: template '{_match}' rejected by fit check ({_unfit}); retrying.")
                            _context_reset = True
                            continue
                        decision.template.name = "build_new"
                        _match = "build_new"
                if _match is None:
                    if _bad_tmpl_retries < self._MAX_BAD_TEMPLATE_RETRIES:
                        _bad_tmpl_retries += 1
                        _suggest = ", ".join(self._closest_catalog_names(_tname))
                        last_error = (
                            f"Template '{_tname}' does not exist. Choose an EXACT name "
                            f"from get_workflow_catalog. Closest available: {_suggest}. "
                            f"If none genuinely fit, set template.name to \"build_new\".")
                        if self._verbose:
                            print(f"pipeline: rejected hallucinated template '{_tname}' "
                                  f"({_bad_tmpl_retries}/{self._MAX_BAD_TEMPLATE_RETRIES}); retrying.")
                        _context_reset = True
                        continue
                    if self._verbose:
                        print(f"pipeline: template '{_tname}' unresolved after retries — "
                              f"falling back to build_new.")
                    decision.template.name = "build_new"
                elif _match != _tname:
                    if self._verbose:
                        print(f"pipeline: snapped template '{_tname}' → '{_match}'.")
                    decision.template.name = _match

            # Assemble the full briefing: merge the decision with the deterministic
            # scaffold (which owns node bindings + runs check_model). Missing-model
            # blockers surface here.
            briefing = self._assemble_briefing(decision, staged_inputs)

            # Deterministic download+rerun: if the scaffold flagged a named missing
            # model, resolve it on HF and fetch it into ComfyUI's extra model path,
            # then retry. Once per request; a no-op when downloads are disabled.
            if briefing.status == "blocked" and not _downloaded and any(
                    isinstance(b, str) and b.strip() for b in (briefing.blockers or [])):
                _downloaded = True
                if self._attempt_model_downloads(briefing.blockers or []):
                    _context_reset = True
                    last_error = ("The previously-missing model(s) have now been "
                                  "downloaded and are available. Reassess and return your "
                                  "template + prompt decision with status='ready'.")
                    if self._verbose:
                        print("pipeline: downloaded missing model(s); retrying researcher.")
                    continue

            raw_json = briefing.model_dump_json(indent=2)
            if self._verbose:
                if attempt > 0:
                    print(f"pipeline: Brainbriefing recovered after {attempt} retry(ies).")
                print(
                    f"pipeline: Brainbriefing OK ({label}) — "
                    f"status={briefing.status}, task={briefing.task.description!r}, "
                    f"template={briefing.template.name!r}"
                )
            log_agent_messages("RESEARCHER", list(researcher.messages))
            self._record_agent_usage(researcher, _researcher_snap)
            yield {"_researcher_done": True, "raw_json": raw_json, "error": None, "researcher_output": raw_json}
            return

        log_agent_messages("RESEARCHER", list(researcher.messages))
        self._record_agent_usage(researcher, _researcher_snap)
        yield {
            "_researcher_done": True,
            "raw_json": None,
            "error": (
                f"Brainbriefing validation failed after {1 + self._MAX_RESEARCHER_RETRIES} attempts: "
                f"{last_error}"
            ),
            "researcher_output": "",
        }

    def _researcher_blocked_question(self, raw_json: str | None) -> str | None:
        """Return a user-facing question string if the brainbriefing status is 'blocked', else None."""
        if not raw_json:
            return None
        try:
            data = json.loads(raw_json)
            if data.get("status") == "blocked":
                blockers = data.get("blockers") or []
                if blockers:
                    items = "\n".join(f"- {b}" for b in blockers)
                    return f"I need a bit more information before I can proceed:\n\n{items}"
                return "I need more information before I can continue."
        except Exception:
            pass
        return None


    def _build_qa_feedback_prompt(
        self,
        original_brain_prompt: str,
        user_text: str,
        qa_fail_event: dict,
    ) -> str:
        """Build a Brain retry prompt that incorporates Vision QA failure verdicts as feedback.

        Instructs the Brain to revise the workflow or prompt parameters to better
        satisfy the user's original request, using the QA agent's verdict as guidance.
        """
        fail_details: list[dict] = qa_fail_event.get("fail_details", [])
        verdict_lines = "\n".join(
            f"  - {Path(d['path']).name}: {d['verdict']}" for d in fail_details
        )
        return (
            f"The Vision QA agent reviewed the previous output and determined it did NOT "
            f"meet the user's original request.\n\n"
            f"**User's original request:** {user_text}\n\n"
            f"**QA verdicts:**\n{verdict_lines}\n\n"
            f"Please revise the workflow or the prompt parameters to address these issues "
            f"and better satisfy the user's original request. "
            f"Keep the same workflow template and input images unless the QA verdict clearly "
            f"indicates a fundamentally different approach is needed. "
            f"Call `signal_workflow_ready(workflow_path)` when the revised workflow is ready.\n\n"
            f"--- Original Brainbriefing ---\n\n{original_brain_prompt}"
        )

    def _expand_variations(
        self,
        workflow_paths: list[str],
        brainbriefing_json: str,
    ) -> list[str]:
        """Replace the base workflow list with per-variation copies when applicable.

        Conditions to activate:
        - Exactly **one** base workflow was signalled (the Brain's normal output
          in variations mode).
        - The brainbriefing has ``variations: true`` and ``count_iter > 1``.
        - ``positive_prompt_node_id`` is set so the pipeline knows which node
          to patch with each variation prompt.
        - ``output_workflows/multiprompt.json`` exists (written by image-batch skill).

        When all conditions are met the single base workflow path is expanded to
        N paths (one per prompt in multiprompt.json).  If any condition fails the
        original list is returned unchanged so the executor still runs normally.
        """
        if not workflow_paths:
            return workflow_paths

        try:
            briefing: dict = json.loads(brainbriefing_json) if brainbriefing_json else {}
        except Exception:
            briefing = {}

        if not (briefing.get("variations") and briefing.get("count_iter", 1) > 1):
            return workflow_paths

        node_id = briefing.get("positive_prompt_node_id")
        if not node_id:
            if self._verbose:
                print("pipeline: variations=true but positive_prompt_node_id is missing — "
                      "skipping multiprompt expansion.")
            return workflow_paths

        if not _MULTIPROMPT_PATH.exists():
            if self._verbose:
                print("pipeline: variations=true but multiprompt.json not found — "
                      "running base workflow as-is.")
            return workflow_paths

        # Real prompt slot for this node ("prompt" for API/partner nodes, else
        # "text"), taken from the briefing's deterministic prompt_nodes trace so a
        # batched API workflow's per-variation prompts don't get spliced into a
        # non-existent "text" field.
        pos_slot = next(
            (pn.get("slot", "text") for pn in (briefing.get("prompt_nodes") or [])
             if str(pn.get("node_id")) == str(node_id) and pn.get("role") == "positive"),
            "text",
        )

        # Use only the first base workflow (Brain should signal exactly one)
        base_path = workflow_paths[0]
        expanded = _apply_multiprompt_variations(
            base_path,
            node_id,
            slot=pos_slot,
            verbose=self._verbose,
        )
        if self._verbose and len(expanded) > 1:
            print(f"pipeline: Variation expansion: 1 base → {len(expanded)} workflows.")
        return expanded

# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def create_pipeline(
    *,
    researcher_llm: str | None = None,
    researcher_ollama_model: str | None = None,
    researcher_anthropic_model: str | None = None,
    planner_llm: str | None = None,
    planner_ollama_model: str | None = None,
    planner_anthropic_model: str | None = None,
    orchestrator_llm: str | None = None,
    verbose: bool = True,
    info_context: dict | None = None,
    session_id: str = "default",
) -> Pipeline:
    """Create and return a ready-to-use free-agent Pipeline.

    All arguments are optional; each falls back to environment variables,
    then to hard-coded defaults.

    Researcher defaults:
        RESEARCHER_LLM          = ollama
        RESEARCHER_OLLAMA_MODEL = qwen3-coder:32b
        RESEARCHER_ANTHROPIC_MODEL (if llm=claude)

    Planner defaults:
        PLANNER_LLM             = (reads llm.pipeline.planner from settings.json)
        PLANNER_OLLAMA_MODEL    = (model from settings, then llm.pipeline.llm_functions)
        PLANNER_ANTHROPIC_MODEL (if llm=claude)

    Args:
        researcher_llm: LLM backend for the Researcher (``'ollama'`` or ``'claude'``).
        researcher_ollama_model: Ollama model override for the Researcher.
        researcher_anthropic_model: Anthropic model override for the Researcher.
        planner_llm: LLM backend for the Planner agent (``'ollama'`` or ``'claude'``).
        planner_ollama_model: Ollama model override for the Planner agent.
        planner_anthropic_model: Anthropic model override for the Planner agent.
        orchestrator_llm: LLM backend for the Orchestrator.
        verbose: Print stage-transition log lines (default True).
    """
    researcher = create_query_templates_agent(
        llm=researcher_llm,
        ollama_model=researcher_ollama_model,
        anthropic_model=researcher_anthropic_model,
    )
    info_agent = create_info_agent()
    planner_agent = create_planner_agent(
        llm=planner_llm,
        ollama_model=planner_ollama_model,
        anthropic_model=planner_anthropic_model,
    )
    scout_agent = create_search_web_agent()
    pipeline = Pipeline(
        researcher,
        info_agent=info_agent,
        planner_agent=planner_agent,
        scout_agent=scout_agent,
        verbose=verbose,
        info_context=info_context,
        session_id=session_id,
    )
    # Build the orchestrator with the pipeline's delegation tools appended, then
    # wire it (and its live AgentSkills plugin) into the pipeline.
    orchestrator = create_orchestrator_agent(
        llm=orchestrator_llm,
        extra_tools=pipeline._delegation_tools,
    )
    pipeline.set_orchestrator(orchestrator)
    return pipeline
