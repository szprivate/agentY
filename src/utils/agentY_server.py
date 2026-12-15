"""
agentY bridge + chat host — runs on localhost:5000.

This is the backend for the **ComfyUI-native agentY chat UI** (the sidebar
custom-node panel in the separate ``agentY-comfyuiConnect`` repo). It replaces the
Chainlit GUI: the pipeline runs here, conversations persist to a local SQLite
store (:mod:`src.utils.conversation_store`), and — crucially — generated media is
**not** streamed back as inline images. Instead the executor's output files are
staged into ComfyUI's input directory and announced to the frontend, which drops
an image / video loader node onto the open ComfyUI graph — a VHS ``(Path)``
loader pointed at the original file where that node pack is installed, otherwise
a ``LoadImage`` naming the staged copy. Only the agent's *text* flows into the
chat.

Endpoints
---------
Chat UI
    GET  /agentY/health
    GET  /agentY/commands                     slash-command list (for the popup)
    GET  /agentY/threads                       list saved conversations
    POST /agentY/threads                       create a thread            -> {id}
    GET  /agentY/threads/<id>                   thread messages + gallery
    DELETE /agentY/threads/<id>                 delete a thread (409 while a turn runs)
    GET  /agentY/threads?detail=1               ... with size and first-message preview
    GET  /agentY/threads/search?q=              title + message-content search
    POST /agentY/threads/<id>/rename            {title}
    POST /agentY/threads/delete                 {ids} bulk; running ones skipped
    POST /agentY/threads/clear                  delete all (keep ?current)
    POST /agentY/upload                         multipart image attachment -> {path}
    POST /agentY/chat        (SSE)              stream a turn; body {thread_id,message,image_paths}
    POST /agentY/reply                          answer an interactive ask  {request_id,text}
    POST /agentY/interject                      speak into a RUNNING turn  {request_id,text,urgent}

Viewers (self-contained HTML pages served here so they fetch same-origin)
    GET  /agentY/log_viewer                     message-history log viewer page
    GET  /agentY/message_history                raw message-history log feed
    POST /agentY/message_history/clear          purge the entire history log
    GET  /agentY/project_memory_viewer          project-memory editor page
    GET  /agentY/project_memory                 list project facts -> {entries}
    POST /agentY/project_memory/delete          forget selected      {names}
    GET  /agentY/memory_viewer                  long-term-memory viewer page
    GET  /agentY/rate                           rating page (picks for the fitness fit)
    GET  /agentY/memory                          list stored long-term memories -> {memories}
    POST /agentY/memory/update                   edit one memory      {id,text}
    POST /agentY/memory/delete                   delete selected      {ids}
    POST /agentY/memory/clear                    purge all memory

Legacy ComfyUI -> agent image-review bridge (kept)
    GET  /agentY/pending_previews
    POST /agentY/review
    GET  /agentY/node_responses
"""

from __future__ import annotations

import asyncio
from agenty_core.dashscope_endpoints import DEFAULT_BASE_URL as _DASHSCOPE_DEFAULT_URL  # noqa: E402
import json
import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from src.utils import conversation_store as cs
from src.utils import status_bus
from src.utils import notify_bus
from src.utils import media_sink
from src.utils import interject_bus
from agenty_core.utils import turn_scope
from src.utils.pipeline_pool import ConversationBusy, PipelinePool, PoolTimeout
from src.utils import turn_bus
from src.utils import canvas_target
from src.utils import canvas_ack
from src.utils import server_mode as _server_mode
from src.utils import turn_watchdog as _wd
from src.utils.media_loaders import candidates as _loader_candidates
from src.utils.models import AgentSession

logger = logging.getLogger("agentY.server")

# ── In-memory state ───────────────────────────────────────────────────────────

_lock = threading.Lock()
_pending_previews: dict[str, dict] = {}
_node_responses: dict[str, str] = {}       # node_id (str) -> accumulated agent text
_agent_ref = None                          # the pipeline built at start (the pool's first)
# One pipeline per conversation running at the same time (src/utils/pipeline_pool.py).
# A turn takes one for its length and gives it back; _agent_ref stays the first,
# for the callers that only ever meant "the pipeline".
_pool: PipelinePool | None = None

# Identifies THIS host process, handed out by /agentY/health. The sidebar remembers
# the last one it saw, so a host that was restarted is recognised as a *different*
# process even when the panel never observed the gap — a backgrounded ComfyUI tab
# throttles its heartbeat to about one tick a minute, which is easily long enough
# to miss a whole restart.
_BOOT_ID = uuid.uuid4().hex[:12]
_BOOT_TIME = time.time()

# Live brain-history cache keyed by thread, so switching threads inside a running
# app restores the exact Brain messages (which may contain image bytes that don't
# JSON-serialise). Durable state (agent_session, summaries, gallery) lives in the
# SQLite store for cross-restart resume.
_thread_brain_cache: dict[str, list] = {}

# Pending interactive asks: request_id -> (event_loop, asyncio.Queue). The SSE
# generator's async task awaits the queue; POST /agentY/reply feeds it thread-safely.
_reply_lock = threading.Lock()
_reply_registry: dict[str, tuple] = {}
# Active pipeline runs: request_id -> {"loop", "task"}. POST /agentY/stop cancels
# the task (halting the agent loop) and interrupts any running ComfyUI job.
_run_registry: dict[str, dict] = {}


# ── The canvas, for a turn that has no browser behind it ──────────────────────
#
# The graph reaches the agent because the PANEL captures it and posts it with the
# message. A turn asked for from Slack has no browser round-trip, so it arrived
# with no graph, no hooks and no selection — and every canvas tool answered "no
# on-canvas graph is loaded this turn", which reads as the agent refusing to look
# at a workflow that is plainly open.
#
# So the host asks for one. A flag rides out on /agentY/health (polled every 5s
# by the panel's heartbeat), the panel posts the same payload it would send with
# a message, and the snapshot is cached here. Kept with the time it was taken:
# a graph presented as current when it is four minutes old is the kind of wrong
# that costs a run rather than a sentence.
_canvas_lock = threading.Lock()
_canvas_cache: dict = {}          # {prompt, hooks, selection, ts}
_canvas_wanted_until = 0.0        # a request is outstanding until this time (legacy: any panel)
_CANVAS_REQUEST_TTL = 30.0        # stop asking if nobody answers
_CANVAS_WAIT = 8.0                # how long a Slack turn waits for a fresh one
_CANVAS_FRESH = 20.0              # newer than this and it is worth using as-is
_CANVAS_STALE = 180.0             # older than this and it is not worth trusting


_canvas_by_client: dict = {}      # client id -> the same snapshot, from that panel only
_canvas_wanted_by: dict = {}      # client id -> a request for ITS graph is outstanding until


def canvas_wanted(client: str = "") -> bool:
    """Whether the panel *client* should post its graph on the next heartbeat.

    With no client: whether any request is outstanding (the old, panel-agnostic
    flag, which an older panel still polls).
    """
    now = time.time()
    with _canvas_lock:
        if client:
            return now < _canvas_wanted_by.get(str(client), 0.0)
        return now < _canvas_wanted_until or any(now < t for t in _canvas_wanted_by.values())


def remember_canvas(prompt, hooks, selection, client: str = "",
                    history_selection=None, viewer_state=None) -> None:
    """Cache what the panel says is on screen right now (under its client id, when
    it sent one), with what is picked in a history panel and what the viewer shows."""
    global _canvas_wanted_until
    snap = {
        "prompt": prompt if isinstance(prompt, dict) else None,
        "hooks": [h for h in (hooks or []) if isinstance(h, dict)],
        "selection": [n for n in (selection or []) if isinstance(n, dict)],
        "history_selection": history_selection if isinstance(history_selection, dict) else None,
        "viewer_state": viewer_state if isinstance(viewer_state, dict) else None,
        "ts": time.time(),
    }
    client = str(client or "")
    with _canvas_lock:
        if client:
            if len(_canvas_by_client) > 64:
                _canvas_by_client.clear()
            _canvas_by_client[client] = dict(snap)
            _canvas_wanted_by.pop(client, None)
        else:
            _canvas_cache.update(snap)
            _canvas_wanted_until = 0.0


def request_canvas(wait: float = _CANVAS_WAIT, thread_id=None, target=None) -> dict:
    """Ask a panel for its live graph and wait briefly for it.

    With *thread_id* (every turn that has no browser of its own), the panel is the
    one *target* names (see :mod:`src.utils.canvas_target`; default: a panel that
    is showing that conversation) and nobody else's graph is ever returned: no
    such panel is an empty answer, and the turn runs with no canvas. Without it,
    the legacy panel-agnostic ask (kept for callers that only read).

    Returns the snapshot (possibly a stale one, possibly empty), with the panel's
    ``client`` id in it when it came from one. Never raises and never blocks for
    long: a turn that cannot see the canvas is worth running anyway - it just
    has to be told what it is looking at.
    """
    global _canvas_wanted_until
    if _server_mode.headless():
        return {}                     # no page to ask: do not wait for one
    client = ""
    if thread_id is not None or target is not None:
        client = canvas_target.resolve(target, str(thread_id or ""))
        if not client:
            logger.info("canvas: no panel for target %r in %s (%s)", target or "conversation",
                        thread_id, canvas_target.why_none(target, str(thread_id or "")))
            return {}
    with _canvas_lock:
        cache = _canvas_by_client.get(client, {}) if client else _canvas_cache
        before = cache.get("ts", 0.0)
        if before and time.time() - before < _CANVAS_FRESH:
            return {**cache, **({"client": client} if client else {})}   # just sent: do not wait
        if client:
            _canvas_wanted_by[client] = time.time() + _CANVAS_REQUEST_TTL
        else:
            _canvas_wanted_until = time.time() + _CANVAS_REQUEST_TTL
    deadline = time.time() + max(0.0, wait)
    while time.time() < deadline:
        time.sleep(0.25)
        with _canvas_lock:
            cache = _canvas_by_client.get(client, {}) if client else _canvas_cache
            if cache.get("ts", 0.0) > before:
                return {**cache, **({"client": client} if client else {})}
    with _canvas_lock:
        cache = _canvas_by_client.get(client, {}) if client else _canvas_cache
        stale = dict(cache)
    age = time.time() - stale.get("ts", 0.0) if stale.get("ts") else None
    if age is None or age > _CANVAS_STALE:
        # Nobody answered and what we have is old. A graph handed over as
        # current when it is minutes out of date is worse than none: the agent
        # edits nodes that have moved, or reports on a workflow you closed. With
        # nothing, the canvas tools say so and the agent can ask.
        logger.info("slack: no usable canvas snapshot (age %s)",
                    "none" if age is None else f"{age:.0f}s")
        return {}
    if client:
        stale["client"] = client
    return stale


# Which panel each running non-panel turn edits: request id -> client id. A turn
# with no entry has no canvas; its canvas patches go nowhere (see run_stream).
_turn_canvas: dict = {}


def canvas_provider_for(thread_id: str, target=None):
    """A ``canvas_provider`` for a turn in *thread_id* that has no browser of its
    own: the graph of the panel *target* names, nobody else's."""
    def _provide() -> dict:
        return request_canvas(thread_id=thread_id, target=target)
    _provide.thread_id = thread_id
    _provide.target = target
    return _provide


# ── Slash commands (mirrors the frontend popup list) ──────────────────────────

# The /help command points here (GitHub renders the guide with its images inline).
DOCS_URL = "https://github.com/szprivate/agentY/blob/main/docs/using-agentY.md"

SLASH_COMMANDS = [
    {"name": "/help",            "description": "Open the agentY usage guide in a new browser tab"},
    {"name": "/restart",         "description": "Restart the agent pipeline"},
    {"name": "/stop",            "description": "Stop and shut down the agent"},
    {"name": "/unload",          "description": "Unload Ollama models from VRAM"},
    {"name": "/clear_vram",      "description": "Clear ComfyUI GPU VRAM"},
    {"name": "/images",          "description": "List images generated in this thread (reference them by number)"},
    {"name": "/undo",            "description": "Undo the agent's last step in this conversation — its reply, its memory of it, and its canvas edits"},
    {"name": "/compact",         "description": "Shrink this conversation's history now: trim old tool output, summarise older turns (originals are archived)"},
    {"name": "/history",         "description": "Open the message-history log viewer"},
    {"name": "/memory",          "description": "Open the long-term memory viewer"},
    {"name": "/rate",            "description": "Open the rating page: pick the best of sibling renders"},
    {"name": "/project_memory", "description": "Inspect and forget what is remembered for THIS project"},
    {"name": "/costs",           "description": "Open the cost overview (token usage per model)"},
    {"name": "/clearhistory",    "description": "Delete all conversation history (keeps the current thread)"},
    {"name": "/switch_model",    "description": "Switch an agent's LLM — /switch_model <agent|all> <provider,model> (use 'all' for every agent)"},
    {"name": "/add_workflow",    "description": "Add a ComfyUI workflow — /add_workflow <path/to/workflow.json> OR /add_workflow canvas <name> for the graph open in the canvas"},
    {"name": "/resend",          "description": "Resend the first user message of the current thread"},
    {"name": "/remove_workflow", "description": "Remove a workflow by name — /remove_workflow <template_name>"},
]


# ── Media helpers ─────────────────────────────────────────────────────────────

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
# Same list as canvas_hooks.VID_EXTS and the collector node's own, so a file
# is the same kind of thing everywhere it is asked about.
_VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}

# Node classes the frontend will try (first one registered in ComfyUI wins) when
# it drops a loader onto the graph for a generated output. Which node, and which
# of `path`/`filename` belongs in it, are one decision — hence media_loaders. The
# staging copy still happens either way: it is the fallback when VHS is not
# installed, and other lookups lean on it.


class _NodeCandidates:
    """``.get(kind, [])`` over media_loaders.candidates: read when asked, so a
    loader chosen in Settings counts from the next result on."""

    @staticmethod
    def get(kind, default=None):
        return _loader_candidates(kind) or (default if default is not None else [])


_NODE_CANDIDATES = _NodeCandidates()


def _is_image_path(path: str) -> bool:
    return Path(path).suffix.lower() in _IMAGE_SUFFIXES


def _is_video_path(path: str) -> bool:
    return Path(path).suffix.lower() in _VIDEO_SUFFIXES


_AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}


def _is_audio_path(path: str) -> bool:
    return Path(path).suffix.lower() in _AUDIO_SUFFIXES


_MODEL_SUFFIXES = {".glb", ".gltf", ".obj", ".fbx", ".stl", ".usdz", ".ply", ".splat", ".spz", ".ksplat"}


def _drop_kind(path: str) -> str:
    """What a result is to the canvas: ``image`` / ``video``, which always have
    a loader, or ``audio`` / ``model`` when a loader was chosen for them in
    Settings (Load & save nodes). Anything else is a ``file``: named in the
    chat, not placed on the graph."""
    if _is_image_path(path):
        return "image"
    if _is_video_path(path):
        return "video"
    suffix = Path(path).suffix.lower()
    kind = "audio" if suffix in _AUDIO_SUFFIXES else "model" if suffix in _MODEL_SUFFIXES else ""
    return kind if kind and _NODE_CANDIDATES.get(kind, []) else "file"


# The canvas selection feeds the agent's inputs ONLY when the user asks for it
# (or on the very first turn). This keeps a selection that drifts over the course
# of a conversation from silently rebinding — or losing — the image input(s).
_CANVAS_INPUT_INTENT = re.compile(
    r"\b("
    r"select(ed|ion)?|highlight(ed)?|marked|"
    r"these\s+(nodes?|images?|photos?|pictures?|frames?|clips?|videos?|inputs?)|"
    r"this\s+(image|photo|picture|node|selection|frame|clip|video|input)|"
    r"the\s+selected|"
    r"(on|from|in)\s+(the\s+)?(canvas|graph)|"
    r"canvas\s+selection|"
    r"the\s+nodes?\s+i\b"
    r")\b",
    re.IGNORECASE,
)


def _message_wants_canvas_inputs(message: str) -> bool:
    """True when the user's message references the canvas selection as input —
    e.g. "the selected images", "these nodes", "from the canvas". Gates whether
    the CURRENT selection feeds the agent's inputs on this turn."""
    return bool(_CANVAS_INPUT_INTENT.search(message or ""))


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


_COMFY_INPUT_DIR: Path | None = None
_COMFY_INPUT_RESOLVED = False


def _comfy_input_dir() -> Path | None:
    """Resolve ComfyUI's --input-directory (cached), for staging outputs as node inputs.

    Order: parse ``--input-directory`` / ``--user-directory`` from ComfyUI's argv
    (``/system_stats``), else derive ``<base>/input`` from ``comfyui_user_dir`` in
    settings.json (``<base>/user/default`` → ``<base>/input``).
    """
    global _COMFY_INPUT_DIR, _COMFY_INPUT_RESOLVED
    if _COMFY_INPUT_RESOLVED:
        return _COMFY_INPUT_DIR
    _COMFY_INPUT_RESOLVED = True
    # 1. From ComfyUI argv.
    try:
        from agenty_core.utils.comfyui_client import get_client, parse_argv_dir_flag
        stats = get_client().get("/system_stats")
        argv = stats.get("system", {}).get("argv", []) if isinstance(stats, dict) else []
        d = parse_argv_dir_flag(argv, "--input-directory")
        if d:
            _COMFY_INPUT_DIR = Path(d).resolve()
            return _COMFY_INPUT_DIR
        u = parse_argv_dir_flag(argv, "--user-directory")
        if u:
            base = Path(u).resolve().parent.parent  # <base>/user/default -> <base>
            cand = base / "input"
            if cand.exists():
                _COMFY_INPUT_DIR = cand
                return _COMFY_INPUT_DIR
    except Exception as exc:
        logger.debug("input-dir resolve via argv failed: %s", exc)
    # 2. Derive from settings comfyui_user_dir.
    try:
        from src.utils.settings import load_settings
        ud = load_settings().get("comfyui_user_dir")
        if ud:
            base = Path(ud).parent.parent
            cand = base / "input"
            if cand.exists():
                _COMFY_INPUT_DIR = cand
    except Exception as exc:
        logger.debug("input-dir resolve via settings failed: %s", exc)
    return _COMFY_INPUT_DIR


def _effective_comfyui_user_dir() -> str | None:
    """The live ComfyUI --user-directory (from /system_stats argv), or None.

    Used so the settings UI shows the directory ComfyUI was actually launched
    with, rather than the static fallback in settings.json.
    """
    try:
        from agenty_core.utils.comfyui_client import get_client, parse_argv_dir_flag
        stats = get_client().get("/system_stats")
        argv = stats.get("system", {}).get("argv", []) if isinstance(stats, dict) else []
        d = parse_argv_dir_flag(argv, "--user-directory")
        if d:
            return str(Path(d).resolve())
    except Exception as exc:
        logger.debug("effective user-dir resolve failed: %s", exc)
    return None


def _canvas_switch(env_var: str, setting: str) -> bool:
    """An on-by-default canvas switch: env var if it says anything, else settings.

    Unreadable settings mean ON. Failing closed here would silently withdraw a
    feature rather than protect anything, and a canvas that quietly stopped
    receiving results looks like a broken agent, not a setting.
    """
    if _server_mode.headless():
        return False                  # a canvas switch means nothing without a canvas
    env = os.environ.get(env_var, "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    try:
        from src.agent import _load_settings
        return bool((_load_settings() or {}).get(setting, True))
    except Exception:  # noqa: BLE001
        return True


def _drop_outputs_into_canvas() -> bool:
    """Should a finished image/video be dropped onto the canvas as a loader node?

    Decided here rather than in the panel so one answer covers every route a
    result can arrive by — a turn's own stream, a background Magnific completion,
    a Slack-driven run watched from the sidebar. A browser-side toggle would have
    to be repeated in each of them, and would disagree with itself the moment one
    was missed.
    """
    return _canvas_switch("AGENTY_CANVAS_DROP", "drop_outputs_into_canvas")


def _show_outputs_in_panel() -> bool:
    """Should a finished image/video also be shown in the chat panel, numbered?

    The number is the one the agent knows the file by (the conversation's output
    list, src/utils/conversation_store.py), so "use image 3" means the picture
    with a 3 on it. Decided by the host for the same reason as the canvas drop:
    one answer for every route a result arrives by.
    """
    return _canvas_switch("AGENTY_PANEL_OUTPUTS", "show_outputs_in_panel")


def _place_text_nodes_on_canvas() -> bool:
    """Should a TEXT hook's answer also be placed as an "agentY text" node?

    Same reasoning as the switch above, and the same place, so the two canvas
    switches cannot drift apart. What this one turns off is only the visible copy:
    the hook stays wired and the answer is still injected into the graph at run
    time, so a run downstream of the hook is unaffected either way.
    """
    return _canvas_switch("AGENTY_CANVAS_TEXT", "place_text_nodes_on_canvas")


def _duplicate_canvas_sources() -> bool:
    """When the agent wires new nodes to a loader on the canvas that is already in
    use (or that has no room beside it), copy the loader into free space and wire
    the new nodes to the copy, leaving the original and its wires alone?

    Off: the new nodes are wired to the loader itself, and still placed in free
    space. Same switch shape as the two above. Env: AGENTY_CANVAS_DUPLICATE (1/0).
    """
    return _canvas_switch("AGENTY_CANVAS_DUPLICATE", "duplicate_canvas_sources")


def _configure_shell_sandbox() -> None:
    """Tell agenty_core which folders and programs run_script may use here.

    agenty_core defaults to the checkout and a temp directory, because it is
    framework-agnostic and resolving ComfyUI's directories means an HTTP call it
    has no business making on every command. agentY knows them, so it says so
    once, at startup.

    Best-effort throughout: a ComfyUI that is not up yet costs the media folders,
    not the ability to start.
    """
    roots: list[str] = []
    try:
        from src.agent import _load_settings
        settings = _load_settings() or {}
        sec = settings.get("security") or {}
        extra_cmds = list(sec.get("shell_allowed_commands") or [])
        roots.extend(str(r) for r in (sec.get("shell_extra_roots") or []))
        for key in ("comfyui_models_dir", "output_dir", "output_workflows_dir"):
            value = str(settings.get(key) or "").strip()
            if value:
                roots.append(value)
    except Exception:  # noqa: BLE001
        extra_cmds = []

    try:
        from agenty_core.tools.comfyui import get_comfyui_dirs
        dirs = json.loads(get_comfyui_dirs())
        for key in ("input_dir", "output_dir", "user_dir", "base_dir", "comfyui_dir"):
            value = str(dirs.get(key) or "").strip()
            if value and value.lower() != "unknown":
                roots.append(value)
    except Exception as exc:  # noqa: BLE001
        logger.debug("ComfyUI directories not added to the shell sandbox: %s", exc)

    try:
        from agenty_core import sandbox
        sandbox.configure(executables=extra_cmds, roots=roots)
        logger.info("run_script sandbox: %d root(s), %d extra program(s)",
                    len(sandbox.allowed_roots()), len(extra_cmds))
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not configure the run_script sandbox: %s", exc)


def _output_role(path: str) -> tuple[str, bool]:
    """(what this output is FOR, whether the user named it themselves).

    Resolving it also freezes the role for this path and drops the sidecar beside
    it — see :mod:`src.utils.output_tags`. The second value gates the tag node the
    panel attaches: a role the *user* wrote in the hook's prompt is worth putting
    on their canvas; one derived from a directive is worth putting in a title.
    """
    try:
        from src.utils import output_tags
        return output_tags.role_for(path), bool(output_tags.meta_for(path).get("declared"))
    except Exception:  # noqa: BLE001
        return "", False


def _copy_sidecar(src: str, staged_name: str) -> None:
    """Give the staged copy its own record, so a canvas node can be traced back.

    A loader holds an input-relative filename and nothing else. Without a sidecar
    next to *that* file, the next turn looking at the node has no way from the
    name to what the thing is.
    """
    try:
        from src.utils.output_tags import read_sidecar, write_generator, write_sidecar
        in_dir = _comfy_input_dir()
        if in_dir is None:
            return
        try:        # the run's provenance is written on a background thread
            from src.utils import provenance_capture
            provenance_capture.wait(10.0)
        except Exception:  # noqa: BLE001
            pass
        rec = read_sidecar(src)
        staged = in_dir / staged_name
        prov = rec.pop("provenance", None)
        gen = rec.pop("generator", None)
        if rec.get("role"):
            write_sidecar(staged, rec.pop("role"), **rec)
        if isinstance(gen, dict):
            write_generator(staged, gen)
        if isinstance(prov, dict):
            _copy_provenance(src, staged, prov)
    except Exception as exc:  # noqa: BLE001
        logger.debug("sidecar copy failed for %s: %s", staged_name, exc)


def _copy_provenance(src, staged: Path, prov: dict) -> None:
    """The staged copy keeps the graph that made the original (``.prov.json.gz`` and the
    sidecar's ``provenance`` key, its ``graph_file`` renamed to match), so a shot
    dropped onto the canvas can still be recreated with changes."""
    from agenty_core.utils import provenance as pv
    src = Path(str(src))
    graph = pv.graph_file_of(src, prov)
    if not graph.is_file():
        return
    target = pv.graph_path(staged)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(graph, target)
    with pv.SIDECAR_LOCK:
        sc = pv.sidecar_path(staged)
        try:
            doc = json.loads(sc.read_text(encoding="utf-8")) if sc.is_file() else {}
        except (OSError, ValueError):
            doc = {}
        doc = doc if isinstance(doc, dict) else {}
        doc["provenance"] = {**prov, "graph_file": pv.graph_path(staged).name}
        pv.write_json(sc, doc)


def _staged_copy(path: str) -> str | None:
    """The copy of *path* already in ComfyUI's input dir, or a new one.

    Showing a picture again must not copy it again: staging gives a second copy
    a new name every time, and a run reviewed over ten rounds would leave ten of
    each file behind. Copies staged before :data:`STAGE_SUBFOLDER` lie at the
    top of the input dir and are still found there.
    """
    in_dir = _comfy_input_dir()
    if in_dir is not None:
        src = Path(path)
        for name in (f"{STAGE_SUBFOLDER}/{src.name}", src.name):
            try:
                have = in_dir / name
                if have.is_file():
                    a, b = src.stat(), have.stat()
                    if a.st_size == b.st_size and int(a.st_mtime) == int(b.st_mtime):
                        return name
            except OSError:
                pass
    return _stage_into_comfy_input(path)


# Where staged copies go: a folder of their own in ComfyUI's input dir. Every
# loader (LoadImage, LoadVideo, the VHS loaders, ...) lists the TOP of the input
# dir each time ComfyUI builds its node list, file by file - on a network drive
# that is seconds per loader, and the frontend's splash waits for all of them.
# Loaders read "agentY/<file>" all the same (as ComfyUI's own "pasted/<file>").
STAGE_SUBFOLDER = "agentY"


def _viewer_copy(path: str, staged: str | None) -> str | None:
    """The file the ComfyUI Image Viewer may open: it only reads inside ComfyUI's own
    folders, so a result agentY wrote elsewhere is shown from its staged copy."""
    in_dir = _comfy_input_dir()
    if staged and in_dir is not None and (in_dir / staged).is_file():
        return str(in_dir / staged)
    if in_dir is None:
        return None
    here = Path(path).resolve()
    for base in (in_dir, in_dir.parent / "output", in_dir.parent / "temp"):
        try:
            here.relative_to(base.resolve())
            return path
        except ValueError:
            continue
    return None


def _inside_comfy(path: str) -> bool:
    in_dir = _comfy_input_dir()
    if in_dir is None:
        return False
    here = Path(path).resolve()
    for base in (in_dir, in_dir.parent / "output", in_dir.parent / "temp"):
        try:
            here.relative_to(base.resolve())
            return True
        except ValueError:
            continue
    return False


def open_edit_in_viewer(film: str, otio: str = "", title: str = "") -> dict:
    """An edit render finished: load the film into the viewer and open its Edit
    panel on the cut. The viewer reads the ``.otio`` beside the film, and only
    inside ComfyUI's folders, so a film that lies elsewhere is copied there WITH
    its cut. Off with ``media_nodes.viewer_open_edit = false``. Never raises."""
    try:
        if not media_sink.open_edit_enabled():
            return {"skipped": "viewer_open_edit is off"}
        target = film
        if not _inside_comfy(film):
            in_dir = _comfy_input_dir()
            if in_dir is None:
                return {"skipped": "ComfyUI's folders are unknown"}
            import shutil
            dest = in_dir / STAGE_SUBFOLDER
            dest.mkdir(parents=True, exist_ok=True)
            target = str(dest / Path(film).name)
            shutil.copy2(film, target)
            if otio and Path(otio).is_file():
                shutil.copy2(otio, str(dest / Path(target).with_suffix(".otio").name))
        from agenty_core.tools.show_in_viewer import open_in_viewer
        res = open_in_viewer([target], group=title or "edit",
                             label="edit", focus=True, panel="edit")
        # The generic delivery must not push the same film again without the cut.
        media_sink.mark_viewer_sent(target)
        media_sink.take(film)
        return res
    except Exception as exc:  # noqa: BLE001 - a missing viewer never costs the render
        logger.info("could not open the edit in the viewer: %s", exc)
        return {"error": str(exc)}


def _deliver_atlas_render(path: str) -> None:
    """A finished viewer-asked Atlas render, with no turn around it: staged for ComfyUI, announced on the
    notification bus (a loader node on the canvas + a toast) and sent to the viewer's agentY group."""
    try:
        staged = _stage_into_comfy_input(path)
        media_sink.note(path, "Atlas")
        _deliver_elsewhere(path, "image", staged, "Atlas render", None, "atlas", "")
    except Exception as exc:  # noqa: BLE001 - delivery must never cost the render
        logger.warning("could not deliver the Atlas render %s: %s", path, exc)


_FARM_KINDS = {".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image", ".exr": "image",
               ".tif": "image", ".tiff": "image", ".mp4": "video", ".webm": "video", ".mov": "video",
               ".gif": "video", ".glb": "model", ".ply": "model", ".wav": "audio", ".mp3": "audio", ".flac": "audio"}


def _deliver_farm_output(job: dict, task: dict, files: list) -> None:
    """A render that came back from the GPU farm (agenty_core.utils.gpu_pool): staged for ComfyUI and sent to
    the viewer's History under "Farm", like an Atlas render. No agent turn."""
    for path in files or []:
        kind = _FARM_KINDS.get(Path(path).suffix.lower(), "file")
        try:
            staged = _stage_into_comfy_input(path)
            media_sink.note(path, "Farm")
            _deliver_elsewhere(path, kind, staged, f"Farm: {job.get('name') or 'render'} #{int(task.get('i', 0)) + 1}",
                               None, "farm", "")
        except Exception as exc:  # noqa: BLE001 - delivery must never cost the render
            logger.warning("could not deliver the farm render %s: %s", path, exc)


def _deliver_mg_render(path: str) -> None:
    """A finished viewer-asked motion-graphics render, with no turn around it (see mg_render_jobs)."""
    try:
        staged = _stage_into_comfy_input(path)
        media_sink.note(path, "Motion")
        _deliver_elsewhere(path, "video", staged, "Motion graphics render", None, "motion", "")
    except Exception as exc:  # noqa: BLE001 - delivery must never cost the render
        logger.warning("could not deliver the motion render %s: %s", path, exc)


def _deliver_elsewhere(path: str, kind: str, staged: str | None, role: str,
                       index, origin: str, thread_id: str) -> None:
    """Everything a turn's ``output`` event does not do on its own.

    * The viewer: a file that came through no save node (an MCP render, a script's
      output, an edit render, a downloaded reference) was registered with
      :mod:`src.utils.media_sink`, which remembered its group; it is sent to the
      viewer's agentY group here, once, from its staged copy. A save node's own
      output has no such record and is already there.
    * The canvas, for a turn no page is streaming (a shot, a lead woken by its
      shots, a Slack turn): its ``output`` event only fed a queue nobody reads - a
      page watching that turn deliberately does not drop - so the file is announced
      on the notification bus, which the open panel polls, once per file.
    """
    try:
        intent = media_sink.take(path)
        if intent is not None and (kind in ("image", "video", "model", "audio") or _is_audio_path(path)):
            target = _viewer_copy(path, staged)
            if target:
                media_sink.push_to_viewer(target, intent.get("group", ""),
                                          intent.get("label", "") or Path(path).stem)
        if origin != "panel" and kind != "file" and media_sink.claim_drop(path):
            notify_bus.emit({"kind": "media", "output": {
                "kind": kind, "path": path, "filename": staged, "name": Path(path).name,
                "role": role, "role_declared": False,
                "node_candidates": _NODE_CANDIDATES.get(kind, []),
                "drop": _drop_outputs_into_canvas(),
                # Its number belongs to another conversation's list: no card here.
                "index": None, "show": False,
            }})
    except Exception as exc:  # noqa: BLE001 - delivery elsewhere must not cost the turn its output
        logger.warning("could not deliver %s to the viewer/canvas: %s", path, exc)


def _stage_into_comfy_input(path: str, subfolder: str = "") -> str | None:
    """Copy *path* into ComfyUI's input dir so a loader node can reference it.

    Returns the input-relative filename the node's widget should use
    (``agentY/<file>``), or None when the input dir can't be resolved (frontend
    then falls back to the absolute path for path-based loaders). *subfolder*:
    core's Load 3D lists ``input/3d``, so a model goes there and is named
    ``3d/<file>``; anything else goes to :data:`STAGE_SUBFOLDER`.
    """
    in_dir = _comfy_input_dir()
    if in_dir is None:
        return None
    subfolder = subfolder or STAGE_SUBFOLDER
    try:
        # Already in the input dir (a downloaded reference): named where it is.
        try:
            return Path(path).resolve().relative_to(in_dir.resolve()).as_posix()
        except ValueError:
            pass
        in_dir = in_dir / subfolder
        prefix = f"{subfolder}/" if subfolder else ""
        in_dir.mkdir(parents=True, exist_ok=True)
        src = Path(path)
        dest = in_dir / src.name
        if dest.resolve() == src.resolve():
            return prefix + src.name
        if dest.exists():
            dest = in_dir / f"{src.stem}_{uuid.uuid4().hex[:6]}{src.suffix}"
        shutil.copy2(src, dest)
        return prefix + dest.name
    except Exception as exc:
        logger.warning("could not stage %s into ComfyUI input: %s", path, exc)
        return None


# ── Magnific background auto-drop (async creation → canvas) ────────────────────

_CT_EXT = {
    "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
    "image/gif": ".gif", "image/avif": ".avif", "image/bmp": ".bmp",
    "image/tiff": ".tiff", "video/mp4": ".mp4", "video/webm": ".webm",
    "video/quicktime": ".mov", "video/x-matroska": ".mkv",
}


def _asset_ext(url: str, content_type: str, kind_hint: str = "") -> str:
    """Pick a file extension from the URL path, then Content-Type, then kind."""
    from urllib.parse import urlparse
    suf = Path(urlparse(url).path).suffix.lower()
    if suf in _IMAGE_SUFFIXES or suf in _VIDEO_SUFFIXES:
        return suf
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if ct in _CT_EXT:
        return _CT_EXT[ct]
    return ".mp4" if kind_hint == "video" else ".png"


def _download_url_to(url: str, dest_dir: Path, stem: str, kind_hint: str = "") -> Path | None:
    """Stream a remote asset to *dest_dir* (extension inferred). Returns the saved
    path, or None on failure."""
    import requests  # noqa: PLC0415
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            ext = _asset_ext(url, r.headers.get("content-type", ""), kind_hint)
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", stem)[:40] or "magnific"
            dest = dest_dir / f"{safe}_{uuid.uuid4().hex[:8]}{ext}"
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
        return dest
    except Exception as exc:  # noqa: BLE001
        logger.warning("magnific: download failed (%s): %s", url, exc)
        return None


def _handle_magnific_complete(identifier: str, asset_url: str, kind: str,
                              meta: dict) -> dict | None:
    """Download a finished Magnific asset, stage it into ComfyUI's input dir, and
    return the drop payload the sidebar's ``injectNode`` consumes. Runs in the
    watcher's background thread (see :mod:`src.utils.magnific_watch`)."""
    dest_dir = _project_root() / "output_images" / "magnific"
    path = _download_url_to(asset_url, dest_dir, f"magnific_{identifier}", kind)
    if path is None:
        return None
    p = str(path)
    real_kind = "video" if _is_video_path(p) else "image" if _is_image_path(p) else (kind or "image")
    # What Magnific said of it (prompt, model, provider, credits, link) goes beside the file, and beside
    # its staged copy: the viewer's Dependencies tab tags it "magnific" + the model from there.
    creation = dict((meta or {}).get("creation") or {"service": "magnific", "identifier": identifier})
    creation.setdefault("web_url", (meta or {}).get("web_url", ""))
    try:
        from src.utils.output_tags import write_generator
        write_generator(p, creation)
    except Exception as exc:  # noqa: BLE001 - the record is never worth losing the result
        logger.debug("magnific sidecar failed for %s: %s", p, exc)
    staged = _stage_into_comfy_input(p) if real_kind in ("image", "video") else None
    if staged:
        try:
            in_dir = _comfy_input_dir()
            if in_dir is not None:
                write_generator(in_dir / staged, creation)
        except Exception as exc:  # noqa: BLE001
            logger.debug("magnific sidecar failed for the staged %s: %s", staged, exc)
    tid = (meta or {}).get("thread_id") or ""
    index = None
    if tid and real_kind in ("image", "video"):
        try:
            index = cs.add_gallery_image(tid, p, "")
        except Exception:  # noqa: BLE001
            pass
    return {
        "kind": real_kind,
        "path": p,
        "filename": staged,
        "name": path.name,
        "node_candidates": _NODE_CANDIDATES.get(real_kind, []),
        "web_url": (meta or {}).get("web_url", ""),
        # A background completion is still the agent putting a result on the
        # canvas, so it answers to the same setting. Asked here rather than
        # trusted from the turn that started it: this lands minutes later, and the
        # setting may have been changed in between.
        "drop": _drop_outputs_into_canvas(),
        "index": index, "show": _show_outputs_in_panel(),
    }


def _resolve_media_ref(value: str, kind: str = "") -> str | None:
    """Resolve a ComfyUI loader-node file reference to an absolute path.

    Handles the three shapes a Load Image / Load Video widget value can take:
      • an absolute path (e.g. a ``VHS_LoadVideoPath`` "video" widget),
      • an input-dir-relative filename, optionally ComfyUI-annotated with the
        source dir — ``"clip.png [input]"`` / ``"out.png [output]"`` / ``[temp]``
        (and possibly a ``subfolder/name`` prefix),
      • a plain filename already sitting in ComfyUI's input dir.

    Returns the resolved absolute path (as a string) or None when it can't be
    found on disk.
    """
    v = (value or "").strip().strip('"')
    if not v:
        return None
    m = re.match(r"^(?P<name>.*?)(?:\s*\[(?P<t>input|output|temp)\])?\s*$", v)
    name = (m.group("name").strip() if m else v) or v
    ann = (m.group("t") if m else None) or "input"

    p = Path(name)
    if p.is_absolute() and p.exists():
        return str(p.resolve())

    in_dir = _comfy_input_dir()
    bases: list[Path] = []
    if in_dir is not None:
        if ann == "output":
            bases.append(in_dir.parent / "output")
        elif ann == "temp":
            bases.append(in_dir.parent / "temp")
        else:
            bases.append(in_dir)
        if in_dir not in bases:
            bases.append(in_dir)  # always fall back to the input dir
    for base in bases:
        cand = base / name
        if cand.exists():
            return str(cand.resolve())
    # Last resort: interpret as cwd-relative.
    if p.exists():
        return str(p.resolve())
    return None


# agentY collector nodes (AgentYImageCollector) wired as hook anchors carry
# on-disk media paths in their ``files`` widget — plain node data, so the agent can
# see them with NO pre-run (unlike a runtime IMAGE batch, which exists only after a
# run). At most this many are embedded as vision blocks per turn to bound token
# cost; describe_hooks still lists every path so the agent can bind them all.
# Override with AGENTY_MAX_HOOK_IMAGES.
try:
    _MAX_HOOK_IMAGES = max(0, int(os.environ.get("AGENTY_MAX_HOOK_IMAGES", "6") or "6"))
except ValueError:
    _MAX_HOOK_IMAGES = 6


def _collector_hook_images(canvas_hooks: list) -> list[str]:
    """Resolved absolute paths of images held by ``AgentYImageCollector`` nodes
    wired as hook anchors (deduped, existing on disk). Read straight from widget
    data — no graph execution needed."""
    out: list[str] = []
    seen: set = set()
    for h in (canvas_hooks or []):
        if not isinstance(h, dict):
            continue
        for a in (h.get("anchors") or []):
            if not isinstance(a, dict) or str(a.get("type") or "") != "AgentYImageCollector":
                continue
            files = (a.get("widgets") or {}).get("files")
            if not isinstance(files, str):
                continue
            for line in files.splitlines():
                p = line.strip().strip('"')
                # The collector holds video as well since the two were merged, and
                # a .mp4 is not something to embed as a vision block. The agent
                # reads those with analyze_video from the path, which describe_hooks
                # lists either way.
                if not p or p in seen or not _is_image_path(p):
                    continue
                seen.add(p)
                resolved = _resolve_media_ref(p, "image")
                if resolved:
                    out.append(resolved)
    return out


def _tap_hook_tensors(canvas_prompt: dict, canvas_hooks: list,
                      image_paths: list[str]) -> list[str]:
    """Materialise hook anchors that carry a runtime tensor, before the turn runs.

    A loader wired into a hook names its file in its own widgets, so the agent can
    already see it. An anchor fed by anything else — a ``VAEDecode``, an upscaler,
    a mask op — has no file at all: its value exists only inside a run. This
    renders those wires to disk (see :mod:`src.utils.canvas_tap`), annotating the
    hook dicts in place so ``describe_hooks`` lists the paths, and returns the
    turn's image paths with the new images prepended for a vision-capable
    orchestrator. Videos are left out of the vision blocks — the agent reads them
    with ``analyze_video`` from the path in the hook block.
    """
    try:
        from src.utils.canvas_hooks import splice_hook_nodes
        from src.utils.canvas_tap import materialize_hook_tensors

        base, _removed = splice_hook_nodes(canvas_prompt, canvas_hooks)
        paths = materialize_hook_tensors(canvas_hooks, base, resolver=_resolve_media_ref,
                                         on_progress=status_bus.notify)
    except Exception as exc:  # noqa: BLE001 — a tap must never cost the user a turn
        logger.warning("hook tap: skipped (%s)", exc)
        return image_paths
    if not paths:
        return image_paths
    images = [p for p in paths if _is_image_path(p)]
    if not images or not _orchestrator_supports_vision():
        logger.info("hook tap: %d file(s) rendered; paths listed in the [CANVAS HOOKS] "
                    "block (not embedded as vision).", len(paths))
        return image_paths
    existing = set(image_paths)
    return [p for p in images[:_MAX_HOOK_IMAGES] if p not in existing] + image_paths


def _resolve_qa_briefing(canvas_hooks: list | None, thread_id: str):
    """The QA briefing in force for this turn, or None.

    Announces itself on the status bus when one is found: QA that switches on
    silently — spending a strong model's tokens and possibly re-rendering — is
    the kind of thing a user should never have to discover from the bill. That
    goes double when a live canvas node has just overridden a switch the user set
    to off, so the announcement says when it did.
    """
    try:
        from src.utils.qa import resolve_briefing
        briefing = resolve_briefing(hooks=canvas_hooks or [], thread_id=thread_id,
                                    resolver=_resolve_media_ref)
    except Exception as exc:  # noqa: BLE001 — QA must never cost the user a turn
        logger.warning("qa: could not resolve a briefing (%s) — running without QA", exc)
        return None
    if briefing:
        status_bus.notify(f"🔍 QA briefing active — {briefing.describe()}"
                          + _override_note(canvas_hooks))
        return briefing
    _warn_qa_is_off(canvas_hooks, thread_id)
    return None


def _qa_loop_render(thread_id: str, briefing, v=None, *, out_q=None) -> dict | None:
    """Judge a prompt-loop render against the QA briefing, once per version.

    QA normally runs inside agentY's executor, but in the prompt loop the PANEL
    queues the user's graph — the run never passes through agentY. So the panel
    starts a turn when its job lands (``loop_render`` on /agentY/chat) and the
    render is judged in that turn's setup; a turn the user starts judges any
    render the panel did not report (a tab closed while it ran). With *out_q*
    the QA agent's work is shown as a `[qa]` card on the turn's stream.
    """
    from src.utils import prompt_loop as pl
    emit = (lambda ev: out_q.put({"type": "tool", **ev})) if out_q is not None else None
    return pl.judge_version(thread_id, briefing, v, emit=emit)


def _loop_qa_followup(thread_id: str, v, verdict: dict | None, briefing) -> tuple[str, str]:
    """After an automatic render turn's QA: (instruction for the orchestrator, line).

    The instruction is empty when the orchestrator has nothing to do — the render
    passed, could not be judged, or the retry budget is spent — and the line then
    says why the loop stopped. A FAIL with budget left hands the QA agent's notes
    to the orchestrator, which writes the next version; that version is queued
    and judged when it lands, so this is the loop's only retry counter.
    """
    from src.utils import prompt_loop as pl
    from src.utils.qa import qa_settings
    if not verdict:
        return "", f"🔍 v{v}: no render found to judge."
    if verdict.get("error"):
        return "", f"🔍 v{v}: QA could not judge it ({verdict['error']})."
    if verdict.get("passed"):
        pl.reset_qa_retries(thread_id)
        return "", verdict.get("line") or f"🔍 QA v{v} — ✅ PASS"
    budget = getattr(briefing, "retry_budget", None)
    if budget is None:
        budget = qa_settings()["max_retries"]
    used = pl.qa_retries(thread_id)
    if used >= int(budget or 0):
        pl.reset_qa_retries(thread_id)
        return "", (f"{verdict.get('line') or f'🔍 QA v{v} — ❌ FAIL'}\n"
                    f"No automatic retries left ({budget} used) — over to you.")
    attempt = pl.bump_qa_retries(thread_id)
    from src.pipeline import _orch_partial
    missed = "\n".join(f"- {m}" for m in (verdict.get("missed") or [])) \
        or f"- {verdict.get('summary') or 'no notes given'}"
    text = (_orch_partial("prompt_loop_qa_retry")
            .replace("{v}", str(v)).replace("{missed}", missed)
            .replace("{attempt}", str(attempt)).replace("{budget}", str(budget)))
    return text, ""


def _override_note(canvas_hooks: list | None) -> str:
    """" (a live QA node overrides …)" when the canvas beat a switched-off setting.

    Spending a judge's tokens on a run where the user's own settings say QA is off
    is exactly right — they wired the node — but it must never be a surprise.
    """
    try:
        from src.utils.qa import briefing_from_hooks, qa_settings
        if qa_settings()["enabled"]:
            return ""
        if briefing_from_hooks(canvas_hooks or [], _resolve_media_ref) is None:
            return ""
    except Exception as exc:  # noqa: BLE001 — a status line must never cost a turn
        logger.warning("qa: could not tell whether the canvas overrode the switch (%s)", exc)
        return ""
    return (" (a live QA node on the canvas overrides Settings ▸ qa ▸ enabled; "
            "bypass or mute the node to stop it)")


def _warn_qa_is_off(canvas_hooks: list | None, thread_id: str) -> None:
    """Say so when a briefing exists but nothing is going to read it.

    ``resolve_briefing`` answers None for situations that look identical from
    here and are not: nobody wrote a briefing, a thread briefing is shelved by
    ``qa.enabled``, and — the only case that can still shelve a canvas node —
    ``AGENTY_QA`` force-disabling QA for the whole process. Silence used to cover
    all three, so a user who had just wired a QA node sat waiting for a check that
    was never going to come.
    """
    try:
        from src.utils.qa import (briefing_from_hooks, briefing_from_thread,
                                  qa_settings)
        cfg = qa_settings()
        if cfg["enabled"]:
            return  # genuinely nothing to judge against — silence is correct
        from_canvas = briefing_from_hooks(canvas_hooks or [], _resolve_media_ref)
        have = from_canvas or briefing_from_thread(thread_id)
    except Exception as exc:  # noqa: BLE001 — a warning must never cost a turn
        logger.warning("qa: could not check for a shelved briefing (%s)", exc)
        return
    if not have:
        return
    if from_canvas is not None:
        # A live node was overridden, which only `AGENTY_QA` can do. Name the
        # thing that actually did it — pointing at the settings switch here would
        # send the user to change something that is no longer in charge.
        status_bus.notify("⚠️ QA is force-disabled for this server process "
                          "(`AGENTY_QA` in the environment) — the QA node on this "
                          f"canvas ({have.describe()}) will NOT be checked, and it "
                          "cannot override that. Unset AGENTY_QA and restart.")
        return
    status_bus.notify("⚠️ QA is switched off (Settings ▸ qa ▸ enabled) — this "
                      f"conversation's briefing ({have.describe()}) will NOT be "
                      "checked. Switch it on, or wire a QA node into the canvas, "
                      "which overrides the setting.")


def _orchestrator_supports_vision() -> bool:
    """True when the configured orchestrator LLM can accept image content blocks.

    Collector images are embedded into the orchestrator's message as vision blocks
    only when it can actually process them — a text-only model (e.g.
    ``dashscope,qwen3.6-flash``) rejects image content with DashScope's
    "Unexpected item type in content." We can't probe the endpoint, so decide from
    the configured provider/model name, erring toward False (skip embedding — the
    paths are still listed for the agent, and the vision/video agents can read
    them on demand) unless the model is confidently multimodal.

    Resolved through ``role_model`` rather than by reading
    ``llm.pipeline.orchestrator`` directly: that key is only the first of three
    sources (env var, then the per-role pin, then the tier), so a model set the
    normal way — ``llm.tiers.orchestrator`` — left this reading an empty string
    and answering about a model nobody was running.
    """
    raw = _orchestrator_spec()
    if not raw:
        return False
    from src.utils.vision_capability import supports_vision
    return supports_vision(raw)


def _orchestrator_spec() -> str:
    """The ``'provider,model'`` the orchestrator runs this turn, or ``""``."""
    try:
        from src.agent import role_model
        # Same default as the factory in agent.py, so an unconfigured install is
        # judged on the model it will actually run, not on an empty string.
        raw = str(role_model("orchestrator", default="claude,claude-haiku-4-5",
                             env_var="ORCHESTRATOR_LLM") or "")
    except Exception:  # noqa: BLE001
        return ""
    # A model this conversation was moved to with switch_model(scope="conversation")
    # is what will read the images, whatever the settings say.
    try:
        from src.utils import model_routing
        raw = model_routing.conversation_spec() or raw
    except Exception:  # noqa: BLE001 - routing must never cost a turn
        pass
    return raw


# ── Content builder (text + attached images/videos -> Strands content blocks) ─

def _build_content(message: str, media_paths: list[str],
                   embed_images: bool | None = None) -> list | str:
    """Build a Strands-compatible content list from text + input media paths.

    Image paths are embedded as vision blocks (downsized to satisfy Claude's
    5 MB / 1568 px constraints) AND listed as file paths. Video paths are not
    embedded (they can't be sent inline) but ARE listed as file paths so the
    agent can wire them into a loader node — same effect as attaching them.

    Embedding is skipped when the orchestrator cannot read images. A text-only
    model rejects the whole request — DashScope answers "Unexpected item type in
    content." — and because the block stays in the message history, every later
    turn in that conversation is rejected too, which is why the symptom looks
    intermittent and why only a fresh conversation appeared to fix it. The paths
    are still listed either way, so the agent can wire them into a loader or hand
    them to the vision agent; it just cannot look at them itself.
    """
    if not media_paths:
        return message or "(no message)"
    if embed_images is None:
        embed_images = _orchestrator_supports_vision()

    from src.tools.image_handling import _detect_format, _MAX_IMAGE_BYTES
    from src.utils import vision_payload as _vision_payload
    _orch_spec = _orchestrator_spec() if embed_images else ""

    blocks: list = []
    img_valid: list[str] = []
    vid_valid: list[str] = []
    for path in media_paths:
        if _is_video_path(path):
            if os.path.exists(path):
                vid_valid.append(path)
            else:
                logger.warning("Input video not found: %s", path)
            continue
        if not embed_images:
            # Still an input the agent must use — just listed, not looked at.
            if os.path.exists(path):
                img_valid.append(path)
            else:
                logger.warning("Input image not found: %s", path)
            continue
        try:
            raw = Path(path).read_bytes()
            img_fmt = _detect_format(path) or "png"
            # JPEG and, for DashScope, a smaller edge: the PNGs this used to send
            # made DashScope time out fetching them (src/utils/vision_payload.py).
            image_bytes, img_fmt = _vision_payload.for_model(raw, img_fmt, _orch_spec)
            if len(image_bytes) > _MAX_IMAGE_BYTES:
                raise ValueError(f"Image still {len(image_bytes):,} bytes after downsize — skipping")
            blocks.append({"image": {"format": img_fmt, "source": {"bytes": image_bytes}}})
            img_valid.append(path)
        except Exception as exc:
            logger.warning("Could not load image %s: %s", path, exc)

    # img_valid counts even with nothing embedded: when the orchestrator is
    # text-only the images survive only as the path list below, and returning the
    # bare message here would silently drop the user's inputs altogether.
    if not blocks and not vid_valid and not img_valid:
        return message or "(no message)"

    path_lines = [f"  - {p}  [image, use this path for ComfyUI input]"
                  for p in img_valid if os.path.exists(p)]
    path_lines += [f"  - {p}  [video, use this path for ComfyUI input]" for p in vid_valid]
    paths_info = ("\n\nAttached input file paths (use these for ComfyUI):\n" + "\n".join(path_lines)
                  if path_lines else "")
    intro = message if message else "The user sent media for processing."
    blocks.insert(0, {"text": intro + paths_info})
    return blocks


# ── Pipeline state save / restore (per thread) ────────────────────────────────

def _memory_agent(pipeline):
    """Return the agent whose message history is this thread's durable memory.

    The free-agent orchestrator owns the whole turn and holds the multi-turn
    conversation, so it IS the per-thread memory that must be cleared/restored on
    every thread switch. (The old ``_free_agent`` gate + ``_assemble_workflow``
    fallback are dead — free-agent is the only path, ``_free_agent`` is never set,
    so this used to return ``None`` and the orchestrator's history was never scoped
    per conversation → it accumulated across every thread = cross-conversation
    bleed. Return the orchestrator directly so reset/restore/save actually target
    the live conversation.)
    """
    return getattr(pipeline, "_orchestrator_agent", None)


def _reset_pipeline_state(pipeline) -> None:
    """Wipe per-conversation state from the shared pipeline singleton."""
    agent = _memory_agent(pipeline)
    if agent is not None and hasattr(agent, "messages"):
        agent.messages.clear()
    existing = getattr(pipeline, "_session", None)
    sid = getattr(existing, "session_id", "default") if existing else "default"
    pipeline._session = AgentSession(session_id=sid)
    pipeline._last_brainbriefing_json = None
    pipeline._last_prior_summary = None


# Words that mean a command even without the slash. Convenient, and for most of
# them harmless — but two of them are also what a person says to a *paused run*.
_BARE_COMMANDS = {"restart", "stop", "unload", "clearhistory", "images", "resend",
                  "compact"}
# The answers to a review halt. `stop` there means "end this run at the hook";
# `stop` as a command means "shut the agent host down". They are not remotely the
# same request, and one of them was answering for the other: the panel tells the
# user in those very words to "say continue — or stop to end the run here", and
# the action-bar button sends exactly that.
_HALT_ANSWERS = {"stop", "continue"}


def _is_command(message: str, thread_id: str) -> bool:
    """Whether this message is a slash command rather than something to run.

    A typed `/command` always is. A bare word only is when it cannot be mistaken
    for an answer the user was just asked to give.
    """
    text = (message or "").strip()
    if text.startswith("/"):
        return True
    word = text.lower()
    if word not in _BARE_COMMANDS:
        return False
    if word in _HALT_ANSWERS and _halt_pending(thread_id):
        return False
    return True


def _halt_pending(thread_id: str) -> bool:
    """Is this thread stopped at a review hook, waiting to be told what to do?

    Read from the store rather than from the live pipeline, because the question
    is asked in the HTTP route — before the turn starts and before the pipeline
    has been restored to this thread. Any failure answers "no", which is the
    reading that leaves every command working as it always did.
    """
    try:
        st = cs.load_state(thread_id) or {}
        halt = ((st.get("agent_session") or {}).get("review_halt") or {})
        return bool(halt.get("hook_node_id"))
    except Exception:  # noqa: BLE001
        return False


def _scope_researcher(pipeline, thread_id: str) -> None:
    """Start the researcher afresh when the conversation changes.

    The primary researcher keeps its history from one prepare_workflow to the
    next - and nothing cleared it between conversations, so every request since
    the host started stayed in its context (night_20261029: CX15's research pass
    carried the briefings of all 30 cases before it, TC01 onwards). Within one
    conversation it keeps it, as before.
    """
    if getattr(pipeline, "_researcher_thread", None) == thread_id:
        return
    own = getattr(pipeline, "__dict__", {})
    # One leased by a turn still running (another conversation, at the same time)
    # is left alone: its history is that turn's working context.
    busy = [s[0] for s in (own.get("_researchers_busy") or []) if s]
    primary = getattr(pipeline, "_researcher", None)
    for agent in [primary] + [a for _of, a in (own.get("_researcher_spares") or [])]:
        msgs = getattr(agent, "messages", None)
        if isinstance(msgs, list) and not any(b is agent for b in busy):
            msgs.clear()
    if any(b is primary for b in busy):
        return                                  # cleared on the next switch instead
    try:
        pipeline._researcher_thread = thread_id
    except Exception:  # noqa: BLE001
        pass


def _restore_state(pipeline, thread_id: str) -> None:
    """Restore pipeline state for *thread_id* from the memory cache + SQLite store."""
    _await_compaction(thread_id)
    _reset_pipeline_state(pipeline)
    _scope_researcher(pipeline, thread_id)
    st = cs.load_state(thread_id)
    if st:
        if st.get("agent_session"):
            try:
                pipeline._session = AgentSession(**st["agent_session"])
            except Exception:
                pass
        pipeline._last_brainbriefing_json = st.get("last_brainbriefing")
        pipeline._last_prior_summary = st.get("last_prior_summary")
    # Scope memory to THIS conversation: the pipeline's session id becomes the
    # thread id, so the auto request-log is written and recalled per-conversation
    # (no bleed between threads). Curated learnings + explicit notes stay in the
    # global namespace and are still shared across conversations.
    try:
        pipeline._session.session_id = thread_id
    except Exception:
        pass
    # The conversation as the agent remembers it: this process's own copy first;
    # then the saved state, which is what survives a restart of the host; then,
    # for a conversation saved before there was any saved state, the transcript.
    # Without the last two, an old conversation resumed after a restart reached an
    # agent that had never heard of it.
    agent = _memory_agent(pipeline)
    if agent is not None and hasattr(agent, "messages"):
        from src.utils.brain_memory import choose_history
        cached = _thread_brain_cache.get(thread_id)
        saved = (st or {}).get("brain_messages")
        rows = None
        if cached is None and not saved:
            try:
                rows = (cs.get_thread(thread_id) or {}).get("messages", [])
            except Exception:  # noqa: BLE001
                rows = None
        history, source = choose_history(cached, saved, rows)
        if history:
            agent.messages[:] = history
            if source != "cache":
                logger.info("conversation %s: restored %d message(s) from the %s",
                            thread_id, len(history), source)
    # The model this conversation was moved to with switch_model(scope="conversation")
    # sits under the orchestrator again; one left by another conversation comes off.
    try:
        from src.utils import model_routing
        model_routing.sync_thread(getattr(pipeline, "_orchestrator_agent", None), thread_id)
    except Exception as exc:  # noqa: BLE001
        logger.debug("model routing: seat not synced: %s", exc)
    # Rebuild the generated-image gallery into the session so /images and
    # "use image 2" references work after a restart.
    sess = getattr(pipeline, "_session", None)
    if sess is not None:
        try:
            from src.utils.models import GeneratedImage
            gal = cs.get_gallery(thread_id)
            imgs = [
                # Its stored number, not its position among the files that are
                # still on disk: that is the number printed on it in the panel.
                GeneratedImage(index=int(g.get("idx") or i + 1), path=g["path"],
                               caption=g.get("caption", "") or "", turn=0)
                for i, g in enumerate(gal) if os.path.isfile(g["path"])
            ]
            if imgs:
                sess.generated_images = imgs
        except Exception as exc:
            logger.debug("gallery rebuild skipped: %s", exc)


# ── History compaction (src/utils/compaction.py) ─────────────────────────────
# Runs between turns, on the conversation's SAVED history — never on the live
# agent, which another conversation's turn may be using. The archive it writes
# first is what makes it safe: nothing a pass removes is gone.
_compaction_jobs: dict[str, threading.Thread] = {}
_compaction_lock = threading.Lock()


def _compact_thread(thread_id: str, force: bool = False):
    """Compact *thread_id*'s saved history. Returns the Result, or None if there
    was nothing to work on.

    *force* is `/compact`: the user asked, so it runs even with compaction
    switched off, and summarises older turns whatever the budget says. It also
    reads the history back from the saved state when this process has no copy —
    the first thing someone does after a restart may well be to compact.
    """
    from src.utils import compaction
    from src.utils.brain_memory import serialize_messages
    cfg = compaction.settings()
    if force:
        cfg = dict(cfg, history_budget_tokens=0)
    elif not cfg["enabled"]:
        return None
    history = _thread_brain_cache.get(thread_id)
    if not history and force:
        history = (cs.load_state(thread_id) or {}).get("brain_messages") or None
        if history:
            _thread_brain_cache[thread_id] = history
    if not history:
        return None
    res = compaction.compact(list(history), cfg)
    if not res.changed:
        return res
    compaction.archive(thread_id, res.archived, "/compact" if force else "between turns")
    # Only if no turn replaced the history while this ran (a turn waits for this
    # job before it starts, so this is a belt for the braces).
    if _thread_brain_cache.get(thread_id) is history:
        _thread_brain_cache[thread_id] = res.messages
        cs.update_brain_messages(thread_id, serialize_messages(res.messages))
        logger.info("conversation %s compacted — %s", thread_id, res.describe())
    else:
        res.discarded = True
    return res


def _compact_now(thread_id: str) -> list[dict]:
    """`/compact` — shrink this conversation's history now, and say what it did."""
    from src.utils import compaction
    _await_compaction(thread_id)            # a background pass may be mid-way
    try:
        res = _compact_thread(thread_id, force=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("/compact failed for %s: %s", thread_id, exc, exc_info=True)
        return [_sys(f"❌ Could not compact this conversation: {exc}")]
    if res is None:
        return [_sys("🗜️ Nothing to compact — this conversation has no history yet.")]
    if not res.changed:
        return [_sys(f"🗜️ Already compact — the history is about {res.after:,} tokens, with "
                     "nothing old enough to trim or summarise.")]
    if getattr(res, "discarded", False):
        return [_sys("🗜️ A turn changed this conversation while it was being compacted, so "
                     "the result was dropped. Try `/compact` again.")]
    safe = "".join(ch for ch in str(thread_id) if ch.isalnum() or ch in "-_")[:80]
    return [_sys(f"🗜️ Compacted — {res.describe()}.\n"
                 f"The original messages are kept in `memory/history_archive/{safe}.jsonl`. "
                 "This shrinks the history only; the agent's instructions and tool list "
                 "(the fixed part of every call) are unchanged.")]


def _schedule_compaction(thread_id: str) -> None:
    def work():
        try:
            _compact_thread(thread_id)
        except Exception as exc:  # noqa: BLE001 — never cost the conversation
            logger.warning("compaction failed for %s: %s", thread_id, exc)
    job = threading.Thread(target=work, name="agentY-compaction", daemon=True)
    with _compaction_lock:
        _compaction_jobs[thread_id] = job
    job.start()


def _await_compaction(thread_id: str, timeout: float = 15.0) -> None:
    """Let a compaction of *thread_id* finish before its next turn reads history."""
    with _compaction_lock:
        job = _compaction_jobs.pop(thread_id, None)
    if job is not None and job.is_alive():
        job.join(timeout=timeout)


def _save_state(pipeline, thread_id: str) -> None:
    """Snapshot pipeline state for *thread_id* (memory cache + durable SQLite)."""
    agent = _memory_agent(pipeline)
    brain = None
    if agent is not None and hasattr(agent, "messages"):
        _thread_brain_cache[thread_id] = list(agent.messages)
        try:
            from src.utils.brain_memory import serialize_messages
            brain = serialize_messages(agent.messages)
        except Exception as exc:  # noqa: BLE001
            logger.warning("could not serialise the conversation for %s: %s",
                           thread_id, exc)
    session = getattr(pipeline, "_session", None)
    try:
        cs.save_state(
            thread_id,
            brain_messages=brain,
            agent_session=session.model_dump() if session is not None else None,
            last_brainbriefing=getattr(pipeline, "_last_brainbriefing_json", None),
            last_prior_summary=getattr(pipeline, "_last_prior_summary", None),
        )
    except Exception as exc:
        logger.warning("save_state failed for %s: %s", thread_id, exc)


# ── <think>…</think> chunk parser (peels reasoning out of main text) ──────────

def _parse_think_chunk(chunk: str, state: dict) -> tuple[str, str]:
    OPEN, CLOSE = "<think>", "</think>"
    combined = state["buf"] + chunk
    state["buf"] = ""
    normal: list[str] = []
    think: list[str] = []
    while combined:
        if not state["in_think"]:
            idx = combined.find(OPEN)
            if idx == -1:
                for cut in range(min(len(OPEN) - 1, len(combined)), 0, -1):
                    if OPEN[:cut] == combined[-cut:]:
                        normal.append(combined[:-cut]); state["buf"] = combined[-cut:]; combined = ""; break
                else:
                    normal.append(combined); combined = ""
            else:
                normal.append(combined[:idx]); combined = combined[idx + len(OPEN):]; state["in_think"] = True
        else:
            idx = combined.find(CLOSE)
            if idx == -1:
                for cut in range(min(len(CLOSE) - 1, len(combined)), 0, -1):
                    if CLOSE[:cut] == combined[-cut:]:
                        think.append(combined[:-cut]); state["buf"] = combined[-cut:]; combined = ""; break
                else:
                    think.append(combined); combined = ""
            else:
                think.append(combined[:idx]); combined = combined[idx + len(CLOSE):]; state["in_think"] = False
    return "".join(normal), "".join(think)


# ── Conversation auto-title (short 2-3 word summary, like Claude chat) ────────

_TITLE_SYSTEM = (
    "You write ultra-short chat titles. Given the user's first message, reply "
    "with a 2-4 word title in Title Case that summarises the topic. No quotes, "
    "no punctuation, no trailing period, no explanation — output ONLY the title."
)


def _clean_title(raw: str) -> str:
    """Normalise an LLM title reply to a clean 2-4 word label (or '' if unusable)."""
    if not raw:
        return ""
    # Strip any <think> reasoning a Qwen/thinking model may prepend.
    t = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    # First non-empty line only.
    t = next((ln.strip() for ln in t.splitlines() if ln.strip()), "")
    t = t.strip().strip('"').strip("'").strip("`*").strip()
    t = t.rstrip(".!,;:").strip()
    words = t.split()
    if len(words) > 6:
        t = " ".join(words[:6])
    return t[:48]


def _generate_and_set_title(thread_id: str, user_text: str) -> None:
    """Background worker: ask the cheap ``llm_functions`` model for a short title
    and rename the thread. Best-effort — leaves the first-message title on any
    failure (e.g. no API key / provider unreachable)."""
    try:
        from src.utils.llm_functions import LLMFunctions
        llm = LLMFunctions.from_settings()
        messages = [
            {"role": "system", "content": _TITLE_SYSTEM},
            {"role": "user", "content": user_text[:2000]},
        ]
        loop = asyncio.new_event_loop()
        try:
            raw = loop.run_until_complete(llm.chat(messages))
        finally:
            _close_loop(loop)
        title = _clean_title(raw)
        if title:
            cs.rename_thread(thread_id, title)
    except Exception as exc:  # noqa: BLE001
        logger.debug("auto-title failed for %s: %s", thread_id, exc)


# ── SSE pipeline runner ───────────────────────────────────────────────────────

_CLOSE_LOOP_TIMEOUT = float(os.environ.get("AGENTY_CLOSE_LOOP_TIMEOUT", "10") or 10)


def _close_loop(loop, req_id: str = "") -> None:
    """Finalize pending async generators, then close *loop*.

    Every per-run loop drives async generators (the pipeline stream, the executor,
    the ComfyUI ws-progress stream). On a Stop/cancel or an error these are torn
    down asynchronously — their aclose()/athrow() finalizers get scheduled on the
    loop — so closing it out from under them raises "Task was destroyed but it is
    pending! … async_generator_athrow". Draining shutdown_asyncgens first drives
    those finalizers to completion.

    Bounded. A finalizer that awaits something which never answers (a socket
    close, a stream the far end abandoned) held this forever — seven turns in
    the turn log end at ``post:close_loop`` and never END — and whatever that
    generator had not yet released (an agent's invocation lock, a researcher
    slot) stayed held, so the NEXT turn waited on it with nothing to show:
    "stuck after 'Orchestrator finished', Stop sometimes helps, usually a
    restart". Past the limit the finalizers are cancelled, which runs the rest
    of their cleanup, and the generators still open are named in the turn log.
    """
    import asyncio as _asyncio
    try:
        open_gens = [getattr(g, "__qualname__", repr(g)) for g in list(getattr(loop, "_asyncgens", ()))]
    except Exception:  # noqa: BLE001 — diagnostics only
        open_gens = []
    try:
        loop.run_until_complete(_asyncio.wait_for(loop.shutdown_asyncgens(), _CLOSE_LOOP_TIMEOUT))
    except _asyncio.TimeoutError:
        msg = (f"close_loop: async generators did not finish within {_CLOSE_LOOP_TIMEOUT:.0f}s "
               f"and were cancelled: {', '.join(open_gens) or '?'}")
        logger.warning(msg)
        if req_id:
            _wd.note(req_id, msg)
    except Exception:  # noqa: BLE001
        pass
    # Tasks still pending (a tool task the cancelled stream never awaited) are
    # cancelled too, so their finally blocks run on this loop instead of never.
    try:
        pending = [t for t in _asyncio.all_tasks(loop) if not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            loop.run_until_complete(_asyncio.wait(pending, timeout=_CLOSE_LOOP_TIMEOUT))
            if req_id:
                _wd.note(req_id, f"close_loop: cancelled {len(pending)} task(s) left pending")
    except Exception:  # noqa: BLE001
        pass
    try:
        loop.close()
    except Exception:
        pass


def _run_pipeline_stream(thread_id: str, message: str, image_paths: list[str],
                         out_q: "queue.Queue", req_id: str,
                         canvas_prompt: dict | None = None,
                         canvas_hooks: list | None = None,
                         canvas_selection: list | None = None,
                         open_workflows: list | None = None,
                         dry_run: bool = False, origin: str = "panel",
                         canvas_graph: dict | None = None, canvas_hash: str = "",
                         canvas_workflow: str = "",
                         loop_render: dict | None = None,
                         canvas_provider=None,
                         history_selection: dict | None = None,
                         viewer_state: dict | None = None) -> None:
    """Run one turn, guaranteeing the SSE queue is always terminated.

    *canvas_provider* (Slack) fetches the canvas once the turn has started:
    asking the open page for its graph can take seconds, and done first it held
    up everything the turn says — the "working on it" in Slack included.

    The queue's ``None`` sentinel is what ends the stream, and ``done`` is what
    releases the panel from its streaming state. If the turn runner dies without
    emitting them — an exception anywhere in turn *setup*, which used to run
    outside any handler — the panel keeps a connection open on keep-alives
    forever: it never re-enables sending, queues everything typed after, and
    only a host restart clears it. That failure is indistinguishable from "the
    agent went quiet after a turn", so termination is enforced here rather than
    trusted to every path inside.
    """
    _wd.begin(req_id, thread_id)
    # Everything this turn puts on the queue reaches the panel exactly as before,
    # and is offered to whoever else is watching (the Slack bridge). One wrapper
    # at the one place a turn starts, so nothing inside the turn has to know.
    out_q = turn_bus.tee(out_q, request_id=req_id, thread_id=thread_id,
                         origin=origin, text=message)
    finished = {"emitted": False}
    # The turn's own scope: the buffers it fills (canvas patches, tool activity,
    # progress, the workflows it hands the executor) are its own, so another
    # conversation running at the same time neither sees nor drains them.
    _scope_token = turn_scope.enter(turn_scope.Scope(req_id, thread_id))
    pipeline = None
    try:
        if canvas_provider is not None:
            snap = canvas_provider() or {}
            canvas_prompt = snap.get("prompt")
            canvas_hooks = snap.get("hooks") or []
            canvas_selection = snap.get("selection") or []
            history_selection = snap.get("history_selection")
            viewer_state = snap.get("viewer_state")
            if snap.get("client"):
                # The panel whose graph this turn works on, and the only one its
                # canvas patches are delivered to (run_stream).
                if len(_turn_canvas) > 500:
                    _turn_canvas.clear()
                _turn_canvas[req_id] = str(snap["client"])
        turn_scope.current().set("canvas_client", _turn_canvas.get(req_id, ""))
        # What the user picked in a history panel (the ComfyUI Image Viewer's strip,
        # ComfyUI's assets sidebar); the pipeline lists it at the top of the turn.
        if isinstance(history_selection, dict) and history_selection:
            turn_scope.current().set("history_selection", history_selection)
        # What the ComfyUI Image Viewer shows (only sent while it is open); a [VIEWER] block.
        if isinstance(viewer_state, dict) and viewer_state:
            turn_scope.current().set("viewer_state", viewer_state)
        if origin != "panel" and not _turn_canvas.get(req_id):
            # A turn nobody streams, and no panel to hand it a canvas: say so to
            # the canvas tools, so they refuse with the reason instead of editing
            # whatever tab happens to be open.
            turn_scope.current().set("canvas_detached", getattr(canvas_provider, "target", None) or True)
        pipeline = _take_pipeline(thread_id, req_id, out_q, finished)
        if pipeline is None:
            return
        _run_pipeline_turn(thread_id, message, image_paths, out_q, req_id, finished,
                           canvas_prompt=canvas_prompt, canvas_hooks=canvas_hooks,
                           canvas_selection=canvas_selection,
                           open_workflows=open_workflows, dry_run=dry_run,
                           origin=origin, canvas_graph=canvas_graph,
                           canvas_hash=canvas_hash, canvas_workflow=canvas_workflow,
                           loop_render=loop_render, pipeline=pipeline)
    except BaseException as exc:  # noqa: BLE001 — the stream must close on ANY failure
        logger.error("turn %s died before completing: %s", req_id, exc, exc_info=True)
        # Also into the turn log with a full traceback: the terminal scrollback is
        # usually gone by the time anyone investigates, and this exception is the
        # one thing that names WHICH call in the turn failed.
        import traceback as _tb
        _wd.note(req_id, f"runner raised: {type(exc).__name__}: {exc}\n"
                         + "".join(_tb.format_exception(type(exc), exc, exc.__traceback__)))
        if not finished["emitted"]:
            out_q.put({"type": "error", "message": f"The turn failed to start: {exc}"})
    finally:
        # Registrations are keyed by queue and both unregisters are no-ops when
        # already removed, so repeating them here is safe and stops a dead queue
        # from lingering on either bus.
        try:
            status_bus.unregister_live(out_q)
            notify_bus.unregister_live(out_q)
        except Exception:  # noqa: BLE001
            pass
        with _reply_lock:
            unanswered = _reply_registry.pop(req_id, None) is not None
            _run_registry.pop(req_id, None)
        if unanswered:
            # The turn asked the user something and ended without an answer (a
            # Stop, a timeout, an exception, or the agent moving on). Worth a
            # line: from here /agentY/reply for this id can only 404, and a panel
            # that still believes it owes an answer sends every later message
            # there. The panel retires the question on `done`; this is how anyone
            # investigating can see one was open when the turn ended.
            _wd.note(req_id, "turn ended with an unanswered ask — panel must "
                             "retire it on done")
        if not finished["emitted"]:
            finished["emitted"] = True
            out_q.put({"type": "done"})
            out_q.put(None)
        if pipeline is not None and _pool is not None:
            _pool.release(pipeline)
        # What the page showed before this turn is not what it shows now: the next
        # turn asks again instead of planning its edits (and numbering its nodes)
        # against a snapshot that lacks this turn's work.
        _owner = _turn_canvas.get(req_id, "")
        if _owner:
            with _canvas_lock:
                _canvas_by_client.pop(_owner, None)
        # If this turn edited the open canvas, another conversation may now.
        try:
            from src.utils import canvas_lease
            canvas_lease.release(thread_id)
        except Exception:  # noqa: BLE001
            pass
        turn_scope.leave(_scope_token)
        _wd.end(req_id, "runner exited")


def _take_pipeline(thread_id: str, req_id: str, out_q, finished: dict):
    """A pipeline for this turn, or None when the turn must not start (its
    conversation is already running, or it was stopped while waiting for one).

    Waiting is visible and stoppable: the turn is registered while it waits, so
    Stop reaches it and the panel shows the conversation as busy.
    """
    if _pool is None:
        return _agent_ref
    stop = threading.Event()
    with _reply_lock:
        _run_registry[req_id] = {"thread_id": thread_id, "waiting": stop}

    def _end(event: dict | None):
        if event:
            out_q.put(event)
        finished["emitted"] = True
        out_q.put({"type": "done"})
        out_q.put(None)

    def _waiting():
        n = _pool.max_size
        out_q.put({"type": "system", "data": (
            f"⏳ All {n} agents are busy with other conversations — this one starts "
            "as soon as one is free.")})

    told = False
    while True:
        try:
            return _pool.acquire(thread_id, timeout=2.0,
                                 on_wait=None if told else _waiting)
        except ConversationBusy:
            _end({"type": "error", "message": (
                "This conversation is already running a turn — wait for it to finish, "
                "or stop it first.")})
            return None
        except PoolTimeout:
            told = True
            if stop.is_set():
                _end({"type": "system", "data": "⏹ Stopped before it started."})
                return None


def _run_pipeline_turn(thread_id: str, message: str, image_paths: list[str],
                       out_q: "queue.Queue", req_id: str, finished: dict,
                       canvas_prompt: dict | None = None,
                       canvas_hooks: list | None = None,
                       canvas_selection: list | None = None,
                       open_workflows: list | None = None,
                       dry_run: bool = False, origin: str = "panel",
                       canvas_graph: dict | None = None, canvas_hash: str = "",
                       canvas_workflow: str = "",
                       loop_render: dict | None = None, pipeline=None) -> None:
    """Drive the pipeline for one turn on a private event loop, pushing SSE dicts
    to *out_q*. Interactive asks register on ``_reply_registry`` so POST
    /agentY/reply can feed the answer thread-safely. Terminates *out_q* with None
    and sets ``finished["emitted"]`` once it has; the caller enforces both.
    """
    if pipeline is None:
        pipeline = _agent_ref
    if pipeline is None:
        out_q.put({"type": "error", "message": "pipeline not initialised"})
        finished["emitted"] = True
        out_q.put(None)
        return

    # Surface CLI-side status notices (e.g. the FAISS memory layer initialising)
    # in the panel too: for the life of this turn, status_bus fans notices out
    # onto out_q as live ``status_line`` events (unregistered in finally).
    status_bus.register_live(out_q)
    # Same for structured notifications: a Magnific creation that finishes mid-turn
    # streams its auto-drop live (between-turn ones go via the panel's idle poll).
    notify_bus.register_live(out_q)

    # Hook anchors fed by a mid-graph node carry a tensor, not a file — render them
    # to disk now so the agent has something to look at. Done here rather than in
    # the /chat route so the "rendering…" line streams while it happens.
    if canvas_prompt and canvas_hooks:
        image_paths = _tap_hook_tensors(canvas_prompt, canvas_hooks, image_paths)

    # The QA briefing for this turn. Resolved AFTER the tap so a mood image wired
    # into a qa hook from mid-graph is already a file by the time we read it.
    qa_briefing = _resolve_qa_briefing(canvas_hooks, thread_id)

    # A prompt loop's render. The panel queues the graph, so the run is invisible
    # to agentY — ComfyUI's own history is the only trace of it. An automatic turn
    # (`loop_render`) is the panel saying its job landed: the route already paired
    # the file with that version, and the render is judged here, in a turn, so the
    # QA agent's work streams like any other agent's. A turn the user started
    # pairs and judges anything the panel did not report.
    _loop_v, _verdict = None, None
    try:
        from src.utils import prompt_loop as _pl
        if _pl.active(thread_id):
            if loop_render is not None:
                _loop_v = loop_render.get("v")
            else:
                _pl.reset_qa_retries(thread_id)      # the user is steering again
                _live = _pl.current(thread_id) or {}
                if _live and not _live.get("output"):
                    _shot = _pl.newest_output(since=_pl.live_since(thread_id))
                    if _shot:
                        _pl.pair_output(thread_id, _shot)
            if qa_briefing:
                _verdict = _qa_loop_render(thread_id, qa_briefing, _loop_v, out_q=out_q)
    except Exception as exc:  # noqa: BLE001
        logger.warning("prompt loop: could not pair or judge a render (%s)", exc)
    if loop_render is not None:
        message, _line = ("", "🔍 QA is off for this canvas.") if not qa_briefing \
            else _loop_qa_followup(thread_id, _loop_v, _verdict, qa_briefing)
        if not message:
            # Nothing for the orchestrator: say why the loop stopped and end the
            # turn without spending a model call on it.
            if _line:
                out_q.put({"type": "system", "data": _line})
                try:
                    cs.add_message(thread_id, "assistant", _line)
                except Exception:  # noqa: BLE001
                    pass
            finished["emitted"] = True
            out_q.put({"type": "done"})
            out_q.put(None)
            return

    # This turn has the pipeline to itself (the pool hands each running
    # conversation its own), so any of its agents still marked busy, and any
    # researcher slot still taken, is left over from a turn that ended without
    # closing its streams. Left alone, this turn would wait on it with nothing to
    # show — the hang only a restart used to clear.
    try:
        n = pipeline.release_stale_locks()
        if n:
            _wd.note(req_id, f"released {n} stale agent lock(s) left by an earlier turn")
    except Exception:  # noqa: BLE001 — recovery must never block a turn
        pass
    if not _turn_running(exclude=req_id):
        # A Stop holds downloads off until the next turn starts — unless another
        # conversation is running, whose downloads that Stop did not touch.
        try:
            from agenty_core.tools.huggingface import clear_download_cancel
            clear_download_cancel()
        except Exception:  # noqa: BLE001
            pass

    _restore_state(pipeline, thread_id)
    # Before the turn touches anything: the state an undo of it puts back. The
    # panel is told which checkpoint this is, so it can mark where the step began.
    _checkpoint = _push_checkpoint(pipeline, thread_id, message, origin,
                                   canvas_graph, canvas_hash, canvas_workflow)
    if _checkpoint:
        out_q.put({"type": "checkpoint", "id": _checkpoint, "thread_id": thread_id,
                   "text": (message or "")[:200]})
    session = getattr(pipeline, "_session", None)
    if image_paths and session is not None:
        session.last_user_input_images = image_paths
    # What came with THIS message, as opposed to what the conversation remembers.
    pipeline._fresh_input_images = list(image_paths or [])
    # A reply that is only the number of an option the agent put to the user
    # ("2" in Slack, where there are no cards) is spelled out to that option.
    try:
        from src.utils import choices as _choices
        _rows = (cs.get_thread(thread_id) or {}).get("messages", [])
        _last = next((m.get("content") for m in reversed(_rows) if m.get("role") == "assistant"), "")
        message = _choices.resolve_reply(_last or "", message)
    except Exception:  # noqa: BLE001 - the message as it came
        pass
    content = _build_content(message, image_paths)

    # First assistant turn of a thread → generate a short 2-3 word title in the
    # background (like Claude chat), joined before `done` (see finally). The
    # user message is already persisted, so 0 assistant messages ⇒ first turn.
    title_thread = None
    try:
        _existing = (cs.get_thread(thread_id) or {}).get("messages", [])
        _first_turn = not any(m.get("role") == "assistant" for m in _existing)
    except Exception:
        _first_turn = False
    if _first_turn and message and message.strip():
        title_thread = threading.Thread(
            target=_generate_and_set_title, args=(thread_id, message.strip()),
            name="agentY-autotitle", daemon=True,
        )
        title_thread.start()

    sent_paths: set[str] = set(getattr(session, "current_output_paths", []) or [])
    assistant_parts: list[str] = []
    think_state = {"in_think": False, "buf": ""}
    cur_step = {"name": None}

    def _check_outputs() -> None:
        current = list(getattr(session, "current_output_paths", []) or [])
        for p in current:
            if p in sent_paths or not os.path.isfile(p):
                continue
            sent_paths.add(p)
            kind = _drop_kind(p)
            # What this file is FOR, recorded by whoever started the run. Resolving
            # it here also writes the sidecar beside the original, and the copy in
            # the input dir gets its own — that one is what a canvas node names.
            role, declared = _output_role(p)
            # A sound with no loader chosen is still a "file" to the canvas, but
            # the panel plays it and the viewer shows it, and both load the
            # staged copy - so it is staged too.
            staged = (_stage_into_comfy_input(p, "3d" if kind == "model" else "")
                      if kind != "file" or _is_audio_path(p) else None)
            if staged:
                _copy_sidecar(p, staged)
            # Its number in this conversation - what the panel prints on it and
            # what the agent is told it is called.
            index = None
            if kind in ("image", "video"):
                try:
                    index = cs.add_gallery_image(thread_id, p, role)
                except Exception:
                    pass
            out_q.put({
                "type": "output", "kind": kind, "path": p,
                "filename": staged, "name": os.path.basename(p),
                "role": role, "role_declared": declared,
                "node_candidates": _NODE_CANDIDATES.get(kind, []),
                "drop": _drop_outputs_into_canvas(),
                "index": index, "show": _show_outputs_in_panel(),
            })
            _deliver_elsewhere(p, kind, staged, role, index, origin, thread_id)

    def _emit_paths(paths: list[str], caption: str = "") -> None:
        for p in paths:
            if p in sent_paths or not os.path.isfile(p):
                continue
            sent_paths.add(p)
            kind = "image" if _is_image_path(p) else "video" if _is_video_path(p) else "file"
            staged = _stage_into_comfy_input(p) if kind in ("image", "video") else None
            out_q.put({
                "type": "output", "kind": kind, "path": p, "filename": staged,
                "name": os.path.basename(p), "caption": caption,
                "node_candidates": _NODE_CANDIDATES.get(kind, []),
                "drop": _drop_outputs_into_canvas(),
                # Shown, but not numbered: a web reference is not one of the
                # conversation's outputs.
                "index": None, "show": _show_outputs_in_panel(),
            })

    again = {"n": 0}

    def _show_again(patch: dict) -> None:
        """Cards for pictures the agent asked to be shown (show_in_panel).

        Numbered by the agent's side, which knows the conversation's list; never
        dropped on the canvas; and each given an id of its own, so a page reading
        this turn from its start again does not show it twice.
        """
        for it in patch.get("items") or []:
            p = str((it or {}).get("path") or "")
            if not p or not os.path.isfile(p):
                continue
            again["n"] += 1
            out_q.put({
                "type": "output",
                "kind": "video" if _is_video_path(p) else "audio" if _is_audio_path(p) else "image",
                "path": p, "filename": _staged_copy(p), "name": os.path.basename(p),
                "caption": str(patch.get("caption") or it.get("caption") or ""),
                "role": "", "node_candidates": [], "drop": False,
                "index": it.get("number"), "show": True,
                "again": f"{req_id}:{again['n']}",
            })

    def _translate(event: dict) -> None:
        # Interactive asks ------------------------------------------------------
        if event.get("brain_assembly_fail_ask"):
            out_q.put({"type": "ask", "request_id": req_id, "kind": "brain_fail",
                       "prompt": "The Brain failed to assemble a workflow. Describe what it should fix "
                                 "(or send blank to abort).",
                       "latest_workflow_path": event.get("latest_workflow_path", "")})
            return
        if event.get("qa_fail_ask"):
            _emit_paths(event.get("image_paths", []))
            out_q.put({"type": "ask", "request_id": req_id, "kind": "qa_fail",
                       "prompt": "QA check failed. Reply 'yes' to retry this step or 'no' to skip.",
                       "details": [{"path": d.get("path"), "verdict": d.get("verdict")}
                                   for d in event.get("fail_details", [])]})
            return
        if event.get("approval_ask"):
            _check_outputs()
            label = event.get("description") or event.get("label") or "this step"
            out_q.put({"type": "ask", "request_id": req_id, "kind": "approval",
                       "prompt": f"Approval needed — {label}. Reply 'yes' to continue, 'no' to abort, "
                                 "or type a revision note."})
            return
        if event.get("_references_ready"):
            _emit_paths(event.get("paths", []), caption=event.get("caption") or "Web references")
            return

        # Sub-agent step brackets ----------------------------------------------
        for key, name in (("_researcher_start", "Query Templates"), ("_query_templates_start", "Query Templates"),
                          ("_brain_start", "Assemble Workflow"), ("_assemble_workflow_start", "Assemble Workflow"),
                          ("_planner_start", "Planner")):
            if event.get(key):
                cur_step["name"] = name
                out_q.put({"type": "step_start", "name": name})
                return
        if event.get("_story_start"):
            cur_step["name"] = event.get("name") or "Story"
            out_q.put({"type": "step_start", "name": cur_step["name"]})
            return
        for key in ("_researcher_done", "_query_templates_done", "_brain_done",
                    "_assemble_workflow_done", "_planner_done", "_story_done"):
            if event.get(key):
                out_q.put({"type": "step_end", "name": cur_step.get("name"), "raw": event.get("raw", "")})
                cur_step["name"] = None
                return

        # Planner task list -----------------------------------------------------
        if event.get("_plan_ready"):
            out_q.put({"type": "plan", "steps": [s.get("description") for s in event.get("steps", [])]})
            return
        if event.get("_step_start"):
            out_q.put({"type": "plan_step", "idx": event.get("idx"), "state": "running",
                       "description": event.get("description")})
            return
        if event.get("_step_done"):
            out_q.put({"type": "plan_step", "idx": event.get("idx"),
                       "state": "failed" if event.get("failed") else "done"})
            return
        if event.get("_executor_start"):
            out_q.put({"type": "exec", "state": "start"})
            return
        if event.get("_executor_done"):
            _check_outputs()
            out_q.put({"type": "exec", "state": "end"})
            return

        # Tool use --------------------------------------------------------------
        ta = event.get("tool_activity")
        if ta is not None:
            # Show which agent ran the tool: "[orchestrator] upload_image". The
            # panel renders ta["name"] verbatim, so fold the agent label in here.
            agent = ta.get("agent")
            if agent and not str(ta.get("name", "")).startswith("["):
                ta = {**ta, "name": f"[{agent}] {ta.get('name', 'tool')}"}
            out_q.put({"type": "tool", **ta})
            return

        # Canvas node edit — apply to the live graph in the panel -----------------
        cp = event.get("canvas_patch")
        if cp is not None:
            if cp.get("op") == "show_again":      # not for the canvas: cards in the panel
                _show_again(cp)
                return
            out_q.put({"type": "canvas_patch", **cp})
            return

        # Reasoning -------------------------------------------------------------
        rt = event.get("reasoningText")
        if rt:
            out_q.put({"type": "think", "data": rt})
            return
        if event.get("reasoning_signature") is not None:
            return

        # Text chunks -----------------------------------------------------------
        chunk = event.get("data", "") or ""
        if not chunk:
            return
        # `lstrip` because a drained progress line arrives with the newline that
        # keeps it off the end of the previous one (src.utils.progress_lines).
        # Matching on the raw prefix would drop every download bar into the
        # transcript as text, one line per frame.
        if chunk.lstrip().startswith("⬇️ ") or "🎨 [" in chunk:
            out_q.put({"type": "progress", "data": chunk.strip()})
            return
        # A line relayed from ComfyUI's own terminal. Its own channel, and
        # deliberately NOT appended to assistant_parts: the panel collects it
        # into a collapsible log, and it is ComfyUI talking, not the assistant —
        # persisting it as the reply would put a model-loading dump in the
        # transcript under the agent's name.
        if chunk.lstrip().startswith("🖥"):
            out_q.put({"type": "console", "data": chunk.lstrip()[1:].strip()})
            return
        if "🔍 QA" in chunk or "Vision QA" in chunk:
            out_q.put({"type": "qa", "data": chunk})
            return
        # An executor status line ("🚀 Queuing iteration 3/10…", "[2/10] ⏳ Queue: 4
        # job(s) ahead"). It rode the text channel, so the panel appended it to the
        # reply, forty lines for one batch, and the transcript kept every one under
        # the agent's name. It is status: the panel folds it into the run card.
        if event.get("progress_line"):
            line = chunk.strip()
            if line:
                out_q.put({"type": "progress", "data": line})
            _check_outputs()
            return
        if cur_step.get("name"):
            if cur_step["name"].startswith("Assemble"):
                assistant_parts.append(chunk)
            out_q.put({"type": "step_text", "name": cur_step["name"], "data": chunk})
            _check_outputs()
            return
        normal, think = _parse_think_chunk(chunk, think_state)
        if think:
            out_q.put({"type": "think", "data": think})
        # A drained progress line carries a leading newline so it never lands on
        # the end of the previous one. When it is the FIRST thing said this turn
        # there is nothing to be kept off, and the newline would open the reply
        # with a blank line instead.
        if normal and not assistant_parts:
            normal = normal.lstrip("\n")
        if normal:
            assistant_parts.append(normal)
            out_q.put({"type": "text", "data": normal})
        _check_outputs()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    _wd.attach_loop(req_id, loop)   # lets a quiet turn show what it awaits
    qa_queue: asyncio.Queue = asyncio.Queue()

    # Flush the tool-activity / canvas-edit buffers to the SSE stream. The
    # pipeline only drains these right after each Strands event, so when the
    # model goes quiet mid-turn (executing a tool, generating a long tool call)
    # the panel stalls and then burst-updates seconds behind the CLI. A tiny
    # background pump drains them on a short timer instead, keeping the panel in
    # lock-step. The buffers drain atomically (deque under a lock), so the pump
    # and the pipeline's own drain never double-emit an event.
    from src.utils.tool_activity import drain as _drain_tool_activity
    from src.utils.canvas_patch import drain as _drain_canvas_activity
    from src.utils.progress_lines import drain_chunks as _drain_progress_chunks
    from src.utils import turn_usage as _turn_usage

    def _flush_activity() -> None:
        # Executor progress emitted from inside a tool call (e.g. run_workflow_now,
        # which drives chained hook stages) only reaches the CLI unless drained
        # here — the pipeline's own loop is blocked awaiting the tool. Draining the
        # progress buffer on the pump's short timer streams it to the panel live.
        # drain() is atomic, so this never double-emits with the pipeline's drain.
        for _chunk in _drain_progress_chunks():
            _translate({"data": _chunk, "progress_line": True})
        for _ta in _drain_tool_activity():
            _translate({"tool_activity": _ta})
        for _cp in _drain_canvas_activity():
            _translate({"canvas_patch": _cp})
        # What the turn has spent so far, whenever it moved (the panel's live
        # usage line). Straight onto the queue: there is nothing to translate.
        _used = _turn_usage.take_changed()
        if _used is not None:
            out_q.put({"type": "usage", **_used})

    async def _pump() -> None:
        while True:
            await asyncio.sleep(0.2)
            _flush_activity()

    async def _run() -> None:
        pump = asyncio.ensure_future(_pump())
        try:
            async for event in pipeline.stream_async(
                content, qa_reply_queue=qa_queue,
                canvas_prompt=canvas_prompt, canvas_hooks=canvas_hooks,
                canvas_selection=canvas_selection, open_workflows=open_workflows,
                qa_briefing=qa_briefing,
                dry_run=dry_run,
            ):
                if isinstance(event, dict):
                    _translate(event)
        finally:
            pump.cancel()
            try:
                await pump
            except asyncio.CancelledError:
                pass

    # Run the pipeline as a cancellable task so POST /agentY/stop can halt it.
    task = loop.create_task(_run())
    with _reply_lock:
        _reply_registry[req_id] = (loop, qa_queue)
        _run_registry[req_id] = {"loop": loop, "task": task, "thread_id": thread_id}
    # From here until the turn ends, POST /agentY/interject can speak into it.
    interject_bus.open_run(req_id, thread_id)

    stopped = False
    try:
        _wd.phase(req_id, "stream")
        loop.run_until_complete(task)
        _wd.phase(req_id, "post:check_outputs")
        _check_outputs()
    except asyncio.CancelledError:
        # User pressed Stop → the task was cancelled from /agentY/stop.
        stopped = True
        logger.info("pipeline run %s stopped by user", req_id)
        # What had finished before the stop is still shown: a stopped run is not
        # an empty one.
        try:
            _check_outputs()
        except Exception:  # noqa: BLE001
            pass
    except Exception as exc:
        logger.error("pipeline stream error: %s", exc, exc_info=True)
        out_q.put({"type": "error", "message": str(exc)})
    finally:
        # Everything from here to `done` is local bookkeeping that should take
        # milliseconds. It is also the stretch where the panel has the answer on
        # screen but no `done` yet — so a hang here looks exactly like "the agent
        # went quiet". Each step is breadcrumbed so a stall names its own phase.
        _wd.phase(req_id, "post:unregister")
        status_bus.unregister_live(out_q)
        notify_bus.unregister_live(out_q)
        with _reply_lock:
            _reply_registry.pop(req_id, None)
            _run_registry.pop(req_id, None)
        # An interjection sent after the agent's last tool call has nowhere left
        # to land. Hand it back rather than swallow it: the panel re-queues it as
        # an ordinary message, which is what would have happened without the
        # "send now" click.
        _undelivered = interject_bus.close_run(req_id)
        if _undelivered:
            out_q.put({"type": "interject_undelivered", "texts": _undelivered})
        _wd.phase(req_id, "post:flush_activity")
        _flush_activity()  # emit any tool/canvas activity left after the last event
        _wd.phase(req_id, "post:persist_message")
        text = "".join(assistant_parts).strip()
        if text:
            try:
                cs.add_message(thread_id, "assistant", text)
            except Exception:
                pass
        # A plan this turn put to the user goes to the panel's plan overview
        # (the panel refetches it on `done`).
        _wd.phase(req_id, "post:record_plan")
        try:
            from src.utils import proposed_plan as _pp
            _pp.record_turn(thread_id, message or "", text,
                            planner_raw=getattr(pipeline, "_planner_raw", "") or "",
                            awaiting_approval=bool(getattr(session, "plan_awaiting_reply", False)))
        except Exception:  # noqa: BLE001
            pass
        _wd.phase(req_id, "post:save_state")
        _save_state(pipeline, thread_id)
        # Let the background auto-title finish (first turn only) so the thread
        # list shows the short summary when the panel refreshes on `done`.
        _wd.phase(req_id, "post:title_join")
        if title_thread is not None:
            title_thread.join(timeout=6.0)
        _wd.phase(req_id, "post:emit_done")
        if stopped:
            out_q.put({"type": "system", "data": "⏹ Stopped."})
        # Terminate the stream BEFORE the loop teardown below: shutdown_asyncgens
        # drives async-generator finalizers (the ComfyUI ws-progress stream among
        # them) and one that refuses to finish would otherwise hold `done` hostage.
        # The panel has everything it needs by this point.
        finished["emitted"] = True
        out_q.put({"type": "done"})
        out_q.put(None)
        # After `done`, so nobody waits for it: shrink this conversation's
        # history for its NEXT turn (which waits for this, see _restore_state).
        _wd.phase(req_id, "post:compaction")
        _schedule_compaction(thread_id)
        _wd.phase(req_id, "post:close_loop")
        _close_loop(loop, req_id)
        # A model switch made while this turn ran was held back so it could not
        # rebuild an agent out from under it. It is applied as the pool takes the
        # pipeline back (PipelinePool.release), which is just after this.


# ── Stop / interrupt helpers ──────────────────────────────────────────────────

def _interrupt_comfy(owner: str | None = None) -> dict:
    """Stop the agent's work in ComfyUI: the running job AND everything it queued.

    Interrupting alone was not stopping. ``POST /interrupt`` ends the job that is
    running and ComfyUI immediately starts the next one, so a run several prompts
    deep — a batch member per variant, a repaired graph queued behind the original
    — carried on until somebody pressed Stop once per remaining item.

    Clearing the whole queue would be the wrong cure: the user queues their own
    work in the same ComfyUI. So only the prompts agentY submitted are removed
    (:mod:`agenty_core.queue_ledger` records each one at submission), and anything
    else in the queue is left exactly where it is.

    The running job is interrupted unless the queue says it is one of the user's —
    a stop meant for the agent should not end somebody else's render. When the
    queue cannot be read at all we interrupt anyway: the person pressed Stop, and
    a stop that does nothing is the worse failure.

    With *owner* (a conversation id), only that conversation's prompts: with
    several conversations running, a Stop in one must not end another's render.
    """
    report: dict = {}
    try:
        from agenty_core import queue_ledger
        report = queue_ledger.cancel_ours(owner=owner)
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not clear the agent's ComfyUI queue: %s", exc)

    interrupt = True
    if report.get("ok") and report.get("running") and not report.get("running_is_ours"):
        interrupt = False
        logger.info("stop: leaving ComfyUI's running job alone — it is not ours (%s)",
                    ", ".join(report.get("running") or []))
    if interrupt:
        try:
            from agenty_core.utils.comfyui_client import get_client
            get_client().post("/interrupt", json_data={})
        except Exception as exc:  # noqa: BLE001
            logger.debug("ComfyUI interrupt failed: %s", exc)

    deleted = report.get("deleted") or []
    if deleted:
        logger.info("stop: removed %d queued agentY prompt(s); left %d of the user's",
                    len(deleted), report.get("kept", 0))
    report["interrupted_running"] = interrupt
    return report


def _cancel_run(req_id: str) -> bool:
    """Cancel the active pipeline run *req_id*. Returns True if one matched.

    The agent loop only. Stopping ComfyUI is :func:`_interrupt_comfy`, called once
    by the route rather than from in here — it now reads and edits the queue, and
    doing that twice per Stop meant the second pass reported nothing to remove
    because the first had already removed it.
    """
    with _reply_lock:
        entry = _run_registry.get(req_id)
    if not entry:
        return False
    if entry.get("waiting") is not None and entry.get("task") is None:
        entry["waiting"].set()        # still waiting for a free pipeline
        return True
    loop, task = entry.get("loop"), entry.get("task")
    if loop is None or task is None:
        return False
    try:
        loop.call_soon_threadsafe(task.cancel)
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not cancel run %s: %s", req_id, exc)
        return False
    return True


def _cancel_run_by_thread(thread_id: str) -> bool:
    """Cancel the active run for *thread_id* (fallback when no request_id is known)."""
    with _reply_lock:
        rid = next((k for k, v in _run_registry.items() if v.get("thread_id") == thread_id), None)
    return _cancel_run(rid) if rid else False


# ── Slash-command handlers (return a list of SSE event dicts) ─────────────────

def _sys(text: str) -> dict:
    return {"type": "system", "data": text}


def _handle_qa_command(thread_id: str, parts: list[str]) -> list[dict]:
    """``/qa`` — show, set, or clear this conversation's QA briefing.

    Forms:
      ``/qa``                     show what is active (and what is available)
      ``/qa off``                 clear the thread briefing
      ``/qa <name>``              use the named briefing from the briefing dir
      ``/qa <free text>``         use that text as the criteria

    The chat surface exists for turns with no canvas graph; a ``qa`` hook on the
    canvas takes precedence when there is one, since it is the more specific and
    more visible statement.
    """
    from src.utils.qa import (briefing_dir, list_named_briefings, load_named_briefing,
                              qa_settings, resolve_briefing)

    arg = (parts[1] if len(parts) > 1 else "").strip()
    rest = " ".join(parts[1:]).strip()
    available = list_named_briefings()
    avail_txt = (" Available named briefings: "
                 + ", ".join(f"`{n}`" for n in available)) if available else (
        f" No named briefings yet — add one as `{briefing_dir()}/<name>.md`.")

    if not rest:
        active = resolve_briefing(hooks=[], thread_id=thread_id)
        cfg = qa_settings()
        if not cfg["enabled"]:
            # True of this surface only: `/qa` sets the thread briefing, which the
            # switch does shelve. A QA node on the canvas outranks it.
            return [_sys("🔍 QA is switched off in Settings ▸ qa ▸ enabled, so a "
                         "briefing set here will not be checked. A live `agentY qa` "
                         "node on the canvas overrides the setting for the runs of "
                         "that graph.")]
        if not active:
            return [_sys("🔍 No QA briefing set for this conversation.\n\n"
                         "`/qa <name>` to use a named one, `/qa <your criteria>` to type "
                         "one, `/qa off` to clear." + avail_txt)]
        retry = (f"failed outputs are re-generated up to {cfg['max_retries']}×"
                 if cfg["max_retries"] else "failures are reported, not re-generated")
        return [_sys(f"🔍 QA briefing active — {active.describe()}; {retry}.\n\n```\n"
                     f"{active.criteria.strip()[:1200]}\n```")]

    if rest.lower() in ("off", "none", "clear", "stop", "disable"):
        cs.set_qa_briefing(thread_id, None)
        return [_sys("🔍 QA briefing cleared for this conversation. A `qa` hook on the "
                     "canvas still applies to turns that run that graph.")]

    # A bare word that names a briefing on disk loads it; anything else is criteria.
    if " " not in rest:
        named = load_named_briefing(arg)
        if named is not None:
            cs.set_qa_briefing(thread_id, {"criteria": named.criteria,
                                           "reference_paths": list(named.reference_paths),
                                           "name": arg})
            return [_sys(f"🔍 QA briefing set from `{arg}` — {named.describe()}.")]
        if available:
            return [_sys(f"❌ No briefing named `{arg}`.{avail_txt}\n\nTo use that word as "
                         "the criteria itself, write it as a full sentence.")]

    cs.set_qa_briefing(thread_id, {"criteria": rest, "reference_paths": []})
    return [_sys("🔍 QA briefing set for this conversation:\n\n```\n" + rest[:1200] + "\n```\n\n"
                 "Reference images: wire them into a `qa` hook on the canvas, or put them "
                 "in a named briefing's `.refs/` folder. `/qa off` to clear.")]


# ── Undo one agent step ───────────────────────────────────────────────────────

_CHECKPOINT_LABEL_CHARS = 80


def _checkpoint_label(message: str) -> str:
    text = " ".join(str(message or "").split())
    if not text:
        return "the last step"
    if len(text) <= _CHECKPOINT_LABEL_CHARS:
        return text
    return text[:_CHECKPOINT_LABEL_CHARS - 1] + "…"


def _push_checkpoint(pipeline, thread_id: str, message: str, origin: str,
                     canvas_graph, canvas_hash: str, canvas_workflow: str) -> int | None:
    """Record what this turn is about to change, so an undo can put it back.

    Taken after the conversation is restored and before the turn does anything:
    the agent's memory, its session, and — when the panel sent it — the canvas.
    Never fails a turn; a step that could not be checkpointed just can't be undone.
    """
    try:
        from src.utils.brain_memory import serialize_messages
        agent = _memory_agent(pipeline)
        session = getattr(pipeline, "_session", None)
        return cs.push_checkpoint(
            thread_id,
            turn_text=message or "",
            label=_checkpoint_label(message),
            origin=origin or "",
            brain_messages=serialize_messages(getattr(agent, "messages", None) or []),
            agent_session=session.model_dump() if session is not None else None,
            last_brainbriefing=getattr(pipeline, "_last_brainbriefing_json", None),
            canvas_graph=canvas_graph if isinstance(canvas_graph, dict) else None,
            canvas_before_hash=str(canvas_hash or "") or None,
            canvas_workflow=str(canvas_workflow or "") or None,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not checkpoint the turn in %s: %s", thread_id, exc)
        return None


def _undo_last_step(thread_id: str, origin: str = "panel") -> list[dict]:
    """Take a conversation back to before its most recent turn.

    Put back: the transcript (the turn's messages go), the agent's memory and
    session (it no longer knows the turn happened), and the conversation's image
    list (numbered references stop pointing at undone outputs). The canvas is the
    panel's to restore: the ``undo`` event carries the graph as it was before the
    turn, plus the hashes that let the panel tell whether anyone has edited it
    since. Not put back: files on disk, downloaded models, installed nodes, and
    anything written to long-term or project memory.
    """
    if not thread_id or cs.get_thread(thread_id) is None:
        return [_sys("↩️ Nothing to undo — this conversation has no steps yet.")]
    if _turn_running(thread_id):
        return [_sys("⏳ A turn is still running in this conversation — stop it or let "
                     "it finish, then undo.")]
    cp = cs.pop_checkpoint(thread_id)
    if cp is None:
        return [_sys("↩️ Nothing to undo in this conversation.")]

    removed, gallery_removed = cs.rewind_thread(thread_id, cp["transcript_cut"],
                                                cp["gallery_cut"])
    brain = cp.get("brain_messages") or []
    prior = (cs.load_state(thread_id) or {}).get("last_prior_summary")
    cs.save_state(thread_id, brain_messages=brain, agent_session=cp.get("agent_session"),
                  last_brainbriefing=cp.get("last_brainbriefing"),
                  last_prior_summary=prior)
    # The live agent is reloaded from here at the start of the next turn.
    _thread_brain_cache[thread_id] = list(brain)
    # The saved panel still shows the undone step. An open panel re-saves its
    # trimmed log; one that is not open rebuilds from the transcript next time.
    try:
        cs.save_panel(thread_id, "")
    except Exception:  # noqa: BLE001
        pass

    remaining = cs.count_checkpoints(thread_id)
    label = cp.get("label") or "the last step"
    canvas = cp.get("canvas_graph")
    touched_canvas = bool(canvas) and (not cp.get("canvas_after_hash")
                                       or cp.get("canvas_before_hash") != cp.get("canvas_after_hash"))
    parts = [f"↩️ Undid **{label}** — the conversation and the agent's memory are back "
             "to before it."]
    if gallery_removed:
        parts.append(f"_{gallery_removed} output(s) from that step left this conversation's "
                     "image list; the files are still on disk._")
    if origin == "slack" and touched_canvas:
        parts.append("_If the agentY panel is open, it puts the canvas back too; "
                     "otherwise the canvas is left as it is._")
    parts.append("_Not undone: files saved to disk, models downloaded, nodes installed, "
                 "or anything written to long-term memory._")
    if remaining:
        parts.append(f"_{remaining} earlier step(s) can still be undone._")
    event = {
        "type": "undo", "thread_id": thread_id, "checkpoint_id": cp["id"],
        "label": label, "removed_messages": removed, "remaining": remaining,
        "canvas_graph": canvas, "canvas_workflow": cp.get("canvas_workflow"),
        "canvas_before_hash": cp.get("canvas_before_hash"),
        "canvas_after_hash": cp.get("canvas_after_hash"),
        "message": "\n\n".join(parts),
    }
    if origin == "slack":
        # No browser is on this request. Hand the canvas half to whichever panel
        # is listening.
        try:
            notify_bus.emit({"kind": "undo", "undo": event})
        except Exception:  # noqa: BLE001
            pass
    return [event]


def _handle_command(thread_id: str, text: str, canvas_prompt: dict | None = None) -> list[dict]:
    low = text.strip().lower()
    parts = text.strip().split(None, 2)
    cmd = parts[0].lower()

    # /help is normally intercepted client-side (agent_chat.js opens the guide in a
    # new tab). This backend branch is the fallback for any client that forwards it —
    # it surfaces the link (and keeps `/help` from ever reaching the LLM).
    if cmd in ("/help", "help", "/docs", "docs", "/guide", "guide"):
        return [_sys(f"📖 agentY usage guide: [{DOCS_URL}]({DOCS_URL})\n\n"
                     "Type `/help` in the chat panel to open it in a new browser tab.")]

    if cmd in ("/restart", "restart"):
        def _do():
            time.sleep(1.0)
            subprocess.Popen([sys.executable] + sys.argv, cwd=str(_project_root()))
            os._exit(0)
        threading.Thread(target=_do, daemon=True).start()
        return [_sys("🔄 Restarting the agent process… the panel will reconnect shortly.")]

    if cmd in ("/stop", "stop", "!stop", "/shutdown", "shutdown"):
        def _do():
            time.sleep(0.5)
            os.kill(os.getpid(), signal.SIGTERM)
        threading.Thread(target=_do, daemon=True).start()
        return [_sys("🛑 Stopping the agent…")]

    if cmd in ("/unload", "unload"):
        try:
            from src.tools.agent_control import unload_ollama_models
            unloaded = unload_ollama_models()
            if unloaded:
                return [_sys("✅ Unloaded: " + ", ".join(f"`{m}`" for m in unloaded))]
            return [_sys("⚠️ No models were unloaded (Ollama unreachable or none loaded).")]
        except Exception as exc:
            return [_sys(f"❌ Unload failed: {exc}")]

    if cmd in ("/clear_vram", "/clearvram", "clear_vram", "clearvram"):
        try:
            from src.tools.comfyui import free_memory
            result = json.loads(free_memory())
            if "error" not in result:
                return [_sys("✅ VRAM cleared — models unloaded and GPU cache freed.")]
            return [_sys(f"❌ Clear VRAM failed: {result.get('error')}")]
        except Exception as exc:
            return [_sys(f"❌ Clear VRAM failed: {exc}")]

    if cmd in ("/qa", "qa"):
        return _handle_qa_command(thread_id, parts)

    if cmd in ("/images", "images", "/gallery", "gallery"):
        gal = [g for g in cs.get_gallery(thread_id) if os.path.isfile(g["path"])]
        if not gal:
            return [_sys("🖼️ No images have been generated in this thread yet.")]
        lines = [f"**{g['idx']}.** `{os.path.basename(g['path'])}`"
                 + (f" — {g['caption']}" if g.get("caption") else "") for g in gal]
        return [_sys(f"🖼️ **{len(gal)} image(s) in this thread** — reference by number "
                     "(\"use image 2\"), recency (\"the last image\"), or description:\n\n" + "\n".join(lines))]

    if cmd in ("/clearhistory", "clearhistory"):
        try:
            n = cs.delete_all_threads(except_id=thread_id)
            return [_sys(f"🗑️ Cleared {n} thread(s) from history (current thread kept).")]
        except Exception as exc:
            return [_sys(f"❌ Failed to clear history: {exc}")]

    if cmd in ("/add_workflow", "add_workflow"):
        if len(parts) < 2:
            return [_sys("⚠️ Usage: `/add_workflow <path_to_workflow.json>` — or "
                         "`/add_workflow canvas <name>` to add the graph open in the canvas.")]
        # `/add_workflow canvas <name>` adds the workflow currently open in the
        # ComfyUI canvas (captured this turn) instead of a JSON file on disk.
        if parts[1].strip().lower() == "canvas":
            name = parts[2].strip() if len(parts) > 2 else ""
            if not name:
                return [_sys("⚠️ Usage: `/add_workflow canvas <name>` — a name for the template is required.")]
            return _add_canvas_workflow(canvas_prompt, name)
        return _add_workflow(parts[1].strip())

    if cmd in ("/remove_workflow", "remove_workflow"):
        if len(parts) < 2:
            return [_sys("⚠️ Usage: `/remove_workflow <template_name>`")]
        return _remove_workflow(parts[1].strip())

    if cmd == "/undo":
        return _undo_last_step(thread_id)

    if cmd in ("/compact", "compact"):
        return _compact_now(thread_id)

    if cmd in ("/switch_model", "switch_model"):
        return _switch_model(parts[1:] )

    if cmd in ("/resend", "resend"):
        return None  # sentinel: handled in the chat route (re-runs first user msg)

    return [_sys(f"❓ Unknown command `{cmd}`.")]


def _add_workflow(path_str: str) -> list[dict]:
    wf_path = Path(path_str)
    if not wf_path.exists():
        return [_sys(f"❌ File not found: `{wf_path}`")]
    try:
        from src.utils.workflow_admin import register_workflow, format_recipe_counts
        wf_data = json.loads(wf_path.read_text(encoding="utf-8"))
        res = register_workflow(wf_data, wf_path.stem, source_path=wf_path)
        return [_sys(f"✅ Workflow `{res['name']}` added — {format_recipe_counts(res['recipes'])}."
                     + (f"\n\n**Description:**\n{res['description']}" if res['description'] else ""))]
    except Exception as exc:
        return [_sys(f"❌ Failed to add workflow: {exc}")]


def _add_canvas_workflow(canvas_prompt: dict | None, name: str) -> list[dict]:
    """Add the workflow currently open in the ComfyUI canvas as a custom template."""
    if not isinstance(canvas_prompt, dict) or not canvas_prompt:
        return [_sys("❌ No workflow is open in the canvas (nothing was captured). "
                     "Open a graph in ComfyUI and try again.")]
    try:
        from src.utils.canvas_hooks import splice_hook_nodes
        from src.utils.workflow_admin import register_workflow, format_recipe_counts
        clean, _removed = splice_hook_nodes(canvas_prompt)  # never persist hook nodes
        res = register_workflow(clean, name)
        return [_sys(f"✅ Canvas workflow added as `{res['name']}` — {format_recipe_counts(res['recipes'])}."
                     + (f"\n\n**Description:**\n{res['description']}" if res['description'] else ""))]
    except Exception as exc:
        return [_sys(f"❌ Failed to add canvas workflow: {exc}")]


def _remove_workflow(name: str) -> list[dict]:
    try:
        from src.utils.workflow_admin import remove_workflow, format_recipe_counts
        res = remove_workflow(name)
        note = "" if res["removed_file"] else " (no template file was on disk)"
        return [_sys(f"✅ Workflow `{res['name']}` removed{note} — {format_recipe_counts(res['recipes'])}.")]
    except Exception as exc:
        return [_sys(f"❌ Failed to remove workflow: {exc}")]


def _switch_targets() -> tuple[list[str], list[str]]:
    """``(tiers, roles)`` a switch may target.

    Tiers are the normal thing to switch — they are what the settings UI presents,
    and one of them covers every role. Roles remain targetable for the exceptions,
    minus the two whose tier covers exactly one role (`orchestrator`, `coder`):
    for those, tier and role would mean the same thing written to two different
    places, which is a distinction with no difference and a good way to end up
    with an override quietly shadowing a tier.
    """
    from src.agent import _ROLE_TIERS, TIER_LABELS

    tiers = list(TIER_LABELS)
    one_to_one = {t for t in tiers if sum(1 for v in _ROLE_TIERS.values() if v == t) == 1}
    roles = [r for r in _ROLE_TIERS if r not in one_to_one]
    return tiers, roles


# A model switch rebuilds agents, and a running turn is still using them. So the
# switch is saved at once, and a pipeline running a turn is rebuilt the moment the
# turn gives it back (PipelinePool.defer).
_model_change_lock = threading.Lock()


def _turn_running(thread_id: str | None = None, exclude: str = "") -> bool:
    """Is a turn in flight — any turn, or one in *thread_id* — other than the
    request *exclude*?"""
    with _reply_lock:
        return any((thread_id is None or entry.get("thread_id") == thread_id) and rid != exclude
                   for rid, entry in _run_registry.items())


def pipelines() -> list:
    """Every pipeline this host has built — one per conversation that ran at once."""
    if _pool is not None:
        return _pool.pipelines()
    return [_agent_ref] if _agent_ref is not None else []


def running_threads() -> list[str]:
    """The conversations with a turn running right now (the panel's green dot)."""
    if _pool is not None:
        return _pool.running_threads()
    with _reply_lock:
        return [e.get("thread_id") for e in _run_registry.values() if e.get("thread_id")]


PARALLEL_CHATS_MAX = 20


def _parallel_limit() -> int:
    """How many conversations may run at once (setting `parallel_chats`). Read
    each time a conversation needs an agent, so a change applies without a restart.
    Capped at PARALLEL_CHATS_MAX as a guard against a typo, not for any limit of
    the pool's own."""
    try:
        from src.utils.settings import load_settings
        n = int(load_settings().get("parallel_chats", 5) or 5)
    except Exception:  # noqa: BLE001
        n = 5
    return max(1, min(PARALLEL_CHATS_MAX, n))


def _new_pipeline():
    """Another pipeline for the pool — about half a second: the models' clients,
    MCP servers and caches are shared, only the agents are new."""
    from src.pipeline import create_pipeline
    pipeline = create_pipeline()
    logger.info("built another pipeline for a parallel conversation (%d in all)",
                len(pipelines()) + 1)
    return pipeline


def _apply_model_change(before: dict, force: bool = False) -> dict:
    """Rebuild the agents a settings change affects — now, or when the turn ends.

    *before* is :func:`src.utils.model_reload.fingerprint` taken before the change
    was written; *force* rebuilds every live agent (an API key changed, which no
    fingerprint of model names can see). Returns ``{"state", "rebuilt",
    "failures"}``, state being ``applied``, ``deferred`` or ``no_pipeline``.
    """
    from src.utils import model_reload

    if not pipelines():
        return {"state": "no_pipeline", "rebuilt": [], "failures": {}}
    with _model_change_lock:
        after = model_reload.fingerprint()
        names = (list(model_reload.LIVE_AGENTS) if force
                 else model_reload.changed_agents(before, after))
    if not names:
        return {"state": "applied", "rebuilt": [], "failures": {}}

    def _reload(pipeline):
        return model_reload.reload_live_agents(pipeline, names)

    # Idle pipelines are rebuilt now; one running a conversation's turn is rebuilt
    # the moment that turn gives it back, never out from under it.
    if _pool is not None:
        res = _pool.defer(_reload)
    else:
        res = {"now": [_reload(_agent_ref)], "later": 0}
    rebuilt: list = []
    failures: dict = {}
    for r, f in res["now"]:
        rebuilt += [x for x in r if x not in rebuilt]
        failures.update(f or {})
    if rebuilt or failures:
        logger.info("model change applied live: rebuilt %s%s", rebuilt or "nothing",
                    f"; could not rebuild {failures}" if failures else "")
    if res["later"]:
        return {"state": "deferred", "rebuilt": rebuilt, "failures": failures}
    return {"state": "applied", "rebuilt": rebuilt, "failures": failures}


def _switch_model(args: list[str]) -> list[dict]:
    """``/switch_model <target> <provider,model>`` — set the model for a tier, a
    single role, or everything.

    Writes to ``settings.local.json`` so the choice survives a restart: this picker
    lives in the composer bar and is how most model changes actually get made, so
    silently reverting it at the next start would be the bigger surprise. Every agent
    the change reaches is rebuilt in place — no restart — or, if a turn is running,
    the moment that turn ends (see src/utils/model_reload.py).
    """
    from src.agent import _ROLE_TIERS
    from src.utils.settings import set_local

    tiers, roles = _switch_targets()
    if len(args) < 2:
        return [_sys(
            "⚠️ Usage: `/switch_model <target> <provider,model>`\n\n"
            f"**Tiers** (the usual thing to switch): `{'`, `'.join(tiers)}`\n\n"
            f"**Single roles** — writes a per-role override that beats its tier: "
            f"`{'`, `'.join(roles)}`\n\n"
            "`all` sets every tier at once — e.g. `/switch_model all claude,claude-haiku-4-5`."
        )]
    target = args[0].lower().strip()
    llm_spec = args[1].strip()
    provider, _, model = llm_spec.partition(",")
    provider = provider.strip().lower()
    model = model.strip()

    from src.agent import _DASHSCOPE_PROVIDERS, _OPENAI_PROVIDERS, _GEMINI_PROVIDERS
    from src.utils import custom_providers as _cprov
    if provider not in ({"claude", "ollama", "strata"} | _DASHSCOPE_PROVIDERS | _OPENAI_PROVIDERS
                         | _GEMINI_PROVIDERS | set(_cprov.load())):
        return [_sys(f"❌ Unknown provider `{provider}`. Use `claude`, `ollama`, `strata`, "
                     "`dashscope`, `openai`, or `google`.")]

    # Resolve the target into the setting it writes and the roles it affects.
    if target == "all":
        overrides = {"llm": {"tiers": {t: llm_spec for t in tiers}}}
        affected = set(_ROLE_TIERS)
        what = f"All {len(tiers)} tiers"
    elif target in tiers:
        overrides = {"llm": {"tiers": {target: llm_spec}}}
        affected = {r for r, t in _ROLE_TIERS.items() if t == target}
        what = f"Tier `{target}`"
    elif target in roles:
        overrides = {"llm": {"pipeline": {target: llm_spec}}}
        affected = {target}
        what = f"Role `{target}`"
    else:
        return [_sys(f"❌ Unknown target `{target}`.\n\n"
                     f"Tiers: `{'`, `'.join(tiers)}`\n\n"
                     f"Roles: `{'`, `'.join(roles)}`\n\nOr `all`.")]

    from src.utils import model_reload
    try:
        before = model_reload.fingerprint()
    except Exception as exc:  # noqa: BLE001
        logger.debug("switch_model: could not fingerprint the models: %s", exc)
        before = {}
    try:
        set_local(overrides)
    except Exception as exc:  # noqa: BLE001
        return [_sys(f"❌ Could not save the setting: {exc}")]
    # The merged settings are cached in-process; refresh so the rebuilds below (and
    # the rest of this turn) read what we just wrote.
    try:
        from src.utils.settings import load_settings
        load_settings(refresh=True)
        from src.agent import _settings as get_settings
        _llm = get_settings().setdefault("llm", {})
        _llm.setdefault("tiers", {}).update(overrides["llm"].get("tiers", {}))
        _llm.setdefault("pipeline", {}).update(overrides["llm"].get("pipeline", {}))
    except Exception as exc:  # noqa: BLE001
        logger.debug("switch_model: settings cache refresh skipped: %s", exc)

    # Rebuild every agent the change reaches, in place. With nothing to compare
    # against, rebuild them all — slower, never wrong.
    change = _apply_model_change(before, force=not before)

    lines = [f"✅ {what} → `{llm_spec}` (saved to `settings.local.json`)."]
    if change["state"] == "deferred":
        lines.append("A conversation is running, so the switch reaches it the moment its "
                     "turn finishes — no restart needed.")
    elif change["state"] == "no_pipeline":
        lines.append("Takes effect when the agent starts.")
    else:
        rebuilt = change["rebuilt"]
        lines.append("Live now — no restart needed."
                     + (" Rebuilt: " + ", ".join(f"`{r}`" for r in rebuilt) + "."
                        if rebuilt else ""))
    if target in roles:
        lines.append(f"_`{target}` now ignores its `{_ROLE_TIERS.get(target)}` tier "
                     "until you clear the override in Settings._")
    if change["failures"]:
        lines.append("⚠️ Could not rebuild — these keep their previous model:\n"
                     + "\n".join(f"`{r}`: {err}" for r, err in change["failures"].items()))
    return [_sys("\n\n".join(lines))]


# ── Legacy ComfyUI → agent image-review bridge (kept) ─────────────────────────

def add_preview_job(job_id: str, label: str, origin_pos: list | None = None) -> None:
    with _lock:
        _pending_previews[job_id] = {"job_id": job_id, "label": label, "origin_pos": origin_pos or [100, 100]}


def clear_preview_job(job_id: str) -> None:
    with _lock:
        _pending_previews[job_id] = {"job_id": job_id, "clear": True}


def _dispatch_to_agent(message: str, image_paths: list[str], node_id: str | None) -> None:
    if _agent_ref is None:
        logger.error("No agent registered")
        return

    def _run():
        content = _build_content(message, image_paths)

        pipeline = _pool.acquire(f"review:{node_id or uuid.uuid4().hex}") if _pool else _agent_ref

        async def _stream():
            acc = []
            async for event in pipeline.stream_async(content):
                if isinstance(event, dict) and event.get("data"):
                    acc.append(event["data"])
            if node_id and acc:
                with _lock:
                    _node_responses[str(node_id)] = "".join(acc)

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(_stream())
        finally:
            _close_loop(loop)
            if _pool is not None:
                _pool.release(pipeline)

    threading.Thread(target=_run, name="agentY-review-dispatch", daemon=True).start()


# ── Model discovery (for the panel's quick-switch dropdown) ───────────────────
#
# The cloud vendors are enumerated **live** from their own ``/models`` endpoints
# so the dropdown never drifts as new models ship (Anthropic's list, and whatever
# the configured DashScope endpoint actually serves — which can include DeepSeek,
# GLM, Kimi alongside Qwen). Results are curated (snapshot/translation/OCR noise
# dropped), cached briefly, and fall back to the static catalogs below when an
# endpoint is unreachable. Each entry is [ "<provider>,<model>", "Display name" ]
# — the provider,model string is exactly what /switch_model expects.

# Fallbacks — used only when a provider's /models endpoint can't be reached.
_ANTHROPIC_FALLBACK = [
    ["claude,claude-fable-5-1", "Claude Fable 5.1"],
    ["claude,claude-opus-5-5", "Claude Opus 5.5"],
    ["claude,claude-sonnet-5-5", "Claude Sonnet 5.5"],
    ["claude,claude-haiku-5-5", "Claude Haiku 5.5"],
    ["claude,claude-opus-4-8", "Claude Opus 4.8"],
    ["claude,claude-sonnet-5", "Claude Sonnet 5"],
    ["claude,claude-haiku-4-5", "Claude Haiku 4.5"],
    ["claude,claude-sonnet-4-5", "Claude Sonnet 4.5"],
]
_DASHSCOPE_FALLBACK = [
    ["dashscope,qwen3.6-flash", "Qwen3.6 Flash"],
    ["dashscope,qwen3.7-plus", "Qwen3.7 Plus"],
    ["dashscope,qwen3-max", "Qwen3 Max"],
    ["dashscope,qwen3-coder-plus", "Qwen3 Coder Plus"],
    ["dashscope,deepseek-v4-pro", "DeepSeek V4 Pro"],
]
_OPENAI_FALLBACK = [
    ["openai,gpt-4o", "gpt-4o"],
    ["openai,gpt-4o-mini", "gpt-4o-mini"],
    ["openai,o3", "o3"],
]
_GEMINI_FALLBACK = [
    ["google,gemini-3.8-flash", "Gemini 3.8 Flash"],
    ["google,gemini-3.5-flash", "Gemini 3.5 Flash"],
    ["google,gemini-3.5-flash-lite", "Gemini 3.5 Flash Lite"],
    ["google,gemini-3.1-pro-preview", "Gemini 3.1 Pro Preview"],
    ["google,gemini-2.5-pro", "Gemini 2.5 Pro"],
    ["google,gemini-2.5-flash", "Gemini 2.5 Flash"],
]

# Live-list cache (avoid hitting the endpoints on every panel load).
_MODEL_CACHE: dict = {}
_MODEL_CACHE_TTL = 300  # seconds — full cache life once every vendor enumerated cleanly
_MODEL_CACHE_TTL_RETRY = 20  # seconds — short life when the live-only vendor (Ollama) was
# missing, so a startup race or a transient /api/tags timeout self-heals fast instead of
# hiding Ollama for a full TTL (it has no static fallback, unlike the cloud vendors).

# DashScope curation: drop dated snapshots and the translation / OCR variants —
# they bloat the dropdown without adding a distinct chat/coding/vision model.
_DS_SNAPSHOT_RE = re.compile(r"-\d{4}-\d{2}-\d{2}$")

# Cosmetic label prettifiers.
_MODEL_BRAND = {"qwen": "Qwen", "deepseek": "DeepSeek", "glm": "GLM",
                "kimi": "Kimi", "claude": "Claude"}
_MODEL_ACRONYM = {"vl": "VL", "ocr": "OCR", "moe": "MoE", "mt": "MT",
                  "a2b": "A2B", "a3b": "A3B", "a10b": "A10B", "a17b": "A17B",
                  "a22b": "A22B", "a35b": "A35B"}


def _dashscope_keep(mid: str) -> bool:
    """True if *mid* is a real, distinct model worth listing (not noise)."""
    if _DS_SNAPSHOT_RE.search(mid):
        return False
    if mid.startswith("qwen-mt") or "-mt-" in mid:
        return False
    if "ocr" in mid:
        return False
    return True


def _prettify_model_id(mid: str) -> str:
    """Turn a raw model id into a readable label (e.g. deepseek-v4-pro → DeepSeek V4 Pro)."""
    words: list[str] = []
    for tok in mid.split("-"):
        low = tok.lower()
        if low in _MODEL_ACRONYM:
            words.append(_MODEL_ACRONYM[low])
            continue
        m = re.match(r"^([a-z]+)(.*)$", tok)
        if m and m.group(1) in _MODEL_BRAND:  # brand prefix: qwen3.6 → Qwen3.6
            words.append(_MODEL_BRAND[m.group(1)] + m.group(2))
        elif tok:
            words.append(tok[:1].upper() + tok[1:])
    return " ".join(words) or mid


def _fetch_anthropic_models(key: str) -> list[list[str]]:
    """Live Anthropic model list (newest first) via GET /v1/models."""
    import requests  # noqa: PLC0415
    rows: list[tuple[str, list[str]]] = []
    after: str | None = None
    for _ in range(10):  # pagination guard
        params: dict = {"limit": 1000}
        if after:
            params["after_id"] = after
        resp = requests.get(
            "https://api.anthropic.com/v1/models",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            params=params, timeout=6,
        )
        resp.raise_for_status()
        j = resp.json()
        for m in j.get("data", []):
            mid = m.get("id")
            if mid:
                rows.append((m.get("created_at", ""),
                             [f"claude,{mid}", m.get("display_name") or mid]))
        if not j.get("has_more"):
            break
        after = j.get("last_id")
        if not after:
            break
    rows.sort(key=lambda t: t[0], reverse=True)
    return [pair for _, pair in rows]


def _fetch_dashscope_models(key: str, base_url: str) -> list[list[str]]:
    """Live DashScope model list via the OpenAI-compatible GET {base}/models.

    Curated (snapshot/translation/OCR variants dropped) and sorted by id so
    families group together.
    """
    import requests  # noqa: PLC0415
    if not base_url:
        raise ValueError("no DashScope base_url configured")
    resp = requests.get(base_url.rstrip("/") + "/models",
                        headers={"Authorization": f"Bearer {key}"}, timeout=6)
    resp.raise_for_status()
    ids = sorted({m.get("id", "") for m in resp.json().get("data", []) if m.get("id")})
    return [[f"dashscope,{mid}", _prettify_model_id(mid)]
            for mid in ids if _dashscope_keep(mid)]


# OpenAI curation: keep chat / reasoning models, drop the non-conversational ones
# (embeddings, audio, image, moderation, …) that the /models endpoint also lists.
_OPENAI_KEEP_RE = re.compile(r"^(gpt-|chatgpt|o[1-9])")
_OPENAI_DROP = ("embedding", "whisper", "tts", "audio", "realtime", "transcribe",
                "image", "dall-e", "moderation", "search", "instruct")
_GEMINI_DROP = ("embedding", "aqa", "imagen", "-vision", "tts", "live", "native-audio",
                "image", "transcribe", "robotics", "computer-use", "translate",
                "nano-banana", "customtools")


def _openai_keep(mid: str) -> bool:
    if not _OPENAI_KEEP_RE.match(mid):
        return False
    return not any(s in mid for s in _OPENAI_DROP)


def _gemini_keep(mid: str) -> bool:
    if "gemini" not in mid:
        return False
    return not any(s in mid for s in _GEMINI_DROP)


def _fetch_openai_models(key: str, base_url: str) -> list[list[str]]:
    """Live OpenAI model list (chat/reasoning only), newest first, via GET /models."""
    import requests  # noqa: PLC0415
    resp = requests.get(base_url.rstrip("/") + "/models",
                        headers={"Authorization": f"Bearer {key}"}, timeout=6)
    resp.raise_for_status()
    rows: list[tuple[int, list[str]]] = []
    for m in resp.json().get("data", []):
        mid = m.get("id", "")
        if mid and _openai_keep(mid):
            rows.append((int(m.get("created", 0) or 0), [f"openai,{mid}", mid]))
    rows.sort(key=lambda t: t[0], reverse=True)
    return [pair for _, pair in rows]


def _fetch_custom_models(provider_id: str, key: str, base_url: str) -> list[list[str]]:
    """The model ids of a custom OpenAI-compatible provider, via GET {base}/models
    (8 s). Raises on any failure; the caller still offers the provider."""
    import requests  # noqa: PLC0415
    resp = requests.get(base_url.rstrip("/") + "/models",
                        headers={"Authorization": f"Bearer {key}"}, timeout=8)
    resp.raise_for_status()
    body = resp.json()
    rows = body.get("data", []) if isinstance(body, dict) else (body if isinstance(body, list) else [])
    ids = sorted({str(m.get("id", "")) if isinstance(m, dict) else str(m) for m in rows} - {""})
    return [[f"{provider_id},{mid}", mid] for mid in ids]


def test_custom_provider(provider_id: str) -> dict:
    """Settings > Connections > Test: GET /models of a registered provider.
    {ok, count, error}."""
    from src.utils import custom_providers as cp  # noqa: PLC0415
    try:
        url, key = cp.connection(provider_id)
        models = _fetch_custom_models(provider_id, key, url)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "count": 0, "error": str(exc)}
    return {"ok": True, "count": len(models), "error": ""}


def _prettify_gemini_id(mid: str) -> str:
    """gemini-3.1-pro-preview → "Gemini 3.1 Pro Preview"."""
    return " ".join(t[:1].upper() + t[1:] for t in mid.split("-"))


def _fetch_gemini_models(key: str, base_url: str) -> list[list[str]]:
    """Live Gemini model list via the OpenAI-compatible GET {base}/models.

    Ids arrive namespaced (``models/gemini-…``); the ``models/`` prefix is stripped
    so the spec matches what the pipeline expects (``google,gemini-…``).
    """
    import requests  # noqa: PLC0415
    resp = requests.get(base_url.rstrip("/") + "/models",
                        headers={"Authorization": f"Bearer {key}"}, timeout=6)
    resp.raise_for_status()
    ids = {(m.get("id", "") or "").split("/")[-1] for m in resp.json().get("data", [])}
    keep = sorted(mid for mid in ids if mid and _gemini_keep(mid))
    return [[f"google,{mid}", _prettify_gemini_id(mid)] for mid in keep]


def _available_models() -> dict:
    """Return {vendor: [[spec, label], …]} for every vendor currently usable.

    Cloud vendors are enumerated live from their ``/models`` endpoints; if an
    endpoint is unreachable the static ``*_FALLBACK`` catalog is used instead.
    Ollama's installed models are listed live via ``GET {host}/api/tags``. A
    vendor appears only when reachable / configured.

    Never makes the settings page wait once a list exists: a stale one is
    answered at once and refreshed in the background. Listing takes seconds — the
    cloud vendors' endpoints, and on Windows a refused connection to an Ollama
    that isn't running — and with Ollama absent the list was only kept 20 s, so
    nearly every opening of the settings paid for all of it again.
    """
    now = time.time()
    cached = _MODEL_CACHE.get("groups")
    if cached is not None:
        ttl = _MODEL_CACHE.get("ttl", _MODEL_CACHE_TTL)
        if (now - _MODEL_CACHE.get("ts", 0)) >= ttl:
            _refresh_models_in_background()
        return cached
    return _list_models_now()


_MODEL_REFRESH = threading.Lock()


def _refresh_models_in_background() -> None:
    """One refresh at a time; a caller that finds one running just goes on."""
    if not _MODEL_REFRESH.acquire(blocking=False):
        return

    def _run():
        try:
            _list_models_now()
        except Exception as exc:  # noqa: BLE001 — the old list stays
            logger.debug("model list refresh failed: %s", exc)
        finally:
            _MODEL_REFRESH.release()

    threading.Thread(target=_run, name="model-list-refresh", daemon=True).start()


def _port_open(url: str, timeout: float = 0.3) -> bool:
    """Whether anything accepts connections at *url*'s host:port, quickly.

    A local service answers in milliseconds; one that isn't running costs a full
    second per address on Windows (it retries a refused connection), and
    "localhost" is two addresses. Only for hosts on this machine — a remote one
    is left to the real request and its own timeout.
    """
    import socket  # noqa: PLC0415
    from urllib.parse import urlparse  # noqa: PLC0415
    u = urlparse(url if "://" in url else "http://" + url)
    host, port = (u.hostname or "").lower(), u.port or 80
    if host not in ("localhost", "127.0.0.1", "::1"):
        return True
    for addr in (("127.0.0.1", socket.AF_INET), ("::1", socket.AF_INET6)):
        try:
            with socket.socket(addr[1], socket.SOCK_STREAM) as sock:
                sock.settimeout(timeout)
                if sock.connect_ex((addr[0], port)) == 0:
                    return True
        except OSError:
            continue
    return False


def _list_models_now() -> dict:
    """Ask every vendor now, and keep the answer (see _available_models)."""
    now = time.time()
    groups: dict[str, list] = {}

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if anthropic_key:
        try:
            models = _fetch_anthropic_models(anthropic_key)
            groups["Anthropic"] = models or list(_ANTHROPIC_FALLBACK)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Anthropic live model list failed (%s); showing the built-in fallback list", exc)
            groups["Anthropic"] = list(_ANTHROPIC_FALLBACK)

    dashscope_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("ALIBABA_API_KEY")
    if dashscope_key:
        try:
            from src.agent import _cfg  # noqa: PLC0415
            base = str(_cfg("DASHSCOPE_BASE_URL", "dashscope", "base_url", default="")) \
                or os.environ.get("DASHSCOPE_BASE_URL", "")
            models = _fetch_dashscope_models(dashscope_key, base)
            groups["Alibaba (DashScope)"] = models or list(_DASHSCOPE_FALLBACK)
        except Exception as exc:  # noqa: BLE001
            logger.warning("DashScope live model list failed (%s); showing the built-in fallback list", exc)
            groups["Alibaba (DashScope)"] = list(_DASHSCOPE_FALLBACK)

    # OpenAI and Google Gemini appear only when their key is configured — same
    # gate as the vendors above ("don't show if not set up").
    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        try:
            from src.agent import _cfg  # noqa: PLC0415
            base = str(_cfg("OPENAI_BASE_URL", "openai", "base_url",
                            default="https://api.openai.com/v1")) or "https://api.openai.com/v1"
            models = _fetch_openai_models(openai_key, base)
            groups["OpenAI"] = models or list(_OPENAI_FALLBACK)
        except Exception as exc:  # noqa: BLE001
            logger.warning("OpenAI live model list failed (%s); showing the built-in fallback list", exc)
            groups["OpenAI"] = list(_OPENAI_FALLBACK)

    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if gemini_key:
        try:
            from src.agent import _cfg  # noqa: PLC0415
            base = str(_cfg("GEMINI_BASE_URL", "google", "base_url",
                            default="https://generativelanguage.googleapis.com/v1beta/openai/")) \
                or "https://generativelanguage.googleapis.com/v1beta/openai/"
            models = _fetch_gemini_models(gemini_key, base)
            groups["Google (Gemini)"] = models or list(_GEMINI_FALLBACK)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Gemini live model list failed (%s); using fallback", exc)
            groups["Google (Gemini)"] = list(_GEMINI_FALLBACK)

    # Custom OpenAI-compatible providers (llm.custom_providers). Each is offered
    # even when its list cannot be fetched (empty group: the page lets a model id
    # be typed), as long as it is registered.
    try:
        from src.utils import custom_providers as _cp  # noqa: PLC0415
        for pid, entry in _cp.load().items():
            try:
                url, key = _cp.connection(pid)
                groups[entry["label"]] = _fetch_custom_models(pid, key, url)
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s model list failed (%s); offering it without a list", entry["label"], exc)
                groups[entry["label"]] = []
    except Exception as exc:  # noqa: BLE001
        logger.debug("custom providers unavailable: %s", exc)

    # Strata (a local model server, src/utils/strata.py): what it has loaded, and
    # the configured model when it is not running - GPU sharing stops it for every
    # render, and the menus must not lose it then.
    try:
        from src.utils import strata as _strata  # noqa: PLC0415
        _st_ids: list[str] = []
        if _port_open(_strata.config()["base_url"]):
            _st_ids = [m["id"] for m in _strata.models(timeout=3.0)]
        _st_conf = _strata.config()["model"]
        if _st_conf not in _st_ids:
            _st_ids.append(_st_conf)
        groups[_strata.LABEL] = [[f"strata,{mid}", mid] for mid in _st_ids]
    except Exception as exc:  # noqa: BLE001
        logger.debug("Strata model list unavailable: %s", exc)

    # Ollama has no static fallback — its models are known only from a live query,
    # so any miss (daemon not up yet, a slow /api/tags under GPU load) drops the
    # whole vendor. Track whether it was enumerated so a miss is cached only briefly
    # and retried, rather than hiding Ollama for the full TTL.
    ollama_seen = False
    try:
        import requests  # noqa: PLC0415
        from src.agent import _cfg  # noqa: PLC0415
        from src.utils.settings import ollama_host as _ollama_host  # noqa: PLC0415
        host = _ollama_host()
        if not _port_open(host):
            raise ConnectionError(f"nothing listening at {host}")
        resp = requests.get(f"{host}/api/tags", timeout=5)
        resp.raise_for_status()
        names = sorted({m.get("name", "") for m in resp.json().get("models", []) if m.get("name")})
        if names:
            groups["Ollama"] = [[f"ollama,{n}", n] for n in names]
            ollama_seen = True
    except Exception as exc:  # noqa: BLE001 — Ollama not running ⇒ hide the vendor
        logger.debug("Ollama model list unavailable: %s", exc)

    _MODEL_CACHE["groups"] = groups
    _MODEL_CACHE["ts"] = now
    _MODEL_CACHE["ttl"] = _MODEL_CACHE_TTL if ollama_seen else _MODEL_CACHE_TTL_RETRY
    return groups


# ── Application settings (.env auth keys + config/settings.json) ──────────────

# Auth / host keys surfaced in the settings modal even when absent from .env, so
# the user can fill them in. Any additional keys already present in .env are
# merged in on read.
# Auth/connection keys surfaced in the settings UI's ".env" section. Host/port
# (agent_server_url) and the conversation DB live in the settings files now, not here.
# The DashScope endpoint sits right beneath its API key; it is pre-seeded from the
# merged settings (llm.dashscope.base_url) in the GET so the field is never blank.
_KNOWN_ENV_KEYS = [
    "HF_TOKEN", "ANTHROPIC_API_KEY", "COMFYUI_API_KEY",
    "DASHSCOPE_API_KEY", "DASHSCOPE_BASE_URL",
    "DASHSCOPE_PAYG_API_KEY", "DASHSCOPE_PAYG_BASE_URL",
    "WORLDLABS_API_KEY", "WLT_MARBLE_API_KEY",
    # SpAItial Echo, the second world generator
    "SPAITIAL_API_KEY", "SPAITIAL_BASE_URL",
    # GPU providers of the viewer's Farm space (agenty_core.utils.gpu_pool); the URLs are optional overrides
    "VAST_API_KEY", "VAST_API_URL", "RUNPOD_API_KEY", "RUNPOD_API_URL",
    # Ayon pipeline (service-user key; see docs/dev/ayon.md)
    "AYON_API_KEY", "AYON_SERVER_URL",
    # Deadline render farm (all optional; see docs/setup/deadline.md)
    "DEADLINE_PATH", "DEADLINE_REPOSITORY", "DEADLINE_WEBSERVICE_URL", "DEADLINE_COMFYUI_PATH",
    "DEADLINE_COMFYUI_POOL", "DEADLINE_GROUP", "DEADLINE_OUTPUT_DIR",
    "DEADLINE_ROUTE_RUNS", "DEADLINE_FETCH_DIR", "DEADLINE_MAX_WAIT_MINUTES",
    # Where open-weight models run (local / hybrid / cloud); pins the execution.mode setting
    "AGENTY_EXECUTION_MODE",
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "GEMINI_API_KEY", "GEMINI_BASE_URL",
    # Slack bridge. Listed here so the settings UI offers the three fields the
    # workspace side cannot be set up without, rather than sending someone to a
    # text editor for the one integration whose whole point is not being at the
    # machine. SLACK_ALLOWED_USERS is not a secret and is deliberately not named
    # like one — it renders as a plain, readable field.
    "SLACK_BOT_TOKEN", "SLACK_APP_TOKEN", "SLACK_ALLOWED_USERS",
    # Slack channels (docs/setup/slack.md): where @mentions are answered, who may approve.
    "SLACK_ALLOWED_CHANNELS", "SLACK_APPROVERS",
]


# The services "Add API key" offers, so a key is added by naming the service and
# not by knowing its variable. key_env/url_env are the names the code reads
# (src/agent.py, src/main.py, src/utils/slack_*); default_url is what is used when
# the URL variable is unset. `fields` are further variables of the same service
# (Slack needs three). The MCP presets' env keys are appended by _services().
_BUILTIN_SERVICES = [
    {"id": "dashscope", "label": "Alibaba Model Studio (DashScope)",
     "key_env": "DASHSCOPE_API_KEY", "url_env": "DASHSCOPE_BASE_URL",
     "default_url": _DASHSCOPE_DEFAULT_URL,
     "help_url": "https://modelstudio.console.alibabacloud.com/?tab=model#/api-key",
     "hint": "The key and the endpoint must belong to the same plan and region (a mismatch answers 401). "
             "Pick the plan and region from the list or press Detect (one free GET /models). "
             "Token Plan and Coding Plan keys (sk-sp-...) are restricted by Alibaba to interactive coding "
             "tools, not backends like agentY, and have no image/video generation or embeddings: for those "
             "add a pay-as-you-go key below.",
     "endpoints": "dashscope",
     "fields": [{"env": "DASHSCOPE_PAYG_API_KEY", "label": "Pay-as-you-go key (generation, embeddings)", "secret": True},
                {"env": "DASHSCOPE_PAYG_BASE_URL", "label": "Pay-as-you-go endpoint", "secret": False}]},
    {"id": "anthropic", "label": "Anthropic", "key_env": "ANTHROPIC_API_KEY",
     "help_url": "https://console.anthropic.com/settings/keys"},
    {"id": "openai", "label": "OpenAI", "key_env": "OPENAI_API_KEY", "url_env": "OPENAI_BASE_URL",
     "default_url": "https://api.openai.com/v1",
     "help_url": "https://platform.openai.com/api-keys"},
    {"id": "gemini", "label": "Google Gemini", "key_env": "GEMINI_API_KEY", "url_env": "GEMINI_BASE_URL",
     "default_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
     "help_url": "https://aistudio.google.com/apikey"},
    {"id": "comfyui", "label": "ComfyUI", "key_env": "COMFYUI_API_KEY",
     "help_url": "https://platform.comfy.org/profile/api-keys"},
    {"id": "huggingface", "label": "Hugging Face", "key_env": "HF_TOKEN",
     "help_url": "https://huggingface.co/settings/tokens"},
    {"id": "worldlabs", "label": "World Labs", "key_env": "WORLDLABS_API_KEY",
     "help_url": "https://platform.worldlabs.ai/api-keys"},
    {"id": "worldlabs_marble", "label": "World Labs Marble (World API)", "key_env": "WLT_MARBLE_API_KEY",
     "help_url": "https://platform.worldlabs.ai/api-keys",
     "hint": "The Marble World API (splat worlds) is a separate service from Atlas and refuses the Atlas key; create a World API key on the platform. Its credits are separate too."},
    {"id": "spaitial", "label": "SpAItial Echo", "key_env": "SPAITIAL_API_KEY", "url_env": "SPAITIAL_BASE_URL",
     "default_url": "https://api.spaitial.ai",
     "help_url": "https://developers.spaitial.ai",
     "hint": "The second world generator (splat worlds from one picture, a 360 panorama or a prompt; the viewer's New world dialog, Engine: Echo). Keys start spt_live_. Billed in SpAItial credits: echo-2 160 (US$ 1.60), echo-hq 800."},
    {"id": "vast", "label": "vast.ai (Farm GPUs)", "key_env": "VAST_API_KEY", "url_env": "VAST_API_URL",
     "default_url": "https://console.vast.ai/api/v0",
     "help_url": "https://cloud.vast.ai/manage-keys/",
     "hint": "Rents GPUs for the viewer's Farm space (Farm > Machines > Add machines). The server URL is already "
             "set to vast.ai's API; leave it as it is. Works right after Save, no restart."},
    {"id": "runpod", "label": "RunPod (Farm GPUs)", "key_env": "RUNPOD_API_KEY", "url_env": "RUNPOD_API_URL",
     "default_url": "https://rest.runpod.io/v1",
     "help_url": "https://www.runpod.io/console/user/settings",
     "hint": "Rents GPUs for the viewer's Farm space (Farm > Machines > Add machines). The server URL is already "
             "set to RunPod's REST API (prices come from https://api.runpod.io/graphql); leave it as it is. "
             "Works right after Save, no restart."},
    {"id": "ayon", "label": "Ayon", "key_env": "AYON_API_KEY", "url_env": "AYON_SERVER_URL",
     "default_url": "https://bepic.ayon.app",
     "help_url": "https://ayon.ynput.io/docs/",
     "hint": "The service-user API key of your Ayon server (Settings -> Users -> a service user), not your own login. The URL defaults to the studio server https://bepic.ayon.app; change it for another studio. Used by the ayon-mcp server (projects, versions, comments). See docs/dev/ayon.md."},
    {"id": "slack", "label": "Slack", "key_env": "SLACK_BOT_TOKEN",
     "help_url": "https://api.slack.com/apps",
     "hint": "Bot token (xoxb-...). The app-level token needs connections:write. SLACK_ALLOWED_USERS is "
             "who may talk to the bot: empty means every message is refused. See docs/setup/slack.md.",
     "fields": [{"env": "SLACK_APP_TOKEN", "label": "App-level token (xapp-...)", "secret": True},
                {"env": "SLACK_ALLOWED_USERS", "label": "Allowed Slack member ids", "secret": False}]},
]


def _dashscope_endpoint_list() -> list[dict]:
    """Every documented DashScope endpoint (plan, region, url) for the Settings picker."""
    from agenty_core import dashscope_endpoints as ep  # noqa: PLC0415
    return [{"plan": p, "region": r, "url": u,
             "label": f"{ep.PLAN_LABELS[p]} - {ep.REGION_LABELS.get(r, r)}"}
            for (p, r), u in ep.ENDPOINTS.items()]


def detect_dashscope(key: str, payg: bool = False) -> dict:
    """Settings > Detect: which documented endpoint accepts this key (one free GET /models each,
    tried until one answers 200). Never echoes the key."""
    from agenty_core import dashscope_endpoints as ep  # noqa: PLC0415
    key = (key or "").strip() or (os.environ.get("DASHSCOPE_PAYG_API_KEY", "").strip() if payg
                                  else ep.chat_credentials()[0])
    if not key:
        return {"ok": False, "error": "Enter a DashScope key first (or save one)."}
    hit = ep.detect(key)
    if not hit:
        return {"ok": False, "error": "No documented endpoint accepted this key. Pick the plan and "
                                      "region by hand, or check the key."}
    plan, region, url = hit
    out = {"ok": True, "plan": plan, "region": region, "url": url,
           "label": f"{ep.PLAN_LABELS[plan]} - {ep.REGION_LABELS.get(region, region)}"}
    if plan != ep.PAYG:
        out["warning"] = ep.TERMS_WARNING + " " + ep.PAYG_NEEDED
    return out


def _services() -> list[dict]:
    """The services catalog the settings payload sends: the built-in ones, then
    every env key of the MCP presets (labelled by preset name)."""
    out = []
    for s in _BUILTIN_SERVICES:
        out.append({"id": s["id"], "label": s["label"], "key_env": s["key_env"],
                    "url_env": s.get("url_env", ""), "default_url": s.get("default_url", ""),
                    "help_url": s.get("help_url", ""), "hint": s.get("hint", ""),
                    "fields": [dict(f) for f in s.get("fields", [])],
                    "endpoints": _dashscope_endpoint_list() if s.get("endpoints") == "dashscope" else []})
    taken = {s["key_env"] for s in out} | {f["env"] for s in out for f in s["fields"]}
    try:
        from scripts import mcp_presets as _mp  # noqa: PLC0415
        presets = _mp.load_catalog()
    except Exception as exc:  # noqa: BLE001 - the catalog is optional
        logger.debug("MCP presets unavailable for the services list: %s", exc)
        presets = []
    for p in presets:
        keys = [k for k in p.get("env_keys", []) if k.get("key") and k["key"] not in taken]
        if not keys:
            continue
        first, rest = keys[0], keys[1:]
        out.append({"id": "mcp:" + p["id"], "label": p["name"], "key_env": first["key"],
                    "url_env": "", "default_url": "", "help_url": str(first.get("help_url") or ""),
                    "hint": str(first.get("label") or ""),
                    "fields": [{"env": k["key"], "label": str(k.get("label") or k["key"]),
                                "secret": _key_age.is_secret_key(k["key"])} for k in rest]})
        taken.update(k["key"] for k in keys)
    return out


def _custom_provider_list() -> list[dict]:
    from src.utils import custom_providers as cp  # noqa: PLC0415
    return [{"id": pid, **e} for pid, e in cp.load().items()]


def _env_path() -> Path:
    return _project_root() / ".env"


# ── Request admission ────────────────────────────────────────────────────────
# The rules live in src.utils.api_guard (pure, and tested there); this is the
# Flask end of them: read the settings, read the request, ask.
from src.utils import api_guard as _api_guard  # noqa: E402
from src.utils import user_auth as _user_auth  # noqa: E402
from src.utils import key_age as _key_age  # noqa: E402

# The port actually bound, recorded at startup. Needed to tell an Origin on our
# own port (a viewer page we served) from one that merely claims to be local.
_bound_port: int = 0
_bound_host: str = ""


def set_bound_port(port: int) -> None:
    """Record the port actually bound, for the Origin check's port rule."""
    global _bound_port
    _bound_port = int(port or 0)


def _security_settings() -> dict:
    try:
        from src.agent import _load_settings
        cfg = (_load_settings() or {}).get("security")
        return cfg if isinstance(cfg, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


# Refusals seen recently: {(path, reason) -> [first_logged_at, count]}. A panel
# that cannot authenticate does not fail once — it polls, so the same refusal
# arrives several times a second. Logging each one buries the startup banner, the
# key-age warning and every real error under a wall of identical lines, which is
# how a useful message becomes noise nobody reads.
_refusals: dict[tuple[str, str], list] = {}
_REFUSAL_QUIET_SECONDS = 60.0


def _log_refusal(method: str, path: str, why: str) -> None:
    """Say it once, then say how often it kept happening — not every time."""
    key = (str(path), str(why)[:60])
    now = time.time()
    seen = _refusals.get(key)
    if seen is None:
        # Count starts at 0, not 1: it counts what has been SUPPRESSED since the
        # last line, and this one is being printed. Starting at 1 made the summary
        # report the occurrence it had already reported.
        _refusals[key] = [now, 0]
        logger.warning("refused %s %s: %s", method, path, why)
        return
    seen[1] += 1
    if now - seen[0] < _REFUSAL_QUIET_SECONDS:
        return
    logger.warning("refused %s %s (%d more times in the last %ds): %s",
                   method, path, seen[1], int(now - seen[0]), why)
    _refusals[key] = [now, 0]


def _guard_verdict(request) -> tuple[bool, str]:
    """Admit this request? Memoised per request — before_request and after_request
    both need the answer, and settings reads are not free."""
    try:
        from flask import g
        cached = getattr(g, "_agentY_verdict", None)
        if cached is not None:
            return cached
    except Exception:  # noqa: BLE001
        g = None  # type: ignore[assignment]

    sec = _security_settings()
    try:
        from src.agent import _load_settings
        comfy = str((_load_settings() or {}).get("comfyui_url", "http://127.0.0.1:8188"))
    except Exception:  # noqa: BLE001
        comfy = "http://127.0.0.1:8188"

    # Per-user tokens (a server install): a request that carries one is let in
    # as that person, and the name travels with it (flask.g.agenty_user).
    user = None
    token = request.headers.get(_api_guard.TOKEN_HEADER, "")
    if _user_auth.enabled():
        token = _user_auth.bearer_or_header(request.headers) or token
        user = _user_auth.match_token(token)

    result = _api_guard.verdict(
        method=request.method,
        path=request.path,
        host_header=request.headers.get("Host", ""),
        origin=request.headers.get("Origin", ""),
        token=token,
        user_ok=user is not None,
        expected_token=_api_guard.session_token(_project_root()),
        agent_port=_bound_port,
        comfyui_url=comfy,
        allowed_hosts=tuple(sec.get("allowed_hosts") or ()),
        allowed_origins=tuple(sec.get("allowed_origins") or ()),
        check_origin=bool(sec.get("check_origin", True)),
        require_token=bool(sec.get("require_token", True)),
    )
    try:
        if g is not None:
            g._agentY_verdict = result
            g.agenty_user = user
    except Exception:  # noqa: BLE001
        pass
    return result


def _pricing_config_path() -> Path:
    return _project_root() / "config" / "pricing.json"


def _load_pricing_config() -> dict:
    """Return config/pricing.json (user-editable model prices, USD per Mtok)."""
    try:
        return json.loads(_pricing_config_path().read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"models": {}, "provider_defaults": {}}


def _save_pricing_config(data: dict) -> None:
    """Persist the whole config/pricing.json (replaces the file)."""
    _pricing_config_path().write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _git_commit(root: Path) -> str:
    """The checkout's HEAD commit (7 chars), read from .git without running git."""
    git_dir = root / ".git"
    try:
        if git_dir.is_file():   # a worktree: ".git" is a file naming the real dir
            target = git_dir.read_text(encoding="utf-8").split(":", 1)[1].strip()
            git_dir = (root / target).resolve()
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head[:7]
        ref = head[4:].strip()
        loose = git_dir / ref
        if loose.is_file():
            return loose.read_text(encoding="utf-8").strip()[:7]
        packed = git_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0][:7]
    except Exception:  # noqa: BLE001
        pass
    return ""


def _host_identity() -> dict:
    """Which agentY host is answering: its checkout and commit.

    A browser can keep talking to a different host than the one just updated — an
    address pinned in localStorage outranks discovery for as long as it answers, and
    a second checkout or a stale process answers just as well. Settings then shows
    another machine's (or an older version's) settings, and nothing said which.
    """
    root = _project_root()
    return {"root": str(root), "commit": _git_commit(root), "pid": os.getpid()}


def _settings_defaults_problem() -> str:
    try:
        from src.utils.settings import defaults_problem  # noqa: PLC0415
        return defaults_problem()
    except Exception:  # noqa: BLE001
        return ""


def _builtin_prices() -> dict:
    """``{model_id: {"in", "out"}}`` in USD per million tokens, from the built-in
    tables, for every model a provider lists right now. The pricing table shows
    these greyed out: the price a row falls back to when left blank."""
    from src.utils import costs as _costs  # noqa: PLC0415
    out: dict = {}
    try:
        groups = _available_models() or {}
    except Exception:  # noqa: BLE001
        return out
    for models in groups.values():
        for item in models if isinstance(models, list) else []:
            if not isinstance(item, (list, tuple)) or not item:
                continue
            model_id = str(item[0]).split(",", 1)[-1]
            prices = _costs._lookup_prices(model_id)
            if prices:
                out[model_id] = {"in": round(prices[0] * 1e6, 4), "out": round(prices[1] * 1e6, 4)}
    return out


# ── Token-usage overview ──────────────────────────────────────────────────────
# Parse the token-usage log (written by src.agent.TokenUsageHookProvider) into
# per-model aggregates for the "Token Usage" panel. Each line looks like:
#   2026-07-10 13:20:22 [orchestrator] tool=patch_workflow
#     delta=+623303in/+247out/+0cache_read/+0cache_write
#     total=…  cost=$53.16/tokens=… model=claude/claude-haiku-4-5
# The *delta* fields (per-call increments) are what we sum — the *total* column
# is a running accumulation and must not be summed. ``model=`` is recent; lines
# that predate it fall back to their role (keyed ``role:<role>``).
_RE_TOKENS_HEAD = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+\[([^\]]+)\]")
_RE_TOKENS_DELTA = re.compile(
    r"delta=\+?(-?\d+)in/\+?(-?\d+)out/\+?(-?\d+)cache_read/\+?(-?\d+)cache_write"
)
_RE_TOKENS_MODEL = re.compile(r"\bmodel=(\S+)")
# ``w1h=+N``: the part of the delta's cache writes billed at the one-hour rate.
_RE_TOKENS_W1H = re.compile(r"\bw1h=\+?(-?\d+)")
_RE_TOKENS_TOTAL = re.compile(r"total=(\d+)in/")
# ``src=reported dcost=<USD>``: the provider stated the cost of this line's delta;
# ``src=estimated`` / ``src=free``: priced from the table (absent on older lines).
_RE_TOKENS_SRC = re.compile(r"\bsrc=(reported|estimated|free)\b")
_RE_TOKENS_DCOST = re.compile(r"\bdcost=(\d+(?:\.\d+)?)")


def _cost_source(b: dict) -> str:
    """How a bucket's cost was arrived at: ``reported`` (every priced call carried
    the provider's own figure), ``estimated`` (none did), ``mixed``, or ``free``
    (local model)."""
    rep, est = b.get("calls_reported", 0), b.get("calls_estimated", 0)
    if rep and est:
        return "mixed"
    if rep:
        return "reported"
    if est:
        return "estimated"
    return "free" if b.get("calls", 0) else "estimated"


def _parse_token_usage(from_ts: float | None, to_ts: float | None) -> dict:
    """Aggregate the token-usage log by model within [from_ts, to_ts] (epoch secs).

    A thin wrapper over :func:`_aggregate_token_usage` with a simple range check.
    """
    def _accept(ts: float) -> bool:
        if from_ts is not None and ts < from_ts:
            return False
        if to_ts is not None and ts > to_ts:
            return False
        return True
    return _aggregate_token_usage(_accept)


def _partner_cost_in(accept) -> float:
    """USD of partner (API) credits measured inside the scope *accept* passes."""
    path = _project_root() / ".logs" / "partner_cost.jsonl"
    total = 0.0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                    if accept(float(row["ts"])):
                        total += float(row.get("usd") or 0.0)
                except (ValueError, KeyError, TypeError):
                    continue
    except OSError:
        return 0.0
    return round(total, 4)


def _aggregate_token_usage(accept) -> dict:
    """Aggregate the token-usage log by model, keeping lines *accept(ts)* passes.

    ``accept`` is ``Callable[[float], bool]`` over each line's epoch timestamp, so
    callers can scope by a simple ``[from, to]`` range (:func:`_parse_token_usage`)
    or by a set of per-turn windows (:func:`_parse_token_usage_thread`).

    Returns ``all_models`` (every model key ever seen — for the filter dropdown,
    independent of the scope), ``rows`` (per-model input/output/cache/cost/calls
    inside the scope), the summed ``total``, and the log's overall time range.
    """
    from src.agent import _load_settings
    from src.utils.costs import compute_cost_from_usage
    from src.utils.costs import input_side as compute_input_side

    class _Meta:
        """Minimal stand-in carrying model metadata for cost lookup."""
        __slots__ = ("_cost_meta",)

        def __init__(self, provider: str, model_id: str) -> None:
            self._cost_meta = {
                "provider": provider,
                "model_id": model_id,
                "is_ollama": provider == "ollama",
            }

    rel = (_load_settings() or {}).get("tokens_usage_log", "./.logs/tokens_usage.log")
    path = _project_root() / rel

    all_models: set[str] = set()
    agg: dict[str, dict] = {}
    log_min: float | None = None
    log_max: float | None = None

    def _bucket(key: str) -> dict:
        b = agg.get(key)
        if b is None:
            b = {"model": key, "input": 0, "output": 0,
                 "cache_read": 0, "cache_write": 0, "cost": 0.0, "calls": 0,
                 "cost_reported": 0.0, "cost_estimated": 0.0,
                 "calls_reported": 0, "calls_estimated": 0,
                 # Each token once. DashScope counts cache hits inside input,
                 # so input + cache_read would count them twice.
                 "tokens": 0,
                 # input-side tokens the cache hit rate is a share of
                 "hit_denom": 0}
            agg[key] = b
        return b

    if path.exists():
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                head = _RE_TOKENS_HEAD.match(line)
                if not head:
                    continue
                delta = _RE_TOKENS_DELTA.search(line)
                if not delta:
                    continue
                try:
                    ts = time.mktime(time.strptime(head.group(1), "%Y-%m-%d %H:%M:%S"))
                except (ValueError, OverflowError):
                    continue

                mm = _RE_TOKENS_MODEL.search(line)
                model = mm.group(1) if mm else ""
                key = model or f"role:{head.group(2)}"

                # Dropdown + log range span the whole file, not just the window.
                all_models.add(key)
                if log_min is None or ts < log_min:
                    log_min = ts
                if log_max is None or ts > log_max:
                    log_max = ts

                if not accept(ts):
                    continue

                # Clamp negatives: a fresh agent resets its accumulator, so the
                # first post-reset delta is already correct and never negative.
                d_in = max(0, int(delta.group(1)))
                d_out = max(0, int(delta.group(2)))
                d_cr = max(0, int(delta.group(3)))
                d_cw = max(0, int(delta.group(4)))
                w1h_m = _RE_TOKENS_W1H.search(line)
                d_w1h = max(0, int(w1h_m.group(1))) if w1h_m else 0

                b = _bucket(key)
                b["input"] += d_in
                b["output"] += d_out
                b["cache_read"] += d_cr
                b["cache_write"] += d_cw
                b["calls"] += 1
                if model:
                    _p, _, _mid = model.partition("/")
                    try:
                        b["hit_denom"] += compute_input_side(
                            {"inputTokens": d_in, "cacheReadInputTokens": d_cr,
                             "cacheWriteInputTokens": d_cw}, _Meta(_p, _mid))[3]
                    except Exception:
                        b["hit_denom"] += d_in + d_cr + d_cw
                else:
                    b["hit_denom"] += d_in + d_cr + d_cw

                # Recompute cost from *this delta* (the logged cost column is
                # cumulative and cannot be summed). Only possible when the model
                # is known; role-only historical lines contribute 0 cost.
                src_m = _RE_TOKENS_SRC.search(line)
                src = src_m.group(1) if src_m else "estimated"
                dc_m = _RE_TOKENS_DCOST.search(line)
                if src == "reported" and dc_m:
                    # The provider stated what this call cost: that beats any
                    # estimate (tokens are still counted below).
                    b["cost"] += float(dc_m.group(1))
                    b["cost_reported"] += float(dc_m.group(1))
                    b["calls_reported"] += 1
                    src = "reported"
                elif src == "free":
                    pass
                else:
                    b["calls_estimated"] += 1
                if model:
                    provider, _, model_id = model.partition("/")
                    try:
                        cost, tokens = compute_cost_from_usage(
                            {"inputTokens": d_in, "outputTokens": d_out,
                             "cacheReadInputTokens": d_cr, "cacheWriteInputTokens": d_cw,
                             "cacheWrite1hInputTokens": d_w1h},
                            _Meta(provider, model_id),
                        )
                        if src != "reported":
                            b["cost"] += cost
                            b["cost_estimated"] += cost
                        b["tokens"] += tokens
                    except Exception:
                        b["tokens"] += d_in + d_out
                else:
                    b["tokens"] += d_in + d_out

    rows = sorted(agg.values(), key=lambda r: r["input"] + r["output"], reverse=True)
    total = {"input": 0, "output": 0, "cache_read": 0,
             "cache_write": 0, "cost": 0.0, "calls": 0, "tokens": 0,
             "cost_reported": 0.0, "cost_estimated": 0.0,
             "calls_reported": 0, "calls_estimated": 0, "hit_denom": 0}
    for r in rows:
        for k in total:
            total[k] += r[k]
        r["cost_source"] = _cost_source(r)
    total["cost_source"] = _cost_source(total)
    for r in rows + [total]:
        for k in ("cost", "cost_reported", "cost_estimated"):
            r[k] = round(r[k], 4)
    # Comfy credits spent on paid partner nodes, measured from the balance (see
    # agenty_core.partner_credits). Apart from the LLM cost above, never summed into it.
    total["partner_cost"] = _partner_cost_in(accept)

    return {
        "ok": True,
        "all_models": sorted(all_models),
        "rows": rows,
        "total": total,
        "log_range": {"min": log_min, "max": log_max},
    }


# The token log is second-resolution and its timestamps are floored to the whole
# second, while conversation message timestamps are sub-second ``time.time()``
# floats. Pad each per-turn window by this many seconds so a tool call logged a
# hair before/after the bracketing message still falls inside the window. A few
# seconds is negligible in a single-user host where turns never interleave.
_THREAD_WINDOW_PAD_SECS = 3.0


def _thread_windows(thread_id: str) -> list[tuple[float, float]]:
    """Per-turn ``[start, end]`` epoch windows bracketing *thread_id*'s token use.

    A turn is a user message (saved on receipt) followed by the agent's work and
    then the assistant reply (saved on completion); every token-log line for the
    turn falls between the two. So each user message opens a window that closes at
    the next message's timestamp (its reply), or ``now`` for an in-flight turn.

    Using tight per-turn windows — rather than one ``[created_at, updated_at]``
    span — keeps a resumed conversation from also claiming the token usage of
    other conversations that ran in between. Falls back to the thread's own
    created/updated span if it somehow has no user messages.
    """
    try:
        from src.utils import conversation_store as cs
        thread = cs.get_thread(thread_id)
    except Exception:
        thread = None
    if not thread:
        return []
    msgs = thread.get("messages") or []
    now = time.time()
    windows: list[tuple[float, float]] = []
    for i, m in enumerate(msgs):
        if (m.get("role") or "") != "user":
            continue
        start = float(m.get("created_at") or 0)
        end = float(msgs[i + 1].get("created_at") or 0) if i + 1 < len(msgs) else now
        if end < start:
            end = now
        windows.append((start - _THREAD_WINDOW_PAD_SECS, end + _THREAD_WINDOW_PAD_SECS))
    if not windows:
        c0 = float(thread.get("created_at") or 0)
        c1 = float(thread.get("updated_at") or c0)
        if c1 >= c0 > 0:
            windows.append((c0 - _THREAD_WINDOW_PAD_SECS, c1 + _THREAD_WINDOW_PAD_SECS))
    return windows


def _parse_token_usage_thread(thread_id: str) -> dict:
    """Aggregate token usage for the conversation *thread_id* (the "Current run"
    scope in the Token Usage overview), summing over its per-turn windows."""
    windows = _thread_windows(thread_id)

    def _accept(ts: float) -> bool:
        return any(f <= ts <= t for (f, t) in windows)

    return _aggregate_token_usage(_accept)


# A gap larger than this between consecutive token-log lines starts a new "run"
# (one user turn is a contiguous burst of tool calls; the next turn follows a pause).
_RUN_GAP_SECS = 180.0


def _last_run_from_ts() -> float | None:
    """Epoch-secs start of the most recent run in the token log.

    A "run" is one orchestrator turn. The orchestrator's cumulative accumulator
    resets each turn, so a turn-start is an ``[orchestrator]`` line whose ``total``
    input equals its own ``delta`` input (a fresh accumulator) — the last such line
    starts the last run. Falls back to a time-gap heuristic (consecutive lines
    within ``_RUN_GAP_SECS`` are one run) when the log has no orchestrator lines
    (e.g. a legacy/non-free-agent run). Returns ``None`` on an empty/absent log.
    """
    from src.agent import _load_settings  # local import — matches _parse_token_usage
    rel = (_load_settings() or {}).get("tokens_usage_log", "./.logs/tokens_usage.log")
    path = _project_root() / rel
    if not path.exists():
        return None
    ts_all: list[float] = []
    orch_starts: list[float] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            head = _RE_TOKENS_HEAD.match(line)
            if not head:
                continue
            try:
                ts = time.mktime(time.strptime(head.group(1), "%Y-%m-%d %H:%M:%S"))
            except (ValueError, OverflowError):
                continue
            ts_all.append(ts)
            if head.group(2).strip() == "orchestrator":
                dm = _RE_TOKENS_DELTA.search(line)
                tm = _RE_TOKENS_TOTAL.search(line)
                if dm and tm and int(tm.group(1)) == int(dm.group(1)):
                    orch_starts.append(ts)
    if orch_starts:
        return orch_starts[-1]
    if not ts_all:
        return None
    ts_all.sort()
    j = len(ts_all) - 1
    while j > 0 and (ts_all[j] - ts_all[j - 1]) <= _RUN_GAP_SECS:
        j -= 1
    return ts_all[j]


def settings_payload(offline: bool = False) -> dict:
    """What Settings shows: the .env keys (masked), the merged settings, the model
    lists and pricing. Everything in it is read from files and the environment,
    so it is also what the settings page gets while this host is NOT running
    (src.utils.settings_offline, started by the ComfyUI extension) - *offline*
    then, which reads what was kept and asks ComfyUI nothing."""
    import copy
    from src.agent import _load_settings
    # Deep-copy: _load_settings() returns the shared cached merge, and we
    # mutate `settings` below (live user dir) — must not poison the cache.
    settings = copy.deepcopy(_load_settings())
    env = {k: "" for k in _KNOWN_ENV_KEYS}
    file_env = _read_env_file()
    env.update(file_env)
    # Show the DashScope endpoint (beneath its API key) even when it's not
    # overridden in .env — seed it from the merged settings so it's never blank.
    if not env.get("DASHSCOPE_BASE_URL"):
        ds_url = ((settings.get("llm") or {}).get("dashscope") or {}).get("base_url", "")
        if ds_url:
            env["DASHSCOPE_BASE_URL"] = ds_url
    # The other providers' endpoints likewise: what is used when nothing is set.
    for key, block, fallback in (("OPENAI_BASE_URL", "openai", "https://api.openai.com/v1"),
                                 ("GEMINI_BASE_URL", "google",
                                  "https://generativelanguage.googleapis.com/v1beta/openai/")):
        if not env.get(key):
            env[key] = str(((settings.get("llm") or {}).get(block) or {}).get("base_url") or fallback)
    # The Farm's GPU providers: show the API address in use, so nobody has to look it up.
    for sv in _BUILTIN_SERVICES:
        if sv["id"] in ("vast", "runpod") and not env.get(sv["url_env"]):
            env[sv["url_env"]] = sv["default_url"]
    # Show ComfyUI's live --user-directory rather than the static fallback.
    live_user_dir = _effective_comfyui_user_dir()
    if live_user_dir:
        settings["comfyui_user_dir"] = live_user_dir
    # Friendly names for the model tiers, so the mapping lives once in
    # src/agent.py instead of being duplicated in the settings JS.
    try:
        from src.agent import TIER_LABELS as _tier_labels
    except Exception:  # noqa: BLE001
        _tier_labels = {}
    _facts = _comfy_facts()
    return {
        # Masked, never the real values. This response used to carry every
        # API key in plaintext to anyone who asked, which — with the old
        # `Allow-Origin: *` — meant any website the user had open.
        "env": _masked_env(env),
        "env_keys": list(dict.fromkeys(_KNOWN_ENV_KEYS + list(env.keys()))),
        # Which variables .env really holds a value for, before the endpoints are
        # seeded with their defaults above: the page shows an endpoint only for these
        # or for a key that is set.
        "env_file_keys": sorted(k for k, v in file_env.items() if str(v or "").strip()),
        # The services "Add API key" offers.
        "services": _services(),
        # Registered OpenAI-compatible providers, for Connections and the model menus.
        "custom_providers": _custom_provider_list(),
        # Provider names a custom one may not take, so the page can say so before saving.
        "reserved_providers": sorted(__import__("src.utils.custom_providers", fromlist=["x"]).reserved()),
        "env_mask": _SECRET_MASK,
        # How long each key has been in place, so the panel can show the
        # same rotation warning the host prints at startup.
        "key_ages": _note_key_ages(),
        "key_age_limit": _max_key_age_days(),
        "settings": settings,
        "tier_labels": _tier_labels,
        "model_groups": _available_models(),
        "pricing": _load_pricing_config(),
        "pricing_builtin": _builtin_prices(),
        # Why the committed defaults could not be read, if they could not:
        # the panel would otherwise show only the local overrides, silently.
        "settings_problem": _settings_defaults_problem(),
        # Which host this is, shown in the Settings header.
        "host": _host_identity(),
        # Long-term memory's embedder choices and whether each can work here.
        "memory_embedders": _memory_embedders(),
        # The loader and saver nodes this ComfyUI offers per kind of file.
        "media_node_choices": _media_node_choices(refresh=not offline),
        # What a blank path setting comes to on this machine, so that Settings
        # shows where things go instead of an empty field.
        "setting_defaults": _setting_defaults(settings, _facts),
        # The folders ComfyUI loads models from besides its own (read-only: they
        # are ComfyUI's extra model paths, set where ComfyUI is started).
        "comfyui_extra_model_dirs": _extra_model_dirs(_facts),
        # What can be picked for the models the agent loads itself.
        "aux_model_choices": _aux_model_choices(settings, _facts),
        # The window local models are loaded with, and how it was arrived at.
        "ollama_window": _ollama_window_info(settings),
    }


def _ollama_window_info(settings: dict) -> dict:
    try:
        from src.utils import ollama_window as ow
        local = (settings.get("llm") or {}).get("ollama") or {}

        def number(key):
            try:
                return int(local.get(key) or 0)
            except (TypeError, ValueError):
                return 0
        setting = number("num_ctx")
        if setting > 0:
            out = {"window": setting, "auto": False, "why": "set by hand"}
        else:
            got = ow.auto()
            out = {"window": got["window"], "auto": True, "why": got.get("why", "")}
        # The answer's allowance, worked out from that window unless it was set.
        out["output"] = ow.output_allowance(number("max_tokens"), out["window"])
        out["output_auto"] = number("max_tokens") <= 0
        return out
    except Exception as exc:  # noqa: BLE001
        logger.debug("ollama window info unavailable: %s", exc)
        return {}


def _comfy_facts() -> dict:
    """What ComfyUI says of itself, for the settings page: ``{"argv", "root",
    "user_dir", "output_dir", "folders"}`` - empty values when it cannot be asked."""
    out = {"argv": [], "root": "", "user_dir": "", "output_dir": "", "folders": {}}
    try:
        from agenty_core.utils.comfyui_client import get_client, parse_argv_dir_flag
        stats = get_client().get("/system_stats")
        argv = stats.get("system", {}).get("argv", []) if isinstance(stats, dict) else []
        out["argv"] = [str(a) for a in argv]
        main = next((a for a in out["argv"] if a.replace("\\", "/").endswith("main.py")), "")
        out["root"] = str(Path(main).resolve().parent) if main else ""
        out["user_dir"] = str(parse_argv_dir_flag(argv, "--user-directory") or "")
        out["output_dir"] = str(parse_argv_dir_flag(argv, "--output-directory") or "")
        folders = get_client().get("/internal/folder_paths")
        out["folders"] = folders if isinstance(folders, dict) else {}
    except Exception as exc:  # noqa: BLE001
        logger.debug("settings: ComfyUI could not be asked about itself (%s)", exc)
    if out["root"]:
        out["user_dir"] = out["user_dir"] or str(Path(out["root"]) / "user")
        out["output_dir"] = out["output_dir"] or str(Path(out["root"]) / "output")
    return out


def _extra_model_dirs(facts: dict) -> list:
    """The folders ComfyUI loads models from besides its own ``models`` folder
    (its extra model paths), as it reports them: the parents of where it looks
    for checkpoints, loras, VAEs and diffusion models."""
    own = (str(Path(facts["root"]) / "models").lower().replace("\\", "/") if facts.get("root") else "")
    seen, out = set(), []
    for kind in ("checkpoints", "diffusion_models", "loras", "vae", "text_encoders", "controlnet"):
        for path in (facts.get("folders") or {}).get(kind) or []:
            parent = str(Path(str(path)).parent)
            key = parent.lower().replace("\\", "/")
            if key == own or key in seen:
                continue
            seen.add(key)
            out.append(parent)
    return out


def _setting_defaults(settings: dict, facts: dict | None = None) -> dict:
    """What the path settings of "Files & logs" come to on this machine, in
    full: ``{setting: absolute path}`` - a blank one resolved to where things
    really go, a relative one to the folder it is read against. A value that
    cannot be worked out (ComfyUI is not running) says so instead."""
    facts = facts if facts is not None else _comfy_facts()
    root = _project_root()
    comfy, user_dir, comfy_out = facts["root"], facts["user_dir"], facts["output_dir"]
    waiting = "known when ComfyUI is running"

    def under(base, value):
        value = str(value or "").strip()
        if value and Path(value).is_absolute():
            return str(Path(value))
        # normpath, not resolve(): a mapped drive stays the drive the user knows
        # it by instead of turning into its \\server\share name.
        return os.path.normpath(os.path.join(str(base), value)) if base else ""

    out = {
        "comfyui_dir": str(settings.get("comfyui_dir") or "").strip() or comfy or waiting,
        "comfyui_models_dir": str(settings.get("comfyui_models_dir") or "").strip()
        or (str(Path(comfy) / "models") if comfy else waiting),
        "comfyui_user_dir": str(settings.get("comfyui_user_dir") or "").strip() or user_dir or waiting,
        "output_workflows_dir": under(root, settings.get("output_workflows_dir"))
        if str(settings.get("output_workflows_dir") or "").strip()
        else (str(Path(user_dir) / "default" / "workflows" / "agentY") if user_dir else waiting),
        # Read against ComfyUI's output folder, not this checkout.
        "output_dir": under(comfy_out, settings.get("output_dir")) or waiting,
    }
    for key in ("comfyui_custom_templates_dir", "conversation_db", "message_history_log", "tokens_usage_log"):
        out[key] = under(root, settings.get(key))
    models = str(Path(comfy) / "models") if comfy else "ComfyUI's models folder"
    out["annotate.sam3_checkpoint"] = str(Path(models) / "sam3" / "sam3.safetensors")
    out["annotate.sam3_bpe"] = "inside the installed sam3 package, then the ComfyUI-SAM3 node"
    return out


# The decision models Ollama offers, whether or not they are on this machine yet.
_DECISION_MODELS = ("nimble", "clef-flash", "clef", "tev1:4b", "tev1:0.8b", "laya")
_FACE_MODELS = (("buffalo_l", "buffalo_l - accurate, about 330 MB"), ("buffalo_m", "buffalo_m"),
                ("buffalo_s", "buffalo_s - small, less sure of itself"), ("buffalo_sc", "buffalo_sc - smallest"),
                ("antelopev2", "antelopev2"))


def _aux_model_choices(settings: dict, facts: dict | None = None) -> dict:
    """What can be picked for each auxiliary model: ``{setting path: [{id, label}]}``."""
    facts = facts if facts is not None else _comfy_facts()
    out = {}
    have = []
    try:
        from src.utils import decision_models as _dm
        _dm.installed("")                                   # asks Ollama, at most once a minute
        have = [n for n in _dm._installed["names"] if "embed" not in n]
    except Exception:  # noqa: BLE001
        have = []
    bare = {n[:-7] if n.endswith(":latest") else n for n in have}
    decision = [{"id": n, "label": n + ("" if n in bare else "  - downloaded on first use")} for n in _DECISION_MODELS]
    decision += [{"id": n, "label": n} for n in sorted(bare) if n not in _DECISION_MODELS]
    out["decision.router_model"] = decision
    out["decision.prompt_check_model"] = decision
    out["likeness.face_model"] = [{"id": i, "label": label} for i, label in _FACE_MODELS]
    found = [{"id": "", "label": "Automatic - sam3/sam3.safetensors in ComfyUI's models folders"}]
    for folder in (facts.get("folders") or {}).get("sam3") or []:
        try:
            for f in sorted(Path(str(folder)).iterdir()):
                if f.is_file() and f.suffix.lower() in (".safetensors", ".pt", ".pth"):
                    found.append({"id": str(f), "label": str(f)})
        except OSError:
            continue
    out["annotate.sam3_checkpoint"] = found
    out["annotate.sam3_device"] = [{"id": "auto", "label": "auto - the graphics card when there is one"},
                                   {"id": "cuda", "label": "cuda"}, {"id": "cpu", "label": "cpu - a lookup takes about a minute"}]
    return out


def _media_node_choices(refresh: bool = True) -> dict:
    # Never waits for ComfyUI's node list: that can take most of a minute.
    try:
        from src.utils.media_nodes import choices_now
        return choices_now(refresh=refresh)
    except Exception as exc:  # noqa: BLE001
        logger.debug("media node choices unavailable: %s", exc)
        return {}


def _embedder_setting() -> dict:
    try:
        from src.utils.settings import load_settings
        return dict(((load_settings().get("memory") or {}).get("embedder")) or {})
    except Exception:  # noqa: BLE001
        return {}


def _memory_embedders() -> list:
    try:
        from src.utils.memory import embedder_choices
        return embedder_choices()
    except Exception as exc:  # noqa: BLE001
        logger.debug("embedder choices unavailable: %s", exc)
        return []


def settings_save(body: dict) -> dict:
    """Write a Settings save to .env, settings.local.json and the pricing file.
    Returns which parts changed. Files only: reloading the models of a running
    host is the route's business."""
    result: dict = {}
    env_updates = _drop_masked(body.get("env"))
    if isinstance(env_updates, dict) and env_updates:
        _update_env_file({str(k): "" if v is None else str(v)
                          for k, v in env_updates.items()})
        result["env_updated"] = sorted(env_updates.keys())
    # Keys taken out altogether ("Remove" in Authentication): the line leaves .env.
    gone = body.get("env_remove")
    if isinstance(gone, list) and gone:
        removed = _remove_env_keys([str(k) for k in gone])
        if removed:
            result["env_removed"] = removed
    settings_updates = body.get("settings")
    if isinstance(settings_updates, dict) and settings_updates:
        result["settings_updated"] = _update_settings_file(settings_updates)
    cp_change = _save_custom_providers(body.get("custom_providers"))
    if cp_change:
        result.update(cp_change)
        if cp_change.get("custom_providers_added") or cp_change.get("custom_providers_removed"):
            result["settings_updated"] = list(result.get("settings_updated") or []) + ["llm.custom_providers"]
    pricing_updates = body.get("pricing")
    if isinstance(pricing_updates, dict):
        _save_pricing_config(pricing_updates)
        result["pricing_updated"] = True
    return result


def _save_custom_providers(change) -> dict:
    """{"add": {id: {label, key_env, url_env, vision}}, "remove": [id]} from a Settings
    save, into llm.custom_providers of settings.local.json. A rejected entry is
    reported under "custom_providers_rejected" and not written."""
    if not isinstance(change, dict):
        return {}
    from src.utils import custom_providers as cp  # noqa: PLC0415
    from src.utils.settings import remove_local, set_local  # noqa: PLC0415
    out: dict = {}
    add, rejected = {}, {}
    for pid, entry in (change.get("add") or {}).items():
        pid = str(pid).strip().lower()
        why = cp.validate(pid, entry)
        if why:
            rejected[pid] = why
        else:
            add[pid] = cp.normalize(pid, entry)
    if add:
        set_local({"llm": {"custom_providers": add}})
        out["custom_providers_added"] = sorted(add)
    removed = [str(pid).strip().lower() for pid in (change.get("remove") or [])
               if remove_local(["llm", "custom_providers", str(pid).strip().lower()])]
    if removed:
        out["custom_providers_removed"] = removed
    if rejected:
        out["custom_providers_rejected"] = rejected
    if add or removed:
        _MODEL_CACHE.pop("groups", None)       # the menus list them: ask again
    return out


def _read_env_file() -> dict:
    """Parse the .env file into {KEY: value} (ignores comments / blank lines)."""
    out: dict[str, str] = {}
    path = _env_path()
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, _, val = s.partition("=")
        out[key.strip()] = val.strip()
    return out


def _update_env_file(updates: dict) -> None:
    """Write KEY=value updates into .env, preserving comments and key order.

    Existing keys are replaced in place; new keys are appended. ``os.environ`` is
    updated too so freshly-built agents pick the values up without a restart."""
    path = _env_path()
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True) if path.exists() else []
    seen: set[str] = set()
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key = s.split("=", 1)[0].strip()
        if key in updates:
            nl = "\n" if raw.endswith("\n") else ""
            lines[i] = f"{key}={updates[key]}{nl}"
            seen.add(key)
    missing = [k for k in updates if k not in seen]
    if missing:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] = lines[-1] + "\n"
        for k in missing:
            lines.append(f"{k}={updates[k]}\n")
    path.write_text("".join(lines), encoding="utf-8")
    for k, v in updates.items():
        os.environ[str(k)] = str(v)
    # A key that just changed should stop being "old" immediately, not at the next
    # restart — otherwise the one action the warning asks for appears not to work.
    _note_key_ages()


_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _remove_env_keys(keys: list) -> list:
    """Take *keys* out of .env - the whole line - and out of this process's
    environment. Comments and the other lines are left as they are. Returns the
    names that were there."""
    names = {k for k in keys if _ENV_NAME.match(k)}
    path = _env_path()
    if not names or not path.exists():
        return []
    kept, removed = [], []
    for raw in path.read_text(encoding="utf-8").splitlines(keepends=True):
        s = raw.strip()
        key = s.split("=", 1)[0].strip() if s and not s.startswith("#") and "=" in s else ""
        if key in names:
            removed.append(key)
            continue
        kept.append(raw)
    if removed:
        path.write_text("".join(kept), encoding="utf-8")
    for key in names:
        os.environ.pop(key, None)
    _note_key_ages()
    return sorted(set(removed))


# ── API-key age ──────────────────────────────────────────────────────────────

# What the settings API sends in place of a secret it will not disclose.
#
# A fixed string, carrying nothing of the value — not even the last few
# characters. The field name (HF_TOKEN) already says which credential it is, so a
# partial reveal would buy nothing and cost the one thing masking is for. Its
# other job is to be recognisable on the way back in: the panel only sends fields
# the user edited, but a save that did include an untouched field must not write
# the mask over the key.
_SECRET_MASK = "\u2022" * 8


def _masked_env(env: dict) -> dict:
    """The .env as the settings API is allowed to describe it.

    Secrets become the mask; everything else (endpoints, the Slack allow-list)
    keeps its real value, because those are settings the UI has to round-trip and
    none of them is a credential.
    """
    out: dict[str, str] = {}
    for key, value in (env or {}).items():
        text = str(value or "")
        out[key] = (_SECRET_MASK if (text and _key_age.is_secret_key(key)) else text)
    return out


def _drop_masked(updates: dict) -> dict:
    """Discard any incoming value that is just the mask we sent out.

    Belt and braces: today's panel only submits fields whose value changed, so
    this should never fire. It exists because the failure it prevents is
    unrecoverable and silent — the mask written into .env, the real key gone, and
    nothing to say so until the next API call fails with a 401.
    """
    return {k: v for k, v in (updates or {}).items()
            if not (isinstance(v, str) and v.strip("\u2022 ") == "" and v.strip())}


def _key_age_path() -> Path:
    """Beside settings.local.json: machine state, gitignored, not a secret itself."""
    return _project_root() / "config" / "key_ages.json"


def _max_key_age_days() -> float:
    raw = _security_settings().get("api_key_max_age_days",
                                   _key_age.DEFAULT_MAX_AGE_DAYS)
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return float(_key_age.DEFAULT_MAX_AGE_DAYS)


def _note_key_ages() -> list[dict]:
    """Fold the current .env into the age ledger and return the per-key report.

    Called at startup and after every settings save, so the ledger only ever
    describes keys that are really there.
    """
    try:
        env = _read_env_file()
        path = _key_age_path()
        ledger = _key_age.record(env, _key_age.load(path), env_path=_env_path())
        _key_age.save(path, ledger)
        return _key_age.report(env, ledger, _max_key_age_days())
    except Exception as exc:  # noqa: BLE001
        logger.debug("key-age bookkeeping skipped: %s", exc)
        return []


def _diff_leaves(old, new, prefix: tuple = ()) -> list:
    """Yield (path_tuple, value) for every scalar/list leaf in *new* that differs
    from *old* (recursing into dicts). Used to write only the changed leaves into
    settings.local.json, so the local override file stays a minimal delta."""
    changes: list = []
    if isinstance(new, dict):
        base = old if isinstance(old, dict) else {}
        for k, v in new.items():
            changes.extend(_diff_leaves(base.get(k), v, prefix + (k,)))
    else:
        if old != new:
            changes.append((prefix, new))
    return changes


def _update_settings_file(new_settings: dict) -> list:
    """Persist changed leaves from *new_settings* as machine overrides in
    config/settings.local.json (deep-merged over the committed TOML defaults),
    leaving the defaults untouched. Returns the applied dotted paths.

    Only leaves that differ from the current *effective* settings are written, so
    the local override file stays a minimal delta rather than a full copy.
    """
    from src.utils.settings import load_settings, set_local
    current = load_settings()
    updates = _diff_leaves(current, new_settings)
    if not updates:
        return []
    override: dict = {}
    applied: list = []
    for pathv, value in updates:
        node = override
        for k in pathv[:-1]:
            node = node.setdefault(k, {})
        node[pathv[-1]] = value
        applied.append(".".join(str(p) for p in pathv))
    set_local(override)
    # set_local dropped the central loader's cache (the single shared settings
    # object), so agents rebuilt after this POST read the new values.
    return applied


# ── Flask application ─────────────────────────────────────────────────────────

def _sse(obj: dict) -> str:
    """One SSE frame. Never raises — a frame it cannot render is still a frame.

    This runs inside the streaming generator, where an exception does not merely
    drop one event: it tears the generator down, so the `done` sitting behind it
    in the queue is never sent. The panel listens for exactly that, so it stays
    in its streaming state and ignores everything typed afterwards. The turn
    itself finished perfectly, which is why it reads as "the agent went quiet"
    rather than as a crash.

    So anything json cannot render is rendered with `str` instead. Losing the
    exact shape of one event is a far smaller thing than losing the end of the
    turn.
    """
    try:
        body = json.dumps(obj, ensure_ascii=False)
    except (TypeError, ValueError):
        try:
            body = json.dumps(obj, ensure_ascii=False, default=str)
        except Exception:  # noqa: BLE001 — a frame must come out regardless
            body = json.dumps({"type": "error",
                               "message": "an event could not be encoded"})
    return f"data: {body}\n\n"


def _stream_turn(q, rid: str, thread_id: str, poll: float = 15.0):
    """Yield one turn's SSE frames, ending — always — with `done`.

    Lifted out of the route so it can be driven directly. The failure this
    guards against is invisible from outside: the turn completes, the runner
    logs `post:emit_done`, and the panel still never hears about it.
    """
    # Breadcrumbed separately from the runner thread: if the runner logs
    # `post:emit_done` but the panel still hangs, the loss is on the wire
    # (or in the browser); if the runner never gets there, the turn is
    # parked and the keep-alive count below shows how long we waited.
    yield _sse({"type": "thread", "id": thread_id})
    # When it began, for the panel's clock (epoch seconds).
    yield _sse({"type": "request", "request_id": rid, "started": time.time()})
    idle = 0
    sent_done = False

    def _release():
        """The frame that lets the panel out of its streaming state.

        It listens for exactly one thing, so a turn that ends any other way
        leaves it deaf to everything typed afterwards until the tab is reloaded.
        """
        _wd.note(rid, "sse closing without a done — releasing the panel")
        return _sse({"type": "done"})

    try:
        while True:
            try:
                item = q.get(timeout=poll)
            except queue.Empty:
                idle += 1
                # Liveness check, not a timeout: a turn may legitimately be
                # silent for a long time (a video render). But if the runner
                # is no longer tracked, it exited without terminating this
                # queue — keep-aliving on would leave the panel streaming
                # forever, which is the "agent went quiet" failure. Close it
                # so the panel unblocks and can send again.
                if not _wd.is_in_flight(rid):
                    _wd.note(rid, "sse runner gone without done — closing stream")
                    yield _sse({"type": "error", "message":
                                "The turn ended without completing. "
                                "You can send another message."})
                    yield _sse({"type": "done"})
                    sent_done = True
                    break
                # Every ~2min of silence, mark it: a healthy turn is either
                # streaming events or finished, not quiet for minutes.
                if idle % 8 == 0:
                    _wd.note(rid, f"sse idle — {idle * poll:.0f}s with no event, still keep-alive")
                    # At ~2 and ~10 minutes of silence, say what the turn is
                    # waiting on — the thing a hang report is missing.
                    if idle in (8, 40):
                        _wd.dump_tasks(rid, f"no event for {idle * poll:.0f}s")
                yield ": keep-alive\n\n"  # keep the stream warm / defeat idle buffering
                continue
            if item is None:
                break
            if isinstance(item, dict) and item.get("type") == "done":
                _wd.note(rid, "sse yielding done")
                sent_done = True
            yield _sse(item)
        if not sent_done:
            yield _release()
    except GeneratorExit:
        # The client went away (tab closed, Stop, network). Recorded because
        # a disconnect mid-turn leaves the runner writing into a queue no
        # one drains — worth seeing in the trace next to the runner's phases.
        # Nothing to release: there is no one left to tell.
        _wd.note(rid, "sse client disconnected before done")
        raise
    except Exception as exc:  # noqa: BLE001
        # Something else killed the loop with the turn's `done` still in the
        # queue behind it. Name what broke — that is the one fact this trace
        # could not give before, and it is the difference between "the agent
        # went quiet again" and something to go and fix.
        _wd.note(rid, f"sse stream failed: {type(exc).__name__}: {exc}")
        if not sent_done:
            yield _release()
    finally:
        _wd.note(rid, "sse generator closed")


def _build_app():
    from flask import Flask, jsonify, request, Response, stream_with_context

    app = Flask("agentY_bridge")
    app.logger.disabled = True
    # Keep the summaries of finished turns for the turn API (idempotent).
    from src.utils import turn_api as _turn_api
    _turn_api.install()
    # Keep dict order as authored. The settings form is GENERATED from the settings
    # file, so that file's ordering is the only thing deciding what the user reads
    # first — and Flask alphabetises JSON keys by default, which was quietly
    # reordering it (putting "per-role overrides" above the tiers they inherit
    # from, for instance).
    try:
        app.json.sort_keys = False
    except AttributeError:  # Flask < 2.3
        app.config["JSON_SORT_KEYS"] = False

    # Magnific background auto-drop: when an async creation finishes, the watcher
    # downloads + stages the asset via this handler, then raises a notify_bus
    # event the panel drains (idle poll / live SSE) to drop it onto the canvas.
    try:
        from src.utils import magnific_watch
        magnific_watch.set_completion_handler(_handle_magnific_complete)
    except Exception as exc:  # noqa: BLE001
        logger.warning("magnific_watch wiring skipped: %s", exc)

    # ── Who may call this host ─────────────────────────────────────────────
    # This used to be `Access-Control-Allow-Origin: *` and nothing else, which
    # made every response readable by any page in any tab — including
    # GET /agentY/settings, which returns .env. See src.utils.api_guard for what
    # replaced it and why each check is there.
    # Every request is traced (turn_watchdog): POSTs get a line on arrival and on
    # answer, and any request still running after 30 s dumps every thread. The
    # part of the server outside a turn had no trace at all.
    @app.before_request
    def _trace_request():
        from flask import g
        g._wd_key = _wd.request_begin(request.method, request.path)

    @app.after_request
    def _trace_request_status(resp):
        from flask import g
        g._wd_status = resp.status_code
        return resp

    @app.teardown_request
    def _trace_request_end(exc):
        from flask import g
        status = f"error {type(exc).__name__}" if exc is not None else g.pop("_wd_status", "?")
        _wd.request_end(g.pop("_wd_key", None), status)

    @app.before_request
    def _guard():
        ok, why = _guard_verdict(request)
        if ok:
            return None
        _log_refusal(request.method, request.path, why)
        # 403 rather than 401: there is no credential the caller could supply that
        # would make a cross-site request acceptable, and a WWW-Authenticate
        # challenge would invite a browser to prompt for one.
        return jsonify({"ok": False, "error": why}), 403

    @app.after_request
    def _cors(resp):
        # Reflect the one origin we accepted, never "*". A reflected origin is
        # what lets the panel read its own responses while leaving every other
        # page with a CORS error — the browser enforces this on our behalf, which
        # is the only reason it works at all.
        origin = request.headers.get("Origin", "")
        if origin and _guard_verdict(request)[0]:
            resp.headers["Access-Control-Allow-Origin"] = origin
            # Caches sit between us and the panel (and the viewers are plain
            # pages). Without this a response allowed for one origin can be
            # replayed to another out of the browser cache.
            resp.headers["Vary"] = "Origin"
        resp.headers["Access-Control-Allow-Headers"] = f"Content-Type, Authorization, {_api_guard.TOKEN_HEADER}"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
        # A preflight the browser re-asks for on every request is a visible stall
        # on a panel that polls; ten minutes is short enough that a settings
        # change is not stuck behind it.
        resp.headers["Access-Control-Max-Age"] = "600"
        return resp

    # Seconds a finished stream's connection may still take to wind down.
    _STREAM_END_TIMEOUT = 2.0

    def _sse_response(generator):
        """Wrap an SSE generator in a Response with buffering defeated.

        ``direct_passthrough`` stops Werkzeug from re-buffering the body, and the
        no-cache / no-transform / X-Accel-Buffering headers stop any intermediary
        (or the browser) from coalescing frames — so events reach the panel as
        soon as they're yielded rather than in a batch.

        Because ``direct_passthrough`` bypasses Werkzeug's usual str→bytes
        encoding, the WSGI server asserts every chunk is ``bytes``. Our
        generators yield ``str`` (``_sse`` frames, keep-alive comments), so
        encode each chunk to UTF-8 here — the single boundary every SSE stream
        passes through."""
        # After the body, Werkzeug reads whatever else arrives on the socket and
        # waits for ten megabytes or the client hanging up. A client that sends
        # anything and then holds the connection parks that thread for good, so
        # the read is given a bound once the stream is over: it then ends as a
        # dropped connection, which is what it is.
        sock = request.environ.get("werkzeug.socket")

        def _encoded():
            try:
                for chunk in generator:
                    yield chunk.encode("utf-8") if isinstance(chunk, str) else chunk
            finally:
                try:
                    if sock is not None:
                        sock.settimeout(_STREAM_END_TIMEOUT)
                except Exception:  # noqa: BLE001
                    pass
        resp = Response(stream_with_context(_encoded()), mimetype="text/event-stream")
        resp.headers["Cache-Control"] = "no-cache, no-transform"
        resp.headers["X-Accel-Buffering"] = "no"
        # "close", and it matters. This server (Werkzeug's) does not do keep-alive:
        # it answers one request per connection and adds this header itself unless
        # one is already set. For a long time one was - "keep-alive" - so the
        # browser kept every finished turn's connection as reusable and sent its
        # NEXT request to the host down it. Werkzeug, done with the response, was
        # draining whatever arrived on that socket (serving.py, after the body),
        # so the request was swallowed and never answered. One turn, one request
        # lost: a long poll that never came back, a panel save, or the next
        # message - and with six connections per host the panel went silent for
        # good after a handful of turns. That was "hangs after 'Orchestrator
        # finished'": the turn had ended and said so; the page could no longer
        # reach the host to hear anything else.
        resp.headers["Connection"] = "close"
        resp.direct_passthrough = True
        return resp

    # ── Health / commands ──────────────────────────────────────────────────
    @app.route("/agentY/health", methods=["GET"])
    def health():
        # project_root lets the panel tell the ComfyUI extension where this host
        # lives (browser-mediated self-registration), so the "Start server" button
        # can relaunch it later with no env var or manual config.
        extra = {}
        # A panel names itself and the conversation it shows: that is what lets a
        # turn nobody streams find ITS panel (src/utils/canvas_target.py).
        client = request.args.get("client", "")
        if client:
            canvas_target.touch(client, request.args.get("thread", ""))
        if request.args.get("deep", "").lower() in ("1", "true", "yes"):
            # For a service manager or a proxy's upstream check: the facts a
            # server install cares about. Not in the default answer, which the
            # panel polls every few seconds and which stays exactly as it was.
            extra["server"] = _server_health()
        return jsonify({**extra, "status": "ok", "pipeline": _agent_ref is not None,
                        # Conversations with a turn running now — the green dot in
                        # the panel's conversation list — and how many may run.
                        "running_threads": running_threads(),
                        "parallel_chats": _pool.max_size if _pool is not None else 1,
                        "project_root": str(_project_root()),
                        # ...and which script restarts it. The panel forwards this
                        # to the extension, which would otherwise have to guess an
                        # operating system it cannot see.
                        "launcher": _launcher_name(),
                        # "post me the graph on your next tick" — how a turn with
                        # no browser behind it (Slack) gets to see the canvas.
                        "want_canvas": canvas_wanted(client),
                        "boot_id": _BOOT_ID, "uptime": round(time.time() - _BOOT_TIME, 1)})

    @app.route("/agentY/canvas_ack", methods=["POST", "OPTIONS"])
    def canvas_patch_ack():
        """The panel saying it applied (or could not apply) a canvas patch."""
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        pid = str(body.get("patch_id") or "")
        if not pid:
            return jsonify({"ok": False, "error": "patch_id is required"}), 400
        got = canvas_ack.ack(pid, bool(body.get("ok")), applied=body.get("applied"),
                             missed=[str(m) for m in (body.get("missed") or [])][:10],
                             duplicated=[d for d in (body.get("duplicated") or [])
                                         if isinstance(d, dict)][:20],
                             error=str(body.get("error") or "")[:300])
        return jsonify({"ok": True, "accepted": got})

    @app.route("/agentY/canvas", methods=["POST", "OPTIONS"])
    def canvas_snapshot():
        """The panel answering `want_canvas` — the same payload it sends with a
        message, minus the message."""
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        client = str(body.get("client") or "")
        if client:
            canvas_target.touch(client, str(body.get("thread_id") or ""))
        remember_canvas(body.get("canvas_prompt"), body.get("canvas_hooks"),
                        body.get("canvas_selection"), client=client,
                        history_selection=body.get("history_selection"),
                        viewer_state=body.get("viewer_state"))
        return jsonify({"ok": True})

    @app.route("/agentY/commands", methods=["GET"])
    def commands():
        return jsonify(SLASH_COMMANDS)

    @app.route("/agentY/diag", methods=["GET"])
    def diag():
        """In-flight turns and every thread's stack, live.

        For the "panel went quiet after a turn" failure: hit this while it is
        stuck and the answer is in the response — which phase the turn is parked
        in, and the exact frame its thread is blocked on. ``?stacks=0`` returns
        just the phase summary. Read-only.
        """
        want = request.args.get("stacks", "1").lower() not in ("0", "false", "no")
        return jsonify(_wd.snapshot(include_stacks=want))

    # ── In-flight runs ──────────────────────────────────────────────────────
    # The panel has one DOM and one stream, so it can lose track of a turn: a
    # reload drops the SSE connection outright, and switching conversations puts
    # the running one off-screen. Without somewhere to ask, it cannot tell "still
    # working" from "finished while you were away" — the difference between a
    # spinner worth waiting on and one that never clears.
    @app.route("/agentY/runs", methods=["GET"])
    def active_runs():
        with _reply_lock:
            runs = [{"request_id": rid, "thread_id": v.get("thread_id")}
                    for rid, v in _run_registry.items()]
        for r in runs:
            # A question actually open — not "registered in _reply_registry",
            # which every turn is from its start (it holds the turn's QA queue).
            # Reported that way, every running turn looked like one waiting on an
            # answer: a panel following it showed Send instead of Stop and sent
            # what was typed as the answer.
            r["awaiting_reply"] = turn_bus.asking(r["request_id"])
            t = turn_bus.turn(r["request_id"])
            r["origin"] = t.origin if t is not None else ""
        # …and those that just ended, for a panel whose poll fell either side of
        # a short turn it did not start (see turn_bus.recent).
        recent = [{"request_id": t.request_id, "thread_id": t.thread_id,
                   "origin": t.origin, "ended": ended}
                  for t, ended in turn_bus.recent()]
        return jsonify({"runs": runs, "recent": recent, "now": time.time()})

    # A turn this panel did not start — a shot, a lead woken by its shots, one
    # from Slack, or its own after a reload — replayed from its start and then
    # followed live, as the stream of a turn it did start would have been.
    @app.route("/agentY/runs/<rid>/stream", methods=["GET"])
    def run_stream(rid):
        t = turn_bus.turn(rid)
        thread_id = t.thread_id if t is not None else (request.args.get("thread_id") or "")

        def gen():
            yield _sse({"type": "thread", "id": thread_id})
            # With the message that started the turn: a panel that had this
            # conversation open before it started has not seen it.
            yield _sse({"type": "request", "request_id": rid, "watching": True,
                        "text": t.text if t is not None else "",
                        "started": t.started if t is not None else None})
            ended = False
            index = -1
            for ev in turn_bus.follow(rid):
                if ev is None:
                    yield ": keep-alive\n\n"
                    continue
                index += 1
                kind = ev.get("type")
                if kind == "done":
                    ended = True
                # Watching is looking: a replayed turn must not put its files or
                # its edits on the canvas again (the turn did, if it was going to).
                #
                # Except what only a watcher CAN deliver. A turn nobody started
                # from the panel - a lead woken by its branches - has no page of
                # its own, so a review it raises would never reach the canvas:
                # the collector stayed as an earlier run left it, and the agent
                # was then told it held the approved set. Those few patches go to
                # the first page watching, once.
                if kind == "canvas_patch" and not _watch_may_edit(t, rid, index, ev,
                                                                  request.args.get("client", "")):
                    continue
                if kind == "output":
                    ev = {**ev, "drop": False}
                yield _sse(ev)
            if not ended:
                yield _sse({"type": "done"})
        return _sse_response(gen())

    # ── Turn API: another program asks agentY to do something ──────────────
    # The panel streams a turn it started and draws it. A top-level agent (Claude
    # Code, an MCP client) wants the opposite: hand over a message, get ONE
    # structured answer when the turn is over. These routes start a turn exactly as
    # the panel would (same orchestrator, skills, hooks) and fold its events from
    # the turn bus into that answer (src/utils/turn_api.py). They sit behind the
    # same admission guard as everything else: Host/Origin rules, and the session
    # token a local client reads from the .agenty_token file (see docs/integrations/turn-api.md).
    @app.route("/agentY/turns", methods=["GET", "POST", "OPTIONS"])
    def api_turns():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import turn_api
        if request.method == "GET":
            return jsonify({"turns": turn_api.recent_turns()})
        body = request.get_json(silent=True) or {}
        paths = body.get("image_paths") or body.get("attachments") or []
        if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
            return jsonify({"error": "attachments must be a list of file paths"}), 400
        try:
            from flask import g
            canvas = body.get("canvas") or ""
            if not isinstance(canvas, str):
                raise ValueError('canvas must be "none", "conversation" or a panel client id')
            rid, tid = _api_start_turn(body.get("message"), paths,
                                       body.get("thread_id") or body.get("conversation") or "",
                                       body.get("title") or "",
                                       user=getattr(g, "agenty_user", None),
                                       canvas=canvas)
        except ValueError as exc:
            busy = "already running" in str(exc)
            full = "queue is full" in str(exc)
            return jsonify({"error": str(exc)}), (409 if busy else 429 if full else 400)
        out = {"turn_id": rid, "conversation": tid, "status": "running"}
        ticket = _api_tickets.get(rid)
        if ticket is not None and ticket.state == "queued":
            from src.utils import turn_queue
            out.update(status="queued", position=turn_queue.shared().position(ticket))
        return jsonify(out), 202

    @app.route("/agentY/queue", methods=["GET", "OPTIONS"])
    def api_queue():
        """Who is running and who is waiting, in order. Read-only."""
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import turn_queue
        return jsonify(turn_queue.shared().snapshot())

    @app.route("/agentY/turns/<rid>", methods=["GET", "OPTIONS"])
    def api_turn(rid):
        """The turn as it stands. ``?wait=<seconds>`` holds the request until the
        turn ends or stops to ask something (a client polls in slices)."""
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import turn_api
        try:
            wait = max(0.0, min(float(request.args.get("wait", "0")), 120.0))
        except ValueError:
            wait = 0.0
        if wait:
            turn_bus.wait(rid, wait)
        out = turn_api.current(rid)
        ticket = _api_tickets.get(rid)
        if out is None and ticket is not None and ticket.state == "queued":
            from src.utils import turn_queue
            return jsonify({"turn_id": rid, "status": "queued",
                            "position": turn_queue.shared().position(ticket)})
        if out is None:
            return jsonify({"error": "unknown turn (finished turns are kept for the "
                            "last 100, and not across a host restart)"}), 404
        return jsonify(out)

    # Stop every running shot of a lead — the lead's own turn may long be over.
    @app.route("/agentY/threads/<tid>/shots/stop", methods=["POST", "OPTIONS"])
    def thread_shots_stop(tid):
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import shots as _shots
        mine = cs.shot_of(tid)
        lead = mine["lead_id"] if mine else tid
        return jsonify({"ok": True, "lead_id": lead, "stopped": _shots.stop_all(lead)})

    # A lead's shots and where each stands (the panel's shot strip).
    @app.route("/agentY/threads/<tid>/shots", methods=["GET"])
    def thread_shots(tid):
        from src.utils import shots as _shots
        mine = cs.shot_of(tid)
        lead = mine["lead_id"] if mine else tid
        lead_t = cs.get_thread(lead) or {}
        return jsonify({"lead_id": lead, "lead_title": lead_t.get("title", ""),
                        "is_shot": bool(mine), "shots": _shots.status(lead)})

    # The run as the host has it on record: the panel's plan overview.
    @app.route("/agentY/threads/<tid>/plan", methods=["GET"])
    def thread_plan(tid):
        from src.utils import run_ledger as _rl
        from src.utils import shots as _shots
        lead = _rl.lead_of(tid)
        try:
            shots = _shots.status(lead)
        except Exception:  # noqa: BLE001
            shots = []
        try:
            plan = _rl.plan(lead, shots, _shots.scope_of)
        except Exception:  # noqa: BLE001 - an unreadable ledger is an empty overview
            plan = {"summary": {}, "line": "", "groups": []}
        # The plan the agent last wrote in THIS conversation (a branch has its own).
        from src.utils import proposed_plan as _pp
        proposal = _pp.get(tid)
        return jsonify({"ok": True, "lead_id": lead,
                        "lead_title": (cs.get_thread(lead) or {}).get("title", ""),
                        "is_shot": lead != tid, "shots": shots, **plan,
                        "proposal": proposal})

    # The user closing the written plan in the overview.
    @app.route("/agentY/threads/<tid>/plan/proposal", methods=["DELETE"])
    def thread_plan_proposal_clear(tid):
        from src.utils import proposed_plan as _pp
        _pp.clear(tid)
        return jsonify({"ok": True})

    # ── CLI-side status notices (memory init, model pulls, …) ───────────────
    # The panel drains this on connect (so startup lines that predate it still
    # show) and after each turn; live lines during a turn arrive as SSE
    # ``status_line`` events. ``since`` is the highest seq already shown, so this
    # never re-returns a line already delivered live.
    @app.route("/agentY/status", methods=["GET"])
    def status_feed():
        try:
            since = int(request.args.get("since", "0") or 0)
        except (TypeError, ValueError):
            since = 0
        return jsonify(status_bus.snapshot(since))

    # ── Structured background notifications (Magnific auto-drop, …) ─────────
    # The panel polls this on an idle timer (there's no live SSE between turns)
    # and also on connect / after each turn; ``since`` is the highest seq it has
    # already handled so a completion delivered live during a turn isn't
    # re-dropped. See :mod:`src.utils.notify_bus`.
    @app.route("/agentY/notifications", methods=["GET"])
    def notifications_feed():
        try:
            since = int(request.args.get("since", "0") or 0)
        except (TypeError, ValueError):
            since = 0
        snap = notify_bus.snapshot(since)
        # `pending` = background generations still being watched. The panel uses
        # it to stop the idle poll once nothing is in flight (re-arming on the
        # next turn), so an idle tab isn't polling this endpoint forever.
        try:
            from src.utils import magnific_watch
            snap["pending"] = magnific_watch.active_count()
        except Exception:  # noqa: BLE001
            snap["pending"] = 0
        # A turn nobody streams (a shot) puts its results on this bus too, so the
        # panel keeps polling while one is running.
        try:
            snap["pending"] += sum(1 for t in turn_bus.active() if getattr(t, "origin", "panel") != "panel")
        except Exception:  # noqa: BLE001
            pass
        return jsonify(snap)

    # ── Canvas probes: ask the open page something and wait for its answer ──
    # The one place the host asks the PAGE a question. Deliberately not on the
    # SSE stream: that drains inside the orchestrator's event loop, so a tool
    # blocked on an answer would be holding the channel meant to deliver it.
    # ── Tool permission prompts ────────────────────────────────────────────
    # Long-polled on its own connection, for the reason canvas_probe is: the
    # agent thread is BLOCKED inside the tool while this question is outstanding,
    # so nothing that rides on the turn's own stream could deliver it.
    @app.route("/agentY/permission", methods=["GET", "OPTIONS"])
    def permission_take():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import tool_permissions as tp
        # ?wait=N holds the connection open until there is something to say. The
        # panel used to ask every second or so instead, which cost two requests a
        # second through the access log — the token header makes even a GET a
        # non-simple request, so each poll is a preflight and then the poll.
        try:
            wait = min(30.0, max(0.0, float(request.args.get("wait", 0))))
        except (TypeError, ValueError):
            wait = 0.0
        # "pending" lets a panel that is showing a card notice the host stopped
        # waiting for it (timed out, turn stopped) and remove the stale card.
        found = tp.take(wait)
        return jsonify({"request": found, "granted": tp.granted_for_session(),
                        "pending": tp.pending_ids()})

    @app.route("/agentY/permission/reply", methods=["POST", "OPTIONS"])
    def permission_reply():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import tool_permissions as tp
        body = request.get_json(silent=True) or {}
        ok = tp.answer(str(body.get("permission_id") or ""),
                       bool(body.get("allowed")),
                       remember=bool(body.get("remember")),
                       note=str(body.get("note") or ""))
        # False means the waiter gave up first (the timeout ran out, or the turn
        # was stopped). Reported rather than treated as an error: the panel should
        # take the prompt down either way.
        return jsonify({"ok": ok, "expired": not ok})

    # A render with World Labs Atlas that the ComfyUI Image Viewer asked for (its "Render with Atlas"
    # button, through ComfyUI: the viewer has neither agenty_core nor the key). The core function is
    # the same one the agent's atlas_render_view tool runs; see src.utils.atlas_render_jobs.
    from src.utils.atlas_render_jobs import AtlasRenderJobs as _AtlasRenderJobs
    _atlas_jobs = _AtlasRenderJobs(deliver=_deliver_atlas_render)

    @app.route("/agentY/atlas_render", methods=["GET", "POST", "OPTIONS"])
    def atlas_render():
        if request.method == "OPTIONS":
            return "", 204
        if request.method == "GET":
            job = _atlas_jobs.get(request.args.get("id") or "")
            if job is None:
                return jsonify({"error": "unknown render"}), 404
            return jsonify(_atlas_jobs.public(job))
        try:
            return jsonify({"ok": True, **_atlas_jobs.start(request.get_json(silent=True))})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    # A new Atlas world the viewer asked for (its "New Atlas world" dialog in the 3D space, through ComfyUI):
    # made by the core function the agent's atlas_create_world runs, then opened in the viewer. No agent turn.
    from src.utils.atlas_create_jobs import AtlasCreateJobs as _AtlasCreateJobs
    _atlas_create_jobs = _AtlasCreateJobs()

    @app.route("/agentY/atlas_create", methods=["GET", "POST", "OPTIONS"])
    def atlas_create():
        if request.method == "OPTIONS":
            return "", 204
        if request.method == "GET":
            job = _atlas_create_jobs.get(request.args.get("id") or "")
            if job is None:
                return jsonify({"error": "unknown job"}), 404
            return jsonify(_atlas_create_jobs.public(job))
        try:
            return jsonify({"ok": True, **_atlas_create_jobs.start(request.get_json(silent=True))})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    # An Atlas Chisel picture the viewer asked for (its "Chisel this view" dialog in the 3D space, through
    # ComfyUI): made by the core function the agent's atlas_chisel runs, delivered like an Atlas render.
    from src.utils.atlas_chisel_jobs import AtlasChiselJobs as _AtlasChiselJobs
    _atlas_chisel_jobs = _AtlasChiselJobs(deliver=_deliver_atlas_render)

    @app.route("/agentY/atlas_chisel", methods=["GET", "POST", "OPTIONS"])
    def atlas_chisel_route():
        if request.method == "OPTIONS":
            return "", 204
        if request.method == "GET":
            job = _atlas_chisel_jobs.get(request.args.get("id") or "")
            if job is None:
                return jsonify({"error": "unknown job"}), 404
            return jsonify(_atlas_chisel_jobs.public(job))
        try:
            return jsonify({"ok": True, **_atlas_chisel_jobs.start(request.get_json(silent=True))})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    # A Gaussian splat of an Atlas world the viewer asked for (its Atlas menu's "Export Gaussian splat…", through
    # ComfyUI): the core function the agent's atlas_views_to_splat runs. Dry run (price) answered at once.
    from src.utils.atlas_splat_jobs import AtlasSplatJobs as _AtlasSplatJobs
    _atlas_splat_jobs = _AtlasSplatJobs()

    @app.route("/agentY/atlas_splat", methods=["GET", "POST", "OPTIONS"])
    def atlas_splat_route():
        if request.method == "OPTIONS":
            return "", 204
        if request.method == "GET":
            job = _atlas_splat_jobs.get(request.args.get("id") or "")
            if job is None:
                return jsonify({"error": "unknown job"}), 404
            return jsonify(_atlas_splat_jobs.public(job))
        try:
            return jsonify({"ok": True, **_atlas_splat_jobs.start(request.get_json(silent=True))})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    # A Gaussian splat trained locally from a Dataset's pictures (the viewer's 3D World menu "Train Gaussian
    # splat…", through ComfyUI): COLMAP finds the cameras, Brush trains; the core function train_splat runs.
    from src.utils.splat_train_jobs import SplatTrainJobs as _SplatTrainJobs
    _splat_train_jobs = _SplatTrainJobs()

    @app.route("/agentY/splat_train", methods=["GET", "POST", "OPTIONS"])
    def splat_train_route():
        if request.method == "OPTIONS":
            return "", 204
        if request.method == "GET":
            job = _splat_train_jobs.get(request.args.get("id") or "")
            if job is None:
                return jsonify({"error": "unknown job"}), 404
            return jsonify(_splat_train_jobs.public(job))
        try:
            return jsonify({"ok": True, **_splat_train_jobs.start(request.get_json(silent=True))})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    # An Atlas world's mesh built again from its depth maps (the viewer's Atlas menu "Rebuild mesh", through
    # ComfyUI): offline, no cost. See src.utils.atlas_rebuild.
    @app.route("/agentY/atlas_rebuild", methods=["POST", "OPTIONS"])
    def atlas_rebuild_route():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils.atlas_rebuild import rebuild as _rebuild_mesh
        try:
            return jsonify(_rebuild_mesh(request.get_json(silent=True)))
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:  # noqa: BLE001 - an AtlasError (no depth to mesh) and friends
            msg = getattr(exc, "message", None) or str(exc)
            return jsonify({"ok": False, "error": msg}), 422

    # A comp's Write nodes sent to the Deadline farm (the viewer's Comp space, Save menu > Send to the farm, through
    # ComfyUI: the viewer plans the job, agenty_core.tools.deadline_farm.submit_comp submits it).
    @app.route("/agentY/comp_farm", methods=["POST", "OPTIONS"])
    def comp_farm_route():
        if request.method == "OPTIONS":
            return "", 204
        from agenty_core.tools import deadline_farm as _df
        try:
            return jsonify(_df.submit_comp(request.get_json(silent=True) or {}))
        except _df.FarmError as exc:
            return jsonify({"ok": False, "error": str(exc), "error_kind": exc.kind}), (400 if exc.kind == "args" else 422)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), 500

    # The GPU farm (rented vast.ai / RunPod machines and ComfyUIs added by address) for the viewer's Farm space,
    # through ComfyUI: the provider keys stay here, the viewer only ever sees agenty_core.utils.gpu_pool.state().
    # GET = the state; POST {action, ...} = offers / rent / start / stop / terminate / add_url / remove / parity /
    # submit / cancel / retry / remove_job / settings / refresh.
    @app.route("/agentY/pool", methods=["GET", "POST", "OPTIONS"])
    def gpu_pool_route():
        if request.method == "OPTIONS":
            return "", 204
        from agenty_core.utils import gpu_pool as _gp
        if _deliver_farm_output not in _gp.listeners:
            _gp.listeners.append(_deliver_farm_output)
        if request.method == "GET":
            # Keep the farm's loop going while it has any machine (a stopped one too: it still has to notice when
            # the machine is destroyed on the provider's site) or a job.
            st = _gp.state()
            if st.get("machines") or any(j.get("state") in ("queued", "running") for j in st.get("jobs") or []):
                _gp.ensure_running()
            return jsonify({"ok": True, **_gp.state()})
        try:
            return jsonify({"ok": True, **_gp.action(request.get_json(silent=True) or {})})
        except _gp.PoolError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 422
        except (TypeError, ValueError) as exc:
            return jsonify({"ok": False, "error": f"bad request: {exc}"}), 400
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), 500

    # The dependency graph around one file, for the viewer's Dependencies tab (through ComfyUI: the viewer
    # has no agenty_core). Read-only: it reads sidecars and the .derived.json records, and writes only the
    # record of an older file it had to work out from its stored graph. See agenty_core.utils.dependencies.
    @app.route("/agentY/deps", methods=["GET", "OPTIONS"])
    def deps_graph():
        if request.method == "OPTIONS":
            return "", 204
        from agenty_core.utils import dependencies as _dp
        from agenty_core.utils.path_guard import refuse_read as _refuse
        path = str(request.args.get("path") or "").strip()
        if not path:
            return jsonify({"ok": False, "error": "send ?path=<file>"}), 400
        if not os.path.isfile(path):
            path = _dp.resolve_value(path) or path
        if not os.path.isfile(path):
            return jsonify({"ok": False, "error": f"no such file: {os.path.basename(path)}"}), 404
        if _refuse(path, "deps"):
            return jsonify({"ok": False, "error": "that file is not readable"}), 403

        def _int(name, default, hi):
            try:
                return max(0, min(int(request.args.get(name, default)), hi))
            except (TypeError, ValueError):
                return default
        if str(request.args.get("scan") or "") in ("1", "true"):
            try:
                _dp.reindex(os.path.dirname(os.path.abspath(path)))
            except Exception:  # noqa: BLE001
                pass
        try:
            g = _dp.graph(path, up=_int("up", 4, 12), down=_int("down", 4, 12), limit=_int("limit", 200, 1000))
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": f"could not read the dependencies: {exc}"}), 500
        return jsonify({"ok": True, **g})

    # A camera move through an Atlas world the viewer asked for ("Render camera with Atlas"). A dry run
    # (plan + price) is answered at once; the real run is a job polled by id. See src.utils.atlas_move_jobs.
    from src.utils.atlas_move_jobs import AtlasMoveJobs as _AtlasMoveJobs
    _atlas_move_jobs = _AtlasMoveJobs()

    @app.route("/agentY/atlas_camera_move", methods=["GET", "POST", "OPTIONS"])
    def atlas_camera_move():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils.settings import atlas_camera_move_enabled
        if not atlas_camera_move_enabled():
            return jsonify({"ok": False, "error": "disabled: the Atlas camera move is experimental and off "
                            "(set [atlas] camera_move_enabled = true in agentY's settings, then restart)"}), 409
        if request.method == "GET":
            job = _atlas_move_jobs.get(request.args.get("id") or "")
            if job is None:
                return jsonify({"error": "unknown render"}), 404
            return jsonify(_atlas_move_jobs.public(job))
        try:
            return jsonify({"ok": True, **_atlas_move_jobs.start(request.get_json(silent=True))})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    # A motion-graphics render the viewer's Motion panel asked for (through ComfyUI: the viewer has no Node or
    # agenty_core). The core tool is the one the agent's mg_render runs; see src.utils.mg_render_jobs.
    from src.utils.mg_render_jobs import MgRenderJobs as _MgRenderJobs
    _mg_jobs = _MgRenderJobs(deliver=_deliver_mg_render)

    @app.route("/agentY/mg_render", methods=["GET", "POST", "OPTIONS"])
    def mg_render_route():
        if request.method == "OPTIONS":
            return "", 204
        if request.method == "GET":
            job = _mg_jobs.get(request.args.get("id") or "")
            if job is None:
                return jsonify({"error": "unknown render"}), 404
            return jsonify(_mg_jobs.public(job))
        try:
            return jsonify({"ok": True, **_mg_jobs.start(request.get_json(silent=True))})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/agentY/canvas_probe", methods=["GET"])
    def canvas_probe_poll():
        """Long-poll: hand the panel the next probe, or nothing after a while.

        Held open rather than answered empty immediately — a screenshot should
        appear when the agent asks for it, not up to one poll interval later.
        Returns promptly when a probe arrives, and always within `wait`.
        """
        from src.utils import canvas_probe
        if request.args.get("client"):
            canvas_target.touch(request.args["client"], request.args.get("thread", ""))
        try:
            wait = float(request.args.get("wait", "25") or 25)
        except (TypeError, ValueError):
            wait = 25.0
        wait = max(0.0, min(wait, 55.0))    # under any sane proxy read timeout
        deadline = time.time() + wait
        while True:
            probe = canvas_probe.take(request.args.get("client", ""))
            if probe is not None:
                return jsonify({"ok": True, "probe": probe})
            if time.time() >= deadline:
                return jsonify({"ok": True, "probe": None})
            time.sleep(0.15)

    @app.route("/agentY/canvas_probe/reply", methods=["POST", "OPTIONS"])
    def canvas_probe_reply():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import canvas_probe
        body = request.get_json(silent=True) or {}
        pid = str(body.get("probe_id") or "")
        if not pid:
            return jsonify({"ok": False, "error": "probe_id is required"}), 400
        # False = nobody is waiting any more (the tool timed out first). Not an
        # error: the answer simply arrived too late to be of use.
        delivered = canvas_probe.reply(pid, body.get("data") or {})
        return jsonify({"ok": True, "delivered": bool(delivered)})

    # ── Available models (per vendor) for the quick-switch dropdown ─────────
    @app.route("/agentY/models", methods=["GET"])
    def models():
        return jsonify(_available_models())

    # ── Token-usage overview (input/output per model, filterable by time) ───
    @app.route("/agentY/token_usage", methods=["GET", "OPTIONS"])
    def token_usage():
        if request.method == "OPTIONS":
            return "", 204

        def _num(name):
            v = request.args.get(name)
            if v in (None, "", "null"):
                return None
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        try:
            scope = request.args.get("scope")
            if scope == "last_run":
                return jsonify(_parse_token_usage(_last_run_from_ts(), None))
            if scope == "thread":
                tid = (request.args.get("thread_id") or request.args.get("thread") or "").strip()
                return jsonify(_parse_token_usage_thread(tid))
            return jsonify(_parse_token_usage(_num("from"), _num("to")))
        except Exception as exc:  # noqa: BLE001
            logger.error("token_usage failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/agentY/cost_reconcile", methods=["GET", "OPTIONS"])
    def cost_reconcile():
        """The providers' own cost totals for a window, when ``[costs] reconcile``
        is on and an admin key is set (src/utils/cost_reconcile.py)."""
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import cost_reconcile as _cr  # noqa: PLC0415

        def _num(name):
            try:
                return float(request.args.get(name))
            except (TypeError, ValueError):
                return None
        try:
            return jsonify({"ok": True, **_cr.reconcile(_num("from"), _num("to"))})
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": str(exc)}), 500

    # ── Purge the token-usage log (irreversible) ────────────────────────────
    @app.route("/agentY/token_usage/clear", methods=["POST", "OPTIONS"])
    def token_usage_clear():
        if request.method == "OPTIONS":
            return "", 204
        try:
            from src.agent import _load_settings
            rel = (_load_settings() or {}).get("tokens_usage_log", "./.logs/tokens_usage.log")
            path = _project_root() / rel
            cleared = 0
            if path.exists():
                # Count entries for feedback, then truncate in place. The token
                # hook opens the log per-write in append mode (no long-held
                # handle), so truncating here can't race with a live write.
                try:
                    with path.open("r", encoding="utf-8", errors="replace") as fh:
                        cleared = sum(1 for _ in fh)
                except Exception:  # noqa: BLE001
                    cleared = 0
                path.open("w", encoding="utf-8").close()
            return jsonify({"ok": True, "cleared_lines": cleared})
        except Exception as exc:  # noqa: BLE001
            logger.error("token_usage clear failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    # ── Message-history log viewer (self-contained HTML + raw log feed) ─────
    # The viewer page (scripts/log_viewer.html) is served here so it can fetch
    # the log same-origin; opened from the ComfyUI panel via web/agent_log_viewer.js.
    @app.route("/agentY/log_viewer", methods=["GET"])
    def log_viewer():
        page = _project_root() / "scripts" / "log_viewer.html"
        if not page.exists():
            return "log_viewer.html not found", 404
        html = page.read_text(encoding="utf-8", errors="replace")
        # These pages are opened as a navigation, which cannot carry a header, so
        # the token is handed to them in the document itself. The Origin check is
        # what stops another page from fetching this HTML to read it out.
        html = _api_guard.inject_token(html, _api_guard.session_token(_project_root()))
        return Response(html, mimetype="text/html; charset=utf-8")

    @app.route("/agentY/message_history", methods=["GET", "OPTIONS"])
    def message_history():
        if request.method == "OPTIONS":
            return "", 204
        from src.agent import _load_settings
        rel = (_load_settings() or {}).get("message_history_log", "./.logs/message_history.log")
        path = _project_root() / rel
        if not path.exists():
            return Response("", mimetype="text/plain; charset=utf-8", status=404)
        # The log grows without bound (tens of MB); shipping the whole thing makes
        # the in-browser viewer hang on load. Default to the last ~2 MB of history,
        # trimmed to a clean record boundary; ?full=1 returns everything on demand.
        full = str(request.args.get("full", "")).strip().lower() in ("1", "true", "yes")
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        tail_bytes = 2 * 1024 * 1024
        if full or size <= tail_bytes:
            text = path.read_text(encoding="utf-8", errors="replace")
        else:
            with path.open("rb") as fh:
                fh.seek(size - tail_bytes)
                chunk = fh.read()
            text = chunk.decode("utf-8", errors="replace")
            # Start on a record separator (a line of '=') so the viewer's parser
            # doesn't choke on a half record at the cut point.
            cut = text.find("\n====")
            if cut > 0:
                text = text[cut + 1:]
            text = ("[showing the last ~2 MB of history — append ?full=1 to the URL "
                    "for the complete log]\n\n") + text
        return Response(text, mimetype="text/plain; charset=utf-8")

    @app.route("/agentY/message_history/clear", methods=["POST", "OPTIONS"])
    def message_history_clear():
        if request.method == "OPTIONS":
            return "", 204
        try:
            from src.utils.chat_summary import purge_message_history
            res = purge_message_history()
            return jsonify({"ok": True, **res})
        except Exception as exc:  # noqa: BLE001
            logger.error("message history clear failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    # ── Long-term-memory viewer (self-contained HTML + JSON CRUD feed) ──────
    # ── project memory (per-project facts, in ComfyUI's user dir) ─────────────
    # Inspect and delete only. Writing is deliberately not offered: an entry is
    # established by the agent (project_memory_write) or by the `remember` switch
    # on an `agentY add tag` node, and a second way to author one by hand would be
    # a second source of truth for the same file. Removing, though, has to be a
    # human gesture — turning a tag's switch off never deletes, so this is where
    # something stops being true of the project.
    @app.route("/agentY/project_memory_viewer", methods=["GET"])
    def project_memory_viewer():
        page = _project_root() / "scripts" / "project_memory_viewer.html"
        if not page.exists():
            return "project_memory_viewer.html not found", 404
        html = page.read_text(encoding="utf-8", errors="replace")
        # These pages are opened as a navigation, which cannot carry a header, so
        # the token is handed to them in the document itself. The Origin check is
        # what stops another page from fetching this HTML to read it out.
        html = _api_guard.inject_token(html, _api_guard.session_token(_project_root()))
        return Response(html, mimetype="text/html; charset=utf-8")

    @app.route("/agentY/project_memory", methods=["GET", "OPTIONS"])
    def project_memory_list():
        if request.method == "OPTIONS":
            return "", 204
        try:
            from agenty_core.utils.project_memory import list_entries, store_dir
            entries = [
                {"name": e.name, "type": e.type, "summary": e.summary,
                 "body": e.body, "path": str(e.path)}
                for e in list_entries()
            ]
            d = store_dir()
            return jsonify({"ok": True, "count": len(entries), "entries": entries,
                            "store": str(d) if d else ""})
        except Exception as exc:  # noqa: BLE001
            logger.error("project memory list failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/agentY/project_memory/delete", methods=["POST", "OPTIONS"])
    def project_memory_delete():
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        names = body.get("names")
        if names is None and body.get("name"):
            names = [body.get("name")]
        names = [str(n).strip() for n in (names or []) if str(n).strip()]
        if not names:
            return jsonify({"ok": False, "error": "names are required"}), 400
        try:
            from agenty_core.utils.project_memory import delete_entry
            gone = [n for n in names if delete_entry(n)]
            missing = [n for n in names if n not in gone]
            return jsonify({"ok": True, "deleted": gone, "not_found": missing})
        except Exception as exc:  # noqa: BLE001
            logger.error("project memory delete failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    # The page (scripts/memory_viewer.html) is served here so it fetches the
    # memory feed same-origin; opened from the ComfyUI panel via
    # web/agent_memory_viewer.js. Listing reads the FAISS docstore directly (no
    # Ollama needed); edit/delete/purge go through the mem0 client.
    # ── Rating page (scripts/rating.html) ────────────────────────────────────
    # Collects the user's picks between sibling renders for the fitness fit; see
    # src/utils/rating.py. The page is a navigation (token injected, like the
    # viewers); its data calls carry the token through the injected fetch shim,
    # and images come as blobs through that same fetch — an <img src> could not.
    @app.route("/agentY/rate", methods=["GET"])
    def rating_page():
        page = _project_root() / "scripts" / "rating.html"
        if not page.exists():
            return "rating.html not found", 404
        from src.utils import rating
        rating.start_scan()
        html = page.read_text(encoding="utf-8", errors="replace")
        html = _api_guard.inject_token(html, _api_guard.session_token(_project_root()))
        return Response(html, mimetype="text/html; charset=utf-8")

    @app.route("/agentY/rate/status", methods=["GET"])
    def rating_status():
        from src.utils import rating
        if request.args.get("rescan"):
            rating.start_scan(force=True)
        return jsonify(rating.status())

    @app.route("/agentY/rate/slate", methods=["GET"])
    def rating_slate():
        from src.utils import rating
        return jsonify({"slate": rating.next_slate()})

    @app.route("/agentY/rate/image/<ident>", methods=["GET"])
    def rating_image(ident):
        from src.utils import rating
        try:
            data = rating.preview(ident)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": f"could not read that image: {exc}"}), 500
        if data is None:
            return jsonify({"error": "unknown image"}), 404
        return Response(data, mimetype="image/jpeg")

    @app.route("/agentY/rate/pick", methods=["POST", "OPTIONS"])
    def rating_pick():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import rating
        body = request.get_json(silent=True) or {}
        shown = [str(i) for i in (body.get("shown") or [])]
        if body.get("skip"):
            rating.skip(shown)
            return jsonify({"ok": True, "skipped": True})
        return jsonify(rating.record_pick(str(body.get("chosen") or ""), shown,
                                          str(body.get("folder") or "")))

    @app.route("/agentY/memory_viewer", methods=["GET"])
    def memory_viewer():
        page = _project_root() / "scripts" / "memory_viewer.html"
        if not page.exists():
            return "memory_viewer.html not found", 404
        html = page.read_text(encoding="utf-8", errors="replace")
        # These pages are opened as a navigation, which cannot carry a header, so
        # the token is handed to them in the document itself. The Origin check is
        # what stops another page from fetching this HTML to read it out.
        html = _api_guard.inject_token(html, _api_guard.session_token(_project_root()))
        return Response(html, mimetype="text/html; charset=utf-8")

    @app.route("/agentY/memory", methods=["GET", "OPTIONS"])
    def memory_list():
        if request.method == "OPTIONS":
            return "", 204
        try:
            from src.utils.memory import memory_list_raw
            items = memory_list_raw()
            return jsonify({"ok": True, "count": len(items), "memories": items})
        except Exception as exc:  # noqa: BLE001
            logger.error("memory list failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    # Pause long-term-memory writes for a while (a benchmark run asks for this,
    # and renews it while it runs; see memory.pause_writes). GET says how long
    # the pause has left; POST {"pause_seconds": N} sets it, 0 resumes.
    @app.route("/agentY/memory/writes", methods=["GET", "POST", "OPTIONS"])
    def memory_writes_route():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import memory as _mem
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            try:
                seconds = float(body.get("pause_seconds") or 0)
            except (TypeError, ValueError):
                return jsonify({"ok": False, "error": "pause_seconds must be a number"}), 400
            left = _mem.pause_writes(seconds)
            logger.info("long-term memory writes %s", f"paused for {left:.0f}s" if left else "resumed")
        left = _mem.writes_paused()
        return jsonify({"ok": True, "paused": left > 0, "seconds_left": round(left, 1)})

    @app.route("/agentY/memory/update", methods=["POST", "OPTIONS"])
    def memory_update_route():
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        mid = str(body.get("id") or "").strip()
        text = body.get("text")
        if not mid or not isinstance(text, str) or not text.strip():
            return jsonify({"ok": False, "error": "id and non-empty text are required"}), 400
        try:
            from src.utils.memory import memory_update
            memory_update(mid, text.strip())
            return jsonify({"ok": True, "id": mid})
        except Exception as exc:  # noqa: BLE001
            logger.error("memory update failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/agentY/memory/delete", methods=["POST", "OPTIONS"])
    def memory_delete_route():
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        ids = body.get("ids")
        if ids is None and body.get("id"):
            ids = [body.get("id")]
        ids = [str(i) for i in (ids or []) if str(i).strip()]
        if not ids:
            return jsonify({"ok": False, "error": "no memory ids given"}), 400
        try:
            from src.utils.memory import memory_delete_ids
            res = memory_delete_ids(ids)
            return jsonify({"ok": True, **res})
        except Exception as exc:  # noqa: BLE001
            logger.error("memory delete failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/agentY/memory/clear", methods=["POST", "OPTIONS"])
    def memory_clear_route():
        if request.method == "OPTIONS":
            return "", 204
        try:
            from src.utils.memory import memory_purge
            res = memory_purge()
            return jsonify({"ok": True, **res})
        except Exception as exc:  # noqa: BLE001
            logger.error("memory clear failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    # ── Application settings (.env auth keys + config/settings.json) ────────
    @app.route("/agentY/settings", methods=["GET", "POST", "OPTIONS"])
    def settings_route():
        if request.method == "OPTIONS":
            return "", 204
        if request.method == "GET":
            return jsonify(settings_payload())
        # POST — persist env and/or settings changes (settings → settings.local.json).
        body = request.get_json(silent=True) or {}
        result: dict = {"ok": True}
        try:
            from src.utils import model_reload as _mr
            _models_before = _mr.fingerprint()
        except Exception:  # noqa: BLE001
            _models_before = None
        _embedder_before = _embedder_setting()
        try:
            result.update(settings_save(body))
        except Exception as exc:  # noqa: BLE001
            logger.error("settings save failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500
        # A different embedder: re-embed the stored memories now, in the
        # background, rather than inside somebody's next turn.
        if _embedder_setting() != _embedder_before:
            try:
                from src.utils.memory import rebuild_in_background
                rebuild_in_background()
                result["memory"] = "re-embedding"
            except Exception as exc:  # noqa: BLE001
                logger.warning("memory embedder switch failed to start: %s", exc)
        # Models change without a restart: rebuild whichever agents the save moved.
        # A changed provider key reaches no agent that already holds the old one,
        # so that rebuilds all of them.
        if _models_before is not None and (result.get("settings_updated")
                                           or result.get("env_updated")):
            try:
                from src.utils import model_reload as _mr
                _force = _mr.env_affects_clients(result.get("env_updated") or [])
                if result.get("settings_updated") or _force:
                    result["models"] = _apply_model_change(_models_before, force=_force)
            except Exception as exc:  # noqa: BLE001
                logger.warning("live model reload after a settings save failed: %s", exc)
        return jsonify(result)

    # ── Auto-graph toggle (autoload_workflows_into_canvas) ──────────────────
    # Backs the side-panel top-bar toggle. GET reports the current state; POST
    # flips it. Persisted via _update_settings_file → settings.local.json, whose
    # save drops the settings cache, so the executor's next run reads the new
    # value with no restart. The AGENTY_CANVAS_AUTOLOAD env var, when set, wins in
    # the executor — reported as env_locked so the UI can show the toggle as fixed.
    @app.route("/agentY/autograph", methods=["GET", "POST", "OPTIONS"])
    def autograph_route():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils.settings import load_settings
        env_locked = os.environ.get("AGENTY_CANVAS_AUTOLOAD") is not None
        if request.method == "GET":
            try:
                enabled = bool(load_settings().get("autoload_workflows_into_canvas", False))
                return jsonify({"ok": True, "enabled": enabled, "env_locked": env_locked})
            except Exception as exc:  # noqa: BLE001
                return jsonify({"ok": False, "error": str(exc)}), 500
        body = request.get_json(silent=True) or {}
        enabled = bool(body.get("enabled"))
        try:
            _update_settings_file({"autoload_workflows_into_canvas": enabled})
            return jsonify({"ok": True, "enabled": enabled, "env_locked": env_locked})
        except Exception as exc:  # noqa: BLE001
            logger.error("autograph toggle failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    # ── Prompt loop (the ✍ button; see src/utils/prompt_loop.py) ─────────────
    # Per CONVERSATION, not per install: two threads can be refining two different
    # prompts, and the panel's strip has to show the one you are looking at.
    #
    # Picking a version in the strip makes it ACTIVE — no copy is written as a new
    # version; only the agent's prompts are versions. The answer carries the text to
    # write instead of pushing it onto the canvas-patch bus. That bus is drained only while a turn streams, so a patch
    # pushed from a button sits there until the user's next message — the click
    # looked like it did nothing, then the canvas changed minutes later in the
    # middle of something else. The panel is holding app.graph and is the one that
    # asked, so it writes the widget itself, in the same tick as the click.
    @app.route("/agentY/prompt_loop", methods=["GET", "POST", "OPTIONS"])
    def prompt_loop_route():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import prompt_loop as pl

        def _payload(thread: str, write: dict | None = None) -> dict:
            loop = pl.state(thread) or {}
            out = {"ok": True, "thread_id": thread,
                   "on": bool(loop.get("on")),
                   "node_id": str(loop.get("node_id") or ""),
                   "input": str(loop.get("input") or ""),
                   "active": int((pl.current(thread) or {}).get("v") or 0),
                   "versions": [{"v": e.get("v"), "text": e.get("text", ""),
                                 "rendered": bool(e.get("output"))}
                                for e in (loop.get("versions") or [])]}
            if write:
                out["write"] = write      # the panel puts this on the canvas itself
            return out

        if request.method == "GET":
            return jsonify(_payload(str(request.args.get("thread_id") or "")))
        body = request.get_json(silent=True) or {}
        thread = str(body.get("thread_id") or "")
        if not thread and body.get("on"):
            # Switched on in an empty conversation: the loop belongs to a thread,
            # so make the thread now instead of making them type something first.
            # The panel adopts the id from the answer.
            thread = cs.create_thread(title="New chat")  # titled by its first message
        if not thread:
            return jsonify({"ok": False, "error": "thread_id is required"}), 400
        try:
            if body.get("restore") is not None:
                node_id, slot = pl.target(thread)
                if not node_id:
                    return jsonify({"ok": False,
                                    "error": "this loop has no target node yet"}), 409
                entry = pl.activate(thread, body.get("restore"))
                if entry is None:
                    return jsonify({"ok": False, "error": f"no version {body['restore']}"}), 404
                return jsonify(_payload(thread, write={
                    "node_id": node_id, "input": slot or "text",
                    "text": str(entry.get("text") or ""), "v": entry["v"]}))
            if body.get("rendered") is not None:
                # The panel's queued job for version `rendered` just finished.
                # Pair its file with THAT version (even if another chip was picked
                # while it ran). Judging it is a turn of its own — `judge` tells the
                # panel to start one — so the QA agent's work streams like any
                # other agent's instead of happening silently in here.
                v = body.get("rendered")
                path = (pl.output_of(str(body.get("prompt_id") or ""))
                        or pl.newest_output(since=pl.live_since(thread)))
                if path:
                    pl.pair_output(thread, path, v=v)
                out = _payload(thread)
                out["output"] = path
                from src.utils.qa import resolve_briefing
                out["judge"] = bool(path) and bool(resolve_briefing(
                    hooks=body.get("canvas_hooks") or [], thread_id=thread,
                    resolver=_resolve_media_ref))
                return jsonify(out)
            if body.get("clear"):
                pl.clear(thread)
            elif body.get("on"):
                pl.start(thread, str(body.get("node_id") or ""),
                         str(body.get("input") or ""))
            else:
                pl.stop(thread)
            return jsonify(_payload(thread))
        except Exception as exc:  # noqa: BLE001
            logger.error("prompt loop update failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    # ── MCP servers (config/mcp.json + one-time OAuth authorize) ────────────
    @app.route("/agentY/mcp", methods=["GET", "POST", "OPTIONS"])
    def mcp_config_route():
        if request.method == "OPTIONS":
            return "", 204
        from src.tools.mcp_tools import load_mcp_config, save_mcp_config, mcp_status
        if request.method == "GET":
            try:
                return jsonify({"ok": True, "config": load_mcp_config(), "status": mcp_status()})
            except Exception as exc:  # noqa: BLE001
                return jsonify({"ok": False, "error": str(exc)}), 500
        body = request.get_json(silent=True) or {}
        cfg = body.get("config") if isinstance(body.get("config"), dict) else body
        try:
            save_mcp_config(cfg)
            return jsonify({"ok": True})
        except Exception as exc:  # noqa: BLE001
            logger.error("mcp config save failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/agentY/mcp/authorize", methods=["POST", "OPTIONS"])
    def mcp_authorize_route():
        # Runs the interactive OAuth flow (opens a browser, waits for the redirect);
        # a deliberate one-time action, so blocking this request is fine.
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        name = str(body.get("name") or "").strip()
        if not name:
            return jsonify({"ok": False, "error": "missing server name"}), 400
        from src.tools.mcp_tools import authorize_server
        try:
            res = authorize_server(name)
            return jsonify(res), (200 if res.get("ok") else 400)
        except Exception as exc:  # noqa: BLE001
            logger.error("mcp authorize failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/agentY/mcp/parse", methods=["POST", "OPTIONS"])
    def mcp_parse_route():
        # Settings ▸ MCP servers ▸ Add: whatever the server's page says to paste
        # (address, start command, JSON block) → entries, secrets split out for .env.
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        from src.utils.mcp_import import McpImportError, parse_mcp_snippet
        existing = body.get("existing") if isinstance(body.get("existing"), list) else []
        try:
            return jsonify({"ok": True, **parse_mcp_snippet(str(body.get("text") or ""), existing)})
        except McpImportError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/agentY/mcp/bundle/inspect", methods=["POST", "OPTIONS"])
    def mcp_bundle_inspect_route():
        # Settings ▸ MCP servers ▸ Install bundle: the .mcpb file is the request
        # body. Staged, then read: what it is, what it will run, what it asks for.
        if request.method == "OPTIONS":
            return "", 204
        from src.tools.mcp_tools import load_mcp_config
        from src.utils import mcp_bundle as mb
        taken = [n for n in str(request.args.get("existing") or "").split(",") if n]
        token = ""
        try:
            token = mb.stage_upload(request.stream, request.args.get("filename") or "")
            return jsonify(mb.inspect(token, servers=load_mcp_config().get("servers") or {}, taken=taken))
        except mb.BundleError as exc:
            mb.discard(token)
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:  # noqa: BLE001
            mb.discard(token)
            logger.error("mcp bundle inspect failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/agentY/mcp/bundle/install", methods=["POST", "OPTIONS"])
    def mcp_bundle_install_route():
        # Unpacks the staged bundle; the modal adds the returned entry as an
        # unsaved server, and Save writes mcp.json and the bundle's keys to .env.
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import mcp_bundle as mb
        body = request.get_json(silent=True) or {}
        values = body.get("values") if isinstance(body.get("values"), dict) else {}
        try:
            return jsonify(mb.install(str(body.get("token") or ""), str(body.get("name") or ""), values))
        except mb.BundleError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:  # noqa: BLE001
            logger.error("mcp bundle install failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/agentY/custom_provider/test", methods=["POST", "OPTIONS"])
    def custom_provider_test_route():
        # Settings > Connections > Test: GET /models of a registered provider.
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        return jsonify(test_custom_provider(str(body.get("id") or "").strip().lower()))

    @app.route("/agentY/strata/test", methods=["POST", "OPTIONS"])
    def strata_test_route():
        # Settings > Strata > Test: GET /v1/models of the local server.
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import strata as _strata  # noqa: PLC0415
        return jsonify(_strata.test())

    @app.route("/agentY/strata/control", methods=["POST", "OPTIONS"])
    def strata_control_route():
        # Settings > Strata > Start / Stop (in the background; the page polls test).
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import strata as _strata  # noqa: PLC0415
        body = request.get_json(silent=True) or {}
        return jsonify(_strata.control(str(body.get("action") or "")))

    @app.route("/agentY/strata/yield", methods=["POST", "OPTIONS"])
    def strata_yield_route():
        # The panel is about to queue the canvas (Queue button, prompt loop): when a
        # role runs on Strata, it steps aside first. Returns at once when unused.
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import strata as _strata  # noqa: PLC0415
        try:
            return jsonify(_strata.yield_for_browser_queue())
        except Exception as exc:  # noqa: BLE001 - the queue goes ahead regardless
            return jsonify({"used": False, "stopped": False, "error": str(exc)})

    @app.route("/agentY/dashscope/detect", methods=["POST", "OPTIONS"])
    def dashscope_detect_route():
        # Settings > DashScope > Detect: plan + region of a key, by probing the documented endpoints.
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(detect_dashscope(str(body.get("key") or ""), bool(body.get("payg"))))
        except Exception as exc:  # noqa: BLE001
            logger.error("dashscope detect failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/agentY/mcp/test", methods=["POST", "OPTIONS"])
    def mcp_test_route():
        # Settings ▸ MCP servers ▸ Test: one connection from the form as it stands,
        # saved or not; nothing the orchestrator holds is replaced.
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        from src.tools.mcp_tools import test_server
        name = str(body.get("name") or "").strip() or "test"
        secrets = body.get("secrets") if isinstance(body.get("secrets"), dict) else {}
        try:
            return jsonify(test_server(name, body.get("server"), secrets))
        except Exception as exc:  # noqa: BLE001
            logger.error("mcp test failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc), "needs_auth": False}), 500

    @app.route("/agentY/mcp/presets", methods=["GET", "OPTIONS"])
    def mcp_presets_route():
        # Settings > MCP servers > Add from presets: the shared catalog
        # (config/mcp_presets.json), each preset marked installed when its id is
        # already a server in config/mcp.json.
        if request.method == "OPTIONS":
            return "", 204
        from src.tools.mcp_tools import load_mcp_config
        from src.utils import mcp_preset_install as mpi
        try:
            return jsonify({"ok": True, "presets": mpi.catalog(load_mcp_config().get("servers") or {})})
        except Exception as exc:  # noqa: BLE001
            logger.error("mcp presets failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/agentY/mcp/presets/install", methods=["POST", "OPTIONS"])
    def mcp_preset_install_route():
        # Keys to .env, the entry into config/mcp.json (as the MCP save does), one
        # connection test, and an agentY turn for whatever is left outside the config.
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        secrets = body.get("secrets") if isinstance(body.get("secrets"), dict) else {}
        from src.tools.mcp_tools import load_mcp_config, save_mcp_config, test_server
        from src.utils import mcp_preset_install as mpi
        pid = str(body.get("id") or "").strip()
        recheck = bool(body.get("recheck"))

        def run(progress=None):
            return mpi.install(
                pid, secrets, load_config=load_mcp_config, save_config=save_mcp_config,
                update_env=_update_env_file, test_server=test_server,
                start_turn=_api_start_turn, get_env=lambda k: os.environ.get(k, ""),
                progress=progress, recheck=recheck, dry_run=bool(body.get("dry_run")))
        try:
            from scripts import mcp_presets as _mp
            preset = _mp.find(pid)
            if preset is not None and preset.get("setup") and (recheck or pid not in load_mcp_config().get("servers", {})):
                # A recipe can take minutes (downloads, an app starting): run it as a job, poll for the steps.
                return jsonify({"ok": True, "job": mpi.start_job(run, label=f"MCP preset: {preset['name']}")})
            payload, status = run()
            return jsonify(payload), status
        except Exception as exc:  # noqa: BLE001
            logger.error("mcp preset install failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/agentY/mcp/presets/jobs/<jid>", methods=["GET", "OPTIONS"])
    def mcp_preset_job_route(jid):
        # Progress and, at the end, the result of an Install / Run setup job.
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import mcp_preset_install as mpi
        rec = mpi.job(jid)
        return (jsonify(rec), 200) if rec else (jsonify({"ok": False, "error": "unknown job"}), 404)

    # ── Threads ────────────────────────────────────────────────────────────
    @app.route("/agentY/threads", methods=["GET", "POST", "OPTIONS"])
    def threads():
        if request.method == "OPTIONS":
            return "", 204
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            tid = cs.create_thread(title=body.get("title") or "New chat")
            return jsonify({"id": tid})
        threads_list = cs.list_threads_detail() if request.args.get("detail") else cs.list_threads()
        running = set(running_threads())
        if isinstance(threads_list, list):
            for t in threads_list:
                if isinstance(t, dict):
                    t["running"] = t.get("id") in running
        return jsonify(threads_list)

    @app.route("/agentY/threads/<tid>", methods=["GET", "DELETE", "OPTIONS"])
    def thread_detail(tid):
        if request.method == "OPTIONS":
            return "", 204
        if request.method == "DELETE":
            # A conversation with a turn running is refused, not stopped: deleting
            # under a live turn would have it write into a thread that is gone.
            if tid in set(running_threads()):
                return jsonify({"ok": False, "error": "a turn is running in this conversation; stop it first"}), 409
            cs.delete_thread(tid)
            _thread_brain_cache.pop(tid, None)
            return jsonify({"ok": True})
        t = cs.get_thread(tid)
        if t is None:
            return jsonify({"error": "not found"}), 404
        # The rendered panel HTML (collapsible think/step blocks) restores the
        # exact UI on reopen; the message list is the text-only fallback.
        t["panel_html"] = cs.get_panel(tid)
        t["server_time"] = time.time()   # what this answer already includes
        # What was said after that panel was saved — a turn nobody had open (a
        # shot, a lead woken by its shots, a Slack turn): the panel adds these
        # below the saved one instead of losing them.
        saved = cs.get_panel_time(tid) if t["panel_html"] else None
        # A panel saved during the turn still running holds part of that turn,
        # which following it (/agentY/runs/<id>/stream) replays from its start:
        # rebuild from the messages instead, or the part shows twice.
        live = [x for x in turn_bus.active() if x.thread_id == tid]
        if saved is not None and live and saved >= min(x.started for x in live):
            t["panel_html"], saved = None, None
        t["messages_after_panel"] = ([m for m in t.get("messages", [])
                                      if float(m.get("created_at") or 0) > saved]
                                     if saved is not None else [])
        return jsonify(t)

    @app.route("/agentY/threads/<tid>/rename", methods=["POST", "OPTIONS"])
    def thread_rename(tid):
        if request.method == "OPTIONS":
            return "", 204
        title = " ".join(str((request.get_json(silent=True) or {}).get("title") or "").split())[:120]
        if not title:
            return jsonify({"ok": False, "error": "title is required"}), 400
        if cs.get_thread(tid) is None:
            return jsonify({"ok": False, "error": "not found"}), 404
        cs.rename_thread(tid, title)
        return jsonify({"ok": True, "title": title})

    @app.route("/agentY/threads/search", methods=["GET", "OPTIONS"])
    def threads_search():
        if request.method == "OPTIONS":
            return "", 204
        return jsonify(cs.search_threads(request.args.get("q", "")))

    @app.route("/agentY/threads/delete", methods=["POST", "OPTIONS"])
    def threads_delete():
        """Bulk delete, one call. Conversations with a turn running are REFUSED
        (listed under ``skipped``), the rest are deleted."""
        if request.method == "OPTIONS":
            return "", 204
        ids = [str(i) for i in ((request.get_json(silent=True) or {}).get("ids") or []) if i]
        running = set(running_threads())
        skipped = [i for i in ids if i in running]
        todo = [i for i in ids if i not in running]
        n = cs.delete_threads(todo)
        for i in todo:
            _thread_brain_cache.pop(i, None)
        return jsonify({"deleted": n, "deleted_ids": todo, "skipped": skipped})

    @app.route("/agentY/threads/<tid>/panel", methods=["POST", "OPTIONS"])
    def thread_panel(tid):
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        cs.save_panel(tid, body.get("html", ""))
        return jsonify({"ok": True})

    # ── Undo the last agent step (the panel's ↩ button; /undo does the same) ──
    @app.route("/agentY/threads/<tid>/undo", methods=["POST", "OPTIONS"])
    def thread_undo(tid):
        if request.method == "OPTIONS":
            return "", 204
        return jsonify({"events": _undo_last_step(tid)})

    # What the canvas looked like when a turn finished. Undo restores the graph
    # from before the turn automatically only while the canvas still looks like this.
    @app.route("/agentY/threads/<tid>/checkpoint_canvas", methods=["POST", "OPTIONS"])
    def thread_checkpoint_canvas(tid):
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        try:
            checkpoint_id = int(body.get("checkpoint_id"))
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "checkpoint_id is required"}), 400
        ok = cs.set_checkpoint_canvas_after(
            tid, checkpoint_id, str(body.get("canvas_after_hash") or "")[:128])
        return jsonify({"ok": ok})

    @app.route("/agentY/threads/clear", methods=["POST", "OPTIONS"])
    def threads_clear():
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        n = cs.delete_all_threads(except_id=body.get("current"))
        return jsonify({"deleted": n})

    # ── Attachment upload ──────────────────────────────────────────────────
    @app.route("/agentY/upload", methods=["POST", "OPTIONS"])
    def upload():
        if request.method == "OPTIONS":
            return "", 204
        f = request.files.get("file")
        if f is None:
            return jsonify({"error": "no file"}), 400
        dest_dir = _project_root() / "output_images" / ".uploads"
        dest_dir.mkdir(parents=True, exist_ok=True)
        name = f"{uuid.uuid4().hex[:8]}_{Path(f.filename or 'upload').name}"
        dest = dest_dir / name
        f.save(str(dest))
        return jsonify({"path": str(dest), "name": name})

    # ── Interactive reply ──────────────────────────────────────────────────
    @app.route("/agentY/reply", methods=["POST", "OPTIONS"])
    def reply():
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        req_id = body.get("request_id")
        text = body.get("text", "")
        with _reply_lock:
            entry = _reply_registry.get(req_id)
        if not entry:
            return jsonify({"ok": False, "error": "no pending request"}), 404
        loop, q = entry
        loop.call_soon_threadsafe(q.put_nowait, text)
        return jsonify({"ok": True})

    # ── Mid-run interjection ───────────────────────────────────────────────
    @app.route("/agentY/interject", methods=["POST", "OPTIONS"])
    def interject():
        """Hand a message to the turn that is *currently running*.

        Distinct from /agentY/reply, which answers a question the agent asked and
        feeds the QA queue — routing an interjection through that queue would let
        it be swallowed as the answer to a pending "retry?" prompt. This goes to
        its own mailbox, and the orchestrator's hook picks it up at the next tool
        boundary. ``urgent`` cancels the pending tool call so the agent reads the
        message instead of taking that step.

        ok=false means there was nothing to interject into (the turn ended, or the
        request id is stale) — the caller should queue the text as a normal message.
        """
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        req_id = str(body.get("request_id") or "")
        text = (body.get("text") or "").strip()
        urgent = bool(body.get("urgent"))
        if not text:
            return jsonify({"ok": False, "error": "empty message"}), 400
        if not interject_bus.post(req_id, text, urgent=urgent):
            return jsonify({"ok": False, "error": "no running turn to interject into"}), 409
        # Not persisted here: the delivering hook writes it into the thread at the
        # moment the model actually reads it, so the stored conversation keeps that
        # order and a message that misses the turn isn't stored twice.
        return jsonify({"ok": True, "urgent": urgent, "pending": interject_bus.pending_count(req_id),
                        "current_step": _current_step(req_id)})

    # ── What a model switch may target (drives the composer's scope picker) ──
    @app.route("/agentY/switch_targets", methods=["GET", "OPTIONS"])
    def switch_targets_route():
        """Tiers + roles the picker offers, so the panel never drifts from the
        settings UI — both read the same tier map out of src/agent.py."""
        if request.method == "OPTIONS":
            return "", 204
        try:
            from src.agent import TIER_LABELS, _ROLE_TIERS
            tiers, roles = _switch_targets()
        except Exception as exc:  # noqa: BLE001
            logger.warning("switch_targets failed: %s", exc)
            return jsonify({"tiers": [], "roles": []})
        return jsonify({
            "tiers": [{"value": t, "label": TIER_LABELS.get(t, t)} for t in tiers],
            "roles": [{"value": r, "label": r, "tier": _ROLE_TIERS.get(r, "")} for r in roles],
        })

    # ── Switch an agent's model (same as the /switch_model command) ─────────
    @app.route("/agentY/switch_model", methods=["POST", "OPTIONS"])
    def switch_model_route():
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        target = (body.get("target") or "all").strip()
        spec = (body.get("spec") or "").strip()
        if not spec:
            return jsonify({"ok": False, "error": "no model spec"}), 400
        try:
            result = _switch_model([target, spec])
        except Exception as exc:  # noqa: BLE001
            logger.error("switch_model failed: %s", exc, exc_info=True)
            return jsonify({"ok": False, "error": str(exc)}), 500
        messages = [r.get("data", "") for r in result if isinstance(r, dict)]
        ok = not any("❌" in m or "⚠️" in m for m in messages)
        return jsonify({"ok": ok, "messages": messages})

    # ── Stop the current run ───────────────────────────────────────────────
    @app.route("/agentY/stop", methods=["POST", "OPTIONS"])
    def stop_run():
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        req_id = body.get("request_id")
        thread_id = body.get("thread_id")
        if req_id and not thread_id:
            with _reply_lock:
                thread_id = (_run_registry.get(req_id) or {}).get("thread_id")
        found = _cancel_run(req_id) if req_id else False
        # Fallback: if the request_id was unknown (e.g. Stop pressed before it
        # reached the client), cancel by thread.
        if not found and thread_id:
            found = _cancel_run_by_thread(thread_id)
        # Unconditionally, and after the cancel: stopping the agent's loop does
        # nothing about the prompts it has ALREADY put in ComfyUI's queue, and
        # those are most of what "stop" means to somebody watching a batch run.
        # Only this conversation's, when it is known: another one may be running.
        report = _interrupt_comfy(owner=thread_id or None)
        # A lead's Stop stops its shots too: they are its work.
        shots_stopped: list = []
        if thread_id:
            try:
                from src.utils import shots as _shots
                shots_stopped = _shots.stop_all(thread_id)
            except Exception as exc:  # noqa: BLE001
                logger.debug("could not stop shots: %s", exc)
        # A model download runs in a worker thread that cancelling the turn
        # cannot reach; without this, Stop left it fetching gigabytes and the
        # turn waiting for it. The partial file stays and resumes next time.
        # Downloads are not tagged by conversation, so while another one is
        # running they are left alone rather than stopped under it.
        downloads = 0
        others = [t for t in running_threads() if t and t != thread_id]
        if not others:
            try:
                from agenty_core.tools.huggingface import cancel_downloads
                downloads = cancel_downloads()
            except Exception as exc:  # noqa: BLE001
                logger.debug("could not stop downloads: %s", exc)
        return jsonify({"ok": True, "cancelled": found,
                        "shots_stopped": shots_stopped,
                        "queue_removed": len(report.get("deleted") or []),
                        "queue_kept": report.get("kept", 0),
                        "downloads_stopped": downloads})

    # ── Chat (SSE) ─────────────────────────────────────────────────────────
    @app.route("/agentY/chat", methods=["POST", "OPTIONS"])
    def chat():
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) or {}
        message = (body.get("message") or "").strip()
        image_paths = [p for p in (body.get("image_paths") or []) if isinstance(p, str)]
        # Load Image / Load Video nodes selected on the ComfyUI canvas become
        # inputs too, in selection order — same as chat attachments. Each entry is
        # {value, kind}; resolve its widget value to an absolute path on disk.
        canvas_paths: list[str] = []
        for ci in (body.get("canvas_inputs") or []):
            if not isinstance(ci, dict):
                continue
            resolved = _resolve_media_ref(ci.get("value", ""), ci.get("kind", ""))
            if resolved:
                canvas_paths.append(resolved)
            else:
                logger.warning("Unresolved canvas input: %r", ci)
        # NOTE: canvas_paths (the CURRENT selection's Load-Image/Video nodes) are
        # merged into image_paths further down — but ONLY on the first turn or when
        # the message references the selection (see the gate after thread_id is
        # resolved). This stops a selection that drifts over the conversation from
        # silently rebinding or dropping the image input(s). Chat attachments
        # (body.image_paths) are always kept — they're explicit per-message uploads.
        # Canvas-hook mode: the captured API-format prompt of the user's on-canvas
        # graph + the hook directives attached to it. Present only when the graph
        # has AgentYHook nodes; drives the "run my canvas graph" execution path.
        canvas_prompt = body.get("canvas_prompt")
        if not isinstance(canvas_prompt, dict):
            canvas_prompt = None
        canvas_hooks = [h for h in (body.get("canvas_hooks") or []) if isinstance(h, dict)]
        # Arbitrary selected nodes (any type) with their widget values, so the
        # agent can read/alter their parameters and write the change back live.
        canvas_selection = [n for n in (body.get("canvas_selection") or []) if isinstance(n, dict)]
        # What is picked in a history panel (the ComfyUI Image Viewer's strip, ComfyUI's
        # assets sidebar): {viewer, assets}, or null when nothing is.
        history_selection = body.get("history_selection") if isinstance(body.get("history_selection"), dict) else None
        # What the ComfyUI Image Viewer shows (tab, item, frame, range, marks); null while it is closed.
        viewer_state = body.get("viewer_state") if isinstance(body.get("viewer_state"), dict) else None
        # ComfyUI's open workflow tabs. The graph above is the ACTIVE one and
        # cannot say whether it was one of several — so without this, "the other
        # workflow" gets answered about this one, confidently and wrongly.
        open_workflows = [w for w in (body.get("open_workflows") or []) if isinstance(w, dict)]
        # Dry run: the panel's "Run agentY hooks ▾ → Dry run". Build every graph,
        # submit none of them (src/utils/dry_run.py).
        dry_run = bool(body.get("dry_run"))
        # The panel's prompt-loop job landed: a turn nobody typed, which judges
        # the render and, on a FAIL with retries left, writes the next version.
        loop_render = body.get("loop_render") if isinstance(body.get("loop_render"), dict) else None
        # The canvas as it stood when this message was sent (the panel's own
        # serialisation), kept with the turn's checkpoint so undo can put it back.
        canvas_graph = body.get("canvas_graph") if isinstance(body.get("canvas_graph"), dict) else None
        canvas_hash = str(body.get("canvas_hash") or "")[:128]
        canvas_workflow = str(body.get("canvas_workflow") or "")[:512]
        # agentY image-collector nodes wired as hook anchors carry on-disk image
        # paths (widget data) — surface them to the agent as vision with NO
        # pre-run. ONLY when the orchestrator is a vision model: a text-only
        # orchestrator (e.g. dashscope,qwen3.6-flash) rejects image content, so we
        # skip embedding there and rely on the path list in the [CANVAS HOOKS]
        # block (which every orchestrator receives). Cap how many are embedded to
        # bound token cost.
        if canvas_hooks and _orchestrator_supports_vision():
            _coll_imgs = _collector_hook_images(canvas_hooks)
            if _coll_imgs:
                _existing = set(image_paths)
                _add = [p for p in _coll_imgs[:_MAX_HOOK_IMAGES] if p not in _existing]
                if _add:
                    image_paths = _add + image_paths
                if len(_coll_imgs) > _MAX_HOOK_IMAGES:
                    logger.info(
                        "collector hook: embedding %d of %d images as vision "
                        "(all paths listed in the [CANVAS HOOKS] block)",
                        _MAX_HOOK_IMAGES, len(_coll_imgs))
        elif canvas_hooks and _collector_hook_images(canvas_hooks):
            logger.info(
                "collector hook: orchestrator is text-only — not embedding images "
                "as vision; paths are listed in the [CANVAS HOOKS] block.")
        thread_id = body.get("thread_id")
        if not thread_id or cs.get_thread(thread_id) is None:
            thread_id = cs.create_thread(thread_id=thread_id)

        # Gate the canvas selection as inputs: use the CURRENT selection only on
        # the first turn of the thread, or when the message explicitly references
        # the selection ("the selected images", "these nodes", "from the canvas").
        # Otherwise a mid-conversation selection change would silently rebind the
        # inputs — which is not what the user intends.
        if canvas_paths:
            _existing_msgs = (cs.get_thread(thread_id) or {}).get("messages", [])
            _first_turn = not any(m.get("role") == "assistant" for m in _existing_msgs)
            if _first_turn or _message_wants_canvas_inputs(message):
                image_paths = canvas_paths + image_paths
            else:
                logger.info(
                    "Canvas has %d selected input(s) but the message didn't reference "
                    "the selection (and it's not the first turn) — ignoring them as inputs.",
                    len(canvas_paths),
                )

        # The panel just told us what is on its canvas. Keep it: a Slack turn a
        # moment later has no browser of its own to ask, and this one is free.
        _client = str(body.get("client_id") or "")
        if _client:
            canvas_target.touch(_client, thread_id)
        remember_canvas(canvas_prompt, canvas_hooks, canvas_selection, client=_client,
                        history_selection=history_selection, viewer_state=viewer_state)

        # Persist the user's message (raw text).
        if message:
            cs.add_message(thread_id, "user", message)

        # Slash command? Handle synchronously, stream the result lines.
        is_slash = _is_command(message, thread_id)
        if is_slash:
            result = _handle_command(thread_id, message, canvas_prompt=canvas_prompt)
            if result is None:  # /resend → replay first user message as a fresh turn
                t = cs.get_thread(thread_id) or {}
                first = next((m for m in t.get("messages", []) if m["role"] == "user"
                              and not m["content"].strip().lower().startswith("/resend")), None)
                if first is None:
                    result = [_sys("❌ Nothing to resend — no earlier user message in this thread.")]
                else:
                    resend_text = first["content"]
                    def gen_resend():
                        yield _sse({"type": "thread", "id": thread_id})
                        yield _sse(_sys(f"🔁 Resending: {resend_text}"))
                        q: queue.Queue = queue.Queue()
                        rid = uuid.uuid4().hex
                        yield _sse({"type": "request", "request_id": rid})
                        threading.Thread(target=_run_pipeline_stream,
                                         args=(thread_id, resend_text, [], q, rid), daemon=True).start()
                        while True:
                            try:
                                item = q.get(timeout=15)
                            except queue.Empty:
                                yield ": keep-alive\n\n"
                                continue
                            if item is None:
                                break
                            yield _sse(item)
                    return _sse_response(gen_resend())

            def gen_cmd():
                yield _sse({"type": "thread", "id": thread_id})
                for ev in result:
                    yield _sse(ev)
                yield _sse({"type": "done"})
            return _sse_response(gen_cmd())

        # Normal turn → run the pipeline and stream SSE.
        q: queue.Queue = queue.Queue()
        rid = uuid.uuid4().hex
        if _client:
            _turn_canvas[rid] = _client       # its canvas probes go to this page
        threading.Thread(target=_run_pipeline_stream,
                         args=(thread_id, message, image_paths, q, rid),
                         kwargs={"canvas_prompt": canvas_prompt, "canvas_hooks": canvas_hooks,
                                 "canvas_selection": canvas_selection,
                                 "open_workflows": open_workflows, "dry_run": dry_run,
                                 "canvas_graph": canvas_graph, "canvas_hash": canvas_hash,
                                 "canvas_workflow": canvas_workflow,
                                 "loop_render": loop_render,
                                 "history_selection": history_selection,
                                 "viewer_state": viewer_state},
                         daemon=True).start()

        return _sse_response(_stream_turn(q, rid, thread_id))

    # ── Legacy bridge endpoints ────────────────────────────────────────────
    @app.route("/agentY/pending_previews", methods=["GET", "OPTIONS"])
    def pending_previews():
        if request.method == "OPTIONS":
            return "", 204
        with _lock:
            jobs = list(_pending_previews.values())
            for j in [x["job_id"] for x in jobs if x.get("clear")]:
                _pending_previews.pop(j, None)
        return jsonify(jobs)

    @app.route("/agentY/review", methods=["POST", "OPTIONS"])
    def review():
        if request.method == "OPTIONS":
            return "", 204
        payload = request.get_json(silent=True) or {}
        node_id = payload.get("node_id", "?")
        _dispatch_to_agent(payload.get("message", ""), payload.get("image_paths", []),
                           str(node_id) if node_id not in ("?", None) else None)
        return jsonify({"status": "dispatched"})

    # The ComfyUI Image Viewer's "Tag for agentY": a picture from its history becomes a
    # named reference (#name) the same way an `agentY add tag` node makes one. The
    # viewer reaches this through the panel's bridge (agentY-comfyuiConnect).
    @app.route("/agentY/viewer/tag", methods=["POST", "OPTIONS"])
    def viewer_tag():
        if request.method == "OPTIONS":
            return "", 204
        data = request.get_json(silent=True) or {}
        try:
            from src.utils import tag_memory
            entry = tag_memory.remember_file(data.get("tag"), data.get("path"), data.get("role", ""))
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": f"Could not tag it: {exc}"}), 500
        return jsonify({"ok": True, **entry})

    # The remembered tags, for the panel's Manage tags page and the viewer's
    # "Remove tag #name". Only the PROJECT store is touched here: a tag on an
    # `agentY add tag` node lives in the user's graph, and the panel edits that
    # node itself (after asking). Every route is behind the admission guard like
    # the rest of /agentY/*; names go through the same check as tag creation.
    def _tag_call(fn, *args):
        from src.utils import tag_memory
        try:
            return jsonify({"ok": True, **fn(*args)})
        except tag_memory.TagError as exc:
            return jsonify({"ok": False, "error": str(exc)}), exc.status
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:  # noqa: BLE001
            logger.exception("tag operation failed")
            return jsonify({"ok": False, "error": f"The tag could not be changed: {exc}"}), 500

    @app.route("/agentY/tags", methods=["GET", "OPTIONS"])
    def tags_list():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import tag_memory
        return _tag_call(lambda: {"tags": tag_memory.list_tags()})

    @app.route("/agentY/tags/rename", methods=["POST", "OPTIONS"])
    def tags_rename():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import tag_memory
        data = request.get_json(silent=True) or {}
        return _tag_call(tag_memory.rename_tag, data.get("tag"), data.get("to"))

    @app.route("/agentY/tags/delete", methods=["POST", "OPTIONS"])
    def tags_delete():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import tag_memory
        data = request.get_json(silent=True) or {}
        return _tag_call(tag_memory.delete_tag, data.get("tag"))

    @app.route("/agentY/tags/untag", methods=["POST", "OPTIONS"])
    def tags_untag():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import tag_memory
        data = request.get_json(silent=True) or {}
        return _tag_call(tag_memory.untag_file, data.get("tag"), data.get("path"))

    @app.route("/agentY/tags/merge", methods=["POST", "OPTIONS"])
    def tags_merge():
        if request.method == "OPTIONS":
            return "", 204
        from src.utils import tag_memory
        data = request.get_json(silent=True) or {}
        return _tag_call(tag_memory.merge_tags, data.get("from"), data.get("into"),
                         str(data.get("keep") or "into"))

    @app.route("/agentY/node_responses", methods=["GET", "OPTIONS"])
    def node_responses():
        if request.method == "OPTIONS":
            return "", 204
        with _lock:
            data = dict(_node_responses)
            _node_responses.clear()
        return jsonify(data)

    return app


# ── Server startup ─────────────────────────────────────────────────────────────

_server_thread: threading.Thread | None = None

# The sidebar polls a few endpoints on a timer — /agentY/health every 5s whenever
# the panel is open (that heartbeat is what notices a dead host), plus the
# notification/status drains while a generation is in flight. Werkzeug logs one
# access line per request, so an idle host scrolls its own console away and any
# real message drowns in "GET /agentY/health 200". The polling still happens; only
# its *successful* log lines are dropped. A poll that 404s or 500s still prints —
# that is exactly the thing worth seeing. Set AGENTY_LOG_POLLS=1 to log them all.
_QUIET_POLL_PATHS = ("/agentY/health", "/agentY/notifications", "/agentY/status",
                     # Long polls. They are quiet per minute rather than per
                     # second, but each one is now TWO lines — the token header
                     # makes them non-simple requests, so the browser sends a CORS
                     # preflight first and OPTIONS is logged like anything else.
                     "/agentY/permission", "/agentY/canvas_probe")
_ACCESS_LINE_RE = re.compile(r'"[A-Z]+ (?P<path>[^" ]+) HTTP/[\d.]+" (?P<code>\d{3})')
# Werkzeug wraps the request line in ANSI colour for anything that isn't a plain
# 200, which would otherwise stop the pattern above from matching.
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class _QuietPollFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:  # True = keep the line
        try:
            m = _ACCESS_LINE_RE.search(_ANSI_RE.sub("", record.getMessage()))
        except Exception:  # noqa: BLE001 — a log filter must never break logging
            return True
        if not m or not m.group("code").startswith(("2", "3")):
            return True
        return not m.group("path").split("?", 1)[0].endswith(_QUIET_POLL_PATHS)


def _quiet_poll_logging() -> None:
    if os.environ.get("AGENTY_LOG_POLLS", "").strip().lower() in ("1", "true", "yes"):
        return
    wz = logging.getLogger("werkzeug")
    if not any(isinstance(f, _QuietPollFilter) for f in wz.filters):
        wz.addFilter(_QuietPollFilter())


def _launcher_name(platform: str = "") -> str:
    """The script that starts this host on *platform* (default: this one).

    Named by the HOST's platform, not the extension's: the button runs the script
    on the machine the host lives on, and that is the machine running this code.
    """
    return "run_agent.ps1" if (platform or sys.platform) == "win32" else "run_agent.sh"


def _register_with_comfyui(port: int = 0) -> None:
    """Best-effort: tell the ComfyUI sidebar extension where this host lives, so its
    "Start server" button can relaunch the launcher when the host is down, and so
    the panel knows which port to call. Fire-and-forget; never blocks or fails
    startup.

    The launcher is named by THIS process's platform, not the extension's, which is
    the correct way round: the button runs the script on the machine the host lives
    on, and that is the machine running this code.

    *port* is the port actually bound, which is why it is passed in rather than
    re-read from settings. It is the only value that is true no matter how it was
    chosen - a settings file, AGENTY_UI_PORT, or `--port` on the launcher, which no
    file records at all. The panel used to assume 5000 and had no way to learn
    otherwise; on a Mac, where AirPlay holds 5000 and answers, that assumption
    reports a healthy host as down. Sent as a port rather than a whole URL so the
    panel keeps building the address from its own location.hostname and a sidebar
    reaching ComfyUI across the network still works.
    """
    def _once() -> bool:
        try:
            from src.utils.settings import load_settings
            import urllib.request
            base = str(load_settings().get("comfyui_url", "http://127.0.0.1:8188")).rstrip("/")
            payload = {"project_root": str(_project_root()),
                       "run_script": _launcher_name()}
            if port:
                payload["agent_server_port"] = int(port)
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(base + "/agent/register_host", data=body,
                                         headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=5).read()
            logger.info("registered agentY host location with the ComfyUI extension")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("host self-registration skipped: %s", exc)
            return False

    # Kept trying, not tried once. A host started before ComfyUI (or while it
    # restarts) would otherwise leave the PREVIOUS port on record, and a panel
    # asking ComfyUI where the host is would be sent to it: with `--port 5003`
    # because 5001 is taken, that is an address something else answers on, and the
    # panel never wakes up although both sides are running.
    def _do() -> None:
        for pause in _REGISTER_RETRY_PAUSES:
            if _once():
                return
            time.sleep(pause)
        _once()
    threading.Thread(target=_do, name="agentY-register-host", daemon=True).start()


# Seconds between registration attempts while ComfyUI is not answering: quick at
# first (it is usually starting alongside), then every 30 s for about an hour.
_REGISTER_RETRY_PAUSES = (2, 5, 10) + (30,) * 120


_server_failed: str = ""   # set when the listener is gone for good; main() exits on it
_SERVE_MAX_RESTARTS = 5


def _host_log(msg: str) -> None:
    """One line to .logs/host.log - the listener's own life, apart from the turn trace.

    The console window is the only other place an error from the server thread
    went, and nobody reads it after the fact.
    """
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n"
    try:
        path = _project_root() / ".logs" / "host.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line)
    except Exception:  # noqa: BLE001
        pass


def _serve_resilient(host: str, port: int, app, make=None, max_restarts: int = _SERVE_MAX_RESTARTS,
                     pause: float = 1.0) -> None:
    """Serve until the process ends; rebuild the listener if it dies.

    A listener that stops (bind failure, an error out of the accept loop) used to
    leave the process alive and the port closed: the main thread kept waiting on
    a daemon thread that was gone. Now the loop re-binds, and when it cannot, it
    records ``_server_failed`` so main() exits with a clear line instead.
    """
    global _server_failed
    if make is None:
        from werkzeug.serving import make_server as make
    attempts = 0
    while True:
        srv = None
        try:
            srv = make(host, port, app, threaded=True)
            logger.info("agentY chat host ready on http://%s:%d", host, port)
            _host_log(f"listening on {host}:{port}")
            srv.serve_forever()
            # serve_forever only returns after shutdown(); nobody calls it, so
            # treat a return as the listener ending.
            _host_log("serve_forever returned without a shutdown request")
        except BaseException as exc:  # noqa: BLE001
            logger.error("agentY server crashed: %s", exc, exc_info=True)
            _host_log(f"listener died: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        finally:
            try:
                if srv is not None:
                    srv.server_close()
            except Exception:  # noqa: BLE001
                pass
        attempts += 1
        if attempts > max_restarts:
            _server_failed = f"listener on {host}:{port} died {attempts} times; giving up"
            _host_log(_server_failed)
            return
        _host_log(f"re-binding {host}:{port} (attempt {attempts}/{max_restarts})")
        time.sleep(pause)


def server_failure() -> str:
    """Why the listener is gone for good, or "" while it serves (or is retrying)."""
    return _server_failed


def start_agentY_server(agent, host: str = "127.0.0.1", port: int | None = None) -> bool:
    """Start the agentY bridge + chat host in a background daemon thread.

    *port* None means this platform's default - 5000, or 5001 on macOS, where
    AirPlay holds 5000. Resolved here rather than in the signature so the answer
    is this machine's, not whichever machine imported the module.
    """
    global _server_thread, _agent_ref, _pool
    if port is None:
        from src.utils.settings import default_agent_port
        port = default_agent_port()
    _agent_ref = agent
    _pool = PipelinePool(agent, factory=_new_pipeline, max_size=_parallel_limit)
    _configure_shots()
    try:
        from agenty_core.tools.huggingface import add_download_listener
        add_download_listener(_download_finished)
    except Exception:  # noqa: BLE001
        pass
    try:
        from src.utils import canvas_lease
        canvas_lease.set_alive_check(running_threads)
    except Exception:  # noqa: BLE001
        pass
    cs.init_db()

    if _server_thread is not None and _server_thread.is_alive():
        return True
    try:
        from flask import Flask  # noqa: F401
    except ImportError:
        logger.error("Flask is not installed. Run: pip install flask")
        return False

    # Before the app: the guard reads it on the very first request, and the token
    # file must exist before the panel asks ComfyUI for it.
    set_bound_port(port)
    global _bound_host
    _bound_host = str(host)
    _api_guard.session_token(_project_root())
    _note_key_ages()
    _configure_shell_sandbox()
    # A restart is a new session: "allow for this session" must not survive the
    # process whose session it was.
    try:
        from src.utils.tool_permissions import reset_session
        reset_session()
    except Exception:  # noqa: BLE001
        pass

    app = _build_app()
    _quiet_poll_logging()
    # The model lists, fetched while nobody waits: the first settings opening
    # then finds them ready (see _available_models).
    _refresh_models_in_background()

    def _run():
        _serve_resilient(host, port, app)

    _server_thread = threading.Thread(target=_run, name="agentY-bridge-server", daemon=True)
    _server_thread.start()
    logger.info("agentY chat host started on http://%s:%d", host, port)
    # The port too: it is what the panel calls, and only this process knows it.
    _register_with_comfyui(port)
    _start_slack_bridge()
    try:   # older files' dependencies, in the background (src/utils/deps_backfill.py)
        from src.utils import deps_backfill as _deps_backfill
        _deps_backfill.start()
    except Exception as exc:  # noqa: BLE001
        logger.debug("dependencies backfill not started: %s", exc)
    return True


# ── Slack: a second line in, and a second place to watch ──────────────────────

def _is_undo_request(text: str) -> bool:
    """`undo` on its own, with or without the slash.

    Slack's composer takes a leading `/` as one of ITS commands and never sends the
    message, so from Slack the bare word has to be enough.
    """
    return str(text or "").strip().lower() in ("/undo", "undo")


def _slack_undo(thread_id: str) -> str:
    """Undo from Slack: rewind the conversation, answer in its thread."""
    from src.utils import slack_bridge

    thread_id = str(thread_id or "")
    bound = None
    if not thread_id:
        text = ("_Reply `undo` inside a conversation's thread to undo its last step — "
                "a message at the top level starts a new conversation, which has "
                "nothing to undo._")
    else:
        events = _undo_last_step(thread_id, origin="slack")
        text = "\n\n".join(str(e.get("message") or e.get("data") or "")
                            for e in events).strip()
        bound = cs.get_slack_thread(thread_id)
    bridge = slack_bridge.current()
    if bridge is not None and text:
        channel = (bound or {}).get("channel") or bridge.default_channel
        if channel:
            bridge.post(channel, text, thread_ts=(bound or {}).get("root_ts", ""))
    return uuid.uuid4().hex


def _slack_compact(thread_id: str) -> str:
    """`compact` from Slack: shrink the conversation's history, answer in its thread.

    Like undo, it is not a turn — nothing is asked of the agent — so it is
    answered here rather than started as one.
    """
    from src.utils import slack_bridge

    thread_id = str(thread_id or "")
    bound = None
    if not thread_id:
        text = ("_Reply `compact` inside a conversation's thread to shrink its history — "
                "a message at the top level starts a new conversation, which has none._")
    else:
        events = _compact_now(thread_id)
        text = "\n\n".join(str(e.get("message") or e.get("data") or "")
                            for e in events).strip()
        bound = cs.get_slack_thread(thread_id)
    bridge = slack_bridge.current()
    if bridge is not None and text:
        channel = (bound or {}).get("channel") or bridge.default_channel
        if channel:
            bridge.post(channel, text, thread_ts=(bound or {}).get("root_ts", ""))
    return uuid.uuid4().hex


def _slack_start_turn(text: str, image_paths: list, thread_id: str = "",
                      requester: dict | None = None,
                      slack_root: tuple | None = None) -> str:
    """Run a turn asked for from Slack, in the conversation it belongs to.

    *thread_id* comes from the Slack thread the message was posted in. Empty
    means a message at the top level of the DM, which starts a NEW conversation
    — the same gesture as opening a new chat in the panel, and the reason a
    thread is worth having: without one, every message would land in whatever
    chat happened to be current.

    Its events reach the panel too; the turn bus does not care who asked.
    """
    if _is_undo_request(text):
        return _slack_undo(thread_id)
    if str(text or "").strip().lower() in ("/compact", "compact"):
        return _slack_compact(thread_id)
    thread_id = str(thread_id or "")
    if not thread_id or cs.get_thread(thread_id) is None:
        thread_id = cs.create_thread(title="New chat")
    # A request asked for in a Slack channel: the conversation lives in that
    # thread, belongs to the person who asked, and starts from what the team
    # has told the agent to remember about them and the project.
    run_text = text
    if slack_root and slack_root[0] and slack_root[1] and not cs.get_slack_thread(thread_id):
        cs.set_slack_thread(thread_id, str(slack_root[0]), str(slack_root[1]))
    if requester and requester.get("user"):
        from src.utils import team_store
        team_store.set_requester(thread_id, **requester)
        ctx = team_store.context_block(requester)
        if ctx:
            run_text = ctx + "\n\n" + text
    if text:
        cs.add_message(thread_id, "user", text)
    # Ask the browser what is on the canvas. Without this a Slack turn has no
    # graph at all and every canvas tool answers "no on-canvas graph is loaded",
    # which reads as the agent refusing to look at a workflow that is open in
    # front of you.
    # Fetched inside the turn (canvas_provider), not here: waiting for the page
    # first delayed the turn's start, and with it every sign of life in Slack.
    q: queue.Queue = queue.Queue()
    rid = uuid.uuid4().hex
    threading.Thread(target=_run_pipeline_stream,
                     args=(thread_id, run_text, list(image_paths or []), q, rid),
                     kwargs={"origin": "slack",
                             "canvas_provider": None if _server_mode.headless()
                             else canvas_provider_for(thread_id)},
                     name="agentY-slack-turn", daemon=True).start()
    # Nothing reads this queue: Slack is fed by the bus, not by the stream. Drain
    # it anyway, or the turn blocks on a queue that fills and never empties.
    threading.Thread(target=_drain_queue, args=(q,), daemon=True).start()
    return rid


_api_tickets: dict = {}          # turn id -> queue Ticket of a request that waited


def _server_health() -> dict:
    """What `/agentY/health?deep=1` adds: mode, queue, Slack, and whether ComfyUI answers."""
    from src.utils import slack_bridge, turn_queue
    out: dict = {"headless": _server_mode.headless(),
                 "user_tokens": _user_auth.enabled(),
                 "bind": _bound_host or None}
    snap = turn_queue.shared().snapshot()
    out["queue"] = {"limit": snap["limit"], "running": len(snap["running"]),
                    "waiting": len(snap["queued"])}
    bridge = slack_bridge.current()
    out["slack"] = {"enabled": slack_bridge.enabled(), "connected": bridge is not None,
                    "channels": len(getattr(bridge, "allowed_channels", []) or [])}
    try:
        import urllib.request
        from src.utils.settings import load_settings
        base = str(load_settings().get("comfyui_url", "http://127.0.0.1:8188")).rstrip("/")
        t0 = time.time()
        with urllib.request.urlopen(base + "/system_stats", timeout=2) as resp:
            out["comfyui"] = {"url": base, "ok": resp.status == 200,
                              "ms": int((time.time() - t0) * 1000)}
    except Exception as exc:  # noqa: BLE001 - "down" is the answer, not an error
        out["comfyui"] = {"ok": False, "error": type(exc).__name__}
    return out


def _use_api_queue() -> bool:
    """Do turn-API requests wait in the shared line? Only on a server install
    (headless, or per-user tokens): a desktop host starts them at once, as ever."""
    return _server_mode.headless() or _user_auth.enabled()


def _api_start_turn(text: str, image_paths: list, thread_id: str = "",
                    title: str = "", user: dict | None = None,
                    canvas: str = "") -> tuple[str, str]:
    """Run a turn asked for through the turn API (``POST /agentY/turns``): the same
    orchestrator, skills and hooks as a panel turn, with nobody streaming it.

    Returns ``(turn_id, thread_id)``. Like a Slack turn it is fed to the turn bus
    only (the panel follows it from /agentY/runs when that conversation is open),
    and it asks the open panel for the canvas. Raises ``ValueError`` for what is
    not a turn: nothing to say, a slash command, or a conversation already busy.

    *canvas* is the turn's canvas target (:mod:`src.utils.canvas_target`):
    ``"none"``, ``"conversation"`` (the default: a panel that shows this
    conversation, if one does) or the client id of one such panel. A turn with no
    panel behind it has no canvas, and says so when it reaches for one.
    """
    canvas = canvas_target.normalize(canvas)
    text = str(text or "").strip()
    if not text:
        raise ValueError("message is empty")
    thread_id = str(thread_id or "")
    if thread_id and cs.get_thread(thread_id) is None:
        raise ValueError(f"no conversation '{thread_id}' (omit it to start a new one)")
    if thread_id and thread_id in running_threads():
        raise ValueError(f"conversation '{thread_id}' is already running a turn: wait "
                         "for it, answer it, or stop it first")
    if text.startswith("/") and _is_command(text, thread_id):
        raise ValueError("slash commands are not turns; send the request in words")
    for p in image_paths or []:
        if not os.path.isfile(p):
            raise ValueError(f"attachment not found on the host's disk: {p}")
    if not thread_id:
        thread_id = cs.create_thread(title=(str(title).strip() or "New chat")[:120])
    cs.add_message(thread_id, "user", text)
    rid = uuid.uuid4().hex
    run_text = text
    if user and user.get("name"):
        # Whose turn this is: for the usage ledger and for who may answer for it.
        from src.utils import team_store
        who = {"user": user["name"], "channel": "", "project": "", "name": user["name"]}
        team_store.set_requester(thread_id, **who)
        ctx = team_store.context_block(who)
        if ctx:
            run_text = ctx + "\n\n" + text
    paths = [str(p) for p in image_paths or []]

    def _go() -> str:
        q: queue.Queue = queue.Queue()
        threading.Thread(target=_run_pipeline_stream,
                         args=(thread_id, run_text, paths, q, rid),
                         kwargs={"origin": "api",
                                 "canvas_provider": None if _server_mode.headless()
                                 else canvas_provider_for(thread_id, canvas)},
                         name="agentY-api-turn", daemon=True).start()
        threading.Thread(target=_drain_queue, args=(q,), daemon=True).start()
        return rid

    if not _use_api_queue():
        _go()
        return rid, thread_id
    from src.utils import turn_queue
    try:
        ticket = turn_queue.shared().submit(_go, text=text, thread_id=thread_id, label="api",
                                            user=(user or {}).get("name", ""))
    except turn_queue.QueueFull as exc:
        raise ValueError(f"the queue is full ({exc}); try again in a few minutes")
    if ticket.state == turn_queue.QUEUED:
        if len(_api_tickets) > 500:
            _api_tickets.clear()
        _api_tickets[rid] = ticket
    return rid, thread_id


def _drain_queue(q: "queue.Queue") -> None:
    while True:
        try:
            if q.get(timeout=3600) is None:
                return
        except queue.Empty:
            return


# ── Shots: turns a lead conversation starts in other conversations ────────────

def _start_background_turn(thread_id: str, text: str, *, origin: str,
                           dry_run: bool = False) -> str:
    """Run a turn nobody is streaming: a shot briefed by its lead, or a lead
    woken by its shots. The message is already in the conversation. The panel
    follows it through /agentY/runs/<id>/stream when the conversation is opened,
    and it shows in the list with its dot meanwhile.

    A shot has no canvas: it builds its own workflow. The lead, woken by its
    shots, is given the open graph (asked of the panel, as a Slack turn is), so
    it can put the workflows its shots report into it.
    """
    q: queue.Queue = queue.Queue()
    rid = uuid.uuid4().hex
    kwargs = {"origin": origin, "dry_run": bool(dry_run)}
    # The canvas of a shot's conversation is its lead's: the panel that shows the
    # lead is the one asked, not whichever page is open.
    try:
        lead = (cs.shot_of(thread_id) or {}).get("lead_id") or thread_id
    except Exception:  # noqa: BLE001
        lead = thread_id
    if origin == "shots":
        kwargs["canvas_provider"] = canvas_provider_for(lead)
    else:
        # A BRANCH of a hook pipeline is handed its own stages of the open graph;
        # a plain shot still has no canvas and builds its own workflow.
        try:
            from src.utils import shots as _shots
            scope = _shots.scope_of(thread_id)
        except Exception:  # noqa: BLE001
            scope = []
        if scope:
            kwargs["canvas_provider"] = _branch_canvas(scope, lead)
    threading.Thread(target=_run_pipeline_stream,
                     args=(thread_id, text, [], q, rid),
                     kwargs=kwargs,
                     name=f"agentY-{origin}-turn", daemon=True).start()
    threading.Thread(target=_drain_queue, args=(q,), daemon=True).start()
    return rid


# Canvas patches a WATCHING page applies: the review ones, which say where a run
# is waiting and gather what is being reviewed. Each is handed out once per run,
# to whichever page watches first, so opening the conversation again later does
# not put a collector back to what it held before the user edited it.
_WATCH_PATCHES = {"review_collector", "review_text", "review_released", "flow_state"}
_watch_sent: set = set()
_watch_lock = threading.Lock()


def _watch_delivers(rid: str, index: int, event: dict) -> bool:
    """Should this canvas patch of a watched turn go to the page asking for it?

    A review's own patches always did. So do VALUES now - a parameter set, a text
    placed: a lead woken by its branches has no page of its own, and without this
    nothing it or its branches wrote ever reached the canvas. Once per patch, so
    a page that looks again does not write over what the user changed since.
    Changes to the graph's structure are still not replayed: late, against a
    canvas that has moved on, they land on the wrong nodes.
    """
    op = event.get("op")
    is_value = (op is None and isinstance(event.get("params"), dict)) or op == "place_text"
    if str(op or "") not in _WATCH_PATCHES and not is_value:
        return False
    key = (str(rid), int(index))
    with _watch_lock:
        if key in _watch_sent:
            return False
        if len(_watch_sent) > 5000:           # a long-lived host: start over
            _watch_sent.clear()
        _watch_sent.add(key)
    return True


def _watch_may_edit(turn, rid: str, index: int, event: dict, client: str) -> bool:
    """May this canvas patch of a watched turn reach the page *client*?

    A turn started from a panel streams to that panel, and a second page only
    watches (:func:`_watch_delivers`). A turn nobody streams (API, Slack, a shot)
    edits ONE panel: the one it took its graph from. Every other page - a user's
    own tab, a script's browser - gets none of its edits, whatever it is
    watching. The owning page gets all of them, once each.
    """
    if getattr(turn, "origin", "panel") == "panel":
        return _watch_delivers(rid, index, event)
    owner = _turn_canvas.get(str(rid), "")
    if not owner or owner != str(client or ""):
        return False
    if event.get("patch_id") and canvas_ack.expired(event["patch_id"]):
        return False             # the agent was told it failed: do not apply it now
    key = (str(rid), int(index))
    with _watch_lock:
        if key in _watch_sent:
            return False
        if len(_watch_sent) > 5000:
            _watch_sent.clear()
        _watch_sent.add(key)
    return True


def _branch_canvas(hook_ids: list, thread_id: str = ""):
    """A canvas provider for a branch: the open graph, with only its own stages.

    The graph itself is whole - what a stage touches is worked out from it, and a
    branch's stages reach into nodes they share with nobody. Only the hook list
    is cut down, so the branch sees, plans and is gated by its own stages alone.
    """
    def _provide() -> dict:
        from src.utils import shots as _shots
        snap = dict(request_canvas(thread_id=thread_id) or {}) if thread_id else {}
        snap["hooks"] = _shots.scoped_hooks(snap.get("hooks") or [], hook_ids)
        snap["selection"] = []
        return snap
    return _provide


def _thread_running(thread_id: str) -> bool:
    """A turn of *thread_id* is registered, waiting for an agent, or holding one."""
    if _turn_running(thread_id):
        return True
    return bool(_pool is not None and _pool.is_running(thread_id))


def _interject_thread(thread_id: str, text: str) -> bool:
    """Hand *text* to *thread_id*'s running turn (False if it has none yet)."""
    with _reply_lock:
        rid = next((k for k, v in _run_registry.items()
                    if v.get("thread_id") == thread_id and v.get("task") is not None), None)
    return bool(rid and interject_bus.post(rid, text, urgent=False))


def _configure_shots() -> None:
    try:
        from src.utils import shots
        shots.configure(start_turn=_start_background_turn, is_running=_thread_running,
                        stop_thread=_stop_thread, interject=_interject_thread,
                        became_lead=_became_lead)
    except Exception:  # noqa: BLE001 — shots must never stop the host from starting
        logger.warning("shots unavailable", exc_info=True)


def _became_lead(thread_id: str) -> None:
    """*thread_id* just started its first shot: its turn continues on the Lead model."""
    pipeline = _pool.pipeline_of(thread_id) if _pool is not None else _agent_ref
    if pipeline is not None and hasattr(pipeline, "use_lead_model"):
        pipeline.use_lead_model(True)


def _current_step(req_id: str) -> dict | None:
    """What turn *req_id* is doing right now — so a message sent into it can say
    when it will be read (at the end of that step)."""
    step = turn_bus.current_tool(req_id)
    if not step:
        return None
    if step["name"] in ("download_hf_model", "wait_for_download"):
        try:
            from agenty_core.tools.huggingface import download_progress
            jobs = download_progress()
            if jobs:
                step["download"] = jobs[0]
        except Exception:  # noqa: BLE001
            pass
    return step


def _download_finished(job: dict) -> None:
    """A download ended — said in the panel even when the turn that started it
    has moved on or ended."""
    try:
        res = json.loads(job.get("result") or "{}")
    except Exception:  # noqa: BLE001
        res = {}
    if res.get("skipped"):
        return
    name = job.get("filename", "a model")
    if res.get("ok"):
        status_bus.notify(f"⬇️ Download finished: {name} → {res.get('path', '')}")
    elif res.get("cancelled"):
        status_bus.notify(f"⬇️ Download stopped: {name} (the partial file is kept and resumes next time)")
    else:
        status_bus.notify(f"⬇️ Download failed: {name} — {str(res.get('error', ''))[:200]}")


def _stop_thread(thread_id: str) -> bool:
    """Stop *thread_id*'s turn the way the panel's Stop does: the agent loop and
    this conversation's prompts in ComfyUI."""
    found = _cancel_run_by_thread(thread_id)
    try:
        _interrupt_comfy(owner=thread_id)
    except Exception:  # noqa: BLE001
        pass
    return found


def _slack_answer(request_id: str, text: str) -> bool:
    """Feed a Slack reply to an agent question that is holding a turn open."""
    with _reply_lock:
        entry = _reply_registry.get(request_id)
    if not entry:
        return False
    loop, q = entry
    loop.call_soon_threadsafe(q.put_nowait, text)
    return True


def _slack_interject(request_id: str, text: str) -> bool:
    """Hand a Slack message to the turn already running (see /agentY/interject)."""
    return bool(interject_bus.post(request_id, text, urgent=False))


def _start_slack_bridge() -> None:
    try:
        from src.utils import slack_bridge
    except Exception:  # noqa: BLE001
        return
    if not slack_bridge.enabled():
        return
    try:
        ok = slack_bridge.start(start_turn=_slack_start_turn, answer=_slack_answer,
                                interject=_slack_interject,
                                downloads_dir=_project_root() / "output" / "slack_uploads")
        if ok:
            status_bus.notify("💬 Slack bridge connected — turns mirror to your DM.")
    except Exception:  # noqa: BLE001 — Slack must never stop the host from starting
        logger.exception("slack: bridge failed to start")
