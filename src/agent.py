"""
agentY – A ComfyUI agent built on the //eStrands Agents SDK.

Two-agent pipeline:
  • Query Templates  – Ollama (default) or any LLM; pattern-matching/resolution only.
                  Produces a brainbriefing JSON.
  • Assemble Workflow       – Claude (default) or any LLM; workflow assembly, execution, QA.
"""

import datetime
from agenty_core.dashscope_endpoints import DEFAULT_BASE_URL as _DASHSCOPE_DEFAULT_URL  # noqa: E402
import json
import logging
import os
import subprocess
from pathlib import Path

import requests

from strands import Agent, AgentSkills
from strands.models.anthropic import AnthropicModel as _BaseAnthropicModel
from strands.models.ollama import OllamaModel
from strands.agent.conversation_manager import SlidingWindowConversationManager
from strands.hooks.registry import HookRegistry
from strands.hooks.events import AfterToolCallEvent

# Removed `handoff_to_user` tool registration — not used by agents anymore.

from src.utils.comfyui_interrupt_hook import ComfyUIInterruptHook
from src.utils.unknown_tool_hook import UnknownToolHookProvider
from src.utils.costs import compute_cost_from_usage, input_side, _extract_meta

from src.tools import (
    QUERYTEMPLATES_TOOLS,
    ASSEMBLEWORKFLOW_TOOLS,
    ORCHESTRATOR_TOOLS,
    INFO_TOOLS,
    SEARCHWEB_TOOLS,
    PLANNER_TOOLS,
    LEARNINGS_TOOLS,
    VISION_AGENT_TOOLS,
    VIDEO_AGENT_TOOLS,
    CODER_TOOLS,
    FIX_WORKFLOW_ASSEMBLY_TOOLS,
    GENERATE_NEW_WORKFLOW_TOOLS,
    reset_patch_workflow_guard,
)
from src.steering import get_ASSEMBLEWORKFLOW_steering_handlers, get_QUERYTEMPLATES_steering_handlers


# ---------------------------------------------------------------------------
# Settings loader – reads config/settings.json once; env vars always win.
# ---------------------------------------------------------------------------

def _load_settings() -> dict:
    """Return the merged settings (TOML defaults ⊕ local JSON overrides), or {}.

    Delegates to :mod:`src.utils.settings`, the single settings loader for the app.
    """
    from src.utils.settings import load_settings
    return load_settings()


def _settings() -> dict:
    """The merged settings dict — the single shared cache (see src.utils.settings).

    Returns the SAME cached object on every call, so a runtime override written into
    it (e.g. by ``/switch_model``) is visible to every reader until the cache is
    invalidated (a settings save) or the process restarts.
    """
    return _load_settings()


def _cfg(env_var: str, *settings_path: str, default: str | int = "") -> str | int:
    """Return a config value with priority: env var > settings.json > default.

    Args:
        env_var:       Name of the environment variable to check first.
        *settings_path: Sequence of keys to traverse in the ``llm`` block,
                        e.g. ``"pipeline", "QUERYTEMPLATES_ollama_model"``.
        default:       Hard-coded fallback when neither env var nor JSON key is set.
    """
    # 1. Environment variable wins
    val = os.environ.get(env_var)
    if val is not None:
        return int(val) if isinstance(default, int) else val

    # 2. Walk settings.json["llm"][...path...]
    node: dict | str | int = _settings().get("llm", {})
    for key in settings_path:
        if not isinstance(node, dict):
            break
        node = node.get(key, {})  # type: ignore[assignment]
    if node and not isinstance(node, dict):
        return int(node) if isinstance(default, int) else str(node)

    # 3. Hard-coded default
    return default


# Which TIER each role inherits its model from when it has no explicit override.
#
# Thirteen per-role dropdowns were really expressing about five decisions — in a
# typical install every "cheap" role held the same value, every vision role held
# the same value, and so on. Tiers make that the default and leave the per-role
# override as the exception it should be.
#
# The groupings are deliberate, not cosmetic:
#   * research_assembly — reasoning over templates/graphs; the repair and
#     build-from-scratch specialists belong with the assembler they stand in for
#     (they already fell back to it, silently and invisibly, before this existed).
#   * fast_utility — short, cheap, high-frequency calls where a big model buys
#     nothing.
#   * vision — reads images the user supplied.
#   * qa_judge — kept OUT of `vision` on purpose: it judges finished work once per
#     output, and a weak judge either waves defects through or fails clean work and
#     triggers a pointless re-render. It is worth more than the input reader.
#   * coder / orchestrator — one role each; both usually want a specific model
#     rather than a shared tier.
#   * lead — the orchestrator of a conversation that runs a sequence of shot
#     conversations (src/utils/shots.py). Few turns, each deciding a lot. Blank
#     means the orchestrator's model.
_ROLE_TIERS: dict[str, str] = {
    "orchestrator": "orchestrator",
    "lead": "lead",
    "query_templates": "research_assembly",
    "assemble_workflow": "research_assembly",
    "fix_workflow_assembly": "research_assembly",
    "generate_new_workflow": "research_assembly",
    "info": "fast_utility",
    "search_web": "fast_utility",
    "planner": "fast_utility",
    "learnings": "fast_utility",
    "llm_functions": "fast_utility",
    "build_skill": "fast_utility",
    "executor_vision_model": "vision",
    "vision_agent": "vision",
    "video_agent": "vision",
    "qa_checker": "qa_judge",
    "coder": "coder",
    "world_builder": "research_assembly",
}

# Human labels for the tier selectors (used by the settings UI via /agentY/settings).
TIER_LABELS: dict[str, str] = {
    "orchestrator": "Orchestrator — drives every turn",
    "lead": "Lead — plans a sequence and reviews its shots (blank: as Orchestrator)",
    "research_assembly": "Research & assembly — templates, graph building, repair",
    "fast_utility": "Fast utility — short cheap calls (info, search, planner, …)",
    "vision": "Vision — reads input images and video",
    "qa_judge": "QA judge — grades finished outputs (worth a stronger model)",
    "coder": "Coder — writes scripts and custom nodes",
}


def role_model(role: str, default: str = "", env_var: str = "") -> str:
    """The ``'provider,model'`` for *role*: env var → override → tier → *default*.

    An empty per-role value means **inherit** rather than "unset", which is what
    lets the tier do its job; an existing settings.local.json that pins a role
    keeps winning, so nothing anyone has already configured changes meaning.
    """
    if env_var:
        val = os.environ.get(env_var)
        if val:
            return val
    explicit = str(_cfg("", "pipeline", role, default="") or "").strip()
    if explicit:
        return explicit
    tier = _ROLE_TIERS.get(role)
    if tier:
        inherited = str(_cfg("", "tiers", tier, default="") or "").strip()
        if inherited:
            return inherited
    if role == "lead":
        # No lead model of its own: the lead is the orchestrator, thinking or not.
        return role_model("orchestrator", default=default, env_var="ORCHESTRATOR_LLM")
    return default


# Agents built under a name that is not a role of their own.
_THINK_ALIASES = {"brain": "assemble_workflow", "subagent": "orchestrator"}
_ON = ("1", "true", "yes", "on")
_OFF = ("0", "false", "no", "off")


def role_thinking(role: str) -> bool:
    """Whether *role* reasons before answering: ``[llm.thinking_roles]`` (``""``
    inherits) → its tier in ``[llm.thinking]`` → off.

    The providers' own switches (``anthropic.think``, ``dashscope.enable_thinking``,
    ``ollama.think``) still turn it on for every agent of that provider.
    """
    role = _THINK_ALIASES.get(role, role)
    llm = (_settings() or {}).get("llm") or {}

    def _flag(value):
        if isinstance(value, bool):
            return value
        text = str(value if value is not None else "").strip().lower()
        if text in _ON:
            return True
        if text in _OFF:
            return False
        return None

    per_role = _flag((llm.get("thinking_roles") or {}).get(role))
    if per_role is not None:
        return per_role
    tiers = llm.get("thinking") or {}
    tier = _ROLE_TIERS.get(role, role)
    return bool(_flag(tiers.get(tier)))


def _provider_think(env_var: str, *path: str) -> bool:
    raw = os.environ.get(env_var)
    if raw is None:
        node = (_settings() or {}).get("llm") or {}
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        raw = node
    if isinstance(raw, bool):
        return raw
    return str(raw if raw is not None else "").strip().lower() in _ON


def _parse_llm_setting(value: str) -> tuple[str, str]:
    """Split a 'provider,model' string into (provider, model).

    The model part is an empty string when the value contains no comma
    (e.g. when the value came from a plain QUERYTEMPLATES_LLM env var).
    """
    provider, _, model = value.partition(",")
    return provider.strip(), model.strip()


# Provider tokens routed through Alibaba Model Studio (DashScope)'s
# OpenAI-compatible endpoint. Use any of them in settings.json, e.g.
# "query_templates": "dashscope,qwen-plus".
_DASHSCOPE_PROVIDERS = {"dashscope", "modelstudio", "qwen", "alibaba"}
# OpenAI and Google Gemini are also driven through the OpenAI-compatible client
# (Gemini via its OpenAI-compat endpoint), gated on their own API keys. Use e.g.
# "orchestrator": "openai,gpt-4o" or "orchestrator": "google,gemini-2.5-pro".
_OPENAI_PROVIDERS = {"openai", "gpt"}
_GEMINI_PROVIDERS = {"google", "gemini"}
from src.utils import custom_providers as _custom_providers  # noqa: E402
# Models that run on this machine: no price, nothing billed ("is_ollama" in the
# cost metadata predates the second one).
_LOCAL_PROVIDERS = frozenset({"ollama", "strata"})
# Every graph agentY queues passes agenty_core's prompt hook; Strata's steps the
# local model aside when it holds the card (a no-op unless a role runs on Strata).
try:
    from src.utils import strata as _strata_mod  # noqa: E402
    _strata_mod.install()
except Exception:  # noqa: BLE001
    pass


class _CallPrompt(str):
    """The call's system prompt as Strands hands it to the model (one string),
    still carrying the content blocks it was joined from."""

    blocks: list | None = None


class AnthropicModel(_BaseAnthropicModel):
    """AnthropicModel with the request marked for prompt caching: the tools, the
    stable system prompt and the conversation so far (src/utils/anthropic_cache.py).

    Without the conversation's breakpoints every call of a tool loop sent the
    whole history fresh; only the ~60k tokens of tools and prompt were read back.
    """

    # The TTL of the tools' and the system prompt's cache entries ("5m" or "1h");
    # _build_model sets it from llm.anthropic.cache_ttl.
    _cache_ttl = "5m"

    # Cache-write tokens billed at the one-hour rate (2x), summed over this model's
    # calls. Strands' metrics sum only the keys they know, so the one-hour part
    # (``cacheWrite1hInputTokens``) is kept here and read by :func:`_usage_with_1h`.
    cache_write_1h_total = 0

    async def stream(self, messages, tool_specs=None, system_prompt=None, *, tool_choice=None, **kwargs):  # type: ignore[override]
        # Strands passes the prompt both joined and as its content blocks; only the
        # blocks show where the stable prompt ends and the turn's guidance begins.
        blocks = kwargs.get("system_prompt_content")
        if isinstance(system_prompt, str) and isinstance(blocks, list) and blocks:
            system_prompt = _CallPrompt(system_prompt)
            system_prompt.blocks = list(blocks)
        async for event in super().stream(messages, tool_specs, system_prompt, tool_choice=tool_choice, **kwargs):
            yield event

    def format_request(self, messages, tool_specs=None, system_prompt=None, tool_choice=None):  # type: ignore[override]
        req = super().format_request(messages, tool_specs, system_prompt, tool_choice)
        # ``params.system`` is the prompt as it was when the model was built, and
        # it wins over the one passed here - so whatever the agent's prompt has
        # gained since (the skills, the guidance for this kind of turn) never
        # arrived. The prompt of the call is the agent's, cached the same way.
        from src.utils import anthropic_cache  # noqa: PLC0415
        prompt = system_prompt if isinstance(system_prompt, str) and system_prompt.strip() else None
        return anthropic_cache.apply(req, prompt, getattr(system_prompt, "blocks", None) if prompt else None,
                                     ttl_static=self._cache_ttl)

    def format_chunk(self, event):  # type: ignore[override]
        """Surface Anthropic prompt-cache token counts in the usage metadata.

        The upstream Strands Anthropic model maps only ``input_tokens`` /
        ``output_tokens`` and silently drops ``cache_read_input_tokens`` and
        ``cache_creation_input_tokens``.  Because this model caches the system
        prompt and the entire tools block, the cached tokens — the bulk of input
        on warm calls, plus the 1.25x cache-write on the cold call — would
        otherwise be billed at $0.  We re-attach them as ``cacheReadInputTokens``
        / ``cacheWriteInputTokens`` so the Strands metrics layer accumulates them
        (it already sums those keys) and the cost accounting can price them.
        """
        chunk = super().format_chunk(event)
        if isinstance(event, dict) and event.get("type") == "metadata":
            usage = event.get("usage") or {}
            meta_usage = chunk.get("metadata", {}).get("usage")
            if isinstance(meta_usage, dict):
                cache_read = usage.get("cache_read_input_tokens")
                cache_write = usage.get("cache_creation_input_tokens")
                if cache_read is not None:
                    meta_usage["cacheReadInputTokens"] = int(cache_read or 0)
                if cache_write is not None:
                    # The total (5m + 1h); the 1h part is a part of it and is
                    # priced at 2x instead of 1.25x (see utils/costs.py).
                    meta_usage["cacheWriteInputTokens"] = int(cache_write or 0)
                    split = usage.get("cache_creation")
                    if isinstance(split, dict):
                        w1h = min(int(cache_write or 0), int(split.get("ephemeral_1h_input_tokens") or 0))
                        meta_usage["cacheWrite1hInputTokens"] = w1h
                        self.cache_write_1h_total += w1h
        return chunk


def _load_models() -> dict:
    """Return the parsed models.json, or {} if the file is absent/invalid."""
    path = Path(__file__).parent.parent / "config" / "models.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


_MODELS: dict = {}  # populated lazily


def _models() -> dict:
    global _MODELS
    if not _MODELS:
        _MODELS = _load_models()
    return _MODELS


def _build_model_table() -> str:
    """Build a markdown model-reference section from models.json.

    Returns a ``## Models`` section with one table per category, ready to
    be spliced into any system prompt that contains ``{{MODEL_TABLE}}``.
    Returns an empty string if models.json is missing.
    """
    data = _models()
    if not data:
        return ""

    # Human-readable category titles in display order
    category_titles: dict[str, str] = {
        "unets":        "UNETs",
        "checkpoints":  "Checkpoints",
        "vae":          "VAE",
        "clip":         "CLIP",
        "controlnets":  "ControlNets",
        "loras":        "LoRAs",
    }

    # Legacy models.json carried curated shortname->path maps under these keys.
    # When they are absent, derive them from the auto-scanned `available`
    # inventory (which reflects EVERY ComfyUI search path, incl. extra drives
    # like L:/) so the researcher always sees what is actually installed.
    if not any(isinstance(data.get(k), dict) and data.get(k) for k in category_titles):
        available = data.get("available", {})
        _folder_map = {
            "unets":       ("diffusion_models", "unet", "unet_gguf"),
            "checkpoints": ("checkpoints",),
            "vae":         ("vae",),
            "clip":        ("text_encoders", "clip", "clip_gguf"),
            "controlnets": ("controlnet",),
            "loras":       ("loras",),
        }
        derived: dict[str, dict[str, str]] = {}
        for cat, folders in _folder_map.items():
            entries: dict[str, str] = {}
            for folder in folders:
                for path in available.get(folder, []):
                    if isinstance(path, str):
                        entries.setdefault(Path(path).name, path)
            if entries:
                derived[cat] = entries
        data = {**data, **derived}

    lines: list[str] = [
        "## Models",
        "",
        "Use these paths verbatim — they come from the Query Templates' brainbriefing.",
        "Do NOT check, download, or guess model paths yourself.",
    ]

    for key, title in category_titles.items():
        entries = data.get(key)
        if not entries:
            continue
        col_w = max(len(k) for k in entries)
        lines.append("")
        lines.append(f"### {title}")
        lines.append(f"| {'shortname':<{col_w}} | path |")
        lines.append(f"|{'-' * (col_w + 2)}|------|")
        for shortname, path in entries.items():
            lines.append(f"| {shortname:<{col_w}} | {path} |")

    return "\n".join(lines)


_MODELS_POINTER = """## Models

The installed models are not listed here — look them up: `find_local_models`
lists what is installed by part of a name (`"*wan2.2*"`, `"ltx-2.5"`), with the
path a loader node takes; `check_model` says whether an exact file is installed
and returns that path. Use the paths they return verbatim. Never write a model
path from memory: a name that is nearly right loads nothing."""


# Map from resolved llm name → system-prompt markdown filename stem.
_SYSTEM_PROMPT_FILE: dict[str, str] = {
    "query_templates": "system_prompt.query_templates",
    "assemble_workflow": "system_prompt.assemble_workflow",
    "orchestrator": "system_prompt.orchestrator",
    "planner": "system_prompt.planner",
    "info": "system_prompt.info",
    "search_web": "system_prompt.search_web",
    "learnings": "system_prompt.learnings",
    "qa_checker": "system_prompt.qaChecker",
    "vision_agent": "system_prompt.vision_agent",
    "video_agent": "system_prompt.video_agent",
    "coder": "system_prompt.coder",
}


def _load_system_prompt(llm: str) -> str:
    """Load the system prompt for *llm* and inject the model table."""
    # Allow override of system prompt filenames from config/settings.json.
    # Settings may provide exact filenames (with or without .md) under
    # the `system_prompts` mapping. Fall back to the built-in stems.
    cfg_map = _settings().get("system_prompts", {})
    configured = cfg_map.get(llm)
    if configured:
        stem = configured
    else:
        stem = _SYSTEM_PROMPT_FILE.get(llm, f"system_prompt.{llm}")

    # Accept either 'name' or 'name.md' in settings and normalize to a path.
    if stem.endswith(".md"):
        filename = stem
    else:
        filename = f"{stem}.md"
    config_dir = Path(__file__).parent.parent / "config"
    prompts_dir = config_dir / "system_prompts"
    # Prefer prompts in ./config/system_prompts/, fall back to ./config/ directly.
    candidate = prompts_dir / filename
    if candidate.exists():
        path = candidate
    else:
        path = config_dir / filename
    print(f"[agentY] System prompt: {path.resolve()}")
    text = path.read_text(encoding="utf-8")
    if "{{MODEL_TABLE}}" in text:
        # Every installed model, as a table, was ~10.7k tokens — more than half of
        # the orchestrator's prompt, sent with every step — for something it looks
        # up with a tool anyway (check_model / find_local_models). Setting
        # models_table_in_prompt = true puts the table back.
        table = _build_model_table() if _settings().get("models_table_in_prompt", False)             else _MODELS_POINTER
        text = text.replace("{{MODEL_TABLE}}", table)
    if "{{EXTERNAL_MODEL_DIR}}" in text:
        ext_dir = _models().get("external_model_dir", "")
        text = text.replace("{{EXTERNAL_MODEL_DIR}}", ext_dir)
    if "{{BRAINBRIEF_EXAMPLE}}" in text:
        example_path = Path(__file__).parent.parent / "config" / "brainbrief_example.json"
        if example_path.exists():
            example_text = example_path.read_text(encoding="utf-8")
            text = text.replace("{{BRAINBRIEF_EXAMPLE}}", example_text)
        else:
            print(f"[agentY] Warning: brainbrief_example.json not found at {example_path.resolve()}")
    if "{{DECISION_EXAMPLE}}" in text:
        example_path = Path(__file__).parent.parent / "config" / "researcher_decision_example.json"
        if example_path.exists():
            text = text.replace("{{DECISION_EXAMPLE}}", example_path.read_text(encoding="utf-8"))
        else:
            print(f"[agentY] Warning: researcher_decision_example.json not found at {example_path.resolve()}")
    return text


_THINK_SUPPORT_CACHE: dict[str, bool] = {}


def _ollama_supports_thinking(model_id: str, host: str) -> bool:
    """Return True if the Ollama model advertises the 'thinking' capability.

    Passing `think` to a non-thinking model (e.g. qwen3-coder) is a 400 error,
    so callers gate the flag on this. Cached per model; on any lookup failure
    returns False (safest — never send an unsupported param)."""
    if model_id in _THINK_SUPPORT_CACHE:
        return _THINK_SUPPORT_CACHE[model_id]
    supported = False
    try:
        import ollama  # noqa: PLC0415
        resp = ollama.Client(host).show(model_id)
        caps = getattr(resp, "capabilities", None)
        if caps is None and isinstance(resp, dict):
            caps = resp.get("capabilities")
        supported = "thinking" in (caps or [])
    except Exception:  # noqa: BLE001
        supported = False
    _THINK_SUPPORT_CACHE[model_id] = supported
    return supported


def _ensure_ollama_model(model_id: str, host: str) -> None:
    """Pull *model_id* via ``ollama pull`` if it is not already present locally.

    Checks the Ollama REST API first; only pulls when the model is absent.
    Streams pull progress to stdout so the user can see download progress.
    """
    try:
        resp = requests.get(f"{host}/api/tags", timeout=10)
        resp.raise_for_status()
        local_names = {m["name"] for m in resp.json().get("models", [])}
        # Ollama stores names as "model:tag"; normalise the requested id the same way.
        normalised = model_id if ":" in model_id else f"{model_id}:latest"
        if normalised in local_names or model_id in local_names:
            print(f"[agentY] Ollama model '{model_id}' already present — skipping pull.")
            return
    except Exception as exc:  # noqa: BLE001
        print(f"[agentY] Warning: could not query Ollama tags ({exc}). Attempting pull anyway.")

    print(f"[agentY] Pulling Ollama model '{model_id}' …")
    try:
        subprocess.run(["ollama", "pull", model_id], check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Failed to pull Ollama model '{model_id}': {exc}") from exc
    except FileNotFoundError:
        raise RuntimeError(
            "The 'ollama' CLI was not found on PATH. "
            "Install Ollama from https://ollama.com and ensure it is in PATH."
        )


# Note: cost-estimation removed — only token counts are reported.


# ---------------------------------------------------------------------------
# Token-usage hook – prints token counts after every tool call
# ---------------------------------------------------------------------------

def _usage_with_1h(agent) -> dict:
    """The agent's accumulated usage plus ``cacheWrite1hInputTokens``, which
    Strands does not sum (the model keeps that count)."""
    usage = dict(agent.event_loop_metrics.accumulated_usage)
    w1h = int(getattr(getattr(agent, "model", None), "cache_write_1h_total", 0) or 0)
    if w1h:
        usage["cacheWrite1hInputTokens"] = w1h
    return usage


class TokenUsageHookProvider:
    """Prints a token-usage summary line after every tool call and appends to
    ./logs/tokens_usage.log.

    Shows the delta (tokens consumed since the last report) and the
    running accumulated total so the operator can monitor costs in
    real time.
    """

    @staticmethod
    def _resolve_log_path() -> Path:
        _project_root = Path(__file__).parent.parent
        rel = _settings().get("tokens_usage_log", "./.logs/tokens_usage.log")
        return _project_root / rel

    _log_path: Path = Path(__file__).parent.parent / ".logs" / "tokens_usage.log"

    def __init__(self, role: str = "agent", is_ollama: bool = False) -> None:
        self.__class__._log_path = self._resolve_log_path()
        self._role = role
        self._is_ollama = is_ollama
        self._prev_in = 0
        self._prev_out = 0
        self._prev_cache_read = 0
        self._prev_cache_write = 0
        self._prev_w1h = 0
        # What has been reported to the turn's live usage line (src/utils/
        # turn_usage.py) - kept apart from the per-tool deltas above, which are
        # only taken after tool calls.
        self._live = {"in": 0, "out": 0, "cr": 0, "cw": 0, "cost": 0.0}
        # What the provider itself stated as cost (src/utils/usage_capture.py), as
        # of the last tool-call report and the last live report.
        self._prev_rep = (0.0, 0, 0)
        self._live_rep = (0.0, 0, 0)

    @staticmethod
    def _reported_delta(agent, prev: tuple) -> tuple:
        """``(snapshot, delta_cost)``: the cost the provider stated for the calls
        since *prev*, or None unless it stated one for every one of them."""
        from src.utils.usage_capture import snapshot  # noqa: PLC0415
        cur = snapshot(agent)
        if cur[1] < prev[1]:
            prev = (0.0, 0, 0)
        d_calls, d_cc = cur[1] - prev[1], cur[2] - prev[2]
        if d_cc > 0 and d_cc == d_calls:
            return cur, max(0.0, cur[0] - prev[0])
        return cur, None

    def register_hooks(self, registry: HookRegistry, **kwargs) -> None:  # noqa: ARG002
        registry.add_callback(AfterToolCallEvent, self._on_after_tool_call)
        # The live line moves at every point the totals can have changed: after a
        # tool call, before the next model call (the library adds a call's usage
        # only after its own after-model hook has run), and when the agent is done
        # - which is what catches the final answer, a call no tool follows.
        try:
            from strands.hooks.events import AfterInvocationEvent, BeforeModelCallEvent  # noqa: PLC0415
            registry.add_callback(AfterToolCallEvent, lambda e, **k: self._report_live(e.agent))
            registry.add_callback(BeforeModelCallEvent, lambda e, **k: self._report_live(e.agent, calls=1))
            registry.add_callback(AfterInvocationEvent, lambda e, **k: self._report_live(e.agent))
        except Exception:  # noqa: BLE001 - an older library: no live line, nothing else lost
            pass

    def _report_live(self, agent, calls: int = 0) -> None:
        """Hand the turn what this agent used since it last did."""
        try:
            from src.utils import turn_usage  # noqa: PLC0415
            usage = _usage_with_1h(agent)
            now = {"in": int(usage.get("inputTokens", 0) or 0),
                   "out": int(usage.get("outputTokens", 0) or 0),
                   "cr": int(usage.get("cacheReadInputTokens", 0) or 0),
                   "cw": int(usage.get("cacheWriteInputTokens", 0) or 0)}
            cost = None
            try:
                cost = float(compute_cost_from_usage(usage, agent)[0])
            except Exception:  # noqa: BLE001 - no price known for this model
                cost = None
            last = self._live
            if now["in"] < last["in"] or now["out"] < last["out"]:
                # The agent's own counter started over (a new turn): what it shows
                # now is all new.
                last = {"in": 0, "out": 0, "cr": 0, "cw": 0, "cost": 0.0}
            d = {k: now[k] - last[k] for k in ("in", "out", "cr", "cw")}
            d_cost = None if cost is None else max(0.0, cost - float(last.get("cost") or 0.0))
            self._live_rep, d_rep = self._reported_delta(agent, self._live_rep)
            if d_rep is not None:
                d_cost = d_rep      # the provider's own figure beats the estimate
            self._live = {**now, "cost": cost if cost is not None else float(last.get("cost") or 0.0)}
            if calls or any(d.values()):
                # Between two reports at most one model call has finished, so a
                # rise in input IS that call's input. Only the orchestrator's says
                # how big the conversation is; a specialist's is its own.
                # Anthropic keeps cache reads/writes beside the fresh input (a warm
                # call's fresh input is 2-4 tokens), so the size of the call is
                # the three added; elsewhere they are inside inputTokens already.
                _fresh, _cr, _cw, call_in = input_side(
                    {"inputTokens": d["in"], "cacheReadInputTokens": d["cr"],
                     "cacheWriteInputTokens": d["cw"]}, agent)
                turn_usage.add(d["in"], d["out"], d["cr"], d["cw"], d_cost, calls=calls,
                               last_call=call_in if self._role == "orchestrator" else 0,
                               cached_in_input=(call_in == d["in"]))
        except Exception:  # noqa: BLE001 - never break the agent loop for a status line
            pass

    def _on_after_tool_call(self, event: AfterToolCallEvent, **kwargs) -> None:  # noqa: ARG002
        try:
            usage = _usage_with_1h(event.agent)
            in_tok = usage.get("inputTokens", 0)
            out_tok = usage.get("outputTokens", 0)
            cache_read = usage.get("cacheReadInputTokens", 0)
            cache_write = usage.get("cacheWriteInputTokens", 0)

            # Compute delta since last report
            d_in = in_tok - self._prev_in
            d_out = out_tok - self._prev_out
            d_cr = cache_read - self._prev_cache_read
            d_cw = cache_write - self._prev_cache_write
            self._prev_in = in_tok
            self._prev_out = out_tok
            self._prev_cache_read = cache_read
            self._prev_cache_write = cache_write
            w1h = int(usage.get("cacheWrite1hInputTokens", 0) or 0)
            d_w1h = w1h - self._prev_w1h
            self._prev_w1h = w1h
            self._prev_rep, d_rep = self._reported_delta(event.agent, self._prev_rep)

            tool_name = event.tool_use.get("name", "?")

            # Detect skill name for script-based skills (run_script)
            tool_display = tool_name
            try:
                import re as _re

                if "run_script" in (tool_name or "").lower():
                    tool_input = event.tool_use.get("input") or event.tool_use.get("arguments") or ""
                    cmd = ""
                    if isinstance(tool_input, dict):
                        cmd = tool_input.get("command") or ""
                    elif isinstance(tool_input, str):
                        cmd = tool_input
                    else:
                        try:
                            cmd = str(tool_input)
                        except Exception:
                            cmd = ""

                    m = _re.search(r"skills[\\/](?P<name>[a-z0-9\-]+)", cmd, _re.I)
                    if m:
                        skill_name = m.group("name")
                        tool_display = f"{tool_name} (skill:{skill_name})"
            except Exception:
                tool_display = tool_name

            delta_parts = [f"+{d_in:,} in", f"+{d_out:,} out"]
            if d_cr:
                delta_parts.append(f"+{d_cr:,} cache hit")
            if d_cw:
                delta_parts.append(f"+{d_cw:,} cache write")

            total_parts = [f"{in_tok:,} in", f"{out_tok:,} out"]
            if cache_read:
                total_parts.append(f"{cache_read:,} cache hit")
            if cache_write:
                total_parts.append(f"{cache_write:,} cache write")

            # Per-tool token deltas are printed to the console for live
            # debugging only.  Cost is intentionally NOT shown here — the
            # single whole-generation cost is reported once at the end of the
            # turn (see chainlit_app / main.py).  Full per-call cost still goes
            # to the tokens_usage.log file below for offline analysis.
            summary_line = (
                f"\U0001fa99 [{self._role}] after {tool_display}: "
                f"{' / '.join(delta_parts)}  "
                f"(total: {' / '.join(total_parts)})"
            )
            print(f"\n{summary_line}")

            # ── Append to log file ────────────────────────────────────────
            try:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                # Try to compute cost for this accumulated usage; ignore failures
                cost_str = ""
                try:
                    cost_val, total_tokens = compute_cost_from_usage(usage, event.agent)
                    cost_str = f" cost=${cost_val:.2f}/tokens={total_tokens}"
                except Exception:
                    cost_str = ""
                # Where the cost of THIS line's delta comes from: the provider's
                # own figure (dcost, USD) or the price-table estimate.
                if d_rep is not None:
                    cost_str += f" src=reported dcost={d_rep:.6f}"
                elif self._is_ollama:
                    cost_str += " src=free"
                else:
                    cost_str += " src=estimated"

                # Record which model produced this usage so the Token Usage
                # overview can filter by model. Older log lines predate this
                # field; the parser falls back to the role for those.
                model_str = ""
                try:
                    _prov, _mid, _ = _extract_meta(event.agent)
                    if _prov or _mid:
                        model_str = f"{_prov}/{_mid}"
                except Exception:
                    model_str = ""

                log_entry = (
                    f"{ts} [{self._role}] tool={tool_display} "
                    f"delta=+{d_in}in/+{d_out}out/+{d_cr}cache_read/+{d_cw}cache_write"
                    f"  total={in_tok}in/{out_tok}out/{cache_read}cache_read/{cache_write}cache_write"
                    f"{cost_str} model={model_str} w1h=+{d_w1h}\n"
                )
                with self._log_path.open("a", encoding="utf-8") as f:
                    f.write(log_entry)
            except Exception:
                pass  # Never break the agent loop for file I/O errors
        except Exception:
            pass  # Never break the agent loop for cosmetic output


# ---------------------------------------------------------------------------
# Tool-activity hook – surfaces the agent's tool calls + results to the chat UI
# ---------------------------------------------------------------------------

def _summarize_tool_result(result: object, cap: int = 800) -> str:
    """Reduce a Strands ToolResult to a short display string.

    A ToolResult is ``{"status": ..., "content": [{"text"|"json": ...}, ...]}``.
    Joins the content blocks' text/json into one string, truncated to *cap*.
    """
    try:
        parts: list[str] = []
        content = result.get("content") if isinstance(result, dict) else None
        for block in (content or []):
            if not isinstance(block, dict):
                parts.append(str(block))
            elif "text" in block:
                parts.append(str(block["text"]))
            elif "json" in block:
                parts.append(json.dumps(block["json"], ensure_ascii=False))
            else:
                parts.append(str(block))
        text = " ".join(p for p in parts if p).strip()
        if not text and isinstance(result, dict):
            text = str(result.get("status", ""))
    except Exception:  # noqa: BLE001
        text = str(result)
    return _truncate_activity(text, cap)


def _truncate_activity(s: object, cap: int = 800) -> str:
    s = str(s)
    return s if len(s) <= cap else s[:cap] + f" …(+{len(s) - cap} chars)"


class ToolActivityHookProvider:
    """Pushes each tool call (name + input) and result to ``tool_activity`` so the
    chat UI can render what the agent is doing, inline in the conversation.

    ``role`` labels which agent is running the tool (e.g. ``orchestrator``,
    ``query_templates``, ``subagent``); the side panel renders it in brackets
    before the tool name, so it's clear which agent made each call.
    """

    def __init__(self, role: str = "agent") -> None:
        self._role = role

    def register_hooks(self, registry: HookRegistry, **kwargs) -> None:  # noqa: ARG002
        from strands.hooks.events import BeforeToolCallEvent, AfterToolCallEvent
        registry.add_callback(BeforeToolCallEvent, self._on_before)
        registry.add_callback(AfterToolCallEvent, self._on_after)

    def _on_before(self, event, **kwargs) -> None:  # noqa: ANN001, ARG002
        try:
            from src.utils.tool_activity import push
            tu = getattr(event, "tool_use", None) or {}
            card = {
                "phase": "call",
                "id": tu.get("toolUseId", ""),
                "agent": self._role,
                "name": tu.get("name", "tool"),
                "input": _truncate_activity(tu.get("input", {})),
            }
            # analyze_image is answered by the vision agent, not by the caller.
            from src.utils.tool_delegate import delegate_for
            via = delegate_for(card["name"], tu.get("input"))
            if via:
                card["via"] = via
            push(card)
        except Exception:  # noqa: BLE001
            pass

    def _on_after(self, event, **kwargs) -> None:  # noqa: ANN001, ARG002
        try:
            from src.utils.tool_activity import push
            tu = getattr(event, "tool_use", None) or {}
            exc = getattr(event, "exception", None)
            if exc is not None:
                summary = f"error: {exc}"
            else:
                summary = _summarize_tool_result(getattr(event, "result", None))
            push({
                "phase": "result",
                "id": tu.get("toolUseId", ""),
                "agent": self._role,
                "name": tu.get("name", "tool"),
                "result": summary,
            })
        except Exception:  # noqa: BLE001
            pass


class NarrationHookProvider:
    """Forwards what a specialist says between its tool calls to the chat panel.

    A specialist runs inside one of the orchestrator's tool calls, so nothing it
    writes is streamed — the user sees the tool cards and, at the very end, its
    answer. Its remarks alongside a tool call ("found 7 cars, now the pillars")
    are exactly the running commentary missing from that, so each one goes to
    the progress buffer as it is added. The final message (no tool call in it)
    is the answer the orchestrator gets back, and is left to it.
    """

    def __init__(self, prefix: str = "") -> None:
        self._prefix = prefix

    def register_hooks(self, registry: HookRegistry, **kwargs) -> None:  # noqa: ARG002
        from strands.hooks.events import MessageAddedEvent
        registry.add_callback(MessageAddedEvent, self._on_message)

    def _on_message(self, event, **kwargs) -> None:  # noqa: ANN001, ARG002
        try:
            msg = getattr(event, "message", None) or {}
            if msg.get("role") != "assistant":
                return
            content = msg.get("content") or []
            if not any(isinstance(c, dict) and "toolUse" in c for c in content):
                return
            text = " ".join(str(c.get("text") or "") for c in content if isinstance(c, dict)).strip()
            if not text:
                return
            if len(text) > 400:
                text = text[:400].rsplit(" ", 1)[0] + " …"
            from agenty_core.utils.progress_signal import push
            push(f"{self._prefix}{text}")
        except Exception:  # noqa: BLE001
            pass


class ToolPermissionHookProvider:
    """Hold a tool that acts outside this process until a person says yes.

    ``cancel_tool`` is Strands' own primitive for this: setting it turns the call
    into an error result the agent reads and can respond to, rather than an
    exception that ends the turn. A declined command should leave the agent able
    to say "you declined that, shall I do X instead" — which is the difference
    between a permission prompt and a crash.

    The decision itself lives in :mod:`src.utils.tool_permissions`; this is only
    the wiring, so the policy can be tested without an agent.
    """

    def register_hooks(self, registry: HookRegistry, **kwargs) -> None:  # noqa: ARG002
        from strands.hooks.events import BeforeToolCallEvent
        registry.add_callback(BeforeToolCallEvent, self._on_before)

    def _on_before(self, event, **kwargs) -> None:  # noqa: ANN001, ARG002
        try:
            from src.utils import tool_permissions as tp
            tu = getattr(event, "tool_use", None) or {}
            name = str(tu.get("name", ""))

            settings = _load_settings() or {}
            sec = settings.get("security") or {}
            ask_for = sec.get("ask_before_tools", list(tp.DEFAULT_ASK_TOOLS))
            if not tp.must_ask(name, tu.get("input", {}) or {}, ask_for):
                return

            decision = tp.request(
                name, tu.get("input", {}) or {},
                timeout=float(sec.get("tool_prompt_timeout_seconds", tp.DEFAULT_TIMEOUT) or 0),
                unattended_allows=(str(sec.get("unattended_tool_policy", "deny")).lower()
                                   == "allow"),
            )
            if not decision.allowed:
                event.cancel_tool = (
                    f"Not run — {decision.reason} Do not retry this call; ask the "
                    "user what they would like instead, or propose a different "
                    "approach.")
        except Exception as exc:  # noqa: BLE001
            # A broken gate must not become a broken agent — but it must not
            # silently become an open gate either, so it is said out loud.
            logging.getLogger("agentY.tool_permissions").warning(
                "tool permission check failed for %s (allowing): %s",
                (getattr(event, "tool_use", None) or {}).get("name", "?"), exc)


class MagnificWatchHookProvider:
    """Auto-register async Magnific creations for background auto-drop.

    Magnific generation tools (``magnific__video_generate`` / ``image_generate`` /
    upscale, …) return immediately with a queued ``creations[].identifier``; the
    render finishes minutes later. On each ``AfterToolCallEvent`` for a
    ``magnific__`` tool, this inspects the result for queued creation ids and hands
    them to :func:`src.utils.magnific_watch.register_from_result`, which watches
    each to completion and drops the finished asset onto the canvas + pops a note.
    Deterministic — it never relies on the model to call a watch tool.
    """

    def register_hooks(self, registry: HookRegistry, **kwargs) -> None:  # noqa: ARG002
        from strands.hooks.events import AfterToolCallEvent
        registry.add_callback(AfterToolCallEvent, self._on_after)

    def _on_after(self, event, **kwargs) -> None:  # noqa: ANN001, ARG002
        try:
            tu = getattr(event, "tool_use", None) or {}
            name = tu.get("name", "")
            if not name.startswith("magnific__"):
                return
            if getattr(event, "exception", None) is not None:
                return
            from src.utils import magnific_watch
            n = magnific_watch.register_from_result(getattr(event, "result", None), tool=name)
            # Log unconditionally (even n==0) so a *missed* auto-drop is diagnosable:
            # n==0 means this magnific__ result carried no queued creation id to watch
            # (already terminal, unparseable, or a non-generating tool). Goes to the
            # persistent .logs/magnific_watch.log via the shared watcher logger.
            logging.getLogger("agentY.magnific_watch").info(
                "hook: %s → registered %d watcher(s)", name, n)
        except Exception as exc:  # noqa: BLE001
            logging.getLogger("agentY.magnific_watch").warning(
                "hook: register_from_result failed for a magnific__ tool: %s",
                exc, exc_info=True)


# ---------------------------------------------------------------------------
# Skills directory – lives at <project_root>/skills/
# ---------------------------------------------------------------------------
_SKILLS_DIR = Path(__file__).parent.parent / "skills"

# Runtime-authored ("scratch") skills the orchestrator writes via create_skill.
# Kept in a subdirectory so they are easy to identify/clean and never collide
# with the curated project skills. Registered as a second AgentSkills source
# (the skill loader only discovers immediate child dirs, so a nested subdir must
# be passed as its own source).
_SCRATCH_SKILLS_DIR = _SKILLS_DIR / "_scratch"

# Curated orchestrator-only skills, grouped in their own folder (e.g. self-extension
# moved out of the base system prompt). Like _scratch, it's a nested subdir of
# skills/, so the loader only sees its child skills when it's passed as its own
# source — hence it's added as a third AgentSkills root below.
_ORCH_SKILLS_DIR = _SKILLS_DIR / "orchestrator-skills"

# Per-agent skill scoping. AgentSkills(skills=…) accepts individual skill DIRS, not
# just parent roots, so each agent gets an explicit allowlist instead of the whole
# skills/ folder. This stops a builder from ever seeing (and mis-activating) an
# orchestrator/story skill and, more importantly, stops the router from seeing the
# assembly skills it must delegate — while shared skills (batch-handoff) simply
# appear in both lists.
#
# The workflow builders (query_templates / assemble_workflow / fix_workflow /
# generate_new). NOTE: 'output-paths' is deliberately NOT here — its media-kind
# routing rules are now baked into the assembly base prompts so they ALWAYS apply,
# and 'custom-node-from-github' is omitted because it is only ever baked into the
# coder subagent (via _load_subagent_skill), never activated from a listing.
_ASSEMBLY_SKILL_NAMES = [
    "annotation", "assemble-from-template", "assemble-new-workflow",
    "assemble-workflow-learnings",
    "flux-sampling", "image-batch", "kling-multishot", "prompting", "recipe",
    "seedance-reference",
    "upscale-ultimatesd", "video-gemini-motionpromptgeneration",
    "workflow-templates", "batch-handoff",
]
# Orchestrator-owned skills (router / writing / batch handoff / image prep). The
# self-extension skill lives under _ORCH_SKILLS_DIR and is added separately.
_ORCH_SKILL_NAMES = [
    "story-synopsis", "story-scene", "story-storyboard",
    "spawn-subagent", "batch-handoff", "image-downsize",
    # Building a hook pipeline on the canvas out of agentY's own nodes.
    "hook-pipeline",
    # Tidying the open canvas: groups, names, colours, layout, saving.
    "canvas-layout",
    # Image/video generation on the user's own DashScope key.
    "dashscope-generate",
    # Showing files in the ComfyUI Image Viewer / opening an edit in its Edit panel.
    "show-in-viewer",
    # Picture -> 3D scene -> camera move -> control video.
    "camera-move-control",
    # Rigging and animating a character, clips, cameras and turntables in the viewer's 3D space
    # (animate_character, animate_scene, render_turntables).
    "character-animation",
    # Tracking a plate's camera in the viewer's matchmove (matchmove).
    "matchmove",
    # World Labs Atlas: picture / prompt -> 3D scene mesh.
    "worldlabs-atlas",
    # Rendering on the Deadline farm.
    "deadline-farm",
    # Where open-weight models run (local / hybrid / Comfy Cloud) and the per-turn override.
    "execution-modes",
    # One partner (API) node built from its schema and run directly (partner_run).
    "partner-run",
    # Modelling to match a reference photo in Blender (MCP): measure, camera,
    # blockout, detail, look - one build script rebuilt every pass.
    "model-from-reference",
    # Destruction in Houdini: fracture, constraints, RBD sim, dust / smoke, cloth, flipbook.
    "dcc-destruction-houdini",
    # Editable motion graphics: write a scene (data), the viewer edits it, Remotion renders it.
    "motion-graphics-scene",
    # Training a LoRA: dataset, the user's approval, local / hosted trainers, reading the signals.
    "lora-training",
]


def _skill_sources(names: list[str]) -> list[str]:
    """Turn skill dir names under skills/ into explicit AgentSkills sources, keeping
    only those that exist on disk."""
    return [str(_SKILLS_DIR / n) for n in names if (_SKILLS_DIR / n / "SKILL.md").is_file()]


def _orchestrator_skill_sources() -> list[str]:
    """The orchestrator's AgentSkills sources: its owned skills + the grouped
    orchestrator-skills folder (self-extension) + the runtime _scratch dir. Used at
    build time AND by orchestration._rescan_skills so a live create_skill re-scan
    preserves the exact scoping instead of re-widening to the whole skills/ dir."""
    return _skill_sources(_ORCH_SKILL_NAMES) + [str(_ORCH_SKILLS_DIR), str(_SCRATCH_SKILLS_DIR)]


# Roles whose agents run inside an orchestrator tool call and act on the task —
# see SpecialistInterjectHook in src/utils/interject_hook.py.
_SPECIALIST_INTERJECT_ROLES = frozenset({
    "query_templates", "info", "planner", "search_web", "fix_workflow_assembly",
    "generate_new_workflow", "coder", "subagent", "brain",
})


def _make_agent(
    *,
    role: str,
    llm: str,
    system_prompt: str,
    tools: list,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    dashscope_model: str | None = None,
    max_tokens: int | None = None,
    plugins: list | None = None,
    **kwargs,
) -> Agent:
    """Internal helper that builds a model and wraps it in a Strands Agent.

    Args:
        role: Human-readable label used in log output (e.g. 'query_templates', 'assemble_workflow').
        llm: LLM backend – ``'claude'`` or ``'ollama'``.
        system_prompt: Full system prompt string.
        tools: List of @tool-decorated callables to give the agent.
        ollama_model: Override for the Ollama model ID.
        anthropic_model: Override for the Anthropic model ID.
        max_tokens: Override for Anthropic max_tokens.
        plugins: Optional list of Strands plugins (e.g. AgentSkills).
        **kwargs: Extra kwargs forwarded to the Strands Agent constructor.
    """
    llm = llm.strip().lower()
    model, model_id = _build_model(role=role, llm=llm, system_prompt=system_prompt,
                                   ollama_model=ollama_model, anthropic_model=anthropic_model,
                                   dashscope_model=dashscope_model, max_tokens=max_tokens)
    return _wrap_agent(role=role, llm=llm, model=model, model_id=model_id,
                       system_prompt=system_prompt, tools=tools, plugins=plugins, **kwargs)


def _build_model(*, role: str, llm: str, system_prompt: str,
                 ollama_model: str | None = None, anthropic_model: str | None = None,
                 dashscope_model: str | None = None, max_tokens: int | None = None):
    """The model client for *role* on *llm*, with *role*'s reasoning setting
    (:func:`role_thinking`). Returns ``(model, model_id)``."""
    llm = llm.strip().lower()
    want_think = role_thinking(role)
    if llm == "ollama":
        model_id = ollama_model or str(_cfg("OLLAMA_MODEL", "ollama", "model", default="qwen3-vl:30b"))
        from src.utils.settings import ollama_host as _ollama_host
        host = _ollama_host()
        # Ollama defaults num_ctx to ~4k, which truncates the large agent prompts
        # (query_templates/assemble_workflow carry the full model table) and yields
        # malformed brainbriefings. Give the local model a big context window.
        # -1 (the default) = worked out from the graphics card (src.utils.ollama_window).
        from src.utils.ollama_window import resolve as _resolve_window
        num_ctx = _resolve_window(_cfg("OLLAMA_NUM_CTX", "ollama", "num_ctx", default=-1))
        # From-scratch builds emit a long tool-call sequence; a low output cap
        # trips MaxTokensReachedException, so raise num_predict/max_tokens too.
        # -1 (the default) = worked out from the window (ollama_window.output_allowance).
        from src.utils.ollama_window import output_allowance as _output_allowance
        ol_max_tokens = _output_allowance(_cfg("OLLAMA_MAX_TOKENS", "ollama", "max_tokens", default=-1), num_ctx)
        # qwen3.6 is a reasoning model: its <think> chain-of-thought consumes output
        # tokens and, on complex brainbriefings, exhausts max_tokens -> the
        # unrecoverable MaxTokensReachedException (observed ~50% of text-to-image
        # recipes). The briefing/patch work is structured extraction, not deep
        # reasoning, so disable thinking. think=False is the root-cause fix; a mild
        # repeat_penalty guards residual repetition without degrading JSON (1.3 did).
        repeat_penalty = float(_cfg("OLLAMA_REPEAT_PENALTY", "ollama", "repeat_penalty", default=1.1))
        think = want_think or _provider_think("OLLAMA_THINK", "ollama", "think")
        _ensure_ollama_model(model_id, host)
        # Only pass the `think` flag to models that actually support thinking:
        # a non-thinking model (e.g. qwen3-coder) rejects it with a 400.
        _add_args = {}
        if _ollama_supports_thinking(model_id, host):
            _add_args["think"] = think
        model = OllamaModel(host=host, model_id=model_id, max_tokens=ol_max_tokens,
                            options={"num_ctx": num_ctx, "repeat_penalty": repeat_penalty},
                            additional_args=_add_args)
        print(f"[agentY:{role}] Using Ollama — {model_id} (num_ctx={num_ctx}, "
              f"max_tokens={ol_max_tokens}, repeat_penalty={repeat_penalty}, "
              f"think={_add_args.get('think', 'n/a')})")
    elif llm in _DASHSCOPE_PROVIDERS:
        # Alibaba Model Studio (DashScope) via its OpenAI-compatible endpoint.
        from src.utils.usage_capture import capturing_openai_model  # noqa: PLC0415
        OpenAIModel = capturing_openai_model()
        model_id = dashscope_model or str(_cfg("DASHSCOPE_MODEL", "dashscope", "model", default="qwen-plus"))
        base_url = str(_cfg("DASHSCOPE_BASE_URL", "dashscope", "base_url",
                            default=_DASHSCOPE_DEFAULT_URL))
        api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("ALIBABA_API_KEY") or ""
        if not api_key:
            print(f"[agentY:{role}] WARNING: DASHSCOPE_API_KEY not set — Model Studio calls will fail.")
        ds_max_tokens = max_tokens or int(_cfg("DASHSCOPE_MAX_TOKENS", "dashscope", "max_tokens", default=8192))
        # Thinking per agent ([llm.thinking]); dashscope.enable_thinking turns it
        # on for every DashScope agent. Off by default: most of the work here is
        # structured extraction and assembly. The reasoning a Qwen model returns is
        # left out of the history it is sent next (Strands drops reasoningContent
        # for the Chat Completions API), so a tool loop with thinking on works.
        _ds_think = want_think or _provider_think(
            "DASHSCOPE_ENABLE_THINKING", "dashscope", "enable_thinking")
        model = OpenAIModel(
            client_args={"api_key": api_key, "base_url": base_url},
            model_id=model_id,
            params={"max_tokens": ds_max_tokens, "extra_body": {"enable_thinking": _ds_think}},
        )
        print(f"[agentY:{role}] Using Alibaba Model Studio (DashScope) — {model_id} (thinking={_ds_think})")
    elif llm in _OPENAI_PROVIDERS:
        # OpenAI proper, via the same OpenAI-compatible Strands client. The model id
        # threads in through ``dashscope_model`` (the shared openai-compatible model
        # slot the factories populate from settings).
        from src.utils.usage_capture import capturing_openai_model  # noqa: PLC0415
        OpenAIModel = capturing_openai_model()
        model_id = dashscope_model or str(_cfg("OPENAI_MODEL", "openai", "model", default="gpt-4o"))
        base_url = str(_cfg("OPENAI_BASE_URL", "openai", "base_url", default="https://api.openai.com/v1"))
        api_key = os.environ.get("OPENAI_API_KEY") or ""
        if not api_key:
            print(f"[agentY:{role}] WARNING: OPENAI_API_KEY not set — OpenAI calls will fail.")
        oc_max_tokens = max_tokens or int(_cfg("OPENAI_MAX_TOKENS", "openai", "max_tokens", default=8192))
        oc_params: dict = {"max_tokens": oc_max_tokens}
        if want_think:
            # Reasoning models only (o-series, gpt-5…); others refuse the field.
            oc_params["reasoning_effort"] = "medium"
        model = OpenAIModel(
            client_args={"api_key": api_key, "base_url": base_url},
            model_id=model_id,
            params=oc_params,
        )
        print(f"[agentY:{role}] Using OpenAI — {model_id} (thinking={want_think})")
    elif llm in _GEMINI_PROVIDERS:
        # Google Gemini through its OpenAI-compatible endpoint (same client). Key
        # from GEMINI_API_KEY or GOOGLE_API_KEY.
        from src.utils.gemini_compat import GeminiCompatModel  # keeps Gemini 3 thought signatures
        model_id = dashscope_model or str(_cfg("GEMINI_MODEL", "google", "model", default="gemini-2.5-flash"))
        base_url = str(_cfg("GEMINI_BASE_URL", "google", "base_url",
                            default="https://generativelanguage.googleapis.com/v1beta/openai/"))
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        if not api_key:
            print(f"[agentY:{role}] WARNING: GEMINI_API_KEY/GOOGLE_API_KEY not set — Gemini calls will fail.")
        oc_max_tokens = max_tokens or int(_cfg("GEMINI_MAX_TOKENS", "google", "max_tokens", default=8192))
        gm_params: dict = {"max_tokens": oc_max_tokens}
        if want_think:
            gm_params["reasoning_effort"] = "medium"   # Gemini's OpenAI-compatible knob
        model = GeminiCompatModel(
            client_args={"api_key": api_key, "base_url": base_url},
            model_id=model_id,
            params=gm_params,
        )
        print(f"[agentY:{role}] Using Google Gemini — {model_id} (thinking={want_think})")
    elif llm == "strata":
        # Strata, a local model server (src/utils/strata.py): the OpenAI client with
        # Qwen's thinking switch in the request, and every call through the gate
        # that shares the GPU with ComfyUI.
        from src.utils import strata as _strata  # noqa: PLC0415
        _st = _strata.config()
        model_id = dashscope_model or _st["model"]
        _st_think = want_think or _provider_think("STRATA_THINK", "strata", "think")
        model = _strata.build_model(model_id, max_tokens=max_tokens, think=_st_think)
        print(f"[agentY:{role}] Using Strata (local, {_st['base_url']}) — {model_id} (thinking={_st_think})")
    elif llm in _custom_providers.load():
        # A registered OpenAI-compatible service (llm.custom_providers): the same
        # client as OpenAI, pointed at its own URL and key. The model id is the
        # tier string's; no vendor-specific request fields.
        from src.utils.usage_capture import capturing_openai_model  # noqa: PLC0415
        OpenAIModel = capturing_openai_model()
        _cp = _custom_providers.get(llm)
        base_url, api_key = _custom_providers.connection(llm)
        model_id = dashscope_model
        if not model_id:
            raise RuntimeError(f"{_cp['label']}: no model id - write the tier as \"{llm},<model id>\"")
        _cp_params: dict = {"max_tokens": max_tokens or 8192}
        if _cp.get("extra_body"):
            # Fields of its own (llm.custom_providers.<id>.extra_body), e.g. a
            # chat_template_kwargs switch a vLLM or llama.cpp server reads.
            _cp_params["extra_body"] = dict(_cp["extra_body"])
        model = OpenAIModel(
            client_args={"api_key": api_key, "base_url": base_url},
            model_id=model_id,
            params=_cp_params,
        )
        print(f"[agentY:{role}] Using {_cp['label']} (OpenAI-compatible, {base_url}) — {model_id}")
    else:
        model_id = anthropic_model or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        tokens = max_tokens or int(_cfg("ANTHROPIC_MAX_TOKENS", "anthropic", "max_tokens", default=4096))
        _an_params: dict = {
            "system": [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        }
        # Extended thinking (reasoning). Off by default — parallels the Ollama
        # `think` and DashScope `enable_thinking` toggles so the switch is
        # available for every provider. When on, Claude reasons before answering;
        # the budget must be < max_tokens, so bump max_tokens if it's too small.
        _an_think = want_think or _provider_think("ANTHROPIC_THINK", "anthropic", "think")
        if _an_think:
            budget = max(1024, min(4096, tokens - 1024))
            if tokens <= budget:
                tokens = budget + 1024
            _an_params["thinking"] = {"type": "enabled", "budget_tokens": budget}
        model = AnthropicModel(
            model_id=model_id,
            max_tokens=tokens,
            # Disable Strands' native count_tokens API for context-window
            # estimation. On the warm path it calls count_tokens() with only the
            # messages AFTER the last assistant turn (event_loop.py); that slice
            # starts with a tool_result whose tool_use is in the excluded message,
            # which Anthropic rejects with HTTP 400 ("each tool_result must have a
            # corresponding tool_use"). The error is caught and falls back to local
            # estimation anyway, so the native call only adds a failing round-trip
            # and log noise on every tool call. Local estimation has no effect on
            # cost accounting (which reads real accumulated_usage from responses).
            use_native_token_count=False,
            params=_an_params,
        )
        # The tools and the prompt outlive the user's pauses between turns
        # (5-60 minutes, measured), where the 5-minute entry has always expired.
        model._cache_ttl = str(_cfg("ANTHROPIC_CACHE_TTL", "anthropic", "cache_ttl", default="1h"))
        print(f"[agentY:{role}] Using Anthropic — {model_id} (thinking={_an_think})")
    return model, model_id


def _wrap_agent(*, role: str, llm: str, model, model_id: str, system_prompt: str,
                tools: list, plugins: list | None = None, **kwargs) -> Agent:
    """A Strands Agent around *model*, with every agent's hooks."""
    window_size = int(_cfg("AGENT_HISTORY_WINDOW", "history_window", default=40))
    # With compaction on, history is bounded by tokens and older turns are
    # SUMMARISED (src/utils/compaction.py). The message-count window used to cut
    # first — at 12 messages, with no summary — so it is widened into a backstop.
    try:
        from src.utils import compaction as _compaction
        if _compaction.settings()["enabled"]:
            window_size = max(window_size, 400)
    except Exception:  # noqa: BLE001
        _compaction = None
    agent_kwargs: dict = {
        "model": model,
        "system_prompt": system_prompt,
        "tools": tools,
        "conversation_manager": SlidingWindowConversationManager(window_size=window_size),
        "hooks": [TokenUsageHookProvider(role=role, is_ollama=(llm in _LOCAL_PROVIDERS))],
        # Disable Strands' default PrintingCallbackHandler.  Both entry points
        # consume agents via stream_async — Chainlit renders the yielded events
        # in the web UI, and the CLI (Pipeline.run) collects them into the
        # printed response — so the built-in console echo only duplicates that
        # output.  Per-tool token usage is still logged via the hook above, and
        # triage/planner/etc. output is still written to message_history.log.
        # A caller may re-enable it by passing callback_handler=... in kwargs.
        "callback_handler": None,
    }
    if plugins:
        agent_kwargs["plugins"] = plugins
    agent_kwargs.update(kwargs)
    # Every agent — not just the orchestrator — reports its tool calls to the
    # shared tool_activity buffer, so the chat panel shows ANY tool call the
    # pipeline makes (delegate specialists, the executor, subagents), matching
    # what the CLI prints. Append centrally, de-duped, so a factory that already
    # supplied one (the orchestrator) isn't double-hooked.
    _hooks = list(agent_kwargs.get("hooks") or [])
    if not any(isinstance(h, ToolActivityHookProvider) for h in _hooks):
        _hooks.append(ToolActivityHookProvider(role=role))
    # Every agent's tool results are read for media files made outside a ComfyUI
    # save node (an MCP render, a script's output), which are then put on the
    # canvas and in the viewer. One hook here, not a patch per tool.
    try:
        from src.utils.media_sink import MediaSinkHookProvider
        if not any(isinstance(h, MediaSinkHookProvider) for h in _hooks):
            _hooks.append(MediaSinkHookProvider())
    except Exception as _ms_exc:  # noqa: BLE001 - a missing piece must not stop an agent
        logging.getLogger("agentY.media_sink").warning("media sink hook not installed: %s", _ms_exc)
    # The code an agent writes (a script, a custom node, a composition, a fenced
    # block in the reply) goes to the viewer's "Agent code" panel: one hook on the
    # tool arguments here, one turn observer for the reply text.
    try:
        from src.utils import code_sink
        if not any(isinstance(h, code_sink.CodeSinkHookProvider) for h in _hooks):
            _hooks.append(code_sink.CodeSinkHookProvider())
        code_sink.install()
    except Exception as _cs_exc:  # noqa: BLE001 - a missing piece must not stop an agent
        logging.getLogger("agentY.code_sink").warning("code sink hook not installed: %s", _cs_exc)
    # Every agent gets the mid-turn guard: a specialist forty tool calls into one
    # delegation carries its results exactly like the orchestrator does.
    if _compaction is not None and not any(
            isinstance(h, _compaction.CompactionHookProvider) for h in _hooks):
        _hooks.append(_compaction.CompactionHookProvider(role=role))
    # Approval applies to EVERY agent, not just the one you are talking to. A
    # subagent or a delegate holds the same run_script the orchestrator does, and
    # a gate that only covered the visible agent would be a gate with a documented
    # way around it.
    if not any(isinstance(h, ToolPermissionHookProvider) for h in _hooks):
        _hooks.append(ToolPermissionHookProvider())
    # One card for a local model and for ComfyUI: before a local call, ComfyUI
    # lets go of what it still holds from its last render (ollama_unload.make_room).
    try:
        from src.utils.ollama_unload import MakeRoomHook
        if not any(isinstance(h, MakeRoomHook) for h in _hooks):
            _hooks.append(MakeRoomHook())
    except Exception:  # noqa: BLE001
        pass
    # Likewise every agent: any of them can reach for a tool it does not hold,
    # and "Unknown tool: X" on its own sends them improvising instead of picking
    # the neighbouring tool that would have worked.
    if not any(isinstance(h, UnknownToolHookProvider) for h in _hooks):
        _hooks.append(UnknownToolHookProvider())
    # And every agent: a model that makes the same call again and again - 136
    # times, in the turn this was written after - is stopped by what it did,
    # not by which model it is (src/utils/repeat_guard.py).
    try:
        from src.utils.repeat_guard import RepeatGuardHookProvider
        if not any(isinstance(h, RepeatGuardHookProvider) for h in _hooks):
            _hooks.append(RepeatGuardHookProvider())
    except Exception:  # noqa: BLE001
        pass
    # Agents that do the orchestrator's work INSIDE one of its tool calls. A message
    # the user sends while one of them runs is shown to it at its next step, so a
    # delegation does not have to finish the old version before anyone reads it.
    # Not the orchestrator (its own hook takes the message), and not the vision,
    # video or QA readers, which would swallow it into a description.
    if role in _SPECIALIST_INTERJECT_ROLES:
        from src.utils.interject_hook import SpecialistInterjectHook
        if not any(isinstance(h, SpecialistInterjectHook) for h in _hooks):
            _hooks.append(SpecialistInterjectHook(role))
    # Every agent, and LAST: after-tool callbacks run in reverse, so this masks
    # secrets in a tool result before any other hook or the history sees it.
    try:
        from src.utils.redact_hook import RedactSecretsHook
        if not any(isinstance(h, RedactSecretsHook) for h in _hooks):
            _hooks.append(RedactSecretsHook())
    except Exception as _rd_exc:  # noqa: BLE001
        logging.getLogger("agentY.redact").warning("secret redaction not installed: %s", _rd_exc)
    agent_kwargs["hooks"] = _hooks
    agent = Agent(**agent_kwargs)
    # Attach light-weight cost metadata so callers can compute run cost.
    try:
        agent._cost_meta = {
            "provider": llm,
            "model_id": model_id,
            "is_ollama": (llm in _LOCAL_PROVIDERS),   # a local model: no bill
        }
        agent._is_claude = (llm != "ollama")
    except Exception:
        pass
    return agent


# ---------------------------------------------------------------------------
# Public factory functions
# ---------------------------------------------------------------------------

def create_vision_agent(
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    **kwargs,
) -> Agent:
    """Create the Vision Agent – stateless, single-shot image analysis.

    Returns a fully configured Strands :class:`~strands.Agent` using the same
    Ollama vision model that the Executor uses for QA, but with no tools and
    a minimal history window so every call is independent.

    Configuration (in priority order):
    1. ``VISION_AGENT_MODEL`` env var
    2. ``llm.pipeline.vision_agent`` in settings.json (format: ``'provider,model'``)
    3. ``llm.pipeline.executor_vision_model`` – the shared vision model fallback
    4. Hard default: ``'gemma4:26b'``

    Tools: :data:`src.tools.VISION_AGENT_TOOLS` (empty – vision agent is
    stateless and performs no tool calls).

    Args:
        ollama_model:    Ollama model override.
        anthropic_model: Anthropic model override (if using Claude for vision).
        **kwargs:        Forwarded to the Strands Agent constructor.
    """
    # Read combined 'provider,model' from settings; VISION_AGENT_MODEL env var wins.
    _env_model = os.environ.get("VISION_AGENT_MODEL", "")
    _raw = str(role_model("vision_agent", default=""))
    if not _raw:
        _raw = str(role_model("executor_vision_model", default="ollama,gemma4:26b"))
        if "," not in _raw:
            _raw = f"ollama,{_raw}"
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = _settings_llm or "ollama"

    if resolved_llm == "ollama":
        resolved_ollama = (
            ollama_model
            or _env_model
            or _settings_model
            or str(role_model("executor_vision_model", default="gemma4:26b"))
        )
        resolved_anthropic = (
            anthropic_model
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
    else:  # claude
        resolved_anthropic = (
            anthropic_model
            or _env_model
            or _settings_model
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
        resolved_ollama = ollama_model or "gemma4:26b"

    system_prompt = _load_system_prompt("vision_agent")
    agent = _make_agent(
        role="vision_agent",
        llm=resolved_llm,
        dashscope_model=_settings_model,
        system_prompt=system_prompt,
        tools=VISION_AGENT_TOOLS,
        ollama_model=resolved_ollama,
        anthropic_model=resolved_anthropic,
        **kwargs,
    )
    # Stateless: keep only the immediate exchange (mirrors Planner behaviour).
    agent.conversation_manager = SlidingWindowConversationManager(window_size=2)
    return agent


def create_video_agent(
    dashscope_model: str | None = None,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    **kwargs,
) -> Agent:
    """Create the Video Agent — stateless, single-shot video understanding.

    Sampled video frames are handed to a vision-language model (default Qwen2.5-VL
    on Alibaba Model Studio / DashScope) via the ``analyze_video`` tool, which reads
    a frame sequence as a video. No tools, minimal history — every call is
    independent (mirrors the Vision Agent).

    Configuration (in priority order):
    1. ``VIDEO_AGENT_MODEL`` env var (``'provider,model'`` or bare model)
    2. ``llm.pipeline.video_agent`` in settings.json (``'provider,model'``)
    3. Hard default: ``'dashscope,qwen2.5-vl-72b-instruct'``

    Args:
        dashscope_model: DashScope/OpenAI-compatible model id override.
        ollama_model:    Ollama model override (if the setting selects ollama).
        anthropic_model: Anthropic model override (if the setting selects claude).
        **kwargs:        Forwarded to the Strands Agent constructor.
    """
    _env_model = os.environ.get("VIDEO_AGENT_MODEL", "")
    _raw = _env_model or str(role_model("video_agent", default="dashscope,qwen2.5-vl-72b-instruct"))
    if "," not in _raw:
        _raw = f"dashscope,{_raw}"
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = _settings_llm or "dashscope"

    if resolved_llm == "ollama":
        resolved_ollama = ollama_model or _settings_model or "qwen3-vl:30b"
    else:
        resolved_ollama = ollama_model or "qwen3-vl:30b"
    if resolved_llm == "claude":
        resolved_anthropic = anthropic_model or _settings_model or str(
            _cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
    else:
        resolved_anthropic = anthropic_model or str(
            _cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))

    system_prompt = _load_system_prompt("video_agent")
    agent = _make_agent(
        role="video_agent",
        llm=resolved_llm,
        # For dashscope / openai / gemini backends this becomes the model id.
        dashscope_model=dashscope_model or _settings_model,
        system_prompt=system_prompt,
        tools=VIDEO_AGENT_TOOLS,
        ollama_model=resolved_ollama,
        anthropic_model=resolved_anthropic,
        **kwargs,
    )
    # Stateless: keep only the immediate exchange.
    agent.conversation_manager = SlidingWindowConversationManager(window_size=2)
    return agent


def _media_parallelism(provider: str, env_var: str, setting: str, hosted_default: int) -> int:
    """How many concurrent calls a media agent's pool may run.

    One Strands agent serves one call at a time, so the vision/video tools keep a
    pool and this is its size. The number that matters is the backend: a hosted
    model is network-bound and overlaps happily, while a local Ollama shares one
    GPU and gains nothing from being asked for four at once.

    Explicit configuration (env var, then ``llm.pipeline.<setting>``) always wins;
    ``0`` or unset means decide from the provider.
    """
    explicit = _cfg(env_var, "pipeline", setting, default=0)
    try:
        explicit = int(explicit or 0)
    except (TypeError, ValueError):
        explicit = 0
    if explicit > 0:
        return explicit
    return 1 if provider == "ollama" else hosted_default


def vision_parallelism() -> int:
    """Pool size for ``analyze_image(mode='describe')``.

    Resolves the provider exactly as :func:`create_vision_agent` does, so the
    cap always describes the model that will actually run.
    """
    raw = os.environ.get("VISION_AGENT_MODEL", "") or str(role_model("vision_agent", default=""))
    if not raw:
        raw = str(role_model("executor_vision_model", default="ollama,gemma4:26b"))
        if "," not in raw:
            raw = f"ollama,{raw}"
    provider, _ = _parse_llm_setting(raw)
    return _media_parallelism(provider or "ollama", "VISION_MAX_PARALLEL",
                              "vision_max_parallel", hosted_default=4)


def video_parallelism() -> int:
    """Pool size for ``analyze_video``. Lower: each call carries many frames."""
    raw = (os.environ.get("VIDEO_AGENT_MODEL", "")
           or str(role_model("video_agent", default="dashscope,qwen2.5-vl-72b-instruct")))
    if "," not in raw:
        raw = f"dashscope,{raw}"
    provider, _ = _parse_llm_setting(raw)
    return _media_parallelism(provider or "dashscope", "VIDEO_MAX_PARALLEL",
                              "video_max_parallel", hosted_default=2)


def create_qa_agent(
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    **kwargs,
) -> Agent:
    """Create the QA agent — stateless, single-shot judging of a finished output.

    Reads one produced image (or a video's sampled frames) plus the user's QA
    briefing and returns a structured per-criterion verdict. Stateless and
    tool-less by design, exactly like the Vision Agent: every output is judged on
    its own evidence, so one harsh call can't sour the next, and there is no tool
    loop to wander off in while the user waits.

    This is the role where a **stronger** model earns its cost, which is why it has
    its own setting rather than sharing ``executor_vision_model``: it runs once per
    finished output, and a weak judge is worse than none — it waves through defects
    or fails clean work and triggers a pointless re-render.

    Multimodal is strongly preferred but no longer required: handed an image a
    text-only model raises, and ``qa.check_output`` then relays through the vision
    agent — the same route the orchestrator uses — and judges the description it
    gets back. That verdict is real but second-hand, so a model that can look at
    the output itself still gives a better answer.

    Configuration (in priority order):
    1. ``QA_AGENT_MODEL`` env var (``'provider,model'`` or a bare model name)
    2. ``llm.pipeline.qa_checker`` in settings
    3. ``llm.pipeline.executor_vision_model`` — the shared vision model fallback

    Args:
        ollama_model:    Ollama model override.
        anthropic_model: Anthropic model override.
        **kwargs:        Forwarded to the Strands Agent constructor.
    """
    _env_model = os.environ.get("QA_AGENT_MODEL", "")
    _raw = _env_model or str(role_model("qa_checker", default=""))
    if not _raw:
        _raw = str(role_model("executor_vision_model", default="claude,claude-haiku-4-5"))
    if "," not in _raw:
        _raw = f"claude,{_raw}"
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = _settings_llm or "claude"

    if resolved_llm == "ollama":
        resolved_ollama = ollama_model or _settings_model or "gemma4:26b"
        resolved_anthropic = anthropic_model or str(
            _cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
    else:
        resolved_ollama = ollama_model or "gemma4:26b"
        resolved_anthropic = anthropic_model or _settings_model or str(
            _cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))

    # The QA prompt file is sectioned (## system / ## question / …) because the
    # question templates are data for the caller, not part of the agent's role.
    from src.utils.qa import load_qa_prompts
    system_prompt = load_qa_prompts().get("system", "") or _load_system_prompt("qa_checker")
    agent = _make_agent(
        role="qa_checker",
        llm=resolved_llm,
        dashscope_model=_settings_model,
        system_prompt=system_prompt,
        tools=VISION_AGENT_TOOLS,  # none — judging is a single look, not an investigation
        ollama_model=resolved_ollama,
        anthropic_model=resolved_anthropic,
        **kwargs,
    )
    agent.conversation_manager = SlidingWindowConversationManager(window_size=2)
    return agent


def create_query_templates_agent(
    llm: str | None = None,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    **kwargs,
) -> Agent:
    """Create the Query Templates agent for experimental dual-agent pipeline.

    Defaults to Ollama (env: ``QUERYTEMPLATES_LLM``, then ``'ollama'``).
    Override the Ollama model with ``QUERYTEMPLATES_OLLAMA_MODEL`` or *ollama_model*.
    Override the Anthropic model with ``QUERYTEMPLATES_ANTHROPIC_MODEL`` or *anthropic_model*.

    Args:
        llm: ``'ollama'`` or ``'claude'``. Falls back to ``QUERYTEMPLATES_LLM`` env var.
        ollama_model: Ollama model override (e.g. ``'qwen3-coder:32b'``).
        anthropic_model: Anthropic model override (e.g. ``'claude-haiku-4-5'``).
        **kwargs: Forwarded to the Strands Agent constructor.
    """
    # Passing an Ollama model without an explicit LLM backend implies ollama.
    if ollama_model and llm is None:
        llm = "ollama"

    # Read combined 'provider,model' from settings (env var QUERYTEMPLATES_LLM still wins).
    _raw = str(role_model("query_templates", default="ollama", env_var="QUERYTEMPLATES_LLM"))
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = llm or _settings_llm or "ollama"

    # Model: CLI arg > provider-specific env var > model extracted from settings > hard default.
    if resolved_llm == "ollama":
        resolved_ollama = (
            ollama_model
            or os.environ.get("QUERYTEMPLATES_OLLAMA_MODEL")
            or _settings_model
            or "qwen3-coder:32b"
        )
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("QUERYTEMPLATES_ANTHROPIC_MODEL")
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
    else:  # claude
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("QUERYTEMPLATES_ANTHROPIC_MODEL")
            or _settings_model
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
        resolved_ollama = ollama_model or "qwen3-coder:32b"

    system_prompt = _load_system_prompt("query_templates")

    # Load only the assembly-family skills (not the orchestrator/story skills).
    QUERYTEMPLATES_skill_plugins: list = []
    _asm_sources = _skill_sources(_ASSEMBLY_SKILL_NAMES)
    if _asm_sources:
        skills_plugin = AgentSkills(skills=_asm_sources)
        QUERYTEMPLATES_skill_plugins.append(skills_plugin)
        loaded = [s.name for s in skills_plugin.get_available_skills()]
        if loaded:
            print(f"[agentY:researcher] Loaded skills: {', '.join(loaded)}")

    # Merge steering handlers with skill plugins.
    QUERYTEMPLATES_plugins = QUERYTEMPLATES_skill_plugins + get_QUERYTEMPLATES_steering_handlers()

    return _make_agent(
        role="query_templates",
        llm=resolved_llm,
        dashscope_model=_settings_model,
        system_prompt=system_prompt,
        tools=QUERYTEMPLATES_TOOLS,
        ollama_model=resolved_ollama,
        anthropic_model=resolved_anthropic,
        plugins=QUERYTEMPLATES_plugins or None,
        **kwargs,
    )


def create_planner_agent(
    llm: str | None = None,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    **kwargs,
) -> Agent:
    """Create the Planner agent — a stateless, tool-free multi-step decomposer.

    The Planner receives a complex multi-step user request and breaks it into
    a sequence of atomic generation tasks expressed as individual user requests.
    It outputs a JSON object ``{"steps": [{"request": "...", "description": "..."}]}``.

    Reads ``llm.pipeline.planner`` from settings.json (format: ``'provider,model'``).
    Env var ``PLANNER_LLM`` overrides the full setting; ``PLANNER_OLLAMA_MODEL``
    or ``PLANNER_ANTHROPIC_MODEL`` override just the model.

    Defaults to the same backend/model as the Detect User Intent agent.

    Args:
        llm: ``'ollama'`` or ``'claude'``. Falls back to ``PLANNER_LLM`` env var.
        ollama_model: Ollama model override (e.g. ``'qwen3:0.6b'``).
        anthropic_model: Anthropic model override (e.g. ``'claude-haiku-4-5'``).
        **kwargs: Forwarded to the Strands Agent constructor.
    """
    if ollama_model and llm is None:
        llm = "ollama"

    # Read combined 'provider,model' from settings (env var PLANNER_LLM still wins).
    _raw = str(role_model("planner", default="ollama", env_var="PLANNER_LLM"))
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = llm or _settings_llm or "ollama"

    if resolved_llm == "ollama":
        resolved_ollama = (
            ollama_model
            or os.environ.get("PLANNER_OLLAMA_MODEL")
            or _settings_model
            or str(role_model("llm_functions", default="qwen3.5:9b", env_var="LLM_FUNCTIONS_MODEL"))
        )
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("PLANNER_ANTHROPIC_MODEL")
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
    else:  # claude
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("PLANNER_ANTHROPIC_MODEL")
            or _settings_model
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
        resolved_ollama = (
            ollama_model
            or str(role_model("llm_functions", default="qwen3.5:9b", env_var="LLM_FUNCTIONS_MODEL"))
        )

    system_prompt = _load_system_prompt("planner")
    agent = _make_agent(
        role="planner",
        llm=resolved_llm,
        dashscope_model=_settings_model,
        system_prompt=system_prompt,
        tools=PLANNER_TOOLS,
        ollama_model=resolved_ollama,
        anthropic_model=resolved_anthropic,
        **kwargs,
    )
    # Planner is single-turn and stateless.
    agent.conversation_manager = SlidingWindowConversationManager(window_size=2)
    return agent


def create_info_agent(
    llm: str | None = None,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    **kwargs,
) -> Agent:
    """Create the Info agent — a lightweight agent that answers questions
    about available ComfyUI workflows, models, and capabilities.

    Reads ``llm.pipeline.info`` from settings.json (format: ``'provider,model'``),
    e.g. ``'ollama,qwen3.5:9b'`` or ``'claude,claude-haiku-4-5'``. Env var
    ``INFO_LLM`` overrides the combined setting; ``INFO_OLLAMA_MODEL`` or
    ``INFO_ANTHROPIC_MODEL`` override the provider-specific model.

    Args:
        llm: ``'ollama'`` or ``'claude'``. Falls back to ``INFO_LLM`` env/settings.
        ollama_model: Ollama model override (e.g. ``'qwen3.5:9b'``).
        anthropic_model: Anthropic model override (e.g. ``'claude-haiku-4-5'``).
        **kwargs: Forwarded to the Strands Agent constructor.
    """
    if ollama_model and llm is None:
        llm = "ollama"

    # Read combined 'provider,model' from settings (env var INFO_LLM still wins).
    _raw = role_model(
        "info", env_var="INFO_LLM",
        default=role_model("llm_functions", default="qwen3.5:9b",
                           env_var="LLM_FUNCTIONS_MODEL"),
    )
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = llm or _settings_llm or "ollama"

    system_prompt = _load_system_prompt("info")

    if resolved_llm == "ollama":
        resolved_ollama = (
            ollama_model
            or os.environ.get("INFO_OLLAMA_MODEL")
            or _settings_model
            or str(role_model("llm_functions", default="qwen3.5:9b", env_var="LLM_FUNCTIONS_MODEL"))
        )
        return _make_agent(
            role="info",
            llm="ollama",
            system_prompt=system_prompt,
            tools=INFO_TOOLS,
            ollama_model=resolved_ollama,
            **kwargs,
        )

    # Otherwise use Anthropic/Claude
    resolved_anthropic = (
        anthropic_model
        or os.environ.get("INFO_ANTHROPIC_MODEL")
        or _settings_model
        or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
    )
    return _make_agent(
        role="info",
        llm=resolved_llm,
        dashscope_model=_settings_model,
        system_prompt=system_prompt,
        tools=INFO_TOOLS,
        anthropic_model=resolved_anthropic,
        **kwargs,
    )


def create_SEARCHWEB_agent(
    llm: str | None = None,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    **kwargs,
) -> Agent:
    """Create the Reference Search Web agent — a focused web-reference gatherer.

    Given a request, it searches the web, downloads the best reference image(s),
    decides per reference whether it is best used as a direct image input or a
    textual description, and returns a JSON manifest. Shares the same web/image
    tools as the Info agent but with a focused prompt and structured output so the
    Storyboard director can reliably consume the result.

    Reads ``llm.pipeline.search_web`` from settings.json (format ``'provider,model'``);
    falls back to the Info-agent setting, then ``claude-haiku-4-5``. Env var
    ``SEARCHWEB_LLM`` overrides the combined setting; ``SEARCHWEB_OLLAMA_MODEL`` /
    ``SEARCHWEB_ANTHROPIC_MODEL`` override the provider-specific model.

    Args:
        llm: ``'claude'`` or ``'ollama'``. Falls back to ``SEARCHWEB_LLM`` env/settings.
        ollama_model: Ollama model override.
        anthropic_model: Anthropic model override.
        **kwargs: Forwarded to the Strands Agent constructor.
    """
    if ollama_model and llm is None:
        llm = "ollama"

    # Fall back to the Info-agent setting so no extra config is required.
    _info_default = str(role_model("info", default="claude,claude-haiku-4-5", env_var="INFO_LLM"))
    _raw = str(role_model("search_web", default=_info_default, env_var="SEARCHWEB_LLM"))
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = llm or _settings_llm or "claude"

    system_prompt = _load_system_prompt("search_web")

    if resolved_llm == "ollama":
        resolved_ollama = (
            ollama_model
            or os.environ.get("SEARCHWEB_OLLAMA_MODEL")
            or _settings_model
            or str(role_model("llm_functions", default="qwen3.5:9b", env_var="LLM_FUNCTIONS_MODEL"))
        )
        agent = _make_agent(
            role="search_web",
            llm="ollama",
            system_prompt=system_prompt,
            tools=SEARCHWEB_TOOLS,
            ollama_model=resolved_ollama,
            **kwargs,
        )
    else:
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("SEARCHWEB_ANTHROPIC_MODEL")
            or _settings_model
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
        agent = _make_agent(
            role="search_web",
            llm=resolved_llm,
            dashscope_model=_settings_model,
            system_prompt=system_prompt,
            tools=SEARCHWEB_TOOLS,
            anthropic_model=resolved_anthropic,
            **kwargs,
        )
    # Single-turn, stateless: each scouting request is independent.
    agent.conversation_manager = SlidingWindowConversationManager(window_size=6)
    return agent


def create_ASSEMBLEWORKFLOW_agent(
    llm: str | None = None,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    **kwargs,
) -> Agent:
    """Create the Assemble Workflow agent for experimental dual-agent pipeline.

    Defaults to Claude (env: ``ASSEMBLEWORKFLOW_LLM``, then ``'claude'``).
    Override the Anthropic model with ``ASSEMBLEWORKFLOW_ANTHROPIC_MODEL`` or *anthropic_model*.
    Override the Ollama model with ``ASSEMBLEWORKFLOW_OLLAMA_MODEL`` or *ollama_model*.

    Args:
        llm: ``'claude'`` or ``'ollama'``. Falls back to ``ASSEMBLEWORKFLOW_LLM`` env var.
        anthropic_model: Anthropic model override (e.g. ``'claude-sonnet-4-5'``).
        ollama_model: Ollama model override.
        **kwargs: Forwarded to the Strands Agent constructor.
    """
    # Passing an Ollama model without an explicit LLM backend implies ollama.
    if ollama_model and llm is None:
        llm = "ollama"
    # Reset the patch_workflow failure counter for each new brain session.
    reset_patch_workflow_guard()

    # Read combined 'provider,model' from settings (env var ASSEMBLEWORKFLOW_LLM still wins).
    _raw = str(role_model("assemble_workflow", default="claude", env_var="ASSEMBLEWORKFLOW_LLM"))
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = llm or _settings_llm or "claude"

    # Model: CLI arg > provider-specific env var > model extracted from settings > hard default.
    if resolved_llm == "claude":
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("ASSEMBLEWORKFLOW_ANTHROPIC_MODEL")
            or _settings_model
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
        resolved_ollama = ollama_model or "qwen3-vl:30b"
    else:  # ollama
        resolved_ollama = (
            ollama_model
            or os.environ.get("ASSEMBLEWORKFLOW_OLLAMA_MODEL")
            or _settings_model
            or "qwen3-vl:30b"
        )
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("ASSEMBLEWORKFLOW_ANTHROPIC_MODEL")
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
    system_prompt = _load_system_prompt("assemble_workflow")

    # Load only the assembly-family skills (not the orchestrator/story skills).
    skills_plugins: list = []
    _asm_sources = _skill_sources(_ASSEMBLY_SKILL_NAMES)
    if _asm_sources:
        skills_plugin = AgentSkills(skills=_asm_sources)
        skills_plugins.append(skills_plugin)
        loaded = [s.name for s in skills_plugin.get_available_skills()]
        if loaded:
            print(f"[agentY:brain] Loaded skills: {', '.join(loaded)}")

    # Merge skills plugins with steering handlers.
    ASSEMBLEWORKFLOW_plugins = skills_plugins + get_ASSEMBLEWORKFLOW_steering_handlers()

    # Merge the ComfyUI interrupt hook with any caller-supplied hooks so we
    # don't silently drop the TokenUsageHookProvider built by _make_agent.
    # We pass the combined list via kwargs; _make_agent's agent_kwargs.update()
    # will replace its default [TokenUsageHookProvider] with our explicit list.
    extra_hooks = kwargs.pop("hooks", [])
    ASSEMBLEWORKFLOW_hooks = [TokenUsageHookProvider(role="brain"), ComfyUIInterruptHook(), *extra_hooks]

    return _make_agent(
        role="brain",
        llm=resolved_llm,
        dashscope_model=_settings_model,
        system_prompt=system_prompt,
        tools=ASSEMBLEWORKFLOW_TOOLS,
        ollama_model=resolved_ollama,
        anthropic_model=resolved_anthropic,
        plugins=ASSEMBLEWORKFLOW_plugins or None,
        hooks=ASSEMBLEWORKFLOW_hooks,
        **kwargs,
    )


# Rename-compat aliases: pipeline.py, triage.py, and utils/agentY_server.py import
# the snake_case factory names; these three factories were left in the older
# ALLCAPS spelling. Alias so both spellings refer to the same function.
create_assemble_workflow_agent = create_ASSEMBLEWORKFLOW_agent
create_search_web_agent = create_SEARCHWEB_agent


def create_world_builder_agent(
    llm: str | None = None,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    extra_tools: list | None = None,
    **kwargs,
) -> Agent:
    """Create the World Builder — walkable 3D worlds from reference pictures.

    Drives Worlds in ComfyUI Image Viewer: builds a world from a picture, puts the
    picture's own objects (SAM3 + Hunyuan3D) and surfaces (Chord) into it,
    matches its look to the picture, and works through the notes the user pins
    while walking it. Its tools are in ``src/tools/worlds.py``.

    Reads ``pipeline.world_builder`` (``'provider,model'``); inherits the
    research/assembly tier. ``WORLDBUILDER_LLM`` overrides.

    ``extra_tools`` are tools bound elsewhere — the pipeline passes its
    ``request_workflow`` (the workflow researcher, for jobs no world tool does).
    """
    from agenty_core.tools.worlds import WORLD_TOOLS, set_image_analyzer
    from strands import tool
    from src.tools import analyze_image

    if ollama_model and llm is None:
        llm = "ollama"
    _raw = str(role_model("world_builder", default="claude,claude-sonnet-5", env_var="WORLDBUILDER_LLM"))
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = llm or _settings_llm or "claude"
    system_prompt = _load_system_prompt("world_builder")
    set_image_analyzer(analyze_image)
    tools = [*(tool(fn) for fn in WORLD_TOOLS), analyze_image, *(extra_tools or [])]
    if resolved_llm == "ollama":
        agent = _make_agent(
            role="world_builder",
            llm="ollama",
            system_prompt=system_prompt,
            tools=tools,
            ollama_model=ollama_model or _settings_model
            or str(role_model("llm_functions", default="qwen3.5:9b", env_var="LLM_FUNCTIONS_MODEL")),
            **kwargs,
        )
    else:
        agent = _make_agent(
            role="world_builder",
            llm=resolved_llm,
            dashscope_model=_settings_model,
            system_prompt=system_prompt,
            tools=tools,
            anthropic_model=anthropic_model or _settings_model
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-sonnet-5")),
            **kwargs,
        )
    # Each call is one job; what persists is the world itself (its versions,
    # history notes and feedback live in the world store, not in this agent).
    agent.conversation_manager = SlidingWindowConversationManager(window_size=40)
    # A world takes minutes inside one orchestrator tool call; what the World
    # Builder says between its steps goes to the chat panel as it says it.
    agent.hooks.add_hook(NarrationHookProvider(prefix="🌍 "))
    return agent


def create_learnings_agent(
    llm: str | None = None,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    **kwargs,
) -> Agent:
    """Create the Learnings agent — a stateless pattern-analyser.

    The Learnings agent receives a Assemble Workflow session transcript and extracts
    concise actionable learnings from repeated failure→fix patterns.
    It is typically invoked asynchronously after tasks where the Assemble Workflow used
    more than 5 tool calls.

    Reads ``llm.pipeline.learnings`` from settings.json (format: ``'provider,model'``).
    Env var ``LEARNINGS_LLM`` overrides the full setting.
    Defaults to ``'ollama,qwen3.5:9b'``.

    Args:
        llm: ``'ollama'`` or ``'claude'``. Falls back to ``LEARNINGS_LLM`` env var.
        ollama_model: Ollama model override.
        anthropic_model: Anthropic model override.
        **kwargs: Forwarded to the Strands Agent constructor.
    """
    if ollama_model and llm is None:
        llm = "ollama"

    _raw = str(role_model("learnings", default="ollama,qwen3.5:9b", env_var="LEARNINGS_LLM"))
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = llm or _settings_llm or "ollama"

    if resolved_llm == "ollama":
        resolved_ollama = (
            ollama_model
            or os.environ.get("LEARNINGS_OLLAMA_MODEL")
            or _settings_model
            or "qwen3.5:9b"
        )
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("LEARNINGS_ANTHROPIC_MODEL")
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
    else:  # claude
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("LEARNINGS_ANTHROPIC_MODEL")
            or _settings_model
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
        resolved_ollama = ollama_model or "qwen3.5:9b"

    system_prompt = _load_system_prompt("learnings")
    agent = _make_agent(
        role="learnings",
        llm=resolved_llm,
        dashscope_model=_settings_model,
        system_prompt=system_prompt,
        tools=LEARNINGS_TOOLS,
        ollama_model=resolved_ollama,
        anthropic_model=resolved_anthropic,
        **kwargs,
    )
    # Learnings agent is single-turn and stateless.
    agent.conversation_manager = SlidingWindowConversationManager(window_size=2)
    return agent


def create_fix_workflow_assembly_agent(
    llm: str | None = None,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    **kwargs,
) -> Agent:
    """Create the Fix Workflow Assembly agent — the consolidated workflow-repair
    specialist.

    Invoked on demand (never on the happy path) for two triggers:
      * assembly-time: ``apply_brainbriefing`` returned ``status:error`` with
        concrete ``problems``;
      * execution-time: ComfyUI failed to run the workflow (bad node/model).
    It diagnoses the failing node, patches the graph with a minimal change, and
    re-validates. It does not select templates or write prompts.

    Reads ``llm.pipeline.fix_workflow_assembly`` from settings.json
    (``'provider,model'``); falls back to the assemble_workflow (Brain) setting.
    Env var ``FIXWORKFLOWASSEMBLY_LLM`` overrides the full setting.
    """
    if ollama_model and llm is None:
        llm = "ollama"

    _ASSEMBLEWORKFLOW_default = str(role_model("assemble_workflow", default="claude,claude-haiku-4-5", env_var="ASSEMBLEWORKFLOW_LLM"))
    _raw = str(role_model("fix_workflow_assembly", default=_ASSEMBLEWORKFLOW_default, env_var="FIXWORKFLOWASSEMBLY_LLM"))
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = llm or _settings_llm or "claude"

    if resolved_llm == "claude":
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("FIXWORKFLOWASSEMBLY_ANTHROPIC_MODEL")
            or _settings_model
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
        resolved_ollama = ollama_model or "qwen3-coder:32b"
    else:  # ollama
        resolved_ollama = (
            ollama_model
            or os.environ.get("FIXWORKFLOWASSEMBLY_OLLAMA_MODEL")
            or _settings_model
            or "qwen3-coder:32b"
        )
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("FIXWORKFLOWASSEMBLY_ANTHROPIC_MODEL")
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )

    system_prompt = _load_system_prompt("fix_workflow_assembly")

    fx_plugins: list = []
    _asm_sources = _skill_sources(_ASSEMBLY_SKILL_NAMES)
    if _asm_sources:
        fx_plugins.append(AgentSkills(skills=_asm_sources))

    agent = _make_agent(
        role="fix_workflow_assembly",
        llm=resolved_llm,
        dashscope_model=_settings_model,
        system_prompt=system_prompt,
        tools=FIX_WORKFLOW_ASSEMBLY_TOOLS,
        ollama_model=resolved_ollama,
        anthropic_model=resolved_anthropic,
        plugins=fx_plugins or None,
        **kwargs,
    )
    # Short-lived repair turns — a small window keeps context lean.
    agent.conversation_manager = SlidingWindowConversationManager(window_size=4)
    return agent


def create_generate_new_workflow_agent(
    llm: str | None = None,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    **kwargs,
) -> Agent:
    """Create the Generate New Workflow agent — builds a ComfyUI workflow from
    scratch when no template fits (``template.name == "build_new"``).

    Rare, on-demand: the researcher prefers templates, so this fires only when
    nothing matches. It follows the ``assemble-new-workflow`` skill — fetch the
    recipe, load the closest member template as a scaffold, and conform it to the
    recipe (nodes, wiring, boundary ports). It does not select a template for a
    normal request and does not submit for execution.

    Reads ``llm.pipeline.generate_new_workflow`` from settings.json; falls back to
    the assemble_workflow (Brain) setting. Env var ``GENERATENEWWORKFLOW_LLM``
    overrides the full setting.
    """
    if ollama_model and llm is None:
        llm = "ollama"

    _ASSEMBLEWORKFLOW_default = str(role_model("assemble_workflow", default="claude,claude-haiku-4-5", env_var="ASSEMBLEWORKFLOW_LLM"))
    _raw = str(role_model("generate_new_workflow", default=_ASSEMBLEWORKFLOW_default, env_var="GENERATENEWWORKFLOW_LLM"))
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = llm or _settings_llm or "claude"

    if resolved_llm == "claude":
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("GENERATENEWWORKFLOW_ANTHROPIC_MODEL")
            or _settings_model
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
        resolved_ollama = ollama_model or "qwen3-coder:32b"
    else:  # ollama
        resolved_ollama = (
            ollama_model
            or os.environ.get("GENERATENEWWORKFLOW_OLLAMA_MODEL")
            or _settings_model
            or "qwen3-coder:32b"
        )
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("GENERATENEWWORKFLOW_ANTHROPIC_MODEL")
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )

    system_prompt = _load_system_prompt("generate_new_workflow")

    gn_plugins: list = []
    _asm_sources = _skill_sources(_ASSEMBLY_SKILL_NAMES)
    if _asm_sources:
        gn_plugins.append(AgentSkills(skills=_asm_sources))

    agent = _make_agent(
        role="generate_new_workflow",
        llm=resolved_llm,
        dashscope_model=_settings_model,
        system_prompt=system_prompt,
        tools=GENERATE_NEW_WORKFLOW_TOOLS,
        ollama_model=resolved_ollama,
        anthropic_model=resolved_anthropic,
        plugins=gn_plugins or None,
        **kwargs,
    )
    return agent


def create_coder_agent(
    skill: str | None = None,
    llm: str | None = None,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    **kwargs,
) -> Agent:
    """Create the general **coder** agent.

    A focused code-authoring agent: given a self-contained coding task it reads the
    relevant source/docs and writes or edits complete, importable code, then returns
    a concise summary. The general contract (read before you write, honest TODO
    stubs, never invent an API) lives in ``system_prompt.coder``; the domain
    knowledge for a *particular* task is supplied as a **skill** whose ``SKILL.md``
    body is baked into the prompt as the agent's procedure. For example
    ``create_coder_agent(skill="custom-node-from-github")`` turns a cloned model repo
    (staged by the ``create_custom_node`` tool) into a ComfyUI custom-node pack.

    Writing correct code is a demanding generation task, so this role reads
    ``llm.pipeline.coder`` from settings.json and, when unset, falls back to the
    **assemble_workflow** (builder) setting — guaranteed to resolve on any working
    install. Point ``pipeline.coder`` at a strong coding model (a Qwen/Kimi coder or a
    Claude Sonnet/Opus). Env var ``CODER_LLM`` overrides the full setting;
    ``CODER_OLLAMA_MODEL`` / ``CODER_ANTHROPIC_MODEL`` override the model.

    Args:
        skill: Optional skill name whose SKILL.md body is baked into the prompt as
            the agent's procedure (e.g. ``"custom-node-from-github"``).
        llm: ``'claude'`` | ``'ollama'`` | a DashScope provider. Falls back to settings.
        ollama_model: Ollama model override.
        anthropic_model: Anthropic model override.
        **kwargs: Forwarded to the Strands Agent constructor.
    """
    if ollama_model and llm is None:
        llm = "ollama"

    # Resolve the coding model: coder → builder (assemble_workflow) default, which is
    # always configured on a working install. Point pipeline.coder at a strong model.
    _builder_default = str(role_model("assemble_workflow", default="claude,claude-haiku-4-5", env_var="ASSEMBLEWORKFLOW_LLM"))
    _raw = str(role_model("coder", default=_builder_default, env_var="CODER_LLM"))
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = llm or _settings_llm or "claude"

    if resolved_llm == "ollama":
        resolved_ollama = (
            ollama_model
            or os.environ.get("CODER_OLLAMA_MODEL")
            or _settings_model
            or "qwen3-coder:30b"
        )
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("CODER_ANTHROPIC_MODEL")
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
    else:  # claude / dashscope
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("CODER_ANTHROPIC_MODEL")
            or _settings_model
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
        resolved_ollama = ollama_model or "qwen3-coder:30b"

    system_prompt = _load_system_prompt("coder")
    skill_body = _load_subagent_skill(skill) if skill else ""
    if skill_body:
        system_prompt = (system_prompt.rstrip()
                         + "\n\n## Your procedure — follow this exactly\n\n"
                         + skill_body)
    agent = _make_agent(
        role="coder",
        llm=resolved_llm,
        dashscope_model=_settings_model,
        system_prompt=system_prompt,
        tools=CODER_TOOLS,
        ollama_model=resolved_ollama,
        anthropic_model=resolved_anthropic,
        **kwargs,
    )
    return agent


# ---------------------------------------------------------------------------
# Orchestrator — the free-agent entry point (replaces triage + rigid routing)
# ---------------------------------------------------------------------------

def create_orchestrator_agent(
    llm: str | None = None,
    ollama_model: str | None = None,
    anthropic_model: str | None = None,
    extra_tools: list | None = None,
    **kwargs,
) -> Agent:
    """Create the Orchestrator agent — a single, free agent that owns the turn.

    Instead of a triage classifier fanning requests out to fixed handlers, the
    orchestrator holds the full toolset directly, can delegate to the specialist
    agents (passed in as ``extra_tools`` by the pipeline), can spawn ad-hoc
    subagents, and can author skills at runtime. It decides for itself how to
    fulfil the user's intent.

    Reads ``llm.pipeline.orchestrator`` from settings.json (format
    ``'provider,model'``); defaults to ``claude,claude-haiku-4-5``. Env var
    ``ORCHESTRATOR_LLM`` overrides the combined setting;
    ``ORCHESTRATOR_OLLAMA_MODEL`` / ``ORCHESTRATOR_ANTHROPIC_MODEL`` override the
    provider-specific model.

    Args:
        llm: ``'claude'`` | ``'ollama'`` | a DashScope provider. Falls back to settings.
        ollama_model: Ollama model override.
        anthropic_model: Anthropic model override.
        extra_tools: Extra @tool callables to append (the pipeline's delegation tools).
        **kwargs: Forwarded to the Strands Agent constructor.

    The built agent carries ``agent._agentskills_plugin`` so the pipeline can wire
    ``create_skill`` to re-scan the live plugin.
    """
    if ollama_model and llm is None:
        llm = "ollama"
    # The orchestrator assembles workflows too, so reset the per-session guard.
    reset_patch_workflow_guard()

    _raw = str(role_model("orchestrator", default="claude,claude-haiku-4-5", env_var="ORCHESTRATOR_LLM"))
    _settings_llm, _settings_model = _parse_llm_setting(_raw)
    resolved_llm = llm or _settings_llm or "claude"

    if resolved_llm == "ollama":
        resolved_ollama = (
            ollama_model
            or os.environ.get("ORCHESTRATOR_OLLAMA_MODEL")
            or _settings_model
            or "qwen3-vl:30b"
        )
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("ORCHESTRATOR_ANTHROPIC_MODEL")
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
    else:  # claude / dashscope
        resolved_anthropic = (
            anthropic_model
            or os.environ.get("ORCHESTRATOR_ANTHROPIC_MODEL")
            or _settings_model
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5"))
        )
        resolved_ollama = ollama_model or "qwen3-vl:30b"

    system_prompt = _load_system_prompt("orchestrator")

    # Load ONLY the orchestrator-owned skills (router/writing/self-extension) + the
    # runtime-authored scratch skills — never the assembly skills, which the router
    # must delegate. Missing dirs are safely skipped by the loader. Keep a reference
    # to the plugin (and stash the exact sources) so a live create_skill re-scan
    # preserves this scoping instead of re-widening to the whole skills/ dir.
    _orch_sources = _orchestrator_skill_sources()
    skills_plugin = AgentSkills(skills=_orch_sources)
    skills_plugin._agenty_sources = _orch_sources  # noqa: SLF001 — read back by _rescan_skills
    loaded = [s.name for s in skills_plugin.get_available_skills()]
    if loaded:
        print(f"[agentY:orchestrator] Loaded skills: {', '.join(loaded)}")

    tools = list(ORCHESTRATOR_TOOLS) + list(extra_tools or [])

    # Tools from configured MCP servers (config/mcp.json). Fully contained: any
    # failure (unreachable/unauthorized server, missing deps) is swallowed so the
    # orchestrator always builds. OAuth servers with no stored token are skipped
    # here (no browser at startup) — authorize once via agentY Settings.
    # With mcp_tools_on_demand (the default) the servers are connected but their
    # tools stay out of the list until a conversation loads one: they are most of
    # what every model call would otherwise send (src/tools/mcp_on_demand.py).
    mcp_hooks = []
    try:
        from src.tools.mcp_tools import load_mcp_tools as _load_mcp_tools
        _mcp_tools = _load_mcp_tools()
        from src.tools import mcp_on_demand as _on_demand
        if _on_demand.enabled():
            tools.append(_on_demand.use_mcp_server)
            mcp_hooks.append(_on_demand.MCPOnDemandHook())
            system_prompt += _on_demand.catalogue()
            if _mcp_tools:
                print(f"[agentY:orchestrator] {len(_mcp_tools)} MCP tool(s) load on demand.")
        elif _mcp_tools:
            tools += _mcp_tools
            print(f"[agentY:orchestrator] Loaded {len(_mcp_tools)} MCP tool(s).")
    except Exception as _mcp_exc:  # noqa: BLE001
        print(f"[agentY:orchestrator] MCP tools skipped: {_mcp_exc}")

    # Rarely used tools wait in packs until a conversation loads one
    # (src/tools/tool_packs.py); tool_packs_on_demand = false keeps them all in.
    _held_packs: dict = {}
    try:
        from src.tools import tool_packs as _packs
        if _packs.enabled():
            tools, _held_packs = _packs.split(tools)
            if _held_packs:
                tools.append(_packs.load_tools)
                mcp_hooks.append(_packs.ToolPacksHook())
                system_prompt += _packs.catalogue(_held_packs)
                print(f"[agentY:orchestrator] {sum(len(v) for v in _held_packs.values())} "
                      f"tool(s) in {len(_held_packs)} pack(s) load on demand.")
    except Exception as _pack_exc:  # noqa: BLE001 — every tool stays in the list
        _held_packs = {}
        print(f"[agentY:orchestrator] tool packs skipped: {_pack_exc}")

    extra_hooks = kwargs.pop("hooks", [])
    # InterjectHookProvider is the orchestrator's only, deliberately: it is the
    # agent that owns the turn, and a specialist running inside one of its tool
    # calls has no way to hand a course correction back mid-flight anyway.
    from src.utils.interject_hook import InterjectHookProvider
    orch_hooks = [TokenUsageHookProvider(role="orchestrator"), ToolActivityHookProvider(role="orchestrator"),
                  MagnificWatchHookProvider(), ComfyUIInterruptHook(), InterjectHookProvider(),
                  *_routing_hooks(),
                  *mcp_hooks, *extra_hooks]
    # The common changes to a graph go through change_graph first (splice_first).
    try:
        from src.utils.splice_first import SpliceFirstHook
        orch_hooks.append(SpliceFirstHook())
    except Exception:  # noqa: BLE001
        pass
    # Templates before models: a turn's first model/template lookup waits for
    # prepare_workflow (src/utils/template_first.py).
    try:
        from src.utils.template_first import TemplateFirstHook
        orch_hooks.append(TemplateFirstHook())
    except Exception:  # noqa: BLE001
        pass
    # With output checks switched off, no analyze_image on its own fresh renders
    # unless the user asked (src/utils/self_check_guard.py).
    try:
        from src.utils.self_check_guard import SelfCheckGuardHookProvider
        orch_hooks.append(SelfCheckGuardHookProvider())
    except Exception:  # noqa: BLE001
        pass

    agent = _make_agent(
        role="orchestrator",
        llm=resolved_llm,
        dashscope_model=_settings_model,
        system_prompt=system_prompt,
        tools=tools,
        ollama_model=resolved_ollama,
        anthropic_model=resolved_anthropic,
        plugins=[skills_plugin],
        hooks=orch_hooks,
        **kwargs,
    )
    agent._agentskills_plugin = skills_plugin
    agent._tool_packs = _held_packs
    return agent


def _routing_hooks() -> list:
    """The rule check that suggests a better model (src/utils/model_routing.py), and the
    check that holds a run once when the pass it makes already exists (src/utils/reuse_check.py)."""
    hooks: list = []
    try:
        from src.utils.model_routing import ModelRoutingHook
        if ModelRoutingHook is not None:
            hooks.append(ModelRoutingHook())
    except Exception:  # noqa: BLE001
        pass
    try:
        from src.utils.reuse_check import ReuseCheckHook
        if ReuseCheckHook is not None:
            hooks.append(ReuseCheckHook())
    except Exception:  # noqa: BLE001
        pass
    return hooks


def build_lead_model(system_prompt: str):
    """The model a lead conversation's orchestrator runs on: the Lead tier (blank
    = the orchestrator's model) with the lead's reasoning setting.

    A model, not an agent: the pipeline puts it under its orchestrator for a lead's
    turns (Pipeline.use_lead_model), so the conversation, tools and skills are the
    orchestrator's own. Returns ``(model, provider, model_id)``.
    """
    raw = str(role_model("lead", default="claude,claude-haiku-4-5"))
    provider, model_name = _parse_llm_setting(raw)
    provider = (provider or "claude").strip().lower()
    model, model_id = _build_model(
        role="lead", llm=provider, system_prompt=system_prompt,
        ollama_model=model_name or None,
        anthropic_model=(model_name or None) if provider not in ("ollama",) else None,
        dashscope_model=model_name or None)
    return model, provider, model_id


# Meta-tool identities to exclude from a subagent's toolset (keeps subagents
# depth-1: they cannot spawn further subagents or author skills).
def _subagent_full_tools() -> list:
    from src.tools import (  # local import avoids import-time cycles
        ORCHESTRATOR_TOOLS as _OT,
        create_skill as _cs,
        list_skills as _ls,
        remove_skill as _rs,
        spawn_subagent as _sp,
        create_custom_node as _cn,
        list_generated_nodes as _lgn,
        list_models as _lm, switch_model as _sm,
        start_shot as _ss, message_shot as _ms, shot_status as _sst,
        stop_shot as _sts, set_sequence_notes as _ssn, close_shot as _cls,
    )
    _meta = {id(_cs), id(_ls), id(_rs), id(_sp), id(_cn), id(_lgn), id(_lm), id(_sm),
             id(_ss), id(_ms), id(_sst), id(_sts), id(_ssn), id(_cls)}
    return [t for t in _OT if id(t) not in _meta]


def _load_subagent_skill(name: str) -> str:
    """Return a skill's body (frontmatter stripped) to bake into a subagent's
    system prompt as its main procedure. Looks in the curated skills/ dir first,
    then the runtime _scratch dir. Returns '' if not found."""
    for base in (_SKILLS_DIR, _ORCH_SKILLS_DIR, _SCRATCH_SKILLS_DIR):
        try:
            p = base / name / "SKILL.md"
            if p.is_file():
                txt = p.read_text(encoding="utf-8")
                if txt.startswith("---"):
                    parts = txt.split("---", 2)
                    if len(parts) == 3:
                        txt = parts[2]
                return txt.strip()
        except Exception:  # noqa: BLE001
            continue
    return ""


def build_subagent(toolset: str = "full", model: str | None = None,
                   tools: list[str] | None = None, skill: str | None = None) -> Agent:
    """Build a fresh, single-use subagent with a curated toolset.

    Used by the ``spawn_subagent`` tool. Subagents are depth-1: the ``full``
    toolset excludes the self-extension meta-tools so a subagent cannot spawn
    further subagents.

    Args:
        toolset: research|assembly|info|web|vision|full (ignored when
            ``tools`` is given).
        model: Optional ``'provider,model'`` override.
        tools: Optional explicit list of tool NAMES — builds a lean, single-purpose
            agent with ONLY those tools (fewer tool defs = less context + better
            tool-selection for small models). Takes priority over ``toolset``.
        skill: Optional skill name whose body is baked into the subagent's system
            prompt as its procedure (its "main skill").

    Returns:
        A ready-to-invoke Strands Agent.
    """
    ts = (toolset or "full").strip().lower()
    prov: str | None = None
    mdl: str | None = None
    if model:
        _p, _, _m = model.partition(",")
        prov = (_p.strip().lower() or None)
        mdl = (_m.strip() or None)

    def _mk(anthropic=None, ollama=None):
        return {
            "llm": prov,
            "anthropic_model": anthropic or (mdl if prov in (None, "claude") else None),
            "ollama_model": ollama or (mdl if prov == "ollama" else None),
        }

    # Explicit minimal toolset (highest priority): a lean, single-purpose agent
    # with ONLY the named tools, optionally with a skill baked in as its procedure.
    if tools:
        avail = {getattr(t, "tool_name", getattr(t, "__name__", "")): t
                 for t in _subagent_full_tools()}
        chosen = [avail[n] for n in tools if n in avail]
        if not chosen:
            raise ValueError(f"none of the requested subagent tools exist: {tools}")
        resolved_llm = prov or str(role_model("orchestrator", default="claude", env_var="ORCHESTRATOR_LLM")).partition(",")[0].strip() or "claude"
        sp = (
            "You are a focused subagent handed a single, self-contained task by an "
            "orchestrator. Use ONLY the tools you were given to complete it, then "
            "return a concise result. For ComfyUI generation, assemble and validate "
            "the workflow and call signal_workflow_ready(workflow_path) as your final "
            "step — never submit_prompt. Do not ask clarifying questions; make "
            "reasonable assumptions."
        )
        skill_body = _load_subagent_skill(skill) if skill else ""
        if skill_body:
            sp += "\n\n## Your procedure — follow this exactly\n\n" + skill_body
        return _make_agent(
            role="subagent",
            llm=resolved_llm,
            dashscope_model=mdl or "",
            system_prompt=sp,
            tools=chosen,
            ollama_model=(mdl if resolved_llm == "ollama" else None) or "qwen3-vl:30b",
            anthropic_model=(mdl if resolved_llm not in ("ollama",) else None)
            or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5")),
            hooks=[TokenUsageHookProvider(role="subagent"), ComfyUIInterruptHook()],
        )

    if ts == "research":
        return create_query_templates_agent(**_mk())
    if ts == "assembly":
        return create_assemble_workflow_agent(**_mk())
    if ts == "info":
        return create_info_agent(**_mk())
    if ts == "web":
        return create_search_web_agent(**_mk())
    if ts == "vision":
        return create_vision_agent(anthropic_model=mdl if prov in (None, "claude") else None,
                                   ollama_model=mdl if prov == "ollama" else None)

    # "full": a general agent with the whole non-meta toolset.
    resolved_llm = prov or str(role_model("orchestrator", default="claude", env_var="ORCHESTRATOR_LLM")).partition(",")[0].strip() or "claude"
    system_prompt = (
        "You are a focused subagent working on a single, self-contained task handed "
        "to you by an orchestrator. Use your tools to complete it, then return a "
        "concise result. For ComfyUI generation, assemble and validate the workflow "
        "and call signal_workflow_ready(workflow_path) as your final step — never "
        "submit_prompt. Do not ask clarifying questions; make reasonable assumptions."
    )
    return _make_agent(
        role="subagent",
        llm=resolved_llm,
        dashscope_model=mdl or "",
        system_prompt=system_prompt,
        tools=_subagent_full_tools(),
        ollama_model=(mdl if resolved_llm == "ollama" else None) or "qwen3-vl:30b",
        anthropic_model=(mdl if resolved_llm not in ("ollama",) else None)
        or str(_cfg("ANTHROPIC_MODEL", "anthropic", "model", default="claude-haiku-4-5")),
        hooks=[TokenUsageHookProvider(role="subagent"), ComfyUIInterruptHook()],
    )

