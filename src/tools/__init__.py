"""
ComfyUI tools for the Strands agent.

Exports tool lists for the Query Templates, Assemble Workflow, Info, Detect User Intent, Planner,
Learnings, ErrorChecker, and VisionAgent agents.
"""

from src.tools.comfyui import (  # noqa: F401
    # Execution control
    interrupt_execution,
    free_memory,
    # Queue
    queue,
    # History
    get_history,
    get_prompt_status_by_id,
    clear_history,
    # Diagnostics
    get_logs,
    get_system_stats,
    get_comfyui_dirs,
    get_agent_output_dirs,
    # Prompt submission
    submit_prompt,
    # Batch: create iteration copies of a validated workflow
    duplicate_workflow,
    # Node inspection
    get_node_schema,
    get_workflow_node_info,
    search_nodes,
    # Custom-node install + auto-heal (find the pack that provides a missing node)
    find_custom_node_for,
    install_custom_node,
    # Workflow templates
    get_workflow_catalog,
    get_workflow_template,
    # Workflow recipes (task -> model -> node clusters knowledge base)
    list_workflow_recipes,
    get_workflow_recipe,
    # Workflow modification
    save_workflow,
    open_workflow_in_canvas,
    patch_workflow,
    add_workflow_node,
    remove_workflow_node,
    update_workflow,
    replace_node,
    apply_brainbriefing,
    # Workflow validation
    validate_workflow,
    # Public helpers
    reset_patch_workflow_guard,
    # Session cache management
    clear_tool_caches,
)
from src.tools.image_handling import (  # noqa: F401
    upload_image,
    upload_image_multiple,
    view_image,
    get_image_resolution,
    analyze_image,
    download_image,
    upload_file_to_url,
)
from src.tools.video_handling import (  # noqa: F401
    analyze_video,
    set_video_agent,
    # agenty_core owns the implementation (agentY-mcp offers the same tool);
    # this is the thin agentY wrapper that adds dry-run stand-in handling.
    split_video_into_shots,
)
# Mark up an image (circle / box / arrow a subject) without regenerating it.
from src.tools.annotate import annotate_image, set_output_sink  # noqa: F401
from src.tools.file_dependencies import file_dependencies  # noqa: F401
from src.tools.comfyui import check_model  # noqa: F401
from src.tools.huggingface import (  # noqa: F401
    search_huggingface_models,
    get_model_info,
    find_hf_file,
    download_hf_model,
    wait_for_download,
)
from src.tools.file_tools import read_text_file, write_text_file  # noqa: F401
from src.tools.iterate import iterate  # noqa: F401
from src.tools.model_switching import list_models, switch_model  # noqa: F401
# NOTE: the deterministic-assembly tool (agenty_core.tools.assembly_deterministic)
# is intentionally NOT re-exported here. The free-agent orchestrator assembles via
# apply_brainbriefing + LLM-supervised patch/validate; the old headless
# _try_deterministic_brain fast-path that used it was removed (it silently
# mis-assembled some templates).
from src.tools.shell import run_script  # noqa: F401
from src.tools.memory_tools import memory_read, memory_write  # noqa: F401
# agentY-local: it reads THIS host's config/mcp.json and live MCP clients, so it
# stays here rather than in the shared core layer.
from src.tools.mcp_tools import list_mcp_servers  # noqa: F401
from src.tools.mcp_install import add_mcp_server  # noqa: F401
from src.tools.mcp_setup_tools import (  # noqa: F401
    install_mcp_preset, setup_mcp_preset, list_mcp_presets, draft_mcp_recipe, install_mcp_bundle,
)
from src.tools.project_memory import (project_memory_forget,  # noqa: F401
                                      project_memory_read, project_memory_write)
from src.tools.web_search import web_search, web_search_images  # noqa: F401
# agentY-only pipeline handoff (not part of the shared agenty_core layer)
from src.tools.workflow_handoff import signal_workflow_ready  # noqa: F401
from src.tools.bake import bake_hooks_to_canvas  # noqa: F401
from src.tools.conversation_pipeline import conversation_as_pipeline  # noqa: F401
# Orchestrator meta-tools: live skill authoring + ad-hoc subagents (agentY-only)
from src.tools.orchestration import (  # noqa: F401
    create_skill,
    list_skills,
    remove_skill,
    spawn_subagent,
    # coder (custom-node-from-github skill): build a ComfyUI custom node from a repo
    create_custom_node,
    list_generated_nodes,
)
# A lead conversation starting and steering shot conversations (src/utils/shots.py)
from src.tools.shots import (  # noqa: F401
    start_shot,
    message_shot,
    shot_status,
    stop_shot,
    close_shot,
    set_sequence_notes,
)
# Headless batch jobs — shared with agentY-mcp via agenty_core
from src.tools.batch import (  # noqa: F401
    start_batch_job,
    get_batch_status,
    stop_batch_job,
    list_batch_jobs,
)
from strands_tools import file_read  # noqa: F401
from strands_tools import calculator  # noqa: F401
from strands_tools import stop  # noqa: F401

# ---------------------------------------------------------------------------
# Strands tool wrapping for the shared agenty_core tools.
#
# The shared tools in agenty_core are framework-agnostic plain functions (their
# ``@tool`` decorator is a no-op).  Strands needs each agent-callable tool to be
# a DecoratedFunctionTool, so we wrap the shared ones here.  agentY-local tools
# (image_handling, memory_tools, iterate, agent_control, signal_workflow_ready)
# are already ``@tool``-decorated in their own modules and are left untouched.
# ---------------------------------------------------------------------------
from strands import tool as _strands_tool

# Finding models on Hugging Face, on this machine and in workflow files — what
# agents used to piece together with run_script (agenty_core.tools.model_research).
from agenty_core.tools.model_research import (  # noqa: F401,E402
    hf_search, hf_repo, hf_file, find_local_models, inspect_workflow_file,
)
# Looking around — node source, folders, workflow files, media, frames, web pages
# (agenty_core.tools.workspace_tools): the rest of what run_script was used for.
from agenty_core.tools.workspace_tools import (  # noqa: F401,E402
    get_node_source, list_files, find_workflows, media_info, video_frames, read_web_page,
)

# Find other photos of the same thing from one picture (agenty_core.tools.reverse_search); drives the
# system Chrome through Playwright, an optional dependency.
from agenty_core.tools.reverse_search import reverse_image_search  # noqa: F401,E402

# Image / video generation on the user's own DashScope key, not Comfy credits
# (agenty_core.tools.dashscope_generate).
from agenty_core.tools.dashscope_generate import dashscope_generate, dashscope_fetch  # noqa: F401,E402
# Load files into the ComfyUI Image Viewer on request (agenty_core.tools.show_in_viewer);
# the default tab follows Settings > media_nodes.viewer_tab.
from agenty_core.tools.show_in_viewer import show_in_viewer, set_default_tab_provider as _set_viewer_tab  # noqa: F401,E402
# What the user picked in a history panel (the ComfyUI Image Viewer's strip, ComfyUI's assets
# sidebar), read live mid-turn (agenty_core.tools.history_selection).
from agenty_core.tools.history_selection import get_history_selection  # noqa: F401,E402
# What the ComfyUI Image Viewer shows (tab, item, frame, range) and the marks the user drew on it
# (agenty_core.tools.viewer_state).
from agenty_core.tools.viewer_state import get_viewer_state, get_viewer_annotations  # noqa: F401,E402
# Recreate generated shots with a few changes, everything else as it was (agenty_core.tools.regenerate):
# the parameters a file was made with, and the new versions swapped into the viewer's cut as takes.
# regenerate_from_source itself is the pipeline's closure of the same name (src/tools/recreate_host.py),
# which runs each shot through run_workflow_now.
from agenty_core.tools.regenerate import recreatable_params, regenerate_from_source, swap_in_takes  # noqa: F401,E402
# Read and change the cut open in the viewer's Edit panel (agenty_core.tools.edit_cut): a voice-over or a clip
# at a time on a track, trims, moves, removals - saved by the viewer, taken in by the open panel.
from agenty_core.tools.edit_cut import edit_cut  # noqa: F401,E402
# Read and change a picture in layers in the viewer's Paint tab (agenty_core.tools.edit_image): layers from
# files, adjustment layers, masks, selections, text - saved by the viewer, taken in by the open tab.
from agenty_core.tools.edit_image import edit_image  # noqa: F401,E402
# Build, read and render comps of the viewer's Comp space (agenty_core.tools.comp): nodes, wires, keys, Write
# nodes rendered here or sent to the Deadline farm - saved by the viewer, taken in by the open tab.
from agenty_core.tools.comp import edit_comp, render_comp  # noqa: F401,E402
# Fly a camera through a 3D scene in the viewer and render the move (agenty_core.tools.previz_shot).
from agenty_core.tools.previz_shot import render_camera_move  # noqa: F401,E402
# Rig and animate a character in the viewer's 3D scene (agenty_core.tools.animate_character): controls,
# UniRig auto-rig, Kimodo motion from text and in-betweens, feet clean-up, FBX / Alembic export.
from agenty_core.tools.animate_character import animate_character  # noqa: F401,E402
# The rest of the viewer's 3D scene (agenty_core.tools.animate_scene): the Clip Sequencer, cameras, turntables,
# renders / playblasts of the scene on screen, keys, layers, IK/FK, set-driven keys, USD; a turntable per clip.
from agenty_core.tools.animate_scene import animate_scene, render_turntables  # noqa: F401,E402
# Track a plate's camera in the viewer's matchmove (agenty_core.tools.matchmove): lens, masks, tracks, solve, build.
from agenty_core.tools.matchmove import matchmove  # noqa: F401,E402
# Editable motion graphics: a scene file (data) checked, previewed and rendered with Remotion.
from agenty_core.tools.motion_graphics import mg_scene_validate, mg_scene_preview_frame, mg_render  # noqa: F401,E402
# A 3D scene from a picture or a prompt with World Labs Atlas (agenty_core.tools.worldlabs_atlas).
from agenty_core.tools.worldlabs_atlas import (  # noqa: F401,E402
    atlas_create_world, atlas_expand_world, atlas_rebuild_world_mesh, atlas_splat_to_mesh, atlas_fetch, atlas_list,
)
# Render one new view of an Atlas world at a camera, optionally upscaled; open a world in the viewer.
from agenty_core.tools.atlas_render import atlas_render_view, atlas_open_in_viewer  # noqa: F401,E402
# Masked edits / depth-guided pictures with World Labs Atlas Chisel.
from agenty_core.tools.atlas_chisel import atlas_chisel, atlas_chisel_world  # noqa: F401,E402
# A camera MOVE through an Atlas world with Atlas-painted keyframes (paid; dry_run prices it).
from agenty_core.tools.atlas_camera_move import atlas_render_camera_move  # noqa: F401,E402
# Capture an Atlas world all round; train a Gaussian splat from posed views locally (Brush).
from agenty_core.tools.atlas_capture import atlas_capture_around  # noqa: F401,E402
from agenty_core.tools.splat_train import train_splat, splat_training_status  # noqa: F401,E402
# A splat built by World Labs from an Atlas world's posed views (posedImages2Splats; paid, consistency-checked).
from agenty_core.tools.atlas_splat import atlas_views_to_splat  # noqa: F401,E402
# World Labs Marble: a ready splat world from pictures (no training), SPZ / PLY export.
from agenty_core.tools.worldlabs_marble import marble_create_world, marble_export  # noqa: F401,E402
# SpAItial Echo: a second world generator (one picture, a panorama or a prompt -> a splat world; paid).
from agenty_core.tools.spaitial_echo import echo_create_world, echo_export  # noqa: F401,E402
# Rebuild a model in Blender / Maya / Houdini from ONE script file, and check its proportions against a
# photo by projecting key points through the scene camera (agenty_core.tools.dcc).
from agenty_core.tools.dcc import dcc_build, dcc_silhouette_check  # noqa: F401,E402
from agenty_core.tools.app_installs import find_app_installs  # noqa: F401,E402
# Measure a reference photo with MoGe (fov, camera height, metric points) via the local ComfyUI.
from agenty_core.tools.reference_measure import measure_reference  # noqa: F401,E402
# LoRA training: prepare a dataset, the user's review gate, train locally (ai-toolkit / musubi-tuner) or hosted (fal),
# follow and stop it (agenty_core.tools.lora_training). The host lends it the Vision agent as captioner and
# watches the detached trainer for notifications (src/tools/lora_host.py).
from agenty_core.tools.lora_training import (  # noqa: F401,E402
    lora_dataset_prepare, lora_dataset_set_captions, lora_dataset_review, train_lora, lora_training_status,
    lora_training_stop,
)
# Pipeline actions for a ComfyUI session launched through Ayon (agenty_core.tools.ayon; docs/dev/ayon.md). The host
# lends it the canvas the panel posted and the panel's graph edits (src/tools/ayon_host.py).
from agenty_core.tools.ayon import ayon_context, ayon_load, ayon_mark_publish, ayon_publish, ayon_open_tool  # noqa: F401,E402
from src.tools import ayon_host as _ayon_host  # noqa: E402
_ayon_host.install()
# Send ComfyUI workflows to the on-prem Deadline render farm and follow them (agenty_core.tools.deadline_farm).
from agenty_core.tools.deadline_farm import submit_to_deadline, deadline_job_status, deadline_farm_info  # noqa: F401,E402
# Build and run one partner (API) node directly from its schema (agenty_core.tools.partner_run).
# The orchestrator's own copy is the pipeline closure of the same name (it runs the graph
# through run_workflow_now); this one serves every agent that holds the plain core tool.
from agenty_core.tools.partner_run import partner_run  # noqa: F401,E402
# Where open-weight models run (local | hybrid | cloud) and the per-turn override (agenty_core.tools.execution_mode).
from agenty_core.tools.execution_mode import set_execution_mode_for_turn, get_execution_mode  # noqa: F401,E402
from agenty_core.utils import execution_mode as _execution_mode  # noqa: E402


def _execution_settings() -> dict:
    from src.utils.settings import load_settings
    return load_settings().get("execution") or {}


_execution_mode.set_settings_provider(_execution_settings)
# The paid Atlas camera move is experimental and off by default ([atlas] camera_move_enabled): the tool is
# kept out of the agent's tool list below unless it is switched on.
from agenty_core.tools import atlas_camera_move as _atlas_camera_move  # noqa: E402


def _atlas_move_setting() -> bool:
    from src.utils.settings import atlas_camera_move_enabled
    return atlas_camera_move_enabled()


_atlas_camera_move.set_enabled_provider(_atlas_move_setting)
# Price a workflow's paid (partner) nodes in Comfy credits before it runs (agenty_core.tools.comfyui).
from agenty_core.tools.comfyui import estimate_workflow_cost  # noqa: F401,E402
# N independent variants of one workflow duplicated, patched and queued together
# (agenty_core.tools.variants); the orchestrator uses the pipeline closure of the same name.
from agenty_core.tools.variants import run_variants  # noqa: F401,E402
try:
    from src.utils.viewer_group import tab_name as _viewer_tab_name
    _set_viewer_tab(_viewer_tab_name)
except Exception:  # noqa: BLE001
    pass

_SHARED_CORE_TOOLS = [
    # comfyui
    "interrupt_execution", "free_memory", "get_history",
    "get_prompt_status_by_id", "clear_history", "get_logs", "get_system_stats",
    "get_comfyui_dirs", "get_agent_output_dirs", "submit_prompt", "duplicate_workflow", "get_node_schema",
    "get_workflow_node_info", "search_nodes", "find_custom_node_for", "install_custom_node",
    "get_workflow_catalog",
    "get_workflow_template", "list_workflow_recipes", "get_workflow_recipe",
    "save_workflow", "open_workflow_in_canvas", "patch_workflow", "add_workflow_node",
    "remove_workflow_node", "update_workflow", "replace_node", "apply_brainbriefing",
    "validate_workflow", "check_model",
    # huggingface
    "search_huggingface_models", "get_model_info", "find_hf_file", "download_hf_model",
    "wait_for_download",
    # model research
    "hf_search", "hf_repo", "hf_file", "find_local_models", "inspect_workflow_file",
    # looking around
    "get_node_source", "list_files", "find_workflows", "media_info", "video_frames",
    "read_web_page",
    # image i/o — moved to the shared layer, so they arrive here as the plain
    # callables every other core tool does and need the same wrapping. They used
    # to be agentY-local @tool functions; missing them here hands Strands a bare
    # function where it expects a DecoratedFunctionTool.
    "download_image", "upload_file_to_url",
    # generation on the user's own DashScope key
    "dashscope_generate", "dashscope_fetch",
    # show files in the ComfyUI Image Viewer, open an edit in its Edit panel
    "show_in_viewer",
    # what the user picked in a history panel, read live
    "get_history_selection",
    # what the ComfyUI Image Viewer shows, and the user's annotations on it (as a mask too)
    "get_viewer_state", "get_viewer_annotations",
    # recreate shots with changes (regenerate_from_source: the pipeline's closure runs it)
    "recreatable_params", "regenerate_from_source", "swap_in_takes",
    # read and change the cut open in the viewer's Edit panel
    "edit_cut",
    # read and change a picture in layers in the viewer's Paint tab
    "edit_image",
    # build, read and render comps of the viewer's Comp space (Write nodes here or on the farm)
    "edit_comp", "render_comp",
    # animate a camera through a 3D scene in the viewer and render the move
    "render_camera_move",
    # rig and animate a character in the viewer's 3D scene (AI motion, in-betweens, export)
    "animate_character",
    # the rest of the 3D scene: clips, cameras, turntables, renders, keys, layers; a turntable of each clip
    "animate_scene", "render_turntables",
    # track a plate's camera in the viewer's matchmove (lens, masks, tracks, solve, into the 3D space)
    "matchmove",
    # editable motion graphics: write a *.mgscene.json scene, check it, look at stills, render it with Remotion
    "mg_scene_validate", "mg_scene_preview_frame", "mg_render",
    # a 3D scene from a picture / prompt with World Labs Atlas
    "atlas_create_world", "atlas_expand_world", "atlas_rebuild_world_mesh", "atlas_splat_to_mesh",
    "atlas_fetch", "atlas_list", "atlas_render_view", "atlas_open_in_viewer", "atlas_render_camera_move", "atlas_chisel", "atlas_chisel_world",
    # all-round Atlas capture, and a Gaussian splat trained from it (local, Brush)
    "atlas_capture_around", "train_splat", "splat_training_status",
    # a splat built by World Labs from the posed views (posedImages2Splats)
    "atlas_views_to_splat",
    # World Labs Marble: splat worlds from pictures, SPZ / PLY export
    "marble_create_world", "marble_export",
    # SpAItial Echo: splat worlds from one picture / a panorama / a prompt, mesh export
    "echo_create_world", "echo_export",
    # modelling from a reference photo in Blender / Maya / Houdini: one build script, a numeric silhouette check
    "dcc_build", "dcc_silhouette_check", "measure_reference",
    # which creative apps are installed here, and which version is the newest
    "find_app_installs",
    # the studio's Ayon pipeline: session context, load a published product, mark an output for publish, open the Publisher
    "ayon_context", "ayon_load", "ayon_mark_publish", "ayon_publish", "ayon_open_tool",
    # LoRA training: dataset, the user's review gate, local / hosted trainers, status, stop
    "lora_dataset_prepare", "lora_dataset_set_captions", "lora_dataset_review", "train_lora", "lora_training_status",
    "lora_training_stop",
    # the Deadline render farm: submit a workflow as a job, follow it, look at the pools
    "submit_to_deadline", "deadline_job_status", "deadline_farm_info",
    # one partner (API) node built from its schema and run directly
    "partner_run", "run_variants", "estimate_workflow_cost",
    # execution modes: where open-weight models run, and "run this in the cloud" / "keep it local" for one turn
    "set_execution_mode_for_turn", "get_execution_mode",
    # per-project memory — moved to the shared layer (a Claude Desktop session on
    # the same ComfyUI now reads and writes the same facts the panel does), so it
    # arrives as a plain callable and needs wrapping like every other core tool.
    "project_memory_read", "project_memory_write", "project_memory_forget",
    # file / shell / web
    "read_text_file", "write_text_file", "run_script", "web_search", "web_search_images",
    "reverse_image_search",
    # batch
    "start_batch_job", "get_batch_status", "stop_batch_job", "list_batch_jobs",
]
for _n in _SHARED_CORE_TOOLS:
    globals()[_n] = _strands_tool(globals()[_n])
# agentY's own: ComfyUI's queue plus the workflows signalled this turn, which
# reach ComfyUI only when it ends (workflow_handoff.queue).
from src.tools.workflow_handoff import queue, withdraw_workflow  # noqa: E402,F401
del _n
from src.tools import lora_host as _lora_host  # noqa: E402
_lora_host.install()

# ---------------------------------------------------------------------------
# Info-agent tools – read-only; answers questions about capabilities/models/workflows.
# ---------------------------------------------------------------------------
INFO_TOOLS: list = [
    memory_read,
    get_workflow_catalog,
    get_workflow_template,
    check_model,
    find_local_models,
    hf_search,
    hf_repo,
    hf_file,
    inspect_workflow_file,
    get_node_source,
    find_workflows,
    list_files,
    media_info,
    read_web_page,
    get_node_schema,
    search_nodes,
    # "What can this system do?" includes the MCP servers the user has set up, and
    # whether each one's tools are actually loaded right now.
    list_mcp_servers,
    read_text_file,
    file_read,
    stop,
    analyze_image,
    get_image_resolution,
    # Web search
    web_search,
    web_search_images,
    reverse_image_search,   # other photos of the same thing, from one picture
    download_image,   # fetch a found reference image to disk
]

# ---------------------------------------------------------------------------
# Search Web-agent tools – web reference search + staging. Shares the same web/image
# tools as the Info agent; a focused subagent that finds references and returns a
# structured JSON manifest.
# ---------------------------------------------------------------------------
SEARCH_WEB_TOOLS: list = [
    web_search,
    web_search_images,
    reverse_image_search,   # other photos / angles of the same thing from one picture
    download_image,      # stage a found image into ComfyUI's input dir
    analyze_image,       # verify a candidate matches the need
    get_image_resolution,
    stop,
]

# ---------------------------------------------------------------------------
# Query Templates tools – template lookup, model resolution, prompting.
#
# The researcher is deliberately scoped to template retrieval + prompt writing.
# Option B (thin decision contract): the Researcher only picks a template and
# writes the prompt. The deterministic scaffold (build_briefing_scaffold) owns
# EVERY mechanical field — node bindings, paths, model checks, resolution — so
# the researcher needs none of those tools. Trimming the set is what actually
# caps the call count: a tool that isn't here cannot be called.
#   - get_workflow_catalog: browse templates to pick one (its only discovery need)
#   - stop: clean termination
# Deliberately excluded: get_workflow_template, get_comfyui_dirs, check_model,
# get_image_resolution, read_text_file, run_script, iterate, memory_*, web_search*,
# all HF tools — the scaffold or orchestrator handles each of these downstream,
# and the model writes prompts from its own knowledge. A tool absent here cannot
# be called, which is what actually caps the researcher's call count.
# ---------------------------------------------------------------------------
QUERY_TEMPLATES_TOOLS: list = [
    get_workflow_catalog,
    stop,
]

# ---------------------------------------------------------------------------
# Planner tools – stateless multi-step decomposer; no tools needed.
# ---------------------------------------------------------------------------
PLANNER_TOOLS: list = []

# ---------------------------------------------------------------------------
# Vision Agent tools – stateless, single-shot vision analyser.
# Makes direct Ollama API calls; no Strands tools required.
# ---------------------------------------------------------------------------
VISION_AGENT_TOOLS: list = []

# ---------------------------------------------------------------------------
# Video Agent tools – stateless, single-shot video understanding (frames in).
# ---------------------------------------------------------------------------
VIDEO_AGENT_TOOLS: list = []

# ---------------------------------------------------------------------------
# Learnings tools – stateless pattern-analyser; no tools needed.
# ---------------------------------------------------------------------------
LEARNINGS_TOOLS: list = []

# ---------------------------------------------------------------------------
# coder tools – general code-authoring toolset for the `coder` agent (e.g. the
# custom-node-from-github skill: read a cloned model repo, write a custom-node pack).
# Code-authoring only: file I/O, repo inspection (run_script), a web-search
# fallback for thin docs, and memory. It does NOT get execution/assembly tools —
# it writes code, it doesn't run a workflow.
# ---------------------------------------------------------------------------
CODER_TOOLS: list = [
    read_text_file,
    write_text_file,
    file_read,
    run_script,        # inspect the cloned repo (list files, grep for entry points)
    get_agent_output_dirs,
    web_search,        # fallback when the repo's own docs are thin
    memory_read,
    memory_write,
    stop,
]

ASSEMBLE_WORKFLOW_TOOLS: list = [
    # Node inspection (schema lookup only – no model checking)
    get_node_schema,
    get_workflow_node_info,
    # Server directories (resolve authoritative output path)
    get_comfyui_dirs,
    get_agent_output_dirs,  # canonical agent image/video/scripts folders
    # Upload input images
    upload_image,
    upload_image_multiple,
    get_image_resolution,
    # Workflow assembly, modification & validation
    get_workflow_template,
    # Recipe knowledge base (task -> model -> node clusters) for build_new
    list_workflow_recipes,
    get_workflow_recipe,
    apply_brainbriefing,
    update_workflow,
    replace_node,
    save_workflow,
    search_nodes,
    check_model,
    # Handoff to executor (replaces submit_prompt)
    signal_workflow_ready,
    # Load the assembled workflow into the ComfyUI canvas for the user to inspect
    open_workflow_in_canvas,
    # Batch: duplicate workflow for each iteration
    duplicate_workflow,
    # Headless batch jobs over a folder of inputs (detached worker)
    start_batch_job,
    get_batch_status,
    stop_batch_job,
    list_batch_jobs,
    # Script execution (for skills, e.g. image-downsize)
    run_script,
    # Iteration utility
    iterate,
    # File operations (strands built-in + project)
    file_read,
    read_text_file,
    write_text_file,
    # Long-term memory (local FAISS + nomic-embed-text)
    memory_read,
    memory_write,
    stop,
]

# ---------------------------------------------------------------------------
# fix_workflow_assembly tools – the CONSOLIDATED workflow-repair specialist.
# Fires on two triggers, with the same toolset:
#   * assembly-time: apply_brainbriefing returned status:error with `problems`
#   * execution-time: ComfyUI failed to run the workflow (node/model error)
# It diagnoses the failing node, patches the graph, and re-validates. It does NOT
# select templates or write prompts (that is prepare_workflow's job) and does NOT
# submit for execution (the pipeline re-runs it). It does NOT install nodes or
# download models: it reports what is missing and the orchestrator asks the user.
# ---------------------------------------------------------------------------
FIX_WORKFLOW_ASSEMBLY_TOOLS: list = [
    # Diagnose
    get_node_schema,
    get_workflow_node_info,
    search_nodes,
    # Repair
    update_workflow,
    replace_node,
    save_workflow,
    validate_workflow,
    # Missing node types: find the pack and REPORT it. Installing is the
    # orchestrator's, after the user said yes (the template-first rule): the
    # promo run of 2026-11-15 had this specialist search Hugging Face and
    # download files nobody asked for, inside a repair nobody could see.
    find_custom_node_for,
    # How a node works, and how other graphs used it
    get_node_source,
    find_workflows,
    inspect_workflow_file,
    # Missing model files: look locally, find where one is on Hugging Face and
    # report it (name, repo, size). No search sweeps and no downloads here.
    check_model,
    find_local_models,
    get_model_info,
    find_hf_file,
    hf_file,
    # Server dirs (resolve paths when patching)
    get_comfyui_dirs,
    stop,
]

# ---------------------------------------------------------------------------
# generate_new_workflow tools – build a ComfyUI workflow from scratch when no
# template fits (template.name == "build_new"). Follows the assemble-new-workflow
# skill: fetch the recipe, load the closest member template as a scaffold, and
# conform it to the recipe (nodes, wiring, boundary ports). Does NOT select a
# template for a normal request (that's prepare_workflow) and does NOT submit.
# ---------------------------------------------------------------------------
GENERATE_NEW_WORKFLOW_TOOLS: list = [
    # Recipe knowledge base (task -> model -> node clusters)
    get_workflow_recipe,
    list_workflow_recipes,
    # Scaffold from a recipe member template
    get_workflow_template,
    # Node inspection
    get_node_schema,
    get_workflow_node_info,
    search_nodes,
    # Build / modify
    add_workflow_node,
    remove_workflow_node,
    update_workflow,
    replace_node,
    save_workflow,
    validate_workflow,
    # How a node works, and how other graphs used it
    get_node_source,
    find_workflows,
    inspect_workflow_file,
    # Models
    check_model,
    find_local_models,
    search_huggingface_models,
    get_model_info,
    find_hf_file,
    hf_file,
    download_hf_model,
    wait_for_download,
    # Server dirs
    get_comfyui_dirs,
    get_agent_output_dirs,
    stop,
]

# ---------------------------------------------------------------------------
# Orchestrator tools – the union of every real capability the specialists have
# (execution, node inspection, template/recipe lookup, assembly, image handling,
# HuggingFace, web search, files, memory, batch, iteration) PLUS the meta-tools
# that let the orchestrator extend itself (author skills, spawn subagents).
#
# Delegation tools (run_research / run_info / …) are bound to the live Pipeline
# instance and appended at pipeline-build time (see Pipeline._build_delegation_tools),
# NOT here — they need the running specialist agents.
# ---------------------------------------------------------------------------
ORCHESTRATOR_TOOLS: list = [
    # Execution / queue / history / diagnostics
    interrupt_execution,
    free_memory,
    queue,
    get_history,
    get_prompt_status_by_id,
    clear_history,
    get_logs,
    get_system_stats,
    get_comfyui_dirs,
    get_agent_output_dirs,
    submit_prompt,
    estimate_workflow_cost,
    # The MCP servers' own tools arrive unlabelled and only when their server
    # connected; this is how the orchestrator can tell a capability that is missing
    # from one that is merely switched off or waiting to be authorized.
    list_mcp_servers,
    # "Install the X MCP": asks the user, tests, saves, connects.
    add_mcp_server,
    # "Install the X MCP" for a catalog preset (or an approved drafted recipe): the Settings Install
    # button's code path - config entry, the preset's setup recipe, connection test, tools in your list.
    install_mcp_preset,
    setup_mcp_preset,
    list_mcp_presets,
    draft_mcp_recipe,
    install_mcp_bundle,
    find_app_installs,
    # "Install this node pack": clone a pack into custom_nodes and pip its
    # requirements into ComfyUI's Python (asks the user first; ComfyUI needs a
    # restart). Taken off the orchestrator in the assembly refactor, which left a
    # user asking for a pack with no route but run_script - which is refused
    # custom_nodes on purpose. Held in the `nodes` pack (src/tools/tool_packs.py),
    # pinned on a turn that asks for an install.
    find_custom_node_for,
    install_custom_node,
    # Models: is it installed, where is it on HuggingFace, download it into the
    # folder ComfyUI loads that kind from. On the orchestrator and not only on the
    # repair specialists, because "download the missing models" is something users
    # ask for directly — and without these it improvised downloads in run_script.
    check_model,
    find_hf_file,
    download_hf_model,
    wait_for_download,
    # Model research: one call each for what run_script used to do in dozens —
    # repos with the file you want, a repo's files and access, one file's size /
    # access / mirrors / destination, what is installed, what a workflow loads.
    hf_search,
    hf_repo,
    hf_file,
    find_local_models,
    inspect_workflow_file,
    # Looking around: what run_script was mostly used for, one call each.
    get_node_source,
    list_files,
    find_workflows,
    media_info,
    video_frames,
    read_web_page,
    # Workflow SET-UP is delegated to prepare_workflow (research + deterministic
    # assembly). Workflow REPAIR (assembly + execution errors) and BUILD-FROM-
    # SCRATCH are the fix_workflow_assembly / generate_new_workflow specialists,
    # invoked inside prepare_workflow / the pipeline. So the orchestrator no longer
    # carries template-load, node-inspection or apply/patch/validate tools — that
    # whole surface moved off its critical path. (Node install came back, above:
    # users ask for it directly.)
    # It keeps only:
    #   duplicate_workflow + update_workflow — for the batch-handoff skill
    #     (duplicate the assembled base per iteration and swap the input); these
    #     move to a deterministic pipeline loop in a later phase.
    duplicate_workflow,
    update_workflow,
    # ...and for adding a stage the request asked for that the template lacks
    # (FreeU, a LoRA, a second pass): a template covers the core job, and
    # "no template has FreeU" was ending turns with nothing built. The schema
    # is how the added node gets wired right.
    get_node_schema,
    open_workflow_in_canvas,
    # Handoff to the executor (prepare_workflow → signal, never submit directly)
    signal_workflow_ready,
    # ...and taking a signal back before the turn ends and it is submitted
    withdraw_workflow,
    # Bake a chain of standin workflows into canvas subgraphs (a hook's `bake` switch)
    bake_hooks_to_canvas,
    # A conversation that worked, as steps to rebuild it as a hook pipeline
    conversation_as_pipeline,
    # Image handling (the orchestrator owns input prep: stage + analyze)
    upload_image,
    upload_image_multiple,  # stage several inputs in one call
    view_image,
    get_image_resolution,
    analyze_image,
    analyze_video,       # understand a video input (samples frames -> Video Agent)
    split_video_into_shots,  # find the cuts in a video, write one file per shot
    annotate_image,      # circle/box/arrow things in an image (overlay, not a re-render)
    file_dependencies,   # what a file was made from / what was made from it (passes to reuse, stale)
    download_image,
    upload_file_to_url,  # PUT a local file to a presigned URL (MCP upload flows)
    dashscope_generate,  # image/video on the user's own DashScope key (not Comfy credits)
    dashscope_fetch,     # collect one that timed out
    show_in_viewer,      # "show me clip 3 in the viewer" / "open the edit"
    get_history_selection,  # "use the selected ones": what is picked in a history panel right now
    get_viewer_state,    # "this frame", "the range I marked": what the viewer shows right now
    get_viewer_annotations,  # the marks the user drew in the viewer (words + coords, or a mask PNG)
    recreatable_params,  # recreate shots: what a generated file was made with (its stored graph, compactly)
    swap_in_takes,       # ... the new versions into the viewer's cut as takes (regenerate_from_source: pipeline)
    edit_cut,            # read / change the cut in the viewer's Edit panel: a VO at 8 s on A2, trims, removals
    edit_image,          # read / change a picture in layers in the viewer's Paint tab: a result back as a masked layer
    edit_comp,           # read / build a comp (*.comp.json) of the viewer's Comp space: nodes, wires, keys, Write nodes
    render_comp,         # ... render its Write nodes here, or send them to the Deadline farm
    render_camera_move,  # fly a camera through a 3D scene in the viewer, render the move (control video)
    animate_character,   # rig / auto-rig / AI motion and in-betweens / clean feet / FBX-Alembic export of a character
    animate_scene,       # the 3D scene: clips, cameras, turntables, renders / playblasts, keys, layers, IK/FK, USD
    render_turntables,   # a turntable of each animation clip, one film per clip
    matchmove,           # the matchmove: a plate's camera tracked and solved, built into the 3D space
    mg_scene_validate,   # motion graphics: check a *.mgscene.json scene
    mg_scene_preview_frame,  # ... look at stills / a contact sheet of it
    mg_render,           # ... render it to a video with the generic Remotion renderer
    atlas_create_world,  # World Labs Atlas: picture / prompt -> posed depth mesh (GLB)
    atlas_expand_world,  # Atlas invents more views at new cameras and grows the mesh
    atlas_rebuild_world_mesh,
    atlas_splat_to_mesh,
    atlas_fetch,         # collect an Atlas job that timed out
    atlas_list,
    atlas_render_view,   # one new view of an Atlas world at a camera (+ optional upscale): consistent backgrounds
    atlas_chisel,        # Atlas Chisel: masked edit of a picture / picture from a depth blockout (paid)
    atlas_chisel_world,  # Atlas Chisel: a whole world from a 3D blockout seen from several cameras (paid)
    atlas_open_in_viewer,  # open an Atlas world in the viewer's 3D view for the user to pick a camera
    atlas_render_camera_move,  # a camera move through an Atlas world, Atlas-painted keyframes (paid; dry_run prices it)
    atlas_capture_around,  # Atlas views all round a place (for a 360 environment / splat)
    train_splat,           # Gaussian splat from posed views (an Atlas world), trained locally with Brush
    splat_training_status, # check on / finish a splat training
    atlas_views_to_splat,  # World Labs builds the splat from an Atlas world's posed views (paid; preferred over Brush)
    marble_create_world,   # World Labs Marble: pictures (or an Atlas world) -> a ready splat world (paid; dry_run prices it)
    marble_export,         # Marble world files: SPZ / PLY at a resolution, collider mesh
    echo_create_world,     # SpAItial Echo: one picture / a panorama / a prompt -> a splat world (paid; dry_run prices it)
    echo_export,           # Echo world files: the splat, a mesh / simplified mesh / floorplan export
    lora_dataset_prepare,  # LoRA training: build + caption a dataset (the user approves it before training)
    lora_dataset_set_captions,
    lora_dataset_review,   # opens the viewer's Dataset panel; the turn ends and waits for the user's approval
    train_lora,            # local (ai-toolkit / musubi) or hosted (fal, asks for the price) training, in the background
    lora_training_status,
    lora_training_stop,
    dcc_build,             # run the one build script in Blender / Maya / Houdini (live or batch), save, render a still
    dcc_silhouette_check,  # project key points through the scene camera, compare with the photo by numbers
    measure_reference,     # MoGe on the reference photo: fov, camera height, horizon, metric points
    ayon_context,          # the Ayon project / folder / task of the session ComfyUI was launched in
    ayon_load,             # load a published Ayon product into the canvas (Load node + container)
    ayon_mark_publish,     # make an output a publish instance (Save node + registered instance)
    ayon_publish,          # open the Ayon Publisher on the registered instances (the click stays the user's)
    ayon_open_tool,        # open an Ayon tool (loader, creator, publisher, workfiles, inventory)
    submit_to_deadline,    # send a workflow to the Deadline farm (dedicated ComfyUI pool)
    deadline_job_status,   # follow a farm job, fetch its outputs
    deadline_farm_info,    # pools / workers / the ComfyUI pool
    set_execution_mode_for_turn,  # "run this in the cloud" / "keep it local": the mode for this turn
    get_execution_mode,    # local | hybrid | cloud, key, balance, what the cloud cannot do
    # Files / shell / web
    read_text_file,
    write_text_file,
    file_read,
    run_script,
    web_search,
    web_search_images,
    reverse_image_search,  # other photos of the same thing from one picture (Yandex / Bing visual search)
    # Long-term memory (across projects: how the user works, what we've learned)
    memory_read,
    memory_write,
    # Per-project memory (this project only: characters, style, locked refs,
    # delivery specs). Lives in ComfyUI's user dir, so it switches with the project.
    project_memory_read,
    project_memory_write,
    project_memory_forget,
    # Headless batch jobs
    start_batch_job,
    get_batch_status,
    stop_batch_job,
    list_batch_jobs,
    # Iteration + math
    iterate,
    list_models,           # which models exist, and what each role runs
    switch_model,          # propose / make a model switch (asks the user first)
    calculator,
    # Self-extension meta-tools
    create_skill,
    list_skills,
    remove_skill,
    spawn_subagent,
    # Sequences: this conversation as the lead of shot conversations
    start_shot,
    message_shot,
    shot_status,
    stop_shot,
    close_shot,
    set_sequence_notes,
    # coder (custom-node-from-github skill): turn a repo into a ComfyUI custom node
    create_custom_node,
    list_generated_nodes,
    stop,
]

# Experimental: the paid Atlas camera move is offered only when switched on (see above).
if not _atlas_camera_move.camera_move_enabled():
    ORCHESTRATOR_TOOLS[:] = [t for t in ORCHESTRATOR_TOOLS if t is not atlas_render_camera_move]

# ---------------------------------------------------------------------------
# Rename-compat aliases.
#
# src/agent.py imports the compact spellings of these tool lists, while the
# canonical definitions above use the underscored spellings. Alias them so both
# spellings resolve to the same list object.
# ---------------------------------------------------------------------------
QUERYTEMPLATES_TOOLS = QUERY_TEMPLATES_TOOLS
ASSEMBLEWORKFLOW_TOOLS = ASSEMBLE_WORKFLOW_TOOLS
SEARCHWEB_TOOLS = SEARCH_WEB_TOOLS
