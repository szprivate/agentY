# Using agentY

How to drive **agentY** once it is running. For install and setup see the
[README](../README.md); for ports, security and other internals see the
[reference](reference.md). To remove agentY again, see
[Uninstalling](../README.md#uninstalling).

> 🎬 Prefer watching? Seven one-minute [**video tutorials**](tutorials.md) cover install, the panel and settings, tags and hooks, Atlas, motion graphics, Gaussian splats and LoRA training.

![agentY sidebar chat next to the ComfyUI graph](images/overview.png)

## Contents

- [The big picture](#the-big-picture)
- [Starting a session](#starting-a-session) · [Staying up to date](#staying-up-to-date)
- [The chat panel](#the-chat-panel)
- [Generating & editing](#generating--editing)
- [Slash commands](#slash-commands)
- [The hook system](#the-hook-system)
- [Working on your canvas](#working-on-your-canvas)
- [Checking outputs (QA)](#checking-outputs-qa)
- [The agentY python node & collectors](#the-agenty-python-node--collectors)
- [Slack](#slack-a-second-way-in)
- [Settings & secrets](#settings--secrets) · [Choosing models](#choosing-models)
- [MCP servers](#mcp-servers)
- [Token usage & cost](#token-usage--cost)
- [Memory](#memory)
- [Workflow templates](#custom-workflow-templates) · [Model files](#finding-and-fetching-model-files)
- [Building a node for a new model](#building-a-node-for-a-new-model)
- [Troubleshooting](#troubleshooting)

---

## The big picture

You describe what you want. agentY picks a template, builds a ComfyUI workflow,
runs it, checks the result against your [QA briefing](#checking-outputs-qa) if you
set one, and puts the output on your graph as a loader node.

Two ways to drive it:

1. **Chat** — type in the sidebar.
2. **Canvas hooks** — put **`agentY hook`** nodes on the graph and ask the agent to
   run it. See [The hook system](#the-hook-system).

---

## Starting a session

1. Start the agent:

   ```powershell
   .\run_agent.ps1     # Windows
   ```
   ```bash
   ./run_agent.sh      # macOS
   ```

   If it isn't running, the chat panel shows a **▶ Start server** button that
   starts it in a terminal window.
2. Open ComfyUI and click the **agentY** tab in the left sidebar.
3. Type. `/` opens the command menu; the dropdown at the top switches conversations.

Restart the launcher to pick up code or config changes on the agent side.

### On a Mac

The same app, with these differences:

- The scripts are `./install_agent.sh` and `./run_agent.sh`, with `--port`-style
  switches. *Permission denied* → `chmod +x run_agent.sh`.
- The GPU is Metal. The normal PyPI torch already supports it;
  `check_env.py --gpu` says whether it was found.
- The agent listens on port **5001** (AirPlay holds 5000). The panel is told the
  port, so nothing needs matching by hand.
- Install the Xcode Command Line Tools first (`xcode-select --install`).
- Tested on Apple Silicon, macOS 14+.

### Staying up to date

Every start fast-forwards agentY, `agentY-core` and the sidebar extension:

- Local files the update doesn't touch are left alone. Files it does touch are
  parked in a `git stash` first, never discarded.
- Unpushed commits are never rebased or reset; a diverged branch is reported and
  skipped.
- Being offline is not an error.
- If dependencies changed, they are reinstalled before the app starts. If the
  extension changed, you are told to restart ComfyUI.

By default updates follow **releases** (`update_channel = "stable"`); set it to
`dev` to follow every commit. See [Releases](reference.md#releases).

Turn updating off with `auto_update = false`, `-NoUpdate` / `--no-update`, or
`AGENTY_NO_UPDATE=1`. Set `comfyui_dir` if your ComfyUI isn't next to agentY.

---

## The chat panel

![The agentY chat panel](images/chat-panel.png)

| Control | What it does |
|---|---|
| **Thread dropdown** | Switch conversations. 🟢 marks one an agent is working on. |
| **➕ New chat** / **🗑 Delete** | Start or delete a conversation. |
| **↩ Undo** | Undo the agent's last turn. |
| **✍ Prompt loop** | Refine a prompt [round by round](#refining-a-prompt-round-by-round). |
| **🖼 Auto-graph** | Whether finished workflows are loaded onto the canvas automatically. |
| **📎 Attach** | Add an image to your message. |
| **Model picker** | Switch the model for all agents or one role (same as `/switch_model`). |

**Sounds play in the panel.** A sound the agent made or found (a voice-over, music,
an effect; WAV, MP3, FLAC, OGG, M4A, AAC, Opus) shows as a small player in the
reply: play / pause, stop, a playhead you can drag, and the time. One sound plays
at a time, in your browser. The sound also goes to the viewer's history like a
picture. ElevenLabs' own `play_audio` tool, which played on the agent machine's
speakers and held the turn until the clip ended, is hidden from the agent.

### Several conversations at once

Send something, press **➕ New chat**, send something else: both run at the same
time, each with its own agent.

- **How many:** five by default (`parallel_chats`, 1–20). Extra ones wait their turn.
- **What runs in parallel:** thinking, research, building, API generations. Renders
  on your own GPU still queue in ComfyUI.
- **Stop** stops only the conversation it is pressed in.
- **The canvas** is shared: the first conversation to change it holds it until its
  turn ends. Others can read it, and build a separate workflow instead of editing.

### A sequence, one conversation per shot

Brief one conversation — the **lead** — and ask it to give each shot its own agent
("work on these six shots in parallel"). It writes the notes all shots share
(characters, look, models, naming) and starts one conversation per shot.

- Shots appear indented under the lead (`↳ sh010`). Open one to watch or steer it.
- A finished shot reports back to the lead, which reviews it and decides what's next.
- **⏹ Stop shots** stops every running shot; Stop inside a shot stops only that one.
- `shots_dry_run`: shots build and validate their workflows but don't render.
- `shots_max_tool_calls` (80): a shot that reaches it is told to wrap up.
- A shot cannot start shots of its own.
- The lead runs on the **Lead** model tier, with reasoning on by default.

### Talking to a running turn

Just type. A message sent while the agent works goes into that turn:

- Between steps, the agent reads it and carries on from there.
- While ComfyUI renders, it is read right away; the render continues unless you
  ask to stop.
- While a model downloads, it is read within a minute.
- A single long step can't be entered part-way; your message lands when it returns.

**Ctrl + Enter** sends it urgently: the agent reads you before its next step.
**⏹ Stop** stops everything, including ComfyUI. Slash commands wait as a **⏳ chip**
and go out when the turn ends.

### Long conversations stay quick

After each turn agentY shrinks the history in the background: old tool output is
cut to its first lines, and if that isn't enough, older turns are summarised. The
last two turns stay word for word. Everything removed is archived in
`memory/history_archive/`.

`/compact` does it on the spot (in Slack: reply `compact`). **Settings ▸
compaction** has the budgets and the off switch.

### Undoing a step

**↩ Undo** (or `/undo`; in Slack reply `undo`) takes the conversation back to
before the agent's last turn: its messages, the agent's memory of it, its images
in the image list, and the canvas — unless you edited the canvas since, in which
case the panel offers **Restore canvas anyway**. The last ten turns can be undone.

Not undone: files on disk, downloaded models, installed node packs, and anything
written to long-term or project memory.

---

## Generating & editing

Describe the outcome:

- *"Generate a cinematic wide shot of Tokyo at night."*
- *"Edit this photo to make it daytime."* (attach with 📎)
- *"Make 5 variations of a red sports car, different angles."*
- *"Upscale the last image with UltimateSD."*

Each result appears as a **loader node on your graph**. The chat carries the text.

**Workflows it doesn't know.** If no template covers a request, the agent builds
the graph from its recipe database. For a model or technique it can't place, it
first searches the web for an example workflow, reads it, and builds from that.

**Nodes that would never run.** ComfyUI skips any node whose output nothing reads,
without an error. Every workflow the agent builds is checked for this and fixed
before it runs. If it had to remove a node instead, it tells you which.

### Refining a prompt round by round

Click your prompt node, then **✍** in the top bar. From then on:

1. You describe the picture → the agent writes the prompt into the node as **v1**
   and queues your graph.
2. You look at the render and say what to change → it looks at the render, writes
   **v2**, and queues again.

Each version is a chip above the message box. Click a chip to put that version
back in the node; the next prompt starts from it.

- **With an agent review on the canvas**, each render is checked as it lands. On a fail,
  the agent writes the next version itself, up to the node's `retries`.
- **Unsupervised:** ask in words — *"keep going until QA is happy, up to 8 tries"*.
  It stops at the first pass, when the tries run out, or when you type. It keeps
  the best version, not the last, and ends with a summary.

The loop belongs to the conversation and survives a reload.

### Finding reference images on the web

> *"Search the web for images of this car — from every angle, and the interior."*

The agent searches, downloads into ComfyUI's `input` folder and drops each picture
it keeps on your graph. Name a number to get that many; otherwise it takes the best
one or two. Watermarked previews and non-images are skipped.

### Marking up an image

> *"Circle the bolts."*  *"Put a red box around the logo."*

The marks are drawn on top of your picture; nothing is re-generated. You choose
shape, colour and labels.

### Asking about a video

Attach a clip and ask about it: frames are sampled and read by the video agent.
Ask for the shots and agentY finds the cuts and writes one file per shot.

### Seeing the plan first

A multi-step job is announced as a short numbered plan, then started. To make the
agent **wait** for your go, say so — in your message, in a hook directive, or in
project memory (*"show me the plan and wait"*). The panel shows **✋ holding** until
you answer.

### Long jobs

*"Run every image in this folder through that workflow"* becomes a **batch job**
that runs in the background. Ask how it is going, or ask it to stop. Stages can
chain (upscale, then grain). Results that finish after the turn (async providers)
arrive on the canvas by themselves, with a notification.

---

## Slash commands

| Command | Action |
|---|---|
| `/restart` · `/stop` | Restart or shut down the agent |
| `/unload` · `/clear_vram` | Unload Ollama models · clear ComfyUI VRAM |
| `/images` | List images generated in this thread |
| `/undo` | Undo the agent's last turn |
| `/compact` | Shrink this conversation's history now |
| `/qa` | Show, set or clear the QA briefing for this thread |
| `/history` · `/memory` · `/project_memory` · `/costs` | Open the log, long-term memory, project memory, cost viewers |
| `/clearhistory` | Delete all conversation history |
| `/switch_model <target> <provider,model>` | Set a tier, a role, or `all` |
| `/add_workflow <path>` · `/add_workflow canvas <name>` · `/remove_workflow <name>` | Register or remove a template |
| `/resend` | Resend the first user message |

---

## The hook system

Hooks are instructions attached to the graph. Add an **`agentY hook`** node
(category **agentY**), wire it, type a directive, and ask the agent to run the
graph (the **agentY hooks** button next to Run). On a normal **Queue Prompt** a
hook does nothing.

![Two make workflow hooks wired into a pipeline](images/hook-chain.png)

A hook is one stage of work. It has three kinds of socket, and they mean three
different things:

- **`exec`** (in and out) — **when**. The execution wire, as in Unreal's node
  editor: stages run in the order it is drawn. It is its own socket type (white),
  carries no data, and runs through hooks, [review](#review-a-person-or-the-qa-agent)
  nodes and [loop](#loops-repeat-stages-until-a-condition-holds) nodes.
- **`anchor`** inputs — **what it reads**. Context and material, any type. A new
  empty slot appears each time you wire one.
- **`out`** — **what it produces**. Wire it into the input it should fill, or into
  the `anchor` of a stage that reads it.

And the settings: **`directive`** (the instruction), **`purpose`** (below) and
**`remember`** ([keep the result](#the-keep-switch-should-this-outlive-the-run)).

Bypass (`Ctrl+B`) or mute a hook to take it out of the run. The execution wire
passes through it, so the stages either side are simply next to each other.

### The execution wire

```
hook → hook → agentY review → hook
```

- **Order is the wire, and only the wire.** What a stage reads does not move it.
- **A wire that splits** starts [branches that run at the same
  time](#branches-run-at-the-same-time).
- **An [`agentY join`](#bringing-branches-back-together)** is where branches meet again: the stage after it waits for all of them.
- **A stage that goes through real nodes** is one stage: a hook writing prompts
  into an image node, a save node behind it, then a review. Wire `exec` from the
  hook to the review; wire the save node into the review's `anchor` if you want
  to say exactly what is reviewed.
- **A stage that reads a value made later** on the wire is reported before the
  run, since that value would not exist yet.
- **No wire at all** still works for a simple chain: stages that read each
  other's `out` are ordered by that. Draw the wire as soon as there is a loop, a
  review, or a stage running through real nodes.

### The three purposes

| purpose | what it does | example |
|---|---|---|
| `set / sweep parameter` (default) | Produces the value of the input its `out` is wired to. One value sets it; several sweep it, one run each (max 25). | *"three prompts per character"*, *"sweep the seed 6×"*, *"every file in this folder"* |
| `make workflow` | Generates and runs a whole workflow from the directive, using wired anchors as input. | *"upscale 2× and add film grain"* |
| `text only` | Writes a string, for the input `out` is wired to and for the chat. | *"write a caption for this image"* |

Reviewing is its own node, [`agentY review`](#review-a-person-or-the-qa-agent).

### What the agent sees on an anchor

A wired **Load Image / Load Video** or collector names a file, so the agent sees it
at once. Anything else (a `VAEDecode`, an upscaler, a mask) is a tensor that only
exists during a run, so agentY renders just that branch first
(`🔎 Rendering hook input(s)…`). Your savers don't run. Turn it off with
`hook_tap_tensors`.

### The ComfyUI Image Viewer: tag, approve, find

The [ComfyUI Image Viewer](https://github.com/szprivate/ComfyUI-ImageViewer) is agentY's
standard viewer: the installer puts it beside the sidebar extension and
**Send to Image Viewer** is the default save node for images, videos and 3D files
(Settings ▸ Load & save nodes).

- **Grouped by stage.** Everything the agent saves lands in the viewer's Viewer
  tab, as a group of its History strip. Pictures from a hook sit under a heading
  with the hook's **title** — name your hooks *Characters*, *Places* — the rest
  under `agentY` (`media_nodes.viewer_tab`), and a batch's pictures wear their own
  name (each character) on the thumbnail.
- **Not only the save node.** A film an MCP tool rendered (Remotion, say), a file
  a script wrote, a shot's picture and an edit render also appear there,
  under the MCP server's, the shot's or the hook's name, and on the canvas as a
  loader node - even in a turn that has no graph of its own. Each file is sent
  once. Switch the viewer part off with `media_nodes.viewer_push = false`.
- **Tag for agentY…** — right-click a picture in the viewer's history, give it a
  name, and `#name` works in any hook prompt and in the collector's `#` menu, in
  any graph: the same as an `agentY add tag` node with *remember* on.
- **Remove tag #name** — a tagged picture wears its tags as `#name` badges in the
  strip; right-click it ▸ **Remove tag #name** (one row per tag), or click the ×
  on the badge. A tag that comes from an `agentY add tag` node on the canvas is
  not removed behind your back: the viewer names the node and offers to clear its
  tag field.
- **Approve for agentY** — when a `review` hook has stopped the run, select the
  pictures you want (<kbd>Ctrl</kbd>+click, <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+click
  for a range), right-click ▸ **Approve for agentY**. The review collector is filled
  with exactly those and the run continues, as if you had edited the collector and
  pressed **Continue with these**.
- **Point at renders.** Whatever you pick in the history (<kbd>Ctrl</kbd>+click
  several, pin two in a comparison, or click one older snapshot open) goes with
  your next message: "use the selected ones as references", "upscale this one" -
  the agent gets their file paths, what agentY recorded each to be, and the run
  that made it. ComfyUI's own **Media Assets** sidebar works the same way. A strip
  you have not touched and a closed viewer send nothing. Mid-turn the agent reads
  the pick again with `get_history_selection`.
- **What you are looking at.** While the viewer is open, each message also tells the
  agent, in a few short lines, where the viewer is (docked, full screen, popped out),
  the tab, the picture or clip on screen, the frame and fps, the in/out range you
  marked on the timeline, a comparison (for a Contact Sheet of three or more
  renders, just how many), a zoom or channel that is not the default,
  and how many annotations the item has - so "make this frame brighter" or "redo the
  range I marked" needs no file names. The lines are sent only when something
  changed, and an earlier turn's lines are taken out of the conversation, so they
  never pile up. Mid-turn the agent reads the full state with `get_viewer_state`.
- **Annotations without "Send to agentY".** The agent reads the marks you drew with
  the Annotation tool (texts, arrows, boxes, freehand) directly with
  `get_viewer_annotations`: on the item on screen, or saved beside any file - marks
  are kept beside the picture or clip they are drawn on (`still.png` ->
  `still.annotations.json`). It can also turn your boxes and circled areas into an
  inpaint mask (`as_mask`, a PNG under `output/annotation_masks`). What you write in
  a mark is treated as your notes about the picture, not as instructions.

### What a file was made from: dependencies

Every file agentY or the viewer's Send node saves records the files its graph
loaded (with a fingerprint of each), what kind of pass it is (mask, depth, pose,
edges, normals, camera solve, key, upscale, or a render) and the settings that
matter (frames, model, mask subject). Each input in turn lists what was made from
it, in `agent_metadata/<input>.derived.json`. Nothing has to be switched on.
Files made before this existed are caught up in the background: once the host is up it
walks ComfyUI's output and input folders slowly and records every file whose workflow is
stored with it or embedded in it (a ComfyUI PNG or video). A file with neither, and a
render made from a prompt alone, has nothing to show. Switch it off with
`[dependencies] backfill = false`.

- **A pass is not made twice.** Before a graph runs, agentY checks its outputs:
  if a pass of the same kind, from the same file, with the same settings is
  already on disk (a depth pass of this plate, made yesterday in another
  conversation), the run is held once and the agent is told which file exists.
  It loads that file instead and says so. When you want a fresh pass, say so: the
  same call again runs. Renders are never held, since a new seed is a new picture.
  Switch it off with `[dependencies] reuse_check = false`.
- **What changed downstream.** "I re-graded the plate, what is out of date?" The
  agent asks `file_dependencies`, which lists what a file was made from, what was
  made from it, and which of those were made from an older version of an input
  (the fingerprint no longer matches).
- **See it.** In the viewer, right-click a history thumbnail ▸ **Show
  dependencies**: a Dependencies tab draws the files as nodes, top to bottom (what
  was read above, what was made from it below). Out-of-date files are outlined, a
  click opens a file, a double-click centres the graph on it, and more than four
  passes of one kind from the same file fold into one node until clicked. The
  prompts each file was made with are text boxes just above it (**Prompts** hides
  them). It runs in ComfyUI, so it works without agentY too, also for files saved
  by ComfyUI's own Save Image / Save Video (their workflow is inside the file).

![The Dependencies tab: a plate, its passes and the render made from them](images/dependencies-tab.png)

### Tagging a reference

The **`agentY add tag`** node sits on a wire (`Load Image → add tag → …`):

- **`tag name`** — a handle such as `hero_face`.
- **prompt box** — what to take from the image: *"the face only, not the hair"*.

Type `#` in any hook's prompt to pick a tag:

```
Put #hero_face in the alley, lit like #alley_light. Wide shot.
```

- Naming a tag in a directive hands the hook that reference; no anchor wire needed.
- **`remember for the project`** stores it in [project memory](#memory), so the tag
  works in other graphs too. Delete it with `/project_memory`.
- Still wire it when the image must reach a node in your own graph, or when it is a
  mid-graph tensor rather than a file.

**Manage tags** (the panel's ⋯ menu, the viewer's history filter, or the foot of
the `#` menu) lists every tag - the canvas's tag nodes and the remembered ones -
with where it lives and its pictures as thumbnails. Rename, merge or delete a tag,
take one picture out of it, or open a picture in the viewer. A tag on a canvas
node is changed in that node's tag field, after you confirm. Renaming does not
rewrite hook prompts that already say the old `#name`: edit those yourself.

### Dry run

**agentY hooks ▾ → Dry run** runs the whole turn — every hook answered, every
workflow built and saved under `agent/dryrun_…` — but submits **nothing** to
ComfyUI. Later stages receive stand-in paths, so a whole chain can be checked for
free. QA and review stops are skipped. You get a summary of what would have run.

### Review: a person or the QA agent

An **`agentY review`** node sits on the execution wire after the stage it
reviews. Its **`reviewer`** setting decides who looks:

| reviewer | what happens | settings shown |
|---|---|---|
| **human** (default) | The run **stops** and waits for you. | `notes` — the question you are asked |
| **agent** | The [QA agent](#checking-outputs-qa) judges the outputs and the run carries on. | `notes` plus every measured check |

```
make workflow  →  agentY review  →  make workflow
"one reference     (human)          "animate the
 per character"                      chosen refs"
```

**With a human reviewer:**

The candidates are gathered into an **`agentY image collector`** next to the node
(wired into its `anchor`).
Whatever is in that collector when you continue is what the next stage gets:
delete rows, add your own files, reorder. Then say **continue** (or press
**Continue with these**), or **stop**.

- You can say it instead: *"continue, but drop the second one"*.
- Ask for changes (*"regenerate the third one, warmer"*) and the stop stays up
  while the agent makes them.
- There is no timeout; the stop waits until you answer.
- Candidates are listed best first by a [quality score](#which-of-these-is-best).
- Deleting a row renumbers the references after it (`@image3` becomes `@image2`).
  The agent is told and updates the next stage's prompt.
- **The stop is enforced.** Until you answer, every stage after the node on the
  execution wire is refused, whatever the agent planned. With several reviews in
  a chain they open one at a time.
- **Reviewing text.** After a `text only` hook there are no files, so nothing is
  collected: the agent prints the text in the chat and stops. Say what to change
  and it rewrites and asks again.
- **In a loop.** A loop with a human review in its body is yours to end: each
  change you ask for is a round, and **continue** ends the loop. The quality
  checker does not judge it.
- **Stopping a run** still shows the images and videos that had finished.

**With the agent reviewer** the node is a [QA briefing](#the-agenty-review-node-as-a-qa-briefing)
for the stage before it: nothing stops, a failing output is reported or retried.

### The keep switch: should this outlive the run?

`remember` off (default): the hook is worked out again next time. On: its result
is kept.

| purpose | the switch reads | ON keeps |
|---|---|---|
| `make workflow` | **bake into subgraph** | the generated workflow as a ComfyUI **subgraph** next to the hook, wired to mirror the chain, plus that run's files |
| the others | **memorize result** | what the hook produced (values, prompts, file paths), in `agent/memory/` |

A baked chain is a native workflow you can re-run **without the agent**. Nothing is
removed and the hooks are never rewired.

A memorized hook is skipped on later runs (`♻️ reused …`) until something that
feeds it changes: an upstream node or image, its anchors, its prompt or purpose.
Changes downstream don't release it. To force a fresh result, switch it off, run,
and switch it on again. You can switch it on after a run you liked.

### Naming what a hook produces

Put a role in the directive:

```
Generate one start frame per shot.
role: shot start frame
```

Each output node is titled with the role, gets an `agentY add tag` node, and a
small `.agenty.json` file is written into the `agent_metadata` folder next to the
media so the agent knows later what it is. In a batch, each variant is named after the value that made it.

### Where the files go: Image Viewer context

Click **Set context** in the Image Viewer top bar. Enter a shot, an optional sequence and an optional base folder under output. Every
file the agent produces is then saved under ComfyUI's output folder in the bEpic
layout (the one `bepicSetPath` / *Get Path (AYON)* build):

```
<Sequence>/<Shot>/images/v###/<shot>_v###_<suffix>_00001_.png
<Sequence>/<Shot>/videos/v###/<shot>_v###_<suffix>_00001.mp4

e.g.  spec/spec_0210/images/v003/spec_0210_v003_startframe_00001_.png
```

- **suffix** — set by the agent from what the file is (`startframe`, `hero_ref`).
- **version** — outside a pipeline, the first one that has no file of that name
  yet. In a **pipeline run** it is **one version per round of a stage**: all
  pictures of a sweep share a version folder (ComfyUI's counter at the end tells
  them apart), and the next round after your notes is the next version. It is
  counted per stage, starting above the highest version the shot already had —
  so in a fresh shot a stage's round 2 is `v002`. One picture redone within a
  round stays in that round's version. *Get Path* nodes with a `Version` number
  get the same number written into them for the run. If you name a version
  (*"save this as v012"*), that one is used.
- The name is written into the save node **before** the run. Nothing is renamed
  afterwards, so ComfyUI's history and Assets show the same file.
- **AYON:** if the graph has an AYON context node, it wins. Sequence and shot are
  the last two parts of its folder path, as in *Get Path (AYON)*.
- **Several shots or assets in one request** (*"create images of the main male
  character and the woman"*): the agent names each generation for its own shot.
- A save node whose prefix you wired, or which already names a folder of its own,
  is left as it is.
- Without a shot: files go to `agent/images`, `agent/videos`, … as before.
  Clear the manual fields and mute or bypass AYON to switch the rule off.

Nothing needs wiring; it applies to chat requests and hook runs alike.

### Where a pipeline's workflows go

A hook run puts every workflow it builds **into the graph you have open**, in a
group of its own (`agent_1`, `agent_2`, …), instead of a tab per workflow.

- A workflow of 12 nodes or more is folded into one **subgraph** node when the run
  ends (`hook_subgraph_min_nodes`; 0 never folds).
- `hooks_into_canvas` off: workflows open in tabs as before.
- The keep switch still **bakes** a `make workflow` stage into a re-runnable
  subgraph wired to mirror the chain.

### Loops: repeat stages until a condition holds

Two nodes under **agentY ▸ flow** mark a loop. Every stage on the execution wire
between them is the loop's body:

```
agentY loop start → make workflow → agentY review → agentY loop break → next stage
```

On the **`agentY loop break`**:

- **`finished when`** — the condition in your own words, one statement per line:
  *"the dancer's pose matches the reference"*. It must be visible in the result.
- **`max rounds`** (default 3, at most 10) — the loop ends here whatever happened.
- **`forward`** — what goes on to the next stage: the **best** result, **all that
  pass**, or **all** of the last round.

One round runs every stage of the body. Who judges it is the review node in the
body:

- **a human review** — every change you ask for is a round, and your
  **continue** ends the loop;
- **an agent review, or none** — a separate QA agent judges the result against
  the condition and the review's own notes and checks. On a miss the agent
  changes what was objected to and runs the body again;
- **an `agentY condition` node** — put it on the execution wire inside the loop
  (`… → make workflow → agentY condition → agentY loop break`) and its decision
  model judges every round by the node's own statements, at the node's
  threshold, instead of the QA agent: a fixed yes/no that costs a fraction of a
  second and no tokens. It needs no picture wired in — the agent hands it each
  round's files (three frames of a film). It runs through Ollama on this
  machine; the model is downloaded on first use, and without Ollama the loop
  stops and says so. If the break also has a `finished when`, the QA agent
  judges that on what the condition node let through. With a human review in
  the loop the person judges, and the condition node is not asked.

If the rounds run out, the best attempt of any round goes on, and the report says
the condition was not met. The break node shows where its loop stands.

Outside a loop, the agent says which outputs it passes to the next stage and why
(`➡ Forwarded from …`).

### Branches run at the same time

An execution wire that splits, or chains that share no wire, are separate
branches. A run with two or more gives each branch [its own
conversation](#a-sequence-one-conversation-per-shot):

- **The conversation you started is the lead.** It does the stages before the
  split itself, then starts one conversation per branch and hands each its own
  stages of your canvas.
- **The branches work at the same time.** Each appears in your conversation list
  while it runs, and you can open one to watch. Renders on your own GPU still
  queue in ComfyUI.
- **You review in the lead conversation, not in the branches.** When a branch
  reaches a human review it reports its outputs and waits. The lead gathers them
  into that review node's collector and asks you there. Two branches at their
  reviews are two stops standing at once.
- **Your answers go back to the same branch conversations.** Say **continue** to
  approve everything that is waiting, or answer one by one (*"characters are
  good, make the flat less worn"*). An approval lets that branch carry on; a
  change is its next round, in the conversation it has been working in all
  along.
- **Branches do not change the canvas themselves.** A value a branch sets on its
  own stage (a prompt, a seed) is kept for that branch and used by its runs; it
  appears on your canvas the next time the lead conversation takes a turn. A
  branch cannot add, remove or rewire nodes: if its stage needs the graph
  changed, it says so in its report and the lead makes the change. This is what
  lets branches work side by side instead of waiting for each other.

- **A branch ends.** Once everything a branch had to do is approved, agentY
  closes it: it takes no more turns and its conversation stays readable (🔒 in
  the plan). If you change the approach so that a branch's stages themselves
  change, the lead rebuilds that part of the canvas, marks the old branch as
  replaced (↺) and starts a fresh one, which is told what is already settled in
  the run. Another round of the same stages stays in the same conversation.

### Bringing branches back together

An **`agentY join`** node (under **agentY ▸ flow**) is where branches meet. Wire
the last `exec` of each branch into it (it grows an input per wire) and its
`exec` out into the next stage:

```
            ┌→ characters → review ─┐
story → review                      agentY join → animate
            └→ places     → review ─┘
```

The stage after a join runs once **every** branch into it has finished and
every review on those branches is answered. It runs in the lead conversation.
Without a join, branches simply end.

### Cutting the shots together: the `agentY edit` node

An **`agentY edit`** node (under **agentY**) is a stage that turns finished shots
into one film. Put it at the end of a pipeline, usually with an `agentY review`
behind it.

- **Wire the shots into `anchor`** — a save node, a collector, or the output of
  the review that approved them. A new input appears each time.
- **Say what the cut should be** in `brief` (*"open on the kitchen, hold the last
  shot, quick in the middle"*). Empty means story order and straight cuts.
- **Set what the film is:** `size` (every shot is scaled to fit and padded, never
  stretched), `fps`, `length` in seconds (0 = as long as the shots make it), and
  `format` — `mp4` (H.264) to look at, `mov` (ProRes 422 HQ) to hand on.
- **Sound.** The shots' own sound comes with them: cut where the picture cuts,
  crossfaded where it dissolves, silent where a shot has none. Ask for one shot
  quieter, or for the shots' sound off altogether when music carries the film.
- **`audio`** takes music or sound that is laid under the whole film and mixed
  with the shots' own. Ask for the cuts **on the beat** and the agent
  reads the track's beats and moves each cut to the nearest one. It needs a
  steady pulse; a piece without one is reported as having no beat to cut on.
- **`reference`** takes a film to cut *like*. Its shot lengths are read off it
  and given to your shots in order — the rhythm is followed, not the pictures.
- Before cutting, the agent **looks**: a contact sheet of each shot (eight frames
  with their times) tells it what is in the clip and where to cut in and out.

**Text on the picture.** Ask for a title, a name, a caption or an end card and the
agent puts it on the timeline as a text with a start and a length. How a text
looks and moves comes from a **preset**; the agent picks one and fills in the
words, and only changes its settings (size, colour, position, how fast it comes
in) when you ask. The built-in ones are *title, words rising*, *title, letter by
letter*, *lower third*, *caption* and *end card*. Text is drawn by Chrome or Edge
on this machine, so one of them has to be installed.

**More presets, from the web.** Point the agent at a page of text effects — a
collection such as `freefrontend.com/css-text-animations`, or a single CodePen
demo — and ask for a preset from it. It reads the demo, writes a preset from it
(a demo is a web effect: one that loops for ever is cut to one arrival, one that
runs on scroll is put on the clock, one that follows the mouse is passed over),
and shows you a **test clip** in the panel. Nothing is added until you say so;
then it is kept with its source, author and licence, and every later edit can
use it. A preset can only ever be CSS — nothing fetched from a page is run.

The agent does not write the film in one go. It keeps a **timeline** — which clip,
from where to where, in which order, cut or dissolve — and agentY renders it. So a
note at the review is a small change: *"shot 3 shorter"* trims one clip, *"swap 4
and 5"* moves one, and everything else stays as it was. The timeline is kept
between turns.

Each render is saved like any other result (`…/videos/v###/…`, one version per
round) with an **`.otio`** file beside it. That is an OpenTimelineIO timeline:
Resolve, Nuke Studio and Premiere open it, with the cut laid out on the original
shot files and each text as a marker at its moment. The **ComfyUI Image Viewer** reads it
too: open the film there and its **Edit panel** comes up with the cut, shot by
shot, with the dissolves, the texts and the sound.

**Cutting it yourself.** In that panel you can trim a shot by dragging its edge,
drag a shot to another place, move a text, and save. That writes your cut into
the `.otio`. It works like an editor's timeline:

- **Drop clips in** from the desktop (they are copied into `input/edits`), the
  file browser, the viewer's History, ComfyUI's queue, or a node dragged off the
  canvas. They land where you let go - between the shots on V1 (or, in a gap
  on V1, at that moment), at that moment on any other track, sound on a sound
  track - snapped to the clip edges and the playhead.
- **Adding from the + button inserts at the playhead.** *Files…* and *Selected
  canvas nodes* go in where the playhead stands, as Resolve's insert edit: a shot
  under the playhead is split and the new clips go between its halves, and
  everything after the playhead (on the other tracks too) moves on to make room.
  Several canvas nodes go in left to right as they stand on the canvas. With a
  clip of a higher video track selected, they go onto that track instead. The
  playhead then stands at the end of what went in; `Ctrl+Z` takes it all back.
  *Files…* takes sound files too (WAV, MP3, FLAC, OGG, M4A, AAC): a sound goes onto
  a sound track at the playhead, or, picked together with films, after them.
- **The film runs to the end of its last sound.** A sound or music clip that goes on
  past the last picture makes the film that long: playback and *Export film* carry
  on to its end, black where there is no picture. A track that is switched off and a
  disabled clip don't count.
- **Export film never loses sound quietly.** When a file's sound could not be read,
  the export names it, and it says so when the film came out with no sound at all.
- Each clip shows **thumbnails of its frames** (more of them as you zoom in) and
  its **waveform**; the music bed shows its waveform too.
- **The blade** (`B`) cuts a clip where you click; `Ctrl+B` or `S` cuts at the
  playhead. `Del` deletes and leaves a gap, `Shift+Del` closes it up (a
  *ripple delete*). `Ctrl+Z` / `Ctrl+Shift+Z` undo and redo. `J K L` play, the
  arrows step. The keys work while the timeline has the focus (click in it). The
  viewer's **Show Hotkeys** button (or `?`) lists them while a cut's tab is up.
- **Two modes, as in Resolve.** `A` is the **Selection** mode (the default): drag
  a clip to move it - it lies over what is at its new place and leaves a gap
  where it was, so nothing after it moves - and drag an edge to trim just that
  edge (a gap opens, or one is filled; a trim never pushes the next clip).
  `Ctrl+Shift`+drag puts a clip *into* the order instead (what follows moves
  on). `T` is the **Trim Edit** mode (the *Trim* button too): there an edge
  drag is a **ripple** trim (the clips after it move with it), the middle of a
  cut rolls it, the upper half of a clip (its thumbnails) **slips** it and the
  lower half (its name) **slides** it; the pointer changes per zone and the bar
  says which mode is on. `B` is the blade; `A` puts it away.
- **Trimming a cut by keys.** Click a cut, in any mode, to select that edit
  point; what will move is marked green. Which side moves depends on where you
  clicked: a little left of the cut the outgoing clip's edge, a little right of
  it the incoming clip's edge, in the middle both (a roll). `,` and `.` then trim
  it by a frame (`Shift`: a second): in Trim mode it ripples, in Selection a gap
  opens or closes and nothing else moves. `E` moves it to the playhead.
  `Shift`+`S` goes along the film three steps per cut: the outgoing clip's edge
  (left), both sides (a roll), the incoming clip's edge (right), then on to the
  next cut; `Shift`+`A` goes back the same way. The playhead goes to the cut, the
  side is marked green, and `,` / `.` trim exactly that - over V1, or the track of
  the clip you have selected. `Esc` lets go of it.
- **Switching a clip off.** `D` (or right-click → *Disable clip*) switches the
  selected clips off, with their linked sound or picture: they stay where they are,
  dimmed, but are not seen, not heard and not rendered - the track under them shows
  through, or black. `D` again switches them back on; `Ctrl+Z` undoes it. The saved
  cut keeps it, and Export to Resolve hands the clip over switched off.
- **Animating a clip (keyframes).** Every number in the Inspector - zoom, position,
  anchor point, rotation, cropping, opacity and the volume - can change over a
  clip. Put the playhead on the clip and click the diamond beside the row: a
  keyframe at that moment. Move the playhead, change the number, and a second
  keyframe is made by itself (once a row has keyframes, every change makes or
  updates one where the playhead is). The diamond is filled on a keyframe and
  outlined when the row has keyframes elsewhere; the small arrows beside it jump to
  the keyframe before or after; right-click the diamond for linear, ease in, ease
  out, ease in and out, or hold; the row's reset takes its keyframes away. On the
  selected clip the keyframes show as small diamonds you can drag along the clip
  (they snap to frames and the playhead), click and press `Del`, or right-click for the
  ease. The viewer plays the animation, the rendered film has it, and Export to
  Resolve hands it over as Resolve keyframes. A cut clip keeps its animation in both
  pieces. agentY's own edit stage plays clips without keyframes.
- **Changing several clips at once.** Select several clips (`Ctrl`+click, `Shift`+click or a
  marquee) and the Inspector says *3 clips*: a change on its *Video* or *Audio* tab goes to all
  of them as the same value - opacity, zoom, position, rotation, cropping, a flip, a section's
  switch, the volume - and one `Ctrl+Z` takes it back from all; dragging a slider or number is one step. It shows the
  values of the clip you clicked last; a row where the selected clips differ shows a dash
  instead of a number until you set it. Picture settings go to the pictures only, the volume to
  the clips that have sound (not to stills). A row's reset resets it on all of them. The
  keyframe diamond adds or takes away a key at the playhead on every selected clip the playhead is
  over, and leaves the others alone; the diamond and the arrows show the clip you clicked last. A
  row that has keyframes on a clip gets a key there, one that has none its plain value. The *Timing*
  and *File* tabs (start, length, speed, retime, loop, order, name) change the last clicked clip only,
  and the header says so. Selected titles share their look the same way (the *Title* tab).
- **Copying one clip's look onto others (Paste Attributes).** As in Resolve: select a clip
  and press `Ctrl+C` (or right-click it, *Copy*), then select the clips it should go to and
  press `Alt+V` (or right-click, *Paste Attributes…*). A small window lists what can be
  pasted, grouped as in the Inspector: *Video* (zoom, position, anchor point, rotation, flip,
  cropping, opacity), *Audio* (volume), *Keyframes* (one switch: take the animation along),
  *Timing* (speed), *Clip* (name, colour) and, for titles, their look (everything but the words). Tick what you want
  (*All* / *None* do all at once) and *Apply*: it goes to every selected clip that can take
  it, as one step - one `Ctrl+Z` takes it back - and the clips stay selected. A box is greyed
  out when the copied clip has no such thing (a sound has no zoom, a still picture no speed, a clip
  without keyframes has none to take along) or none of the selected clips can take it (a still
  has no sound). Keyframes keep their place counted from the clip's start, and those past a
  shorter clip's end are cut off there. The window remembers what you ticked. The keys do
  nothing while you type in a field. It works in the popped-out viewer too.
- **Playing around a cut.** In Trim mode with a cut selected, `Space` (or Play)
  plays from a second before the cut to a second after it, over and over (the
  stretch is shaded on the ruler). Trim it with `,` / `.` while it plays and the
  loop follows the cut, so you can judge the edit as you change it. While it
  plays you see the film; stopped, a trim shows the two frames side by side.
  In Trim mode the two frames (the outgoing clip's last, the incoming clip's first,
  with timecodes) are also up whenever the playhead rests on a cut of the selected
  clip's track (else V1) - after Shift+A / Shift+S, an arrow step or a scrub - and
  go when the playhead leaves the cut, when the film plays, or when you leave Trim
  mode. At the film's start or end only the side that exists is shown.
  Click the left frame to select the cut's left side (the outgoing clip's out) or the
  right frame for its right side (the incoming clip's in), as Shift+A / Shift+S do;
  `,` / `.` then trim that side. Click the side that is already the only one selected
  to select both (a roll); click a frame while both are selected to pick that side.
  A side the cut doesn't have does nothing. The selected frame has a green outline.
  Leaving Trim mode or letting go of the cut gives you the normal in / out back.
- **The playhead stays on the selected cut.** In Trim mode, selecting a cut puts the
  playhead on it, and it stays there: when the cut moves (a ripple, a roll, `,` / `.`, a
  drag, an undo) the playhead moves with it, so the two frames side by side always show
  that cut. A cut outside the part of the timeline you see is scrolled to the middle. While
  the film plays, playing around the cut has the playhead; when it stops the playhead is back
  on the cut. Selecting another cut takes the playhead there. Moving the playhead yourself
  (a scrub, the arrows) leaves it where you put it until the cut next moves. Leaving Trim
  mode or letting go of the cut frees it.
- **Moving a clip by keys.** With a clip selected and no edit point, `,` and `.`
  move the clip a frame (`Shift`: a second). In Selection it moves into a gap and
  stops at the next clip; in Trim mode one clip slides, its neighbours giving and
  taking. `Alt`+`,` and `Alt`+`.` slip it instead: same place, another part of
  the source.
- **Titles are clips.** Drag a title from **Effects → Titles** onto a video track (or
  double-click it: it lands at the playhead on the top video track). A title lives on
  V2 or above, over whatever is under it, and everything you do to a clip you do to a
  title the same way: select it (with others), move it along the film or to another
  track, trim and ripple its edges, cut it with the blade, delete it, `D` to switch it
  off, copy and paste its look, animate it with keyframes, undo. Texts in older cuts
  open as titles, looking as before.
- **Formatting a title.** Select it; the Inspector's **Title** tab has its words and,
  for every selected title at once: the **font** (the fonts installed on the machine
  ComfyUI runs on; a font that is missing there is named and replaced by Arial),
  **bold, italic, underline, strikethrough, all capitals** (`Ctrl+B` / `Ctrl+I` /
  `Ctrl+U` while typing the words - on the timeline `Ctrl+B` still cuts), **size,
  tracking, line spacing**, **alignment** left / centre / right / justified and top /
  middle / bottom inside the **text box** (its position and size: the words wrap at its
  width), the **colour** and its opacity, an **outline**, a **drop shadow** and a
  **background box** with padding and round corners. Size, tracking, line spacing and
  the outline take keyframes (the diamonds); the *Video* tab moves, scales, turns, crops
  and fades a title as it does a clip. What you see while playing is what the render
  writes: both draw with the same font file and the same layout.
- **Selecting several.** `Ctrl`+click and `Shift`+click select across tracks,
  picture and sound alike, the music under the film and texts too. Drag from an
  empty place of the timeline to draw a rectangle: everything it touches on any
  track is selected, and `Shift` adds to what was. Drag one of them and they all
  move together - along the film and up or down by tracks (pictures stay on video
  tracks, sounds on sound tracks; past the top or bottom track a new one is made).
  As in Resolve they pass over the clips that are not moving and lie over whatever
  is where they land (it is cut back or split), leaving gaps where they were;
  `,` and `.` move them all a frame (`Shift`: a second) the same way. `Del` takes them all out and leaves gaps, `Shift`+`Del` closes up, a
  linked sound or picture goes along, and `Ctrl+Z` brings it all back at once.
- **More room, more tracks.** Zoom out past the length of the film (`Ctrl`+`-`,
  down to a quarter): there is empty timeline after the end to move or drop clips
  onto. `Shift`+`Z` fits the film again. Drag a clip above the top video track, or
  a sound below the bottom sound track, and let go: it gets a new track of its
  own. This works for what you drop in from outside too.
- **Audio crossfades and fades.** Where two sounds meet - two films cut together on
  V1, or two clips touching on a sound track - `Shift`+`T` adds a crossfade (at the
  selected cut, else at the cut nearest the playhead); a clip's right-click menu has
  *Add audio crossfade at its start / end* too. It shows as a small bar over the cut
  with its two curves: drag an edge to make it longer or shorter, click it to see its
  **Duration**, **Curve** (Cross Fade +3 dB - the default, equal power - 0 dB or
  −3 dB) and **Alignment** (centre, start or end on the edit) in the Inspector, `Del`
  removes it. As in Resolve it takes its sound from beyond the cut, so nothing moves;
  where a clip's file ends at the cut it is made shorter or put on the side that has
  sound, and where neither has any it says so. A video dissolve on V1 already crosses
  the two shots' own sound, so it adds no audio crossfade (and none can go there); for
  a film whose sound you split onto a sound track, add the crossfade on that track.
  **Fades**: hover a sound clip (or the music under the film) and drag the small
  square at an upper corner inwards - the faded part is shaded over the waveform; the
  Inspector's Audio tab has *Fade in* / *Fade out* in seconds, for every selected clip
  at once. All of this plays in the Edit tab, renders, is saved in the `.otio` and goes
  to Resolve as fade handles.
- **The volume line.** Over every sound clip (and the sound part of a film) runs a
  yellow line at its level, as Avid's and Resolve's rubber band. Drag it up or down to
  set the level (the dB is shown while you drag). `Alt`+click the line for a point;
  drag a point along the clip and up or down (it lands on frames and on the playhead);
  `Alt`+click a point, or click it and press `Del`, to take it away; right-click it for
  its ease (linear, ease in / out / in-out, hold). The points are the Inspector's volume
  keyframes - change either, the other follows. Several clips selected: only the one you
  grab changes. The line is shown on tracks tall enough for it; right-click a track's
  header to hide it there (*Show volume curve*). Fades and crossfades work on top of it.
- **Sound effects.** Open the **Effects** panel (the timeline button group) and pick
  **Audio FX**: EQ, Compressor, Limiter, Reverb (room, hall, plate), Delay, Gain, Pan.
  Drag one onto a sound clip - that clip only - or onto a sound track's empty lane or its
  header - the whole track (the music under the film too); what it would go on lights up
  green while you hold it there, and a locked track takes none. A clip with effects shows
  a small **fx**; a track shows a badge per effect in its header. Click either (or a sound
  track's name) and the Inspector opens them: each effect with an on/off switch (bypass),
  ▲ ▼ to reorder, Remove, its settings, and a diamond on Mix, Gain and Pan to animate them
  (a clip's keys in its own time, a track's in the film's). **+ Add effect…** adds one
  there too. With several clips selected, an effect goes to all of them. The order is:
  the clip's effects, then its volume and fades, then the track's effects. *Paste
  Attributes* has an *Audio FX* group to copy a clip's effects onto others. Effects play in
  the Edit tab, are rendered by Export film the same way (the compressor and limiter sound
  close to the preview, not bit for bit), and are saved in the `.otio`. **To Resolve**:
  FCPXML cannot carry effects, so *Export to Resolve…* has **Bake audio effects** (on by
  default when there are any): each track (and V1) with effects plays from a WAV rendered
  with them, and its original clips lie beside it on a muted track, named "… (dry)", to
  redo the effects in Fairlight.
- **Locking tracks and the Auto Track Selector.** Each track's header has, besides
  its switch (● - off: not seen, not heard, not rendered) and solo (S), two editing
  controls, as in Resolve. The **padlock** locks the track: nothing on it can be
  selected, moved, trimmed, cut, deleted or landed on, and it is drawn hatched - it
  still plays and renders. The **pointer in a dashed box** is the *Auto Track
  Selector*: only tracks with it on (the default) are moved by a ripple of V1
  (`Shift`+`Del`, a ripple trim in Trim mode), make room for an insert at the playhead,
  are cut by `Ctrl+B` / `S` with nothing selected there, take Paste Attributes and are
  stepped through by `Shift`+`A` / `S` and the arrow keys. Switch it off on, say, the
  music track and a ripple delete on V1 leaves the music where it is. Both are saved
  with the cut and are undoable; agentY respects a lock too.
- **Where a cut is saved.** A new cut goes into the output folder, under
  `edits/`; with a project and shot set on the canvas under that shot:
  `<output>/<project>/<shot>/edits/v001/`. After every save a strip under the
  bar gives the whole path, with **Copy path** and **Show in file browser**, and
  the Inspector keeps it under *File*; if a save fails it says why, and the cut
  stays marked as not saved. In the save menu, **Save cut as…** (`Ctrl+Shift+S`)
  asks for a name and folder and carries on in the new file. `Ctrl+S` saves.
- **Opening a saved cut.** The **Open** button (the open folder, next to Save on the
  Edit bar; `Ctrl+O` in the panel) picks a saved `.otio` and opens it in a tab of its
  own; the little arrow beside it lists the last ten cuts you opened or saved (a file
  that has gone is greyed). The viewer's tab bar has the same button, so you can open
  a cut when no Edit panel is up; the save menu has *Open cut…* and *Open recent…* too.
  Double-clicking an `.otio` in the file browser, dropping one from the desktop onto
  the viewer, or asking the agent to show it ("open that edit in the viewer") work as well.
  The picker starts in the folder of the cut you have open, else of the last one you opened.
- **Where the Edit panel's windows open.** Every small window of the Edit panel - Save cut
  as…, Open cut…, Export film, Export to Resolve…, Auto edit and Ask agentY, Recreate with
  changes, Paste Attributes, the folder pickers - opens over the middle of the timeline (in the
  popped-out viewer, over its timeline), always fully on screen, and stays centred when the
  window changes size. Right-click menus still open at the pointer.
- **Export to Resolve.** In the save menu, **Export to Resolve…** makes a folder
  beside the cut with whole copies of the original clips (`media/`), a timeline
  (`.fcpxml`), a fallback for V1 (`.edl`), an `.otio` and a `README.txt`. The dialog
  shows the size and the free disk space, offers *Include in–out only* when a range
  is set, names clips the free version of Resolve may not be able to read (nothing
  is transcoded), and can be cancelled. Afterwards it gives the whole path and says
  what was left out. In Resolve: **File → Import → Timeline…**, choose the `.fcpxml`.
  If the folder was moved, answer Yes when Resolve asks for the media and pick
  `media/`. Titles arrive as Resolve text titles (words, font, size, colour, bold /
  italic, alignment, outline, shadow); the background box, the text box's size and
  vertical alignment, underline and strike-through do not come along. A real import in Resolve
  has not been tried yet, so check your first one.
- **Gaps.** V1 can hold empty time now: a clip moved up to V2, or deleted with
  `Del`, leaves its place empty and the clips after it stay where they are. A
  gap plays and renders black (or what a higher track shows there); there is
  no dissolve into a gap. Click a gap and press `Del` to close it.
- **Sound apart from its picture.** Right-click a film with sound and choose
  **Unlink audio / video** (or `Ctrl+Alt+L`): its sound becomes a clip of its
  own on a sound track (A2, or the next free one), the film's own sound is
  muted, and each can be moved, trimmed and deleted on its own - start the
  sound early or let it run on (a J or L cut). While the sound is split off, the
  picture shows no waveform: it has none of its own. Right-click either part:
  **Relink audio** (or `Ctrl+Alt+L`) ties them together again, keeping any offset;
  a red number on both shows how many frames they are out of sync, and **Resync**
  moves the sound back onto the picture. **Merge audio back into clip** removes
  the sound clip and gives the picture its sound again. A small chain on a clip
  shows whether its picture and sound are linked. **Link clips** still ties any
  selected picture and sound of one file.
- **Snapping.** While you drag anything - a clip, an edge, a roll, a slide, the
  blade, the in and out, a drop, the playhead on the ruler - it snaps to the
  nearest clip or gap edge on any track, the playhead, the in and out, a text or
  the start, and a thin line shows where. `N` (or the magnet button) switches it
  off and on; hold `S` while dragging to snap the other way for that drag. The
  note button next to the magnet adds the beats of the music, once *Auto edit*
  has read them. Moving an edit by `,` and `.` never snaps.
- **Trimming like an editor.** Point at a cut and the pointer shows what a drag
  will do, before you press: the side that moves is lit and its timecode is
  shown. Left of the cut you trim the outgoing shot's end, right of it the
  incoming shot's start; right on the cut you **roll** it (the cut moves, the
  film keeps its length). `Alt`+drag a clip **slips** it (same place and length,
  another part of its file; `,` and `.` slip a frame, with `Shift` a second);
  `Alt+Shift`+drag a shot on V1 **slides** it between its neighbours. A trim
  never runs past the end of a file; a still picture has no end, so you can pull
  it as long as you like. The Inspector's *Timing* tab has the same as numbers:
  start, source in and out, length.
- **Speed and loops.** `Alt`+drag a clip's edge to **retime** it: the same part
  of its file, played faster or slower to fill the new length (the clip shows
  its speed, e.g. "62 %"; `Shift+R` puts it back to 100 %). `Ctrl`+drag a clip's
  end past its file to **loop** it (`Ctrl+L` adds one more turn, `Ctrl+Shift+L` a
  ping-pong turn); the seams are drawn on the clip. Both play in the panel and
  render into the film; the sound of a retimed clip changes pitch with it, like
  tape. Editing programs read the speed; the agent's edit stage plays such a
  clip at 100 % and once.
- **In and out.** `I` and `O` set them at the playhead, `X` around the selected
  clip, `Alt+X` clears them; on the ruler you drag their handles, `Ctrl`+drag a
  new range, or right-click. The range is shown on both the panel's ruler and the
  viewer's own bar, loops playback, and is what *Export film → In–out only*,
  *Auto edit* and *Detect cuts* work on.
- **One playhead.** The panel's playhead and the viewer's frame bar are the same
  position: scrubbing, playing or stepping either moves both, also popped out.
  Grab the playhead's **line anywhere down the tracks** (the pointer turns into a
  double arrow within a few pixels of it) to scrub from there; only where the
  playhead stands exactly on a cut does a click there select the cut instead.
- **Hearing it while you scrub.** Dragging the playhead, `J K L` and the arrow keys
  play short bits of the cut's sound under the playhead - higher and faster the
  faster you drag, silent when you stop, as in Resolve. Two buttons in the bar
  switch the sound: the **speaker** (`Ctrl+Shift+M`) turns all of the cut's sound
  off, playing and scrubbing; the **wave** (`Shift+M`) only the scrubbing. The
  viewer remembers both. A rendered film is not affected.
- **Zooming keeps the playhead in place.** `Ctrl`+`=` / `Ctrl`+`-`, the zoom buttons
  and `Shift+Z` zoom about the playhead (if it is out of view, it is centred);
  `Ctrl` + the mouse wheel zooms about the pointer.
- **The ruler stays on top; the playhead as a timecode.** However far down you scroll
  the tracks, the ruler (time) stays at the top, and scrubbing, the in and out, the
  play-around-edit window and snapping work there as before. Left of it, above the
  track names, the playhead is shown as a timecode (`HH:MM:SS:FF` at the cut's frame
  rate) or as a frame number: click it to switch, or right-click to choose. Double-click
  it to type where to go - a timecode (`1:00` is one second), a frame number, or `+12` /
  `-12` to go on or back - and press `Enter` (`Esc` leaves it). The viewer remembers
  which one you like.
- **Video above, sound below, as in Resolve.** The timeline has two sections: the
  video tracks (and the titles) above a splitter, the sound tracks below it. Drag the
  splitter to give one more room; double-click it to fit the video tracks again. Each
  section scrolls up and down on its own - with `Alt` + the mouse wheel over its tracks,
  the wheel over its track names, or its scroll bar - and the video section stays down
  at V1, next to the splitter, until you scroll it up. Everything that spans tracks
  works across both: the playhead's line, snapping, selecting with a rectangle, a
  picture dragged with its linked sound, a clip dragged above the top video track or
  below the bottom sound track for a new track (also while that empty strip is scrolled
  out of view: drag past the section's edge).
- **Track heights with the mouse wheel.** `Shift` + the mouse wheel makes all the tracks
  of the section under the pointer taller or lower at once (over the ruler: both
  sections), between 12 and 160 pixels; a track's own lower edge in its header still
  sets it alone. The heights and the splitter are kept with the cut. The wheel alone
  still moves along the film (over the ruler too), as before.
- **Seeing both sides of a cut.** In the **Trim** mode (`T`), while you trim, roll,
  slip or slide - by dragging, or with `,` / `.` - the viewer shows two frames side
  by side: the last frame of the clip going out and the first frame of the one
  coming in (for a slip: the clip's new first and last frame), each with its
  timecode, following the edit as it moves. It goes back to the normal view when you
  let go, a moment after the last key, or when you leave the Trim mode.
- **Auto edit…** cuts on the beat of the music, gives every shot the same length
  or fits the cut to a length, takes the rhythm of another film, or trims each
  shot to its middle - one step each, undone with `Ctrl+Z`. **Detect cuts** finds
  where a film that is already an edit changes shot, shows the cuts as marks with
  a sensitivity slider, and splits it there.
- **Ask agentY…** in the same dialog sends the cut, with what you want done, to
  the agent; its edit opens in a tab of its own, and *Take into …* brings it into
  your cut. The agent's edit stage does not read back clips on extra tracks, the
  Inspector's transforms or how the titles look (it draws them with its own presets, or
  as captions); gaps on V1 come back closed up,
  and a sound you unlinked is heard with its picture again (its J/L offset is
  lost). The dialog says when your cut has any of these.

**Render** in the panel makes the film of your cut right there, as a new file
beside the original (`<name>_cut1.mp4`) - picture, dissolves, sound and the
titles as they look in the panel (if a title's font is not on the ComfyUI machine,
another is used and the render says so). To have the agent take it further, tell it to
render your cut: it loads the file and renders that, rather than its own version. On the next pipeline turn it is also told by
itself that you changed the cut. A cut you
started in the panel from nothing is saved under `edits/` in the output folder;
name that file to the agent the same way.

**Having the agent change your cut.** With a cut open in the Edit panel you can
ask the agent to change it directly: *"lay the voice-over into the edit"*, *"put
the music under shots 3 to 5"*, *"trim the last shot by a second"*, *"take clip 4
out"*. It reads the cut and changes it (`edit_cut`): sound placed at a time goes on
A2 and further sound tracks, pictures on V2 and up, and V1 shots are trimmed or
taken out with the rest moving up. A voice-over can be laid line by line, each
piece at its own time. The change is saved and shows in the open panel at once;
`Ctrl+Z` undoes it. If you had unsaved changes, they are one `Ctrl+Z` back.

**Paint: a picture in layers.** The viewer has a small picture editor: right-click a
picture in the history or the file browser and choose **Edit in Paint**, or open
**Paint ▸ Open picture…** on the viewer's bar. The picture opens in a tab of its own
with **Layers** and **Properties** panels beside it: layers with blend modes, opacity
and masks, adjustment layers (levels, curves, hue / saturation, exposure, grade, invert,
threshold), a brush and eraser, selections (rectangle, ellipse, lasso, magic wand),
fill, crop, text, blur and sharpen. Everything is undone with `Ctrl+Z`.

- **Save** (`Ctrl+S`) keeps it as an `.ora` (Krita and GIMP open it too), as the next
  version in the shot's `paint` folder, or under `imageviewer/paint/` in the output folder.
  **Export…** writes a PNG, JPEG, WebP, TIFF or a layered **PSD** for Photoshop (an
  adjustment layer is merged into what is under it there; the export says so).
- **Generate** (in Properties, or the Generate menu) asks agentY to make the pixels:
  *generative fill* makes what you type inside the selection, *remove object* fills it
  as if nothing was there, *remove background* adds a mask, *select subject* selects it,
  *extend* makes the canvas larger and fills the border, *upscale* adds detail. The
  result comes back as a new layer masked to the selection, so you can paint the mask,
  lower its opacity or delete it. *Fill around* and a plain extend or upscale work at
  once, without the agent.
- You can also ask the agent directly: *"put the logo in the top right corner"*,
  *"make the sky warmer"*, *"add the title"*. It changes the picture open in Paint
  (`edit_image`); the change shows at once and `Ctrl+Z` undoes it. Save your own
  changes first: the agent will not change a picture with unsaved changes.

**Recreating shots with changes.** Select the shots to change: click one,
`Ctrl`+click to add or remove one, and `Shift`+click to take a range on a track.
Then right-click them and choose **Recreate with changes…**, and say what should
change (*"warmer light, less grain"*, *"two seconds longer"*, *"another take"*).
You can also type it in the chat while they are selected. agentY then makes those
shots again with only that change. Everything else stays exactly as it was:
model, LoRAs, size, steps and sampler, and the seed too unless you ask for a new
one.

- Before anything runs, agentY lists in the chat what changes for each shot, what
  stays, and what it costs. A paid model asks for your go-ahead first, as usual.
- Each new shot is saved beside its original as the next version
  (`shot_03_v002.png`, or in the next `v###` folder of a project). Nothing is
  overwritten.
- The new version replaces the clip in your cut as a **take**. The clip shows its
  version (**v2**), and right-clicking it gives **Takes ▸**: switch back to the
  original, or between versions, at any time (`Ctrl+Z` undoes a switch).
  **Retime to fit** plays a take of a different length at the speed that fills
  the clip; otherwise the clip is shortened to the take. Edits you have not saved
  yet are kept.
- This works for every file agentY or the ComfyUI Image Viewer's Send node made from now
  on: each one keeps the graph that made it, in two small files in the
  `agent_metadata` folder beside it (`<file>.agenty.json` and
  `<file>.prov.json.gz`), with API keys left out. Files saved before 1.18 have
  them right next to the file, and those still work. If you move a file by hand,
  move its two files in `agent_metadata` with it. An
  older file can still be recreated if ComfyUI embedded its graph (PNG files
  saved by ComfyUI's Save node, videos from Save Video / Video Combine). A file
  with neither is named as one that can't be recreated exactly, and the other
  shots go ahead.

### The run ledger: what is already settled

A pipeline runs over many turns, and with branches in several conversations. So
that nothing settled gets lost on the way, agentY itself keeps a record of the
run — the **ledger** — and gives it to the agent on every turn:

- **One entry per stage:** not done yet, done, waiting for you, or approved; which
  round it is on; the files it made, and exactly which ones you approved to go
  on.
- **Written by agentY, not by the agent.** An entry changes when a stage actually
  runs, when a review stop is raised, and when you answer it. The agent is told
  the ledger outranks its own memory of the conversation.
- **Kept with the lead conversation.** Branches read and write the same record,
  and it survives a restart.
- **Written results are files.** A screenplay or shot list is saved once per
  round — `<Sequence>/<Shot>/text/<shot>_v003_<name>.md` when a sequence and shot
  are set, otherwise in the agent's notes folder — and the ledger names the file.
- **Edits are noticed.** If you change something an approved stage reads (its
  directive, a wired reference, an upstream result), that stage is marked as
  *inputs changed since*, and the agent asks before relying on it or redoing it.

### Letting the agent build the pipeline

You can ask for the pipeline instead of drawing it: *"build me a pipeline that
writes a short story, lets me approve it, then makes one reference per character
and one per location in parallel"*. The agent plans the stages in the chat,
places the nodes and the wires, and stops. Nothing runs until you press **agentY
hooks**, so you can read and change what it built first.

The same goes for changing one: if you alter the approach mid-run (*"one master
image, then derive the others from it"*), the agent proposes the new chain and
rebuilds the canvas on your go, rather than pushing the new idea through stages
that no longer describe it.

---

## Working on your canvas

**What the agent sees.** By default only the nodes you have **selected**. Turn on
`canvas_full_graph` to let it read and edit the whole open workflow without a
selection (costs some tokens every turn). It only works on the **active** workflow
tab, and editing never queues the graph.

**Changing a setting by asking.** *"Turn QA off"*, *"stop putting workflows on my
canvas"*. The agent can change a short list of behaviour switches (autograph,
full-graph, QA limits, memory, auto-update, history window). Models, folders, URLs
and keys stay in the Settings dialog.

**Filling an unwired slot.** *"Run those again with the photo I just gave you as a
reference."* The agent adds a loader and wires it into the empty input for that run
only. Your canvas is not changed.

**Screenshots.** *"Send me a screenshot of my workflow."* It is your canvas as you
arranged it, cropped to the graph. Very large graphs come back as an overview
without labels; select a part to get it readable. The ComfyUI tab must be open.

![A workflow photographed by `screenshot_canvas`](images/canvas-screenshot.png)

### Tidying the canvas: layout, groups, saving

> *"This graph is a mess - tidy it and put it in groups."*

The agent can lay a graph out so nothing overlaps and the data flows left to right
(**arrange**), split it into chunks and draw them as named, coloured groups
(**group**), rename the groups you already have, and save the workflow. It follows
the `canvas-layout` skill: a chunk is one step you can name and skip (load models,
prompt, sampling, decode and save, a hook stage), groups are named by what they
produce rather than by node class, and the same kind of chunk is always the same
colour. A graph with two generating stages gets its chunks per stage. Groups you
drew yourself are not renamed or recoloured unless you ask.

- Arranging **moves your nodes**, so on a layout you made by hand ask for it
  explicitly; everything is undone with **Ctrl+Z**, and nothing is rewired.
- *"Which groups would you make?"* gets a proposal and changes nothing.
- *"Save it as `portrait_upscale`."* saves a workflow that has never been saved
  under that name. It never replaces another workflow's file; saving over the file
  the tab already has needs you to say so (*"yes, overwrite it"*).

### Loops: keep trying until it's right

> *"Change the prompt until the woman's position matches the original frame."*

The agent runs **your** graph, judges the output against your condition, rewrites
one value and runs again, until the condition is met.

- The condition must be visible in the picture.
- One value changes — by default the positive prompt. Never the checkpoint, sampler
  or seed.
- `Settings ▸ refine ▸ max_runs` (default 4) caps the runs.
- Type anything to stop it after the current run.
- The graph needs a saver that writes to ComfyUI's **output** folder.

It reports every run: what was tried and what the judge objected to.

---

## Checking outputs (QA)

QA only runs when you give it a **briefing**. A briefing is:

- **controls** — measurable requirements: ratio, resolution, sharpness, grain,
  clipping, likeness;
- **criteria** — one checkable statement per line, for what needs judgement;
- **references** — images the output should match.

A separate **QA agent** checks every image and video a run produced and reports
pass / fail / n/a per criterion. Measurable things (dimensions, ratio, duration,
fps, sharpness, grain, exposure) are **computed from the file**, not judged by the
model. Give it a strong vision model (the **QA judge** tier).

### The `agentY review` node as a QA briefing

Set an [`agentY review`](#review-a-person-or-the-qa-agent) node's **`reviewer`**
to **agent** and it is the QA briefing for the stage before it on the execution
wire. The measured checks appear on the node (they are hidden for a human
reviewer, where nothing would enforce them).

![The agentY review node as a QA briefing, with a reference wired in](images/qa-briefing-node.png)

| input | means | wire in |
|---|---|---|
| **`exec`** | which stage it judges | the stage before it. Off the wire and with nothing in `anchor`, it judges everything the run produces |
| **`anchor`** | what to assess, when it is not simply that stage | a hook's `out`, an IMAGE, a collector, a path |
| **`reference`** | what to compare against | mood boards, grade stills, character sheets |

| control | what it does |
|---|---|
| `aspect_ratio` | compared with the real dimensions (1312x736 counts as 16:9) |
| `resolution` | minimum short side |
| `sharpness` | fails a soft render; shallow depth of field still passes |
| `grain` | fails visible grain |
| `no_clipping` | fails more than 2% pure white or black pixels |
| `no_black_frames` / `no_stalled_motion` | video only |
| `likeness` | see below |
| `retries` | this briefing's retry budget |

`notes` holds the criteria that need judgement. A control left on `any` is not
checked. Several agent reviews on one graph combine.

### Does it match the reference?

`likeness` turns "must match the reference" into a measured score:

- **face** — a face embedding compared with every image wired into `reference`;
- **subject** — a perceptual score for a place, product or grade.

For video the best frame counts. If no comparison is possible (no face found), the
written criterion goes to the QA model instead. The first use downloads about
3.6 GB of models into `models/`; they run on the CPU.

### Which of these is best?

Besides pass/fail there is a **quality score** (0–1) from the same measurements.
It only orders outputs — you see it at a review stop — and never decides anything.

Your review choices are recorded as preferences. After a dozen or so,
`scripts/fit_fitness_weights.py --write` fits the score to your taste, and only
installs the result if it beats the defaults.

### One briefing per stage

Put an agent review after a stage on the execution wire, or wire the stage into
its `anchor`, and it checks only what that stage produces. Anything from the
stage works as an anchor: the hook's `out`, an IMAGE, its save node.

- An agent review on no wire applies to every stage — use it for house rules.
- Where two disagree, the one naming the stage wins.
- A stage no agent review covers is not checked.
- A collector, `LoadImage` or path in `judge` adds those files to what is checked.

### Other ways to write a briefing

- **A named file** — `config/qa/<name>.md`, with images in `<name>.refs/`.
- **`/qa` in chat:**

  ```
  /qa                                      show what's active
  /qa house-style                          use a named briefing
  /qa no text anywhere, warm skin tones    use this as the criteria
  /qa off                                  clear it
  ```

A canvas agent review wins over the thread's `/qa`. Either can cite a file with `@name`.

### It fixes the shape rather than re-rolling

If the briefing says 16:9 and the graph says 1024x1024, agentY sets the size
**before the run**, on the node where the picture is made (never a later resize):

```
📐 Fitted to your briefing — node 1 (EmptyLatentImage): 1024x1024 -> 1920x1080
```

- It works on a copy; your workflow is untouched.
- On a node with a size menu it picks the cheapest option that qualifies.
- A size that is already within tolerance, or a wired input, is left alone.
- If the model can't make that shape, or nothing in the graph sets it, it says so
  and **does not retry**.

### What happens on a failure

Failing outputs are still delivered. With `max_retries = 1` (default) a failing
output is re-generated once, with a new seed and a prompt rewritten for the
criteria it missed. `0` reports and stops.

Say more in the briefing itself:

| you write | what happens |
|---|---|
| `retry: 3` | this briefing's own budget |
| `retry: hook 5` | hook 5 produces new values for the variants that failed |
| `re-run hook 5 x2` | both |

When a run made several outputs, the set is also judged together (one grade,
consistent characters, no near-duplicates).

Other settings under **Settings ▸ qa**: `enabled`, `max_outputs` (how many outputs
are checked), `max_references`, `video_frames`, `briefing_dir`.

---

## The agentY python node & collectors

- **`agentY python`** — runs a Python snippet as a node. Write it yourself or ask
  the agent for one. Inputs arrive as `in0`, `in1`, …; set `outputs = [...]`;
  `save_image(image, "name.png")` writes an image.
  ⚠️ It executes arbitrary Python whenever the graph runs. Don't run workflows
  containing it from untrusted sources. `AGENTY_PYTHON_NODE_DISABLED=1` disables it.
- **`agentY collector`** — a list of files on disk (images and video) handed to the
  agent or the graph. Outputs: `images`, `videos`, `paths`. Type `#` to pick from
  tags and remembered references.
- **`agentY load item`** — loads one entry from [project memory](#memory): an
  image, a clip or a text.
- **`agentY expand image batch`** — splits a batch into `image_1` … `image_8`. Use
  it between a collector and a model node with numbered image slots; wired
  directly, such a slot takes only the first image.

---

## Slack: a second way in

Off by default. Turned on, every turn is mirrored to your Slack DM as it runs, and
a DM back drives the same conversation. You can send images and video as inputs,
and ask the agent to send you files. Setup: [docs/setup/slack.md](setup/slack.md).

---

## Settings & secrets

ComfyUI **Settings → agentY → Open agentY Settings…**

![agentY application settings](images/settings.png)

- **Viewers** — message log, long-term memory, project memory, token usage.
- **Authentication (.env)** — API keys. A stored key shows as dots and is never
  sent to the browser; type over it to replace it.
- **Application settings** — Models, Connections, Canvas, Output checks, Slack,
  Updates. **Show advanced settings** adds the rest.
- **Costs & MCP servers** — model prices and [MCP servers](#mcp-servers).

Changed values are saved to `config/settings.local.json`; the defaults in
`config/settings.default.toml` are never edited.

### Load & save nodes

Out of the box the viewer ([above](#the-comfyui-image-viewer-tag-approve-find)) saves
images, videos and 3D files; ComfyUI without it keeps each workflow's own save node.

**Settings ▸ Load & save nodes** picks, for images, videos, audio and 3D models,
which node loads a file and which node saves one. Each dropdown lists what this ComfyUI has,
including the viewer's **Send to Image Viewer**.

- **save with** — replaces the save node a workflow was built with, keeping its
  input and file name. Only when the chosen node can take the same connection:
  a saver for `VIDEO` is not put where frames (`IMAGE`) were being saved.
- **load with** — the node results are dropped onto the canvas with, and the one
  the agent builds when it wires a file in. The built-in loaders stay as fallback.
- **Automatic** leaves things as they were: the workflow's own save node, and the
  first loader installed (the path loaders of Video Helper Suite first).
- **Audio and 3D results** are only placed on the canvas once you choose a loader
  for them; on Automatic they are named in the chat.
- **Videos — save as** (with *Send to Image Viewer* as the video save node): a
  video file, or an **image sequence** in the format you pick, named
  `prefix.1001.exr`. The workflow's frame rate is carried over.
- **For one request, just say it:** *"save this one as an EXR sequence starting at
  frame 1"*, *"write it at 16 fps"*. The agent sees the save node and its options
  in the workflow it built and sets them before running; what you ask for beats
  the setting.
- **3D:** a save node that takes files only (*Save 3D (Advanced)*) is not put where
  a mesh was being saved; *Save 3D Model* and *Send to Image Viewer* take both.

### Choosing models

A model value is `"provider,model"`. Providers: `claude`, `ollama`, `dashscope`
(Qwen), `openai`, `google`. Only providers whose key is set are offered.

You set a few **tiers**; every role inherits from one:

| tier | used for |
|---|---|
| **Orchestrator** | drives every turn |
| **Lead** | the lead of a shot sequence (blank = Orchestrator) |
| **Research & assembly** | finding templates, building and repairing workflows |
| **Fast utility** | lookups, web search, planning, small helpers |
| **Vision** | reading the images and video you provide |
| **QA judge** | grading finished outputs |
| **Coder** | scripts and custom nodes |

- **Per-role overrides** — only when one job needs a different model than its tier.
- **💭 Reasoning** — per tier. Better decisions, slower, more tokens.
- **Order of precedence:** CLI flag → environment variable → role override → tier →
  default.
- A switch (picker, `/switch_model`, or Settings) applies without a restart, after
  the running turn.

```
/switch_model orchestrator claude,claude-opus-4-8
```

- **Escalate when stuck** (Settings ▸ Models, off by default). When a turn goes in
  circles (the agent repeats a call that the repeat guard refuses, several tool
  calls in a row fail, or one turn makes very many tool calls), the conversation
  moves to the **escalation model** by itself, and the agent tells you. It happens
  once per conversation, and the conversation stays on that model until it ends
  (or you ask the agent to go back to the default model). A model that is not
  available, or a text-only one while the conversation holds images, changes
  nothing. Thresholds: `llm.routing.escalation.after_errors` and
  `after_tool_calls` (0 turns that signal off).

---

## MCP servers

agentY can use tools from external **MCP** servers. Manage them under
**Settings ▸ Costs & MCP servers**; they are stored in `config/mcp.json`.

For **Higgsfield**, choose **Add from presets… ▸ Higgsfield ▸ Add & connect**
and sign in in your browser. No API key is required.

For another server with browser sign-in, choose **+ Custom connector**, enter
a name and the server URL (for example `mcp.higgsfield.ai/mcp`), then click
**Add & connect**. This saves the connector immediately. If sign-in is
interrupted, click **Authorize…** on the saved server. Restart the agent to
load the tools.

**Adding a command, JSON config or API-key server**

1. **+ Add MCP server** and paste the server's address, its start command, or its
   JSON config.
2. **Add.** Keys in what you pasted are moved to `.env`.
3. **Test** — connects once and lists the tools. Add a key or use **Browser
   sign-in** if it asks.
4. **Save.** The server is available after the next agent start (a server the
   agent added is connected at once).

**Asking the agent:** say "install the X MCP" (and give the command, address or
README JSON if you have it). The agent calls `add_mcp_server`, which shows you in
the chat exactly what will run — command, arguments, the names of any keys — and
waits for your **Allow**. It is asked every time; "allow for this session" never
covers it, and with no agentY panel open the answer is no. After you allow it,
the server is tested, and only if it starts is it saved to `config/mcp.json`
(keys go to `.env`). Its tools work in the same conversation, no restart.
`npx`/`uvx` packages are pinned to their current version. An MCP server runs code
with your user's permissions, so approve only ones you trust.

**Bundles (`.mcpb`):** **Install bundle…**, choose the file, check the command it
will run, fill in its settings, **Install**, **Test**, **Save**. A bundle is code
that runs on your machine — install only ones you trust.

**OAuth servers** (Magnific ships preconfigured): click **Authorize…**, sign in,
restart the agent.

A Magnific creation the agent started is downloaded and dropped onto the canvas
when it is ready. What Magnific says of it (prompt, model, the provider behind it,
credits, its Magnific link) is kept in its `agent_metadata/<file>.agenty.json`,
tagged `magnific` and the model, so the viewer's Dependencies tab can show where it
came from. Files you download from Magnific yourself are recognised there too: by
the model their content credentials (C2PA) name, and by "magnific" in their name.

**Remotion** (motion-graphics video): ask the agent to make a Remotion video; its
`remotion` skill offers to install the `remotion-mcp` server (the shell sandbox has
no Node, so the server is what runs `npm` and renders).

Tools load on demand: the agent knows every server's tool names and loads a
server's tools the first time a conversation needs them. `mcp_tools_on_demand =
false` loads everything up front.

---

## Token usage & cost

**Viewers ▸ Token usage…** (or `/costs`) shows tokens, cache hits and
estimated cost per model, filterable by time and model. Prices come from the
built-in table, overridden by the ones you enter under **Model pricing**.

![Token usage overview](images/token-usage.png)

**Reported or estimated.** Most providers (Anthropic, OpenAI, Gemini, DashScope)
return token counts only, so their cost is *estimated*: tokens, with cached
input at the provider's cache rate, times the price table. A provider that states
the cost of each call (OpenRouter's `usage.cost`, when it is the endpoint behind
`openai`) is used as-is and marked *reported*. The overview has a **Source**
column per model and labels the cost tile accordingly (`reported`, `estimated`,
`mixed`, or `free` for local models). The token log carries the same mark
(`src=reported dcost=...`).

**Cross-check with the provider's books (optional).** Set `[costs] reconcile =
true` and put an *admin* key in `.env` (`ANTHROPIC_ADMIN_KEY`,
`OPENAI_ADMIN_KEY`; a normal API key cannot read billing). The overview then
shows each provider's own total for the period. It is read-only and free, but it
covers the whole organisation, not only agentY, so it is a sanity check and is
never added to the figures. Google (billing export to BigQuery only) and
DashScope (Alibaba Cloud billing API, needs Alibaba AccessKeys) have no API a
plain key can call, so they stay estimates.

---

## Memory

- **Conversations** are stored in `memory/conversations.sqlite` and survive a
  restart, including what the agent was working on.
- **Long-term memory** is a local index (`memory/agenty_memory.faiss`) the agent
  reads and writes across sessions.
- **Project memory** holds named references and facts for the current project.

Browse and edit them under **Settings → agentY → Viewers**.

### Choosing the embedder

Long-term memory needs an embedder — a model that turns text into vectors. Choose
it under **Settings ▸ Models ▸ Memory embedder** (the installer asks too).

| choice | model | needs |
|---|---|---|
| **Local** | `nomic-embed-text` v1.5, built in | nothing (downloads ~130 MB on first use) |
| **Ollama** | `nomic-embed-text` | Ollama running |
| **Alibaba DashScope** | `text-embedding-v4` | `DASHSCOPE_API_KEY` |
| **Google Gemini** | `gemini-embedding-001` | `GEMINI_API_KEY` |
| **OpenAI** | `text-embedding-3-small` | `OPENAI_API_KEY` |

Anthropic has no embedding model. Switching re-embeds your stored memories
automatically; the old index is kept in `memory/backup-embedder-<time>/`.

---

## Custom workflow templates

Register your own workflows so the agent can use them:

```powershell
.\scripts\add_workflow.ps1 path\to\your_workflow_api.json
.\scripts\remove_workflow.ps1 your_workflow_api
```

Or in chat: `/add_workflow <path>`, `/add_workflow canvas <name>` (the open graph),
`/remove_workflow <name>`.

ComfyUI's own templates are synced on every start, so a model ComfyUI ships a
template for is one the agent knows. A custom template with the same name wins.
Turn the sync off with `sync_templates_from_comfyui = false`.

## Finding and fetching model files

Ask in plain words: *"do I have the LTX-2.5 text encoder?"*, *"get the models this
workflow needs"*, *"which repos have an fp8 Wan 2.2 VAE?"*. The agent can list
what is installed, read which models a workflow needs, find files on Hugging Face,
and download them into the right ComfyUI folder. A gated repo is named as such,
with the link to accept its terms; set `HF_TOKEN` for those.

## Building a node for a new model

> *"Build me a ComfyUI node for github.com/…"*

For a model that has no ComfyUI node yet (experimental). The coder agent reads the
repo and writes a node pack into `output/custom_nodes/<name>/`.

---

## Troubleshooting

- **"▶ Start server" / can't connect** — the agent isn't running. Start the launcher.
- **"… is not multimodal"** — the Vision or QA judge tier points at a text-only
  model. Pick a vision model in Settings ▸ Models.
- **A setting or button does nothing / 404** — restart the launcher.
- **Canvas nodes look stale after an update** — restart ComfyUI and reload the page.
- **"🚫 … refused this generation on content grounds"** — the provider's filter
  rejected it. agentY retries with a new seed, then shows the provider's message.
- **"No output files found in ComfyUI history"** — your save node must write to
  ComfyUI's output folder.
- **A hook did nothing on Queue Prompt** — by design. Run it with the agentY hooks
  button.
- **Likeness "not measurable"** — it needs a face in both the output and a
  reference image.
- **First QA run with likeness is slow** — it is downloading its models, once.
- **Model switch had no effect** — it waits for the running turn; an environment
  variable (e.g. `ORCHESTRATOR_LLM`) overrides Settings.
