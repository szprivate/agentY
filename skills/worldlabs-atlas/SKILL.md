---
name: worldlabs-atlas
description: Make a 3D scene from a picture or a text prompt with World Labs Atlas (a depth mesh in the picture's camera), grow it with new views, use it as the set for render_camera_move, and render single new views of it from any camera (consistent backgrounds). Use for "turn this image into a 3D world with Atlas / World Labs", "make a courtyard world from a prompt", "extend the scene sideways", "image to Atlas world to camera move to control video", "same room from another angle", "a new shot of this background", "render this view with Atlas", "a full 360 environment", "make a Gaussian splat of this place", "splat from the Atlas views", "explorable 3D scene from this picture", "make a splat in Marble", "Marble world from these images", "make a world with Echo / SpAItial", "a second opinion on the world", "export the splat as SPZ / PLY", "splat to mesh".
allowed-tools: atlas_create_world atlas_expand_world atlas_rebuild_world_mesh atlas_splat_to_mesh atlas_fetch atlas_list atlas_render_view atlas_chisel atlas_chisel_world atlas_open_in_viewer atlas_capture_around atlas_views_to_splat train_splat splat_training_status marble_create_world marble_export echo_create_world echo_export render_camera_move show_in_viewer
---

# World Labs Atlas: picture or prompt -> 3D scene -> camera move

Atlas is not a one-call world generator. It poses pictures (camera + depth) and invents new views
at cameras you choose; the tools here turn the posed depth into one textured mesh (`world.glb`) in
the FIRST picture's camera frame (camera at the origin looking down -Z) - exactly what
`render_camera_move(model=...)` wants. It bills the user's World Labs credits (`WORLDLABS_API_KEY`),
so say what you are about to spend (one call = one task) and do not loop.

1. **Make the scene.** `atlas_create_world(name, image_paths=[...])` for a picture (several only if
   they show the SAME place with overlapping views), or `atlas_create_world(name, prompt=...)` to
   paint one first (wide eye-level view of one place: layout, materials, light; no people, text or
   close-ups). The result lists the `glb` and the saved views under
   `output/3d_scenes/atlas/<name>/`.
2. **Optional: go beyond the picture.** A camera move past the picture's depth shows holes.
   `atlas_expand_world(name, moves=[{"forward":2,"yaw":25},{"forward":4,"right":-1.5}])` has Atlas
   paint those new views (needs real camera translation, not just a turn; a few metres per step,
   at most 8 per call) and adds them to the mesh.
3. **Film it.** `render_camera_move(name="shot1", model="<glb from step 1>", moves=[...])` - the
   moves are relative to the picture's camera (`forward`, `up`, `right` metres; `yaw`, `pitch`,
   `roll` degrees), then follow the `camera-move-control` skill: the clip is the control video for
   LTX 2.5 Layout-to-Render or Wan Fun Control, with the picture as the first frame / look reference.
   `shading: "clay"` gives the layout look.
4. **A new picture of the same place.** `atlas_render_view(world, camera={...}, upscale=0|2|4)` has Atlas
   paint ONE new view (1280x720) from a camera you choose, optionally upscaled with a local ComfyUI
   upscale model. The camera is in the mesh frame (the first picture's camera = origin, looking down -Z):
   a relative move `{"forward":2,"right":-0.5,"yaw":20}`, or absolute `{"position":[x,y,z],"look_at":[x,y,z]}`,
   or a 4x4 `{"matrix": ...}`; add `"fov"` for a different lens. It lands in `renders/` under the world,
   on the canvas and in the viewer. Pass `add_to_world=true` to make the new view part of the mesh, so
   later renders of the same place stay consistent with it. One call = one billed task: do not loop.
   Use it when a scene must stay the same place across shots:
   - the first frame / reference for an image-to-video model from a different angle than the original
     picture (LTX 2.5 i2v, the Layout-To-Render first frame, MiniMax H3 r2v reference);
   - several establishing angles of one set, before the clips are made;
   - upscale 2 or 4 when the picture goes on as a first frame (1280x720 is the model's native size).
5. **Edit a picture, or paint one from a blockout (Atlas Chisel).** `atlas_chisel(prompt, ...)` makes ONE
   1280x720 picture; one call = one billed task.
   - Masked edit: `image_path` (or `world` + `frame`) + `mask_path` + a prompt saying what to do
     ("remove the fence and continue the meadow"). Mask white = change, black = keep (pass
     `mask_white_is="keep"` for the opposite).
   - From depth: `depth_path` = a planar depth pass of a 3D blockout (linear `.exr`, or a log-depth `.png`
     with `z_min` / `z_max`, white nearest, 0 = sky) + a scene prompt, with the camera / `fov` it was
     rendered with. `voxel_size` 0.05 - 0.15 loosens a rough blockout.
   - `style_image` matches a look; with `world` the nearest views go along as context so it stays the
     same place. Output lands in `chisel/` (under the world, or the Atlas root), on the canvas and in the viewer.
   - A whole WORLD from a blockout: `atlas_chisel_world(name, prompt, views)` - 2 - 16 views of the blockout,
     each `{camera_world, fov, depth_path, z_min, z_max}` (cameras in the blockout's space), painted in ONE task
     so they agree; the result is an ordinary Atlas world that opens standing where the blockout is. The user
     usually does this from the viewer (3D › Atlas › "New world from the scene's geometry…"), which renders
     the depth from a ring of cameras itself; point them there rather than building views by hand.
   Keep each camera a believable step (a few metres, under ~60 degrees of turn) from an existing view:
   Atlas invents what no view showed, and a far jump drifts. For a far camera, step there with
   `add_to_world=true` renders, or `atlas_expand_world`.
   Not for a camera MOVE (that is `render_camera_move`, a clip of the mesh), and not when the user only
   wants to look around: that is the viewer.
   **Frames - read this before any absolute camera key.** `forward` / `right` / `up` / `yaw` / `pitch` /
   `roll` are ALWAYS relative to the picture's camera. Absolute `position` + `look_at` keys are read in
   `frame`: `"picture"` = metres from the picture camera (it is the origin, looking down -Z, Y up),
   `"world"` = the scene's own coordinates. For a mesh (`world.glb`, MoGe, SHARP) the two are the same. A
   trained Gaussian splat lives in the Atlas world's absolute frame, where the picture camera stands at
   about y = 1.01, NOT at the origin: so for a splat name the `frame` (it is refused otherwise), or use
   relative moves. The result echoes the resolved `keys`, the `picture_camera` and the `scene_bounds`
   (floor, top, box): read them. A path under the floor, outside the room or looking at nothing is
   refused with the numbers (`camera_outside_scene`) instead of rendered - fix the keys, do not pass
   `check=False`. Splat fly-through, room, picture camera at y = 1.01: relative
   `render_camera_move(name, model="<splat>.ply", moves=[{"t":0},{"t":4.5,"forward":2.2,"right":0.4,"up":-0.3}])`
   or absolute in the splat's coordinates `frame="world"`, `moves=[{"t":0,"position":[-0.1,0.71,-0.4],
   "look_at":[-0.2,0.71,-2.4]},{"t":4.5,"position":[0.45,0.79,-2.3],"look_at":[1.2,0.79,-4.15]}]` (eye height
   ~0.7-0.8, the room's floor at 0). Look at the viewer's own coordinates before inventing keys.
5. **Let the user pick the camera.** `atlas_open_in_viewer(world)` opens the world in the viewer's 3D view,
   looking through a 16:9 camera at the first picture's viewpoint. The user navigates (Alt + mouse) and
   presses **Render with Atlas** in the Previz panel (upscale choice, "add to world"); the picture lands in
   the viewer and as a loader node on the canvas. Tell them that; do not render on their behalf.
6. `show_in_viewer` on the glb only when the user wants to look at it.
7. **A full 360 environment / a Gaussian splat.** Capture, then let World Labs build the splat:
   - `atlas_capture_around(world, prompt=...)` has Atlas paint the place ALL ROUND (about 40 views: a ring
     outwards from the middle, then ceiling and floor; 5-6 billed tasks, a few minutes). It grows outwards
     from the picture, so the unseen sides stay consistent. People in the picture get repeated all round:
     for an empty place remove them from the picture FIRST (a local image edit, e.g. Qwen-Image-Edit 2511),
     make the world from the edited picture, and say "no people" in `prompt`. `center` / `radius` for a
     place that is not a room-sized space in front of the picture.
   - **Preferred:** `atlas_views_to_splat(world, dry_run=true)` first: it checks the views against each other
     (depth reprojection; a generated view that moved a table or invented a coat is left out), lists the views
     it would send and the price. Say the price, then `atlas_views_to_splat(world, confirm_cost=true)`: World
     Labs reconstructs the splat from the posed views and refines it (`posedImages2Splats`): 5,000 credits
     (US$ 5) refined, 500 (US$ 0.50) with `refine=false` for a quick draft; failed runs are free; 10-20 min.
     8-16 well-spread, overlapping views is World Labs' starting point for one room; floor and the sides you
     will look at must be covered. `frames="0-24,35"` / `exclude="33"` pick views by hand; `masks=<folder of
     mask_NNN.png>` leaves parts out (e.g. the view through a window, to put another background behind it).
     Files: `<world>/splats/<name>.spz` (Atlas world frame, Y up) and `<name>.ply` (Y down, what the viewer
     and `render_camera_move` load); it opens in the viewer. On `timeout`: `atlas_fetch(operation_id)`.
     One splat job per request: do not resubmit to compare unless the user asks. The view through windows and
     open doors comes out as haze: for a clean outside, mask the openings and put a background behind them.
   - **Local fallback** (no credits, or the user wants it local): `train_splat(world)` trains with Brush on the
     local GPU: ~2 min for `steps=3000` (a quick look), 10-30 min for the default 30000. It frees ComfyUI's
     VRAM first, cleans floaters, saves a standard 3DGS `.ply` (+ a colour-only `_lite.ply`) and opens it in
     the viewer. It returns `"running"` when it takes longer than `wait_s`: tell the user, then
     `splat_training_status(name, wait_s=...)` finishes it. Do not start it twice. It keeps every view it is
     given: leave out the ones `atlas_views_to_splat(dry_run=true)` reports as disagreeing.
   - **From the user's own pictures** (photos or film frames, no world): `train_splat(source=<Dataset name or
     picture folder>)` finds the cameras with COLMAP first (status `stage` "posing", minutes on the CPU), then
     trains. Needs 8+ overlapping pictures, better 40-200, all round the subject. The user can also start it in
     the viewer's 3D space: World > Train Gaussian splat…
   A splat from the first picture alone (or a few views) is a flat shell: capture first.

Other tools: `atlas_rebuild_world_mesh` (free, offline: finer/lighter mesh, cut the sky with
`max_depth`), `atlas_splat_to_mesh` (a Marble world name, a `.spz` or a `.ply` -> GLB), `atlas_list` (scenes here, or the
project's API jobs), `atlas_fetch(operation_id)` (it also finishes a timed-out `atlas_render_view`: download, upscale, publish).

Errors (`error_kind`): `timeout` -> call `atlas_fetch` with the `operation_id`, do not resubmit;
`balance` / `spend_limit` -> tell the user to add credits / raise the limit on the World Labs
platform; `not_found` -> the task is a beta entitlement the account lacks; `content_refusal` ->
change the prompt or picture, a retry is declined again; `auth` / `scope` -> the key is missing or
needs scopes tasks.create, operations.read, assets.create, assets.read; `rate_limit` -> wait.

Upscale errors do not lose the render: the 1280x720 picture is saved and the result carries `upscale_error`
(ComfyUI down, or no model in `models/upscale_models`); say so and offer to retry with `upscale_model=...`.

## Marble or Atlas or Echo or Brush? (a splat world)

World Labs has two services, with their own keys and credits. Pick by what the user needs:

- **Atlas** (everything above): exact camera views, painting the view you look through, growing a world
  view by view, a depth mesh for `render_camera_move`.
- **Marble** (`marble_create_world`, `marble_export`): a READY navigable Gaussian-splat world from one
  to four pictures, no training: SPZ (full ~2M splats, 500k, 100k), PLY, a collider mesh, a panorama.
  Use it for "give me a splat of this", an export for another app, or a splat to turn into a mesh.
  It invents what the pictures do not show on its own: you cannot aim cameras at it.
- **Echo** (`echo_create_world`, `echo_export`): SpAItial's world generator - the SECOND one, not World Labs:
  a ready splat world from ONE picture, a 360 panorama or a text prompt (never words beside a picture), with
  a mesh / simplified mesh / floorplan export. Use it when the user asks for Echo / SpAItial, wants another
  generator's take on a place, or wants a mesh export without World Labs. See "Echo steps" below.
- **Atlas splat** (`atlas_capture_around` + `atlas_views_to_splat`): a splat that stays faithful to the views
  we hold (cameras we chose, views we checked): World Labs builds and refines it (US$ 5, or 0.50 as a draft).
  The default for a splat of an Atlas world.
- **Brush** (`train_splat`): the same views trained on the local GPU (no credits, lower quality), or real
  photos / a COLMAP / Nerfstudio capture set that is not an Atlas world.

**The hosted World Labs MCP** (`https://api.atlas-beta.worldlabs.ai/mcp`, the `worldlabs` preset in agentY's MCP
settings; World Labs account sign-in, no API key) only estimates a camera and depth from ONE picture
(`list_projects`, `import_image`, `create_image_upload`, `estimate_camera_depth`, `get_operation`, `get_asset`).
That is `atlas_create_world` without the mesh: use our tools for anything that builds or keeps a world (meshes,
new views, capture, splats, Marble). The hosted MCP suits a client that has no agentY tools, or a quick
camera/depth estimate in the user's own World Labs project.

Marble steps:
1. **Price it first, say the price, then run it.** One call = one world, ~5 minutes, billed to the World API
   balance (1,250 credits per US$): marble-1.1 1,600 credits (US$ 1.3), marble-1.1-plus (default, the newest;
   there is no "Marble 2" in this API) 1,600 to 3,100 (up to US$ 2.5), marble-1.0-draft 150-250 for a quick
   look. `marble_create_world(..., dry_run=true)` prints the request and the price and spends nothing.
   Do not loop and do not re-run to compare unless asked.
2. **From an Atlas world:** `marble_create_world(name="room_marble", atlas_world="room")` takes up to 4
   posed views spread round the compass (azimuths worked out from their cameras; 8 with
   `reconstruct_images=true`, which stays closer to the pictures). From pictures:
   `marble_create_world(name, images=[...])` (several only if they show the SAME place; `azimuths=[0,180]`
   if you know where each looks: 0 front, 90 right, 180 back, 270 left). A `prompt` is optional.
3. **Files** land in `output/3d_scenes/marble/<name>/` (`world.json`, `splat_full_res.spz`, thumbnail) and
   the splat opens in the viewer. `marble_export(name, format="ply"|"spz", resolution="full"|"500k"|"100k",
   collider_mesh=true)` fetches more of it (free; PLY comes from World Labs, else it is converted here;
   `metric=true` gives metres with the floor at y = 0). It also collects a creation that timed out.
4. **A mesh:** `atlas_splat_to_mesh(splat_path="<marble world name>")` (also a `.spz` or a `.ply` path) ->
   `mesh.glb` in the same folder. Billed to the Atlas credits.
5. **Axes:** files are raw OpenCV (x right, y DOWN, z forward) - the same Y-down frame as `train_splat`'s
   `.ply`; the viewer turns it upright. Scale is not metres (see `semantics`). For an OpenGL tool negate Y and Z.

Marble errors: `auth` -> the Marble API needs its OWN key, `WLT_MARBLE_API_KEY` (the Atlas key is refused
with 401); `balance` -> credits at platform.worldlabs.ai/billing; `content_refusal` -> change the
picture / prompt; `timeout` -> `marble_export(name)` collects it, do not resubmit.

Echo steps (SpAItial, key `SPAITIAL_API_KEY` from developers.spaitial.ai; its own credits, 1 credit = US$ 0.01):
1. **Price it first, say the price, then run it.** echo-2 (default) 160 credits = US$ 1.60, about 8 minutes;
   echo-hq 800 credits = US$ 8, about an hour. `echo_create_world(..., dry_run=true)` shows the request and the
   price (from SpAItial's model list when it gives one) and spends nothing. One call = one world: do not loop.
2. `echo_create_world(name, image=<path or https url>)` or `echo_create_world(name, prompt="...")`; a 360
   equirectangular picture with `is_pano="true"`. `mesh="mesh"` (full .ply) or `"mesh-simplified"` also asks
   for a mesh (SpAItial's docs give exports no price: say so).
3. **Files** land in `output/3d_scenes/echo/<name>/` (`world.json`, `splat.spz`, thumbnail, panorama, the mesh)
   and the splat opens in the viewer. `echo_export(name, what="mesh" | "mesh-simplified" | "floorplan")` gets
   more, and collects a creation that timed out (do not resubmit).
4. The user can also start one without you: the viewer's 3D space, Atlas menu > "New Echo world…" (the New
   world dialog with Engine: Echo).

Echo errors: `auth` -> SPAITIAL_API_KEY in Settings > API keys; `balance` -> credits at developers.spaitial.ai;
`scope` -> the key may not use that model (echo-hq may need to be granted); `content_refusal` -> SpAItial's
moderation declined it, change the picture / prompt; `timeout` -> `echo_export(name)` collects it.
