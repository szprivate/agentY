# Farm: rented GPUs for ComfyUI renders

The viewer's Farm space renders a workflow on GPUs you rent from vast.ai or RunPod, or on any ComfyUI you can reach
by address. ComfyUI runs the queue even when the agentY server is stopped. The agent uses the same queue
through `/agentY/pool`. Click **Farm** in the lower bar to open it. All Farm tabs share machines, jobs and limits.

On linked installations ComfyUI uses the existing agentY project folder for `.cache/gpu_pool.json`, `.env` and
`config/farm_models.json`. Set `AGENTY_ROOT` to choose that folder explicitly. Standalone installations use
`imageviewer` under the ComfyUI user directory. Restart both processes after updating from a host-managed Farm
so that only ComfyUI runs the scheduler.

## Setup

1. **Key.** Settings > Add API key > *vast.ai (Farm GPUs)* or *RunPod (Farm GPUs)*. The server URL is already filled
   in. Alternatively set `VAST_API_KEY` or `RUNPOD_API_KEY` in ComfyUI’s environment. Restart ComfyUI after changing keys.
2. **Machine image.** Farm > Setup > Machine image defaults to `ghcr.io/szprivate/agenty-farm:latest`, built from
   `deploy/farm-image` by the *Farm image* GitHub workflow on every change there. GitHub publishes a new package as
   private: set it to public once (GitHub > your profile > Packages > agenty-farm > Package settings > Change
   visibility), or the providers cannot pull it.
3. **Limits.** Daily cap, most per hour, idle stop. Open Farm after restarting ComfyUI to resume monitoring. Machines
   left running while ComfyUI is stopped keep billing.

## What happens on a render

- **Inputs**: each file from the ComfyUI input folder that a `Load…` node names is uploaded to the machine (once per machine, again when it changes).
- **Models**: the machine starts with none. Before a render the farm lists the model files the workflow needs that
  the machine lacks and asks it to download them (the image's `agenty_farm_helper` node). The task shows
  *getting models* with progress. A machine keeps what it downloaded for its next renders.
- **Outputs**: saved images, videos, audio and 3D files are downloaded to `farm/<job>/` under the ComfyUI output directory and appear in Viewer History.

### Where a model is downloaded from

In this order:

1. `config/farm_models.json` (yours):

   ```json
   {"models": {"loras/my_style.safetensors": "https://huggingface.co/me/loras/resolve/main/my_style.safetensors"},
    "repos": ["me/my-models"]}
   ```

   `models` maps `folder/name` to an address; `repos` are extra Hugging Face repos searched by file name.
2. The addresses the workflow carries: ComfyUI's templates list one per loader node.
3. The Comfy-Org repos on Hugging Face (`Comfy-Org/MOSS-Image`, `Comfy-Org/Z-Image-Turbo`, ...), whose folders match
   ComfyUI's model folders. Their file lists are read once a day.

A model none of these knows fails the render with its name, so you can add it to `config/farm_models.json`.
Gated Hugging Face repos need `HF_TOKEN` on the machine.

## Keeping models between machines

Without storage, every new machine downloads its models again: that is billed GPU time while it waits, and some
vast.ai hosts also charge for download traffic. With **Farm > Setup > Keep models on storage** on, machines are
rented with provider storage and the farm image keeps the models there (`FARM_MODELS_DIR`):

- **vast.ai volumes live on one physical machine.** Renting an offer on a machine that has one of your volumes
  attaches it, and the models are there at once; such offers are listed first and marked. Renting anywhere else
  makes a new volume of *Volume size* on that machine (when it sells storage), so a second machine starts empty
  again. A volume's size cannot be changed later. It costs storage while no instance runs.
- **RunPod network volumes belong to a data centre** (the first EU one when *EU machines only* is on). The pod is
  placed in the volume's data centre, so any GPU there finds the models. A network volume can grow, not shrink;
  RunPod charges about $0.07 per GB a month.

**Farm > Storage** lists the volumes with their size, cost, which models are on them and which machines use them.
It makes a volume by hand (vast.ai: from a storage offer, which fixes the machine; RunPod: in a data centre), grows
a RunPod one and deletes one no machine uses.

## The machine's token

Every rented machine gets its own token, and the farm image answers only requests that carry it. *Open ComfyUI* on
a machine card opens it with the token. A machine added by address uses the token you give it, if any.

## Gaussian splats

The farm image also carries Brush (v0.3.0, Apache-2.0) and the Vulkan loader, so a Gaussian splat can train on a
rented GPU: "Train on: Farm" in the 3D space's Train Gaussian splat dialog, or the agent's `train_splat` with
`on_farm`. The cameras are found on your computer first (CPU); then the pictures (about 0.3 MB each at 1600 px) go
to the cheapest ready machine that has nothing to do, Brush trains there, and the splat is downloaded back. While
it trains the machine takes no renders and is not stopped as idle. Stop in the dialog stops Brush on the machine.

* A machine must be **ready** in the Farm space first; the training does not rent one.
* Machines rented before this image change have no Brush: rent a new one.
* Brush reaches the GPU through Vulkan, so the image sets `NVIDIA_DRIVER_CAPABILITIES=all`. Not yet tried on a
  real vast.ai or RunPod machine.
* Helper routes: `/farm/splat/upload`, `/farm/splat/start`, `/farm/splat`, `/farm/splat/files`,
  `/farm/splat/file`, `/farm/splat/stop`, `/farm/splat/clean` (token as for every request).

## Not covered yet

Custom nodes the image does not have are not installed; *Check workflow* on a machine card lists what is missing.
