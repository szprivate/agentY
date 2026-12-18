# The machine image for agentY's farm (the viewer's Farm space): ComfyUI with CUDA 13 (RTX 50xx, PRO 6000, H100)
# from yanwk/comfyui-boot, plus the agentY farm helper node, which downloads the models a render needs, checks the
# per-machine token and trains Gaussian splats with Brush. Built and published by .github/workflows/farm-image.yml
# as ghcr.io/szprivate/agenty-farm:latest. No models are baked in: the farm downloads them on first use.
FROM yanwk/comfyui-boot:cu130-slim-v2

# Brush (Apache-2.0) trains Gaussian splats on the GPU through Vulkan; the pinned release is checked by its sha256.
ARG BRUSH_VERSION=v0.3.0
ARG BRUSH_SHA256=4f0f9a8785d1951c62df26aae247c02c5bba32b00f40b06df4e1c9b867399e20
RUN dnf install -y vulkan-loader xz tar \
    && dnf clean all \
    && curl -fsSL -o /tmp/brush.tar.xz \
       "https://github.com/ArthurBrussee/brush/releases/download/${BRUSH_VERSION}/brush-app-x86_64-unknown-linux-gnu.tar.xz" \
    && echo "${BRUSH_SHA256}  /tmp/brush.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/brush \
    && tar -xJf /tmp/brush.tar.xz -C /opt/brush --strip-components=1 \
    && rm /tmp/brush.tar.xz \
    && /opt/brush/brush_app --version
ENV BRUSH_PATH=/opt/brush/brush_app
# Vulkan needs the graphics part of the NVIDIA driver, which the container runtime only mounts when asked for.
ENV NVIDIA_DRIVER_CAPABILITIES=all

# The entrypoint copies this bundle to /root/ComfyUI on a fresh machine, custom nodes included.
COPY agenty_farm_helper /default-comfyui-bundle/ComfyUI/custom_nodes/agenty_farm_helper

# Previews for the Farm tab's live view.
ENV CLI_ARGS="--preview-method auto"
