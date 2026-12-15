"""agentY farm helper: the part of a rented farm machine that agentY talks to besides ComfyUI itself.

* ``POST /farm/fetch`` ``{"items": [{"folder": "diffusion_models", "name": "x.safetensors", "url": "https://..."}]}``
  downloads model files into ComfyUI's model folders in the background (``.part`` first, renamed when complete);
  ``GET /farm/fetch`` lists them with ``state`` (queued, downloading, done, failed), ``bytes``, ``total``, ``error``.
  A file that is already there is reported done at once.
* When the machine was started with ``COMFY_TOKEN`` (agentY's farm sets one per machine), every request must carry
  it: ``Authorization: Bearer <token>``, or once ``?token=<token>`` in a browser (kept as a cookie). Without the
  token the machine's port would be open to anyone who finds it.

* With ``FARM_MODELS_DIR`` (set by the farm when the machine is rented with storage: a vast.ai volume at
  ``/data``, a RunPod network volume at ``/workspace``) every model folder gets ``<dir>/<folder>`` as its first
  place, so downloads land on the storage and the next machine finds them there. ``GET /farm/models`` lists the
  model files on it (``folder``, ``name``, ``bytes``).

* Gaussian splats (Brush, at ``BRUSH_PATH``): ``POST /farm/splat/upload?job=<name>`` takes a tar of a Nerfstudio
  dataset (transforms.json, images, points.ply), ``POST /farm/splat/start`` ``{"job", "args": [Brush flags]}``
  trains it on the GPU, ``GET /farm/splat?job=<name>&log_from=<bytes>`` reports state, new log text, the eval and
  export steps so far, ``GET /farm/splat/file?job=<name>&name=export_7000.ply`` hands a result back,
  ``POST /farm/splat/stop`` and ``POST /farm/splat/clean`` ``{"job"}`` stop it and remove its files. Only
  Brush's training flags are accepted, never a path or a program.

It registers no nodes. Only https URLs are fetched; HF_TOKEN, when set on the machine, is sent to huggingface.co.
"""
from __future__ import annotations

import asyncio
import hmac
import logging
import os
import re
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

from aiohttp import web

import folder_paths
from server import PromptServer

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

log = logging.getLogger("agenty_farm_helper")
TOKEN = os.environ.get("COMFY_TOKEN", "").strip()
COOKIE = "agenty_farm"
CHUNK = 8 << 20
_items: dict = {}
_lock = threading.Lock()
_queue: list = []
_worker = None


# ── token ────────────────────────────────────────────────────────────────────
def _ok(request) -> bool:
    if not TOKEN:
        return True
    auth = request.headers.get("Authorization", "")
    for got in (auth[7:] if auth.startswith("Bearer ") else "", request.cookies.get(COOKIE, ""),
                request.query.get("token", "")):
        if got and hmac.compare_digest(got, TOKEN):
            return True
    return False


@web.middleware
async def _token_gate(request, handler):
    if not _ok(request):
        return web.Response(status=401, text="This farm machine needs its token.")
    resp = await handler(request)
    if TOKEN and request.query.get("token") and not request.cookies.get(COOKIE):
        try:
            resp.set_cookie(COOKIE, TOKEN, httponly=True, samesite="Strict")
        except Exception:  # noqa: BLE001 - websocket and streamed responses
            pass
    return resp


if TOKEN:
    try:
        PromptServer.instance.app.middlewares.insert(0, _token_gate)
        log.info("agentY farm helper: requests need the machine's token")
    except Exception as exc:  # noqa: BLE001
        log.error("agentY farm helper: could not install the token check: %s", exc)


# ── storage ──────────────────────────────────────────────────────────────────
MODELS_DIR = os.environ.get("FARM_MODELS_DIR", "").strip()
MODEL_EXT = (".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin", ".sft", ".onnx")


def _use_storage() -> None:
    if not MODELS_DIR:
        return
    root = Path(MODELS_DIR)
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log.error("agentY farm helper: cannot use %s for models: %s", root, exc)
        return
    for folder, entry in list(folder_paths.folder_names_and_paths.items()):
        if folder in ("custom_nodes", "configs"):
            continue
        place = str(root / folder)
        paths = entry[0]
        if place not in paths:
            paths.insert(0, place)
    log.info("agentY farm helper: models are kept in %s", root)


_use_storage()


def _stored_models() -> list:
    if not MODELS_DIR or not Path(MODELS_DIR).is_dir():
        return []
    out = []
    for p in Path(MODELS_DIR).rglob("*"):
        if p.is_file() and p.name.endswith(MODEL_EXT):
            rel = p.relative_to(MODELS_DIR).parts
            if len(rel) >= 2:
                out.append({"folder": rel[0], "name": "/".join(rel[1:]), "bytes": p.stat().st_size})
    return sorted(out, key=lambda f: (f["folder"], f["name"]))


# ── model downloads ──────────────────────────────────────────────────────────
def _target(folder: str, name: str) -> Path:
    if folder not in folder_paths.folder_names_and_paths:
        raise ValueError(f"unknown model folder {folder!r}")
    rel = Path(str(name).replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts or not rel.name:
        raise ValueError(f"bad file name {name!r}")
    for base in folder_paths.get_folder_paths(folder):
        if (Path(base) / rel).is_file():
            return Path(base) / rel
    return Path(folder_paths.get_folder_paths(folder)[0]) / rel


def _download(it: dict) -> None:
    dest = Path(it["path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    headers = {"User-Agent": "agentY-farm-helper/1"}
    hf = os.environ.get("HF_TOKEN", "").strip()
    if hf and urllib.request.urlparse(it["url"]).hostname in ("huggingface.co", "hf.co"):
        headers["Authorization"] = f"Bearer {hf}"
    req = urllib.request.Request(it["url"], headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as fh:
        it["total"] = int(r.headers.get("Content-Length") or 0)
        while True:
            chunk = r.read(CHUNK)
            if not chunk:
                break
            fh.write(chunk)
            it["bytes"] += len(chunk)
    if it["total"] and it["bytes"] != it["total"]:
        raise IOError(f"got {it['bytes']} of {it['total']} bytes")
    os.replace(part, dest)


def _work() -> None:
    while True:
        with _lock:
            it = _queue.pop(0) if _queue else None
        if it is None:
            time.sleep(0.5)
            continue
        it["state"] = "downloading"
        t0 = time.time()
        try:
            _download(it)
            it["state"] = "done"
            log.info("agentY farm helper: %s/%s in %.0fs", it["folder"], it["name"], time.time() - t0)
        except Exception as exc:  # noqa: BLE001
            it.update(state="failed", error=str(exc)[:300])
            log.error("agentY farm helper: %s/%s failed: %s", it["folder"], it["name"], exc)


def _public(it: dict) -> dict:
    return {k: it[k] for k in ("folder", "name", "state", "bytes", "total", "error")}


routes = PromptServer.instance.routes


@routes.post("/farm/fetch")
async def farm_fetch(request):
    global _worker
    body = await request.json()
    out = []
    for raw in (body or {}).get("items") or []:
        folder, name, url = str(raw.get("folder") or ""), str(raw.get("name") or ""), str(raw.get("url") or "")
        key = f"{folder}/{name}"
        try:
            if not url.startswith("https://"):
                raise ValueError("only https:// addresses are fetched")
            path = _target(folder, name)
        except ValueError as exc:
            out.append({"folder": folder, "name": name, "state": "failed", "bytes": 0, "total": 0, "error": str(exc)})
            continue
        with _lock:
            cur = _items.get(key)
            if path.is_file():
                size = path.stat().st_size
                _items[key] = cur = {"folder": folder, "name": name, "url": url, "path": str(path), "state": "done",
                                     "bytes": size, "total": size, "error": ""}
            elif not cur or cur["state"] == "failed":
                _items[key] = cur = {"folder": folder, "name": name, "url": url, "path": str(path), "state": "queued",
                                     "bytes": 0, "total": 0, "error": ""}
                _queue.append(cur)
            if _worker is None or not _worker.is_alive():
                _worker = threading.Thread(target=_work, name="agenty-farm-fetch", daemon=True)
                _worker.start()
        out.append(_public(cur))
    return web.json_response({"ok": True, "items": out})


@routes.get("/farm/fetch")
async def farm_fetch_status(request):
    with _lock:
        return web.json_response({"items": [_public(it) for it in _items.values()]})


@routes.get("/farm/models")
async def farm_models(request):
    return web.json_response({"dir": MODELS_DIR, "files": _stored_models()})


@routes.get("/farm/helper")
async def farm_helper(request):
    return web.json_response({"ok": True, "version": 3, "token": bool(TOKEN), "models_dir": MODELS_DIR,
                              "splat": Path(BRUSH).is_file()})


# ── Gaussian splat training ──────────────────────────────────────────────────
SPLAT_DIR = Path(os.environ.get("FARM_SPLAT_DIR", "/tmp/agenty_splats"))
BRUSH = os.environ.get("BRUSH_PATH", "/opt/brush/brush_app")
SPLAT_FLAGS = {"--total-steps", "--max-splats", "--sh-degree", "--export-every", "--eval-split-every", "--eval-every"}
SPLAT_SWITCHES = {"--eval-save-to-disk"}
_NUMBER = re.compile(r"^\d+(\.\d+)?$")
_JOB = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_splats: dict = {}            # job -> {"proc": Popen, "stopped": bool}


def _splat_dir(job: str) -> Path:
    if not _JOB.match(job or ""):
        raise ValueError(f"bad job name {job!r}")
    return SPLAT_DIR / job


def _splat_args(args) -> list:
    out, it = [], iter(list(args or []))
    for a in it:
        a = str(a)
        if a in SPLAT_SWITCHES:
            out.append(a)
        elif a in SPLAT_FLAGS:
            v = str(next(it, ""))
            if not _NUMBER.match(v):
                raise ValueError(f"{a} needs a number, not {v!r}")
            out += [a, v]
        else:
            raise ValueError(f"Brush flag {a!r} is not allowed here")
    return out


def _splat_running(job: str) -> bool:
    s = _splats.get(job)
    return bool(s and s["proc"].poll() is None)


def _steps_of(out: Path, prefix: str) -> list:
    steps = []
    if out.is_dir():
        for p in out.iterdir():
            tail = p.stem[len(prefix):] if p.name.startswith(prefix) else ""
            if tail.isdigit():
                steps.append(int(tail))
    return sorted(steps)


def _unpack(tar_path: Path, dest: Path) -> int:
    with tarfile.open(tar_path) as tf:
        try:
            tf.extractall(dest, filter="data")          # refuses absolute paths, .. and links out of dest
        except TypeError:                                 # Python without extraction filters
            for m in tf.getmembers():
                p = (dest / m.name).resolve()
                if not str(p).startswith(str(dest.resolve())) or m.issym() or m.islnk():
                    raise ValueError(f"bad entry {m.name!r} in the upload")
            tf.extractall(dest)
        return sum(1 for m in tf.getmembers() if m.isfile())


@routes.post("/farm/splat/upload")
async def farm_splat_upload(request):
    try:
        jd = _splat_dir(request.query.get("job", ""))
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    if _splat_running(jd.name):
        return web.json_response({"error": f"{jd.name} is training"}, status=409)
    shutil.rmtree(jd, ignore_errors=True)
    (jd / "data").mkdir(parents=True)
    tar_path = jd / "upload.tar"
    with open(tar_path, "wb") as fh:
        async for chunk in request.content.iter_chunked(1 << 20):
            fh.write(chunk)
    try:
        n = await asyncio.get_running_loop().run_in_executor(None, _unpack, tar_path, jd / "data")
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(jd, ignore_errors=True)
        return web.json_response({"error": f"could not unpack the pictures: {exc}"}, status=400)
    tar_path.unlink(missing_ok=True)
    return web.json_response({"ok": True, "files": n})


@routes.post("/farm/splat/start")
async def farm_splat_start(request):
    body = await request.json()
    try:
        jd = _splat_dir(str((body or {}).get("job") or ""))
        args = _splat_args((body or {}).get("args"))
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    if not (jd / "data").is_dir():
        return web.json_response({"error": f"nothing uploaded for {jd.name}"}, status=404)
    if _splat_running(jd.name):
        return web.json_response({"error": f"{jd.name} is training"}, status=409)
    if not Path(BRUSH).is_file():
        return web.json_response({"error": "this machine's image has no Brush; rent one from the current farm image"},
                                 status=501)
    out = jd / "out"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    log_fh = open(jd / "brush.log", "wb")
    proc = subprocess.Popen([BRUSH, str(jd / "data"), *args, "--export-path", str(out)], stdin=subprocess.DEVNULL,
                            stdout=log_fh, stderr=subprocess.STDOUT, cwd=str(jd))
    log_fh.close()
    _splats[jd.name] = {"proc": proc, "stopped": False}
    log.info("agentY farm helper: training splat %s", jd.name)
    return web.json_response({"ok": True})


@routes.get("/farm/splat")
async def farm_splat_state(request):
    try:
        jd = _splat_dir(request.query.get("job", ""))
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    s = _splats.get(jd.name)
    if not s:
        state, rc = "none", None
    else:
        rc = s["proc"].poll()
        state = "running" if rc is None else "stopped" if s["stopped"] else "done" if rc == 0 else "failed"
    text, size = "", 0
    try:
        start = max(0, int(request.query.get("log_from") or 0))
        with open(jd / "brush.log", "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(min(start, size) if size - start < (256 << 10) else size - (256 << 10))
            text = fh.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        pass
    out = jd / "out"
    return web.json_response({"state": state, "rc": rc, "log": text, "log_size": size,
                              "evals": _steps_of(out, "eval_"), "exports": _steps_of(out, "export_")})


@routes.get("/farm/splat/file")
async def farm_splat_file(request):
    try:
        out = (_splat_dir(request.query.get("job", "")) / "out").resolve()
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    p = (out / request.query.get("name", "")).resolve()
    if out not in p.parents or not p.is_file():
        return web.json_response({"error": "no such file"}, status=404)
    return web.FileResponse(p)


@routes.get("/farm/splat/files")
async def farm_splat_files(request):
    try:
        out = (_splat_dir(request.query.get("job", "")) / "out").resolve()
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    files = [str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file()] if out.is_dir() else []
    return web.json_response({"files": sorted(files)})


@routes.post("/farm/splat/stop")
async def farm_splat_stop(request):
    body = await request.json()
    try:
        job = _splat_dir(str((body or {}).get("job") or "")).name
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    s = _splats.get(job)
    if s and s["proc"].poll() is None:
        s["stopped"] = True
        s["proc"].kill()
        return web.json_response({"stopped": True})
    return web.json_response({"stopped": False})


@routes.post("/farm/splat/clean")
async def farm_splat_clean(request):
    body = await request.json()
    try:
        jd = _splat_dir(str((body or {}).get("job") or ""))
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    if _splat_running(jd.name):
        return web.json_response({"error": f"{jd.name} is training"}, status=409)
    shutil.rmtree(jd, ignore_errors=True)
    _splats.pop(jd.name, None)
    return web.json_response({"ok": True})
