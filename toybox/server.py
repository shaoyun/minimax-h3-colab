"""H3 Toybox - a cute web frontend for MiniMax H3 on top of a running ComfyUI.

Modes
  ref     Ref2VA: up to 9 images / 3 videos / 3 audios as references (@图片1 ...).
          One tray video can be marked "extend": its tail is pinned into the head of the
          new clip (H3 Motion Context) and the result is joined back onto the source.
  frames  I2VA / FL2VA / L2VA: first frame, last frame, or both (MiniMaxH3ImageToVideo).
  text    T2VA: text only.

Run with ComfyUI's embedded python (stdlib + PIL + av, all already installed):
    F:\\CUI\\python_embeded\\python.exe -I server.py
then open http://127.0.0.1:8190
"""
import base64
import copy
import io
import json
import mimetypes
import os
import queue
import random
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import av
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
TEMPLATE_PATH = ROOT / "WF.json"
# Everything the user makes lives under DATA (Colab points it at Google Drive so a dropped runtime loses nothing).
DATA = Path(os.environ.get("H3TOYBOX_DATA") or ROOT)
LIBRARY = DATA / "library"
OUTPUTS = DATA / "outputs"
CONFIG_PATH = DATA / "config.json"
JOBS_PATH = DATA / "jobs.json"
FOLDERS_PATH = LIBRARY / "folders.json"
STATS_PATH = DATA / "stats.json"
# API keys are kept apart from the settings, so settings can sync to Drive while keys stay local.
SECRETS_PATH = Path(os.environ.get("H3TOYBOX_SECRETS") or DATA / "secrets.json")
PORT = int(os.environ.get("H3TOYBOX_PORT", 8190))
FPS = 24

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

DEFAULT_CONFIG = {
    "comfy_url": "http://127.0.0.1:8188",
    "comfy_input_dir": r"F:\CUI\ComfyUI\input",
    "guides": {
        "ref": str(ROOT / "guides" / "VIDEO_PROMPT_WRITING_GUIDE_ref_en.md"),
        "base": str(ROOT / "guides" / "VIDEO_PROMPT_WRITING_GUIDE_base_en.md"),
    },
    "skills_dir": r"F:\CUI\ComfyUI\custom_nodes\minimax-h3-seedance-music3-prompt-enhancer-t8\directional_skills",
    "rewriter": {
        "model": "minimax_h3_rewriter_ref2va_qwen3.5_9b_w4a8.safetensors",
        "thinking": False,
        "mtp": "auto",
        "max_length": 8192,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "image_side": 768,
        "video_frames": 8,
        # local = the quantized H3 rewriter inside ComfyUI; gemini / openai = remote endpoints
        "provider": "local",
        "gemini": {"api_key": "", "model": "gemini-3.8-flash"},
        "openai": {"base_url": "", "api_key": "", "model": ""},
    },
    # 快速模式 (default on): fewer SelfLift steps, half at low resolution and half at high
    "steps": {"normal": [12, 6], "fast": [8, 4]},
    # LoRA node ids in WF.json. "drama" LoRAs always apply; "action" LoRAs apply only
    # when motion intensity is on, with strength = template strength * multiplier.
    "loras": {
        "drama": ["53", "400", "404"],
        "action": ["342", "344", "343"],
    },
    "intensity_multipliers": {"low": 0.6, "mid": 1.0, "high": 1.3},
    # extension (H3 Motion Context): frames of the source tail pinned into the new clip
    "extend": {"context_length": "22", "audio_context_length": 24, "tail_seconds": 3.0},
    # Colab: unload the 9B rewriter right after it answers, so it never sits in RAM next to the H3 models
    "free_after_rewrite": False,
    # Attention backend (comfy_kitchen | spark | sage | pytorch)
    "attention_backend": "comfy_kitchen",
    # Active video engine variant: prism | dwd | tela
    "engine_variant": "prism",
    "tela_url": "http://127.0.0.1:8765",
    "tela_models_dir": "",
    "accelerator": "L4",
    "gpu_vram_gib": 0.0,
    # Dual-decode mode (supported on dwd & tela): zero_vae | full_vae
    "decode_mode": "zero_vae",
    # DWD UltraFrame speed preset: 2+1 (3 steps) | 3+1 (4 steps)
    "dwd_mode": "2+1",
    # 🤖 短片 Agent: the planner that turns refs + one instruction into a segment contract.
    # openai = any OpenAI-compatible server (the local MoE on llama.cpp by default);
    # gemini = Google API, key read from key_file at call time (never copied into config or the browser)
    "agent": {
        "provider": "openai",
        "base_url": "http://127.0.0.1:8080/v1",
        "model": "qwen36-35b-a3b",
        "gemini_model": "gemini-3.5-flash-lite",
        "gemini_key_file": "",
        "temperature": 0.6,
        "max_seconds": 60,
    },
    # 🖼 图片 tab: Qwen-Image 2.1 with ComfyUI's own template wiring (TextEncodeQwenImage21 + KSampler, cfg 1)
    "image": {
        # qwen = Qwen-Image 2.1 (desktop); ph3 = P-H3-Image, a LoRA on the H3 model (Colab: +10 GB instead of +20 GB)
        "engine": "qwen",
        "ph3": {
            "unet": "Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors",
            "lora": "p-h3-image_lora_bf16.safetensors",
            "clip": "p-h3-image_text_encoder_int8_convrot.safetensors",
            "vae": "p-h3-image_vae_int8_convrot.safetensors",
            "sigmas": "1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0",
            "spec": str(ROOT / "guides" / "p_h3_image_spec.txt"),
        },
        "unet": "qwen_image_2.1_int8_convrot.safetensors",
        "clip": "qwen3vl_8b_int8_convrot.safetensors",
        "vae": "qwen_image_2.1_vae_bf16.safetensors",
        "steps": 25,
        "cfg": 1.0,
        "spec_t2i": str(ROOT / "guides" / "qwen_image_2.1_t2i_spec.txt"),
        "spec_edit": str(ROOT / "guides" / "qwen_image_2.1_edit_spec.txt"),
    },
}
# long side of a generated picture, per size button
IMAGE_SIZES = {"1K": 1024, "1.3K": 1344, "1.6K": 1664, "2K": 2048, "2.7K": 2720}  # P-H3 is best at 2K+

# Node ids in WF.json that the server rewires
N_COND, N_SAMPLER, N_SCHED, N_SHIFT, N_BRIDGE, N_CHUNK = "265", "397", "261", "333", "402", "401"
N_VAE, N_AVAE, N_CLIP, N_LEN, N_SECONDS = "36", "37", "38", "250", "259"
N_DECODE, N_ADECODE = "253", "254"
PREVIEW_ONLY = ("329", "364", "51", "252")  # preview override + VHS + sample inputs
N_IMG_ENC, N_IMG_SAMPLER, N_IMG_SAVE = "ienc", "isamp", "isave"  # node ids of the 🖼 图片 graph

SYSTEM_REF = (
    "You enhance prompts for reference-conditioned video and audio generation (Ref2VA). "
    "Infer reference roles from the user's prompt and supplied media. "
    "Preserve intent and explicit constraints while adding relevant visual and sound details. "
    "Follow the guide below and return only its six sections in order, "
    "with plain-text headers on separate lines and no Markdown fences.\n\n"
)
SYSTEM_BASE = (
    "You enhance prompts for video and audio generation ({task}). "
    "Preserve intent and explicit constraints while adding relevant visual and sound details. "
    "Follow the guide below. Return the alignment instruction line if the task has one, then only the three core "
    "sections integrated_multimodal_description, overall_soundscape and non_diegetic_music, "
    "with plain-text headers and no Markdown fences.\n\n"
)
LABEL = {"image": "Picture", "video": "Video", "audio": "Audio"}
CHINESE_NAME = {"image": "图片", "video": "视频", "audio": "音频"}
# @圖片1 / @影片1 / @音訊1, plus H3Easy-style @Image1 / @Video1 / @Audio1
MENTION_RE = re.compile(r"@(圖片|图片|Image|影片|视频|Video|音訊|音频|Audio)\s?(\d+)", re.IGNORECASE)
MENTION_KIND = {"圖片": "image", "图片": "image", "image": "image", "影片": "video", "视频": "video",
                "video": "video", "音訊": "audio", "音频": "audio", "audio": "audio"}
ASPECTS = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1), "4:3": (4, 3), "3:4": (3, 4), "21:9": (21, 9)}
VISION = "<|vision_start|><|image_pad|><|vision_end|>"
# Display names follow the T8 enhancer's docs/directional-skills.md
SKILL_NAMES = {
    "wushu_combat": "Jojocodex-武术打斗", "high_density_combat": "土豆-高密度连续攻防",
    "continuous_combat": "Fisher-连续战斗长镜头", "cinematic_gunfight": "兔子-电影枪战导演",
    "ning_wenwu": "宁版-文武双全", "drama_scene": "戏剧场面｜关系与潜台词",
    "situational_drama": "情境戏剧｜处境与铺垫回收", "zhenzhen_pov": "贞贞-POV剧情导演",
}

lock = threading.Lock()


def load_json(path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return copy.deepcopy(default)


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def deep_merge(base, extra):
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        else:
            base[k] = v
    return base


API_KEYS = (("rewriter", "gemini"), ("rewriter", "openai"))


def load_config():
    saved = load_json(CONFIG_PATH, {})
    saved.pop("guide_path", None)  # H3 Studio's single-guide key
    cfg = deep_merge(copy.deepcopy(DEFAULT_CONFIG), saved)
    secrets = load_json(SECRETS_PATH, {})
    for a, b in API_KEYS:
        if secrets.get(b):
            cfg[a][b]["api_key"] = secrets[b]
    return cfg


DWD_SAMPLER_NODES = ("dwd_s1", "dwd_s2")
DWD_DECODE_NODES = ("dwd_dec", "dwd_adec")
DWD_MODE_MAP = {
    "2+1": "2+1 Fast (3 steps — Recommended)",
    "3+1": "3+1 Cinema (4 steps — Max Quality)",
}
DWD_MODE_STEPS = {
    "2+1": (3, 2),
    "3+1": (4, 3),
}


def normalize_engine_variant(value):
    key = str(value or "").strip().lower()
    if key in {"dwd", "ultraframe", "dwd_ultraframe", "dwd-ultraframe"}:
        return "dwd"
    if key in {"tela", "tela_pih3", "tela-pih3", "pih3"}:
        return "tela"
    return "prism"


def normalize_decode_mode(value):
    key = str(value or "").strip().lower()
    if key in {"full", "full_vae", "vae", "5b_vae"}:
        return "full_vae"
    return "zero_vae"


def normalize_dwd_mode(value):
    key = str(value or "").strip().lower()
    if key in {"3+1", "3_1", "cinema", "4step"}:
        return "3+1"
    return "2+1"


def engine_capabilities(cfg):
    variant = normalize_engine_variant((cfg or {}).get("engine_variant"))
    img_installed = bool(((cfg or {}).get("image") or {}).get("installed", True))
    if variant == "dwd":
        return {
            "variant": "dwd",
            "supports_lora_intensity": False,
            "supports_zero_vae": True,
            "supports_refine_vae": True,
            "supports_attention_backend": True,
            "supports_image_tab": False,
            "supports_local_rewriter": False,
            "supports_extend": True,
            "speed_presets": ["2+1", "3+1"],
        }
    if variant == "tela":
        return {
            "variant": "tela",
            "supports_lora_intensity": False,
            "supports_zero_vae": True,
            "supports_refine_vae": True,
            "supports_attention_backend": False,
            "supports_image_tab": False,
            "supports_local_rewriter": False,
            "supports_extend": True,
            "speed_presets": [],
        }
    return {
        "variant": "prism",
        "supports_lora_intensity": True,
        "supports_zero_vae": False,
        "supports_refine_vae": False,
        "supports_attention_backend": True,
        "supports_image_tab": img_installed,
        "supports_local_rewriter": True,
        "supports_extend": True,
        "speed_presets": ["fast", "normal"],
    }


def public_config(cfg):
    """Config for the browser: API keys are never sent back, only whether one is stored."""
    out = copy.deepcopy(cfg)
    for a, b in API_KEYS:
        sect = out[a][b]
        sect["has_key"] = bool(sect.get("api_key"))
        sect["api_key"] = ""
    out["attention_backend"] = normalize_attention_backend(out.get("attention_backend"))
    out["engine_variant"] = normalize_engine_variant(out.get("engine_variant"))
    out["decode_mode"] = normalize_decode_mode(out.get("decode_mode"))
    out["dwd_mode"] = normalize_dwd_mode(out.get("dwd_mode"))
    return out


READONLY_CFG_KEYS = ("engine_variant", "tela_url", "tela_models_dir", "accelerator", "gpu_vram_gib")


def save_config(new):
    """An empty api_key from the form keeps the stored key; "__CLEAR__" removes it."""
    old = load_config()
    new = {k: new[k] for k in DEFAULT_CONFIG if k in new}
    for rk in READONLY_CFG_KEYS:
        new.pop(rk, None)
    for a, b in API_KEYS:
        sect = new.get(a, {}).get(b)
        if isinstance(sect, dict):
            sect.pop("has_key", None)
            key = sect.get("api_key", "")
            sect["api_key"] = "" if key == "__CLEAR__" else key.strip() or old[a][b].get("api_key", "")
    secrets = {}
    for a, b in API_KEYS:
        sect = new.get(a, {}).get(b)
        key = sect.pop("api_key", "") if isinstance(sect, dict) else old[a][b].get("api_key", "")
        if key:
            secrets[b] = key
    stored = deep_merge(load_json(CONFIG_PATH, {}), new)
    if "attention_backend" in stored:
        stored["attention_backend"] = normalize_attention_backend(stored.get("attention_backend"))
    stored.pop("attention_status", None)
    for a, b in API_KEYS:  # keys written by older versions into config.json
        stored.get(a, {}).get(b, {}).pop("api_key", None)
    save_json(CONFIG_PATH, stored)
    if secrets or SECRETS_PATH.exists():
        SECRETS_PATH.parent.mkdir(parents=True, exist_ok=True)
        save_json(SECRETS_PATH, secrets)


def restore_inputs(cfg):
    """Library assets also live in ComfyUI's input folder. A fresh runtime (or a new ComfyUI) starts with
    that folder empty while the library on Drive is intact, so put the copies back before the first job."""
    if normalize_engine_variant((cfg or {}).get("engine_variant")) == "tela":
        return 0
    inp = Path(cfg["comfy_input_dir"])
    if not inp.is_dir():
        return 0
    restored = 0
    for item in library_index():
        dest, src = inp / item["comfy_name"], LIBRARY / item["file"]
        if not dest.exists() and src.exists():
            shutil.copyfile(src, dest)
            restored += 1
    return restored


# ---------------------------------------------------------------- ComfyUI client

def comfy(cfg, path, payload=None, timeout=60):
    url = cfg["comfy_url"].rstrip("/") + path
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def queue_prompt(cfg, wf):
    try:
        return comfy(cfg, "/prompt", {"prompt": wf, "client_id": MONITOR.client_id})["prompt_id"]
    except urllib.error.HTTPError as e:
        raise RuntimeError("ComfyUI 拒绝了工作流：" + e.read().decode("utf-8", "replace")[:2000])


def history_entry(cfg, prompt_id):
    return comfy(cfg, f"/history/{prompt_id}").get(prompt_id)


_HAS_CHUNK_FFN = False


def has_chunk_ffn(cfg):
    global _HAS_CHUNK_FFN
    if _HAS_CHUNK_FFN:
        return True
    try:
        info = comfy(cfg, "/object_info/MiniMaxChunkFeedForward", timeout=5)
        if "MiniMaxChunkFeedForward" in (info or {}):
            _HAS_CHUNK_FFN = True
    except Exception:
        pass
    return _HAS_CHUNK_FFN


def wait_prompt(cfg, prompt_id, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        entry = history_entry(cfg, prompt_id)
        if entry:
            if entry["status"].get("status_str") == "error":
                raise RuntimeError(execution_error(entry))
            return entry
        time.sleep(1.0)
    raise RuntimeError("等待 ComfyUI 超时")


def execution_error(entry):
    for name, msg in entry["status"].get("messages", []):
        if name == "execution_error":
            return f"{msg.get('node_type')}: {msg.get('exception_message', '').strip()}"
    return "ComfyUI 运行失败"


def comfy_download(cfg, fileinfo, dest):
    q = urllib.parse.urlencode({"filename": fileinfo["filename"], "subfolder": fileinfo.get("subfolder", ""),
                                "type": fileinfo.get("type", "output")})
    with urllib.request.urlopen(cfg["comfy_url"].rstrip("/") + "/view?" + q, timeout=600) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


# ---------------------------------------------------------------- progress monitor (stdlib websocket)

class Monitor(threading.Thread):
    """Listens to ComfyUI's websocket so jobs can show their stage, step and a time estimate.

    Prompts are queued with this client id, so ComfyUI sends their progress events here.
    """

    def __init__(self):
        super().__init__(daemon=True)
        self.client_id = "h3toybox-" + uuid.uuid4().hex[:8]
        self.state = {}          # prompt_id -> live state
        self.connected = False
        self.mutex = threading.Lock()

    def run(self):
        while True:
            try:
                cfg = load_config()
                if normalize_engine_variant(cfg.get("engine_variant")) == "tela":
                    self.connected = False
                    time.sleep(10)
                    continue
                self.listen(cfg["comfy_url"])
            except Exception:
                pass
            self.connected = False
            time.sleep(3)

    def listen(self, comfy_url):
        u = urllib.parse.urlparse(comfy_url)
        host, port = u.hostname, u.port or (443 if u.scheme == "https" else 80)
        sock = socket.create_connection((host, port), timeout=30)
        if u.scheme == "https":
            import ssl
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
        key = base64.b64encode(os.urandom(16)).decode()
        sock.sendall((f"GET {u.path.rstrip('/')}/ws?clientId={self.client_id} HTTP/1.1\r\nHost: {host}:{port}\r\n"
                      f"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                      "Sec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = sock.recv(1024)
            if not chunk:
                raise ConnectionError("websocket handshake failed")
            head += chunk
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise ConnectionError("websocket refused")
        buf = head.split(b"\r\n\r\n", 1)[1]
        sock.settimeout(None)
        self.connected = True

        def read(n):
            nonlocal buf
            while len(buf) < n:
                chunk = sock.recv(65536)
                if not chunk:
                    raise ConnectionError("websocket closed")
                buf += chunk
            out, buf = buf[:n], buf[n:]
            return out

        while True:
            b1, b2 = read(2)
            opcode, length = b1 & 0x0F, b2 & 0x7F
            if length == 126:
                length = struct.unpack(">H", read(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", read(8))[0]
            mask = read(4) if b2 & 0x80 else None
            payload = read(length)
            if mask:
                payload = bytes(c ^ mask[i % 4] for i, c in enumerate(payload))
            if opcode == 8:
                raise ConnectionError("websocket closed")
            if opcode == 9:  # ping -> masked pong
                m = os.urandom(4)
                sock.sendall(bytes([0x8A, 0x80 | len(payload)]) + m + bytes(c ^ m[i % 4] for i, c in enumerate(payload)))
            elif opcode == 1:
                try:
                    self.handle(json.loads(payload))
                except Exception:
                    pass

    def handle(self, msg):
        kind, data = msg.get("type"), msg.get("data") or {}
        pid = data.get("prompt_id")
        if not pid:
            return
        now = time.time()
        with self.mutex:
            st = self.state.setdefault(pid, {"started": None, "node": None, "node_since": None, "steps": [],
                                             "max": 0, "nodes_seen": {}, "done": False})
            if kind == "execution_start":
                st["started"] = now
            elif kind == "executing":
                node = data.get("node")
                if st["node"] is not None and st["node_since"]:
                    st["nodes_seen"][st["node"]] = now - st["node_since"]
                st["node"], st["node_since"] = node, now
                if node is None:
                    st["done"] = True
            elif kind == "progress":
                if data.get("node") in (N_SAMPLER, N_IMG_SAMPLER) + DWD_SAMPLER_NODES:
                    st["max"] = data.get("max", 0)
                    node_id = data.get("node")
                    val = int(data.get("value", 0))
                    if node_id == "dwd_s2":
                        val = int(st.get("s1_offset", 2)) + val
                    else:
                        st["s1_offset"] = max(int(st.get("s1_offset", 0)), int(data.get("max", 0)))
                    if not st["steps"] or st["steps"][-1][1] != val:
                        st["steps"].append((now, val))
            elif kind in ("execution_success", "execution_error", "execution_interrupted"):
                st["done"] = True
                st["finished"] = now

    def snapshot(self, pid):
        with self.mutex:
            st = self.state.get(pid)
            return copy.deepcopy(st) if st else None


MONITOR = Monitor()

# Defaults measured on an RTX 5090 at 1664x928, 124 frames, 6 low + 6 high SelfLift steps.
REF_WORK = 1664 * 928 * 124
DEFAULT_STATS = {"pre": 12.0, "low_step": 3.4, "high_step": 8.9, "transition": 1.6, "post": 16.0,
                 "rewrite": 25.0, "runs": 0}


def stats_bucket_key(job):
    variant = normalize_engine_variant((job or {}).get("engine_variant") or (job or {}).get("engine"))
    decode_mode = normalize_decode_mode((job or {}).get("decode_mode")) if variant in ("dwd", "tela") else "full_vae"
    return f"{variant}:{decode_mode}"


def default_stats_for_bucket(bucket_key):
    base = dict(DEFAULT_STATS)
    if bucket_key.endswith(":zero_vae"):
        base["post"] = 1.5
    if bucket_key.startswith("dwd:"):
        base["pre"] = 8.0
    elif bucket_key.startswith("tela:"):
        base["pre"] = 4.0
    return base


def stats_for_job(stats_doc, job):
    key = stats_bucket_key(job)
    buckets = stats_doc.get("buckets") if isinstance(stats_doc, dict) else None
    if isinstance(buckets, dict) and isinstance(buckets.get(key), dict):
        merged = default_stats_for_bucket(key)
        merged.update(buckets[key])
        return merged
    if key == "prism:full_vae" and isinstance(stats_doc, dict) and "pre" in stats_doc:
        merged = dict(DEFAULT_STATS)
        for k in DEFAULT_STATS:
            if k in stats_doc:
                merged[k] = stats_doc[k]
        return merged
    return default_stats_for_bucket(key)


def work_of(job):
    return max(1.0, job.get("width", 1280) * job.get("height", 720) * (float(job.get("seconds", 5)) * FPS + 1))


def scales(job):
    r = work_of(job) / REF_WORK
    return r ** 1.0, r ** 1.25  # linear parts (load/decode), attention-ish parts (sampling)


def sampler_steps(job):
    total = int(job.get("steps", 12))
    low = int(job.get("transition_step", 6))
    return low, total - low


def estimate(job, st, stats):
    """Returns (stage, percent 0-100, eta seconds or None)."""
    lin, att = scales(job)
    n_low, n_high = sampler_steps(job)
    pre = stats["pre"] * lin
    low_step, high_step = stats["low_step"] * att, stats["high_step"] * att
    post = stats["post"] * lin + (12 if job.get("extend") else 0)
    full = pre + n_low * low_step + stats["transition"] + n_high * high_step + post
    now = time.time()
    if not st or not st.get("started"):
        return "queued", 0, full
    elapsed = now - st["started"]
    steps = st["steps"]
    node = st.get("node")
    if not steps:
        if node in (N_DECODE, N_ADECODE) + DWD_DECODE_NODES or (node and (st["nodes_seen"].get(N_SAMPLER) or st["nodes_seen"].get("dwd_s2"))):
            remain = max(2.0, post - (now - (st["node_since"] or now)))
            stage = "decode"
        else:
            remain = max(3.0, pre - elapsed) + n_low * low_step + stats["transition"] + n_high * high_step + post
            stage = "prepare"
    else:
        v = steps[-1][1]
        durs = [steps[i][0] - steps[i - 1][0] for i in range(1, len(steps))]
        low_durs = [d for (t, s), d in zip(steps[1:], durs) if s <= n_low]
        high_durs = [d for (t, s), d in zip(steps[1:], durs) if s > n_low + 1]
        if low_durs:
            low_step = sorted(low_durs)[len(low_durs) // 2]
            high_step = low_step * stats["high_step"] / max(0.1, stats["low_step"])
        if high_durs:
            high_step = sorted(high_durs)[len(high_durs) // 2]
        since = now - steps[-1][0]
        if node in (N_SAMPLER,) + DWD_SAMPLER_NODES and v < n_low + n_high:
            stage = "low" if v < n_low else "high"
            if v < n_low:
                remain = max(0.0, (n_low - v) * low_step - since) + stats["transition"] + n_high * high_step + post
            else:
                remain = max(0.0, (n_low + n_high - v) * high_step - since) + post
        else:
            stage = "decode"
            remain = max(1.0, post - (now - (st["node_since"] or now)))
    percent = max(1, min(99, int(100 * elapsed / (elapsed + remain))))
    return stage, percent, remain


def learn(job, st):
    """Fold a finished job's measured stage times into stats.json (exponential moving average)."""
    steps = st.get("steps") or []
    if not st.get("started") or len(steps) < 3:
        return
    lin, att = scales(job)
    n_low, n_high = sampler_steps(job)
    first_step = steps[0][0]
    durs = [(steps[i][1], steps[i][0] - steps[i - 1][0]) for i in range(1, len(steps))]
    low = [d for s, d in durs if s <= n_low]
    high = [d for s, d in durs if s > n_low + 1]
    end = st.get("finished") or time.time()
    sample = {"pre": max(0.0, first_step - st["started"]) / lin, "post": max(0.0, end - steps[-1][0]) / lin}
    if low:
        sample["low_step"] = sorted(low)[len(low) // 2] / att
    if high:
        sample["high_step"] = sorted(high)[len(high) // 2] / att
    if job.get("extend"):
        sample["post"] = max(0.0, sample["post"] - 12 / lin)
    bkey = stats_bucket_key(job)
    with lock:
        stats = load_json(STATS_PATH, DEFAULT_STATS)
        buckets = stats.setdefault("buckets", {})
        bstats = buckets.get(bkey) or default_stats_for_bucket(bkey)
        for k, v in sample.items():
            bstats[k] = round(bstats[k] * 0.6 + v * 0.4, 3) if bstats.get("runs") else round(v, 3)
        bstats["runs"] = bstats.get("runs", 0) + 1
        buckets[bkey] = bstats
        if bkey == "prism:full_vae":
            for k, v in bstats.items():
                stats[k] = v
        save_json(STATS_PATH, stats)


# ---------------------------------------------------------------- asset library

def library_index():
    return load_json(LIBRARY / "library.json", [])


def probe_video(path):
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        duration = float(stream.duration * stream.time_base) if stream.duration else float(c.duration or 0) / av.time_base
        fps = float(stream.average_rate or 0)
        return duration, fps, len(c.streams.audio) > 0, stream.codec_context.width, stream.codec_context.height


def video_frames(path, count):
    """Sample frames uniformly like post_vllm.sample_video; returns [(timestamp, PIL.Image)]."""
    duration, fps, *_ = probe_video(path)
    last = max(0.0, duration - max(0.1, 1 / fps if fps > 0 else 0.1))
    if fps > 0:
        count = max(1, min(count, round(duration * fps)))
    stamps = [round(last * i / (count - 1), 6) for i in range(count)] if count > 1 else [0.0]
    out = []
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        for ts in stamps:
            c.seek(int(ts / stream.time_base), stream=stream, backward=True)
            frame = None
            for f in c.decode(stream):
                frame = f
                if f.time is not None and f.time >= ts:
                    break
            if frame is not None:
                out.append((ts, frame.to_image()))
    return duration, out


def last_frame(path):
    """The final decodable frame of a video."""
    frame = None
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        duration = probe_video(path)[0]
        c.seek(int(max(0.0, duration - 1.5) / stream.time_base), stream=stream, backward=True)
        for f in c.decode(stream):
            frame = f
    if frame is None:
        raise ValueError("读不到延伸视频的最后一帧")
    return frame.to_image()


def add_asset(cfg, filename, body, folder=None):
    ext = Path(filename).suffix.lower()
    kind = "image" if ext in IMAGE_EXT else "video" if ext in VIDEO_EXT else "audio" if ext in AUDIO_EXT else None
    if kind is None:
        raise ValueError(f"不支持的文件格式：{ext}")
    asset_id = uuid.uuid4().hex[:10]
    LIBRARY.mkdir(exist_ok=True)
    stored = LIBRARY / f"{asset_id}{ext}"
    stored.write_bytes(body)
    item = {"id": asset_id, "name": Path(filename).name, "kind": kind, "file": stored.name,
            "comfy_name": f"h3fe_{asset_id}{ext}", "created": time.time(), "folder": folder or None}
    thumb = LIBRARY / f"{asset_id}_thumb.jpg"
    if kind == "image":
        with Image.open(stored) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            item["width"], item["height"] = im.size
            im.thumbnail((360, 360))
            im.save(thumb, quality=85)
        item["thumb"] = thumb.name
    elif kind == "video":
        duration, fps, has_audio, w, h = probe_video(stored)
        item.update(duration=round(duration, 2), fps=round(fps, 2), has_audio=has_audio, width=w, height=h)
        frames = video_frames(stored, 1)[1]
        if frames:
            im = frames[0][1].convert("RGB")
            im.thumbnail((360, 360))
            im.save(thumb, quality=85)
            item["thumb"] = thumb.name
    shutil.copyfile(stored, Path(cfg["comfy_input_dir"]) / item["comfy_name"])
    with lock:
        index = library_index()
        index.insert(0, item)
        save_json(LIBRARY / "library.json", index)
    return item


def add_output_to_library(cfg, job_id, folder=None):
    job = next((j for j in load_json(JOBS_PATH, []) if j["id"] == job_id), None)
    if not job or job.get("status") != "done":
        raise ValueError("这个工作还没有完成的视频")
    if job.get("image"):
        # 🎬 变成视频 and ＋加入素材库 on the same picture must not stack up copies in the library
        known = next((i for i in library_index() if i.get("from_job") == job_id), None)
        if known:
            return known
        tmp = OUTPUTS / f"_lib_{job_id}.png"
        comfy_download(cfg, job["image"], tmp)
        body = tmp.read_bytes()
        tmp.unlink(missing_ok=True)
        item = add_asset(cfg, job["image"]["filename"], body, folder)
        with lock:
            index = library_index()
            for i in index:
                if i["id"] == item["id"]:
                    i["from_job"] = job_id
            save_json(LIBRARY / "library.json", index)
        return dict(item, from_job=job_id)
    if job.get("full_video"):
        body, name = (OUTPUTS / job["full_video"]).read_bytes(), job["full_video"]
    elif job.get("local_video"):
        body, name = (OUTPUTS / job["local_video"]).read_bytes(), job["local_video"]
    else:
        v = job["video"]
        tmp = OUTPUTS / f"_lib_{job_id}.mp4"
        comfy_download(cfg, v, tmp)
        body, name = tmp.read_bytes(), v["filename"]
        tmp.unlink(missing_ok=True)
    return add_asset(cfg, name, body, folder)


def delete_asset(cfg, asset_id):
    with lock:
        index = library_index()
        item = next((i for i in index if i["id"] == asset_id), None)
        if item is None:
            return
        index.remove(item)
        save_json(LIBRARY / "library.json", index)
    for name in (item["file"], item.get("thumb")):
        if name:
            (LIBRARY / name).unlink(missing_ok=True)
    (Path(cfg["comfy_input_dir"]) / item["comfy_name"]).unlink(missing_ok=True)


def folder_action(b):
    """Create / rename / delete a library folder. Deleting a folder moves its assets back to the top level."""
    with lock:
        folders = load_json(FOLDERS_PATH, [])
        act = b.get("action")
        if act == "create":
            name = (b.get("name") or "").strip() or "新文件夹"
            folders.append({"id": uuid.uuid4().hex[:8], "name": name[:40], "created": time.time()})
        elif act == "rename":
            for f in folders:
                if f["id"] == b.get("id"):
                    f["name"] = ((b.get("name") or "").strip() or f["name"])[:40]
        elif act == "delete":
            folders = [f for f in folders if f["id"] != b.get("id")]
            index = library_index()
            for item in index:
                if item.get("folder") == b.get("id"):
                    item["folder"] = None
            save_json(LIBRARY / "library.json", index)
        else:
            raise ValueError("未知的文件夹动作")
        save_json(FOLDERS_PATH, folders)
        return folders


def move_assets(ids, folder):
    with lock:
        if folder and folder not in {f["id"] for f in load_json(FOLDERS_PATH, [])}:
            raise ValueError("文件夹不存在")
        index = library_index()
        for item in index:
            if item["id"] in ids:
                item["folder"] = folder or None
        save_json(LIBRARY / "library.json", index)
        return index


# ---------------------------------------------------------------- references

def asset(asset_id):
    item = next((i for i in library_index() if i["id"] == asset_id), None)
    if item is None:
        raise ValueError("素材已经不在素材库里了")
    return item


def resolve_mentions(text, tray):
    """Map @图片N mentions (N = position among tray items of that kind) to compact H3 tags.

    The extension source video is not a reference, so it is skipped when numbering.
    Only mentioned assets are used, numbered by first mention, like H3Easy's per-segment binding.
    Returns (text_with_tags, {"image": [...], "video": [...], "audio": [...]}).
    """
    index = {i["id"]: i for i in library_index()}
    by_kind = {"image": [], "video": [], "audio": []}
    for entry in tray:
        item = index.get(entry["id"])
        if item and not entry.get("extend"):
            by_kind[item["kind"]].append(dict(item, use_audio=entry.get("use_audio", True)))
    chosen = {"image": [], "video": [], "audio": []}
    assigned = {}

    def repl(m):
        kind = MENTION_KIND[m.group(1).lower() if m.group(1).isascii() else m.group(1)]
        n = int(m.group(2))
        pool = by_kind[kind]
        if not 1 <= n <= len(pool):
            raise ValueError(f"找不到参考素材 {m.group(0)}")
        key = (kind, n)
        if key not in assigned:
            chosen[kind].append(pool[n - 1])
            assigned[key] = len(chosen[kind])
        return f"<{LABEL[kind]} {assigned[key]}>"

    return MENTION_RE.sub(repl, text), chosen


def extend_source(req):
    """The tray video marked for extension (ref mode only), or None."""
    if req.get("mode", "ref") != "ref":
        return None
    marked = [t for t in req.get("tray", []) if t.get("extend")]
    if len(marked) > 1:
        raise ValueError("一次只能标记一支视频作为延伸")
    if not marked:
        return None
    item = asset(marked[0]["id"])
    if item["kind"] != "video":
        raise ValueError("只有视频可以标记为延伸")
    return item


def extend_last_frame(cfg, src):
    """Save the source's last frame into ComfyUI's input folder; the new clip continues from it."""
    name = f"h3t_last_{src['id']}.jpg"
    path = Path(cfg["comfy_input_dir"]) / name
    if not path.exists():
        last_frame(LIBRARY / src["file"]).convert("RGB").save(path, quality=95)
    return {"id": f"last_{src['id']}", "name": "延伸来源最后一帧", "kind": "image", "comfy_name": name,
            "path": str(path), "extend_frame": True}


def collect(cfg, req, text):
    """Resolve the request into (tagged_text, chosen media, task, extend source)."""
    mode = req.get("mode", "ref")
    if mode == "ref":
        tagged, chosen = resolve_mentions(text, req.get("tray", []))
        src = extend_source(req)
        if src:
            chosen["image"].append(extend_last_frame(cfg, src))
        return tagged, chosen, "Ref2VA", src
    chosen = {"image": [], "video": [], "audio": []}
    if mode == "frames":
        first, last = req.get("first_id"), req.get("last_id")
        if not first and not last:
            raise ValueError("首尾帧模式至少要放一张首帧或尾帧")
        for asset_id in (first, last):
            if asset_id:
                item = asset(asset_id)
                if item["kind"] != "image":
                    raise ValueError("首帧与尾帧必须是图片")
                chosen["image"].append(item)
        task = "FL2VA" if first and last else "I2VA" if first else "L2VA"
        return text, chosen, task, None
    return text, chosen, "T2VA", None


def media_path(item):
    return Path(item["path"]) if item.get("path") else LIBRARY / item["file"]


# ---------------------------------------------------------------- prompt rewriting

def load_skills(cfg):
    skills = []
    base = Path(cfg["skills_dir"])
    if base.is_dir():
        for d in sorted(base.iterdir()):
            if (d / "SKILL.md").is_file():
                skills.append({"id": d.name, "title": SKILL_NAMES.get(d.name, d.name)})
    return skills


def skill_text(cfg, skill_id):
    if not skill_id:
        return ""
    path = Path(cfg["skills_dir"]) / skill_id / "SKILL.md"
    if path.parent.parent != Path(cfg["skills_dir"]) or not path.is_file():
        raise ValueError(f"找不到导演 Skill：{skill_id}")
    return re.sub(r"^---\n.*?\n---\n", "", path.read_text(encoding="utf-8"), flags=re.S).strip()


def pad_square(im, side):
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((side, side))
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return canvas


def alignment_line(task, duration, last_shot=1):
    """The fixed first line the base guide requires for keyframe tasks (section 2.1)."""
    end = f"{duration:.2f}"
    if task == "I2VA":
        return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    if task == "FL2VA":
        return ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the "
                f"0.00-second mark of the target video; Picture 2 (from Shot {last_shot}) aligns with the "
                f"{end}-second mark of the target video.")
    if task == "L2VA":
        return ("How the reference pictures align with the target video — <Picture 1> (from "
                f"[Shot {last_shot}]) aligns with the {end}-second mark of the target video.")
    return ""


BASE_SECTIONS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
REF_SECTIONS = ("subject_definitions", "summary", "retention_analysis", "detailed_description") + BASE_SECTIONS[1:]


def normalize_base(text, task, duration):
    """Bring the rewriter's answer into the base guide's format.

    The rewriter was trained on Ref2VA, so for T2VA/I2VA/FL2VA/L2VA it sometimes answers in the
    six Ref2VA sections. Keep its description, map <Subject N> back to plain words, and rebuild the
    alignment line, which is formulaic anyway.
    """
    text = re.sub(r"^```\w*\n|\n```$", "", text.strip())
    keys = "|".join(REF_SECTIONS + BASE_SECTIONS[:1])
    parts = {}
    for m in re.finditer(rf"^\s*({keys})\s*:\s*(.*?)(?=^\s*(?:{keys})\s*:|\Z)", text, flags=re.S | re.M):
        parts[m.group(1)] = m.group(2).strip()
    body = parts.get("integrated_multimodal_description") or parts.get("detailed_description")
    if not body:
        body = text
        for line in text.splitlines():  # drop a stray alignment line; it is rebuilt below
            if line.startswith(("How the reference pictures", "For the target video")):
                body = text.replace(line, "", 1).strip()
    subjects = {}
    for m in re.finditer(r"<Subject (\d+)>\s+is\s+(.+)", parts.get("subject_definitions", "")):
        subjects[m.group(1)] = m.group(2).split(",")[0].strip().rstrip(".")
    body = re.sub(r"<Subject (\d+)>", lambda m: subjects.get(m.group(1), "the character"), body)
    shots = [int(n) for n in re.findall(r"\[Shot (\d+)\]", body)]
    out = []
    head = alignment_line(task, duration, max(shots) if shots else 1)
    if head:
        out += [head, ""]
    out.append("integrated_multimodal_description: " + body)
    out.append("\noverall_soundscape: " + (parts.get("overall_soundscape") or "N/A"))
    out.append("\nnon_diegetic_music: " + (parts.get("non_diegetic_music") or "N/A"))
    return "\n".join(out)


def raw_prompt(text, task, duration, chosen, src):
    """Final prompt when the rewriter is off."""
    if task == "Ref2VA":
        if src:
            k = len(chosen["image"])
            text += (f"\n<Picture {k}> is the last frame of the previous clip; the video continues directly from it.")
        return text
    head = alignment_line(task, duration)
    return (head + "\n\n" if head else "") + text


def rewrite_message(cfg, tagged_text, chosen, task, duration, skill_id, src):
    """The rewriter's input as (system text, user parts), parts = [("text", str) | ("image", PIL.Image)].

    Order and wording follow post_vllm.build_messages, so every backend sees the same message.
    """
    rw = cfg["rewriter"]
    side = int(rw["image_side"])
    names = ({"Subject": "主体", "Picture": "图片", "Video": "视频", "Audio": "音频"}
             if re.search(r"[㐀-鿿]", tagged_text) else
             {"Subject": "subject ", "Picture": "image ", "Video": "video ", "Audio": "audio "})
    original = re.sub(r"<(Subject|Picture|Video|Audio)\s+(\d+)>", lambda m: names[m[1]] + m[2], tagged_text.strip())

    text = f"Target video duration: {duration:.6f} seconds.\n"
    if task == "Ref2VA":
        if chosen["image"]:
            text += "Inspect the reference images labeled <Picture N> and use them according to the user's instructions.\n"
        if src:
            k = len(chosen["image"])
            text += (f"<Picture {k}> is the last frame of the previous clip. The target video is its direct continuation: "
                     f"it starts exactly from <Picture {k}> and carries the same scene, characters and motion forward.\n")
        if chosen["video"]:
            text += "Video frames are sparse samples of their labeled <Video N>; timestamps refer to source time, not target cuts.\n"
        if chosen["audio"]:
            text += ("The user has also provided reference audio, but you do not know its actual content and should not guess. "
                     "Enhance the prompt according to the user's instructions.\n")
    else:
        text += f"Task: {task}.\n"
        if task == "I2VA":
            text += "<Picture 1> is the actual first frame of the video at 0.00 seconds.\n"
        elif task == "FL2VA":
            text += f"<Picture 1> is the first frame at 0.00 seconds and <Picture 2> is the last frame at {duration:.2f} seconds.\n"
        elif task == "L2VA":
            text += f"<Picture 1> is the final frame of the video at {duration:.2f} seconds.\n"
    text += ("Choose shots that best express the original intent. "
             "Allocate shot durations and cut timing within the target duration according to content and pacing. "
             "Respect explicit shot requests, reference constraints and the guide's transition rules.\n")
    skill = skill_text(cfg, skill_id)
    if skill:
        text += ("Directing method for choreography and shot planning only; it never changes the guide's "
                 f"output format, reference labels, dialogue or duration:\n{skill}\n")
    text += f"Original prompt:\n{original}\n"

    parts = []
    for kind in ("image", "video", "audio"):
        for i, item in enumerate(chosen[kind], start=1):
            label = f"<{LABEL[kind]} {i}>"
            text += f"{CHINESE_NAME[kind]}{i} / reference {kind} {i}: {label}."
            if kind == "image":
                with Image.open(media_path(item)) as im:
                    parts += [("text", text), ("image", pad_square(im, side))]
                text = ""
            elif kind == "video":
                src_duration, frames = video_frames(media_path(item), int(rw["video_frames"]))
                text += f"{label} duration: {src_duration:.6f}s. Frames follow in source order."
                for ts, im in frames:
                    text += f"{label} frame near source time {ts:.6f}s."
                    parts += [("text", text), ("image", pad_square(im, side))]
                    text = ""
    if text:
        parts.append(("text", text))

    if task == "Ref2VA":
        system = SYSTEM_REF + Path(cfg["guides"]["ref"]).read_text(encoding="utf-8")
    else:
        system = SYSTEM_BASE.format(task=task) + Path(cfg["guides"]["base"]).read_text(encoding="utf-8")
    return system.strip(), parts


def jpeg_b64(im):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def rewrite_local(cfg, system, parts, job_id):
    """ComfyUI TextGenerate with the quantized H3 rewriter: raw Qwen3.5 chat text + vision images."""
    rw = cfg["rewriter"]
    body = "".join(p if kind == "text" else VISION for kind, p in parts)
    raw = (f"<|im_start|>system\n{system}<|im_end|>\n"
           f"<|im_start|>user\n{body.strip()}<|im_end|>\n<|im_start|>assistant\n")
    raw += "<think>\n" if rw["thinking"] else "<think>\n\n</think>\n\n"
    inp = Path(cfg["comfy_input_dir"])
    wf = {"1": {"class_type": "CLIPLoader", "inputs": {"clip_name": rw["model"], "type": "stable_diffusion", "device": "default"}}}
    batch, names = None, []
    for n, im in enumerate(p for kind, p in parts if kind == "image"):
        name = f"h3fe_rw_{job_id}_{n}.jpg"
        im.save(inp / name, quality=92)
        names.append(name)
        wf[f"i{n}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        if batch is None:
            batch = [f"i{n}", 0]
        else:
            wf[f"b{n}"] = {"class_type": "ImageBatch", "inputs": {"image1": batch, "image2": [f"i{n}", 0]}}
            batch = [f"b{n}", 0]
    gen = {"clip": ["1", 0], "prompt": raw, "max_length": int(rw["max_length"]),
           "sampling_mode": "on", "sampling_mode.temperature": float(rw["temperature"]),
           "sampling_mode.top_k": int(rw["top_k"]), "sampling_mode.top_p": float(rw["top_p"]),
           "sampling_mode.min_p": 0.0, "sampling_mode.repetition_penalty": 1.0,
           "sampling_mode.seed": random.randint(0, 2**31 - 1), "sampling_mode.presence_penalty": 0.0,
           "thinking": bool(rw["thinking"]), "use_default_template": True, "mtp": rw["mtp"]}
    if batch:
        gen["image"] = batch
    wf["2"] = {"class_type": "TextGenerate", "inputs": gen}
    wf["3"] = {"class_type": "PreviewAny", "inputs": {"source": ["2", 0]}}
    try:
        entry = wait_prompt(cfg, queue_prompt(cfg, wf))
    finally:
        for name in names:
            (inp / name).unlink(missing_ok=True)
    if cfg.get("free_after_rewrite"):
        try:
            comfy(cfg, "/free", {"unload_models": True, "free_memory": True})
        except Exception:
            pass
    return "".join(entry["outputs"].get("3", {}).get("text", [])).strip()


def http_json(url, payload=None, headers=None, timeout=600, retries=2):
    """JSON request; transient server errors (500/502/503, common on free Gemini/Gemma tiers) are retried."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (500, 502, 503) and retries > 0:
            time.sleep(3)
            return http_json(url, payload, headers, timeout, retries - 1)
        detail = e.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, list) and parsed:  # Google's OpenAI-compatible endpoint wraps errors in a list
                parsed = parsed[0]
            err = parsed.get("error", detail)
            detail = err.get("message", err) if isinstance(err, dict) else err
        except (ValueError, AttributeError):
            pass
        raise RuntimeError(f"HTTP {e.code}：{str(detail)[:600]}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"连不上端点：{e.reason}")


GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"


def rewrite_gemini(gm, rw, system, parts, max_tokens=None):
    if not gm.get("api_key"):
        raise ValueError("还没有填 Gemini API 密钥")
    model = (gm.get("model") or "gemini-3.8-flash").strip()
    contents = [{"text": p} if kind == "text" else {"inline_data": {"mime_type": "image/jpeg", "data": jpeg_b64(p)}}
                for kind, p in parts]
    payload = {"contents": [{"role": "user", "parts": contents}],
               "generationConfig": {"temperature": float(rw["temperature"]), "topP": float(rw["top_p"]),
                                    "maxOutputTokens": int(max_tokens or rw["max_length"])}}
    if system:
        payload["system_instruction"] = {"parts": [{"text": system}]}
    out = http_json(f"{GEMINI_BASE}/models/{urllib.parse.quote(model)}:generateContent", payload,
                    {"x-goog-api-key": gm["api_key"]})
    try:
        return "".join(p.get("text", "") for p in out["candidates"][0]["content"]["parts"] if not p.get("thought")).strip()
    except (KeyError, IndexError):
        raise RuntimeError("Gemini 没有返回内容：" + json.dumps(out, ensure_ascii=False)[:400])


def openai_url(base):
    base = (base or "").strip().rstrip("/")
    if not base:
        raise ValueError("还没有填 OpenAI 兼容接口地址")
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


def rewrite_openai(oa, rw, system, parts, max_tokens=None):
    content = [{"type": "text", "text": p} if kind == "text" else
               {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpeg_b64(p)}} for kind, p in parts]
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    payload = {"model": (oa.get("model") or "").strip() or "default", "messages": messages,
               "temperature": float(rw["temperature"]), "top_p": float(rw["top_p"]),
               "max_tokens": int(max_tokens or rw["max_length"])}
    headers = {"Authorization": "Bearer " + oa["api_key"]} if oa.get("api_key") else {}
    out = http_json(openai_url(oa.get("base_url")), payload, headers)
    try:
        text = out["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("端点没有返回内容：" + json.dumps(out, ensure_ascii=False)[:400])
    if isinstance(text, list):
        text = "".join(c.get("text", "") for c in text)
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def rewrite(cfg, req):
    rw = cfg["rewriter"]
    provider = rw.get("provider", "local")
    if provider == "local" and not engine_capabilities(cfg).get("supports_local_rewriter"):
        raise ValueError("当前引擎档位未内置本地 9B 改写模型，请在设定中切换 Gemini 或 OpenAI 兼容接口")
    tagged, chosen, task, src = collect(cfg, req, req["prompt"])
    duration = float(req["seconds"])
    system, parts = rewrite_message(cfg, tagged, chosen, task, duration, req.get("skill"), src)
    t0 = time.time()
    if provider == "gemini":
        text = rewrite_gemini(rw["gemini"], rw, system, parts)
    elif provider == "openai":
        text = rewrite_openai(rw["openai"], rw, system, parts)
    else:
        text = rewrite_local(cfg, system, parts, uuid.uuid4().hex[:8])
    text = re.sub(r"^```\w*\n|\n```$", "", text.strip())
    if task != "Ref2VA":
        text = normalize_base(text, task, duration)
    used = round(time.time() - t0, 1)
    with lock:
        stats = load_json(STATS_PATH, DEFAULT_STATS)
        stats["rewrite"] = round(stats["rewrite"] * 0.6 + used * 0.4, 1)
        save_json(STATS_PATH, stats)
    return {"prompt": text, "seconds_used": used, "task": task, "provider": provider}


def test_rewriter(cfg, body):
    """Settings' 验证 button: a tiny POST to the chosen endpoint, plus its model list when it offers one.

    An empty api_key in the form means "keep the stored key" (the browser never receives stored keys).
    """
    provider = body.get("provider")
    if provider not in ("gemini", "openai"):
        raise ValueError("本地小模型不需要验证")
    conf = dict(cfg["rewriter"].get(provider, {}))
    conf.update({k: v for k, v in (body.get("conf") or {}).items() if v not in ("", None)})
    rw = dict(cfg["rewriter"], temperature=0.2, top_p=0.9)
    ping = [("text", "Reply with the single word OK.")]
    t0 = time.time()
    models = []
    if provider == "gemini":
        reply = rewrite_gemini(conf, rw, "", ping, max_tokens=512)
        try:
            listed = http_json(f"{GEMINI_BASE}/models?pageSize=200", headers={"x-goog-api-key": conf["api_key"]}, timeout=30)
            models = [m["name"].split("/", 1)[-1] for m in listed.get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", []) and "gemini" in m["name"]]
        except Exception:
            pass
    else:
        reply = rewrite_openai(conf, rw, "", ping, max_tokens=512)
        try:
            base = openai_url(conf.get("base_url")).rsplit("/chat/completions", 1)[0]
            headers = {"Authorization": "Bearer " + conf["api_key"]} if conf.get("api_key") else {}
            models = [m["id"] for m in http_json(base + "/models", headers=headers, timeout=20).get("data", [])]
        except Exception:
            pass
    return {"ok": True, "reply": reply[:80], "ms": int((time.time() - t0) * 1000), "models": models}


# ---------------------------------------------------------------- video generation

def round32(x):
    return max(32, int(round(x / 32)) * 32)


def dims(aspect, resolution, auto_size=None):
    """aspect "auto" follows auto_size (first frame / extension source) and falls back to 16:9."""
    short = int(resolution.rstrip("pP"))
    if aspect == "auto" and auto_size:
        a, b = auto_size
    else:
        a, b = ASPECTS.get(aspect, (16, 9))
    w, h = (short * a / b, short) if a >= b else (short, short * b / a)
    return round32(w), round32(h)


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError("找不到 ffmpeg：延伸视频需要 ffmpeg")


def conform(src_path, dest, width, height, has_audio, tail=None):
    """Re-encode (the tail of) a video at 24 fps and the generation size, always with a stereo track."""
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error"]
    if tail:
        cmd += ["-sseof", f"-{tail}"]
    cmd += ["-i", str(src_path)]
    if not has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
    cmd += ["-vf", f"fps={FPS},scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1",
            "-map", "0:v:0", "-map", "0:a:0" if has_audio else "1:a:0", "-shortest",
            "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(dest)]
    subprocess.run(cmd, check=True, capture_output=True)


def join_clips(first, second, dest):
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(first), "-i", str(second), "-filter_complex",
           "[0:a]aresample=48000,aformat=channel_layouts=stereo[a0];[1:a]aresample=48000,aformat=channel_layouts=stereo[a1];"
           "[0:v][a0][1:v][a1]concat=n=2:v=1:a=1[v][a]",
           "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dest)]
    subprocess.run(cmd, check=True, capture_output=True)


def bypass(wf, node_id, port="model"):
    """Remove a pass-through node and wire its consumers to its input."""
    upstream = wf[node_id]["inputs"][port]
    for other in wf.values():
        for k, v in other["inputs"].items():
            if v == [node_id, 0]:
                other["inputs"][k] = upstream
    del wf[node_id]


_ATTN_NODE_STATE = {"ok": False}
_SPARSE_NODE_STATE = {"present": False, "spark": False, "text_and_audio": False}


def normalize_attention_backend(value):
    key = str(value or "").strip().lower()
    if key in {"spark", "spark_attn", "spark-attn", "spark attention", "sparkattention"}:
        return "spark"
    if key in {"sage", "sageattention", "sage_attention", "sage attention"}:
        return "sage"
    if key in {"pytorch", "sdpa", "pytorch_attention", "pytorch attention"}:
        return "pytorch"
    return "comfy_kitchen"


def has_attention_backend_node(cfg):
    if _ATTN_NODE_STATE["ok"]:
        return True
    try:
        info = comfy(cfg, "/object_info/MiniMaxAttentionBackend", timeout=5)
        if "MiniMaxAttentionBackend" in (info or {}):
            _ATTN_NODE_STATE["ok"] = True
    except Exception:
        pass
    return _ATTN_NODE_STATE["ok"]


def probe_sparse_attention(cfg):
    if _SPARSE_NODE_STATE["present"]:
        return dict(_SPARSE_NODE_STATE)
    caps = {"present": False, "spark": False, "text_and_audio": False}
    try:
        info = comfy(cfg, "/object_info/BlockSparseAttention", timeout=5)
        node_info = (info or {}).get("BlockSparseAttention")
        if isinstance(node_info, dict):
            caps["present"] = True
            req = ((node_info.get("input") or {}).get("required") or {})
            sel = req.get("selection")
            if isinstance(sel, (list, tuple)) and len(sel) > 1 and isinstance(sel[1], dict):
                opts = sel[1].get("options") or []
                caps["spark"] = any(isinstance(o, dict) and o.get("key") == "spark-attn" for o in opts)
            sink = req.get("sink_conditioning")
            if isinstance(sink, (list, tuple)) and sink and isinstance(sink[0], (list, tuple)):
                caps["text_and_audio"] = "text_and_audio" in sink[0]
            _SPARSE_NODE_STATE.update(caps)
    except Exception:
        pass
    return caps


def choose_spark_sink(task, chosen, sparse_caps):
    if not sparse_caps.get("text_and_audio"):
        return "exact_kv_and_rows"
    chosen = chosen or {}
    if task == "Ref2VA" and (len(chosen.get("video") or []) > 0 or len(chosen.get("image") or []) >= 3):
        return "text_and_audio"
    return "exact_kv_and_rows"


def apply_attention_backend(wf, cfg, task=None, chosen=None):
    if not isinstance(wf, dict):
        return wf
    backend = normalize_attention_backend((cfg or {}).get("attention_backend"))
    dense_backend = "comfy_kitchen" if backend == "spark" else backend
    if "331" in wf and isinstance(wf["331"], dict):
        if has_attention_backend_node(cfg):
            model_inp = (wf["331"].get("inputs") or {}).get("model")
            wf["331"] = {
                "class_type": "MiniMaxAttentionBackend",
                "inputs": {
                    "attention": dense_backend,
                    "model": model_inp,
                },
            }
        elif dense_backend == "sage":
            bypass(wf, "331")
        elif dense_backend == "pytorch":
            wf["331"].setdefault("inputs", {})["attention"] = "pytorch attention"
        else:
            wf["331"].setdefault("inputs", {})["attention"] = "comfy kitchen attention"
    if "332" in wf and isinstance(wf["332"], dict) and backend == "spark":
        sparse_caps = probe_sparse_attention(cfg)
        if sparse_caps["spark"]:
            model_inp = (wf["332"].get("inputs") or {}).get("model")
            wf["332"] = {
                "class_type": "BlockSparseAttention",
                "inputs": {
                    "model": model_inp,
                    "selection": "spark-attn",
                    "selection.keep_percent": 20.0,
                    "start_percent": 0.2,
                    "end_percent": 1.0,
                    "dense_blocks": "",
                    "min_tokens": 12288,
                    "extra_tokens": 0,
                    "sink_conditioning": choose_spark_sink(task, chosen, sparse_caps),
                    "verbose": True,
                },
            }
    elif "iu" in wf and "iattn" not in wf and has_attention_backend_node(cfg):
        wf["iattn"] = {
            "class_type": "MiniMaxAttentionBackend",
            "inputs": {
                "attention": dense_backend,
                "model": ["iu", 0],
            },
        }
        for node_id, node in wf.items():
            if node_id == "iattn" or not isinstance(node, dict):
                continue
            for k, v in (node.get("inputs") or {}).items():
                if v == ["iu", 0]:
                    node["inputs"][k] = ["iattn", 0]
    return wf


    # ---------------------------------------------------------------- DWD / Tela builders & helpers
def snap_h3_frames(seconds):
    f = max(22, min(362, round(float(seconds) * FPS)))
    k = max(1, min(21, round((f - 5) / 17.0)))
    return 17 * k + 5


def dwd_stage1_size(width, height):
    """Low-res Stage-1 size (~0.55x scale, mod 32) matching DWD UltraFrame 2+1 / 3+1 presets."""
    return max(256, round32(width * 0.54)), max(256, round32(height * 0.54))


def build_dwd_generate(cfg, final_text, chosen, task, req, size, src_job=None):
    width, height = size
    low_w, low_h = dwd_stage1_size(width, height)
    dwd_mode = normalize_dwd_mode(req.get("dwd_mode") or cfg.get("dwd_mode"))
    decode_mode = normalize_decode_mode(req.get("decode_mode") or cfg.get("decode_mode"))
    mode_label = DWD_MODE_MAP[dwd_mode]
    total_steps, low_steps = DWD_MODE_STEPS[dwd_mode]
    frames = snap_h3_frames(req["seconds"])
    seed = req.get("seed")
    seed = int(seed) if seed not in (None, "", -1) else random.randint(0, 2**48)

    wf = {
        "dwd_u": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
        "dwd_l": {"class_type": "DWDUltraFrameLoader", "inputs": {
            "model": ["dwd_u", 0],
            "adapter_name": "DWD_Ultraframe.safetensors",
            "adapter_strength": 1.0,
            "shift_video": 12.0,
            "shift_audio": 6.0,
            "enable_sparse_attention": False,
            "dense_blocks": "0, 1",
            "sparse_tau": 1.0,
            "sparse_start_percent": 0.0,
            "auto_download_if_missing": False,
            "attention_preset": "Full Dense (all 50 blocks — Slowest)",
        }},
        "dwd_c": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
        "dwd_v": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
        "dwd_av": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "dwd_up_m": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": "h3_upscaler_lms_v0.1.safetensors"}},
        "dwd_cfg": {"class_type": "DWDUltraFrameConfig", "inputs": {
            "mode": mode_label,
            "resolution_preset": "Custom (use Low-Res & High-Res below)",
            "low_res_width": low_w,
            "low_res_height": low_h,
            "high_res_width": width,
            "high_res_height": height,
            "frames": frames,
            "snap_valid_frames": True,
            "model": ["dwd_l", 0],
        }},
    }

    model_ref = ["dwd_l", 0]
    backend = normalize_attention_backend(cfg.get("attention_backend"))
    dense_backend = "comfy_kitchen" if backend == "spark" else backend
    if min(width, height) >= 1000 and has_chunk_ffn(cfg):
        wf["401"] = {"class_type": "MiniMaxChunkFeedForward", "inputs": {"chunks": 2, "seq_threshold": 24576, "model": model_ref}}
        model_ref = ["401", 0]
    if has_attention_backend_node(cfg):
        wf["331"] = {"class_type": "MiniMaxAttentionBackend", "inputs": {"attention": dense_backend, "model": model_ref}}
        model_ref = ["331", 0]
    sparse_caps = probe_sparse_attention(cfg)
    if backend == "spark" and sparse_caps["spark"]:
        wf["332"] = {
            "class_type": "BlockSparseAttention",
            "inputs": {
                "model": model_ref,
                "selection": "spark-attn",
                "selection.keep_percent": 20.0,
                "start_percent": 0.0,
                "end_percent": 1.0,
                "dense_blocks": "0, 1",
                "min_tokens": 12288,
                "extra_tokens": 0,
                "sink_conditioning": choose_spark_sink(task, chosen, sparse_caps),
                "verbose": True,
            },
        }
        model_ref = ["332", 0]
    elif sparse_caps["present"]:
        wf["332"] = {
            "class_type": "BlockSparseAttention",
            "inputs": {
                "model": model_ref,
                "selection": "sol-attn",
                "selection.tau": 1.0,
                "start_percent": 0.0,
                "end_percent": 1.0,
                "dense_blocks": "0, 1",
                "min_tokens": 12288,
                "extra_tokens": 256,
                "sink_conditioning": "exact_kv_and_rows",
                "verbose": False,
            },
        }
        model_ref = ["332", 0]

    if task == "Ref2VA":
        for stage, nid, ref_sz, w_idx, h_idx in (("s1", "dwd_cond1", "match", 0, 1), ("s2", "dwd_cond2", "max", 2, 3)):
            cond = {
                "clip": ["dwd_c", 0], "vae": ["dwd_v", 0], "audio_vae": ["dwd_av", 0],
                "prompt": final_text, "width": ["dwd_cfg", w_idx], "height": ["dwd_cfg", h_idx],
                "length": ["dwd_cfg", 4], "ref_image_size": ref_sz,
            }
            for i, item in enumerate(chosen["image"]):
                if stage == "s1":
                    wf[f"ri{i}"] = {"class_type": "LoadImage", "inputs": {"image": item["comfy_name"]}}
                cond[f"ref_images.ref_image_{i}"] = [f"ri{i}", 0]
            for i, item in enumerate(chosen["video"]):
                if stage == "s1":
                    wf[f"rv{i}"] = {"class_type": "LoadVideo", "inputs": {"file": item["comfy_name"]}}
                    wf[f"rc{i}"] = {"class_type": "GetVideoComponents", "inputs": {"video": [f"rv{i}", 0]}}
                cond[f"ref_videos.ref_video_{i}"] = [f"rc{i}", 0]
                if item.get("has_audio") and item.get("use_audio", True):
                    cond[f"ref_video_audios.ref_video_audio_{i}"] = [f"rc{i}", 1]
            for i, item in enumerate(chosen["audio"]):
                if stage == "s1":
                    wf[f"ra{i}"] = {"class_type": "LoadAudio", "inputs": {"audio": item["comfy_name"]}}
                cond[f"ref_audios.ref_audio_{i}"] = [f"ra{i}", 0]
            wf[nid] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": cond}
    else:
        slots = {"I2VA": ["first_frame"], "FL2VA": ["first_frame", "last_frame"], "L2VA": ["last_frame"]}.get(task, [])
        for stage, nid, w_idx, h_idx in (("s1", "dwd_cond1", 0, 1), ("s2", "dwd_cond2", 2, 3)):
            cond = {
                "clip": ["dwd_c", 0], "vae": ["dwd_v", 0], "prompt": final_text,
                "width": ["dwd_cfg", w_idx], "height": ["dwd_cfg", h_idx], "length": ["dwd_cfg", 4],
            }
            for i, (slot, item) in enumerate(zip(slots, chosen["image"])):
                if stage == "s1":
                    wf[f"kf{i}"] = {"class_type": "LoadImage", "inputs": {"image": item["comfy_name"]}}
                wf[f"ks_{stage}_{i}"] = {"class_type": "ImageScale", "inputs": {
                    "image": [f"kf{i}", 0], "upscale_method": "lanczos",
                    "width": ["dwd_cfg", w_idx], "height": ["dwd_cfg", h_idx], "crop": "center",
                }}
                cond[slot] = [f"ks_{stage}_{i}", 0]
            wf[nid] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": cond}

    pos1 = ["dwd_cond1", 0]
    pos2 = ["dwd_cond2", 0]
    trim_src = None
    if src_job:
        ext = cfg["extend"]
        wf["ev"] = {"class_type": "LoadVideo", "inputs": {"file": src_job["tail_name"]}}
        wf["ec"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["ev", 0]}}
        wf["mc"] = {"class_type": "MiniMaxH3MotionContext", "inputs": {
            "conditioning": pos1, "vae": ["dwd_v", 0], "latent": ["dwd_cond1", 1],
            "context_length": str(ext["context_length"]), "audio_context_length": int(ext["audio_context_length"]),
            "context_frames": ["ec", 0], "audio_vae": ["dwd_av", 0], "context_audio": ["ec", 1]}}
        pos1 = ["mc", 0]
        wf["mc2"] = {"class_type": "MiniMaxH3MotionContext", "inputs": {
            "conditioning": pos2, "vae": ["dwd_v", 0], "latent": ["dwd_cond2", 1],
            "context_length": str(ext["context_length"]), "audio_context_length": int(ext["audio_context_length"]),
            "context_frames": ["ec", 0], "audio_vae": ["dwd_av", 0], "context_audio": ["ec", 1]}}
        pos2 = ["mc2", 0]
        trim_src = ["mc2", 1]

    wf["dwd_sel"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    wf["dwd_n1"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    wf["dwd_g1"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": pos1}}
    wf["dwd_s1"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["dwd_n1", 0], "guider": ["dwd_g1", 0], "sampler": ["dwd_sel", 0],
        "sigmas": ["dwd_cfg", 5], "latent_image": ["dwd_cond1", 1],
    }}
    wf["dwd_up"] = {"class_type": "MiniMaxH3LatentUpscaleWithModel", "inputs": {
        "model": ["dwd_up_m", 0], "samples": ["dwd_s1", 1],
        "width": ["dwd_cfg", 2], "height": ["dwd_cfg", 3],
    }}
    wf["dwd_n2"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed + 1}}
    wf["dwd_g2"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": pos2}}
    wf["dwd_s2"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["dwd_n2", 0], "guider": ["dwd_g2", 0], "sampler": ["dwd_sel", 0],
        "sigmas": ["dwd_cfg", 6], "latent_image": ["dwd_up", 0],
    }}

    if decode_mode == "full_vae":
        wf["dwd_dec"] = {"class_type": "VAEDecode", "inputs": {"samples": ["dwd_s2", 0], "vae": ["dwd_v", 0]}}
    else:
        wf["dwd_dec"] = {"class_type": "DWDUltraFrameDecode", "inputs": {"samples": ["dwd_s2", 0]}}
    wf["dwd_adec"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["dwd_s2", 0], "vae": ["dwd_av", 0]}}

    images, audio = ["dwd_dec", 0], ["dwd_adec", 0]
    if src_job:
        wf["mt"] = {"class_type": "MiniMaxH3MotionContextTrim", "inputs": {
            "images": images, "trim_frames": trim_src, "audio": audio, "fps": float(FPS), "match_tail": True}}
        images, audio = ["mt", 0], ["mt", 1]
    wf["cv"] = {"class_type": "CreateVideo", "inputs": {"images": images, "audio": audio, "fps": float(FPS)}}
    wf["sv"] = {"class_type": "SaveVideo", "inputs": {"video": ["cv", 0], "filename_prefix": "H3Toybox/h3t",
                                                      "format": "mp4", "format.codec": "h264"}}
    return wf, seed, total_steps, low_steps, decode_mode


def tela_request(cfg, method, path, payload=None, timeout=60):
    base = (cfg.get("tela_url") or "http://127.0.0.1:8765").rstrip("/")
    url = base + path
    body = None
    headers = {}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(body))
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            ctype = r.headers.get("Content-Type", "")
            if "application/json" in ctype or raw.lstrip().startswith(b"{"):
                return json.loads(raw.decode("utf-8"))
            return raw
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:800]
        raise RuntimeError(f"Tela HTTP {e.code}：{detail}")


def check_tela_zero_vae_guard(cfg, width, height, frames):
    """Single-window VRAM threshold guard to prevent tela zero-VAE sliding-window HTTP 500."""
    vram_gib = float(cfg.get("gpu_vram_gib") or 0.0)
    if vram_gib <= 0.0:
        return True, ""
    mp = (width * height) / 1_000_000.0
    frame_scale = max(1.0, float(frames) / 124.0)
    if mp <= 1.15:
        need_gib = 5.8 * frame_scale
    elif mp <= 2.35:
        need_gib = 8.7 * frame_scale
    else:
        need_gib = 12.0 * frame_scale
    # Reserve ~1.5 GiB for runtime/host overhead on top of internal VRAM pool
    if vram_gib - 1.5 < need_gib:
        return False, f"当前显存 {vram_gib:.1f} GiB 低于单窗零 VAE 门槛（约需 {need_gib + 1.5:.1f} GiB），已自动切换完整 VAE 滑窗防报错"
    return True, ""


def build_tela_video_payload(cfg, final_text, chosen, task, req, size, src_job=None, out_path=None):
    width, height = size
    frames = snap_h3_frames(req["seconds"])
    seed = req.get("seed")
    seed_val = int(seed) if seed not in (None, "", -1) else random.randint(0, 2**48)
    decode_mode = normalize_decode_mode(req.get("decode_mode") or cfg.get("decode_mode"))
    eff_task = str(task)
    if eff_task == "Ref2VA":
        has_refs = any(chosen.get(k) for k in ("image", "video", "audio"))
        if not src_job and not has_refs:
            eff_task = "T2VA"
        elif (
            src_job
            and not chosen.get("video")
            and not chosen.get("audio")
            and len(chosen.get("image") or []) == 1
            and chosen["image"][0].get("extend_frame")
        ):
            eff_task = "I2VA"

    fallback_reason = ""
    if eff_task != "Ref2VA" and decode_mode == "zero_vae":
        ok_win, reason = check_tela_zero_vae_guard(cfg, width, height, frames)
        if not ok_win:
            decode_mode = "full_vae"
            fallback_reason = reason

    acc = str(cfg.get("accelerator") or "L4").strip().upper()
    if eff_task == "Ref2VA":
        model = "minimax-h3-ref2va-nvfp4.safetensors" if acc == "G4" else "minimax-h3-ref2va-int4.safetensors"
        refs = [str(media_path(item)) for kind in ("image", "video", "audio") for item in chosen[kind]]
        payload = {
            "model": model,
            "prompt": final_text,
            "size": f"{width}x{height}",
            "frames": frames,
            "seed": seed_val,
            "audio": "generate",
            "sampler": "lcm",
            "cfg": 1.0,
            "options": [
                "lora=none",
                "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch",
                "spark=on",
                "ref-cache=auto",
                "knots=1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0",
            ],
        }
        if refs:
            payload["refs"] = refs
        if out_path is not None:
            payload["out"] = str(out_path)
        # Ref2VA uses Pika 6-step full VAE decode (not Pi-H3 DWD)
        return payload, seed_val, 6, 0, "full_vae", "tela:ref2va_pika_6step", False, fallback_reason

    options = ["lora=none", "shift=12/3", "spark=on"]
    if decode_mode == "zero_vae":
        options.append("dwd-adapter=pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors")
    else:
        options.append("lora=pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors:1.0")
    payload = {
        "model": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "prompt": final_text,
        "size": f"{width}x{height}",
        "frames": frames,
        "seed": seed_val,
        "audio": "generate",
        "sampler": "piflow",
        "steps": 4,
        "cfg": 1.0,
        "options": options,
    }
    if eff_task == "I2VA" and chosen["image"]:
        payload["first_frame"] = str(media_path(chosen["image"][0]))
    elif eff_task == "FL2VA" and len(chosen["image"]) >= 2:
        payload["first_frame"] = str(media_path(chosen["image"][0]))
        payload["last_frame"] = str(media_path(chosen["image"][1]))
    elif eff_task == "L2VA" and chosen["image"]:
        payload["last_frame"] = str(media_path(chosen["image"][0]))
    if src_job and src_job.get("first_frame_path") and not payload.get("first_frame"):
        payload["first_frame"] = src_job["first_frame_path"]
    if out_path is not None:
        payload["out"] = str(out_path)
    return payload, seed_val, 4, 0, decode_mode, "tela:pih3_1_5_4step", True, fallback_reason


SERVER_STARTED = time.time()
_TELA_QUEUE = queue.Queue()
_TELA_ACTIVE = set()
_TELA_LOCK = threading.Lock()
_TELA_WORKER_STARTED = False


def _update_tela_job_record(job_id, fields):
    with lock:
        jobs = load_json(JOBS_PATH, [])
        for j in jobs:
            if j.get("id") == job_id:
                j.update(fields)
                break
        save_json(JOBS_PATH, jobs)


def _record_tela_stats(job, wall_s, post_s=None):
    bkey = stats_bucket_key(job)
    lin, _ = scales(job)
    with lock:
        stats = load_json(STATS_PATH, DEFAULT_STATS)
        buckets = stats.setdefault("buckets", {})
        bstats = buckets.get(bkey) or default_stats_for_bucket(bkey)
        runs = int(bstats.get("runs") or 0)
        wall_norm = max(1.0, float(wall_s))
        bstats["wall"] = round(bstats["wall"] * 0.6 + wall_norm * 0.4, 3) if runs and bstats.get("wall") else round(wall_norm, 3)
        if post_s is not None and post_s >= 0:
            pnorm = max(0.1, float(post_s) / max(0.1, lin))
            bstats["post"] = round(bstats["post"] * 0.6 + pnorm * 0.4, 3) if runs else round(pnorm, 3)
        bstats["runs"] = runs + 1
        buckets[bkey] = bstats
        save_json(STATS_PATH, stats)


def _run_tela_task(cfg, job_id, payload, out_name, tmp_name):
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    tmp_dest = OUTPUTS / tmp_name
    dest = OUTPUTS / out_name
    try:
        started_ts = time.time()
        _update_tela_job_record(job_id, {"status": "running", "started": started_ts})
        res = tela_request(cfg, "POST", "/render", payload, timeout=1800)
        if not tmp_dest.is_file() or tmp_dest.stat().st_size <= 0:
            raise RuntimeError("Tela 渲染完成但未生成有效的输出视频文件")
        tmp_dest.replace(dest)
        finished_ts = time.time()
        with lock:
            cur_job = next((dict(j) for j in load_json(JOBS_PATH, []) if j.get("id") == job_id), None)
        if isinstance(res, dict) and cur_job:
            wall_s = float(res.get("wall_ms") or 0.0) / 1000.0
            decode_s = float(res.get("decode_ms") or 0.0) / 1000.0
            if wall_s <= 0:
                wall_s = max(1.0, finished_ts - started_ts)
            _record_tela_stats(cur_job, wall_s, decode_s if res.get("decode_ms") is not None else None)
        fields = {"local_video": out_name, "finished": finished_ts}
        if cur_job and cur_job.get("extend"):
            fields["status"] = "joining"
            _update_tela_job_record(job_id, fields)
            cur_job.update(fields)
            threading.Thread(target=join_worker, args=(cfg, dict(cur_job)), daemon=True).start()
        else:
            fields["status"] = "done"
            _update_tela_job_record(job_id, fields)
    except Exception as e:
        _update_tela_job_record(job_id, {"status": "error", "error": str(e), "finished": time.time()})
    finally:
        tmp_dest.unlink(missing_ok=True)
        with _TELA_LOCK:
            _TELA_ACTIVE.discard(job_id)


def _tela_worker_loop():
    while True:
        item = _TELA_QUEUE.get()
        try:
            _run_tela_task(*item)
        finally:
            _TELA_QUEUE.task_done()


def _ensure_tela_worker():
    global _TELA_WORKER_STARTED
    with _TELA_LOCK:
        if _TELA_WORKER_STARTED:
            return
        threading.Thread(target=_tela_worker_loop, daemon=True, name="tela-worker").start()
        _TELA_WORKER_STARTED = True


def _enqueue_tela_job(cfg, job_id, payload, out_name, tmp_name):
    _ensure_tela_worker()
    with _TELA_LOCK:
        _TELA_ACTIVE.add(job_id)
    _TELA_QUEUE.put((cfg, job_id, payload, out_name, tmp_name))


def build_generate(cfg, final_text, chosen, task, req, size, src_job=None):
    wf = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    # preview-only nodes are not needed behind a web frontend
    if "329" in wf:
        bypass(wf, "329")
    for node_id in PREVIEW_ONLY:
        wf.pop(node_id, None)
    width, height = size
    if N_CHUNK in wf:
        if min(width, height) >= 1000 and has_chunk_ffn(cfg):
            wf[N_CHUNK]["inputs"]["chunks"] = 2
            wf[N_CHUNK]["inputs"]["seq_threshold"] = 24576
        else:
            bypass(wf, N_CHUNK)

    if task == "Ref2VA":
        ref = wf[N_COND]["inputs"]
        for k in [k for k in ref if k.startswith("ref_") and "." in k]:  # autogrow slots only
            del ref[k]
        for i, item in enumerate(chosen["image"]):
            wf[f"ri{i}"] = {"class_type": "LoadImage", "inputs": {"image": item["comfy_name"]}}
            ref[f"ref_images.ref_image_{i}"] = [f"ri{i}", 0]
        for i, item in enumerate(chosen["video"]):
            wf[f"rv{i}"] = {"class_type": "LoadVideo", "inputs": {"file": item["comfy_name"]}}
            wf[f"rc{i}"] = {"class_type": "GetVideoComponents", "inputs": {"video": [f"rv{i}", 0]}}
            ref[f"ref_videos.ref_video_{i}"] = [f"rc{i}", 0]
            if item.get("has_audio") and item.get("use_audio", True):
                ref[f"ref_video_audios.ref_video_audio_{i}"] = [f"rc{i}", 1]
        for i, item in enumerate(chosen["audio"]):
            wf[f"ra{i}"] = {"class_type": "LoadAudio", "inputs": {"audio": item["comfy_name"]}}
            ref[f"ref_audios.ref_audio_{i}"] = [f"ra{i}", 0]
        ref["prompt"] = final_text
        ref["width"], ref["height"] = width, height
    else:  # T2VA / I2VA / FL2VA / L2VA share the stock image-to-video conditioning
        old = wf[N_COND]["inputs"]
        node = {"clip": [N_CLIP, 0], "vae": [N_VAE, 0], "prompt": final_text, "width": width, "height": height,
                "length": old["length"]}
        frames = chosen["image"]
        slots = {"I2VA": ["first_frame"], "FL2VA": ["first_frame", "last_frame"], "L2VA": ["last_frame"]}.get(task, [])
        for i, (slot, item) in enumerate(zip(slots, frames)):
            wf[f"kf{i}"] = {"class_type": "LoadImage", "inputs": {"image": item["comfy_name"]}}
            wf[f"ks{i}"] = {"class_type": "ImageScale", "inputs": {"image": [f"kf{i}", 0], "upscale_method": "lanczos",
                                                                    "width": width, "height": height, "crop": "center"}}
            node[slot] = [f"ks{i}", 0]
        wf[N_COND] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": node}

    wf[N_SECONDS]["inputs"]["value"] = float(req["seconds"])
    total, low = cfg["steps"]["fast" if req.get("fast", True) else "normal"]
    wf[N_SCHED]["inputs"]["steps"], wf[N_SAMPLER]["inputs"]["transition_step"] = int(total), int(low)
    seed = req.get("seed")
    wf[N_SAMPLER]["inputs"]["seed"] = int(seed) if seed not in (None, "", -1) else random.randint(0, 2**48)

    images, audio = [N_DECODE, 0], [N_ADECODE, 0]
    if src_job:  # pin the source tail into the head of the clip, then cut the pinned frames off again
        ext = cfg["extend"]
        wf["ev"] = {"class_type": "LoadVideo", "inputs": {"file": src_job["tail_name"]}}
        wf["ec"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["ev", 0]}}
        wf["mc"] = {"class_type": "MiniMaxH3MotionContext", "inputs": {
            "conditioning": [N_BRIDGE, 0], "vae": [N_VAE, 0], "latent": [N_COND, 1],
            "context_length": str(ext["context_length"]), "audio_context_length": int(ext["audio_context_length"]),
            "context_frames": ["ec", 0], "audio_vae": [N_AVAE, 0], "context_audio": ["ec", 1]}}
        wf[N_SAMPLER]["inputs"]["positive"] = ["mc", 0]
        wf["mt"] = {"class_type": "MiniMaxH3MotionContextTrim", "inputs": {
            "images": images, "trim_frames": ["mc", 1], "audio": audio, "fps": float(FPS), "match_tail": True}}
        images, audio = ["mt", 0], ["mt", 1]

    wf["cv"] = {"class_type": "CreateVideo", "inputs": {"images": images, "audio": audio, "fps": float(FPS)}}
    wf["sv"] = {"class_type": "SaveVideo", "inputs": {"video": ["cv", 0], "filename_prefix": "H3Toybox/h3t",
                                                      "format": "mp4", "format.codec": "h264"}}

    intensity = req.get("intensity", "off")
    mult = cfg["intensity_multipliers"].get(intensity)
    for node_id in cfg["loras"]["action"]:
        node = wf.get(node_id)
        if node is None:
            continue
        if mult is None:  # intensity off: bypass by rewiring consumers to this LoRA's input model
            bypass(wf, node_id)
        else:
            node["inputs"]["strength_model"] = round(node["inputs"]["strength_model"] * mult, 4)
    apply_attention_backend(wf, cfg, task=task, chosen=chosen)
    return wf, wf[N_SAMPLER]["inputs"]["seed"]


def generate(cfg, req):
    mode = req.get("mode", "ref")
    if mode not in ("ref", "frames", "text"):
        raise ValueError("未知的模式")
    duration = float(req["seconds"])
    tagged, chosen, task, src = collect(cfg, req, req["prompt"])
    final_text = req.get("final_prompt") or raw_prompt(tagged, task, duration, chosen, src)

    auto_size = None
    if src:
        auto_size = (src["width"], src["height"])
    elif task in ("I2VA", "FL2VA", "L2VA"):
        first = chosen["image"][0]
        auto_size = (first.get("width"), first.get("height")) if first.get("width") else None
    size = dims(req["aspect"], req["resolution"], auto_size)

    job_id = uuid.uuid4().hex[:12]
    variant = normalize_engine_variant(cfg.get("engine_variant"))
    src_job = None
    if src:
        tail = f"h3t_tail_{job_id}.mp4"
        conform(LIBRARY / src["file"], Path(cfg["comfy_input_dir"]) / tail, *size, src.get("has_audio"),
                tail=cfg["extend"]["tail_seconds"])
        src_job = {"tail_name": tail, "first_frame_path": str(chosen["image"][-1]["path"]) if chosen["image"] and chosen["image"][-1].get("path") else ""}

    tela_enqueue = None
    if variant == "tela":
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        prompt_id = f"tela_{job_id}"
        out_name = f"tela_{prompt_id}.mp4"
        tmp_name = f".{prompt_id}.tmp.mp4"
        payload, seed, steps, trans_step, decode_mode, weight_profile, refine_eligible, fallback_reason = build_tela_video_payload(
            cfg, final_text, chosen, task, req, size, src_job=src_job, out_path=OUTPUTS / tmp_name
        )
        job = {
            "id": prompt_id, "created": time.time(), "status": "queued", "mode": mode, "task": task,
            "engine": "tela", "engine_variant": "tela", "decode_mode": decode_mode,
            "weight_profile": weight_profile, "refine_eligible": refine_eligible,
            "prompt": req["prompt"], "final_prompt": final_text, "seed": seed, "aspect": req["aspect"],
            "resolution": req["resolution"], "width": size[0], "height": size[1], "seconds": req["seconds"],
            "intensity": "off", "skill": req.get("skill") or "", "tray": req.get("tray", []),
            "first_id": req.get("first_id"), "last_id": req.get("last_id"),
            "fast": True, "steps": steps, "transition_step": trans_step,
        }
        if fallback_reason:
            job["decode_fallback_reason"] = fallback_reason
        if req.get("refined_from"):
            job["refined_from"] = req["refined_from"]
        tela_enqueue = (cfg, prompt_id, payload, out_name, tmp_name)
    elif variant == "dwd":
        wf, seed, steps, trans_step, decode_mode = build_dwd_generate(cfg, final_text, chosen, task, req, size, src_job)
        prompt_id = queue_prompt(cfg, wf)
        dwd_mode = normalize_dwd_mode(req.get("dwd_mode") or cfg.get("dwd_mode"))
        job = {
            "id": prompt_id, "created": time.time(), "status": "queued", "mode": mode, "task": task,
            "engine": "comfy", "engine_variant": "dwd", "decode_mode": decode_mode, "dwd_mode": dwd_mode,
            "weight_profile": f"dwd:{dwd_mode}", "refine_eligible": decode_mode == "zero_vae",
            "prompt": req["prompt"], "final_prompt": final_text, "seed": seed, "aspect": req["aspect"],
            "resolution": req["resolution"], "width": size[0], "height": size[1], "seconds": req["seconds"],
            "intensity": "off", "skill": req.get("skill") or "", "tray": req.get("tray", []),
            "first_id": req.get("first_id"), "last_id": req.get("last_id"),
            "fast": dwd_mode == "2+1", "steps": steps, "transition_step": trans_step,
        }
        if req.get("refined_from"):
            job["refined_from"] = req["refined_from"]
    else:
        wf, seed = build_generate(cfg, final_text, chosen, task, req, size, src_job)
        prompt_id = queue_prompt(cfg, wf)
        job = {"id": prompt_id, "created": time.time(), "status": "queued", "mode": mode, "task": task,
               "engine": "comfy", "engine_variant": "prism", "decode_mode": "full_vae",
               "weight_profile": "prism:selflift", "refine_eligible": False,
               "prompt": req["prompt"], "final_prompt": final_text, "seed": seed, "aspect": req["aspect"],
               "resolution": req["resolution"], "width": size[0], "height": size[1], "seconds": req["seconds"],
               "intensity": req.get("intensity", "off"), "skill": req.get("skill") or "", "tray": req.get("tray", []),
               "first_id": req.get("first_id"), "last_id": req.get("last_id"),
               "fast": bool(req.get("fast", True)), "steps": wf[N_SCHED]["inputs"]["steps"],
               "transition_step": wf[N_SAMPLER]["inputs"]["transition_step"]}
    if src:
        job["extend"] = {"source_id": src["id"], "source_name": src["name"], "tail": src_job["tail_name"],
                         "has_audio": src.get("has_audio", False)}
    with lock:
        jobs = load_json(JOBS_PATH, [])
        jobs.insert(0, job)
        save_json(JOBS_PATH, jobs)
    if tela_enqueue is not None:
        _enqueue_tela_job(*tela_enqueue)
    return job


ALLOWED_REFINE_PROFILES = {"dwd:2+1", "dwd:3+1", "tela:pih3_1_5_4step"}


def refine_job(cfg, job_id):
    """Re-run a zero-VAE job with the exact same weights & seed using full Video VAE decode."""
    with lock:
        src_job = next((j for j in load_json(JOBS_PATH, []) if j["id"] == job_id), None)
    if not src_job:
        raise ValueError("找不到要精出的源任务")
    if src_job.get("status") != "done":
        raise ValueError("只有已完成的任务才能精出母带")
    if normalize_decode_mode(src_job.get("decode_mode")) != "zero_vae":
        raise ValueError("该任务已经是完整 VAE 输出，无需再次精出")
    profile = src_job.get("weight_profile") or ""
    steps = int(src_job.get("steps") or 0)
    if not src_job.get("refine_eligible") or profile not in ALLOWED_REFINE_PROFILES or steps <= 2 or "2step" in profile:
        raise ValueError("为防止换人换机位，严禁跨权重/从 2 步权重精出；仅支持同一套 4 步/UltraFrame 权重双解码切换")
    cur_variant = normalize_engine_variant(cfg.get("engine_variant"))
    job_variant = normalize_engine_variant(src_job.get("engine_variant") or cur_variant)
    if job_variant != cur_variant:
        raise ValueError(f"当前运行引擎为 {cur_variant}，与原任务引擎 {job_variant} 不一致，无法保证同权重同种子精出")
    req = {
        "mode": src_job.get("mode", "ref"),
        "prompt": src_job["prompt"],
        "final_prompt": src_job.get("final_prompt") or src_job["prompt"],
        "tray": src_job.get("tray", []),
        "first_id": src_job.get("first_id"),
        "last_id": src_job.get("last_id"),
        "seconds": src_job["seconds"],
        "aspect": src_job["aspect"],
        "resolution": src_job["resolution"],
        "intensity": src_job.get("intensity", "off"),
        "skill": src_job.get("skill", ""),
        "seed": src_job["seed"],
        "fast": src_job.get("fast", True),
        "dwd_mode": src_job.get("dwd_mode") or "2+1",
        "decode_mode": "full_vae",
        "refined_from": src_job["id"],
    }
    return generate(cfg, req)


# ---------------------------------------------------------------- 🖼 picture generation (Qwen-Image 2.1)

def image_dims(aspect, size_key, refs):
    """Picture size from the long-side button; aspect "auto" follows the first reference (1:1 without one)."""
    long_side = IMAGE_SIZES.get(size_key, 1344)
    if aspect == "auto":
        a, b = (refs[0]["width"], refs[0]["height"]) if refs and refs[0].get("width") else (1, 1)
    else:
        a, b = ASPECTS.get(aspect, (1, 1))
    w, h = (long_side, long_side * b / a) if a >= b else (long_side * a / b, long_side)
    return round32(w), round32(h)


def image_refs(req, text):
    """Reference pictures for Qwen and the prompt with @图片N turned into Qwen's own tags.

    Qwen's official edit spec: with two or more inputs the prompt must name them <image1>, <image2> ...;
    with a single input it must not tag it at all. Without any @ mention every tray picture is used, in order."""
    index = {i["id"]: i for i in library_index()}
    tray = [t for t in req.get("tray", []) if index.get(t["id"], {}).get("kind") == "image"]
    if MENTION_RE.search(text):
        tagged, chosen = resolve_mentions(text, tray)
        refs = chosen["image"]
    else:
        tagged, refs = text, [index[t["id"]] for t in tray]
    if len(refs) > 9:
        raise ValueError("参考图最多 9 张")
    if ph3_mode(load_config()):  # P-H3 reads <Picture N> itself, up to 8 pictures (image_1 = the one edited)
        if len(refs) > 8:
            raise ValueError("P-H3 编辑最多 8 张图（第 1 张是要改的那张）")
        return tagged, refs
    if len(refs) == 1:
        word = "图片" if re.search(r"[㐀-鿿]", tagged) else "the image"
        tagged = re.sub(r"<Picture\s+1>", word, tagged)
    else:
        tagged = re.sub(r"<Picture\s+(\d+)>", r"<image\1>", tagged)
    return tagged, refs


def ph3_mode(cfg):
    return cfg["image"].get("engine", "qwen") == "ph3"


def ph3_graph(cfg, prompt, w, h, refs, seed):
    """PrunaAI's p-h3-image_lora_* workflows: the LoRA bypass-loaded on the H3 model, SigmaShift 1/1, the 8-step
    grid, BasicGuider, euler. Same node ids as the Qwen graph for the encoder, sampler and saver."""
    p = cfg["image"]["ph3"]
    g = {"iu": {"class_type": "UNETLoader", "inputs": {"unet_name": p["unet"], "weight_dtype": "default"}},
         "ilo": {"class_type": "LoraLoaderBypassModelOnly", "inputs": {"model": ["iu", 0], "lora_name": p["lora"],
                                                                       "strength_model": 1.0}},
         "ish": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["ilo", 0], "shift_video": 1.0, "shift_audio": 1.0}},
         "il": {"class_type": "CLIPLoader", "inputs": {"clip_name": p["clip"], "type": "minimax", "device": "default"}},
         "iv": {"class_type": "VAELoader", "inputs": {"vae_name": p["vae"]}},
         N_IMG_ENC: {"class_type": "PH3ImageConditioning", "inputs": {"clip": ["il", 0], "vae": ["iv", 0], "prompt": prompt,
                                                                      "width": w, "height": h}},
         "ig": {"class_type": "BasicGuider", "inputs": {"model": ["ish", 0], "conditioning": [N_IMG_ENC, 0]}},
         "in": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
         "is": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
         "im": {"class_type": "ManualSigmas", "inputs": {"sigmas": p["sigmas"]}},
         N_IMG_SAMPLER: {"class_type": "SamplerCustomAdvanced", "inputs": {
             "noise": ["in", 0], "guider": ["ig", 0], "sampler": ["is", 0], "sigmas": ["im", 0],
             "latent_image": [N_IMG_ENC, 1]}},
         "id": {"class_type": "VAEDecode", "inputs": {"samples": [N_IMG_SAMPLER, 0], "vae": ["iv", 0]}},
         N_IMG_SAVE: {"class_type": "SaveImage", "inputs": {"images": ["id", 0], "filename_prefix": "H3Toybox/img"}}}
    for i, item in enumerate(refs, 1):  # image_1 is the picture edited, the rest are references, in order
        g[f"ir{i}"] = {"class_type": "LoadImage", "inputs": {"image": item["comfy_name"]}}
        g[N_IMG_ENC]["inputs"][f"images.image_{i}"] = [f"ir{i}", 0]
    return g


def image_graph(cfg, prompt, w, h, refs, seed):
    if ph3_mode(cfg):
        return apply_attention_backend(ph3_graph(cfg, prompt, w, h, refs, seed), cfg)
    im = cfg["image"]
    g = {"iu": {"class_type": "UNETLoader", "inputs": {"unet_name": im["unet"], "weight_dtype": "default"}},
         "ic": {"class_type": "QwenImage21Cache", "inputs": {"model": ["iu", 0], "device": "auto", "dtype": "default"}},
         "il": {"class_type": "CLIPLoader", "inputs": {"clip_name": im["clip"], "type": "qwen_image", "device": "default"}},
         "iv": {"class_type": "VAELoader", "inputs": {"vae_name": im["vae"]}},
         N_IMG_ENC: {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["il", 0], "prompt": prompt,
                                                                      "negative_prompt": "", "resolution": 1024,
                                                                      "vae": ["iv", 0]}},
         "ie": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
         N_IMG_SAMPLER: {"class_type": "KSampler", "inputs": {
             "model": ["ic", 0], "positive": [N_IMG_ENC, 0], "negative": [N_IMG_ENC, 1], "latent_image": ["ie", 0],
             "seed": seed, "steps": int(im["steps"]), "cfg": float(im["cfg"]), "sampler_name": "euler",
             "scheduler": "simple", "denoise": 1.0}},
         "id": {"class_type": "VAEDecode", "inputs": {"samples": [N_IMG_SAMPLER, 0], "vae": ["iv", 0]}},
         N_IMG_SAVE: {"class_type": "SaveImage", "inputs": {"images": ["id", 0], "filename_prefix": "H3Toybox/img"}}}
    for i, item in enumerate(refs, 1):  # the encoder's dynamic input: slot N must carry reference N
        g[f"ir{i}"] = {"class_type": "LoadImage", "inputs": {"image": item["comfy_name"]}}
        g[N_IMG_ENC]["inputs"][f"images.image_{i}"] = [f"ir{i}", 0]
    return apply_attention_backend(g, cfg)


def check_image_wiring(entry, refs):
    """Read back the graph ComfyUI really ran. A LoadImage that exists but is not wired into the encoder's
    dynamic `images` input passes every other check and silently turns an edit into plain text-to-image."""
    ran = (entry.get("prompt") or [None, None, {}])[2]
    enc = ran.get(N_IMG_ENC, {})
    for i, item in enumerate(refs, 1):
        link = enc.get("inputs", {}).get(f"images.image_{i}")
        src = ran.get(link[0], {}) if isinstance(link, list) else {}
        if src.get("class_type") != "LoadImage" or src.get("inputs", {}).get("image") != item["comfy_name"]:
            return f"参考图第 {i} 张没有接进 {enc.get('class_type', '编码节点')} 的 images.image_{i}"
    return None


def rewrite_image_prompt(cfg, tagged, refs):
    """Optional: rewrite with Qwen-Image's official rewriter spec (remote providers only; the local 9B is
    trained for H3 video prompts, not pictures). The spec answers in JSON; only the prompt goes to Qwen."""
    rw = cfg["rewriter"]
    provider = rw.get("provider", "local")
    if provider not in ("gemini", "openai"):
        raise ValueError("图片的提示词改写要用 Gemini 或 OpenAI 端点（本地 9B 是视频专用的改写模型）")
    spec = Path(cfg["image"]["ph3"]["spec"] if ph3_mode(cfg) else cfg["image"]["spec_edit" if refs else "spec_t2i"]
                ).read_text(encoding="utf-8")
    system = spec + "\n\nReturn only the final rewritten prompt, nothing else."
    parts = [("text", f"User input: {tagged}\nNumber of input images: {len(refs)}")]
    for i, item in enumerate(refs, 1):
        with Image.open(media_path(item)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((int(rw["image_side"]),) * 2)  # keep its real shape: the spec reads the ratio off it
            parts += [("text", f"<Picture {i}>:" if ph3_mode(cfg) else f"<image{i}>:"), ("image", im)]
    out = (rewrite_gemini(rw["gemini"], rw, system, parts) if provider == "gemini"
           else rewrite_openai(rw["openai"], rw, system, parts))
    out = re.sub(r"^```\w*\n|\n```$", "", out.strip())
    m = re.search(r"\{.*\}", out, flags=re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            out = str(data.get("rewritten_prompt") or data.get("prompt") or out).strip()
        except ValueError:
            pass
    return out


def generate_image(cfg, req):
    if not engine_capabilities(cfg).get("supports_image_tab"):
        raise ValueError("当前引擎档位未内置 P-H3 生图模型，请在 ColabStudio 切换至 PRISM 档位")
    if not req.get("prompt", "").strip():
        raise ValueError("请先写一段描述喔")
    if not cfg["image"].get("installed", True):  # Colab: the picture models are an optional download
        raise ValueError("当前环境尚未安装生图模型：请在 Colab Studio 重新部署 Toybox 配齐图像模型")
    tagged, refs = image_refs(req, req["prompt"])
    final_text = req.get("final_prompt") or tagged
    w, h = image_dims(req.get("aspect", "auto"), req.get("image_size", "1.3K"), refs)
    seed = req.get("seed")
    seed = int(seed) if seed not in (None, "", -1) else random.randint(0, 2**48)
    prompt_id = queue_prompt(cfg, image_graph(cfg, final_text, w, h, refs, seed))
    job = {"id": prompt_id, "created": time.time(), "status": "queued", "mode": "image",
           "task": "Edit" if refs else "T2I", "prompt": req["prompt"], "final_prompt": final_text, "seed": seed,
           "aspect": req.get("aspect", "auto"), "image_size": req.get("image_size", "1.3K"), "width": w, "height": h,
           "tray": req.get("tray", []), "refs": [r["comfy_name"] for r in refs],
           "engine": cfg["image"].get("engine", "qwen"),
           "steps": 8 if ph3_mode(cfg) else int(cfg["image"]["steps"])}
    with lock:
        jobs = load_json(JOBS_PATH, [])
        jobs.insert(0, job)
        save_json(JOBS_PATH, jobs)
    if tela_enqueue is not None:
        _enqueue_tela_job(*tela_enqueue)
    return job


def saved_image(entry):
    for f in entry.get("outputs", {}).get(N_IMG_SAVE, {}).get("images", []) or []:
        if f.get("type", "output") == "output":
            return f
    return None


def image_estimate(job, st, stats):
    """(stage, percent, eta): model loading first, then KSampler steps at the measured median pace."""
    n = int(job.get("steps", 25))
    step = stats.get("img_step", 1.2)
    pre = stats.get("img_pre", 20.0)
    if not st or not st.get("started"):
        return "queued", 0, pre + n * step
    elapsed = time.time() - st["started"]
    steps = st["steps"]
    if not steps:
        return "prepare", max(1, min(30, int(100 * elapsed / (elapsed + pre + n * step)))), max(3.0, pre - elapsed) + n * step
    durs = [steps[i][0] - steps[i - 1][0] for i in range(1, len(steps))]
    if durs:
        step = sorted(durs)[len(durs) // 2]
    v = steps[-1][1]
    if v >= n:
        return "decode", 97, 3
    remain = (n - v) * step + 3
    return "draw", max(1, min(99, int(100 * elapsed / (elapsed + remain)))), remain


def learn_image(st):
    steps = (st or {}).get("steps") or []
    if not st or not st.get("started") or len(steps) < 3:
        return
    durs = [steps[i][0] - steps[i - 1][0] for i in range(1, len(steps))]
    sample = {"img_pre": max(0.0, steps[0][0] - st["started"]), "img_step": sorted(durs)[len(durs) // 2]}
    with lock:
        stats = load_json(STATS_PATH, DEFAULT_STATS)
        for k, v in sample.items():
            stats[k] = round(stats[k] * 0.6 + v * 0.4, 3) if k in stats else round(v, 3)
        save_json(STATS_PATH, stats)


def saved_video(entry):
    """The video our SaveVideo node wrote.

    LoadVideo also reports its input file as a UI output (type "input"), so only files of
    type "output" count, and the save node ("sv"; "364" for H3 Studio's VHS jobs) is preferred.
    """
    outputs = entry.get("outputs", {})
    ordered = [outputs[k] for k in ("sv", "364") if k in outputs] + list(outputs.values())
    for node_out in ordered:
        for key in ("images", "gifs", "videos", "video"):
            for f in node_out.get(key, []) or []:
                if (isinstance(f, dict) and f.get("type", "output") == "output"
                        and str(f.get("filename", "")).lower().endswith((".mp4", ".webm", ".mkv", ".mov"))):
                    return f
    return None


def finish_extend(cfg, job):
    """Join the conformed source and the new clip into one longer video."""
    src = asset(job["extend"]["source_id"])
    OUTPUTS.mkdir(exist_ok=True)
    part = OUTPUTS / f"{job['id']}_part.mp4"
    if job.get("local_video"):
        shutil.copyfile(OUTPUTS / job["local_video"], part)
    else:
        comfy_download(cfg, job["video"], part)
    full_src = OUTPUTS / f"{job['id']}_src.mp4"
    conform(LIBRARY / src["file"], full_src, job["width"], job["height"], src.get("has_audio"))
    name = f"{job['id']}_full.mp4"
    join_clips(full_src, part, OUTPUTS / name)
    for p in (part, full_src):
        p.unlink(missing_ok=True)
    (Path(cfg["comfy_input_dir"]) / job["extend"]["tail"]).unlink(missing_ok=True)
    return name


def refresh_jobs(cfg):
    # the browser poll and the 🤖 Agent worker both refresh; serialized so a finished extension
    # is never handed to two join workers
    with REFRESH_LOCK:
        return _refresh_jobs(cfg)


def estimate_tela(job, bstats):
    lin, att = scales(job)
    est_wall = float(bstats.get("wall") or 0.0)
    if est_wall <= 0.0:
        n_steps = max(1, int(job.get("steps") or 4))
        est_wall = bstats["pre"] * lin + n_steps * bstats["low_step"] * att + bstats["post"] * lin + (12 if job.get("extend") else 0)
    if job["status"] != "running" or not job.get("started"):
        return "queued", 0, round(est_wall)
    elapsed = max(0.0, time.time() - float(job["started"]))
    remain = max(2.0, est_wall - elapsed)
    pct = max(1, min(98, int(100.0 * elapsed / (elapsed + remain))))
    stage = "decode" if pct >= 92 else "draw"
    return stage, pct, round(remain)


def _refresh_jobs(cfg):
    with lock:
        jobs = load_json(JOBS_PATH, [])
    pending = [j for j in jobs if j["status"] in ("queued", "running", "joining")]
    if pending:
        comfy_pending = [j for j in pending if j.get("engine") != "tela" and j["status"] != "joining"]
        tela_pending = [j for j in pending if j.get("engine") == "tela" and j["status"] != "joining"]
        running = set()
        if comfy_pending:
            try:
                q = comfy(cfg, "/queue")
                running = {item[1] for item in q.get("queue_running", [])}
            except OSError:
                comfy_pending = []
        with _TELA_LOCK:
            tela_active = set(_TELA_ACTIVE)
        for job in tela_pending:
            if job.get("id") not in tela_active and float(job.get("created") or 0) < SERVER_STARTED - 1:
                job.update(status="error", error="服务已重启，该 Tela 渲染任务已中断", finished=time.time())
        for job in comfy_pending:
            entry = history_entry(cfg, job["id"])
            if entry and job.get("mode") == "image":
                learn_image(MONITOR.snapshot(job["id"]))
                if entry["status"].get("status_str") == "error":
                    job.update(status="error", error=execution_error(entry))
                    continue
                miswired = check_image_wiring(entry, [{"comfy_name": n} for n in job.get("refs", [])])
                job.update(image=saved_image(entry), finished=time.time(), status="done")
                if miswired:
                    job.update(status="error", error=miswired)
                continue
            if entry:
                st = MONITOR.snapshot(job["id"])
                if st:
                    learn(job, st)
                if entry["status"].get("status_str") == "error":
                    job.update(status="error", error=execution_error(entry))
                    continue
                job.update(video=saved_video(entry), finished=time.time())
                if job.get("extend") and job["video"]:
                    job["status"] = "joining"
                    threading.Thread(target=join_worker, args=(cfg, dict(job)), daemon=True).start()
                else:
                    job["status"] = "done"
            elif job["id"] in running:
                job["status"] = "running"
        with lock:
            stored = {j["id"]: j for j in load_json(JOBS_PATH, [])}
            for j in pending:
                if j.get("engine") == "tela" and j.get("status") not in ("error",):
                    # Preserve background worker completions without overwriting newer disk state.
                    continue
                stored[j["id"]] = j
            jobs = sorted(stored.values(), key=lambda j: -j["created"])
            save_json(JOBS_PATH, jobs)
    stats_doc = load_json(STATS_PATH, DEFAULT_STATS)
    for job in jobs:
        if job["status"] in ("queued", "running"):
            bstats = stats_for_job(stats_doc, job)
            if job.get("engine") == "tela":
                stage, percent, eta = estimate_tela(job, bstats)
                job["progress"] = {"stage": stage, "percent": percent, "eta": eta, "live": True}
            else:
                est = image_estimate if job.get("mode") == "image" else estimate
                stage, percent, eta = est(job, MONITOR.snapshot(job["id"]), bstats)
                job["progress"] = {"stage": stage, "percent": percent, "eta": round(eta) if eta is not None else None,
                                   "live": MONITOR.connected}
        elif job["status"] == "joining":
            job["progress"] = {"stage": "join", "percent": 99, "eta": 5, "live": True}
    return jobs


def join_worker(cfg, job):
    try:
        update = {"status": "done", "full_video": finish_extend(cfg, job)}
    except Exception as e:
        update = {"status": "done", "join_error": f"接回原片失败：{e}"}
    with lock:
        jobs = load_json(JOBS_PATH, [])
        for j in jobs:
            if j["id"] == job["id"]:
                j.update(update)
        save_json(JOBS_PATH, jobs)


# ---------------------------------------------------------------- 🤖 短片 Agent
# The T8 pattern for small models: ONE compact structured call writes the whole short as a contract,
# everything mechanical (durations, reference labels, line budget, chaining) is checked and derived locally,
# and only a failed check goes back to the model, once, with the exact problems listed.
# Each segment then runs through the ordinary 🧸 参考 path (9B rewriter → Ref2VA) and is chained onto the
# previous one with H3 Motion Context, so the last segment's full video is the whole short.

AGENT_PATH = DATA / "agent_runs.json"
AGENT_CPS = 4.0  # spoken characters per second a segment can carry
AGENT_SYSTEM = """你是短片导演。使用者给你几张参考图（标签：{labels}）和一句指示，你要规划一支 {total} 秒的短片，
分成 {n} 段；每段是一次视频生成（4 到 15 秒），段与段会直接接在一起播放。

只输出一个 JSON 对象，不要任何说明：
{{"title": "片名",
  "logline": "一句话说完整个故事",
  "bible": {{"characters": [{{"ref": "图片1", "name": "名字", "look": "外观与服装，一句"}}],
            "location": "主要场景、时间与光线，一句",
            "style": "影像风格，一句"}},
  "segments": [{{"seconds": 10,
                "refs": ["图片1"],
                "action": "这一段画面里实际发生的事：谁在画面哪一侧、做了什么具体动作、镜头怎么带",
                "dialogue": [{{"who": "名字", "line": "台词"}}],
                "sound": "环境声与音效",
                "end_state": "这一段最后一刻的画面：每个人在哪、什么姿势、手上拿着什么"}}]}}

规则：
- 一段只做一件事；第 k 段从第 k-1 段的 end_state 开始，因果要接得上，最后一段要有收尾。
- 每段的台词总字数不超过“秒数×4”；可以没有台词（dialogue 给空数组）。
- refs 只能用上面列出的标签；角色出现在哪一段，那一段的 refs 就要有他的图。
- 所有段的 seconds 加起来必须等于 {total}。
- 写看得见、拍得出来的东西，不写心理活动。"""
AGENT_REVISE = """下面是目前这支短片的规划 JSON。使用者想修改：{message}

只改使用者要求的部分，其他段落一字不动；输出修改后的完整 JSON（同样格式、同样的总秒数 {total}）。

目前的规划：
{plan}"""
AGENT_LOCK = threading.Lock()
REFRESH_LOCK = threading.Lock()
AGENT_CANCEL = set()


def agent_runs():
    return load_json(AGENT_PATH, [])


def agent_update(run_id, **fields):
    with AGENT_LOCK:
        runs = agent_runs()
        for r in runs:
            if r["id"] == run_id:
                r.update(fields)
                run = dict(r)
        save_json(AGENT_PATH, runs)
    return run


def agent_log(run_id, text):
    with AGENT_LOCK:
        runs = agent_runs()
        for r in runs:
            if r["id"] == run_id:
                r.setdefault("log", []).append([round(time.time()), text])
        save_json(AGENT_PATH, runs)


def agent_chat(cfg, system, parts):
    """The planner: OpenAI-compatible (local MoE) or Gemini (key read from a file at call time)."""
    ag = cfg["agent"]
    knobs = {"temperature": float(ag["temperature"]), "top_p": 0.9, "max_length": 4096}
    if ag.get("provider") == "gemini":
        key_file = Path(ag.get("gemini_key_file") or "")
        key = key_file.read_text(encoding="utf-8").strip() if key_file.is_file() else cfg["rewriter"]["gemini"].get("api_key", "")
        return rewrite_gemini({"api_key": key, "model": ag.get("gemini_model")}, knobs, system, parts, max_tokens=8192)
    return rewrite_openai({"base_url": ag["base_url"], "api_key": "", "model": ag.get("model")}, knobs, system, parts,
                          max_tokens=4096)


def parse_contract(text):
    text = re.sub(r"^```\w*\n|\n```$", "", (text or "").strip())
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except ValueError:
        try:  # the most common small-model slip: a trailing comma before } or ]
            return json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
        except ValueError:
            return None


def spoken(seg):
    return "".join(str(d.get("line", "")) for d in seg.get("dialogue") or [] if isinstance(d, dict))


def check_contract(plan, labels, total):
    """Local contract checks. Mechanical slips (durations) are fixed here; content problems are returned
    as a list for one correction round, the way T8's quality layer sends a prompt back."""
    errors, fixes = [], []
    segs = plan.get("segments") if isinstance(plan, dict) else None
    if not isinstance(segs, list) or not segs:
        return plan, ["没有 segments 数组"], fixes
    for k, seg in enumerate(segs, 1):
        if not isinstance(seg, dict):
            errors.append(f"第 {k} 段不是对象")
            continue
        try:
            sec = float(seg.get("seconds", 0))
        except (TypeError, ValueError):
            sec = 0
        if not 4 <= sec <= 15:
            fixes.append(f"第 {k} 段 {sec:g} 秒 → 夹到 4–15")
            sec = min(15.0, max(4.0, sec or 8.0))
        seg["seconds"] = sec
        bad = [r for r in seg.get("refs") or [] if r not in labels]
        if bad:
            errors.append(f"第 {k} 段的 refs 用了不存在的标签 {bad}（只能用 {labels}）")
        seg["refs"] = [r for r in seg.get("refs") or [] if r in labels]
        if len(str(seg.get("action", ""))) < 15:
            errors.append(f"第 {k} 段的 action 太短，要写出看得见的具体动作与镜头")
        if not str(seg.get("end_state", "")).strip():
            errors.append(f"第 {k} 段缺 end_state（下一段要从这里接）")
        n_chars = len(re.sub(r"[\s，。！？、,.!?…“”\"']", "", spoken(seg)))
        if n_chars > sec * AGENT_CPS * 1.25:
            errors.append(f"第 {k} 段台词 {n_chars} 字，{sec:g} 秒最多约 {int(sec * AGENT_CPS)} 字：删短或拆段")
    secs = [s["seconds"] for s in segs if isinstance(s, dict)]
    if secs and abs(sum(secs) - total) > 0.5:  # rescale, then let the last segment absorb rounding
        scale = total / sum(secs)
        for s in segs[:-1]:
            s["seconds"] = float(min(15, max(4, round(s["seconds"] * scale))))
        segs[-1]["seconds"] = float(min(15, max(4, total - sum(s["seconds"] for s in segs[:-1]))))
        fixes.append(f"总秒数 {sum(secs):g} → 依比例调成 {sum(s['seconds'] for s in segs):g}")
    return plan, errors, fixes


def agent_plan(cfg, run, revise=None):
    """One planning call (+ at most one correction call). Returns the checked plan."""
    labels = [f"图片{i}" for i in range(1, len(run["images"]) + 1)]
    total = int(run["total"])
    n = max(1, -(-total // 15))  # ceil(total / 15): fewest segments that fit, each ≤ 15 s
    system = AGENT_SYSTEM.format(labels="、".join(labels) or "（没有参考图）", total=total, n=n)
    parts = []
    for label, aid in zip(labels, run["images"]):
        with Image.open(media_path(asset(aid))) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((512, 512))
            parts += [("text", f"{label}："), ("image", im)]
    if revise:
        parts.append(("text", AGENT_REVISE.format(message=revise, total=total,
                                                  plan=json.dumps(run["plan"], ensure_ascii=False, indent=1))))
    else:
        parts.append(("text", f"指示：{run['instruction']}"))
    t0 = time.time()
    raw = agent_chat(cfg, system, parts)
    plan = parse_contract(raw)
    errors = ["输出不是合法的 JSON"] if plan is None else check_contract(plan, labels, total)[1]
    rounds = 1
    if errors:  # one correction round with the exact problems, like T8's correction_messages
        agent_log(run["id"], "契约检查没过，打回修正：" + "；".join(errors))
        fix = parts + [("text", "你上一版的输出：\n" + raw[:6000] + "\n\n有这些问题，只修正它们，输出完整 JSON：\n- "
                        + "\n- ".join(errors))]
        raw2 = agent_chat(cfg, system, fix)
        plan2 = parse_contract(raw2)
        rounds = 2
        if plan2 is not None:
            plan, raw = plan2, raw2
    if plan is None:
        raise RuntimeError("规划模型没有给出合法的 JSON：" + raw[:300])
    plan, errors, fixes = check_contract(plan, labels, total)
    return plan, {"seconds": round(time.time() - t0, 1), "rounds": rounds, "errors": errors, "fixes": fixes}


def segment_prompt(plan, k):
    """A 🧸 参考 prompt for segment k: bible facts the segment needs, then what happens, all in plain Chinese
    with @图片N tags. The 9B rewriter turns it into the official Ref2VA prompt."""
    seg, bible = plan["segments"][k], plan.get("bible") or {}
    refs = seg.get("refs") or []
    lines = [x for x in (bible.get("style"), bible.get("location")) if x]
    used = set()
    for c in bible.get("characters") or []:
        if isinstance(c, dict) and c.get("ref") in refs:
            lines.append(f"{c.get('name', '')}（@{c['ref']}）：{c.get('look', '')}")
            used.add(c["ref"])
    for r in refs:
        if r not in used:
            lines.append(f"参考 @{r}")
    if k > 0:
        lines.append("紧接上一段的最后一刻：" + str(plan["segments"][k - 1].get("end_state", "")))
    lines.append(str(seg.get("action", "")))
    for d in seg.get("dialogue") or []:
        if isinstance(d, dict) and d.get("line"):
            lines.append(f"{d.get('who', '')}说：“{d['line']}”")
    if seg.get("sound"):
        lines.append("声音：" + str(seg["sound"]))
    lines.append("这一段结束在：" + str(seg.get("end_state", "")))
    return "\n".join(lines)


def wait_job(cfg, job_id, run_id):
    while True:
        if run_id in AGENT_CANCEL:
            raise RuntimeError("已停止")
        job = next((j for j in refresh_jobs(cfg) if j["id"] == job_id), None)
        if job is None:
            raise RuntimeError("工作不见了（被移除了？）")
        if job["status"] == "error":
            raise RuntimeError(job.get("error") or "生成失败")
        if job["status"] == "done":
            return job
        time.sleep(4)


def agent_worker(cfg, run_id, start=0, revise=None):
    try:
        run = next(r for r in agent_runs() if r["id"] == run_id)
        cfg = copy.deepcopy(cfg)
        cfg["agent"]["provider"] = run.get("planner") or cfg["agent"]["provider"]
        if revise is not None or not run.get("plan"):
            agent_update(run_id, status="planning")
            plan, meta = agent_plan(cfg, run, revise)
            if revise is not None:  # first segment whose contract changed; everything after it re-chains
                old = run.get("plan") or {}
                same_bible = old.get("bible") == plan.get("bible")
                start = 0
                if same_bible:
                    olds = old.get("segments") or []
                    while start < min(len(olds), len(plan["segments"])) and olds[start] == plan["segments"][start]:
                        start += 1
                agent_log(run_id, f"修改：{revise} → 从第 {start + 1} 段开始重做")
            segs = (run.get("segments") or [])[:start] + [{"status": "waiting"} for _ in plan["segments"][start:]]
            run = agent_update(run_id, plan=plan, plan_meta=meta, segments=segs, status="generating", final=None)
            agent_log(run_id, f"规划完成（{meta['seconds']} 秒，{meta['rounds']} 轮）" +
                      (f"；仍有提醒：{'；'.join(meta['errors'])}" if meta["errors"] else ""))
        plan = run["plan"]
        prev_asset = run["segments"][start - 1].get("asset") if start > 0 else None
        for k in range(start, len(plan["segments"])):
            seg = plan["segments"][k]
            tray = [{"id": aid, "use_audio": True, "extend": False} for aid in run["images"]]
            if prev_asset and run.get("chain", True):
                tray.append({"id": prev_asset, "use_audio": True, "extend": True})
            req = {"mode": "ref", "prompt": segment_prompt(plan, k), "tray": tray, "seconds": seg["seconds"],
                   "aspect": run["aspect"], "resolution": run["resolution"], "intensity": run.get("intensity", "off"),
                   "skill": run.get("skill", ""), "fast": True, "seed": None,
                   "decode_mode": run.get("decode_mode", "zero_vae")}
            segs = agent_runs_get(run_id)["segments"]
            segs[k] = {"status": "rewriting", "prompt": req["prompt"]}
            agent_update(run_id, segments=segs)
            if not engine_capabilities(cfg).get("supports_local_rewriter") and cfg["rewriter"].get("provider", "local") == "local":
                tagged_p, chosen_p, task_p, src_p = collect(cfg, req, req["prompt"])
                req["final_prompt"] = raw_prompt(tagged_p, task_p, float(req["seconds"]), chosen_p, src_p)
            else:
                req["final_prompt"] = rewrite(cfg, req)["prompt"]
            job = generate(cfg, req)
            segs[k].update(status="generating", job=job["id"])
            agent_update(run_id, segments=segs)
            job = wait_job(cfg, job["id"], run_id)
            item = add_output_to_library(cfg, job["id"], run.get("folder"))
            prev_asset = item["id"]
            segs[k].update(status="done", asset=item["id"], video=job.get("full_video") or job.get("local_video") or None)
            agent_update(run_id, segments=segs)
        last = agent_runs_get(run_id)["segments"][-1]
        final_job = next((j for j in load_json(JOBS_PATH, []) if j["id"] == last.get("job")), {})
        agent_update(run_id, status="done", final={"full_video": final_job.get("full_video"), "local_video": final_job.get("local_video"), "video": final_job.get("video")})
        agent_log(run_id, "完成 🎬")
    except Exception as e:
        agent_update(run_id, status="error", error=f"{type(e).__name__}: {e}")
    finally:
        AGENT_CANCEL.discard(run_id)


def agent_runs_get(run_id):
    return next(r for r in agent_runs() if r["id"] == run_id)


def agent_start(cfg, b):
    images = [i for i in b.get("images", []) if asset(i)["kind"] == "image"]
    if not b.get("instruction", "").strip():
        raise ValueError("请写一句你想要的短片")
    total = int(b.get("total", 30))
    if not 8 <= total <= int(cfg["agent"]["max_seconds"]):
        raise ValueError(f"短片长度要在 8 到 {cfg['agent']['max_seconds']} 秒之间")
    run_id = uuid.uuid4().hex[:10]
    folder = folder_action({"action": "create", "name": "🤖 " + b["instruction"][:12]})[-1]["id"]
    run = {"id": run_id, "created": time.time(), "status": "queued", "instruction": b["instruction"], "images": images,
           "total": total, "aspect": b.get("aspect", "9:16") if b.get("aspect") != "auto" else "9:16",
           "resolution": b.get("resolution", "720P"), "intensity": b.get("intensity", "off"), "skill": b.get("skill", ""),
           "chain": bool(b.get("chain", True)), "folder": folder,
           "decode_mode": normalize_decode_mode(b.get("decode_mode") or cfg.get("decode_mode")),
           "planner": b.get("planner") if b.get("planner") in ("openai", "gemini") else cfg["agent"]["provider"], "log": []}
    with AGENT_LOCK:
        runs = agent_runs()
        runs.insert(0, run)
        save_json(AGENT_PATH, runs)
    threading.Thread(target=agent_worker, args=(cfg, run_id), daemon=True).start()
    return run


def agent_revise(cfg, b):
    run = agent_runs_get(b["id"])
    if run["status"] in ("planning", "generating"):
        raise ValueError("这支短片还在做，等它好了再改（或先停止）")
    if not run.get("plan"):
        raise ValueError("还没有规划可以改")
    threading.Thread(target=agent_worker, args=(cfg, run["id"]), kwargs={"revise": b["message"]}, daemon=True).start()
    return agent_update(run["id"], status="planning")


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path):
        if not path.is_file():
            return self.send_error(404)
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def body_json(self):
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        cfg = load_config()
        try:
            if url.path == "/":
                return self.send_file(STATIC / "index.html")
            if url.path.startswith("/static/"):
                return self.send_file(safe_child(STATIC, url.path[len("/static/"):]))
            if url.path.startswith("/library/"):
                return self.send_file(safe_child(LIBRARY, url.path[len("/library/"):]))
            if url.path.startswith("/outputs/"):
                return self.send_file(safe_child(OUTPUTS, url.path[len("/outputs/"):]))
            if url.path == "/api/folders":
                return self.send_json(load_json(FOLDERS_PATH, []))
            if url.path == "/api/library":
                return self.send_json(library_index())
            if url.path == "/api/jobs":
                return self.send_json(refresh_jobs(cfg))
            if url.path == "/api/agent/runs":
                return self.send_json(agent_runs())
            if url.path == "/api/config":
                wf = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
                loras = [{"id": k, "name": v["inputs"]["lora_name"], "strength": v["inputs"]["strength_model"]}
                         for k, v in wf.items() if v["class_type"] == "LoraLoaderModelOnly"]
                stats = load_json(STATS_PATH, DEFAULT_STATS)
                attn_status = {}
                for cand in (DATA.parent / "attention-status.json", ROOT / "attention-status.json"):
                    if cand.is_file():
                        attn_status = load_json(cand, {})
                        break
                if not isinstance(attn_status, dict):
                    attn_status = {}
                caps = engine_capabilities(cfg)
                if caps["variant"] != "tela":
                    if has_attention_backend_node(cfg):
                        attn_status["node_ready"] = True
                    sc = probe_sparse_attention(cfg)
                    attn_status["spark_available"] = bool(sc.get("spark"))
                    attn_status["spark_text_and_audio"] = bool(sc.get("text_and_audio"))
                return self.send_json({"config": public_config(cfg), "capabilities": caps, "skills": load_skills(cfg),
                                       "aspects": list(ASPECTS), "image_sizes": list(IMAGE_SIZES),
                                       "lora_nodes": loras, "rewrite_seconds": stats.get("rewrite", 25.0),
                                       "attention_status": attn_status})
            if url.path == "/api/health":
                variant = normalize_engine_variant(cfg.get("engine_variant"))
                if variant == "tela":
                    try:
                        ht = tela_request(cfg, "GET", "/health", timeout=5)
                        if isinstance(ht, dict) and ht.get("ready") is False:
                            return self.send_json({"ok": False, "engine": "tela", "error": "Tela 引擎正在装载权重", "detail": ht}, 503)
                        return self.send_json({"ok": True, "engine": "tela", "detail": ht})
                    except Exception as e:
                        return self.send_json({"ok": False, "engine": "tela", "error": str(e)}, 503)
                try:
                    st = comfy(cfg, "/system_stats", timeout=5)
                    return self.send_json({"ok": True, "engine": variant, "detail": st})
                except Exception as e:
                    return self.send_json({"ok": False, "engine": variant, "error": str(e)}, 503)
            if url.path == "/api/models":
                if normalize_engine_variant(cfg.get("engine_variant")) == "tela":
                    try:
                        out = tela_request(cfg, "GET", "/v1/models", timeout=5)
                        return self.send_json([m.get("id") for m in (out.get("data") or []) if m.get("id")])
                    except Exception:
                        return self.send_json([])
                info = comfy(cfg, "/object_info/CLIPLoader")
                names = info["CLIPLoader"]["input"]["required"]["clip_name"][0]
                return self.send_json([n for n in names if "qwen3.5" in n.lower() or "rewriter" in n.lower()])
            if url.path == "/api/view":
                q = urllib.parse.urlencode(dict(urllib.parse.parse_qsl(url.query)))
                with urllib.request.urlopen(cfg["comfy_url"].rstrip("/") + "/view?" + q) as r:
                    data = r.read()
                    ctype = r.headers.get("Content-Type", "video/mp4")
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return self.wfile.write(data)
            self.send_error(404)
        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        cfg = load_config()
        try:
            if url.path == "/api/upload":
                name = urllib.parse.unquote(self.headers.get("X-Filename", "upload"))
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                folder = urllib.parse.unquote(self.headers.get("X-Folder", "")) or None
                return self.send_json(add_asset(cfg, name, body, folder))
            if url.path == "/api/library/delete":
                delete_asset(cfg, self.body_json()["id"])
                return self.send_json({"ok": True})
            if url.path == "/api/library/from_job":
                b = self.body_json()
                return self.send_json(add_output_to_library(cfg, b["id"], b.get("folder")))
            if url.path == "/api/folders":
                return self.send_json(folder_action(self.body_json()))
            if url.path == "/api/library/move":
                b = self.body_json()
                return self.send_json(move_assets(b["ids"], b.get("folder")))
            if url.path == "/api/rewriter/test":
                return self.send_json(test_rewriter(cfg, self.body_json()))
            if url.path == "/api/rewrite":
                b = self.body_json()
                if b.get("mode") == "image":
                    t0 = time.time()
                    tagged, refs = image_refs(b, b.get("prompt", ""))
                    return self.send_json({"prompt": rewrite_image_prompt(cfg, tagged, refs), "task": "Edit" if refs else "T2I",
                                           "seconds_used": round(time.time() - t0, 1)})
                return self.send_json(rewrite(cfg, b))
            if url.path == "/api/generate":
                b = self.body_json()
                return self.send_json(generate_image(cfg, b) if b.get("mode") == "image" else generate(cfg, b))
            if url.path == "/api/jobs/refine":
                b = self.body_json()
                return self.send_json(refine_job(cfg, b["id"]))
            if url.path == "/api/agent/start":
                return self.send_json(agent_start(cfg, self.body_json()))
            if url.path == "/api/agent/revise":
                return self.send_json(agent_revise(cfg, self.body_json()))
            if url.path == "/api/agent/stop":
                AGENT_CANCEL.add(self.body_json()["id"])
                return self.send_json({"ok": True})
            if url.path == "/api/jobs/delete":
                job_id = self.body_json()["id"]
                removed = None
                with lock:
                    jobs_list = load_json(JOBS_PATH, [])
                    kept = []
                    for j in jobs_list:
                        if j.get("id") == job_id:
                            removed = j
                        else:
                            kept.append(j)
                    save_json(JOBS_PATH, kept)
                if isinstance(removed, dict):
                    out_root = OUTPUTS.resolve()
                    for key in ("local_video", "full_video"):
                        val = removed.get(key)
                        if val:
                            p = (out_root / Path(val).name).resolve()
                            if p.parent == out_root:
                                p.unlink(missing_ok=True)
                return self.send_json({"ok": True})
            if url.path == "/api/config":
                new = self.body_json()
                save_config(new)
                return self.send_json({"ok": True})
            self.send_error(404)
        except subprocess.CalledProcessError as e:
            self.send_json({"error": "ffmpeg 失败：" + (e.stderr or b"").decode("utf-8", "replace")[-800:]}, 400)
        except (ValueError, RuntimeError, KeyError) as e:
            self.send_json({"error": str(e)}, 400)
        except Exception as e:
            self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)


def safe_child(base, rel):
    path = (base / urllib.parse.unquote(rel)).resolve()
    if base.resolve() not in path.parents:
        raise ValueError("invalid path")
    return path


if __name__ == "__main__":
    LIBRARY.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    n = restore_inputs(load_config())
    if n:
        print(f"Restored {n} library files into ComfyUI's input folder")
    # Windows lets a second process bind the same port when SO_REUSEADDR is set; an old server
    # would then keep answering. Refuse instead, so a double start fails loudly.
    ThreadingHTTPServer.allow_reuse_address = os.name != "nt"
    httpd = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    MONITOR.start()
    print(f"H3 Toybox running at http://127.0.0.1:{PORT}  (data: {DATA})")
    httpd.serve_forever()
