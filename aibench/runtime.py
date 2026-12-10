"""Chọn runtime chạy model: LM Studio hoặc Ollama.

Lựa chọn lưu trong runtime.json ở thư mục app (install.ps1 / setup hỏi lúc cài, đổi lại được trong app).
Biến môi trường AIBENCH_RUNTIME=lmstudio|ollama ghi đè file này.

Mọi chỗ cần nói chuyện với runtime đều gọi client(): LMStudio và Ollama có cùng các hàm
(is_up, start_server, list_models, load, unload, unload_all, chat, stream, embed, estimate_gb…).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "runtime.json"
NAMES = {"lmstudio": "LM Studio", "ollama": "Ollama"}
DEFAULT = "ollama"  # bản ARM: Ollama chạy gốc ARM64 nên mặc định dùng Ollama


def current() -> str:
    env = os.environ.get("AIBENCH_RUNTIME", "").strip().lower()
    if env in NAMES:
        return env
    try:
        v = str(json.loads(CONFIG.read_text(encoding="utf-8")).get("runtime", "")).lower()
        return v if v in NAMES else DEFAULT
    except (OSError, ValueError, AttributeError):
        return DEFAULT


def set_current(rt: str) -> None:
    if rt not in NAMES:
        raise ValueError(f"Runtime không hợp lệ: {rt}")
    CONFIG.write_text(json.dumps({"runtime": rt}, indent=2), encoding="utf-8")


def is_ollama() -> bool:
    return current() == "ollama"


def name(rt: str | None = None) -> str:
    return NAMES[rt or current()]


def url(rt: str | None = None) -> str:
    if (rt or current()) == "ollama":
        from .ollama import OLLAMA_URL

        return OLLAMA_URL
    from .lmstudio import LM_URL

    return LM_URL


def client(rt: str | None = None) -> Any:
    """Client của runtime đang chọn (nhớ gọi await close() khi xong)."""
    if (rt or current()) == "ollama":
        from .ollama import Ollama

        return Ollama()
    from .lmstudio import LMStudio

    return LMStudio()


def installed(rt: str) -> bool:
    if rt == "ollama":
        from .ollama import ollama_exe

        return ollama_exe() is not None
    from .lmstudio import lms_path, lmstudio_app

    return lms_path() is not None or lmstudio_app() is not None


def info() -> dict[str, Any]:
    rt = current()
    return {"id": rt, "name": name(rt), "url": url(rt), "env": bool(os.environ.get("AIBENCH_RUNTIME")),
            "installed": {k: installed(k) for k in NAMES}}
