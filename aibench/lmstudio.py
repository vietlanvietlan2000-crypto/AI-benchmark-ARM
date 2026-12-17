"""Kết nối LM Studio: API tương thích OpenAI (đo tốc độ khi stream) + lệnh `lms` (nạp/gỡ model).

Có cùng các hàm với lớp Ollama (ollama.py) để phần còn lại của app không cần biết đang dùng runtime nào.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LM_URL = os.environ.get("AIBENCH_LM_URL", "http://localhost:1234")
LMS_HOME = Path.home() / ".lmstudio"
# LM Studio chia chung ngữ cảnh đã nạp cho các yêu cầu chạy song song (Ollama thì cấp riêng cho từng yêu cầu).
SHARED_CTX = True


@dataclass
class GenStats:
    """Kết quả và số đo của 1 lần sinh văn bản."""

    text: str = ""
    reasoning: str = ""  # phần "suy nghĩ" của model reasoning (gpt-oss, qwen...)
    ttft_s: float = 0.0  # thời gian tới token đầu tiên (gồm thời gian đọc prompt)
    total_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None

    @property
    def gen_tps(self) -> float:
        """Tốc độ sinh (token/giây), tính sau token đầu tiên."""
        dt = self.total_s - self.ttft_s
        return (self.completion_tokens - 1) / dt if self.completion_tokens > 1 and dt > 0 else 0.0

    @property
    def prompt_tps(self) -> float:
        """Tốc độ đọc prompt (token/giây), xấp xỉ bằng prompt_tokens / TTFT."""
        return self.prompt_tokens / self.ttft_s if self.ttft_s > 0 else 0.0


def lms_path() -> str | None:
    """Đường dẫn lệnh lms (PATH hoặc ~/.lmstudio/bin), None nếu chưa có."""
    exe = shutil.which("lms")
    if exe:
        return exe
    p = LMS_HOME / "bin" / "lms.exe"
    if p.is_file():
        return str(p)
    from .detect import find_lms  # quét sâu: PATH trong registry, thư mục LM Studio cũ, kèm trong app

    p = find_lms()
    return str(p) if p else None


def _lms_exe() -> str:
    exe = lms_path()
    if not exe:
        raise RuntimeError("Không tìm thấy lệnh 'lms' của LM Studio")
    return exe


def lmstudio_app() -> Path | None:
    """Đường dẫn LM Studio.exe, None nếu chưa cài."""
    try:
        p = Path(json.loads((LMS_HOME / ".internal" / "app-install-location.json").read_text(encoding="utf-8"))["path"])
        if p.is_file():
            return p
    except (OSError, ValueError, KeyError):
        pass
    for base in (os.environ.get("LOCALAPPDATA", ""), os.environ.get("ProgramFiles", "")):
        for sub in ("Programs/LM Studio/LM Studio.exe", "LM Studio/LM Studio.exe"):
            p = Path(base) / sub
            if base and p.is_file():
                return p
    from .detect import find_lmstudio_app  # quét sâu: Apps & features, mọi ổ đĩa, tiến trình đang chạy

    return find_lmstudio_app()[0]


async def _lms(*args: str, timeout: float = 600) -> str:
    def call() -> str:
        r = subprocess.run(
            [_lms_exe(), *args], capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace", creationflags=_NO_WINDOW,
        )
        if r.returncode != 0:
            raise RuntimeError(f"lms {' '.join(args)} lỗi: {(r.stderr or r.stdout).strip()[-500:]}")
        return r.stdout

    return await asyncio.to_thread(call)


def _sse(line: str) -> dict[str, Any] | None:
    """Một dòng stream kiểu OpenAI ("data: {...}") → dict; None nếu không phải dữ liệu."""
    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
        return None
    obj = json.loads(line[5:])
    if obj.get("error"):
        raise RuntimeError(f"LM Studio báo lỗi: {obj['error']}")
    return obj


class LMStudio:
    name = "LM Studio"
    shared_ctx = SHARED_CTX

    def __init__(self, base_url: str = LM_URL):
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=5))

    async def close(self) -> None:
        await self._http.aclose()

    @staticmethod
    def missing(model: str) -> str:
        return f"LM Studio không có model {model}"

    # ---- điều khiển LM Studio -------------------------------------------------
    async def is_up(self) -> bool:
        try:
            r = await self._http.get(f"{self.base_url}/v1/models", timeout=3)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def version(self) -> str:
        return ""

    @staticmethod
    async def start_server() -> None:
        await _lms("server", "start", timeout=60)

    async def load(self, model: str, ctx: int | None = None) -> None:
        """Nạp model; ctx: độ dài ngữ cảnh (không có thì theo cài đặt của LM Studio)."""
        await _lms("load", model, "-y", *(("-c", str(ctx)) if ctx else ()))

    async def unload(self, model: str) -> None:
        try:
            await _lms("unload", model, timeout=120)
        except RuntimeError:
            pass  # model không được nạp

    async def unload_all(self, keep: set[str] | None = None) -> None:
        if not keep:
            await _lms("unload", "--all", timeout=120)
            return
        for m in await self.list_models():
            if m.get("state") == "loaded" and m["id"] not in keep:
                await self.unload(m["id"])

    async def list_models(self) -> list[dict[str, Any]]:
        """Danh sách model. Mỗi phần tử có id, type (llm/vlm/embeddings), state (loaded/not-loaded)..."""
        r = await self._http.get(f"{self.base_url}/api/v0/models")
        if r.status_code == 200:
            data = r.json().get("data", [])
            # Dung lượng file model (để ước lượng model có vừa VRAM không) chỉ có ở API v1.
            try:
                r1 = await self._http.get(f"{self.base_url}/api/v1/models", timeout=5)
                extra = {m.get("key"): m for m in r1.json().get("models", [])} if r1.status_code == 200 else {}
            except (httpx.HTTPError, ValueError):
                extra = {}
            for m in data:
                e = extra.get(m.get("id")) or {}
                if e.get("size_bytes"):
                    m["size_bytes"] = e["size_bytes"]
            return data
        r = await self._http.get(f"{self.base_url}/v1/models")
        r.raise_for_status()
        return [{"id": m["id"], "type": "llm", "state": "unknown"} for m in r.json().get("data", [])]

    @staticmethod
    def loaded_ctx(info: dict[str, Any]) -> int:
        return int(info.get("loaded_context_length") or 4096)

    @staticmethod
    def use_ctx(model: str, ctx: int) -> None:
        """LM Studio giữ ngữ cảnh lúc nạp model, không cần nhớ gì thêm (Ollama thì cần)."""

    async def estimate_gb(self, model: str, ctx: int, info: dict[str, Any] | None = None) -> float | None:
        """VRAM (GiB) LM Studio ước lượng cần để nạp model với ngữ cảnh ctx (lms load --estimate-only, không nạp thật)."""
        def call() -> str:  # lms in phần ước lượng ra stderr, nên đọc cả hai luồng
            r = subprocess.run([_lms_exe(), "load", model, "-y", "-c", str(ctx), "--estimate-only"], capture_output=True,
                               text=True, timeout=60, encoding="utf-8", errors="replace", creationflags=_NO_WINDOW)
            return (r.stdout or "") + (r.stderr or "")

        try:
            out = await asyncio.to_thread(call)
        except (OSError, RuntimeError, subprocess.SubprocessError):
            return None
        out = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", out)  # bỏ mã màu ANSI (lms tô màu con số khi chạy từ server)
        m = re.search(r"Estimated GPU Memory:\s*([\d.]+)\s*GiB", out)
        return float(m.group(1)) if m else None

    # ---- sinh văn bản ---------------------------------------------------------
    def _payload(self, model: str, messages: list[dict[str, Any]], max_tokens: int, temperature: float,
                 think: bool | None, fmt: str | None) -> dict[str, Any]:
        p: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if think is False:
            p["reasoning_effort"] = "none"
        if fmt == "json":
            p["response_format"] = {"type": "json_object"}
        return p

    async def stream(self, model: str, messages: list[dict[str, Any]], max_tokens: int = -1, temperature: float = 0.2,
                     think: bool | None = None) -> AsyncIterator[dict[str, Any]]:
        """Hỏi model dạng stream. Trả từng sự kiện: {"text": ...} | {"think": ...} |
        {"done": True, "finish": ..., "tokens": số token sinh, "used_ctx": tổng token prompt + sinh}.
        think=False: tắt chế độ suy nghĩ (model có hỗ trợ)."""
        payload = {**self._payload(model, messages, max_tokens, temperature, think, None),
                   "stream": True, "stream_options": {"include_usage": True}}
        finish, tokens, used = None, 0, 0
        async with self._http.stream("POST", f"{self.base_url}/v1/chat/completions", json=payload) as r:
            if r.status_code != 200:
                raise RuntimeError(f"LM Studio trả lỗi {r.status_code}: {(await r.aread()).decode('utf-8', 'replace')[:300]}")
            async for line in r.aiter_lines():
                obj = _sse(line)
                if obj is None:
                    continue
                if obj.get("usage"):
                    tokens = obj["usage"].get("completion_tokens", 0)
                    used = obj["usage"].get("total_tokens", 0)
                for ch in obj.get("choices") or []:
                    finish = ch.get("finish_reason") or finish
                    d = ch.get("delta") or {}
                    if d.get("content"):
                        yield {"text": d["content"]}
                    elif d.get("reasoning_content") or d.get("reasoning"):
                        yield {"think": d.get("reasoning_content") or d.get("reasoning")}
        yield {"done": True, "finish": finish, "tokens": tokens, "used_ctx": used}

    async def complete(self, model: str, messages: list[dict[str, Any]], max_tokens: int = 600, temperature: float = 0.0,
                       think: bool | None = False, fmt: str | None = None, timeout: float = 600) -> tuple[str, str | None]:
        """Hỏi model, đợi trả lời trọn vẹn. Trả (chữ, lý do dừng: "stop" | "length" | ...)."""
        r = await self._http.post(f"{self.base_url}/v1/chat/completions", timeout=httpx.Timeout(timeout, connect=5),
                                  json={**self._payload(model, messages, max_tokens, temperature, think, fmt), "stream": False})
        if r.status_code != 200:
            raise RuntimeError(f"LM Studio trả lỗi {r.status_code}: {r.text[:300]}")
        ch = r.json()["choices"][0]
        return ch["message"].get("content") or "", ch.get("finish_reason")

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        r = await self._http.post(f"{self.base_url}/v1/embeddings", json={"model": model, "input": texts})
        if r.status_code != 200:
            hint = " Có thể VRAM đã đầy: hãy gỡ bớt model đang nạp hoặc chọn model embedding nhỏ hơn." if "load" in r.text.lower() else ""
            raise RuntimeError(f"LM Studio trả lỗi {r.status_code} khi tạo embedding: {r.text[:300]}{hint}")
        return [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        should_stop: Callable[[GenStats], bool] | None = None,
        **extra: Any,
    ) -> GenStats:
        """Gọi chat completion dạng stream và đo TTFT, tốc độ sinh (dùng cho benchmark).

        `messages` theo chuẩn OpenAI nên dùng được cả ảnh (image_url) cho model thị giác.
        `should_stop` được gọi sau mỗi 100 mẩu; trả True thì ngắt giữa chừng (finish_reason = "aborted"),
        dùng để chặn model lặp vòng khi không đặt giới hạn token.
        """
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            **extra,
        }
        st = GenStats()
        chunks = 0
        t0 = time.perf_counter()
        first: float | None = None
        async with self._http.stream("POST", f"{self.base_url}/v1/chat/completions", json=payload) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode("utf-8", "replace")
                raise RuntimeError(f"LM Studio trả lỗi {r.status_code}: {body[:500]}")
            async for line in r.aiter_lines():
                if line.startswith("data:") and line[5:].strip() == "[DONE]":
                    break
                obj = _sse(line)
                if obj is None:
                    continue
                if obj.get("usage"):
                    st.prompt_tokens = obj["usage"].get("prompt_tokens", 0)
                    st.completion_tokens = obj["usage"].get("completion_tokens", 0)
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = delta.get("content") or ""
                    think = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if piece or think:
                        if first is None:
                            first = time.perf_counter()
                        chunks += 1
                        st.text += piece
                        st.reasoning += think if isinstance(think, str) else ""
                    if ch.get("finish_reason"):
                        st.finish_reason = ch["finish_reason"]
                if should_stop and chunks and chunks % 100 == 0 and not st.finish_reason and should_stop(st):
                    st.finish_reason = "aborted"
                    break  # ra khỏi `async with` là đóng kết nối, LM Studio dừng sinh
        end = time.perf_counter()
        st.total_s = end - t0
        st.ttft_s = (first or end) - t0
        if not st.completion_tokens:  # server không trả usage → ước lượng theo số chunk
            st.completion_tokens = chunks
        return st
