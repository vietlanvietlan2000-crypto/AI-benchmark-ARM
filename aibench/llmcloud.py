"""Model AI trên cloud cho chatbot và dịch tin: các dịch vụ theo chuẩn API của OpenAI (OpenAI, Gemini, OpenRouter, DeepSeek,
Groq, máy chủ riêng…) và Claude của Anthropic (qua thư viện chính thức `anthropic`).

Khóa API lưu trong llm_cloud.json trên máy (không đưa lên GitHub); giao diện chỉ thấy khóa đã che.
Model cloud có mã dạng "cloud:<nhà cung cấp>:<tên model>" để phân biệt với model chạy trên máy.
Lớp CloudLM có cùng các hàm stream/complete/close như LMStudio/Ollama nên chatbot dùng chung một luồng xử lý.
"""
from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException

from . import runtime as rt
from .core import ROOT

router = APIRouter(prefix="/api/llm-cloud")
CONFIG = ROOT / "llm_cloud.json"
PREFIX = "cloud:"

PRESETS: list[dict[str, str]] = [
    {"id": "openai", "name": "OpenAI", "kind": "openai", "base_url": "https://api.openai.com/v1",
     "key_url": "https://platform.openai.com/api-keys"},
    {"id": "anthropic", "name": "Claude (Anthropic)", "kind": "anthropic", "base_url": "",
     "key_url": "https://console.anthropic.com/settings/keys"},
    {"id": "gemini", "name": "Google Gemini", "kind": "openai", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
     "key_url": "https://aistudio.google.com/apikey"},
    {"id": "openrouter", "name": "OpenRouter", "kind": "openai", "base_url": "https://openrouter.ai/api/v1",
     "key_url": "https://openrouter.ai/keys"},
    {"id": "deepseek", "name": "DeepSeek", "kind": "openai", "base_url": "https://api.deepseek.com/v1",
     "key_url": "https://platform.deepseek.com/api_keys"},
    {"id": "groq", "name": "Groq", "kind": "openai", "base_url": "https://api.groq.com/openai/v1",
     "key_url": "https://console.groq.com/keys"},
    {"id": "custom", "name": "Dịch vụ khác (chuẩn OpenAI)", "kind": "openai", "base_url": "", "key_url": ""},
]
PRESET = {p["id"]: p for p in PRESETS}
# Model không dùng để trò chuyện (ảnh, giọng nói, embedding…): ẩn khỏi danh sách
SKIP = re.compile(r"embed|whisper|tts|dall-e|image|moderation|transcribe|realtime|audio|search|computer-use|babbage|davinci|"
                  r"guard|rerank|veo|imagen|lyria|aqa", re.I)
# Model Claude có cơ chế dự phòng phía máy chủ khi bị từ chối (chuyển sang model khác cùng yêu cầu)
CLAUDE_FALLBACK = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
CLAUDE_MAX_OUT = 32000  # số token trả lời tối đa khi không giới hạn (stream)


# ---- cấu hình -----------------------------------------------------------------
def load() -> dict[str, Any]:
    try:
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        return cfg if isinstance(cfg.get("providers"), dict) else {"providers": {}}
    except (OSError, ValueError):
        return {"providers": {}}


def save(cfg: dict[str, Any]) -> None:
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def _mask(key: str) -> str:
    return "" if not key else (key[:4] + "…" + key[-4:] if len(key) > 12 else "…")


def is_cloud(model: str) -> bool:
    return model.startswith(PREFIX)


def split(model: str) -> tuple[str, str]:
    """"cloud:openai:gpt-5" → ("openai", "gpt-5"). Tên model có thể chứa dấu ":" (vd. OpenRouter "...:free")."""
    pid, _, name = model[len(PREFIX):].partition(":")
    return pid, name


def provider(pid: str) -> dict[str, Any]:
    p = load()["providers"].get(pid)
    if not p or not p.get("api_key"):
        raise RuntimeError(f"Chưa cài đặt khóa API cho dịch vụ cloud \"{pid}\". Mở ☁ Model cloud để nhập khóa.")
    return {**PRESET.get(pid, PRESET["custom"]), **p, "id": pid}


def client_for(model: str) -> tuple[Any, str]:
    """(client, tên model thật) cho mã model: model cloud → CloudLM; model trên máy → runtime đang chọn."""
    if is_cloud(model):
        pid, name = split(model)
        return CloudLM(provider(pid)), name
    return rt.client(), model


# ---- gọi model ----------------------------------------------------------------
class CloudLM:
    shared_ctx = False

    def __init__(self, p: dict[str, Any]):
        self.p = p
        self.name = p.get("name") or p["id"]
        self.kind = p.get("kind", "openai")
        self._http: httpx.AsyncClient | None = None
        self._ant: Any = None

    async def close(self) -> None:
        if self._http:
            await self._http.aclose()
        if self._ant:
            await self._ant.close()

    # -- chuẩn OpenAI --
    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=15),
                                           headers={"Authorization": f"Bearer {self.p['api_key']}"})
        return self._http

    def _url(self, path: str) -> str:
        base = (self.p.get("base_url") or "").rstrip("/")
        if not base:
            raise RuntimeError(f"Chưa nhập địa chỉ API cho {self.name}")
        return base + path

    def _oa_payload(self, model: str, messages: list[dict[str, Any]], max_tokens: int, temperature: float | None) -> dict[str, Any]:
        p: dict[str, Any] = {"model": model, "messages": messages}
        if temperature is not None:
            p["temperature"] = temperature
        if max_tokens and max_tokens > 0:
            # API của OpenAI dùng max_completion_tokens cho model mới (gpt-5, o-series); dịch vụ khác vẫn dùng max_tokens
            p["max_completion_tokens" if "api.openai.com" in self._url("") else "max_tokens"] = max_tokens
        return p

    @staticmethod
    def _fix(p: dict[str, Any], err: str) -> bool:
        """Model không nhận một tham số (vd. gpt-5 chỉ nhận temperature mặc định): bỏ/đổi tham số đó rồi gửi lại."""
        e = err.lower()
        if "temperature" in e and "temperature" in p:
            del p["temperature"]
            return True
        if "max_tokens" in e and "max_tokens" in p:
            p["max_completion_tokens"] = p.pop("max_tokens")
            return True
        if "max_completion_tokens" in e and "max_completion_tokens" in p:
            p["max_tokens"] = p.pop("max_completion_tokens")
            return True
        if "stream_options" in e and "stream_options" in p:
            del p["stream_options"]
            return True
        return False

    def _err(self, code: int, body: str) -> RuntimeError:
        try:
            obj = json.loads(body)
            obj = obj[0] if isinstance(obj, list) and obj else obj
            msg = (obj.get("error") or {}).get("message") if isinstance(obj.get("error"), dict) else obj.get("error") or obj.get("message")
        except (ValueError, AttributeError):
            msg = None
        msg = str(msg or body)[:400]
        if code in (401, 403):
            return RuntimeError(f"{self.name}: khóa API không đúng hoặc không có quyền ({code}). {msg}")
        if code == 429:
            return RuntimeError(f"{self.name}: vượt hạn mức hoặc hết tiền trong tài khoản (429). {msg}")
        if code == 404:
            return RuntimeError(f"{self.name}: không tìm thấy model hoặc địa chỉ API (404). {msg}")
        return RuntimeError(f"{self.name} trả lỗi {code}: {msg}")

    async def _oa_stream(self, model: str, messages: list[dict[str, Any]], max_tokens: int, temperature: float | None
                         ) -> AsyncIterator[dict[str, Any]]:
        p = {**self._oa_payload(model, messages, max_tokens, temperature), "stream": True, "stream_options": {"include_usage": True}}
        http = self._client()
        for _ in range(4):
            async with http.stream("POST", self._url("/chat/completions"), json=p) as r:
                if r.status_code == 400:
                    body = (await r.aread()).decode("utf-8", "replace")
                    if self._fix(p, body):
                        continue
                    raise self._err(400, body)
                if r.status_code != 200:
                    raise self._err(r.status_code, (await r.aread()).decode("utf-8", "replace"))
                finish, tokens, used = None, 0, 0
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    obj = json.loads(data)
                    if obj.get("error"):
                        raise RuntimeError(f"{self.name} báo lỗi: {obj['error']}")
                    if obj.get("usage"):
                        tokens = obj["usage"].get("completion_tokens") or tokens
                        used = obj["usage"].get("total_tokens") or used
                    for ch in obj.get("choices") or []:
                        finish = ch.get("finish_reason") or finish
                        d = ch.get("delta") or {}
                        if d.get("content"):
                            yield {"text": d["content"]}
                        elif d.get("reasoning_content") or d.get("reasoning"):
                            yield {"think": d.get("reasoning_content") or d.get("reasoning")}
                yield {"done": True, "finish": finish, "tokens": tokens, "used_ctx": used}
                return
        raise RuntimeError(f"{self.name} không nhận yêu cầu (sai tham số)")

    async def _oa_complete(self, model: str, messages: list[dict[str, Any]], max_tokens: int, temperature: float | None,
                           fmt: str | None, timeout: float) -> tuple[str, str | None]:
        p = self._oa_payload(model, messages, max_tokens, temperature)
        if fmt == "json":
            p["response_format"] = {"type": "json_object"}
        for _ in range(4):
            r = await self._client().post(self._url("/chat/completions"), json=p, timeout=httpx.Timeout(timeout, connect=15))
            if r.status_code == 400 and (self._fix(p, r.text) or ("response_format" in r.text and p.pop("response_format", None))):
                continue
            if r.status_code != 200:
                raise self._err(r.status_code, r.text)
            ch = r.json()["choices"][0]
            return ch["message"].get("content") or "", ch.get("finish_reason")
        raise RuntimeError(f"{self.name} không nhận yêu cầu (sai tham số)")

    # -- Claude (thư viện anthropic) --
    def _anthropic(self) -> Any:
        if self._ant is None:
            import anthropic

            self._ant = anthropic.AsyncAnthropic(api_key=self.p["api_key"], max_retries=2)
        return self._ant

    @staticmethod
    def _claude_msgs(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        """Tách các tin nhắn system ra thành tham số system; gộp các tin liên tiếp cùng vai."""
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system" and isinstance(m["content"], str))
        out: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] not in ("user", "assistant"):
                continue
            if out and out[-1]["role"] == m["role"] and isinstance(out[-1]["content"], str) and isinstance(m["content"], str):
                out[-1]["content"] += "\n\n" + m["content"]
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return system, out

    def _claude_args(self, model: str, messages: list[dict[str, Any]], max_tokens: int, think: bool | None) -> dict[str, Any]:
        system, msgs = self._claude_msgs(messages)
        kw: dict[str, Any] = {"model": model, "max_tokens": max_tokens if max_tokens and max_tokens > 0 else CLAUDE_MAX_OUT,
                              "messages": msgs}
        if system:
            kw["system"] = system
        if think is False:  # trả lời nhanh: suy nghĩ ít (model Claude mới không tắt hẳn được chế độ suy nghĩ)
            kw["output_config"] = {"effort": "low"}
        if model in CLAUDE_FALLBACK:
            kw["betas"] = ["server-side-fallback-2026-07-01"]
            kw["fallbacks"] = "default"
        return kw

    def _claude_err(self, e: Exception) -> RuntimeError:
        import anthropic

        if isinstance(e, anthropic.AuthenticationError):
            return RuntimeError("Claude: khóa API không đúng (401).")
        if isinstance(e, anthropic.PermissionDeniedError):
            return RuntimeError(f"Claude: khóa API không có quyền dùng model này. {e.message}")
        if isinstance(e, anthropic.NotFoundError):
            return RuntimeError(f"Claude: không tìm thấy model. {e.message}")
        if isinstance(e, anthropic.RateLimitError):
            return RuntimeError("Claude: vượt hạn mức gọi API (429), hãy thử lại sau.")
        if isinstance(e, anthropic.APIStatusError):
            return RuntimeError(f"Claude trả lỗi {e.status_code}: {e.message}")
        if isinstance(e, anthropic.APIConnectionError):
            return RuntimeError("Không kết nối được tới Claude. Kiểm tra kết nối internet.")
        return RuntimeError(str(e))

    @staticmethod
    def _drop_effort(kw: dict[str, Any], e: Exception) -> bool:
        """Model Claude đời cũ không nhận effort: bỏ đi rồi gửi lại."""
        if "output_config" in kw and "effort" in str(e).lower():
            del kw["output_config"]
            return True
        return False

    async def _claude_stream(self, model: str, messages: list[dict[str, Any]], max_tokens: int, think: bool | None
                             ) -> AsyncIterator[dict[str, Any]]:
        import anthropic

        kw = self._claude_args(model, messages, max_tokens, think)
        for attempt in range(2):
            wrote = False
            try:
                async with self._anthropic().beta.messages.stream(**kw) as s:
                    async for ev in s:
                        if ev.type == "content_block_start" and ev.content_block.type in ("thinking", "redacted_thinking"):
                            yield {"think": "…"}
                        elif ev.type == "content_block_delta" and ev.delta.type == "text_delta" and ev.delta.text:
                            wrote = True
                            yield {"text": ev.delta.text}
                    msg = await s.get_final_message()
            except anthropic.BadRequestError as e:
                if attempt == 0 and not wrote and self._drop_effort(kw, e):
                    continue
                raise self._claude_err(e) from e
            except anthropic.APIError as e:
                raise self._claude_err(e) from e
            if msg.stop_reason == "refusal":
                raise RuntimeError("Claude từ chối trả lời yêu cầu này.")
            u = msg.usage
            yield {"done": True, "finish": "length" if msg.stop_reason == "max_tokens" else "stop",
                   "tokens": u.output_tokens, "used_ctx": (u.input_tokens or 0) + (u.output_tokens or 0)}
            return

    async def _claude_complete(self, model: str, messages: list[dict[str, Any]], max_tokens: int, think: bool | None,
                               timeout: float) -> tuple[str, str | None]:
        import anthropic

        kw = self._claude_args(model, messages, max_tokens, think)
        for attempt in range(2):
            try:
                msg = await self._anthropic().with_options(timeout=timeout).beta.messages.create(**kw)
            except anthropic.BadRequestError as e:
                if attempt == 0 and self._drop_effort(kw, e):
                    continue
                raise self._claude_err(e) from e
            except anthropic.APIError as e:
                raise self._claude_err(e) from e
            if msg.stop_reason == "refusal":
                raise RuntimeError("Claude từ chối trả lời yêu cầu này.")
            text = "".join(b.text for b in msg.content if b.type == "text")
            return text, "length" if msg.stop_reason == "max_tokens" else "stop"
        raise RuntimeError("Claude không nhận yêu cầu")

    # -- giao diện chung (giống LMStudio / Ollama) --
    async def stream(self, model: str, messages: list[dict[str, Any]], max_tokens: int = -1, temperature: float = 0.2,
                     think: bool | None = None) -> AsyncIterator[dict[str, Any]]:
        it = (self._claude_stream(model, messages, max_tokens, think) if self.kind == "anthropic"
              else self._oa_stream(model, messages, max_tokens, temperature))
        async for e in it:
            yield e

    async def complete(self, model: str, messages: list[dict[str, Any]], max_tokens: int = 600, temperature: float = 0.0,
                       think: bool | None = False, fmt: str | None = None, timeout: float = 600) -> tuple[str, str | None]:
        if self.kind == "anthropic":
            # chế độ suy nghĩ của Claude tính vào max_tokens: cho dư để không bị cắt mất câu trả lời
            return await self._claude_complete(model, messages, max(max_tokens, 4000), think, timeout)
        return await self._oa_complete(model, messages, max_tokens, temperature, fmt, timeout)

    async def list_models(self) -> list[str]:
        if self.kind == "anthropic":
            try:
                return [m.id async for m in self._anthropic().models.list(limit=100)]
            except Exception as e:  # noqa: BLE001
                raise self._claude_err(e) from e
        r = await self._client().get(self._url("/models"), timeout=30)
        if r.status_code != 200:
            raise self._err(r.status_code, r.text)
        data = r.json()
        items = data.get("data") if isinstance(data, dict) else data
        ids = [str(m.get("id", "")).removeprefix("models/") for m in items or [] if isinstance(m, dict)]
        return sorted({i for i in ids if i and not SKIP.search(i)})


# ---- API cho giao diện ---------------------------------------------------------
def _public(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for pid, p in cfg["providers"].items():
        base = PRESET.get(pid, PRESET["custom"])
        out.append({"id": pid, "name": p.get("name") or base["name"], "kind": p.get("kind") or base["kind"],
                    "base_url": p.get("base_url", base["base_url"]), "key": _mask(p.get("api_key", "")),
                    "models": p.get("models", [])})
    return out


@router.get("")
async def get_config() -> dict[str, Any]:
    return {"presets": PRESETS, "providers": _public(load())}


@router.put("/provider/{pid}")
async def put_provider(pid: str, body: dict[str, Any]) -> dict[str, Any]:
    """Lưu khóa API (bỏ trống = giữ khóa cũ), thử lấy danh sách model để kiểm tra khóa."""
    if not re.fullmatch(r"[\w-]{1,40}", pid):
        raise HTTPException(400, "Mã dịch vụ không hợp lệ")
    cfg = load()
    base = PRESET.get(pid, PRESET["custom"])
    old = cfg["providers"].get(pid, {})
    key = str(body.get("api_key") or "").strip() or old.get("api_key", "")
    if not key:
        raise HTTPException(400, "Hãy nhập khóa API")
    p = {"api_key": key, "name": str(body.get("name") or old.get("name") or base["name"]).strip(),
         "kind": base["kind"] if pid in PRESET and pid != "custom" else ("anthropic" if body.get("kind") == "anthropic" else "openai"),
         "base_url": str(body.get("base_url") or old.get("base_url") or base["base_url"]).strip()}
    lm = CloudLM({**p, "id": pid})
    try:
        p["models"] = await lm.list_models()
    except RuntimeError as e:
        raise HTTPException(400, str(e)) from e
    except httpx.HTTPError as e:
        raise HTTPException(400, f"Không kết nối được tới {p['base_url'] or p['name']}: {e}") from e
    finally:
        await lm.close()
    if not p["models"]:
        raise HTTPException(400, "Khóa hợp lệ nhưng dịch vụ không trả về model trò chuyện nào")
    cfg["providers"][pid] = p
    save(cfg)
    return {"providers": _public(cfg)}


@router.delete("/provider/{pid}")
async def delete_provider(pid: str) -> dict[str, Any]:
    cfg = load()
    cfg["providers"].pop(pid, None)
    save(cfg)
    return {"providers": _public(cfg)}
