"""Máy chủ AI cho máy con: cho các máy khác (kể cả qua Internet) dùng model AI đang chạy trên máy này qua API chuẩn OpenAI.

- Một máy chủ web thứ hai (cổng riêng, mặc định 8771) chỉ có các đường /v1/... và luôn đòi khóa API. Giao diện quản trị
  (cổng 8770) vẫn chỉ mở trên máy này; máy con không bao giờ thấy các lệnh xóa dữ liệu, cài đặt, khóa cloud…
- /v1/models, /v1/chat/completions (có stream), /v1/embeddings: chuyển tới LM Studio / Ollama sau khi app tự nạp model
  với ngữ cảnh vừa VRAM (như Chatbot). Model cloud (mã "cloud:<dịch vụ>:<model>") chỉ dùng được với khóa được cho phép.
- Ra Internet bằng Cloudflare Tunnel: app tải cloudflared chính thức (kiểm tra SHA-256) vào tools/, mở đường hầm HTTPS
  tới cổng máy con. Link tạm *.trycloudflare.com (không cần tài khoản) hoặc tên miền riêng bằng token của tunnel.
- Khóa API chỉ lưu mã băm (SHA-256) trong gateway.json; nhật ký yêu cầu ở gateway_log.jsonl. Hai file không đưa lên GitHub.
- Web app đăng nhập bằng tài khoản (tên, mật khẩu, vai trò: accounts.py) hoặc bằng khóa API; cả hai đi qua _auth.
- Khóa loại "chat" (chat tích hợp cho web khác): chỉ hỏi được model và lời dặn chủ máy chủ đã đặt, xem webchat.py.
- Tra tài liệu, dịch tin, video, job chạy nền, tải tài liệu lên và web app cho điện thoại: xem remote.py.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import secrets
import socket
import subprocess
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import accounts, llmcloud
from . import runtime as rt
from .core import ROOT

BRAND = "AI Bench Spark"
DEFAULT_PORT = 8771
CONFIG = ROOT / "gateway.json"
LOG = ROOT / "gateway_log.jsonl"
TOOLS = ROOT / "tools"
CLOUDFLARED = TOOLS / "cloudflared.exe"
KEY_PREFIX = "aib_"
COOKIE = "aib_key"
FAIL_LIMIT, FAIL_WINDOW = 10, 600   # sai khóa 10 lần trong 10 phút → chặn IP đó 10 phút

router = APIRouter(prefix="/api/gateway")   # quản trị: chỉ có trên giao diện của máy này
api = FastAPI(title=f"{BRAND} API", version="1.0",
              description="API chuẩn OpenAI của AI Bench. Gửi khóa trong header: Authorization: Bearer <khóa>.")

_lock = threading.RLock()   # bọc mọi lần đọc–sửa–ghi gateway.json (máy con và giao diện ghi cùng lúc)
state: dict[str, Any] = {"server": None, "thread": None, "loop": None, "sem": None, "started": 0.0, "error": "",
                         "tunnel": None, "tunnel_url": "", "tunnel_status": "off", "tunnel_error": "", "tunnel_log": deque(maxlen=40)}
_fails: dict[str, list[float]] = {}


# ---- cấu hình ----------------------------------------------------------------------------
def load() -> dict[str, Any]:
    try:
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    cfg.setdefault("enabled", False)
    cfg.setdefault("port", DEFAULT_PORT)
    cfg.setdefault("lan", False)
    cfg.setdefault("max_parallel", 2)
    cfg.setdefault("keys", [])
    cfg.setdefault("user_model", "")    # model duy nhất cho tài khoản Nhân viên / Khách (quản trị viên chọn)
    t = cfg.setdefault("tunnel", {})
    t.setdefault("mode", "quick")        # quick: link tạm · token: tên miền riêng
    t.setdefault("auto", False)          # tự bật đường hầm khi mở app
    t.setdefault("token", "")
    t.setdefault("public_url", "")
    return cfg


def save(cfg: dict[str, Any]) -> None:
    with _lock:
        tmp = CONFIG.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(CONFIG)


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _public_key(k: dict[str, Any]) -> dict[str, Any]:
    out = {x: k.get(x) for x in ("id", "name", "prefix", "cloud", "upload", "created", "last_used", "uses", "last_ip")}
    if k.get("kind") == "chat":
        out |= {"kind": "chat", "chat": webchat.clean({}, k["chat"]), "today": webchat.used_today(k)}
    return out


# ---- nhật ký -----------------------------------------------------------------------------
def _log(entry: dict[str, Any]) -> None:
    entry = {"t": round(time.time(), 1), **entry}
    with _lock:
        try:
            if LOG.is_file() and LOG.stat().st_size > 5_000_000:   # giữ file nhật ký dưới ~5 MB
                lines = LOG.read_text(encoding="utf-8").splitlines()[-5000:]
                LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass


def recent(n: int = 50) -> list[dict[str, Any]]:
    try:
        lines = LOG.read_text(encoding="utf-8").splitlines()[-n:]
    except OSError:
        return []
    out = []
    for ln in reversed(lines):
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


# ---- lỗi theo chuẩn OpenAI -----------------------------------------------------------------
class ApiError(Exception):
    def __init__(self, status: int, message: str, code: str = "error", typ: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.code, self.typ = status, message, code, typ


@api.exception_handler(ApiError)
async def _api_error(_: Request, e: ApiError) -> JSONResponse:
    return JSONResponse({"error": {"message": e.message, "type": e.typ, "code": e.code}}, status_code=e.status)


def _client_ip(req: Request) -> str:
    host = req.client.host if req.client else ""
    if host in ("127.0.0.1", "::1"):   # qua Cloudflare Tunnel: IP thật của máy con nằm trong header của Cloudflare
        return req.headers.get("cf-connecting-ip") or host
    return host


def _same_origin(req: Request) -> bool:
    """Yêu cầu ghi dùng cookie phải do chính trang web app gửi (chặn trang khác, kể cả tên miền con khác, mượn phiên đăng nhập)."""
    origin = req.headers.get("origin")
    if req.method in ("GET", "HEAD") or not origin:
        return True
    host = origin.split("://", 1)[-1].lower()
    public = load()["tunnel"]["public_url"].split("://", 1)[-1].lower()
    return host in (req.headers.get("host", "").lower(), public)


def _auth(req: Request, allow_change: bool = False, allow_chat: bool = False) -> dict[str, Any]:
    """Trả về khóa API hoặc tài khoản (cùng một dạng, xem accounts.as_key). allow_change: cho cả tài khoản chưa đổi mật khẩu tạm;
    allow_chat: cho cả khóa chat tích hợp (mặc định bị từ chối, nên đường mới thêm sau này cũng không lọt)."""
    ip = _client_ip(req)
    has_header = bool(req.headers.get("authorization") or req.headers.get("x-api-key"))
    cookie = "" if has_header else req.cookies.get(COOKIE, "")
    if cookie and not _same_origin(req):
        raise ApiError(403, "Yêu cầu không đến từ web app này.", "bad_origin", "permission_error")
    if cookie.startswith(accounts.SESSION_PREFIX):
        u = accounts.session_user(cookie, ip)
        if not u:
            raise ApiError(401, "Phiên đăng nhập đã hết hạn. Hãy đăng nhập lại.", "session_expired", "authentication_error")
        if u.get("must_change") and not allow_change:
            raise ApiError(403, "Hãy đổi mật khẩu tạm trước khi dùng.", "password_change_required", "permission_error")
        return accounts.as_key(u)
    if not has_header and not cookie:   # chưa đăng nhập: không tính là một lần nhập sai khóa
        raise ApiError(401, "Thiếu hoặc sai khóa API. Gửi header: Authorization: Bearer <khóa>", "invalid_api_key", "authentication_error")
    now = time.time()
    fails = [t for t in _fails.get(ip, []) if now - t < FAIL_WINDOW]
    _fails[ip] = fails
    if len(fails) >= FAIL_LIMIT:
        raise ApiError(429, "Sai khóa API quá nhiều lần, hãy thử lại sau ít phút.", "too_many_failed_auth", "rate_limit_error")
    h = req.headers.get("authorization", "")
    key = h[7:].strip() if h.lower().startswith("bearer ") else req.headers.get("x-api-key", "").strip()
    key = key or cookie   # web app trên điện thoại: khóa nằm trong cookie HttpOnly
    hit = None
    if key.startswith(KEY_PREFIX):
        hk = _hash(key)
        hit = next((k for k in load()["keys"] if secrets.compare_digest(k.get("hash", ""), hk)), None)
    if not hit:
        fails.append(now)
        _log({"ip": ip, "path": req.url.path, "status": 401})
        raise ApiError(401, "Thiếu hoặc sai khóa API. Gửi header: Authorization: Bearer <khóa>", "invalid_api_key", "authentication_error")
    if hit.get("kind") == "chat":
        if not allow_chat:
            raise ApiError(403, "Khóa chat tích hợp chỉ dùng được cho POST /v1/chat/completions.", "chat_key_only", "permission_error")
        return hit
    return {"docs": True, "tools": True, **hit}   # khóa API dùng được mọi tính năng; cloud và upload là quyền cấp riêng


def force_model(k: dict[str, Any], body: dict[str, Any]) -> bool:
    """Tài khoản Nhân viên / Khách: thay model trong yêu cầu bằng model quản trị viên đã chọn, dù máy con gửi lên model nào.
    Trả về True nếu đã thay (model cloud do quản trị viên chọn thì không hỏi quyền cloud của từng người nữa)."""
    if not k.get("model_locked"):
        return False
    model = load()["user_model"]
    if not model:
        raise ApiError(503, "Quản trị viên chưa chọn model cho tài khoản của bạn. Hãy báo quản trị viên chọn trong tab Tài khoản trên máy chủ.",
                       "model_not_set", "server_error")
    body["model"] = model
    return True


def _touch(key_id: str, ip: str) -> None:
    if key_id.startswith(accounts.ID_PREFIX):
        return accounts.touch(key_id, ip)
    with _lock:
        cfg = load()
        for k in cfg["keys"]:
            if k["id"] == key_id:
                k["last_used"], k["last_ip"], k["uses"] = time.time(), ip, int(k.get("uses") or 0) + 1
        save(cfg)


async def _on_main(fn: Callable[[], Awaitable[Any]]) -> Any:
    """Chạy một việc (nạp model…) trên vòng lặp của app chính, nơi giữ trạng thái chung với Chatbot và Benchmark."""
    loop = state["loop"]
    if loop is None or loop.is_closed():
        return await fn()
    return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(fn(), loop))


def _busy() -> bool:
    from . import chat
    return bool(chat.busy())


# ---- /v1 -----------------------------------------------------------------------------------
@api.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "name": BRAND}


@api.get("/v1/models")
async def models(req: Request) -> dict[str, Any]:
    k = _auth(req, allow_chat=True)
    if k.get("kind") == "chat":
        return {"object": "list", "data": [{"id": webchat.MODEL, "object": "model", "created": 0, "owned_by": BRAND, "type": "llm"}]}
    if k.get("model_locked"):   # Nhân viên / Khách chỉ thấy model quản trị viên đã chọn
        m = load()["user_model"]
        return {"object": "list", "data": [{"id": m, "object": "model", "created": 0, "owned_by": BRAND, "type": "llm"}] if m else []}
    lm = rt.client()
    try:
        local = await lm.list_models()
    except Exception as e:  # noqa: BLE001
        raise ApiError(503, f"{rt.name()} chưa chạy trên máy chủ: {e}", "runtime_unavailable", "server_error") from e
    finally:
        await lm.close()
    data = [{"id": m["id"], "object": "model", "created": 0, "owned_by": rt.name(),
             "type": m.get("type") or "llm", "state": m.get("state", "")} for m in local]
    if k.get("cloud"):
        for p in llmcloud._public(llmcloud.load()):
            data += [{"id": f"cloud:{p['id']}:{m}", "object": "model", "created": 0, "owned_by": p["name"], "type": "llm"}
                     for m in p["models"]]
    return {"object": "list", "data": data}


def _sem() -> asyncio.Semaphore:
    if state["sem"] is None:
        state["sem"] = asyncio.Semaphore(max(1, int(load()["max_parallel"])))
    return state["sem"]


async def _proxy(req: Request, k: dict[str, Any], url: str, body: dict[str, Any], headers: dict[str, str],
                 model: str, t0: float) -> Response:
    """Chuyển yêu cầu tới runtime / dịch vụ cloud chuẩn OpenAI, trả nguyên kết quả (kể cả stream SSE) cho máy con."""
    ip = _client_ip(req)
    http = httpx.AsyncClient(timeout=httpx.Timeout(900, connect=15))
    sem = _sem()
    await sem.acquire()
    released = False

    def done(status: int, usage: dict[str, Any] | None = None) -> None:
        nonlocal released
        if not released:
            released = True
            sem.release()
        _log({"key": k["name"], "key_id": k["id"], "ip": ip, "path": req.url.path, "model": model, "status": status,
              "ms": int((time.perf_counter() - t0) * 1000), "tokens": (usage or {}).get("total_tokens")})
    try:
        up = await http.send(http.build_request("POST", url, json=body, headers=headers), stream=True)
    except httpx.HTTPError as e:
        done(502)
        await http.aclose()
        raise ApiError(502, f"Không kết nối được tới model: {e}", "upstream_unavailable", "server_error") from e
    if not body.get("stream") or up.status_code >= 400:
        try:
            raw = await up.aread()
        finally:
            await up.aclose()
            await http.aclose()
        usage = None
        try:
            usage = json.loads(raw).get("usage")
        except (ValueError, AttributeError):
            pass
        done(up.status_code, usage)
        return Response(raw, status_code=up.status_code, media_type=up.headers.get("content-type", "application/json"))

    async def relay() -> AsyncIterator[bytes]:
        usage = None
        tail = b""
        try:
            async for chunk in up.aiter_raw():
                tail = (tail + chunk)[-4000:]
                yield chunk
            for line in reversed(tail.split(b"\n")):   # stream_options.include_usage: chunk cuối có "usage"
                if line.startswith(b"data: {") and b'"usage"' in line:
                    try:
                        usage = json.loads(line[6:]).get("usage") or None
                    except ValueError:
                        continue
                    if usage:
                        break
        finally:
            await up.aclose()
            await http.aclose()
            done(up.status_code, usage)

    return StreamingResponse(relay(), status_code=up.status_code, media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
    return str(content or "")


async def _claude(req: Request, k: dict[str, Any], p: dict[str, Any], name: str, body: dict[str, Any], model: str,
                  t0: float) -> Response:
    """Claude (Anthropic) không theo chuẩn OpenAI: gọi qua thư viện anthropic rồi trả lời theo dạng của OpenAI (chỉ chữ)."""
    lm = llmcloud.CloudLM(p)
    msgs = [{"role": m.get("role", "user"), "content": _text(m.get("content"))} for m in body.get("messages") or []]
    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or -1)
    cid, created = "chatcmpl-" + secrets.token_hex(12), int(time.time())
    ip = _client_ip(req)

    def log(status: int) -> None:
        _log({"key": k["name"], "key_id": k["id"], "ip": ip, "path": req.url.path, "model": model, "status": status,
              "ms": int((time.perf_counter() - t0) * 1000)})
    if not body.get("stream"):
        try:
            text = "".join([e["text"] async for e in lm.stream(name, msgs, max_tokens=max_tokens) if e.get("text")])
        except RuntimeError as e:
            log(502)
            raise ApiError(502, str(e), "upstream_error", "server_error") from e
        finally:
            await lm.close()
        log(200)
        return JSONResponse({"id": cid, "object": "chat.completion", "created": created, "model": model,
                             "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]})

    async def sse() -> AsyncIterator[str]:
        def chunk(delta: dict[str, Any], finish: str | None = None) -> str:
            return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                                          "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}, ensure_ascii=False) + "\n\n"
        status = 200
        try:
            yield chunk({"role": "assistant", "content": ""})
            async for e in lm.stream(name, msgs, max_tokens=max_tokens):
                if e.get("text"):
                    yield chunk({"content": e["text"]})
            yield chunk({}, "stop")
        except RuntimeError as e:
            status = 502
            yield "data: " + json.dumps({"error": {"message": str(e), "type": "server_error"}}, ensure_ascii=False) + "\n\n"
        finally:
            await lm.close()
            log(status)
        yield "data: [DONE]\n\n"
    return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


async def _body(req: Request) -> dict[str, Any]:
    try:
        body = await req.json()
    except ValueError as e:
        raise ApiError(400, "Nội dung yêu cầu phải là JSON") from e
    if not isinstance(body, dict) or not body.get("model"):
        raise ApiError(400, "Thiếu tên model (trường \"model\"). Xem danh sách ở GET /v1/models", "model_required")
    return body


@api.post("/v1/chat/completions")
async def chat_completions(req: Request) -> Response:
    from . import chat
    t0 = time.perf_counter()
    k = _auth(req, allow_chat=True)
    if k.get("kind") == "chat":
        return await webchat.respond(req, k)
    body = await _body(req)
    forced = force_model(k, body)
    model = str(body["model"])
    _touch(k["id"], _client_ip(req))
    if llmcloud.is_cloud(model):
        if not forced and not k.get("cloud"):
            raise ApiError(403, "Khóa API này không được dùng model cloud. Chủ máy chủ có thể bật quyền này trong tab Máy chủ.",
                           "cloud_not_allowed", "permission_error")
        pid, name = llmcloud.split(model)
        try:
            p = llmcloud.provider(pid)
        except RuntimeError as e:
            raise ApiError(404, str(e), "model_not_found") from e
        if p.get("kind") == "anthropic":
            return await _claude(req, k, p, name, body, model, t0)
        base = (p.get("base_url") or "").rstrip("/")
        return await _proxy(req, k, base + "/chat/completions", {**body, "model": name},
                            {"Authorization": f"Bearer {p['api_key']}"}, model, t0)
    if _busy():
        raise ApiError(503, "Máy chủ đang chạy benchmark, hãy thử lại sau ít phút.", "server_busy", "server_error")
    try:
        await _on_main(lambda: chat._prepare_model(model))
    except RuntimeError as e:
        raise ApiError(404, f"Không dùng được model {model}: {e}", "model_not_found") from e
    except httpx.HTTPError as e:
        raise ApiError(503, f"{rt.name()} chưa chạy trên máy chủ: {e}", "runtime_unavailable", "server_error") from e
    return await _proxy(req, k, rt.url() + "/v1/chat/completions", body, {}, model, t0)


@api.post("/v1/embeddings")
async def embeddings(req: Request) -> Response:
    from . import chat
    t0 = time.perf_counter()
    k = _auth(req)
    if k.get("model_locked"):
        raise ApiError(403, "Tài khoản của bạn không được chọn model.", "model_locked", "permission_error")
    body = await _body(req)
    model = str(body["model"])
    _touch(k["id"], _client_ip(req))
    if llmcloud.is_cloud(model):
        raise ApiError(400, "Embedding chỉ dùng model trên máy chủ.", "model_not_supported")
    if _busy():
        raise ApiError(503, "Máy chủ đang chạy benchmark, hãy thử lại sau ít phút.", "server_busy", "server_error")
    try:
        await _on_main(lambda: chat._prepare_embed(model))
    except RuntimeError as e:
        raise ApiError(404, str(e), "model_not_found") from e
    return await _proxy(req, k, rt.url() + "/v1/embeddings", body, {}, model, t0)


# ---- chạy / dừng máy chủ cho máy con ----------------------------------------------------------
def running() -> bool:
    s = state["server"]
    return bool(s and s.started and not s.should_exit and state["thread"] and state["thread"].is_alive())


def _port_free(host: str, port: int) -> bool:
    with socket.socket() as sk:
        sk.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE if hasattr(socket, "SO_EXCLUSIVEADDRUSE") else socket.SO_REUSEADDR, 1)
        try:
            sk.bind((host, port))
            return True
        except OSError:
            return False


def start() -> None:
    import uvicorn
    if running():
        return
    cfg = load()
    host = "0.0.0.0" if cfg["lan"] else "127.0.0.1"
    port = int(cfg["port"])
    if not _port_free(host, port):
        state["error"] = f"Cổng {port} đang bị chương trình khác dùng. Hãy đổi cổng."
        raise RuntimeError(state["error"])
    srv = uvicorn.Server(uvicorn.Config(api, host=host, port=port, log_level="warning", access_log=False))
    th = threading.Thread(target=srv.run, name="gateway", daemon=True)
    state.update(server=srv, thread=th, sem=None, error="", started=time.time(), host=host, port=port)
    th.start()
    for _ in range(100):
        if srv.started or not th.is_alive():
            break
        time.sleep(0.05)
    if not srv.started:
        state["error"] = f"Không mở được cổng {port}."
        raise RuntimeError(state["error"])


def stop() -> None:
    s, th = state["server"], state["thread"]
    if s:
        s.should_exit = True
    if th:
        th.join(5)
    state.update(server=None, thread=None, sem=None)


def lan_ips() -> list[str]:
    ips: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith(("127.", "169.254.")):
                ips.add(ip)
    except OSError:
        pass
    return sorted(ips)


# ---- Cloudflare Tunnel ---------------------------------------------------------------------
def _download_cloudflared() -> str:
    """Tải cloudflared bản Windows chính thức từ GitHub, so mã SHA-256 ghi trong trang phát hành. Máy Windows ARM chạy
    bản x64 này qua giả lập (Cloudflare chưa có bản ARM64 cho Windows)."""
    with httpx.Client(timeout=httpx.Timeout(300, connect=20), follow_redirects=True,
                      headers={"Accept": "application/vnd.github+json"}) as http:
        rel = http.get("https://api.github.com/repos/cloudflare/cloudflared/releases/latest").json()
        name = "cloudflared-windows-amd64.exe"
        asset = next((a for a in rel.get("assets", []) if a.get("name") == name), None)
        want = re.search(rf"{re.escape(name)}:\s*([0-9a-f]{{64}})", rel.get("body") or "")
        if not asset or not want:
            raise RuntimeError("Không tìm thấy bản cloudflared cho Windows trên GitHub.")
        data = http.get(asset["browser_download_url"]).content
    if hashlib.sha256(data).hexdigest() != want.group(1):
        raise RuntimeError("File cloudflared tải về không khớp mã SHA-256, đã bỏ.")
    TOOLS.mkdir(exist_ok=True)
    tmp = CLOUDFLARED.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(CLOUDFLARED)
    return str(CLOUDFLARED)


def tunnel_running() -> bool:
    p = state["tunnel"]
    return bool(p and p.poll() is None)


def tunnel_start() -> None:
    """Chạy trong luồng nền (tải cloudflared lần đầu mất vài chục giây)."""
    if tunnel_running():
        return
    cfg = load()
    t = cfg["tunnel"]
    if t["mode"] == "token" and not t["token"]:
        raise RuntimeError("Hãy dán token của Cloudflare Tunnel (tên miền riêng).")
    if not running():
        start()
    state.update(tunnel_status="starting", tunnel_url="", tunnel_error="")
    try:
        if not CLOUDFLARED.is_file():
            state["tunnel_status"] = "downloading"
            _download_cloudflared()
        env = dict(os.environ)
        if t["mode"] == "token":
            cmd = [str(CLOUDFLARED), "tunnel", "--no-autoupdate", "run"]
            env["TUNNEL_TOKEN"] = t["token"]   # qua biến môi trường để token không lộ trong danh sách tiến trình
        else:
            cmd = [str(CLOUDFLARED), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{state.get('port') or cfg['port']}"]
        # Không tách cửa sổ: cloudflared dùng chung cửa sổ dòng lệnh với app nên đóng app là đường hầm tắt theo.
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,  # noqa: S603
                             env=env, text=True, encoding="utf-8", errors="replace", bufsize=1)
    except Exception as e:  # noqa: BLE001
        state.update(tunnel_status="error", tunnel_error=str(e))
        raise
    state["tunnel"] = p
    if t["mode"] == "token":
        state["tunnel_url"] = t["public_url"]

    def read() -> None:
        for line in p.stdout:
            line = line.strip()
            state["tunnel_log"].append(line)
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m and t["mode"] == "quick":
                state["tunnel_url"] = m.group(0)
            if ("Registered tunnel connection" in line or "Connection registered" in line) and \
                    state["tunnel_status"] not in ("verifying", "connected"):
                state["tunnel_status"] = "verifying"
                state["tunnel_error"] = ""
                threading.Thread(target=_verify, args=(p,), name="tunnel-verify", daemon=True).start()
            elif " ERR " in line or line.startswith("ERR"):
                state["tunnel_error"] = re.sub(r"^\S+\s+ERR\s+", "", line)[:300]
        state["tunnel_status"] = "error" if state["tunnel_status"] != "off" else "off"
        if not state["tunnel_error"]:
            state["tunnel_error"] = "cloudflared đã dừng."
    threading.Thread(target=read, name="cloudflared", daemon=True).start()


def _dns_ready(host: str) -> bool:
    """Tên miền đã có trên DNS công cộng chưa (hỏi qua DNS-over-HTTPS của Cloudflare, không dùng bộ nhớ DNS của máy này:
    hỏi sớm qua DNS thường thì Windows nhớ luôn kết quả "không có" thêm vài phút)."""
    for typ in ("A", "AAAA"):
        try:
            r = httpx.get("https://cloudflare-dns.com/dns-query", params={"name": host, "type": typ},
                          headers={"Accept": "application/dns-json"}, timeout=8)
            if r.json().get("Status") == 0 and r.json().get("Answer"):
                return True
        except (httpx.HTTPError, ValueError):
            pass
    return False


def _verify(p: subprocess.Popen[str]) -> None:
    """Đường hầm vừa nối: chỉ báo "Đã kết nối" (và hiện link) khi link đã mở được thật từ Internet. Link trycloudflare mới tạo
    thường mất 10 giây – 2 phút mới có trên DNS; máy con mở sớm quá sẽ gặp lỗi DNS_PROBE_FINISHED_NXDOMAIN."""
    deadline = time.time() + 180
    while time.time() < deadline and state["tunnel"] is p and p.poll() is None:
        url = state["tunnel_url"]
        if not url:   # tên miền riêng chưa nhập địa chỉ công khai: không có gì để thử
            if load()["tunnel"]["mode"] == "token":
                break
        else:
            try:
                host = httpx.URL(url).host
                if _dns_ready(host):
                    r = httpx.get(url.rstrip("/") + "/health", timeout=10)
                    if r.status_code == 200 and r.json().get("name") == BRAND:
                        break
            except (httpx.HTTPError, ValueError):
                pass
        time.sleep(3)
    if state["tunnel"] is p and p.poll() is None and state["tunnel_status"] == "verifying":
        state["tunnel_status"] = "connected"


def tunnel_stop() -> None:
    p = state["tunnel"]
    state["tunnel_status"] = "off"
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()
    state.update(tunnel=None, tunnel_url="", tunnel_error="")


def boot(loop: asyncio.AbstractEventLoop) -> None:
    """Gọi khi app khởi động: tự bật máy chủ cho máy con (và đường hầm) nếu lần trước đã bật."""
    state["loop"] = loop
    cfg = load()
    if not cfg["enabled"]:
        return
    try:
        start()
    except RuntimeError:
        return
    if cfg["tunnel"]["auto"]:
        threading.Thread(target=lambda: _safe(tunnel_start), daemon=True).start()


def shutdown() -> None:
    tunnel_stop()
    stop()


def _safe(fn: Callable[[], Any]) -> None:
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        state.update(tunnel_status="error", tunnel_error=str(e))


# ---- tường lửa Windows (chỉ cần khi cho máy trong mạng LAN kết nối thẳng) ------------------------
RULE = "AI Bench Spark - cong may con"


def firewall_has_rule(port: int) -> bool:
    if os.name != "nt":
        return True
    r = subprocess.run(["netsh", "advfirewall", "firewall", "show", "rule", f"name={RULE}"], capture_output=True,  # noqa: S603, S607
                       text=True, errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return r.returncode == 0 and f"{port}" in r.stdout


def firewall_open(port: int) -> None:
    """Mở hộp thoại UAC để người dùng đồng ý thêm quy tắc tường lửa (cần quyền quản trị)."""
    args = (f'advfirewall firewall delete rule name="{RULE}" & netsh advfirewall firewall add rule name="{RULE}" '
            f"dir=in action=allow protocol=TCP localport={port} profile=private,domain")
    ps = f"Start-Process cmd -Verb RunAs -WindowStyle Hidden -ArgumentList '/c netsh {args}'"
    subprocess.Popen(["powershell", "-NoProfile", "-Command", ps], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # noqa: S603, S607


# ---- API quản trị (giao diện trên máy này) ------------------------------------------------------
def _status() -> dict[str, Any]:
    cfg = load()
    t = cfg["tunnel"]
    port = int(state.get("port") or cfg["port"]) if running() else int(cfg["port"])
    return {
        "enabled": cfg["enabled"], "running": running(), "error": state["error"], "port": int(cfg["port"]), "lan": cfg["lan"],
        "max_parallel": cfg["max_parallel"], "user_model": cfg["user_model"], "lan_ips": lan_ips(), "local_url": f"http://127.0.0.1:{port}",
        "firewall": firewall_has_rule(port) if cfg["lan"] else None,
        "tunnel": {"mode": t["mode"], "auto": t["auto"], "has_token": bool(t["token"]), "public_url": t["public_url"],
                   "running": tunnel_running(), "status": state["tunnel_status"],
                   "url": state["tunnel_url"], "error": state["tunnel_error"], "installed": CLOUDFLARED.is_file()},
        "keys": [_public_key(k) for k in cfg["keys"]], "log": recent(40), "busy": _busy(), "webchat": True,
    }


@router.get("")
async def get_status() -> dict[str, Any]:
    return await asyncio.to_thread(_status)


@router.put("")
async def put_config(body: dict[str, Any]) -> dict[str, Any]:
    with _lock:
        cfg, restart = _apply(load(), body)
        save(cfg)
    try:
        if not cfg["enabled"]:
            await asyncio.to_thread(shutdown)
        elif restart or not running():
            was_tunnel = tunnel_running()
            await asyncio.to_thread(stop)
            await asyncio.to_thread(start)
            if was_tunnel:
                await asyncio.to_thread(tunnel_stop)
                threading.Thread(target=lambda: _safe(tunnel_start), daemon=True).start()
    except RuntimeError as e:
        raise HTTPException(400, str(e)) from e
    return await asyncio.to_thread(_status)


def _apply(cfg: dict[str, Any], body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    restart = False
    if "port" in body:
        port = int(body["port"])
        if not 1024 <= port <= 65535:
            raise HTTPException(400, "Cổng phải từ 1024 đến 65535")
        restart |= port != cfg["port"]
        cfg["port"] = port
    if "lan" in body:
        restart |= bool(body["lan"]) != cfg["lan"]
        cfg["lan"] = bool(body["lan"])
    if "max_parallel" in body:
        cfg["max_parallel"] = max(1, min(8, int(body["max_parallel"])))
        state["sem"] = None
    if "user_model" in body:
        cfg["user_model"] = str(body["user_model"] or "").strip()[:200]
    t = cfg["tunnel"]
    if body.get("tunnel_mode") in ("quick", "token"):
        t["mode"] = body["tunnel_mode"]
    if "tunnel_auto" in body:
        t["auto"] = bool(body["tunnel_auto"])
    if body.get("tunnel_token"):
        tok = str(body["tunnel_token"]).strip()
        m = re.search(r"--token\s+(\S+)", tok) or re.search(r"(eyJ[\w-]{20,}={0,2})", tok)   # dán cả lệnh cũng được
        t["token"] = m.group(1) if m else tok
    if "public_url" in body:
        u = str(body["public_url"]).strip().rstrip("/")
        if u and not re.match(r"https?://", u):
            u = "https://" + u
        t["public_url"] = u
    if "enabled" in body:
        cfg["enabled"] = bool(body["enabled"])
    return cfg, restart


@router.post("/keys")
async def create_key(body: dict[str, Any]) -> dict[str, Any]:
    name = str(body.get("name") or "").strip()[:60]
    if not name:
        raise HTTPException(400, "Hãy đặt tên cho khóa (vd. tên máy con hoặc tên người dùng)")
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    with _lock:
        cfg = load()
        item = {"id": secrets.token_hex(4), "name": name, "prefix": key[:10] + "…", "hash": _hash(key), "cloud": bool(body.get("cloud")),
                "upload": bool(body.get("upload")), "created": time.time(), "last_used": None, "uses": 0, "last_ip": ""}
        if body.get("kind") == "chat":
            item |= {"kind": "chat", "chat": webchat.clean(body.get("chat")), "cloud": False, "upload": False}
        cfg["keys"].append(item)
        save(cfg)
    return {"key": key, "item": _public_key(item)}


@router.patch("/keys/{kid}")
async def update_key(kid: str, body: dict[str, Any]) -> dict[str, Any]:
    with _lock:
        cfg = load()
        k = next((x for x in cfg["keys"] if x["id"] == kid), None)
        if not k:
            raise HTTPException(404, "Không có khóa này")
        for perm in ("cloud", "upload"):
            if perm in body:
                k[perm] = bool(body[perm])
        if k.get("kind") == "chat" and "chat" in body:
            k["chat"] = webchat.clean(body["chat"], k["chat"])
        if body.get("name"):
            k["name"] = str(body["name"]).strip()[:60]
        save(cfg)
    return _public_key(k)


@router.delete("/keys/{kid}")
async def delete_key(kid: str) -> dict[str, Any]:
    with _lock:
        cfg = load()
        cfg["keys"] = [x for x in cfg["keys"] if x["id"] != kid]
        save(cfg)
    return {"ok": True}


@router.post("/tunnel/start")
async def start_tunnel() -> dict[str, Any]:
    cfg = load()
    if not cfg["enabled"]:
        cfg["enabled"] = True
        save(cfg)
    if cfg["tunnel"]["mode"] == "token" and not cfg["tunnel"]["token"]:
        raise HTTPException(400, "Hãy dán token của Cloudflare Tunnel trước.")
    state.update(tunnel_status="starting", tunnel_error="")
    threading.Thread(target=lambda: _safe(tunnel_start), daemon=True).start()
    return await asyncio.to_thread(_status)


@router.post("/tunnel/stop")
async def stop_tunnel() -> dict[str, Any]:
    await asyncio.to_thread(tunnel_stop)
    return await asyncio.to_thread(_status)


@router.post("/firewall")
async def open_firewall() -> dict[str, Any]:
    cfg = load()
    await asyncio.to_thread(firewall_open, int(cfg["port"]))
    return {"ok": True}


from . import webchat  # noqa: E402  - chat tích hợp cho web khác
from . import remote  # noqa: E402,F401  - các tính năng cho máy con và web app điện thoại (đăng ký đường /v1/... còn lại)
