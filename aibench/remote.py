"""Máy chủ cho máy con, giai đoạn 2: máy con và web app điện thoại dùng các tính năng của AI Bench.

- Tra tài liệu (kho tài liệu dùng chung, chỉ lưu trên ổ cứng máy chủ), dịch tin từ link, video (chép lời, dịch, tải clip).
  Các đường /v1/docs, /v1/news, /v1/video... chuyển tới API sẵn có của app chính (cổng 8770, chỉ mở trên máy này) theo
  một danh sách cho phép: máy con không xóa được gì, không mở file trên máy chủ, không xem cookie hay khóa cloud.
- Việc dài (dịch bài, chép lời, dịch bản chép lời, tải clip) chạy thành "job" trên máy chủ: điện thoại tắt màn hình
  hay mất sóng thì việc vẫn chạy tiếp, mở lại app là xem tiếp được (GET /v1/jobs/{id}?since=n).
- Tải tài liệu lên kho dùng chung: chỉ khóa được chủ máy chủ cấp quyền "upload". File lưu vào Tai_lieu/Tu may con/
  rồi tự lập chỉ mục bằng đúng model embedding / OCR của lần lập chỉ mục gần nhất.
- Web app (PWA, dùng trên điện thoại và máy tính) ở ngay địa chỉ gốc của cổng máy con: đăng nhập bằng tài khoản (tên, mật khẩu,
  vai trò: accounts.py) hoặc bằng khóa API; phiên / khóa giữ trong cookie HttpOnly. Có tài khoản thì lịch sử trò chuyện lưu
  trên máy chủ theo tài khoản (/v1/chats), đổi thiết bị vẫn còn.
- Bài dịch tin và video là của riêng từng người: máy chủ ghi khóa nào đã lấy bài / video nào (gateway_owners.json), mỗi khóa
  chỉ xem, chạy việc và tải file của mình; danh sách hiện trên web app lưu ngay trên máy người dùng. Kho tài liệu thì dùng chung.
"""
from __future__ import annotations

import asyncio
import json
import re
import secrets
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse

from . import about, accounts, llmcloud, rag
from . import runtime as rt
from .core import ROOT
from .gateway import BRAND, COOKIE, ApiError, _auth, _client_ip, _lock, _log, _same_origin, _touch, api, force_model, load

MAIN = "http://127.0.0.1:8770"   # __main__ đặt lại theo cổng thật của app chính
WEB = Path(__file__).parent / "web"
UPLOAD_DIR = "Tu may con"
MAX_UPLOAD = 100 * 1024 * 1024
ID = r"[^/]+"

# (phương thức, đường công khai sau /v1/, đường của app chính, cờ)
# cờ: docs / tools = cần quyền tài liệu / quyền dịch tin và video; model = kiểm tra quyền model cloud; job = chạy nền thành job; asr = chép lời bằng dịch vụ cloud cần quyền cloud
ROUTES: list[tuple[str, str, str, set[str]]] = [
    ("GET", r"docs", "/api/chat/state", {"docs"}),
    ("POST", r"docs/ask", "/api/chat/ask", {"model"}),
    ("GET", r"docs/doc", "/api/chat/doc", {"docs"}),
    ("GET", r"docs/page", "/api/chat/page", {"docs"}),
    ("POST", r"docs/marks", "/api/chat/marks", {"docs"}),
    ("GET", r"news", "/api/translate", set()),
    ("POST", r"news", "/api/translate/fetch", set()),
    ("GET", rf"news/(?P<id>{ID})", "/api/translate/{id}", set()),
    ("GET", rf"news/(?P<id>{ID})/img/(?P<n>{ID})", "/api/translate/{id}/img/{n}", set()),
    ("GET", rf"news/(?P<id>{ID})/export", "/api/translate/{id}/export", set()),
    ("POST", rf"news/(?P<id>{ID})/run", "/api/translate/{id}/run", {"model", "job"}),
    ("GET", r"video", "/api/video", set()),
    ("GET", r"video/options", "/api/video/options", set()),
    ("POST", r"video", "/api/video/info", set()),
    ("GET", rf"video/(?P<id>{ID})", "/api/video/{id}", set()),
    ("GET", rf"video/(?P<id>{ID})/thumb", "/api/video/{id}/thumb", set()),
    ("GET", rf"video/(?P<id>{ID})/file/(?P<n>{ID})", "/api/video/{id}/file/{n}", set()),
    ("POST", rf"video/(?P<id>{ID})/transcript", "/api/video/{id}/transcript", {"job", "asr"}),
    ("POST", rf"video/(?P<id>{ID})/translate", "/api/video/{id}/translate", {"model", "job"}),
    ("POST", rf"video/(?P<id>{ID})/download", "/api/video/{id}/download", {"job"}),
]
_ROUTES = [(m, re.compile(p), t, f) for m, p, t, f in ROUTES]
OWNERS = ROOT / "gateway_owners.json"   # {"news": {mã bài: [mã khóa]}, "video": {...}}


def _owners() -> dict[str, dict[str, list[str]]]:
    try:
        d = json.loads(OWNERS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    d.setdefault("news", {})
    d.setdefault("video", {})
    return d


def _own(kind: str, item: str, key_id: str) -> None:
    with _lock:
        d = _owners()
        ids = d[kind].setdefault(item, [])
        if key_id not in ids:
            ids.append(key_id)
            tmp = OWNERS.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            tmp.replace(OWNERS)


def disown_all(key_id: str) -> None:
    """Tài khoản đã bị xóa: bỏ quyền sở hữu các bài dịch / video (file vẫn còn trên máy chủ, chủ máy chủ xóa trong app)."""
    with _lock:
        d = _owners()
        for kind in d:
            d[kind] = {item: left for item, ids in d[kind].items() if (left := [x for x in ids if x != key_id])}
        tmp = OWNERS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        tmp.replace(OWNERS)


def _owns(kind: str, item: str, key_id: str) -> bool:
    return key_id in _owners()[kind].get(item, [])


PASS_HEADERS = ("content-type", "content-disposition", "cache-control", "content-length", "last-modified", "etag")


def _detail(raw: bytes) -> str:
    """Thông báo lỗi của app chính ({"detail": ...}) thành một câu."""
    try:
        d = json.loads(raw).get("detail")
    except (ValueError, AttributeError):
        return raw.decode("utf-8", "replace")[:300]
    if isinstance(d, dict):
        return str(d.get("message") or d)
    return str(d)


def _err(status: int, raw: bytes) -> ApiError:
    codes = {409: ("server_busy", "Máy chủ đang bận: "), 404: ("not_found", ""), 400: ("bad_request", ""), 422: ("blocked", "")}
    code, pre = codes.get(status, ("upstream_error", ""))
    return ApiError(503 if status == 409 else status, pre + _detail(raw), code, "server_error" if status >= 500 or status == 409 else
                    "invalid_request_error")


def _perm(k: dict[str, Any], flags: set[str], body: dict[str, Any]) -> None:
    """Kiểm tra quyền; với Nhân viên / Khách thì đặt luôn model quản trị viên đã chọn vào body."""
    if "docs" in flags and not k.get("docs"):
        raise ApiError(403, "Tài khoản của bạn không được xem kho tài liệu.", "docs_not_allowed", "permission_error")
    if "tools" in flags and not k.get("tools"):
        raise ApiError(403, "Tài khoản của bạn không được dùng Dịch tin và Video.", "tools_not_allowed", "permission_error")
    if "model" in flags and not force_model(k, body) and llmcloud.is_cloud(str(body.get("model") or "")) and not k.get("cloud"):
        raise ApiError(403, "Bạn chưa được cấp quyền dùng model cloud.", "cloud_not_allowed", "permission_error")
    if "asr" in flags and body.get("engine") == "cloud" and not k.get("cloud"):
        raise ApiError(403, "Bạn chưa được cấp quyền dùng dịch vụ chép lời trên cloud.", "cloud_not_allowed", "permission_error")


async def _forward(req: Request, k: dict[str, Any], method: str, path: str, body: dict[str, Any] | None, t0: float,
                   own: str = "", mine: str = "") -> Response:
    """Chuyển tới app chính và trả nguyên kết quả (JSON, ảnh, file video, hoặc NDJSON từng dòng).
    own: ghi khóa này là chủ của bài / video vừa tạo; mine: chỉ trả các bài / video của khóa này trong danh sách."""
    url = MAIN + path + (f"?{req.url.query}" if req.url.query else "")
    http = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10))
    ip = _client_ip(req)
    try:
        up = await http.send(http.build_request(method, url, json=body if method == "POST" else None,
                                                headers={"range": req.headers["range"]} if "range" in req.headers else None),
                             stream=True)
    except httpx.HTTPError as e:
        await http.aclose()
        raise ApiError(502, f"Không gọi được tính năng trên máy chủ: {e}", "upstream_unavailable", "server_error") from e
    if up.status_code >= 400 and up.status_code != 416:
        raw = await up.aread()
        await up.aclose()
        await http.aclose()
        _log({"key": k["name"], "key_id": k["id"], "ip": ip, "path": req.url.path, "status": up.status_code,
              "ms": int((time.perf_counter() - t0) * 1000)})
        raise _err(up.status_code, raw)
    if path == "/api/chat/state":   # không cho máy con biết đường dẫn thư mục trên máy chủ
        raw = await up.aread()
        await up.aclose()
        await http.aclose()
        st = json.loads(raw)
        st.pop("docs_dir", None)
        st["can_upload"] = bool(k.get("upload"))
        st["upload_dir"] = UPLOAD_DIR
        return JSONResponse(st)
    if own or mine:
        raw = await up.aread()
        await up.aclose()
        await http.aclose()
        data = json.loads(raw)
        if own and isinstance(data, dict) and data.get("id"):
            await asyncio.to_thread(_own, own, str(data["id"]), k["id"])
        if mine and isinstance(data, list):
            d = (await asyncio.to_thread(_owners))[mine]
            data = [x for x in data if k["id"] in d.get(str(x.get("id")), [])]
        _log({"key": k["name"], "key_id": k["id"], "ip": ip, "path": req.url.path, "status": up.status_code,
              "ms": int((time.perf_counter() - t0) * 1000)})
        return JSONResponse(data, status_code=up.status_code)

    async def relay():
        try:
            async for chunk in up.aiter_raw():
                yield chunk
        finally:
            await up.aclose()
            await http.aclose()
            _log({"key": k["name"], "key_id": k["id"], "ip": ip, "path": req.url.path, "status": up.status_code,
                  "ms": int((time.perf_counter() - t0) * 1000)})
    headers = {h: up.headers[h] for h in PASS_HEADERS if h in up.headers}
    if "accept-ranges" in up.headers:
        headers["accept-ranges"] = up.headers["accept-ranges"]
    if "content-range" in up.headers:
        headers["content-range"] = up.headers["content-range"]
    headers.setdefault("cache-control", "no-store")
    headers["X-Accel-Buffering"] = "no"
    return StreamingResponse(relay(), status_code=up.status_code, headers=headers)


# ---- job: việc dài chạy nền trên máy chủ -------------------------------------------------------
JOBS: dict[str, dict[str, Any]] = {}
TASKS: dict[str, asyncio.Task[None]] = {}
MAX_JOBS = 60


def _job_public(j: dict[str, Any], since: int | None = None) -> dict[str, Any]:
    out = {x: j[x] for x in ("id", "kind", "target", "status", "created", "ended", "error")}
    out["n"] = len(j["events"])
    if since is not None:
        out["events"] = j["events"][max(0, since):]
    return out


async def _run_job(j: dict[str, Any], path: str, body: dict[str, Any]) -> None:
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10)) as http:
            async with http.stream("POST", MAIN + path, json=body) as r:
                if r.status_code >= 400:
                    raise RuntimeError(_detail(await r.aread()))
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    j["events"].append(ev)
                    if len(j["events"]) > 20000:   # bản chép lời rất dài: bỏ bớt sự kiện cũ, giữ mốc đếm
                        del j["events"][:5000]
                    if ev.get("type") == "error":
                        j["status"], j["error"] = "error", str(ev.get("text") or "Lỗi")
                    elif ev.get("type") == "done" and j["status"] == "running":
                        j["status"] = "done"
        if j["status"] == "running":
            j["status"] = "done"
    except asyncio.CancelledError:
        j["status"] = "cancelled"
        raise
    except Exception as e:  # noqa: BLE001
        j["status"], j["error"] = "error", str(e) or type(e).__name__
        j["events"].append({"type": "error", "text": j["error"]})
    finally:
        j["ended"] = time.time()
        TASKS.pop(j["id"], None)


def _start_job(k: dict[str, Any], kind: str, target: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
    for j in JOBS.values():   # đang có job y hệt (cùng việc, cùng video/bài) thì trả job đó, không chạy chồng
        if j["path"] == path and j["status"] == "running":
            return _job_public(j)
    if len(JOBS) >= MAX_JOBS:
        for jid in [x["id"] for x in sorted(JOBS.values(), key=lambda x: x["created"]) if x["status"] != "running"][:10]:
            JOBS.pop(jid, None)
    j = {"id": secrets.token_hex(6), "kind": kind, "target": target, "path": path, "key_id": k["id"], "status": "running",
         "created": time.time(), "ended": None, "error": "", "events": []}
    JOBS[j["id"]] = j
    TASKS[j["id"]] = asyncio.get_running_loop().create_task(_run_job(j, path, body))
    return _job_public(j)


def _job_visible(j: dict[str, Any], k: dict[str, Any]) -> bool:
    return j["key_id"] == k["id"] or _owns(j["kind"].split("_")[0], j["target"], k["id"])


@api.get("/v1/jobs")
async def list_jobs(req: Request) -> dict[str, Any]:
    k = _auth(req)
    return {"data": [_job_public(j) for j in sorted(JOBS.values(), key=lambda x: -x["created"]) if _job_visible(j, k)][:30]}


@api.get("/v1/jobs/{jid}")
async def get_job(jid: str, req: Request, since: int = 0) -> dict[str, Any]:
    k = _auth(req)
    j = JOBS.get(jid)
    if not j or not _job_visible(j, k):
        raise ApiError(404, "Không có việc này (máy chủ có thể đã khởi động lại).", "job_not_found")
    return _job_public(j, since)


@api.delete("/v1/jobs/{jid}")
async def cancel_job(jid: str, req: Request) -> dict[str, Any]:
    k = _auth(req)
    j, t = JOBS.get(jid), TASKS.get(jid)
    if j and _job_visible(j, k) and t and not t.done():
        t.cancel()
    return {"ok": True}


# ---- tải tài liệu lên kho dùng chung --------------------------------------------------------
def _safe_name(name: str) -> str:
    name = Path(name.replace("\\", "/")).name
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return name[:150] or "tai-lieu"


async def _main_json(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    async with httpx.AsyncClient(timeout=30) as http:
        r = await http.request(method, MAIN + path, json=body)
    if r.status_code >= 400:
        raise _err(r.status_code, r.content)
    return r.json()


async def _index_later(rel: str) -> None:
    """Lập chỉ mục riêng tài liệu vừa tải lên; đang có lập chỉ mục / benchmark khác thì chờ tới lượt (tối đa 1 giờ)."""
    prefs = await asyncio.to_thread(_prefs)
    for _ in range(720):
        try:
            st = await _main_json("GET", "/api/chat/state")
            if not st["indexing"]["running"]:
                await _main_json("POST", "/api/chat/index", {"embed_model": prefs.get("embed_model") or st.get("embed_model"),
                                                             "ocr_model": prefs.get("ocr_model") or "", "path": rel})
                return
        except ApiError as e:
            if e.code != "server_busy":
                return
        except (httpx.HTTPError, ValueError, KeyError):
            pass
        await asyncio.sleep(5)


def _prefs() -> dict[str, str]:
    from . import chat
    return chat.index_prefs()


@api.post("/v1/docs/upload")
async def upload(req: Request, name: str) -> dict[str, Any]:
    """Thân yêu cầu là nội dung file (không phải form), tên file ở ?name=..."""
    t0 = time.perf_counter()
    k = _auth(req)
    if not k.get("upload"):
        raise ApiError(403, "Bạn chưa được cấp quyền tải tài liệu lên. Hãy liên hệ quản trị viên.",
                       "upload_not_allowed", "permission_error")
    fname = _safe_name(name)
    if Path(fname).suffix.lower() not in rag.EXTS:
        raise ApiError(400, "Chưa hỗ trợ loại file này. Dùng: " + ", ".join(sorted(rag.EXTS)), "unsupported_file")
    prefs = await asyncio.to_thread(_prefs)
    st = await _main_json("GET", "/api/chat/state")
    if not (prefs.get("embed_model") or st.get("embed_model")):
        raise ApiError(409, "Máy chủ chưa lập chỉ mục tài liệu lần nào. Chủ máy chủ cần bấm \"Cập nhật chỉ mục\" trong Chatbot trước.",
                       "index_not_ready")
    folder = rag.DOCS / UPLOAD_DIR
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / fname
    n = 1
    while dest.exists():
        n += 1
        dest = folder / f"{Path(fname).stem} ({n}){Path(fname).suffix}"
    part = dest.with_name(dest.name + ".part")
    size = 0
    try:
        with part.open("wb") as f:
            async for chunk in req.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise ApiError(413, f"File lớn quá (tối đa {MAX_UPLOAD // 1024 // 1024} MB).", "file_too_large")
                f.write(chunk)
        if size == 0:
            raise ApiError(400, "File rỗng.", "empty_file")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    rel = rag.rel(dest)
    asyncio.get_running_loop().create_task(_index_later(rel))
    _touch(k["id"], _client_ip(req))
    _log({"key": k["name"], "key_id": k["id"], "ip": _client_ip(req), "path": "/v1/docs/upload", "model": rel, "status": 200,
          "ms": int((time.perf_counter() - t0) * 1000)})
    return {"ok": True, "path": rel, "size": size,
            "busy": bool(st["indexing"]["running"]),
            "message": "Đã lưu lên máy chủ, đang lập chỉ mục." if not st["indexing"]["running"]
            else "Đã lưu lên máy chủ. Máy chủ đang lập chỉ mục tài liệu khác, tài liệu này sẽ được lập chỉ mục ngay sau đó."}


# ---- thông tin cho app máy con ----------------------------------------------------------------
@api.get("/v1/me")
async def me(req: Request) -> dict[str, Any]:
    k = _auth(req, allow_change=True)
    feats = ["chat"] + (["docs"] if k["docs"] else []) + (["news", "video"] if k["tools"] else [])
    return {"id": k["id"], "name": k["name"], "cloud": bool(k.get("cloud")), "upload": bool(k.get("upload")), "server": BRAND,
            "runtime": rt.name(), "features": feats, "account": bool(k.get("account")), "username": k.get("username", ""),
            "role": k.get("role", ""), "role_name": accounts.ROLES.get(k.get("role", ""), ""), "must_change": bool(k.get("must_change")),
            "about": True, "model_locked": bool(k.get("model_locked")), "model": load()["user_model"] if k.get("model_locked") else ""}


@api.get("/v1/about")
async def about_page(req: Request) -> dict[str, Any]:
    """Trang Giới thiệu của web app: tác giả, bản quyền, link cài đặt và link phần mềm khác."""
    _auth(req)
    await about.refresh()
    return {"server": BRAND, **about.public()}


def _plain_http(req: Request) -> bool:
    """Đang vào qua Internet (Cloudflare) bằng http:// không mã hóa."""
    return "cf-connecting-ip" in req.headers and req.headers.get("x-forwarded-proto", "https") == "http"


def _is_https(req: Request) -> bool:
    return req.headers.get("x-forwarded-proto") == "https" or req.url.scheme == "https" or "cf-connecting-ip" in req.headers


async def _small_json(req: Request, limit: int = 16 * 1024) -> dict[str, Any]:
    """Đọc thân JSON có giới hạn kích thước (các đường này nhận yêu cầu cả khi chưa đăng nhập)."""
    raw = b""
    async for chunk in req.stream():
        raw += chunk
        if len(raw) > limit:
            raise ApiError(413, "Dữ liệu gửi lên quá lớn.", "too_large")
    try:
        d = json.loads(raw)
    except ValueError:
        d = None
    if not isinstance(d, dict):
        raise ApiError(400, "Nội dung yêu cầu phải là JSON")
    return d


@api.exception_handler(accounts.AccountError)
async def _account_error(_: Request, e: accounts.AccountError) -> JSONResponse:
    return JSONResponse({"error": {"message": e.message, "type": "invalid_request_error", "code": e.code}}, status_code=e.status)


def _account(req: Request, allow_change: bool = False) -> dict[str, Any]:
    k = _auth(req, allow_change=allow_change)
    if not k.get("account"):
        raise ApiError(403, "Chức năng này chỉ dành cho người đăng nhập bằng tài khoản.", "account_required", "permission_error")
    return k


@api.post("/v1/login")
async def login(req: Request) -> Response:
    """Web app: đăng nhập bằng tên và mật khẩu, phiên giữ trong cookie HttpOnly."""
    if _plain_http(req):
        raise ApiError(400, "Hãy mở trang bằng địa chỉ https:// rồi đăng nhập lại.", "https_required")
    if not _same_origin(req):
        raise ApiError(403, "Yêu cầu không đến từ web app này.", "bad_origin", "permission_error")
    b, ip = await _small_json(req), _client_ip(req)
    remember = bool(b.get("remember", True))
    try:
        u, token = await asyncio.to_thread(accounts.login, str(b.get("username") or ""), str(b.get("password") or ""), ip,
                                           req.headers.get("user-agent", ""), remember)
    except accounts.AccountError as e:
        _log({"ip": ip, "path": "/v1/login", "status": e.status})
        raise
    _log({"key": u["name"], "key_id": u["id"], "ip": ip, "path": "/v1/login", "status": 200})
    old = req.cookies.get(COOKIE, "")
    if old.startswith(accounts.SESSION_PREFIX):   # đổi tài khoản trên cùng trình duyệt: đóng phiên cũ
        await asyncio.to_thread(accounts.close_session, old)
    r = JSONResponse({"ok": True, "name": u["name"], "must_change": bool(u.get("must_change"))})
    r.set_cookie(COOKIE, token, max_age=accounts.MAX_AGE if remember else None, httponly=True, samesite="strict",
                 secure=_is_https(req), path="/")
    return r


@api.post("/v1/password")
async def password(req: Request) -> dict[str, Any]:
    """Tự đổi mật khẩu. Các thiết bị khác của tài khoản bị đăng xuất."""
    k = _account(req, allow_change=True)
    b = await _small_json(req)
    await asyncio.to_thread(accounts.change_password, k["id"], str(b.get("old") or ""), str(b.get("new") or ""), _client_ip(req),
                            req.cookies.get(COOKIE, ""))
    return {"ok": True}


# ---- lịch sử trò chuyện theo tài khoản ----------------------------------------------------------
@api.get("/v1/chats")
async def chats(req: Request) -> dict[str, Any]:
    k = _account(req)
    return {"data": await asyncio.to_thread(accounts.chat_list, k["id"])}


@api.get("/v1/chats/{cid}")
async def chat_get(cid: str, req: Request) -> dict[str, Any]:
    k = _account(req)
    return await asyncio.to_thread(accounts.chat_get, k["id"], cid)


@api.put("/v1/chats/{cid}")
async def chat_put(cid: str, req: Request) -> dict[str, Any]:
    k = _account(req)
    return await asyncio.to_thread(accounts.chat_put, k["id"], cid, await _small_json(req, accounts.MAX_CHAT_BYTES))


@api.delete("/v1/chats")
async def chats_clear(req: Request) -> dict[str, Any]:
    k = _account(req)
    await asyncio.to_thread(accounts.chat_delete, k["id"], None)
    return {"ok": True}


@api.delete("/v1/chats/{cid}")
async def chat_delete(cid: str, req: Request) -> dict[str, Any]:
    k = _account(req)
    await asyncio.to_thread(accounts.chat_delete, k["id"], cid)
    return {"ok": True}


@api.post("/v1/session")
async def session(req: Request) -> Response:
    """Web app: kiểm tra khóa rồi giữ khóa trong cookie HttpOnly (trang web không đọc được, trang khác không gửi kèm được)."""
    try:
        key = str((await req.json()).get("key") or "").strip()
    except ValueError:
        key = ""
    fake = Request({**req.scope, "headers": [(b"authorization", f"Bearer {key}".encode())]}, req.receive)
    k = _auth(fake)
    r = JSONResponse({"ok": True, "name": k["name"]})
    r.set_cookie(COOKIE, key, max_age=365 * 86400, httponly=True, samesite="strict", secure=_is_https(req), path="/")
    return r


@api.delete("/v1/session")
async def logout(req: Request) -> Response:
    token = req.cookies.get(COOKIE, "")
    if token.startswith(accounts.SESSION_PREFIX) and _same_origin(req):
        await asyncio.to_thread(accounts.close_session, token)
    r = JSONResponse({"ok": True})
    r.delete_cookie(COOKIE, path="/")
    return r


# ---- các tính năng (danh sách cho phép) ---------------------------------------------------------
@api.api_route("/v1/{rest:path}", methods=["GET", "POST"])
async def feature(rest: str, req: Request) -> Response:
    t0 = time.perf_counter()
    k = _auth(req)
    for method, rx, target, flags in _ROUTES:
        m = rx.fullmatch(rest)
        if method == req.method and m:
            break
    else:
        raise ApiError(404, f"Không có đường /v1/{rest}", "not_found")
    path = target.format(**{x: quote(v, safe="") for x, v in m.groupdict().items()})
    kind = "news" if rest.startswith("news") else "video" if rest.startswith("video") else ""
    item = m.groupdict().get("id")
    if kind and item and not await asyncio.to_thread(_owns, kind, item, k["id"]):   # bài / video của người khác
        raise ApiError(404, "Không có bài này." if kind == "news" else "Không có video này.", "not_found")
    body: dict[str, Any] = {}
    if method == "POST":
        try:
            body = await req.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            raise ApiError(400, "Nội dung yêu cầu phải là JSON")
    _perm(k, flags | ({"tools"} if kind else set()), body)
    if rest == "docs/ask" and not k["docs"]:   # không có quyền tài liệu: vẫn trò chuyện được, nhưng AI không tra kho tài liệu
        body["use_docs"] = False
    _touch(k["id"], _client_ip(req))
    if "job" in flags:
        j = _start_job(k, f"{kind}_{rest.rsplit('/', 1)[-1]}", item, path, body)
        _log({"key": k["name"], "key_id": k["id"], "ip": _client_ip(req), "path": req.url.path, "model": body.get("model"),
              "status": 202, "ms": int((time.perf_counter() - t0) * 1000)})
        return JSONResponse(j, status_code=202)
    own = kind if kind and method == "POST" and rest in ("news", "video") else ""
    mine = kind if kind and method == "GET" and rest in ("news", "video") else ""
    return await _forward(req, k, method, path, body if method == "POST" else None, t0, own=own, mine=mine)


# ---- web app cho điện thoại ----------------------------------------------------------------------
@api.get("/", include_in_schema=False)
async def webapp(req: Request) -> Response:
    if _plain_http(req):   # không để mật khẩu, khóa và nội dung trò chuyện đi qua Internet mà không mã hóa
        return RedirectResponse("https://" + req.headers.get("host", "") + "/", status_code=307)
    return FileResponse(WEB / "mobile.html", headers={"Cache-Control": "no-cache"})


@api.get("/manifest.webmanifest", include_in_schema=False)
async def manifest() -> Response:
    return JSONResponse({
        "name": f"{BRAND}", "short_name": BRAND, "start_url": "/", "scope": "/", "display": "standalone",
        "background_color": "#0f1115", "theme_color": "#0f1115", "lang": "vi",
        "icons": [{"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
                  {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"}],
    }, media_type="application/manifest+json")


SW = """// Service worker tối giản: đủ để cài web app lên màn hình chính. Không lưu đệm dữ liệu (dữ liệu luôn lấy từ máy chủ).
self.addEventListener("install", e => self.skipWaiting());
self.addEventListener("activate", e => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", e => {
  if (e.request.mode !== "navigate") return;
  e.respondWith(fetch(e.request).catch(() => new Response(
    '<meta charset=utf-8><meta name=viewport content="width=device-width"><body style="font-family:sans-serif;background:#0f1115;color:#e6e8ee;padding:30px">' +
    '<h3>Không kết nối được máy chủ</h3><p>Kiểm tra mạng Internet, hoặc máy chủ / đường hầm đang tắt. Thử lại sau.</p></body>',
    {headers: {"Content-Type": "text/html; charset=utf-8"}})));
});
"""


@api.get("/sw.js", include_in_schema=False)
async def service_worker() -> Response:
    return Response(SW, media_type="text/javascript", headers={"Cache-Control": "no-cache"})


@api.get("/icon-{size}.png", include_in_schema=False)
async def icon(size: int) -> Response:
    f = WEB / f"icon-{size}.png"
    if size not in (180, 192, 512) or not f.is_file():
        raise ApiError(404, "Không có biểu tượng này", "not_found")
    return FileResponse(f, headers={"Cache-Control": "max-age=86400"})

