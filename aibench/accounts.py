"""Tài khoản người dùng của web app: tên đăng nhập, mật khẩu, vai trò, phiên đăng nhập và lịch sử trò chuyện theo tài khoản.

- Chỉ quản lý được trên máy chủ (tab "Tài khoản", đường /api/accounts của app chính). Cổng máy con không có lệnh quản lý nào,
  kể cả khi đăng nhập bằng tài khoản Quản trị.
- Vai trò quyết định quyền, và quyền luôn được kiểm tra ở máy chủ (xem perms):
    admin  Quản trị   đủ mọi tính năng
    staff  Nhân viên  trò chuyện, tài liệu, dịch tin, video; tải tài liệu lên là tùy chọn
    guest  Khách      chỉ trò chuyện; hỏi đáp tài liệu là tùy chọn
  Nhân viên và Khách không chọn được model: luôn dùng model quản trị viên đặt ở tab Tài khoản (gateway.force_model).
- Mật khẩu chỉ lưu mã băm scrypt kèm muối riêng; phiên đăng nhập chỉ lưu mã băm SHA-256. Mật khẩu tạm do máy chủ tạo, người dùng
  phải đổi ở lần đăng nhập đầu. Nhập sai nhiều lần thì bị chặn tạm (theo IP + tài khoản, theo tài khoản, theo IP).
- Khóa tài khoản, đổi vai trò, đặt lại mật khẩu có hiệu lực ngay với các thiết bị đang đăng nhập.
- Dữ liệu nằm trong thư mục accounts/ (không đưa lên GitHub): users.json, sessions.json, chats/<tài khoản>/*.json.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import secrets
import shutil
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from .core import ROOT

DIR = ROOT / "accounts"
USERS, SESSIONS, CHATS = DIR / "users.json", DIR / "sessions.json", DIR / "chats"
ROLES = {"admin": "Quản trị", "staff": "Nhân viên", "guest": "Khách"}
SESSION_PREFIX = "aibs_"
ID_PREFIX = "u_"            # mã tài khoản bắt đầu bằng u_ để không trùng mã khóa API
IDLE, IDLE_SHORT, MAX_AGE = 30 * 86400, 12 * 3600, 180 * 86400   # hết hạn khi không dùng (có / không ghi nhớ), và tối đa
MAX_SESSIONS = 20           # mỗi tài khoản
WINDOW = 600                # nhập sai: đếm và chặn trong 10 phút
LIMITS = {"ipuser": 5, "user": 20, "ip": 30}
PW_MIN, PW_MAX = 8, 128
COMMON = {"12345678", "123456789", "1234567890", "password", "matkhau", "matkhau123", "password1", "password123", "qwerty123",
          "11111111", "88888888", "00000000", "abcd1234", "abc12345", "iloveyou", "admin123", "123123123", "87654321"}
SCRYPT = {"n": 2 ** 15, "r": 8, "p": 1}

router = APIRouter(prefix="/api/accounts")
_lock = threading.RLock()
_hash_slots = threading.BoundedSemaphore(4)   # mỗi lần băm dùng ~32 MB: chặn việc gửi dồn dập làm đầy RAM
_db: dict[str, Any] = {"users": None, "sessions": None}
_fails: dict[tuple[str, ...], list[float]] = {}


class AccountError(Exception):
    def __init__(self, status: int, message: str, code: str):
        super().__init__(message)
        self.status, self.message, self.code = status, message, code


# ---- đọc / ghi ------------------------------------------------------------------------------
def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _read(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except ValueError:   # file hỏng: giữ lại bản hỏng để cứu dữ liệu, không ghi đè mất
        shutil.copyfile(path, path.with_suffix(f".hong-{int(time.time())}"))
        return default


def _users() -> list[dict[str, Any]]:
    if _db["users"] is None:
        _db["users"] = _read(USERS, [])
    return _db["users"]


def _sessions() -> dict[str, dict[str, Any]]:
    if _db["sessions"] is None:
        _db["sessions"] = _read(SESSIONS, {})
    return _db["sessions"]


def _save_users() -> None:
    _write(USERS, _users())


def _save_sessions() -> None:
    _write(SESSIONS, _sessions())


def _find(uid: str) -> dict[str, Any] | None:
    return next((u for u in _users() if u["id"] == uid), None)


# ---- mật khẩu --------------------------------------------------------------------------------
def _norm(pw: str) -> str:
    """Bộ gõ tiếng Việt có thể gửi chữ có dấu theo hai dạng Unicode khác nhau: đưa về một dạng."""
    return unicodedata.normalize("NFKC", pw)


def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    with _hash_slots:
        h = hashlib.scrypt(_norm(pw).encode(), salt=salt, dklen=32, maxmem=128 * 1024 * 1024, **SCRYPT)
    return f"scrypt${SCRYPT['n']}${SCRYPT['r']}${SCRYPT['p']}${salt.hex()}${h.hex()}"


def verify_password(pw: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, want = stored.split("$")
        with _hash_slots:
            h = hashlib.scrypt(_norm(pw).encode(), salt=bytes.fromhex(salt), dklen=32, maxmem=128 * 1024 * 1024,
                               n=int(n), r=int(r), p=int(p))
    except ValueError:
        return False
    return secrets.compare_digest(h, bytes.fromhex(want))


_DUMMY = "scrypt$32768$8$1$" + "00" * 16 + "$" + "00" * 32   # tên không tồn tại vẫn băm để thời gian trả lời như nhau


def temp_password() -> str:
    abc = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"   # bỏ các chữ dễ đọc nhầm (0 O 1 l I i o)
    return "-".join("".join(secrets.choice(abc) for _ in range(4)) for _ in range(3))


def check_password(pw: str, username: str) -> None:
    if len(pw) < PW_MIN:
        raise AccountError(400, f"Mật khẩu phải có ít nhất {PW_MIN} ký tự.", "weak_password")
    if len(pw) > PW_MAX:
        raise AccountError(400, f"Mật khẩu dài quá {PW_MAX} ký tự.", "weak_password")
    low = _norm(pw).lower()
    if low in COMMON or low == username or len(set(low)) < 4:
        raise AccountError(400, "Mật khẩu này quá dễ đoán, hãy chọn mật khẩu khác.", "weak_password")


# ---- quyền ----------------------------------------------------------------------------------
def perms(u: dict[str, Any]) -> dict[str, bool]:
    """docs: hỏi đáp tài liệu · tools: dịch tin và video · upload: tải tài liệu lên · cloud: model cloud (tốn phí)."""
    role = u.get("role")
    if role == "admin":
        return {"docs": True, "tools": True, "upload": True, "cloud": True}
    if role == "staff":
        return {"docs": True, "tools": True, "upload": bool(u.get("upload")), "cloud": False}
    return {"docs": bool(u.get("docs")), "tools": False, "upload": False, "cloud": False}


def as_key(u: dict[str, Any]) -> dict[str, Any]:
    """Tài khoản dưới dạng như một khóa API, để các tính năng cho máy con dùng chung một cách kiểm tra quyền."""
    return {"id": u["id"], "name": u["name"], "account": True, "username": u["username"], "role": u["role"],
            "must_change": bool(u.get("must_change")), "model_locked": u["role"] != "admin", **perms(u)}


# ---- phiên đăng nhập ---------------------------------------------------------------------------
def _sid(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _expired(s: dict[str, Any], now: float) -> bool:
    return now - s["last"] > (IDLE if s.get("remember") else IDLE_SHORT) or now - s["created"] > MAX_AGE


def open_session(uid: str, ip: str, agent: str, remember: bool) -> str:
    token = SESSION_PREFIX + secrets.token_urlsafe(32)
    now = time.time()
    with _lock:
        ss = _sessions()
        for k in [k for k, s in ss.items() if _expired(s, now)]:
            del ss[k]
        old = sorted((k for k, s in ss.items() if s["uid"] == uid), key=lambda k: ss[k]["last"])
        for k in old[:max(0, len(old) - MAX_SESSIONS + 1)]:
            del ss[k]
        ss[_sid(token)] = {"uid": uid, "created": now, "last": now, "ip": ip, "agent": agent[:200], "remember": remember}
        _save_sessions()
    return token


def session_user(token: str, ip: str = "") -> dict[str, Any] | None:
    now = time.time()
    with _lock:
        s = _sessions().get(_sid(token))
        if not s or _expired(s, now):
            return None
        u = _find(s["uid"])
        if not u or not u.get("active", True):
            return None
        if now - s["last"] > 600:   # ghi lại lần dùng cuối, tối đa 10 phút một lần
            s["last"], s["ip"] = now, ip or s["ip"]
            _save_sessions()
        return dict(u)


def close_session(token: str) -> None:
    with _lock:
        if _sessions().pop(_sid(token), None):
            _save_sessions()


def close_all(uid: str, keep: str = "") -> int:
    with _lock:
        ss = _sessions()
        gone = [k for k, s in ss.items() if s["uid"] == uid and (not keep or k != _sid(keep))]
        for k in gone:
            del ss[k]
        if gone:
            _save_sessions()
        return len(gone)


# ---- đăng nhập -------------------------------------------------------------------------------
def _attempt(ip: str, username: str) -> tuple[list[tuple[str, ...]], float]:
    """Ghi trước một lần thử (để gửi dồn dập cùng lúc cũng không vượt giới hạn); đăng nhập đúng thì gỡ ra."""
    now = time.time()
    keys: list[tuple[str, ...]] = [("ipuser", ip, username), ("user", username), ("ip", ip)]
    with _lock:
        if len(_fails) > 5000:
            for k in [k for k, v in _fails.items() if not v or now - v[-1] > WINDOW]:
                del _fails[k]
        for k in keys:
            _fails[k] = [t for t in _fails.get(k, []) if now - t < WINDOW]
        for k in keys:
            if len(_fails[k]) >= LIMITS[k[0]]:
                wait = max(1, int((WINDOW - (now - _fails[k][0])) / 60) + 1)
                raise AccountError(429, f"Nhập sai quá nhiều lần. Hãy thử lại sau khoảng {wait} phút, hoặc nhờ quản trị viên đặt lại mật khẩu.",
                                   "too_many_attempts")
        for k in keys:
            _fails[k].append(now)
    return keys, now


def _succeeded(keys: list[tuple[str, ...]], t: float) -> None:
    with _lock:
        _fails.pop(keys[0], None)
        for k in keys[1:]:
            if t in _fails.get(k, []):
                _fails[k].remove(t)


def _forgive(username: str) -> None:
    """Quản trị viên vừa đặt lại mật khẩu: bỏ chặn để người dùng đăng nhập được ngay."""
    with _lock:
        for k in [k for k in _fails if k[0] in ("user", "ipuser") and k[-1] == username]:
            del _fails[k]


def login(username: str, password: str, ip: str, agent: str, remember: bool) -> tuple[dict[str, Any], str]:
    username = _norm(username).strip().lower()[:64]
    if not username or not password or len(password) > PW_MAX * 4:
        raise AccountError(400, "Hãy nhập tên đăng nhập và mật khẩu.", "missing_credentials")
    keys, t = _attempt(ip, username)
    with _lock:
        u = next((dict(x) for x in _users() if x["username"] == username), None)
    ok = verify_password(password, u["hash"] if u else _DUMMY)
    if not u or not ok:
        raise AccountError(401, "Tên đăng nhập hoặc mật khẩu không đúng.", "wrong_credentials")
    _succeeded(keys, t)
    if not u.get("active", True):
        raise AccountError(403, "Tài khoản này đang bị khóa. Hãy liên hệ quản trị viên.", "account_disabled")
    with _lock:
        cur = _find(u["id"])
        if not cur or cur["hash"] != u["hash"]:   # vừa bị xóa hoặc đặt lại mật khẩu trong lúc đang kiểm tra
            raise AccountError(401, "Tên đăng nhập hoặc mật khẩu không đúng.", "wrong_credentials")
        cur["last_login"], cur["last_ip"] = time.time(), ip
        _save_users()
        return dict(cur), open_session(cur["id"], ip, agent, remember)


def change_password(uid: str, old: str, new: str, ip: str, keep: str) -> None:
    with _lock:
        u = dict(_find(uid) or {})
    if not u:
        raise AccountError(404, "Không có tài khoản này.", "not_found")
    if not u.get("must_change"):   # lần đầu thì vừa đăng nhập bằng mật khẩu tạm rồi, không hỏi lại
        keys, t = _attempt(ip, u["username"])
        if not verify_password(old, u["hash"]):
            raise AccountError(400, "Mật khẩu hiện tại không đúng.", "wrong_password")
        _succeeded(keys, t)
    check_password(new, u["username"])
    if verify_password(new, u["hash"]):
        raise AccountError(400, "Mật khẩu mới phải khác mật khẩu hiện tại.", "same_password")
    h = hash_password(new)
    with _lock:
        cur = _find(uid)
        if not cur or cur["hash"] != u["hash"]:
            raise AccountError(409, "Mật khẩu vừa được thay đổi ở nơi khác. Hãy đăng nhập lại.", "conflict")
        cur.update(hash=h, must_change=False, pw_changed=time.time())
        _save_users()
        close_all(uid, keep)


def touch(uid: str, ip: str) -> None:
    with _lock:
        if u := _find(uid):
            u["last_used"], u["last_ip"], u["uses"] = time.time(), ip, int(u.get("uses") or 0) + 1
            _save_users()


# ---- lịch sử trò chuyện theo tài khoản ------------------------------------------------------------
MAX_CHATS, MAX_CHAT_BYTES, MAX_MSGS = 300, 2 * 1024 * 1024, 600
CHAT_ID = re.compile(r"[a-z0-9]{4,40}")
CHAT_FIELDS = ("role", "content", "sources", "stats", "error")


def _chat_dir(uid: str) -> Path:
    if not re.fullmatch(ID_PREFIX + r"[0-9a-f]{12}", uid):
        raise AccountError(400, "Mã tài khoản không hợp lệ.", "bad_id")
    return CHATS / uid


def _chat_index(uid: str) -> dict[str, Any]:
    return _read(_chat_dir(uid) / "_index.json", {"convs": {}})


def _chat_id(cid: str) -> str:
    if not CHAT_ID.fullmatch(cid):
        raise AccountError(400, "Mã cuộc trò chuyện không hợp lệ.", "bad_id")
    return cid


def chat_list(uid: str) -> list[dict[str, Any]]:
    with _lock:
        ix = _chat_index(uid)
    return sorted(({"id": k, **v} for k, v in ix["convs"].items()), key=lambda c: -c["t"])


def chat_get(uid: str, cid: str) -> dict[str, Any]:
    with _lock:
        meta = _chat_index(uid)["convs"].get(_chat_id(cid))
        d = _read(_chat_dir(uid) / f"{cid}.json", None) if meta else None
    if not meta or d is None:
        raise AccountError(404, "Không có cuộc trò chuyện này.", "chat_not_found")
    return {"id": cid, **meta, "msgs": d["msgs"]}


def chat_put(uid: str, cid: str, body: dict[str, Any]) -> dict[str, Any]:
    """Lưu một cuộc trò chuyện. base: số phiên bản mà thiết bị đang có; khác với máy chủ nghĩa là thiết bị khác đã sửa."""
    msgs = body.get("msgs")
    if not isinstance(msgs, list) or len(msgs) > MAX_MSGS:
        raise AccountError(400, "Cuộc trò chuyện không hợp lệ hoặc quá dài.", "bad_chat")
    clean = []
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant") or not isinstance(m.get("content"), str):
            raise AccountError(400, "Cuộc trò chuyện không hợp lệ.", "bad_chat")
        clean.append({k: m[k] for k in CHAT_FIELDS if m.get(k) is not None})
    title = str(body.get("title") or "").strip()[:120] or "Cuộc trò chuyện"
    now = int(time.time() * 1000)
    with _lock:
        ix = _chat_index(uid)
        cur = ix["convs"].get(_chat_id(cid))
        if cur and body.get("base") != cur["rev"]:
            raise AccountError(409, "Cuộc trò chuyện này vừa được sửa trên thiết bị khác.", "chat_conflict")
        meta = {"title": title, "t": now, "rev": max(now, (cur or {}).get("rev", 0) + 1), "n": len(clean)}
        ix["convs"][cid] = meta
        for old in sorted(ix["convs"], key=lambda k: ix["convs"][k]["t"])[:max(0, len(ix["convs"]) - MAX_CHATS)]:
            del ix["convs"][old]
            (_chat_dir(uid) / f"{old}.json").unlink(missing_ok=True)
        _write(_chat_dir(uid) / f"{cid}.json", {"msgs": clean})
        _write(_chat_dir(uid) / "_index.json", ix)
    return {"id": cid, **meta}


def chat_delete(uid: str, cid: str | None) -> None:
    """cid None: xóa toàn bộ lịch sử của tài khoản."""
    with _lock:
        if cid is None:
            shutil.rmtree(_chat_dir(uid), ignore_errors=True)
            return
        ix = _chat_index(uid)
        if ix["convs"].pop(_chat_id(cid), None):
            _write(_chat_dir(uid) / "_index.json", ix)
        (_chat_dir(uid) / f"{cid}.json").unlink(missing_ok=True)


# ---- quản lý (chỉ trên máy chủ) -------------------------------------------------------------------
def _public(u: dict[str, Any]) -> dict[str, Any]:
    now = time.time()
    n = sum(1 for s in _sessions().values() if s["uid"] == u["id"] and not _expired(s, now))
    out = {k: u.get(k) for k in ("id", "username", "name", "role", "created", "last_login", "last_used", "last_ip", "uses")}
    return {**out, "active": u.get("active", True), "must_change": bool(u.get("must_change")), "devices": n,
            "cloud": bool(u.get("cloud")), "upload": bool(u.get("upload")), "docs": bool(u.get("docs")), "perms": perms(u)}


def _list() -> dict[str, Any]:
    with _lock:
        return {"users": [_public(u) for u in _users()]}


def _need(uid: str) -> dict[str, Any]:
    u = _find(uid)
    if not u:
        raise HTTPException(404, "Không có tài khoản này")
    return u


@router.get("")
async def list_accounts() -> dict[str, Any]:
    return await asyncio.to_thread(_list)


@router.post("")
async def create_account(body: dict[str, Any]) -> dict[str, Any]:
    username = _norm(str(body.get("username") or "")).strip().lower()
    name = str(body.get("name") or "").strip()[:60] or username
    role = str(body.get("role") or "staff")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,31}", username):
        raise HTTPException(400, "Tên đăng nhập gồm 3–32 ký tự: chữ không dấu, số, dấu chấm, gạch ngang, gạch dưới")
    if role not in ROLES:
        raise HTTPException(400, "Vai trò không hợp lệ")
    pw = temp_password()
    h = await asyncio.to_thread(hash_password, pw)
    with _lock:
        if any(u["username"] == username for u in _users()):
            raise HTTPException(409, "Tên đăng nhập này đã có")
        u = {"id": ID_PREFIX + secrets.token_hex(6), "username": username, "name": name, "role": role, "hash": h, "must_change": True,
             "active": True, "cloud": bool(body.get("cloud")), "upload": bool(body.get("upload")), "docs": bool(body.get("docs")),
             "created": time.time(), "last_login": None, "last_used": None, "last_ip": "", "uses": 0}
        _users().append(u)
        _save_users()
        return {"password": pw, "user": _public(u)}


@router.patch("/{uid}")
async def update_account(uid: str, body: dict[str, Any]) -> dict[str, Any]:
    with _lock:
        u = _need(uid)
        if "role" in body:
            if body["role"] not in ROLES:
                raise HTTPException(400, "Vai trò không hợp lệ")
            u["role"] = body["role"]
        if str(body.get("name") or "").strip():
            u["name"] = str(body["name"]).strip()[:60]
        for p in ("cloud", "upload", "docs", "active"):
            if p in body:
                u[p] = bool(body[p])
        _save_users()
        if not u.get("active", True):
            close_all(uid)
        return _public(u)


@router.post("/{uid}/password")
async def reset_password(uid: str) -> dict[str, Any]:
    pw = temp_password()
    h = await asyncio.to_thread(hash_password, pw)
    with _lock:
        u = _need(uid)
        u.update(hash=h, must_change=True)
        _save_users()
        close_all(uid)
        _forgive(u["username"])
        return {"password": pw, "user": _public(u)}


@router.post("/{uid}/logout")
async def logout_everywhere(uid: str) -> dict[str, Any]:
    _need(uid)
    return {"ok": True, "closed": await asyncio.to_thread(close_all, uid)}


@router.delete("/{uid}")
async def delete_account(uid: str) -> dict[str, Any]:
    """Xóa hẳn tài khoản, lịch sử trò chuyện và quyền sở hữu bài dịch / video của tài khoản đó."""
    from . import remote
    with _lock:
        u = _need(uid)
        _users().remove(u)
        _save_users()
        close_all(uid)
        shutil.rmtree(_chat_dir(uid), ignore_errors=True)
    await asyncio.to_thread(remote.disown_all, uid)
    return {"ok": True}
