"""Trang Giới thiệu: tác giả, bản quyền, link cài đặt (GitHub) và các link phần mềm khác (vd. thư mục Google Drive).

Tên tác giả và giấy phép cố định trong mã nguồn / file LICENSE, không sửa được từ giao diện. Riêng các link thì chọn được:
- Tự động: link cài đặt là kho GitHub của chính bản này; danh sách phần mềm khác lấy từ aibench/about.json trên GitHub của tác giả
  (sửa một file đó là mọi máy đã cài nhận link mới, chậm nhất vài giờ). Mất mạng thì dùng link lấy được lần gần nhất.
- Bằng tay: chủ máy chủ dán link cài đặt khác, tự đặt tên và link cho từng mục phần mềm khác, lưu ở about_config.json trên máy này.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, HTTPException

from . import __version__
from .core import ROOT

AUTHOR = "Tech by Lân"
YEAR = "2026"
REPO = "vietlanvietlan2000-crypto/AI-benchmark-ARM"
SOURCE = "https://raw.githubusercontent.com/vietlanvietlan2000-crypto/AI-benchmark/main/aibench/about.json"   # dùng chung cho cả bản x86 và ARM
CONFIG = ROOT / "about_config.json"
BUNDLED = Path(__file__).with_name("about.json")
TTL, RETRY = 6 * 3600, 600   # giây: hạn dùng link đã lấy; chờ bao lâu mới thử lại sau khi lỗi
MODES = ("auto", "manual")
MAX_ITEMS = 30

router = APIRouter(prefix="/api/about")
_state: dict[str, Any] = {"tried": 0.0, "error": "", "busy": False}
_lock = threading.Lock()   # app chính và cổng máy con chạy ở hai luồng (hai event loop) khác nhau


def _read(p: Path) -> dict[str, Any]:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _save(cfg: dict[str, Any]) -> None:
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(CONFIG)


def _part(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    p = cfg.get(name)
    return p if isinstance(p, dict) else {}


def check_url(v: Any) -> str:
    """Link hợp lệ để hiện cho người dùng: chỉ https, có tên miền, không kèm tài khoản trong link. Sai thì ValueError."""
    s = str(v or "").strip()
    try:
        u = urlsplit(s)
        ok = u.scheme == "https" and "." in (u.hostname or "") and "@" not in u.netloc
    except ValueError:
        ok = False
    if not ok or len(s) > 500 or any(c.isspace() or ord(c) < 32 or c in "\"'<>\\" for c in s):
        raise ValueError("Link không hợp lệ. Hãy dán nguyên link bắt đầu bằng https://")
    return s


def _text(v: Any, n: int) -> str:
    return " ".join(str(v or "").split())[:n]


def _items(d: dict[str, Any], strict: bool = False) -> list[dict[str, str]]:
    """Danh sách phần mềm khác [{name, url, note}]. Nhận cả dạng cũ chỉ có một link (url / drive_url).
    strict (người dùng đang lưu): mục sai thì ValueError; còn lại (đọc từ file, từ GitHub) thì bỏ qua mục sai."""
    raw = next((d[k] for k in ("items", "links") if isinstance(d.get(k), list)), None)
    if raw is None:
        url = d.get("url") or d.get("drive_url")
        raw = [{"name": _text(d.get("note") or d.get("drive_note"), 80) or "Thư mục phần mềm", "url": url}] if url else []
    out = []
    for x in raw:
        x = x if isinstance(x, dict) else {}
        name, url = _text(x.get("name"), 80), str(x.get("url") or "").strip()
        if strict and not name and not url:   # dòng để trống trên form
            continue
        try:
            if not name:
                raise ValueError("Hãy đặt tên cho từng link")
            out.append({"name": name, "url": check_url(url), "note": _text(x.get("note"), 200)})
        except ValueError:
            if strict:
                raise
    if strict and len(out) > MAX_ITEMS:
        raise ValueError(f"Tối đa {MAX_ITEMS} link")
    return out[:MAX_ITEMS]


def _due(force: bool) -> bool:
    cfg, now = _read(CONFIG), time.time()
    if _part(cfg, "drive").get("mode") == "manual" and not force:
        return False
    with _lock:
        if _state["busy"] or not force and (now - float(_part(cfg, "fetched").get("t") or 0) < TTL or now - _state["tried"] < RETRY):
            return False
        _state.update(busy=True, tried=now)
    return True


async def refresh(force: bool = False) -> None:
    """Lấy danh sách link phần mềm khác từ GitHub nếu đang để tự động và link đã cũ. Lỗi mạng không làm hỏng trang."""
    if not _due(force):
        return
    try:
        async with httpx.AsyncClient(timeout=5) as c:
            r = await c.get(SOURCE)
        r.raise_for_status()
        d = r.json()
        if not isinstance(d, dict):
            raise ValueError("about.json")
        with _lock:
            _save({**_read(CONFIG), "fetched": {"items": _items(d), "t": time.time()}})
        _state["error"] = ""
    except (httpx.HTTPError, ValueError, OSError) as e:
        _state["error"] = f"HTTP {e.response.status_code}" if isinstance(e, httpx.HTTPStatusError) else type(e).__name__
    finally:
        _state["busy"] = False


def links() -> dict[str, Any]:
    cfg = _read(CONFIG)
    ins, drv, got = _part(cfg, "install"), _part(cfg, "drive"), _part(cfg, "fetched")
    if ins.get("mode") == "manual":
        install = {"mode": "manual", "url": ins.get("url", ""), "command": ""}
    else:
        install = {"mode": "auto", "url": f"https://github.com/{REPO}",
                   "command": f"irm https://raw.githubusercontent.com/{REPO}/main/install.ps1 | iex"}
    drive = {"mode": "manual", "items": _items(drv)} if drv.get("mode") == "manual" else {"mode": "auto", "items": _items(got or _read(BUNDLED))}
    return {"install": install, "drive": drive}


def public() -> dict[str, Any]:
    """Nội dung trang cho mọi người xem (app chính và web app máy con)."""
    try:
        text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    except OSError:
        text = ""
    return {"author": AUTHOR, "year": YEAR, "version": __version__, "license": "MIT", "license_text": text, **links()}


def _admin() -> dict[str, Any]:
    cfg = _read(CONFIG)
    return {**public(), "source": SOURCE, "fetched_at": _part(cfg, "fetched").get("t"), "fetch_error": _state["error"],
            "saved": {"install": {"url": _part(cfg, "install").get("url", "")}, "drive": {"items": _items(_part(cfg, "drive"))}}}


@router.get("")
async def get_about() -> dict[str, Any]:
    await refresh()
    return _admin()


@router.post("/refresh")
async def refresh_now() -> dict[str, Any]:
    await refresh(force=True)
    return _admin()


@router.put("")
async def put_about(body: dict[str, Any]) -> dict[str, Any]:
    new: dict[str, Any] = {}
    for name in ("install", "drive"):
        p = body.get(name)
        if p is None:
            continue
        if not isinstance(p, dict) or p.get("mode") not in MODES:
            raise HTTPException(400, "Cách lấy link không hợp lệ")
        new[name] = {"mode": p["mode"]}
        if p["mode"] == "manual":
            try:
                if name == "install":
                    new[name]["url"] = check_url(p.get("url"))
                else:
                    new[name]["items"] = _items({"items": p.get("items") if isinstance(p.get("items"), list) else []}, strict=True)
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
    with _lock:
        cfg = _read(CONFIG)
        for name, v in new.items():   # về tự động vẫn giữ link đã nhập tay để đổi lại khỏi gõ
            cfg[name] = {**_part(cfg, name), **v}
        _save(cfg)
    await refresh()
    return _admin()
