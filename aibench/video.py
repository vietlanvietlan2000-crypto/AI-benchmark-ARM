"""Video: dán link YouTube / Facebook / TikTok / Instagram → chép lời (lấy kịch bản), tải clip về máy, dịch bản chép lời.

- Nhận diện nền tảng từ link; đọc thông tin video bằng yt-dlp.
- Chép lời: video có sẵn phụ đề (phần lớn video YouTube) thì lấy phụ đề, nhanh và không tốn gì; không có thì tải phần âm thanh
  rồi chuyển giọng nói thành chữ bằng Whisper chạy trên máy (faster-whisper, GPU NVIDIA nếu có, không thì CPU)
  hoặc bằng API chép lời trên cloud (OpenAI, Groq… dùng khóa đã nhập ở ☁ Model cloud).
- Tải clip: chọn chất lượng, yt-dlp tải và ghép hình + tiếng bằng ffmpeg (đi kèm gói imageio-ffmpeg).
- Dịch bản chép lời sang ngôn ngữ khác bằng model AI trên máy hoặc cloud (như tab Dịch tin).

Video cần đăng nhập (Instagram, Facebook…): người dùng nạp file cookies.txt xuất từ trình duyệt của mình; file lưu ở
video_cookies/ trên máy. Dữ liệu (video, âm thanh, bản chép lời) lưu ở videos/<mã>/, model Whisper ở whisper_models/.
Các thư mục này không đưa lên GitHub.
"""
from __future__ import annotations

import asyncio
import gc
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from . import llmcloud
from .core import ROOT

router = APIRouter(prefix="/api/video")
DIR = ROOT / "videos"
COOKIES = ROOT / "video_cookies"
WHISPER_DIR = ROOT / "whisper_models"
ID = re.compile(r"[\w-]{1,80}")
PLATFORMS = {"youtube": "YouTube", "tiktok": "TikTok", "facebook": "Facebook", "instagram": "Instagram", "other": "Khác"}
QUALITIES = {"best": 0, "1080": 1080, "720": 720, "480": 480, "audio": -1}
# Model Whisper: tên → dung lượng tải lần đầu (MB, để hiện tiến độ)
WHISPER = {"large-v3-turbo": 1620, "large-v3": 3090, "medium": 1530, "small": 484, "base": 145}
# Dịch vụ cloud có API chép lời (chuẩn OpenAI /audio/transcriptions) và model dùng
CLOUD_ASR = {"openai": "whisper-1", "groq": "whisper-large-v3-turbo", "custom": "whisper-1"}
CLOUD_PART_SEC = 1200   # cắt âm thanh thành từng đoạn 20 phút (mỗi đoạn ~5 MB, dưới giới hạn 25 MB của API)
LANGS = {"vi": "Vietnamese", "en": "English", "zh": "Simplified Chinese", "ja": "Japanese", "ko": "Korean", "fr": "French",
         "de": "German", "es": "Spanish", "pt": "Portuguese", "ru": "Russian", "th": "Thai", "id": "Indonesian",
         "hi": "Hindi", "ar": "Arabic"}


# ---- nền tảng --------------------------------------------------------------------------
def detect(url: str) -> tuple[str, bool]:
    """(nền tảng, là video ngắn?) theo link."""
    u = urlparse(url)
    host = (u.hostname or "").lower()
    path = u.path.lower()
    if host == "youtu.be" or host.endswith(("youtube.com", "youtube-nocookie.com")):
        return "youtube", path.startswith("/shorts/")
    if host.endswith("tiktok.com"):
        return "tiktok", True
    if host in ("fb.watch", "fb.com") or host.endswith(("facebook.com", "fb.com")):
        return "facebook", "/reel" in path
    if host.endswith("instagram.com"):
        return "instagram", bool(re.match(r"/(reels?|p)/", path))
    return "other", False


def ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg") or "ffmpeg"


TOOLS = ROOT / "tools"
_deno_lock = threading.Lock()


def _deno_download() -> str | None:
    """Tải deno chính thức từ GitHub (kiểm tra SHA-256) vào tools/ — dùng khi không có gói pip deno (máy Windows ARM)."""
    import platform as pf
    import zipfile
    exe = TOOLS / "deno.exe"
    with _deno_lock:
        if exe.is_file():
            return str(exe)
        if os.name != "nt":
            return None
        arch = "aarch64" if pf.machine().lower() in ("arm64", "aarch64") else "x86_64"
        url = f"https://github.com/denoland/deno/releases/latest/download/deno-{arch}-pc-windows-msvc.zip"
        try:
            with httpx.Client(timeout=httpx.Timeout(300, connect=20), follow_redirects=True) as http:
                want = re.search(r"\b[0-9A-Fa-f]{64}\b", http.get(url + ".sha256sum").text)
                data = http.get(url).content
            import hashlib
            if not want or hashlib.sha256(data).hexdigest().lower() != want.group(0).lower():
                return None
            TOOLS.mkdir(exist_ok=True)
            tmp = TOOLS / "deno.zip"
            tmp.write_bytes(data)
            with zipfile.ZipFile(tmp) as z:
                z.extract("deno.exe", TOOLS)
            tmp.unlink(missing_ok=True)
            return str(exe)
        except (httpx.HTTPError, OSError, KeyError, zipfile.BadZipFile):
            return None


def _js_runtime(fetch: bool = False) -> dict[str, Any] | None:
    """YouTube cần một bộ chạy JavaScript (deno) để giải mã link video. Bản x86 cài deno kèm app (gói pip);
    máy ARM tải deno bản ARM64 về tools/ ở lần đầu lấy video YouTube."""
    try:
        import deno
        return {"deno": {"path": deno.find_deno_bin()}}
    except Exception:  # noqa: BLE001
        pass
    if (TOOLS / "deno.exe").is_file():
        return {"deno": {"path": str(TOOLS / "deno.exe")}}
    for name in ("deno", "node", "bun"):
        if shutil.which(name):
            return {name: {}}
    if fetch:
        path = _deno_download()
        if path:
            return {"deno": {"path": path}}
    return None


def _cookie_file(platform: str) -> Path:
    return COOKIES / f"{platform}.txt"


class _Log:
    """Gom cảnh báo/lỗi của yt-dlp thay vì in ra cửa sổ dòng lệnh."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def debug(self, msg: str) -> None:
        pass

    def info(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        self.lines.append(msg)

    def error(self, msg: str) -> None:
        self.lines.append(msg)


def _opts(platform: str, **extra: Any) -> dict[str, Any]:
    o: dict[str, Any] = {"quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True, "logger": _Log(),
                         "ffmpeg_location": ffmpeg(), "socket_timeout": 30, "retries": 5, "fragment_retries": 5,
                         "windowsfilenames": True}
    ck = _cookie_file(platform)
    if ck.is_file():
        o["cookiefile"] = str(ck)
    js = _js_runtime(fetch=platform == "youtube")
    if js:
        o["js_runtimes"] = js
    o.update(extra)
    return o


def _ydl_error(e: BaseException, platform: str) -> str:
    msg = re.sub(r"\x1b\[[0-9;]*m", "", str(e)).replace("ERROR: ", "").strip()
    low = msg.lower()
    name = PLATFORMS.get(platform, platform)
    need_login = ("login", "log in", "sign in", "cookies", "private", "authenticat", "rate-limit", "rate limit",
                  "not available without", "registered users", "confirm you", "age-restricted", "inappropriate")
    if any(k in low for k in need_login):
        have = _cookie_file(platform).is_file()
        hint = (f"Cookie {name} đã nạp có thể đã hết hạn: xuất lại file cookies.txt rồi nạp lại (nút 🍪 Cookie)." if have else
                f"Video cần đăng nhập hoặc {name} đang chặn tải tự động. Nạp file cookies.txt của {name} (nút 🍪 Cookie) rồi thử lại.")
        return f"{hint} Chi tiết: {msg}"
    if "unsupported url" in low:
        return "Link này không phải link video được hỗ trợ."
    return msg or type(e).__name__


# ---- lưu trữ -----------------------------------------------------------------------------
def _path(vid: str) -> Path:
    if not ID.fullmatch(vid):
        raise HTTPException(400, "Mã video không hợp lệ")
    return DIR / vid


def _load(vid: str) -> dict[str, Any]:
    try:
        return json.loads((_path(vid) / "video.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise HTTPException(404, "Không tìm thấy video") from e


def _save(v: dict[str, Any]) -> None:
    f = _path(v["id"]) / "video.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
    tmp.replace(f)


def _ndjson(gen: AsyncIterator[dict[str, Any]]) -> StreamingResponse:
    async def lines() -> AsyncIterator[str]:
        async for ev in gen:
            yield json.dumps(ev, ensure_ascii=False) + "\n"
    return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


async def _bridge(work: Callable[[Callable[[dict[str, Any]], None], threading.Event], Any], out: dict[str, Any]
                  ) -> AsyncIterator[dict[str, Any]]:
    """Chạy `work(emit, stop)` trong luồng riêng, chuyển các sự kiện nó phát ra thành async. Kết quả ghi vào out["result"].
    Người dùng bấm Dừng (đóng kết nối) → stop được bật để luồng tự kết thúc."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    stop = threading.Event()
    end = object()

    def emit(ev: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(q.put_nowait, ev)

    def run() -> None:
        try:
            out["result"] = work(emit, stop)
        except BaseException as e:  # noqa: BLE001
            out["error"] = e
        loop.call_soon_threadsafe(q.put_nowait, {"_end": end})

    loop.run_in_executor(None, run)
    try:
        while True:
            ev = await q.get()
            if ev.get("_end") is end:
                break
            yield ev
    finally:
        stop.set()
    if "error" in out:
        raise out["error"]


class Stopped(Exception):
    pass


# ---- thông tin video ---------------------------------------------------------------------
def _extract(url: str, platform: str) -> dict[str, Any]:
    import yt_dlp
    with yt_dlp.YoutubeDL(_opts(platform, skip_download=True)) as y:
        info = y.sanitize_info(y.extract_info(url, download=False))
    if info.get("_type") == "playlist" or info.get("entries"):
        entries = [e for e in info.get("entries") or [] if e]
        if len(entries) != 1:
            raise RuntimeError("Link này là danh sách nhiều video. Hãy mở một video rồi dán link của riêng video đó.")
        info = entries[0]
    return info


def _sub_tracks(info: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(phụ đề do người đăng làm, phụ đề tự động theo ngôn ngữ gốc)."""
    subs = [k for k in (info.get("subtitles") or {}) if k not in ("live_chat", "danmaku", "comments")]
    auto_all = info.get("automatic_captions") or {}
    auto = [k for k in auto_all if k.endswith("-orig")]
    if not auto and info.get("language") in auto_all:
        auto = [info["language"]]
    if not auto and len(auto_all) == 1:
        auto = list(auto_all)
    return subs, auto


def _pick_sub(langs: list[str], want: str, orig: str | None) -> str | None:
    if not langs:
        return None
    for code in (want, orig):
        if code:
            for k in langs:
                if k == code or k.split("-")[0] == code.split("-")[0]:
                    return k
    return langs[0]


async def _thumb(folder: Path, url: str) -> str:
    if not url:
        return ""
    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as http:
            r = await http.get(url)
        if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image/") or len(r.content) > 5_000_000:
            return ""
        ext = {"image/png": "png", "image/webp": "webp"}.get(r.headers["content-type"].split(";")[0], "jpg")
        (folder / f"thumb.{ext}").write_bytes(r.content)
        return f"thumb.{ext}"
    except httpx.HTTPError:
        return ""


@router.post("/info")
async def info(body: dict[str, Any]) -> dict[str, Any]:
    url = str(body.get("url") or "").strip()
    if not url:
        raise HTTPException(400, "Hãy dán link video")
    if not re.match(r"https?://", url, re.I):
        url = "https://" + url
    platform, short = detect(url)
    try:
        i = await asyncio.to_thread(_extract, url, platform)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, _ydl_error(e, platform)) from e
    key = f"{i.get('extractor_key', '')}:{i.get('id', '')}"
    for f in DIR.glob("*/video.json"):   # link đã lấy trước đó → mở lại, giữ bản chép lời và file đã tải
        try:
            old = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if old.get("key") == key:
            old["subs"], old["auto_subs"] = _sub_tracks(i)
            _save(old)
            return old
    dur = i.get("duration") or 0
    short = short or platform == "tiktok" or (0 < dur <= 90)
    title = i.get("title") or i.get("description", "")[:80] or "video"
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "video"
    v: dict[str, Any] = {
        "id": time.strftime("%Y%m%d-%H%M%S-") + slug, "key": key, "url": url, "webpage_url": i.get("webpage_url") or url,
        "platform": platform, "short": short, "title": title, "uploader": i.get("uploader") or i.get("channel") or "",
        "duration": dur, "language": i.get("language") or "", "created": time.time(),
        "description": (i.get("description") or "")[:3000], "width": i.get("width"), "height": i.get("height"),
        "transcript": None, "tr": {}, "files": [],
    }
    v["subs"], v["auto_subs"] = _sub_tracks(i)
    folder = _path(v["id"])
    folder.mkdir(parents=True, exist_ok=True)
    v["thumb"] = await _thumb(folder, i.get("thumbnail") or "")
    _save(v)
    return v


@router.get("")
async def list_videos() -> list[dict[str, Any]]:
    out = []
    for f in sorted(DIR.glob("*/video.json"), reverse=True):
        try:
            v = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({k: v.get(k) for k in ("id", "title", "platform", "short", "duration", "created", "thumb", "uploader")}
                   | {"has_text": bool(v.get("transcript")), "files": len(v.get("files") or [])})
    return out


@router.get("/options")
async def options() -> dict[str, Any]:
    cuda = await asyncio.to_thread(_gpu)
    have = {m: _whisper_ready(m) for m in WHISPER}
    cfg = llmcloud.load()["providers"]
    cloud = [{"id": pid, "name": (cfg[pid].get("name") or llmcloud.PRESET.get(pid, {}).get("name") or pid), "model": m}
             for pid, m in CLOUD_ASR.items() if cfg.get(pid, {}).get("api_key")]
    cookies = {p: _cookie_info(p) for p in PLATFORMS if p != "other"}
    return {"gpu": cuda, "whisper": [{"id": m, "mb": mb, "ready": have[m]} for m, mb in WHISPER.items()],
            "default_whisper": "large-v3-turbo" if cuda else "small", "cloud": cloud, "langs": list(LANGS),
            "cookies": cookies, "platforms": PLATFORMS}


@router.get("/{vid}")
async def get_video(vid: str) -> dict[str, Any]:
    return _load(vid)


@router.delete("/{vid}")
async def delete_video(vid: str) -> dict[str, Any]:
    p = _path(vid)
    if p.is_dir():
        await asyncio.to_thread(shutil.rmtree, p, True)
    return {"ok": True}


@router.get("/{vid}/thumb")
async def thumb(vid: str) -> FileResponse:
    v = _load(vid)
    f = _path(vid) / (v.get("thumb") or "-")
    if not v.get("thumb") or not f.is_file():
        raise HTTPException(404, "Không có ảnh")
    return FileResponse(f, headers={"Cache-Control": "max-age=86400"})


# ---- tải clip ----------------------------------------------------------------------------
def _fmt(quality: str) -> dict[str, Any]:
    h = QUALITIES.get(quality, 0)
    if h < 0:
        return {"format": "ba/b", "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "192"}]}
    # ưu tiên H.264 + AAC trong file .mp4 để mở được ở mọi trình phát (cả trình duyệt và điện thoại)
    sort = [f"res:{h}" if h else "res", "vcodec:h264", "acodec:aac", "ext:mp4:m4a"]
    return {"format": "bv*+ba/b", "format_sort": sort, "merge_output_format": "mp4"}


def _download(v: dict[str, Any], quality: str, emit: Callable[[dict[str, Any]], None], stop: threading.Event) -> dict[str, Any]:
    import yt_dlp
    folder = _path(v["id"])
    last = [0.0]

    def hook(d: dict[str, Any]) -> None:
        if stop.is_set():
            raise yt_dlp.utils.DownloadCancelled("Đã dừng")
        now = time.monotonic()
        if d["status"] == "downloading" and now - last[0] > 0.4:
            last[0] = now
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            emit({"type": "progress", "done": d.get("downloaded_bytes") or 0, "total": total,
                  "speed": d.get("speed") or 0, "eta": d.get("eta"), "part": d.get("info_dict", {}).get("format_id", "")})
        elif d["status"] == "finished":
            emit({"type": "status", "text": "Đã tải xong một phần, đang xử lý…"})

    def pp_hook(d: dict[str, Any]) -> None:
        if d["status"] == "started":
            name = d.get("postprocessor", "")
            emit({"type": "status", "text": "Đang ghép hình và tiếng…" if "Merger" in name else
                  "Đang chuyển sang MP3…" if "ExtractAudio" in name else "Đang xử lý file…"})

    tag = "audio" if quality == "audio" else (f"{quality}p" if quality in ("1080", "720", "480") else "best")
    o = _opts(v["platform"], outtmpl=str(folder / f"%(title).80s [{tag}].%(ext)s"), progress_hooks=[hook],
              postprocessor_hooks=[pp_hook], **_fmt(quality))
    with yt_dlp.YoutubeDL(o) as y:
        i = y.sanitize_info(y.extract_info(v["webpage_url"], download=True))
    if i.get("entries"):
        i = next(e for e in i["entries"] if e)
    req = (i.get("requested_downloads") or [{}])[0]
    path = Path(req.get("filepath") or req.get("_filename") or "")
    if not path.is_file():
        raise RuntimeError("Không tìm thấy file vừa tải.")
    return {"name": path.name, "size": path.stat().st_size, "quality": tag, "audio": quality == "audio",
            "height": i.get("height"), "ext": path.suffix[1:], "created": time.time()}


@router.post("/{vid}/download")
async def download(vid: str, body: dict[str, Any]) -> StreamingResponse:
    v = _load(vid)
    quality = str(body.get("quality") or "best")
    if quality not in QUALITIES:
        raise HTTPException(400, "Chất lượng không hợp lệ")

    async def gen() -> AsyncIterator[dict[str, Any]]:
        out: dict[str, Any] = {}
        yield {"type": "status", "text": "Đang tải clip…"}
        try:
            async for ev in _bridge(lambda emit, stop: _download(v, quality, emit, stop), out):
                yield ev
            f = out["result"]
            v2 = _load(vid)
            v2["files"] = [x for x in v2.get("files") or [] if x["name"] != f["name"]] + [f]
            _save(v2)
            yield {"type": "done", "file": f}
        except Exception as e:  # noqa: BLE001
            yield {"type": "error", "text": _ydl_error(e, v["platform"])}

    return _ndjson(gen())


def _file(v: dict[str, Any], name: str) -> Path:
    if name not in {f["name"] for f in v.get("files") or []}:
        raise HTTPException(404, "Không có file này")
    f = _path(v["id"]) / name
    if not f.is_file():
        raise HTTPException(404, "File đã bị xóa khỏi máy")
    return f


@router.get("/{vid}/file/{name}")
async def get_file(vid: str, name: str, dl: int = 0) -> FileResponse:
    f = _file(_load(vid), name)
    return FileResponse(f, filename=f.name, content_disposition_type="attachment" if dl else "inline")


@router.delete("/{vid}/file/{name}")
async def delete_file(vid: str, name: str) -> dict[str, Any]:
    v = _load(vid)
    f = _file(v, name)
    f.unlink(missing_ok=True)
    v["files"] = [x for x in v["files"] if x["name"] != name]
    _save(v)
    return v


@router.post("/{vid}/reveal")
async def reveal(vid: str, body: dict[str, Any]) -> dict[str, Any]:
    """Mở thư mục chứa file trong File Explorer (app chạy trên chính máy người dùng)."""
    v = _load(vid)
    name = str(body.get("name") or "")
    target = _file(v, name) if name else _path(vid)
    if os.name == "nt":
        if target.is_file():
            subprocess.Popen(["explorer", "/select,", str(target)])  # noqa: S603, S607
        else:
            os.startfile(target)  # noqa: S606
    return {"ok": True, "path": str(target)}


# ---- phụ đề có sẵn -----------------------------------------------------------------------
TIME = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


def _secs(m: re.Match[str]) -> float:
    h, mi, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def _clean_text(t: str) -> str:
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"\{\\[^}]*\}", "", t)
    return re.sub(r"\s+", " ", t.replace("&nbsp;", " ").replace("&amp;", "&")).strip()


def parse_subs(text: str, ext: str) -> list[dict[str, Any]]:
    segs: list[dict[str, Any]] = []
    if ext == "json3":
        for e in json.loads(text).get("events", []):
            if "segs" not in e or e.get("aAppend"):
                continue
            t = _clean_text("".join(s.get("utf8", "") for s in e["segs"]))
            if t:
                st = e.get("tStartMs", 0) / 1000
                segs.append({"s": round(st, 2), "e": round(st + e.get("dDurationMs", 0) / 1000, 2), "t": t})
    else:  # vtt / srt
        for block in re.split(r"\n\s*\n", text.replace("\r", "")):
            lines = block.strip().split("\n")
            for k, line in enumerate(lines):
                if "-->" in line:
                    ts = list(TIME.finditer(line))
                    if len(ts) >= 2:
                        t = _clean_text(" ".join(lines[k + 1:]))
                        if t:
                            segs.append({"s": round(_secs(ts[0]), 2), "e": round(_secs(ts[1]), 2), "t": t})
                    break
    # phụ đề tự động kiểu "cuộn": dòng sau lặp lại dòng trước → bỏ phần lặp
    out: list[dict[str, Any]] = []
    for s in segs:
        if out and s["t"] == out[-1]["t"]:
            out[-1]["e"] = max(out[-1]["e"], s["e"])
            continue
        if out and s["t"].startswith(out[-1]["t"] + " ") and s["s"] - out[-1]["s"] < 8:
            s = {**s, "t": s["t"][len(out[-1]["t"]):].strip()}
        out.append(s)
    for a, b in zip(out, out[1:]):   # phụ đề "cuộn" chồng thời gian lên nhau → cắt tại đầu dòng kế tiếp
        if a["s"] < b["s"] < a["e"]:
            a["e"] = b["s"]
    return out


def _fetch_subs(v: dict[str, Any], lang: str, auto: bool) -> list[dict[str, Any]]:
    import yt_dlp
    folder = _path(v["id"])
    for old in folder.glob("subs.*"):
        old.unlink(missing_ok=True)
    o = _opts(v["platform"], skip_download=True, writesubtitles=not auto, writeautomaticsub=auto,
              subtitleslangs=[lang], subtitlesformat="json3/vtt/srt/best", outtmpl=str(folder / "subs.%(ext)s"))
    with yt_dlp.YoutubeDL(o) as y:
        y.download([v["webpage_url"]])
    files = sorted(folder.glob("subs.*"))
    if not files:
        raise RuntimeError("Không tải được phụ đề.")
    f = files[0]
    return parse_subs(f.read_text(encoding="utf-8", errors="replace"), f.suffix[1:].lower())


# ---- âm thanh để chép lời ------------------------------------------------------------------
def _has_audio(f: Path) -> bool:
    try:
        import av
        with av.open(str(f)) as c:
            return any(st.type == "audio" for st in c.streams)
    except Exception:  # noqa: BLE001
        return True   # không đọc được thì để bước chép lời tự báo lỗi


def _audio(v: dict[str, Any], emit: Callable[[dict[str, Any]], None], stop: threading.Event) -> Path:
    """File âm thanh của video: dùng lại âm thanh/clip đã tải nếu có, không thì tải phần âm thanh (nhẹ hơn cả clip)."""
    import yt_dlp
    folder = _path(v["id"])
    have = sorted(folder.glob("audio.*"))
    if have and have[0].stat().st_size > 0 and have[0].suffix != ".part" and _has_audio(have[0]):
        return have[0]
    for f in v.get("files") or []:
        p = folder / f["name"]
        if p.is_file() and _has_audio(p):
            return p
    last = [0.0]

    def hook(d: dict[str, Any]) -> None:
        if stop.is_set():
            raise yt_dlp.utils.DownloadCancelled("Đã dừng")
        if d["status"] == "downloading" and time.monotonic() - last[0] > 0.4:
            last[0] = time.monotonic()
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                emit({"type": "status", "text": f"Đang tải âm thanh… {d.get('downloaded_bytes', 0) * 100 // total}%"})

    emit({"type": "status", "text": "Đang tải âm thanh…"})
    o = _opts(v["platform"], format="ba/b", outtmpl=str(folder / "audio.%(ext)s"), progress_hooks=[hook])
    with yt_dlp.YoutubeDL(o) as y:
        y.download([v["webpage_url"]])
    have = [f for f in sorted(folder.glob("audio.*")) if f.suffix not in (".part", ".ytdl")]
    if not have:
        raise RuntimeError("Không tải được âm thanh của video.")
    if not _has_audio(have[0]):
        raise RuntimeError("Video này không có tiếng (chỉ có hình) nên không có lời để chép.")
    return have[0]


# ---- Whisper chạy trên máy ----------------------------------------------------------------
_wlock = threading.Lock()
_wcache: dict[str, Any] = {}


def _cuda_dlls() -> None:
    """Thư viện CUDA (cuBLAS) đi kèm app dạng gói pip nvidia-*: thêm thư mục bin của chúng để ctranslate2 nạp được."""
    spec = importlib.util.find_spec("nvidia")
    if not spec or not spec.submodule_search_locations:
        return
    for base in spec.submodule_search_locations:
        for b in glob.glob(os.path.join(base, "*", "bin")):
            if b not in os.environ.get("PATH", ""):
                os.environ["PATH"] = b + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(b)
            except (OSError, AttributeError):
                pass


def _gpu() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001
        return False


def _whisper_ready(name: str) -> bool:
    return any(WHISPER_DIR.glob(f"models--*--faster-whisper-{name}/snapshots/*/model.bin"))


def _dir_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20 if p.is_dir() else 0.0


def _load_whisper(name: str, device: str, emit: Callable[[dict[str, Any]], None]) -> Any:
    key = f"{name}/{device}"
    if _wcache.get("key") == key:
        return _wcache["model"]
    _wcache.clear()
    from faster_whisper import WhisperModel
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")   # tải thẳng vào whisper_models/ để đếm được tiến độ
    WHISPER_DIR.mkdir(exist_ok=True)
    done = threading.Event()
    if not _whisper_ready(name):
        mb = WHISPER.get(name, 1000)
        start = _dir_mb(WHISPER_DIR)

        def watch() -> None:
            while not done.wait(1.0):
                got = _dir_mb(WHISPER_DIR) - start
                emit({"type": "status", "text": f"Đang tải model Whisper {name} (chỉ lần đầu)… {min(99, int(got * 100 / mb))}% "
                                                f"({got:,.0f}/{mb:,} MB)"})
        threading.Thread(target=watch, daemon=True).start()
    else:
        emit({"type": "status", "text": f"Đang nạp model Whisper {name} ({'GPU' if device == 'cuda' else 'CPU'})…"})
    try:
        m = WhisperModel(name, device=device, compute_type="float16" if device == "cuda" else "int8",
                         download_root=str(WHISPER_DIR))
    finally:
        done.set()
    _wcache.update(key=key, model=m)
    return m


def _whisper(audio: Path, name: str, lang: str, emit: Callable[[dict[str, Any]], None], stop: threading.Event,
             duration: float) -> dict[str, Any]:
    with _wlock:  # mỗi lúc chỉ chép lời một video
        try:
            return _whisper_run(audio, name, lang, emit, stop, duration)
        finally:
            # nhả model Whisper ngay để trả VRAM cho LM Studio / Ollama (nạp lại lần sau chỉ mất vài giây)
            _wcache.clear()
            gc.collect()


def _whisper_run(audio: Path, name: str, lang: str, emit: Callable[[dict[str, Any]], None], stop: threading.Event,
                 duration: float) -> dict[str, Any]:
    _cuda_dlls()
    devices = ["cuda", "cpu"] if _gpu() else ["cpu"]
    for n, device in enumerate(devices):
        size = name if name in WHISPER else ("large-v3-turbo" if device == "cuda" else "small")
        try:
            m = _load_whisper(size, device, emit)
            emit({"type": "status", "text": f"Đang chép lời bằng Whisper {size} ({'GPU' if device == 'cuda' else 'CPU'})…"})
            segs, info = m.transcribe(str(audio), language=lang or None, vad_filter=True,
                                      beam_size=5 if device == "cuda" else 1, condition_on_previous_text=False)
            total = info.duration or duration or 0
            out: list[dict[str, Any]] = []
            for s in segs:
                if stop.is_set():
                    raise Stopped()
                seg = {"s": round(s.start, 2), "e": round(s.end, 2), "t": s.text.strip()}
                if seg["t"]:
                    out.append(seg)
                    emit({"type": "seg", **seg, "p": min(1.0, s.end / total) if total else None})
            return {"segments": out, "lang": info.language, "engine": f"Whisper {size} ({'GPU' if device == 'cuda' else 'CPU'})"}
        except Stopped:
            raise
        except Exception as e:  # noqa: BLE001
            gpu_err = any(k in str(e).lower() for k in ("cuda", "cublas", "cudnn", "out of memory", "dll"))
            if device == "cuda" and gpu_err and n + 1 < len(devices):
                _wcache.clear()
                emit({"type": "reset", "text": f"GPU lỗi ({str(e)[:120]}), chuyển sang chạy bằng CPU…"})
                continue
            raise
    raise RuntimeError("Không chép lời được.")


# ---- chép lời trên cloud ------------------------------------------------------------------
def _cut_parts(audio: Path, folder: Path) -> list[Path]:
    parts = folder / "parts"
    shutil.rmtree(parts, ignore_errors=True)
    parts.mkdir()
    cmd = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(audio), "-vn", "-ac", "1", "-ar", "16000",
           "-b:a", "32k", "-f", "segment", "-segment_time", str(CLOUD_PART_SEC), "-reset_timestamps", "1",
           str(parts / "p%03d.mp3")]
    r = subprocess.run(cmd, capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # noqa: S603
    files = sorted(parts.glob("p*.mp3"))
    if r.returncode or not files:
        raise RuntimeError(f"Không chuyển được âm thanh: {r.stderr.strip()[-300:]}")
    return files


async def _cloud_asr(v: dict[str, Any], audio: Path, pid: str, lang: str) -> AsyncIterator[dict[str, Any]]:
    p = llmcloud.provider(pid)
    model = CLOUD_ASR.get(pid, "whisper-1")
    base = (p.get("base_url") or "").rstrip("/")
    if not base:
        raise RuntimeError(f"Chưa nhập địa chỉ API cho {p.get('name') or pid}")
    yield {"type": "status", "text": "Đang chuẩn bị âm thanh để gửi lên cloud…"}
    parts = await asyncio.to_thread(_cut_parts, audio, _path(v["id"]))
    out: list[dict[str, Any]] = []
    detected = ""
    async with httpx.AsyncClient(timeout=httpx.Timeout(900, connect=20),
                                 headers={"Authorization": f"Bearer {p['api_key']}"}) as http:
        for n, f in enumerate(parts):
            yield {"type": "status", "text": f"Đang chép lời trên cloud ({p.get('name') or pid}, {model})… phần {n + 1}/{len(parts)}"}
            data = {"model": model, "response_format": "verbose_json", "timestamp_granularities[]": "segment"}
            if lang:
                data["language"] = lang
            r = await http.post(base + "/audio/transcriptions", data=data,
                                files={"file": (f.name, f.read_bytes(), "audio/mpeg")})
            if r.status_code >= 400:
                raise llmcloud.CloudLM(p)._err(r.status_code, r.text)
            j = r.json()
            detected = detected or j.get("language", "")
            off = n * CLOUD_PART_SEC
            segs = j.get("segments") or ([{"start": 0, "end": j.get("duration") or 0, "text": j.get("text", "")}] if j.get("text") else [])
            for s in segs:
                seg = {"s": round(s["start"] + off, 2), "e": round(s["end"] + off, 2), "t": str(s.get("text", "")).strip()}
                if seg["t"]:
                    out.append(seg)
                    yield {"type": "seg", **seg, "p": (n + 1) / len(parts)}
    shutil.rmtree(_path(v["id"]) / "parts", ignore_errors=True)
    names = {n.lower().split()[-1]: c for c, n in LANGS.items()}   # API trả tên đầy đủ ("vietnamese") → mã "vi"
    yield {"type": "_result", "segments": out, "lang": names.get(detected.lower(), detected), "engine": f"{p.get('name') or pid} · {model}"}


# ---- chép lời: điều phối --------------------------------------------------------------------
@router.post("/{vid}/transcript")
async def transcript(vid: str, body: dict[str, Any]) -> StreamingResponse:
    """body: source "auto" (phụ đề có sẵn trước) | "asr" (luôn nghe giọng nói); engine "local" | "cloud";
    whisper (tên model hoặc "auto"); cloud (mã dịch vụ); lang (mã ngôn ngữ của video, rỗng = tự nhận)."""
    v = _load(vid)
    source = str(body.get("source") or "auto")
    engine = str(body.get("engine") or "local")
    lang = str(body.get("lang") or "").strip()
    if lang and not re.fullmatch(r"[a-z]{2,3}(-[A-Za-z]{2,4})?", lang):
        raise HTTPException(400, "Mã ngôn ngữ không hợp lệ")
    if engine == "cloud":
        pid = str(body.get("cloud") or "")
        if pid not in CLOUD_ASR:
            raise HTTPException(400, "Hãy chọn dịch vụ chép lời trên cloud (OpenAI, Groq…) và nhập khóa ở ☁ Model cloud")
        try:
            llmcloud.provider(pid)
        except RuntimeError as e:
            raise HTTPException(400, str(e)) from e
    else:
        from . import chat
        chat._check_idle()   # không chạy Whisper (dùng GPU) khi đang benchmark

    async def gen() -> AsyncIterator[dict[str, Any]]:
        t0 = time.perf_counter()
        res: dict[str, Any] = {}
        try:
            track = None
            if source == "auto" and (v.get("subs") or v.get("auto_subs")):
                auto = not v.get("subs")
                track = _pick_sub(v["auto_subs"] if auto else v["subs"], lang, v.get("language"))
            if track:
                yield {"type": "status", "text": "Đang lấy phụ đề có sẵn của video…"}
                segs = await asyncio.to_thread(_fetch_subs, v, track, auto)
                if segs:
                    res = {"segments": segs, "lang": track.replace("-orig", ""),
                           "engine": "Phụ đề tự động của nền tảng" if auto else "Phụ đề của người đăng"}
                    yield {"type": "reset", "text": ""}
                    for s in segs:
                        yield {"type": "seg", **s}
            if not res:
                out: dict[str, Any] = {}
                async for ev in _bridge(lambda emit, stop: _audio(v, emit, stop), out):
                    yield ev
                audio: Path = out["result"]
                if engine == "cloud":
                    async for ev in _cloud_asr(v, audio, str(body.get("cloud")), lang):
                        if ev["type"] == "_result":
                            res = ev
                        else:
                            yield ev
                else:
                    name = str(body.get("whisper") or "auto")
                    out = {}
                    async for ev in _bridge(lambda emit, stop: _whisper(audio, name, lang, emit, stop, v.get("duration") or 0), out):
                        yield ev
                    res = out["result"]
            v2 = _load(vid)
            v2["transcript"] = {"segments": res["segments"], "lang": res.get("lang") or "", "engine": res["engine"],
                                "created": time.time(), "seconds": round(time.perf_counter() - t0, 1)}
            v2["tr"] = {}   # bản chép lời mới → các bản dịch cũ không còn khớp
            _save(v2)
            yield {"type": "done", "transcript": v2["transcript"]}
        except Stopped:
            return
        except Exception as e:  # noqa: BLE001
            yield {"type": "error", "text": _ydl_error(e, v["platform"]) if "yt_dlp" in type(e).__module__ else (str(e) or type(e).__name__)}

    return _ndjson(gen())


# ---- dịch bản chép lời ----------------------------------------------------------------------
MARK = re.compile(r"\[\[(\d+)\]\]")


def _system(target: str) -> str:
    return (f"You translate video transcripts into {target}. Translate every numbered line fully and naturally, in the tone of "
            "spoken language; do not summarize, merge, skip or comment. Keep names, brands, product codes and numbers. "
            "Lines may be fragments of a sentence that continues in the next line: translate each line so the lines still "
            "read naturally in order. The message contains lines marked [[number]]. Reply with exactly the same [[number]] "
            "markers in the same order, each followed by its translation, and nothing else.")


@router.post("/{vid}/translate")
async def translate(vid: str, body: dict[str, Any]) -> StreamingResponse:
    from . import chat, translate as trmod

    v = _load(vid)
    target = str(body.get("lang") or "")
    model = str(body.get("model") or "")
    if target not in LANGS:
        raise HTTPException(400, "Ngôn ngữ đích không hợp lệ")
    if not model:
        raise HTTPException(400, "Hãy chọn model dịch")
    if not v.get("transcript"):
        raise HTTPException(400, "Video chưa có bản chép lời")
    cloud = llmcloud.is_cloud(model)
    if cloud:
        try:
            llmcloud.provider(llmcloud.split(model)[0])
        except RuntimeError as e:
            raise HTTPException(400, str(e)) from e
    else:
        chat._check_idle()
    redo = bool(body.get("redo"))

    async def gen() -> AsyncIterator[dict[str, Any]]:
        segs = v["transcript"]["segments"]
        cur = v.get("tr", {}).get(target) or {}
        if redo or cur.get("model") != model:
            cur = {"model": model, "items": {}}
        items: dict[str, str] = cur["items"]
        todo = [(str(i), s["t"]) for i, s in enumerate(segs) if str(i) not in items]
        t0 = time.perf_counter()

        def keep() -> None:
            v2 = _load(vid)
            v2.setdefault("tr", {})[target] = {**cur, "done": len(items) >= len(segs)}
            _save(v2)
        try:
            if not cloud:
                yield {"type": "status", "text": "Đang nạp model…"}
                ctx = await chat._prepare_model(model)
                limit = max(1200, min(3500, ctx // 6 * 3))
            else:
                limit = 6000
            yield {"type": "progress", "done": len(items), "total": len(segs)}
            lm, name = llmcloud.client_for(model)
            try:
                for batch in trmod._batches(todo, limit):
                    keys = {str(n): k for n, (k, _) in enumerate(batch, 1)}
                    src = "\n".join(f"[[{n}]] {t}" for n, (_, t) in enumerate(batch, 1))
                    msgs = [{"role": "system", "content": _system(LANGS[target])}, {"role": "user", "content": src}]
                    yield {"type": "status", "text": "Đang dịch…"}
                    text, emitted = "", 0

                    def pairs(final: bool) -> list[tuple[str, str]]:
                        parts = MARK.split(text)
                        ps = [(parts[i], parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]
                        return ps if final else ps[:-1]

                    async for e in lm.stream(name, msgs, max_tokens=-1 if cloud else 8192, temperature=0.2, think=False):
                        if e.get("text"):
                            text += e["text"]
                            ps = pairs(False)
                            for n, t in ps[emitted:]:
                                if n in keys and t:
                                    items[keys[n]] = t
                                    yield {"type": "seg", "i": int(keys[n]), "text": t}
                            emitted = len(ps)
                    for n, t in pairs(True)[emitted:]:
                        if n in keys and t:
                            items[keys[n]] = t
                            yield {"type": "seg", "i": int(keys[n]), "text": t}
                    if len(batch) == 1 and keys["1"] not in items and text.strip() and not MARK.search(text):
                        items[keys["1"]] = text.strip()
                        yield {"type": "seg", "i": int(keys["1"]), "text": items[keys["1"]]}
                    keep()
                    yield {"type": "progress", "done": len(items), "total": len(segs)}
            finally:
                await lm.close()
            keep()
            yield {"type": "done", "seconds": round(time.perf_counter() - t0, 1), "missing": len(segs) - len(items)}
        except Exception as e:  # noqa: BLE001
            keep()
            yield {"type": "error", "text": str(e) or type(e).__name__}

    return _ndjson(gen())


# ---- cookie đăng nhập (Instagram, Facebook…) ------------------------------------------------
def _cookie_info(platform: str) -> dict[str, Any]:
    f = _cookie_file(platform)
    return {"set": f.is_file(), "updated": f.stat().st_mtime if f.is_file() else None}


@router.put("/cookies/{platform}")
async def put_cookies(platform: str, body: dict[str, Any]) -> dict[str, Any]:
    if platform not in PLATFORMS or platform == "other":
        raise HTTPException(400, "Nền tảng không hợp lệ")
    text = str(body.get("text") or "").replace("\r\n", "\n")
    rows = [ln for ln in text.split("\n") if ln.strip() and (not ln.startswith("#") or ln.startswith("#HttpOnly_"))]
    good = [ln for ln in rows if len(ln.split("\t")) >= 7]
    if not good or len(good) < len(rows) * 0.8:
        raise HTTPException(400, "File không đúng dạng cookies.txt (Netscape). Hãy xuất bằng tiện ích \"Get cookies.txt LOCALLY\" "
                                 "hoặc tương tự, chọn định dạng Netscape.")
    COOKIES.mkdir(exist_ok=True)
    if not text.startswith("# Netscape") and not text.startswith("# HTTP Cookie"):
        text = "# Netscape HTTP Cookie File\n" + text
    _cookie_file(platform).write_text(text, encoding="utf-8")
    return _cookie_info(platform)


@router.delete("/cookies/{platform}")
async def delete_cookies(platform: str) -> dict[str, Any]:
    if platform in PLATFORMS:
        _cookie_file(platform).unlink(missing_ok=True)
    return _cookie_info(platform)
