"""Quét máy xem đã có Ollama / LM Studio chưa, để trình cài đặt không cài lại lần nữa.

Trước đây chỉ xem PATH và vài thư mục mặc định, nên bỏ sót máy cài ở ổ khác, cài "cho mọi người dùng",
vừa cài xong mà cửa sổ chưa nhận PATH mới, hoặc runtime đang chạy sẵn. Giờ quét theo nhiều nguồn, từ nhanh tới chậm:

  1. PATH của tiến trình này, rồi PATH đã lưu trong registry (thấy cả bản vừa cài mà cửa sổ chưa mở lại)
  2. Thư mục cài mặc định, và các thư mục cùng tên ở gốc mọi ổ đĩa cố định
  3. Danh sách "Gỡ cài đặt" của Windows (HKCU, HKLM, HKLM 32-bit): nơi cài thật + số phiên bản
  4. File LM Studio tự ghi lại nơi cài (~/.lmstudio/.internal/app-install-location.json)
  5. Tiến trình đang chạy (ollama.exe, "ollama app.exe", "LM Studio.exe"): lấy đường dẫn file exe
  6. Server đang mở cổng (Ollama 11434, LM Studio 1234): có server là dùng được, kể cả khi không thấy file
     (chạy trong Docker / WSL / bản portable)
  7. Dữ liệu cũ: thư mục model (~/.ollama/models, ~/.lmstudio) cho biết máy từng dùng runtime này

Chỉ dùng thư viện chuẩn. Xem nhanh: python -m aibench detect
"""
from __future__ import annotations

import json
import os
import shutil
import string
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

WIN = sys.platform == "win32"
HOME = Path.home()
_cache: dict[str, tuple[float, Any]] = {}
CACHE_S = 20  # kết quả quét chậm (registry, tiến trình, các ổ đĩa) dùng lại trong chừng này giây


def _cached(key: str, fn):
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < CACHE_S:
        return hit[1]
    v = fn()
    _cache[key] = (time.monotonic(), v)
    return v


def clear_cache() -> None:
    _cache.clear()


def _file(p: Any) -> Path | None:
    try:
        p = Path(str(p).strip().strip('"'))
        return p if p.is_file() else None
    except (OSError, ValueError):
        return None


# ----- registry --------------------------------------------------------------------------------
def _reg_value(root: Any, key: str, name: str) -> str:
    import winreg

    try:
        with winreg.OpenKey(root, key) as k:
            return str(winreg.QueryValueEx(k, name)[0])
    except OSError:
        return ""


def registry_path() -> list[str]:
    """Các thư mục trong PATH đã lưu (người dùng + hệ thống): thấy được cả bản vừa cài mà tiến trình này chưa biết."""
    if not WIN:
        return []
    import winreg

    raw = ";".join([_reg_value(winreg.HKEY_CURRENT_USER, "Environment", "Path"),
                    _reg_value(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment", "Path")])
    return [os.path.expandvars(p) for p in raw.split(";") if p.strip()]


def registry_env(name: str) -> str:
    """Biến môi trường đã lưu cho tài khoản / máy (vd OLLAMA_MODELS đặt bằng setx sau khi tiến trình này mở)."""
    if not WIN:
        return ""
    import winreg

    return os.path.expandvars(_reg_value(winreg.HKEY_CURRENT_USER, "Environment", name)
                              or _reg_value(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment", name))


def uninstall_entries() -> list[dict[str, str]]:
    """Các phần mềm trong "Apps & features" (tên, phiên bản, nơi cài, icon, lệnh gỡ)."""
    if not WIN:
        return []

    def read() -> list[dict[str, str]]:
        import winreg

        out = []
        sub = r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
        for root, key, flag in ((winreg.HKEY_CURRENT_USER, sub, 0), (winreg.HKEY_LOCAL_MACHINE, sub, winreg.KEY_WOW64_64KEY),
                                (winreg.HKEY_LOCAL_MACHINE, sub, winreg.KEY_WOW64_32KEY)):
            try:
                base = winreg.OpenKey(root, key, 0, winreg.KEY_READ | flag)
            except OSError:
                continue
            with base:
                for i in range(winreg.QueryInfoKey(base)[0]):
                    try:
                        with winreg.OpenKey(base, winreg.EnumKey(base, i)) as k:
                            def val(n: str) -> str:
                                try:
                                    return str(winreg.QueryValueEx(k, n)[0])
                                except OSError:
                                    return ""
                            name = val("DisplayName")
                            if name:
                                out.append({"name": name, "version": val("DisplayVersion"), "location": val("InstallLocation"),
                                            "icon": val("DisplayIcon"), "uninstall": val("UninstallString")})
                    except OSError:
                        continue
        return out

    return _cached("uninstall", read)


def _from_entry(e: dict[str, str], exe: str) -> Path | None:
    """Tìm file exe của một mục "Gỡ cài đặt": trong InstallLocation, cạnh DisplayIcon hoặc cạnh trình gỡ."""
    dirs = [e["location"]]
    for v in (e["icon"], e["uninstall"]):
        v = v.split(",")[0].strip()
        if v.startswith('"'):
            v = v[1:].split('"')[0]
        elif ".exe" in v.lower():
            v = v[: v.lower().index(".exe") + 4]
        if v:
            dirs.append(str(Path(v).parent))
    for d in dirs:
        if d and (p := _file(Path(d.strip('"')) / exe)):
            return p
    return None


# ----- tiến trình đang chạy ----------------------------------------------------------------------
def running_exes() -> dict[str, list[str]]:
    """Tên exe (chữ thường) -> đường dẫn file, cho các tiến trình đang chạy (Toolhelp32, không cần thư viện ngoài)."""
    if not WIN:
        return {}

    def read() -> dict[str, list[str]]:
        import ctypes
        from ctypes import wintypes as w

        class PE(ctypes.Structure):
            _fields_ = [("dwSize", w.DWORD), ("cntUsage", w.DWORD), ("th32ProcessID", w.DWORD),
                        ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", w.DWORD), ("cntThreads", w.DWORD),
                        ("th32ParentProcessID", w.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", w.DWORD),
                        ("szExeFile", ctypes.c_wchar * 260)]

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateToolhelp32Snapshot.restype = w.HANDLE
        k.OpenProcess.restype = w.HANDLE
        k.CloseHandle.argtypes = [w.HANDLE]
        k.QueryFullProcessImageNameW.argtypes = [w.HANDLE, w.DWORD, w.LPWSTR, ctypes.POINTER(w.DWORD)]
        want = {"ollama.exe", "ollama app.exe", "lm studio.exe", "lms.exe"}
        out: dict[str, list[str]] = {}
        snap = k.CreateToolhelp32Snapshot(2, 0)
        if not snap or snap == w.HANDLE(-1).value:
            return out
        try:
            pe = PE()
            pe.dwSize = ctypes.sizeof(PE)
            more = k.Process32FirstW(snap, ctypes.byref(pe))
            while more:
                name = pe.szExeFile.lower()
                if name in want:
                    h = k.OpenProcess(0x1000, False, pe.th32ProcessID)  # PROCESS_QUERY_LIMITED_INFORMATION
                    if h:
                        buf = ctypes.create_unicode_buffer(1024)
                        size = w.DWORD(1024)
                        if k.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                            out.setdefault(name, [])
                            if buf.value not in out[name]:
                                out[name].append(buf.value)
                        k.CloseHandle(h)
                    else:
                        out.setdefault(name, [])
                more = k.Process32NextW(snap, ctypes.byref(pe))
        finally:
            k.CloseHandle(snap)
        return out

    try:
        return _cached("procs", read)
    except (OSError, AttributeError, ValueError):
        return {}


# ----- thư mục ---------------------------------------------------------------------------------
def fixed_drives() -> list[str]:
    if not WIN:
        return []
    import ctypes

    def read() -> list[str]:
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        return [f"{c}:\\" for i, c in enumerate(string.ascii_uppercase)
                if mask >> i & 1 and ctypes.windll.kernel32.GetDriveTypeW(f"{c}:\\") == 3]  # 3 = ổ cố định

    return _cached("drives", read)


def _candidates(folder: str, exe: str) -> list[Path]:
    """Nơi cài mặc định + thư mục cùng tên ở gốc từng ổ đĩa (người dùng hay đổi ổ khi cài)."""
    la = os.environ.get("LOCALAPPDATA", str(HOME / "AppData" / "Local"))
    bases = [Path(la) / "Programs", Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
             Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")), Path(la)]
    for d in fixed_drives():
        bases += [Path(d), Path(d) / "Program Files", Path(d) / "Programs", Path(d) / "Apps", Path(d) / "AI"]
    seen, out = set(), []
    for b in bases:
        p = b / folder / exe
        if str(p).lower() not in seen:
            seen.add(str(p).lower())
            out.append(p)
    return out


def _which(exe: str) -> Path | None:
    if p := shutil.which(exe):
        return Path(p)
    for d in registry_path():
        if p := _file(Path(d) / (exe if exe.lower().endswith(".exe") else exe + ".exe")):
            return p
    return None


# ----- server ----------------------------------------------------------------------------------
def _get_json(url: str, timeout: float = 1.5) -> Any:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 (chỉ localhost)
            return json.loads(r.read() or b"null") if r.status == 200 else None
    except (OSError, ValueError):
        return None


def _ollama_url() -> str:
    return (os.environ.get("OLLAMA_HOST_URL") or os.environ.get("AIBENCH_OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")


def _lm_url() -> str:
    return os.environ.get("AIBENCH_LM_URL", "http://localhost:1234").rstrip("/").replace("//localhost", "//127.0.0.1")


# ----- Ollama ----------------------------------------------------------------------------------
def find_ollama() -> tuple[Path | None, str]:
    """(ollama.exe, cách tìm thấy). Dừng ở nguồn đầu tiên tìm thấy."""
    if p := _which("ollama"):
        return p, "PATH"
    for p in _candidates("Ollama", "ollama.exe"):
        if p.is_file():
            return p, "thư mục cài"
    for e in uninstall_entries():
        if e["name"].lower().startswith("ollama") and (p := _from_entry(e, "ollama.exe")):
            return p, "Apps & features"
    procs = running_exes()
    for name in ("ollama.exe", "ollama app.exe"):
        for path in procs.get(name, []):
            if p := _file(Path(path).with_name("ollama.exe")):
                return p, "tiến trình đang chạy"
    return None, ""


def ollama_models_dir() -> Path:
    v = os.environ.get("OLLAMA_MODELS") or registry_env("OLLAMA_MODELS")
    return Path(v) if v else HOME / ".ollama" / "models"


def _count_ollama_models(d: Path) -> int:
    lib = d / "manifests"
    try:
        return sum(1 for p in lib.rglob("*") if p.is_file()) if lib.is_dir() else 0
    except OSError:
        return 0


def scan_ollama() -> dict[str, Any]:
    exe, how = find_ollama()
    url = _ollama_url()
    ver = _get_json(f"{url}/api/version")
    tags = _get_json(f"{url}/api/tags") if ver else None
    entry = next((e for e in uninstall_entries() if e["name"].lower().startswith("ollama")), None)
    procs = running_exes()
    mdir = ollama_models_dir()
    local = _count_ollama_models(mdir)
    return {
        "id": "ollama", "name": "Ollama",
        "exe": str(exe) if exe else "", "found_by": how,
        "version": (ver or {}).get("version") or (entry or {}).get("version", "").replace("version ", ""),
        "registered": bool(entry),
        "process": bool(procs.get("ollama.exe") or procs.get("ollama app.exe")),
        "server": bool(ver), "url": url,
        "models": len((tags or {}).get("models") or []) if tags else local,
        "models_dir": str(mdir) if mdir.is_dir() else "",
        "installed": bool(exe),
        "usable": bool(exe or ver),  # có server là dùng được dù không thấy file (Docker / WSL / portable)
    }


# ----- LM Studio -------------------------------------------------------------------------------
LMS_HOMES = [HOME / ".lmstudio", HOME / ".cache" / "lm-studio"]  # bản mới / bản cũ (<0.3)


def find_lmstudio_app() -> tuple[Path | None, str]:
    for home in LMS_HOMES:
        try:
            p = _file(json.loads((home / ".internal" / "app-install-location.json").read_text(encoding="utf-8"))["path"])
            if p:
                return p, "LM Studio tự ghi"
        except (OSError, ValueError, KeyError, TypeError):
            pass
    for e in uninstall_entries():
        if e["name"].lower().startswith("lm studio") and (p := _from_entry(e, "LM Studio.exe")):
            return p, "Apps & features"
    for p in _candidates("LM Studio", "LM Studio.exe") + _candidates("LMStudio", "LM Studio.exe"):
        if p.is_file():
            return p, "thư mục cài"
    for path in running_exes().get("lm studio.exe", []):
        if p := _file(path):
            return p, "tiến trình đang chạy"
    return None, ""


def find_lms() -> Path | None:
    """Lệnh lms (CLI của LM Studio): PATH, PATH trong registry, ~/.lmstudio/bin, hoặc kèm trong thư mục app."""
    if p := _which("lms"):
        return p
    for home in LMS_HOMES:
        if p := _file(home / "bin" / "lms.exe"):
            return p
    app, _ = find_lmstudio_app()
    if app:
        for sub in ("resources/app/.webpack/lms.exe", "resources/lms.exe", "lms.exe"):
            if p := _file(app.parent / sub):
                return p
    return None


def scan_lmstudio() -> dict[str, Any]:
    app, how = find_lmstudio_app()
    lms = find_lms()
    url = _lm_url()
    models = _get_json(f"{url}/v1/models")
    entry = next((e for e in uninstall_entries() if e["name"].lower().startswith("lm studio")), None)
    home = next((h for h in LMS_HOMES if h.is_dir()), None)
    return {
        "id": "lmstudio", "name": "LM Studio",
        "exe": str(app) if app else "", "found_by": how if app else ("lệnh lms" if lms else ""),
        "lms": str(lms) if lms else "",
        "version": (entry or {}).get("version", "") or (entry or {}).get("name", "").replace("LM Studio", "").strip(),
        "registered": bool(entry),
        "process": bool(running_exes().get("lm studio.exe")),
        "server": models is not None, "url": url,
        "models": len((models or {}).get("data") or []),
        "models_dir": str(home) if home else "",
        "installed": bool(app or lms),
        "usable": bool(app or lms or models is not None),
    }


# ----- tổng hợp --------------------------------------------------------------------------------
def scan(fresh: bool = True) -> dict[str, dict[str, Any]]:
    """Quét cả hai runtime song song (mỗi bên có thể chờ server tới ~1,5 giây)."""
    if fresh:
        clear_cache()
    out: dict[str, dict[str, Any]] = {}

    def run(key: str, fn) -> None:
        try:
            out[key] = fn()
        except Exception as e:  # noqa: BLE001 – quét hỏng thì coi như chưa thấy, không làm hỏng trình cài
            out[key] = {"id": key, "installed": False, "usable": False, "error": str(e)}

    ts = [threading.Thread(target=run, args=a, daemon=True) for a in (("ollama", scan_ollama), ("lmstudio", scan_lmstudio))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(15)
    return {"lmstudio": out.get("lmstudio", {"installed": False, "usable": False}),
            "ollama": out.get("ollama", {"installed": False, "usable": False})}


def suggest(found: dict[str, dict[str, Any]], current: str, prefer: str | None = None) -> str | None:
    """Runtime nên chọn mặc định theo kết quả quét: bên duy nhất đã có > bên duy nhất đang chạy server > `prefer`
    (bản ARM ưu tiên Ollama) > bên có nhiều model hơn > lựa chọn hiện tại. None nếu chưa có bên nào (giữ lựa chọn cũ)."""
    have = [k for k, v in found.items() if v.get("usable")]
    if not have:
        return None
    if len(have) == 1:
        return have[0]
    up = [k for k in have if found[k].get("server")]
    if len(up) == 1:
        return up[0]
    if prefer in have:
        return prefer
    a, b = found["lmstudio"].get("models", 0), found["ollama"].get("models", 0)
    if a != b:
        return "lmstudio" if a > b else "ollama"
    return current


def describe(r: dict[str, Any], en: bool = False) -> str:
    """Một dòng mô tả kết quả quét của 1 runtime."""
    if not r.get("usable"):
        return "not found" if en else "chưa thấy trên máy"
    parts = []
    if r.get("version"):
        parts.append(f"v{r['version'].lstrip('v')}")
    if r.get("exe"):
        parts.append(r["exe"])
    elif r.get("lms"):
        parts.append(r["lms"])
    if r.get("server"):
        parts.append(("server running" if en else "server đang chạy") + f" ({r['url']})")
    elif r.get("process"):
        parts.append("running" if en else "đang mở")
    if r.get("models"):
        parts.append(f"{r['models']} model")
    if not r.get("installed") and r.get("server"):
        parts.append("no local install found (Docker/WSL/portable?)" if en else "không thấy file cài (Docker/WSL/portable?)")
    return " · ".join(parts)


def main() -> None:
    for s in (sys.stdout,):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    found = scan()
    for r in found.values():
        print(f"{r.get('name', r.get('id'))}: {describe(r)}")
        if r.get("found_by"):
            print(f"    tìm thấy qua: {r['found_by']}")
    print(f"(quét trong {time.perf_counter() - t0:.2f} giây)")
    if "--json" in sys.argv:
        print(json.dumps(found, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
