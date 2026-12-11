"""Dịch tin: dán link một bài báo (videocardz, techpowerup…), app tải trang, tách phần thân bài cùng hình ảnh,
rồi dùng model AI (trên máy hoặc cloud) dịch sang tiếng Việt, hiện dần từng đoạn.

Trang chặn tải tự động (Cloudflare…) thì app báo rõ; người dùng mở bài trên trình duyệt, sao chép cả bài (Ctrl+A, Ctrl+C)
rồi dán vào ô dán, hoặc lưu trang thành file .html: app tách bài từ HTML đó. App không giả làm trình duyệt để vượt lớp chặn.

Bài đã dịch lưu ở translations/<mã bài>/ (article.json + ảnh đã tải), không đưa lên GitHub.
"""
from __future__ import annotations

import asyncio
import base64
import html as htmllib
import json
import re
import shutil
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse

from . import llmcloud
from .core import ROOT

router = APIRouter(prefix="/api/translate")
DIR = ROOT / "translations"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
      "Accept-Language": "en-US,en;q=0.8"}
MAX_IMAGES = 40
MAX_IMAGE_BYTES = 15 * 1024 * 1024
ID = re.compile(r"[\w-]{1,80}")
IMG_NAME = re.compile(r"img\d{1,3}\.(jpg|png|gif|webp|avif|svg)")

SKIP_TAGS = {"script", "style", "noscript", "form", "button", "nav", "aside", "iframe", "svg", "input", "select", "textarea",
             "footer", "header", "template", "object", "video", "audio", "canvas"}
BLOCK_TAGS = {"p", "div", "section", "article", "main", "ul", "ol", "li", "blockquote", "figure", "figcaption", "table",
              "h1", "h2", "h3", "h4", "h5", "h6", "pre", "hr", "dl", "dt", "dd", "center"}
# Khối không phải nội dung bài: bình luận, chia sẻ, bài liên quan, quảng cáo…
JUNK = re.compile(r"comment|forum|reply|share|social|sidebar|related|recommend|newsletter|subscribe|advert|\bads?\b|banner|"
                  r"promo|footer|navbar|menu|breadcrumb|cookie|popup|modal|author|journalist|tags?-?list|byline|pagination|prev-?next", re.I)
TEXT_TAGS = ("p", "h1", "h2", "h3", "h4", "h5", "li", "blockquote", "figcaption", "td", "pre", "dd")


# ---- tách thân bài ----------------------------------------------------------------
def _cls(e: Any) -> str:
    return f"{e.get('class') or ''} {e.get('id') or ''}"


def _best_container(doc: Any) -> Any:
    """Phần tử chứa thân bài: nhiều chữ nằm trực tiếp trong nó (đoạn <p> con hoặc chữ chen giữa các <br>), ít chữ trong link."""
    best, best_score = None, 0.0
    for e in doc.iter("div", "article", "section", "main", "td", "body"):
        if JUNK.search(_cls(e)) and e.tag != "body":
            continue
        direct = len((e.text or "").strip()) + sum(len((c.tail or "").strip()) for c in e)
        paras = sum(len(c.text_content().strip()) for c in e if c.tag in ("p", "blockquote", "h2", "h3", "ul", "ol"))
        score = direct + paras
        if score < 200:
            continue
        total = len(e.text_content()) or 1
        links = sum(len(a.text_content()) for a in e.iter("a"))
        score *= max(0.1, 1 - links / total)
        if e.tag == "article" or re.search(r"article|entry|post-?content|story|news", _cls(e), re.I):
            score *= 1.25
        if score > best_score:
            best, best_score = e, score
    return best if best is not None else doc


def _cscore(e: Any) -> float:
    """Lượng chữ "nội dung" trong một phần tử: chữ trong các đoạn văn/tiêu đề/danh sách + chữ nằm trực tiếp, trừ phần nằm trong link."""
    if JUNK.search(_cls(e)):
        return 0.0
    txt = len((e.text or "").strip()) + sum(len((c.tail or "").strip()) for c in e)
    txt += sum(len(x.text_content().strip()) for x in e.iter(*TEXT_TAGS)
               if not any(a.tag in TEXT_TAGS for a in x.iterancestors() if a is not e and e in a.iterancestors()))
    total = len(e.text_content()) or 1
    links = sum(len(a.text_content()) for a in e.iter("a"))
    return txt * max(0.0, 1 - links / total)


def _has_big_img(e: Any) -> bool:
    return any(not _small(i) for i in e.iter("img"))


def _link_ratio(e: Any) -> float:
    total = len(e.text_content().strip()) or 1
    return sum(len(a.text_content().strip()) for a in e.iter("a")) / total


def _prose(e: Any) -> bool:
    """Khối văn xuôi của bài: có đoạn văn thật (không chỉ danh sách link như thanh bên "bài phổ biến"), ít link."""
    if _cscore(e) < 120 or _link_ratio(e) > 0.35:
        return False
    para = len((e.text or "").strip()) + sum(len((c.tail or "").strip()) for c in e)
    para += sum(len(x.text_content().strip()) for x in e.iter("p", "blockquote"))
    return para >= 80 or _link_ratio(e) < 0.15  # danh sách / bảng thông số gần như không có link cũng là nội dung bài


def _heading(e: Any) -> bool:
    """Khối chỉ có tiêu đề mục (nhiều trang đặt tiêu đề mục trong một khối riêng, tách khỏi đoạn văn bên dưới)."""
    return (e.tag in ("h2", "h3", "h4") or any(True for _ in e.iter("h2", "h3", "h4"))) \
        and len(e.text_content().strip()) < 200 and _link_ratio(e) < 0.5


def _figure(e: Any) -> bool:
    """Khối ảnh của bài: ảnh lớn kèm chú thích ngắn."""
    return _has_big_img(e) and len(e.text_content().strip()) < 400 and _link_ratio(e) <= 0.5


def _content_root(best: Any) -> tuple[Any, set | None]:
    """Nhiều trang (vd. Notebookcheck) chia một bài thành nhiều khối nằm cạnh nhau: mỗi đoạn, mỗi mục, mỗi ảnh một khối.
    Đi ngược lên từ khối nhiều chữ nhất, chọn tổ tiên có nhiều khối con chứa nội dung nhất; trả (tổ tiên, các khối con cần lấy).
    Khối con được lấy: có chữ nội dung, hoặc ảnh lớn kèm chú thích ngắn; bỏ khối bình luận, bài liên quan, giới thiệu tác giả…"""
    root, keep, best_n = best, None, 1
    node, child = best.getparent(), best
    while node is not None and node.tag not in ("body", "html"):
        if JUNK.search(_cls(node)):
            break
        picked = []
        for c in node:
            if not isinstance(c.tag, str) or c.tag in SKIP_TAGS:
                continue
            if c is child or any(c is a for a in best.iterancestors()):
                picked.append(c)
                continue
            if JUNK.search(_cls(c)):
                continue
            if _prose(c) or _figure(c) or _heading(c):
                picked.append(c)
        n = sum(1 for c in picked if c is child or _prose(c))
        if n > best_n:
            root, keep, best_n = node, set(picked), n
        child, node = node, node.getparent()
    return root, keep


def _img_src(img: Any, base: str) -> str:
    """Ảnh lớn nhất có thể: link bọc ngoài trỏ tới file ảnh (ảnh thu nhỏ bấm vào xem ảnh lớn), srcset, ảnh tải chậm."""
    parent = img.getparent()
    if parent is not None and parent.tag == "a" and re.search(r"\.(jpe?g|png|gif|webp|avif)(\?|$)", parent.get("href") or "", re.I):
        return urljoin(base, parent.get("href"))
    for attr in ("data-srcset", "srcset"):
        ss = img.get(attr)
        if ss:
            best, best_w = "", -1
            for part in ss.split(","):
                bits = part.strip().split()
                if not bits:
                    continue
                w = int(re.sub(r"\D", "", bits[1]) or 0) if len(bits) > 1 else 0
                if w > best_w:
                    best, best_w = bits[0], w
            if best:
                return urljoin(base, best)
    for attr in ("data-src", "data-lazy-src", "data-original", "data-full-url", "src"):
        v = (img.get(attr) or "").strip()
        if v and not v.startswith("data:"):
            return urljoin(base, v)
    return ""


def _small(img: Any) -> bool:
    try:
        return any(0 < int(img.get(a) or 0) < 90 for a in ("width", "height"))
    except ValueError:
        return False


def _clean(t: str) -> str:
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\s*\n\s*", "\n", t)).strip()


def _blocks(root: Any, base: str, keep: set | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    buf: list[str] = []
    link_chars = [0]  # số ký tự trong buf nằm trong link
    seen_img: set[str] = set()

    def flush(kind: str = "p") -> None:
        t = _clean("".join(buf))
        only_links = link_chars[0] >= len("".join(buf).strip()) * 0.9
        buf.clear()
        link_chars[0] = 0
        if t and not (only_links and len(t) < 100 and kind in ("p", "li")):  # dòng toàn là link ngắn: menu, nút, "xem thêm"
            out.append({"t": kind, "text": t})

    def add_img(img: Any) -> None:
        src = _img_src(img, base)
        if not src or _small(img) or src in seen_img or re.search(r"avatar|logo|icon|emoji|gravatar|pixel|spacer", src, re.I):
            return
        seen_img.add(src)
        flush()
        out.append({"t": "img", "url": src, "alt": (img.get("alt") or "").strip()})

    def walk(e: Any) -> None:
        tag = e.tag if isinstance(e.tag, str) else ""
        if tag in SKIP_TAGS or (tag and e is not root and JUNK.search(_cls(e))):
            return
        if keep is not None and e.getparent() is root and e not in keep:
            return
        if tag == "img":
            add_img(e)
        elif tag == "br":
            flush()
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            flush()
            t = _clean(e.text_content())
            if t:
                out.append({"t": "h", "text": t})
            for img in e.iter("img"):
                add_img(img)
        elif tag == "table":
            flush()
            rows = [[_clean(c.text_content()) for c in tr if c.tag in ("td", "th")] for tr in e.iter("tr")]
            rows = [r for r in rows if any(r)]
            if rows:
                out.append({"t": "table", "rows": rows})
        elif tag in ("li", "dt", "dd"):
            flush()
            buf.append(e.text or "")
            for c in e:
                walk(c)
            flush("li")
        elif tag in ("blockquote", "figcaption"):
            flush()
            start = len(out)
            buf.append(e.text or "")
            for c in e:
                walk(c)
            flush("quote" if tag == "blockquote" else "cap")
            for b in out[start:]:  # đoạn con bên trong trích dẫn / chú thích ảnh giữ đúng loại
                if b["t"] == "p":
                    b["t"] = "quote" if tag == "blockquote" else "cap"
        elif tag in BLOCK_TAGS:
            flush()
            buf.append(e.text or "")
            for c in e:
                walk(c)
            flush()
        elif tag == "a" and not any(True for _ in e.iter("img")):
            t = e.text_content()
            buf.append(t)
            link_chars[0] += len(t.strip())
        else:  # chữ trong dòng: b, i, span, strong…
            buf.append(e.text or "")
            for c in e:
                walk(c)
        if e is not root:
            buf.append(e.tail or "")

    walk(root)
    flush()
    # bỏ dòng rác hay gặp ở cuối bài (Source: …, Discuss…) và đoạn trùng lặp
    res, seen = [], set()
    for b in out:
        key = b.get("text") or b.get("url") or json.dumps(b.get("rows"))
        if key in seen:
            continue
        seen.add(key)
        res.append(b)
    return res


def _meta(doc: Any, *names: str) -> str:
    for n in names:
        for e in doc.xpath(f"//meta[@property='{n}' or @name='{n}']"):
            v = (e.get("content") or "").strip()
            if v:
                return v
    return ""


def extract(page: str, url: str) -> dict[str, Any]:
    import lxml.html

    doc = lxml.html.fromstring(page)
    for bad in doc.xpath("//script|//style|//noscript|//template"):
        bad.drop_tree()
    base = url or _meta(doc, "og:url")
    canon = doc.xpath("//link[@rel='canonical']/@href")
    if not base and canon:
        base = canon[0]
    title = _meta(doc, "og:title", "twitter:title")
    h1 = doc.xpath("//h1")
    if not title and h1:
        title = _clean(h1[0].text_content())
    if not title:
        t = doc.xpath("//title")
        title = _clean(t[0].text_content()) if t else ""
    root, keep = _content_root(_best_container(doc))
    blocks = [b for b in _blocks(root, base, keep) if not (b["t"] == "h" and b["text"] == title)]
    lead = _meta(doc, "og:image", "twitter:image")
    stem = lambda u: re.sub(r"(-\d+x\d+|@\dx|_thm|-scaled)?\.\w+(\?.*)?$", "", u.rsplit("/", 1)[-1]).lower()  # noqa: E731
    if lead and stem(lead) not in {stem(b["url"]) for b in blocks if b["t"] == "img"}:
        blocks.insert(0, {"t": "img", "url": urljoin(base, lead), "alt": ""})
    words = sum(len((b.get("text") or "").split()) for b in blocks)
    if words < 40:
        raise ValueError("Không tìm thấy nội dung bài báo trong trang này.")
    return {"title": title, "url": base, "site": _meta(doc, "og:site_name") or urlparse(base).netloc,
            "published": _meta(doc, "article:published_time", "datePublished"), "blocks": blocks}


# ---- tải trang và ảnh ---------------------------------------------------------------
class Blocked(Exception):
    pass


async def fetch_page(url: str) -> str:
    async with httpx.AsyncClient(headers=UA, timeout=25, follow_redirects=True) as http:
        r = await http.get(url)
    text = r.text
    challenge = "cf-mitigated" in r.headers or "Just a moment" in text[:3000] or "challenge-platform" in text[:20000]
    if r.status_code in (401, 403, 429, 503) or challenge:
        raise Blocked(f"Trang {urlparse(url).netloc} chặn tải tự động (mã {r.status_code}).")
    if r.status_code != 200:
        raise RuntimeError(f"Không tải được trang (mã {r.status_code}).")
    if "html" not in r.headers.get("content-type", "html"):
        raise RuntimeError("Link này không phải trang web (HTML).")
    return text


EXT = {"image/jpeg": "jpg", "image/png": "png", "image/gif": "gif", "image/webp": "webp", "image/avif": "avif", "image/svg+xml": "svg"}


async def download_images(folder: Path, blocks: list[dict[str, Any]], referer: str) -> None:
    """Tải ảnh về thư mục bài. Ảnh không tải được thì giữ link gốc (trình duyệt tự tải khi xem)."""
    imgs = [b for b in blocks if b["t"] == "img"][:MAX_IMAGES]
    sem = asyncio.Semaphore(4)

    async def one(i: int, b: dict[str, Any], http: httpx.AsyncClient) -> None:
        async with sem:
            try:
                r = await http.get(b["url"], headers={"Referer": referer} if referer else {})
                ctype = r.headers.get("content-type", "").split(";")[0].strip()
                if r.status_code != 200 or ctype not in EXT or len(r.content) > MAX_IMAGE_BYTES:
                    return
                name = f"img{i}.{EXT[ctype]}"
                (folder / name).write_bytes(r.content)
                b["file"] = name
            except httpx.HTTPError:
                return

    async with httpx.AsyncClient(headers=UA, timeout=30, follow_redirects=True) as http:
        await asyncio.gather(*(one(i, b, http) for i, b in enumerate(imgs)))


# ---- lưu trữ ----------------------------------------------------------------------
def _path(aid: str) -> Path:
    if not ID.fullmatch(aid):
        raise HTTPException(400, "Mã bài không hợp lệ")
    return DIR / aid


def _load(aid: str) -> dict[str, Any]:
    try:
        return json.loads((_path(aid) / "article.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise HTTPException(404, "Không tìm thấy bài") from e


def _save(a: dict[str, Any]) -> None:
    f = _path(a["id"]) / "article.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
    tmp.replace(f)


def _new_id(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "bai"
    return time.strftime("%Y%m%d-%H%M%S-") + slug


# ---- dịch -------------------------------------------------------------------------
SYSTEM = (
    "Bạn là biên tập viên dịch tin công nghệ (phần cứng máy tính, GPU, CPU, AI) từ tiếng Anh sang tiếng Việt cho một trang tin Việt Nam. "
    "Dịch đầy đủ, chính xác, văn phong báo chí tự nhiên, dễ đọc; không tóm tắt, không thêm ý, không bình luận. "
    "Giữ nguyên tên sản phẩm, tên hãng, mã model, con số, đơn vị và các thuật ngữ quen dùng trong giới công nghệ Việt "
    "(GPU, CPU, VRAM, TDP, boost clock, benchmark, driver, chip, die, node, cache, PCIe, DLSS, ray tracing, leak…). "
    "Tin nhắn gồm các đoạn đánh dấu [[số]]. Trả về đúng các dấu [[số]] đó theo thứ tự, mỗi dấu theo sau là bản dịch của đoạn tương ứng; "
    "không viết gì khác ngoài các đoạn đã dịch."
)
MARK = re.compile(r"\[\[(\d+)\]\]")


def segments(a: dict[str, Any]) -> list[tuple[str, str]]:
    """[(khóa, chữ gốc)] cần dịch: tiêu đề, đoạn văn, chú thích, ô bảng có chữ."""
    segs = [("title", a["title"])] if a.get("title") else []
    for i, b in enumerate(a["blocks"]):
        if b.get("text"):
            segs.append((f"b{i}", b["text"]))
        elif b["t"] == "table":
            for r, row in enumerate(b["rows"]):
                for c, cell in enumerate(row):
                    if re.search(r"[A-Za-z]{3,}", cell):
                        segs.append((f"b{i}.{r}.{c}", cell))
    return segs


def _batches(segs: list[tuple[str, str]], limit: int) -> list[list[tuple[str, str]]]:
    out: list[list[tuple[str, str]]] = []
    cur: list[tuple[str, str]] = []
    size = 0
    for s in segs:
        if cur and size + len(s[1]) > limit:
            out.append(cur)
            cur, size = [], 0
        cur.append(s)
        size += len(s[1])
    if cur:
        out.append(cur)
    return out


@router.post("/fetch")
async def fetch(body: dict[str, Any]) -> dict[str, Any]:
    url = str(body.get("url") or "").strip()
    page = str(body.get("html") or "")
    if url and not re.match(r"https?://", url, re.I):
        url = "https://" + url
    if not page:
        if not url:
            raise HTTPException(400, "Hãy dán link bài báo")
        try:
            page = await fetch_page(url)
        except Blocked as e:
            raise HTTPException(422, {"blocked": True, "message": str(e)}) from e
        except httpx.HTTPError as e:
            raise HTTPException(400, f"Không tải được trang: {e}") from e
        except RuntimeError as e:
            raise HTTPException(400, str(e)) from e
    try:
        a = await asyncio.to_thread(extract, page[:5_000_000], url)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if body.get("title") and not a["title"]:
        a["title"] = str(body["title"])
    a.update(id=_new_id(a["title"]), created=time.time(), vi={}, model="", done=False)
    folder = _path(a["id"])
    folder.mkdir(parents=True, exist_ok=True)
    await download_images(folder, a["blocks"], a["url"])
    _save(a)
    return a


@router.get("")
async def list_articles() -> list[dict[str, Any]]:
    out = []
    for f in sorted(DIR.glob("*/article.json"), reverse=True):
        try:
            a = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"id": a["id"], "title": a.get("vi", {}).get("title") or a["title"], "url": a["url"], "site": a.get("site", ""),
                    "created": a["created"], "done": a.get("done", False), "model": a.get("model", "")})
    return out


@router.get("/{aid}")
async def get_article(aid: str) -> dict[str, Any]:
    return _load(aid)


@router.delete("/{aid}")
async def delete_article(aid: str) -> dict[str, Any]:
    p = _path(aid)
    if p.is_dir():
        await asyncio.to_thread(shutil.rmtree, p)
    return {"ok": True}


@router.get("/{aid}/img/{name}")
async def image(aid: str, name: str) -> FileResponse:
    f = _path(aid) / name
    if not IMG_NAME.fullmatch(name) or not f.is_file():
        raise HTTPException(404, "Không có ảnh")
    return FileResponse(f, headers={"Cache-Control": "max-age=86400"})


@router.post("/{aid}/run")
async def run(aid: str, body: dict[str, Any]) -> StreamingResponse:
    from . import chat

    a = _load(aid)
    model = str(body.get("model") or "")
    if not model:
        raise HTTPException(400, "Hãy chọn model dịch")
    cloud = llmcloud.is_cloud(model)
    if cloud:
        try:
            llmcloud.provider(llmcloud.split(model)[0])
        except RuntimeError as e:
            raise HTTPException(400, str(e)) from e
    else:
        chat._check_idle()
    redo = bool(body.get("redo"))

    async def gen() -> AsyncIterator[str]:
        def ev(**k: Any) -> str:
            return json.dumps(k, ensure_ascii=False) + "\n"

        try:
            if redo or a.get("model") != model:
                a["vi"], a["done"] = {}, False
            a["model"] = model
            segs = [s for s in segments(a) if s[0] not in a["vi"]]
            total = len(segments(a))
            if not cloud:
                yield ev(type="status", text="Đang nạp model…")
                ctx = await chat._prepare_model(model)
                # bản dịch tiếng Việt tốn token gấp ~2 lần bản gốc: mỗi lượt gửi phần gốc chiếm ~1/6 ngữ cảnh
                limit = max(1200, min(3500, ctx // 6 * 3))
            else:
                limit = 6000
            t0, done = time.perf_counter(), total - len(segs)
            yield ev(type="progress", done=done, total=total)
            lm, name = llmcloud.client_for(model)
            try:
                for batch in _batches(segs, limit):
                    keys = {str(n): k for n, (k, _) in enumerate(batch, 1)}
                    src = "\n\n".join(f"[[{n}]] {t}" for n, (_, t) in enumerate(batch, 1))
                    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": src}]
                    yield ev(type="status", text="Đang dịch…")
                    got: dict[str, str] = {}
                    text, emitted = "", 0

                    def ready(final: bool) -> list[tuple[str, str]]:
                        """Các đoạn đã dịch xong trong phần chữ đang nhận (đoạn cuối chỉ chắc chắn khi model viết xong)."""
                        parts = MARK.split(text)  # ["trước", "1", "dịch 1", "2", "dịch 2", ...]
                        pairs = [(parts[i], parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]
                        return pairs if final else pairs[:-1]

                    async for e in lm.stream(name, msgs, max_tokens=-1 if cloud else 8192, temperature=0.2, think=False):
                        if e.get("text"):
                            text += e["text"]
                            pairs = ready(False)
                            for n, t in pairs[emitted:]:
                                if n in keys and t:
                                    got[n] = t
                                    yield ev(type="seg", key=keys[n], text=t)
                            emitted = len(pairs)
                    pairs = ready(True)
                    for n, t in pairs[emitted:]:
                        if n in keys and t:
                            got[n] = t
                            yield ev(type="seg", key=keys[n], text=t)
                    if not got and len(batch) == 1 and text.strip() and not MARK.search(text):
                        got["1"] = text.strip()  # model bỏ dấu [[1]] khi chỉ có một đoạn
                        yield ev(type="seg", key=keys["1"], text=got["1"])
                    for n, t in got.items():
                        a["vi"][keys[n]] = t
                    done += len(got)
                    _save(a)
                    yield ev(type="progress", done=done, total=total)
            finally:
                await lm.close()
            missing = total - len(a["vi"])
            a["done"] = missing == 0
            _save(a)
            secs = time.perf_counter() - t0
            yield ev(type="done", seconds=round(secs, 1), missing=missing)
        except Exception as e:  # noqa: BLE001
            _save(a)
            yield ev(type="error", text=str(e) or type(e).__name__)

    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


# ---- xuất file HTML (mở được bằng trình duyệt hoặc Word) -------------------------------
def _img_data(folder: Path, b: dict[str, Any]) -> str:
    f = folder / b["file"] if b.get("file") else None
    if f and f.is_file():
        ext = f.suffix[1:].replace("jpg", "jpeg").replace("svg", "svg+xml")
        return f"data:image/{ext};base64," + base64.b64encode(f.read_bytes()).decode()
    return b["url"]


@router.get("/{aid}/export")
async def export(aid: str) -> Response:
    a = _load(aid)
    folder = _path(aid)
    vi, e = a.get("vi", {}), htmllib.escape
    title = vi.get("title") or a["title"]
    parts = [f"<h1>{e(title)}</h1>",
             f'<p class="src">Nguồn: <a href="{e(a["url"])}">{e(a.get("site") or a["url"])}</a></p>']
    for i, b in enumerate(a["blocks"]):
        t = vi.get(f"b{i}") or b.get("text", "")
        if b["t"] == "img":
            parts.append(f'<figure><img src="{_img_data(folder, b)}" alt="{e(b.get("alt", ""))}"></figure>')
        elif b["t"] == "h":
            parts.append(f"<h2>{e(t)}</h2>")
        elif b["t"] == "li":
            parts.append(f"<ul><li>{e(t)}</li></ul>")
        elif b["t"] == "quote":
            parts.append(f"<blockquote>{e(t)}</blockquote>")
        elif b["t"] == "cap":
            parts.append(f'<p class="cap">{e(t)}</p>')
        elif b["t"] == "table":
            rows = "".join("<tr>" + "".join(f"<td>{e(vi.get(f'b{i}.{r}.{c}') or cell)}</td>" for c, cell in enumerate(row)) + "</tr>"
                           for r, row in enumerate(b["rows"]))
            parts.append(f"<table>{rows}</table>")
        else:
            parts.append(f"<p>{e(t)}</p>")
    doc = f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>{e(title)}</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:820px;margin:30px auto;padding:0 16px;line-height:1.6;color:#1b1f27}}
img{{max-width:100%;height:auto}}figure{{margin:16px 0;text-align:center}}.cap{{font-size:.9em;color:#555;text-align:center;font-style:italic}}
.src{{color:#666;font-size:.9em}}table{{border-collapse:collapse;margin:12px 0}}td{{border:1px solid #ccc;padding:4px 8px}}
blockquote{{border-left:4px solid #ccc;margin:12px 0;padding:4px 12px;color:#444}}</style></head><body>{''.join(parts)}</body></html>"""
    name = re.sub(r"[^\w-]+", "-", aid)[:60] + ".html"
    return Response(doc, media_type="text/html; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="{name}"'})
