// Backend mẫu (Node 20.12 trở lên, không cần cài thư viện):  node server.mjs
// Trình duyệt → /api/chat (file này, giữ khóa) → AI Bench. Trình duyệt không bao giờ thấy khóa.
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

const here = p => fileURLToPath(new URL(p, import.meta.url));
if (existsSync(here(".env"))) process.loadEnvFile(here(".env"));
const { AIBENCH_URL, AIBENCH_KEY, PORT = 3000, TRUST_PROXY } = process.env;
if (!AIBENCH_URL || !AIBENCH_KEY) { console.error("Thiếu AIBENCH_URL hoặc AIBENCH_KEY trong .env"); process.exit(1); }

// SỬA Ở ĐÂY: tìm sản phẩm liên quan tới câu hỏi trong cơ sở dữ liệu của web, trả về dạng chữ (tối đa 12.000 ký tự).
// Chỉ đưa thông tin khách nào cũng được xem. Để trống thì AI chỉ trò chuyện chung, không biết giá hay tồn kho.
async function productInfo(question) {
  return "";   // vd. "Áo thun A: 199.000đ, còn hàng size M, L\nBalo B: 450.000đ, hết hàng"
}

const hits = new Map();   // IP → thời điểm các lần gọi trong phút: chặn người xóa cookie để hỏi tiếp
setInterval(() => { for (const [ip, t] of hits) if (Date.now() - t.at(-1) > 60000) hits.delete(ip); }, 60000).unref();
function tooFast(ip, max = 20) {
  const t = (hits.get(ip) || []).filter(x => Date.now() - x < 60000);
  if (t.length >= max) return true;
  t.push(Date.now()); hits.set(ip, t); return false;
}
const fail = (res, status, message) => { res.writeHead(status, { "Content-Type": "application/json; charset=utf-8" }).end(JSON.stringify({ error: { message } })); };

async function chat(req, res) {
  // Nếu web đứng sau proxy của bạn (nginx, Cloudflare…), đặt TRUST_PROXY=1 để lấy IP thật của khách.
  const ip = (TRUST_PROXY && req.headers["x-forwarded-for"]?.split(",").at(-1).trim()) || req.socket.remoteAddress;
  if (!(req.headers["content-type"] || "").startsWith("application/json")) return fail(res, 415, "Yêu cầu không hợp lệ.");
  if (tooFast(ip)) return fail(res, 429, "Bạn hỏi hơi nhanh, hãy đợi một chút nhé.");
  let raw = "", body;
  req.setEncoding("utf8");
  for await (const c of req) { raw += c; if (raw.length > 200000) return fail(res, 413, "Nội dung quá dài."); }
  try { body = JSON.parse(raw); } catch { return fail(res, 400, "Yêu cầu không hợp lệ."); }
  // Chỉ nhận tin của khách và của AI: không cho trình duyệt tự gửi tin "system".
  const talk = (Array.isArray(body?.messages) ? body.messages : []).filter(m => ["user", "assistant"].includes(m?.role) && typeof m.content === "string")
    .map(m => ({ role: m.role, content: m.content })).slice(-13);
  if (talk.at(-1)?.role !== "user") return fail(res, 400, "Hãy nhập câu hỏi.");

  let visitor = /(?:^|;\s*)chat_id=([\w-]{36})(?:;|$)/.exec(req.headers.cookie || "")?.[1];   // mã ẩn danh của khách
  if (!visitor) { visitor = randomUUID(); res.setHeader("Set-Cookie", `chat_id=${visitor}; Path=/; Max-Age=31536000; HttpOnly; SameSite=Lax`); }

  const stop = new AbortController();
  res.on("close", () => stop.abort());   // khách đóng trang: ngừng sinh câu trả lời
  try {
    const info = await productInfo(talk.at(-1).content);
    const up = await fetch(`${AIBENCH_URL}/v1/chat/completions`, {
      method: "POST", signal: stop.signal, headers: { "Content-Type": "application/json", Authorization: `Bearer ${AIBENCH_KEY}` },
      body: JSON.stringify({ model: "aibench-chat", stream: true, user: visitor, messages: [...(info ? [{ role: "system", content: info }] : []), ...talk] }),
    });
    if (!up.ok) {
      const e = (await up.json().catch(() => ({}))).error || {};
      console.error("AI Bench", up.status, e.code, e.message);
      const forVisitor = up.status === 429 || up.status === 503 || e.code === "message_too_long";
      return fail(res, forVisitor ? up.status : 502, forVisitor && e.message ? e.message : "Trợ lý AI đang tạm nghỉ, hãy thử lại sau nhé.");
    }
    res.writeHead(200, { "Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-store", "X-Accel-Buffering": "no" });
    for await (const chunk of up.body) res.write(chunk);
    res.end();
  } catch (e) {
    if (stop.signal.aborted) return;
    console.error("AI Bench", e.message);
    if (res.headersSent) res.end(); else fail(res, 502, "Trợ lý AI đang tạm nghỉ, hãy thử lại sau nhé.");
  }
}

const FILES = { "/": ["index.html", "text/html"], "/chat-widget.js": ["chat-widget.js", "text/javascript"] };
createServer(async (req, res) => {
  const path = req.url.split("?")[0], f = FILES[path];
  if (req.method === "POST" && path === "/api/chat") return chat(req, res).catch(() => res.destroy());
  if (req.method !== "GET" || !f) return res.writeHead(404).end();
  res.writeHead(200, { "Content-Type": f[1] + "; charset=utf-8" }).end(await readFile(here("public/" + f[0])));
}).listen(PORT, () => console.log(`Web mẫu: http://localhost:${PORT}`));
