// Khung chat AI cho web bán hàng. Nhúng vào trang:
//   <script src="chat-widget.js" data-endpoint="/api/chat" data-title="Trợ lý mua hàng" data-greeting="…" data-contact="tel:19001234" defer></script>
// data-endpoint: đường trên backend CỦA WEB (backend giữ khóa API). Không bao giờ đặt khóa API trong file này.
(() => {
  const cfg = document.currentScript.dataset, endpoint = cfg.endpoint || "/api/chat";
  const title = cfg.title || "Trợ lý mua hàng", greeting = cfg.greeting || "Xin chào! Tôi là trợ lý AI, tôi giúp gì được cho bạn?";
  const contact = /^(tel:|https:\/\/|mailto:)/.test(cfg.contact || "") ? cfg.contact : "";
  const KEY = "aibench-webchat";
  let log = [];
  try { log = JSON.parse(sessionStorage.getItem(KEY)) || []; } catch (e) { /* trình duyệt chặn lưu trữ */ }

  const host = document.createElement("div"), root = host.attachShadow({mode: "open"});  // shadow DOM: CSS của web không ảnh hưởng khung chat
  root.innerHTML = `<style>
    :host { all: initial; } * { box-sizing: border-box; font-family: system-ui, "Segoe UI", Roboto, sans-serif; }
    .fab { position: fixed; right: 20px; bottom: 20px; width: 56px; height: 56px; border: 0; border-radius: 50%; background: #1d4ed8; color: #fff; font-size: 24px; cursor: pointer; box-shadow: 0 6px 20px rgba(0,0,0,.25); z-index: 99999; }
    .box { position: fixed; right: 20px; bottom: 88px; width: 370px; height: min(560px, calc(100vh - 110px)); display: flex; flex-direction: column; background: #fff; color: #1f2937; border-radius: 14px; box-shadow: 0 12px 40px rgba(0,0,0,.28); overflow: hidden; z-index: 99999; }
    .box[hidden] { display: none; }
    header { display: flex; align-items: center; gap: 8px; padding: 12px 14px; background: #1d4ed8; color: #fff; font-weight: 600; font-size: 15px; } header span { flex: 1; }
    header button, header a { background: rgba(255,255,255,.16); border: 0; color: #fff; border-radius: 8px; padding: 6px 10px; font-size: 13px; cursor: pointer; text-decoration: none; font-weight: 500; }
    .msgs { flex: 1; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 10px; background: #f8fafc; }
    .m { max-width: 85%; padding: 9px 12px; border-radius: 12px; font-size: 14px; line-height: 1.5; white-space: pre-wrap; overflow-wrap: anywhere; }
    .user { align-self: flex-end; background: #1d4ed8; color: #fff; } .assistant { align-self: flex-start; background: #fff; border: 1px solid #e2e8f0; }
    .err { align-self: center; color: #b91c1c; font-size: 13px; text-align: center; } .wait { color: #64748b; }
    form { display: flex; gap: 8px; padding: 10px; border-top: 1px solid #e2e8f0; }
    textarea { flex: 1; resize: none; height: 42px; padding: 10px; border: 1px solid #cbd5e1; border-radius: 10px; font-size: 16px; line-height: 1.3; color: inherit; background: #fff; }
    form button { border: 0; border-radius: 10px; padding: 0 16px; background: #1d4ed8; color: #fff; font-size: 14px; font-weight: 600; cursor: pointer; } form button:disabled { opacity: .5; }
    small { display: block; text-align: center; padding: 0 10px 8px; color: #64748b; font-size: 11.5px; }
    @media (max-width: 480px) { .box { right: 0; left: 0; bottom: 0; width: auto; height: 100%; height: 100dvh; border-radius: 0; } .fab.open { display: none; } }
  </style>
  <button class="fab" aria-label="Mở khung chat">💬</button>
  <div class="box" role="dialog" hidden><header><span></span><a hidden>Gặp nhân viên</a><button class="new">Chat mới</button><button class="x" aria-label="Đóng">✕</button></header>
    <div class="msgs" aria-live="polite"></div>
    <form><textarea placeholder="Nhập câu hỏi…" aria-label="Câu hỏi" maxlength="8000"></textarea><button>Gửi</button></form>
    <small>AI trả lời tự động, có thể sai. Hãy hỏi nhân viên trước khi quyết định.</small></div>`;
  const q = s => root.querySelector(s), box = q(".box"), msgs = q(".msgs"), input = q("textarea"), send = q("form button");
  q("header span").textContent = title;
  if (contact) { const a = q("header a"); a.href = contact; a.hidden = false; }

  const show = (role, text) => {   // textContent: chữ của AI không bao giờ được chạy như HTML
    const d = document.createElement("div"); d.className = "m " + role; d.textContent = text; msgs.append(d); msgs.scrollTop = msgs.scrollHeight; return d;
  };
  const clean = s => s.replace(/\*\*(.+?)\*\*/g, "$1").replace(/^#+\s*/gm, "").replace(/^\s*[*-]\s+/gm, "• ");
  const save = () => { try { sessionStorage.setItem(KEY, JSON.stringify(log.slice(-30))); } catch (e) { /* bỏ qua */ } };
  const paint = () => { msgs.replaceChildren(); show("assistant", greeting); log.forEach(m => show(m.role, m.role === "assistant" ? clean(m.content) : m.content)); };
  const toggle = on => { box.hidden = !on; q(".fab").classList.toggle("open", on); if (on) { msgs.scrollTop = msgs.scrollHeight; input.focus(); } };

  let ctl = null;
  async function ask(text) {
    const asked = {role: "user", content: text}, mine = ctl = new AbortController();
    log.push(asked); show("user", text); send.disabled = true;
    const el = show("assistant", "Đang trả lời…"); el.classList.add("wait");
    let full = "", error = "", ended = false;
    try {
      const r = await fetch(endpoint, {method: "POST", headers: {"Content-Type": "application/json"}, signal: mine.signal,
        body: JSON.stringify({messages: log.slice(-13)})});
      if (!r.ok) throw new Error(((await r.json().catch(() => ({}))).error || {}).message || "Chưa trả lời được, hãy thử lại sau nhé.");
      const rd = r.body.getReader(), dec = new TextDecoder(); let buf = "";
      for (;;) {
        const {done, value} = await rd.read(); if (done) break;
        buf += dec.decode(value, {stream: true});
        const lines = buf.split("\n"); buf = lines.pop();
        for (const ln of lines) {
          if (!ln.startsWith("data: ")) continue;
          if (ln.includes("[DONE]")) { ended = true; continue; }
          const o = JSON.parse(ln.slice(6));
          if (o.error) throw new Error(o.error.message);
          const piece = o.choices?.[0]?.delta?.content;
          if (piece) { full += piece; el.classList.remove("wait"); el.textContent = clean(full); msgs.scrollTop = msgs.scrollHeight; }
        }
      }
      if (!ended || !full) throw new Error("Kết nối bị ngắt giữa chừng, hãy thử lại nhé.");
    } catch (e) { if (mine.signal.aborted) return; error = e instanceof TypeError ? "Không kết nối được, hãy kiểm tra mạng rồi thử lại." : e.message; }
    if (error) { el.remove(); log.pop(); show("err", error); input.value = input.value || text; }   // trả câu hỏi lại ô nhập để gửi lại
    else log.push({role: "assistant", content: full});
    save(); send.disabled = false; input.focus();
  }
  q(".fab").onclick = () => toggle(box.hidden); q(".x").onclick = () => toggle(false);
  q(".new").onclick = () => { if (ctl) ctl.abort(); log = []; save(); paint(); send.disabled = false; input.focus(); };
  q("form").onsubmit = e => { e.preventDefault(); const v = input.value.trim(); if (v && !send.disabled) { input.value = ""; ask(v); } };
  input.onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); q("form").requestSubmit(); } };
  root.addEventListener("keydown", e => { if (e.key === "Escape") toggle(false); });
  paint();
  const mount = () => document.body.append(host);
  if (document.body) mount(); else addEventListener("DOMContentLoaded", mount);
})();
