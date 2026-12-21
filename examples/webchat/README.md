# Nhúng chat AI vào web bán hàng

```
Khách mua hàng → web → backend của web (giữ khóa) → AI Bench → model do chủ máy chủ chọn
```

**Không đặt khóa API trong JavaScript của trang web**: ai mở trang cũng lấy được khóa. Mọi câu hỏi phải đi qua backend.

## Chạy thử (Node 20.12 trở lên)

1. Chép `.env.example` thành `.env`, điền khóa `aib_…` do chủ máy chủ gửi.
2. Chạy `node server.mjs`, mở http://localhost:3000 rồi bấm 💬.

Đưa vào web thật: chuyển hàm `chat` trong `server.mjs` vào backend của bạn, chép `public/chat-widget.js` vào web và thêm dòng:

```html
<script src="/chat-widget.js" data-endpoint="/api/chat" data-title="Trợ lý mua hàng"
        data-greeting="Xin chào! Bạn cần tìm gì?" data-contact="tel:19001234"></script>
```

`data-contact` (`tel:`, `mailto:` hoặc `https://`) hiện nút **Gặp nhân viên**. Backend viết bằng PHP, .NET, Java… thì gọi API như dưới.

## API

`POST https://ai.congty.vn/v1/chat/completions`, header `Authorization: Bearer <khóa>`:

```json
{
  "user": "ma-an-danh-cua-khach",
  "stream": true,
  "messages": [
    {"role": "system", "content": "Áo thun A: 199.000đ, còn size M, L"},
    {"role": "user", "content": "Áo thun A còn size L không?"}
  ]
}
```

| Trường | Ý nghĩa |
|---|---|
| `user` | **Bắt buộc.** Mã ngẫu nhiên của từng khách (vd. UUID trong cookie), để giới hạn riêng từng người. Không gửi email, số điện thoại. |
| `messages` | Cuộc trò chuyện, tin cuối phải là của khách. Máy chủ dùng tối đa 12 tin cũ gần nhất. Chỉ nhận chữ. |
| `role: system` | Tùy chọn: thông tin sản phẩm, giá, tồn kho liên quan (tối đa 12.000 ký tự). Phải do backend tạo, không nhận từ trình duyệt. |
| `stream` | `true`: trả lời dần từng chữ (SSE); `false`: trả một lần. |

`model`, `temperature`, `max_tokens`, `tools`… có gửi cũng bị bỏ qua: máy chủ quyết định. Thư viện `openai` dùng được, đặt
`base_url` là `https://ai.congty.vn/v1` và `model` là `aibench-chat`.

### Lỗi

`{"error": {"code": "…", "message": "…"}}`. Khi stream, lỗi giữa chừng nằm trong một dòng `data: {"error": …}`.

| HTTP | `code` | Nên làm |
|---|---|---|
| 401 | `invalid_api_key` | Khóa sai hoặc đã bị thu hồi. Đừng hiện cho khách. |
| 400 | `message_too_long` | Hiện `message` cho khách. |
| 400 | `user_required`, `context_too_long`, `bad_role`… | Lỗi lập trình, sửa ở backend. |
| 429 | `visitor_rate_limit`, `visitor_daily_limit`, `site_daily_limit` | Hiện `message` cho khách. |
| 503 | `chat_busy`, `server_queue`, `server_busy`, `model_unavailable`… | Hiện `message`, mời khách gặp nhân viên. |

Câu trả lời có thể phải chờ: đặt timeout khoảng 120 giây.

## Trước khi mở cho khách

- Giới hạn theo IP ở backend (mẫu đã có, trong bộ nhớ của một tiến trình). Đứng sau proxy thì đặt `TRUST_PROXY=1`. Nếu bị spam nhiều, thêm CAPTCHA.
- Hiện câu trả lời bằng `textContent`, không chèn thẳng thành HTML.
- Giữ dòng báo "AI trả lời tự động" và nút gặp nhân viên. AI vẫn có thể trả lời sai: giá và đơn hàng phải lấy từ hệ thống của web.
- Báo cho khách biết nội dung chat được gửi tới máy chủ AI.
