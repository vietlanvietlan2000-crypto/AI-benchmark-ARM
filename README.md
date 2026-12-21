# AI Bench Spark

Phiên bản của AI Bench dành cho **RTX Spark – Windows 11 on ARM**, chạy model AI bằng **Ollama** (mặc định) hoặc
**LM Studio** – chọn lúc cài, đổi được trong app.
Gồm đủ các tính năng của AI Bench: benchmark GPU, benchmark phân tích hình ảnh, phân tích hóa đơn, và chatbot hỏi đáp
tài liệu (RAG: OCR, trích dẫn trang, tô vàng trên trang gốc, lịch sử hội thoại, xuất Excel, tìm kiếm internet).

Khác với AI Bench (LM Studio, Windows x64):

| | AI Bench | AI Bench Spark |
|---|---|---|
| Nền chạy model | LM Studio hoặc Ollama (mặc định LM Studio) | **Ollama** (mặc định) hoặc LM Studio |
| Máy | Windows x64, card NVIDIA rời | **Windows 11 ARM64** (RTX Spark), vẫn chạy được trên x64 |
| Python | x64 | **ARM64 gốc** (trình cài tự chọn, không chạy giả lập) |
| Bộ nhớ GPU | VRAM riêng | **Bộ nhớ chung** CPU–GPU: app tính ~75% RAM cho model |
| Dò vị trí chữ trên trang scan | RapidOCR | **Windows OCR** có sẵn trong Windows (chạy gốc ARM64, ~0,2 giây/trang) |
| Model OCR | chandra-ocr-2 | `qwen3-vl:*-instruct` của Ollama |
| Cổng giao diện | 8765 | **8770** (chạy song song được với AI Bench) |

## Cài đặt

Mở **PowerShell** và dán lệnh sau:

```powershell
irm https://raw.githubusercontent.com/vietlanvietlan2000-crypto/AI-benchmark-ARM/main/install.ps1 | iex
```

| Bước | Việc làm |
|---|---|
| Tải về | Nhận biết CPU ARM64 / x64, chọn thư mục cài, tải mã nguồn, cài `uv`, **Python ARM64** và thư viện |
| Chọn runtime | Quét máy tìm Ollama / LM Studio đã cài sẵn rồi gợi ý dùng luôn bên đã có; Ollama (mặc định) hoặc LM Studio, lưu ở `runtime.json` |
| 1. Phần cứng | CPU, GPU, bộ nhớ (riêng hay dùng chung), dung lượng trống từng ổ |
| 2. Phần mềm | Driver NVIDIA và runtime đã chọn (thiếu thì hỏi rồi cài bằng `winget`), mở server |
| 3. Nơi lưu model | Đổi thư mục model của runtime sang ổ khác khi ổ hiện tại sắp đầy (Ollama: biến `OLLAMA_MODELS`) |
| 4. Model | Gợi ý model hợp với bộ nhớ máy (Ollama: **bộ ba** trả lời / lập chỉ mục / OCR, tải bằng `ollama pull`; LM Studio: `lms get`) |
| 5. Hoàn tất | Tạo lối tắt "AI Bench Spark" ngoài Desktop, mở ứng dụng |

Chạy lại lệnh trên để cập nhật bản mới (kết quả, tài liệu, chỉ mục và lịch sử chat được giữ nguyên).
Chạy lại riêng phần kiểm tra máy và tải model: `uv run python -m aibench setup` (thêm `--lang en` để dùng tiếng Anh).
Chọn sẵn runtime: thêm `--runtime ollama` / `--runtime lmstudio` vào lệnh setup, hoặc đặt `$env:AIBENCH_RUNTIME` trước khi cài.
Danh sách model gợi ý: `aibench/catalog_ollama.json` (Ollama) và `aibench/catalog.json` (LM Studio). Driver NVIDIA cho Windows on ARM cần tự cài tại https://www.nvidia.com/drivers.

**Máy chặn chạy script** (lỗi *PowerShell requires an execution policy in [Unrestricted, RemoteSigned, Bypass] to run uv*): trình cài đặt
tự xử lý, không phải gõ thêm lệnh nào. Script của `uv` chạy trong một tiến trình con được phép chạy script; thiết lập của Windows giữ
nguyên. Nếu vẫn bị chặn, trình cài đặt tải thẳng `uv.exe` chính thức (từ máy chủ của `uv`, rồi GitHub) và kiểm tra mã SHA-256.

**Nhận ra Ollama / LM Studio đã cài sẵn** (`aibench/detect.py`): để không cài runtime lần thứ hai, trình cài đặt và app
tìm theo nhiều nguồn: PATH (cả PATH mới lưu trong registry, khi vừa cài mà cửa sổ chưa mở lại), thư mục cài mặc định và
thư mục cùng tên ở gốc mọi ổ đĩa, danh sách *Apps & features* của Windows, file LM Studio tự ghi nơi cài, tiến trình đang
chạy và server đang mở cổng (Ollama 11434, LM Studio 1234; có server là dùng được, kể cả chạy trong Docker / WSL / bản
portable). Lần cài đầu, runtime mặc định là bên đã có trên máy (có cả hai thì ưu tiên Ollama); nếu chọn bên chưa có,
trình cài đặt hỏi lại trước khi cài. Xem nhanh kết quả quét: `uv run python -m aibench detect` (thêm `--json` để xem chi tiết).

**Windows on ARM – cần biết:**
- Mọi thư viện Python đều có bản ARM64 gốc (numpy, lxml, pillow, pypdfium2, pydantic…), trừ RapidOCR (thiếu `pyclipper`)
  nên bản này dùng **Windows OCR** thay thế. Windows OCR đọc theo ngôn ngữ đã cài trong Windows; thiếu gói tiếng Việt thì
  đọc mất dấu, app vẫn so khớp được vì so khớp bỏ dấu.
- **GPU:** runtime (Ollama hoặc LM Studio) phải hỗ trợ GPU NVIDIA trên Windows ARM64 thì model mới chạy bằng GPU. Thanh
  trạng thái hiện rõ "⚡ Chạy bằng GPU" hay "🐢 Chạy bằng CPU", nên biết ngay sau lần chạy đầu tiên. Nếu LM Studio báo chạy
  bằng CPU, hãy chuyển sang Ollama.
- **Bộ nhớ chung:** `nvidia-smi` trên GPU tích hợp không báo VRAM riêng; app lấy RAM hệ thống làm bộ nhớ GPU và chỉ tính
  ~75% cho model (phần còn lại cho Windows và ứng dụng khác).

## Chạy

- **Giao diện web:** bấm đúp `run.bat` (hoặc lối tắt ngoài Desktop). Cửa sổ dòng lệnh hiện tiến trình 3 bước: kiểm tra môi trường
  Python (lần đầu phải tải thư viện, có thể mất vài phút), nạp ứng dụng, khởi động máy chủ web; xong hết mới tự mở trình duyệt tại
  http://127.0.0.1:8770. Giữ cửa sổ đó mở trong khi dùng; bấm `run.bat` lần nữa khi app đang chạy thì chỉ mở lại trình duyệt.
  Chạy tay: `uv run python -m aibench serve --open`.
- **Dòng lệnh:**

```
uv run python -m aibench models
uv run python -m aibench modules
uv run python -m aibench run gpu_benchmark -p model=gpt-oss:20b -p runs=3
uv run python -m aibench run vision_benchmark -p model=gemma3:12b
```

Nếu server chưa chạy: bấm nút "Khởi động server" trên giao diện, hoặc mở ứng dụng Ollama / chạy `lms server start`.
Tải model: `ollama pull <tên>` (danh sách tại https://ollama.com/library), hoặc trong LM Studio.

### Chọn runtime: Ollama hay LM Studio

Ô chọn runtime nằm trên thanh trạng thái. Đổi runtime thì model đang nạp của runtime cũ được gỡ khỏi bộ nhớ; danh sách
model, thư mục model và hướng dẫn trên giao diện đổi theo. Chatbot: tên model embedding mỗi runtime khác nhau, nên sau khi
đổi hãy chọn model embedding của runtime mới rồi bấm "Cập nhật chỉ mục". Mỗi kết quả benchmark ghi runtime đã dùng (Lịch sử,
bảng so sánh). Biến môi trường `AIBENCH_RUNTIME=ollama|lmstudio` ghi đè lựa chọn.

Kết quả mỗi lần chạy lưu thành file JSON trong `results/` và hiện ở mục Lịch sử.

**Ngữ cảnh khi đo (Ollama):** benchmark nạp model với ngữ cảnh 8.192 token (`num_ctx`) để các lần đo so sánh được với nhau.
Bài "Song song ×N" chỉ chạy song song thật khi Ollama cho phép nhiều yêu cầu cùng lúc (biến môi trường `OLLAMA_NUM_PARALLEL`);
nếu không, các yêu cầu xếp hàng và tổng tốc độ không cao hơn chạy đơn.

## Lưu kết quả lên Google Drive

Kết quả vẫn nằm trong thư mục `results/` trên máy. Ở mục Lịch sử có thêm:

- **☁ Đẩy lên cloud:** chép lên thư mục Google Drive các kết quả đang tick; không tick dòng nào thì chép mọi kết quả đang hiện
  theo bộ lọc. Kết quả đã có trên cloud và giống hệt thì bỏ qua. Dòng đã có trên cloud mang dấu ☁.
- **⤓ Lấy từ cloud:** chép về `results/` các kết quả trên cloud mà máy chưa có (không ghi đè kết quả trên máy).

**Cài một lần** (bấm **⚙ Cài đặt cloud** để xem hướng dẫn ngay trên giao diện):

1. Bấm **Sao chép script**, mở https://script.google.com bằng tài khoản Google có quyền sửa thư mục Drive, tạo dự án mới,
   xóa nội dung có sẵn, dán script vào và bấm Lưu. Script (`aibench/cloud_script.gs`) đã điền sẵn thư mục Drive và khóa bí mật của máy.
2. **Triển khai → Tùy chọn triển khai mới → Ứng dụng web**; Thực thi với tư cách: **Tôi**; Người có quyền truy cập: **Bất kỳ ai**.
   Bấm Triển khai và cho phép quyền Google Drive.
3. Chép **URL ứng dụng web** (`https://script.google.com/macros/s/…/exec`) dán vào ô trong AI Bench Spark, bấm **Lưu**.

Link script và khóa lưu trong `cloud.json` (không đưa lên GitHub). Không có khóa thì không ai đọc/ghi được dù biết link.
Máy khác muốn dùng chung thư mục: chép `cloud.json` sang, hoặc cài thêm một script cho máy đó.
Thư mục Drive đặt trong `aibench/cloud.py` (`FOLDER_ID`).

## Điện năng tiêu thụ

Mọi chức năng đều đo lượng điện GPU tiêu thụ (Wh), tính bằng cách cộng dồn công suất × thời gian từ các mẫu
`nvidia-smi` lấy mỗi 0,5 giây:

| Chức năng | Chỉ số điện |
|---|---|
| Mọi module (tự động) | Điện GPU tiêu thụ cả lần chạy, kể cả lúc nạp model |
| Benchmark GPU | Điện từng kịch bản, điện mỗi 1.000 token |
| Benchmark hình ảnh | Điện từng độ phân giải, điện mỗi ảnh |
| Phân tích hóa đơn | Điện từng hóa đơn (ghi dưới mỗi ảnh), điện trung bình mỗi hóa đơn |

Thanh trên cùng của giao diện hiện công suất GPU tức thời (W). Module mới tự có chỉ số "cả lần chạy";
muốn đo riêng một đoạn thì dùng `mark = ctx.gpu.mark()` rồi `ctx.gpu.energy_wh(mark)`.

Đây chỉ là điện của card đồ họa, **không gồm CPU, màn hình và phần còn lại của máy**. 1.000 Wh = 1 kWh = 1 số điện.

## Benchmark GPU đo những gì

| Kịch bản | Mục đích |
|---|---|
| Sinh ngắn | Tốc độ sinh (tok/s) và độ trễ token đầu tiên (TTFT) |
| Ngữ cảnh dài | Tốc độ GPU đọc prompt ~2700 token |
| Sinh dài | Tốc độ khi chạy ổn định, kèm % GPU, nhiệt độ, công suất |
| Song song ×N | Tổng thông lượng khi nhiều yêu cầu chạy cùng lúc |

**Điểm tổng** = 10 × trung bình nhân của (tok/s sinh ngắn, tok/s sinh dài, tok/s song song, tok/s đọc prompt ÷ 10).
Điểm chỉ so sánh được giữa các lần chạy **cùng model, cùng tham số**.

Lưu ý khi đọc số:
- Tốc độ đọc prompt là xấp xỉ (số token prompt ÷ TTFT).
- Thời gian nạp model chỉ đo khi model chưa nạp sẵn lúc bấm Chạy.
- Với model "suy nghĩ" (gpt-oss, qwen), token suy nghĩ cũng được tính là token sinh ra.
- Model lớn hơn bộ nhớ GPU sẽ có một phần chạy bằng CPU và chậm hẳn — thanh trạng thái báo "Chạy bằng GPU" hay không.

## Benchmark phân tích hình ảnh đo những gì

Phần mềm tự vẽ ảnh test vuông ở nhiều độ phân giải (mặc định 448, 896, 1344, 2048 px) và gửi tới model thị giác.
Mỗi ảnh có nội dung ngẫu nhiên đã biết đáp án, nên chấm được cả tốc độ lẫn độ chính xác:

| Trong ảnh | Model phải làm | Kiểm tra |
|---|---|---|
| 3–8 hình tròn màu | Đếm số hình | Khả năng nhận biết vật thể |
| Mã lớn 6 ký tự | Đọc lại mã | Đọc chữ (OCR) |
| Dãy 5 chữ số nhỏ ở đáy ảnh | Đọc lại dãy số | Nhìn chi tiết nhỏ |

Kết quả gồm: số ảnh/phút, thời gian tới token đầu (gồm thời gian mã hoá ảnh), số token mỗi ảnh chiếm,
tỉ lệ đúng từng loại câu hỏi, VRAM, nhiệt độ, công suất.

**Điểm tổng** = số ảnh/phút × tỉ lệ trả lời đúng.

Trên giao diện, từng ảnh hiện ra ngay lúc AI đang xem, kèm câu trả lời của AI so với đáp án (✓/✗).
Các ảnh này được lưu cùng kết quả nên xem lại được trong Lịch sử; bấm vào ảnh để phóng to.
Module khác cũng dùng được cơ chế này: gọi `ctx.show(...)` khi đang chạy và trả về `images` trong kết quả.

Lưu ý: tốc độ phụ thuộc nhiều vào việc model có "suy nghĩ" trước khi trả lời hay không, nên chỉ so sánh
giữa các GPU khi dùng cùng model. Ảnh test là ảnh tổng hợp đơn giản, không đại diện cho ảnh y tế thật.

## Phân tích hóa đơn bán lẻ

| | Thư mục |
|---|---|
| Hóa đơn: ảnh (jpg, png, webp, bmp, tif, gif) hoặc PDF | `Invoice_Ana/Raw_invoice` |
| File Excel mẫu (dùng file `.xlsx` đầu tiên, dòng 1 là tiêu đề cột) | `Invoice_Ana/Template invoice` |
| File kết quả `Thong ke hoa don <ngày-giờ>.xlsx` | `Invoice_Ana/Ket qua` |

Chọn "Phân tích hóa đơn bán lẻ" trên giao diện rồi bấm Chạy. Ô "Số lượng hóa đơn cần chạy" giới hạn số hóa đơn
(0 = tất cả, theo thứ tự tên file); các nút "Chạy 10 / 20 / 30 hóa đơn" điền số và chạy luôn. Hoặc dùng dòng lệnh
(thêm `-p limit=10` để giới hạn):

```
uv run python -m aibench run invoice_analysis -p model=gemma3:27b
```

**Hóa đơn PDF:** mỗi file PDF là 1 hóa đơn. Các trang được chuyển thành ảnh (cạnh dài ~2.048 px) và gửi cùng lúc cho model,
tối đa 4 trang đầu (hóa đơn dài hơn thì bỏ phần sau, nhật ký có ghi). PDF có lớp chữ (hóa đơn điện tử xuất từ phần mềm)
thì chữ đó được gửi kèm để model đối chiếu số hóa đơn, mã số thuế, số tiền – chính xác hơn chỉ đọc ảnh; PDF scan chỉ có
ảnh. Thẻ kết quả hiện trang đầu kèm số trang và có lớp chữ hay không. PDF hỏng hoặc có mật khẩu được báo lỗi riêng,
không làm dừng cả lô.

Model thị giác đọc từng hóa đơn và trả về JSON; phần mềm hiện bảng thống kê lên màn hình và ghi đúng bảng đó
vào bản sao của file mẫu. Mỗi dòng hàng hóa là 1 dòng; thông tin chung của hóa đơn lặp lại ở từng dòng.
Mỗi lần chạy tạo 1 file Excel mới, không ghi đè file cũ.

Thứ tự cột ghi ra cố định theo file mẫu hiện tại (A→R: mã hóa đơn, bên bán, bên mua, hình thức thanh toán,
dòng hàng, tổng tiền bằng chữ). Nếu đổi thứ tự cột trong file mẫu thì phải sửa `to_rows()` trong
`aibench/modules/invoice_analysis.py`.

**Phải kiểm tra lại kết quả.** Chữ in và con dấu đọc khá đúng, nhưng chữ viết tay vẫn sai đáng kể,
nhất là với model nhỏ. Ảnh chụp/scan càng nét thì càng đúng.

## Chatbot hỏi đáp tài liệu

Bấm **Chatbot** trên thanh đầu của giao diện.

1. Bỏ tài liệu vào thư mục `Tai_lieu/`, chia thư mục con tùy ý (ví dụ `Nhan su/`, `San pham/May X5/`).
   Đọc được: `.pdf` (có chữ hoặc bản scan), `.docx`, `.xlsx`, `.txt`, `.md`, `.csv` và file ảnh `.jpg`, `.png`, `.webp`, `.bmp`, `.tif`.
   Thư mục `Tai_lieu/Vi du/` là bộ tài liệu giả lập để thử, xóa đi khi dùng thật.
2. Chọn model lập chỉ mục (embedding) và model OCR, rồi bấm **Cập nhật chỉ mục**.
3. Chọn model trả lời và đặt câu hỏi.

**Lập chỉ mục gồm 5 bước** (giao diện hiện bước đang chạy, có nút **Dừng**):

| Bước | Việc làm |
|---|---|
| 1. Tiếp nhận | Quét thư mục; chỉ xử lý file mới hoặc đã sửa (đổi model embedding thì làm lại tất cả) |
| 2. Lấy chữ | PDF có chữ, Word, Excel, txt/md/csv: đọc thẳng. Trang PDF scan và file ảnh: OCR bằng model thị giác của Ollama |
| 3. Cắt đoạn | Chia thành đoạn khoảng 900 ký tự, ghi đoạn nằm ở trang / mục / sheet nào |
| 4. Vector hóa | Model embedding của Ollama đổi mỗi đoạn thành vector (`/api/embed`) |
| 5. Lưu trữ | Ghi vào cơ sở dữ liệu SQLite `rag_index/index.db`, từng tài liệu một |

- **OCR:** dùng model thị giác **bản `-instruct`**, ví dụ `qwen3-vl:8b-instruct` hoặc `qwen3-vl:2b-instruct` (máy ít bộ nhớ).
  Tag mặc định `qwen3-vl:2b` là bản *thinking*: nó chỉ suy nghĩ mà không chép chữ ra, app sẽ báo lỗi kèm hướng dẫn.
  Trong lúc OCR, các model khác được gỡ để nhường bộ nhớ; OCR xong thì gỡ model OCR rồi mới nạp model embedding.
- **Kết quả OCR được lưu lại** theo nội dung file: đổi model embedding hay lập lại chỉ mục không phải OCR lại.
- Chọn "Không OCR" thì trang scan bị bỏ qua; tài liệu đó hiện dấu ⚠ kèm số trang chưa OCR.
- Nút **↻** cạnh mỗi tài liệu: đọc, OCR và lập chỉ mục lại riêng tài liệu đó (khi bị lỗi hoặc OCR sai), các tài liệu khác giữ nguyên. Tài liệu đọc lỗi lần trước cũng được tự đọc lại khi bấm "Cập nhật chỉ mục".
- Khi đang lập chỉ mục thì không chat và không chạy benchmark được (cùng dùng GPU).

**Trò chuyện tự nhiên.** Trước khi tra cứu, chatbot phân loại tin nhắn: câu chào hỏi, cảm ơn, hỏi "bạn làm được gì", hay yêu cầu
tóm tắt / dịch / lập bảng từ câu trả lời trước thì đáp lại ngay, không tra tài liệu (dưới câu trả lời ghi "💬 Trò chuyện").
Câu hỏi nối tiếp như "còn thai sản thì sao?" được viết lại thành câu tìm kiếm đầy đủ.

**Tìm bằng hai ngôn ngữ.** Câu tìm kiếm được dịch thêm sang tiếng Anh theo thuật ngữ kỹ thuật, giữ nguyên mã thiết bị và con số;
mỗi câu tự xếp hạng tài liệu rồi trộn thứ hạng, nên datasheet tiếng Anh không bị tài liệu tiếng Việt cùng chủ đề lấn át.

**Trích dẫn nguồn và tô vàng.** Mỗi ý trong câu trả lời có số nguồn `[2]`; bấm vào để mở khung xem tài liệu.
- **PDF và file ảnh** mở ở tab **📄 Trang gốc**: hiện đúng trang AI đã dùng, chỗ AI lấy thông tin được **tô vàng** trên trang.
  - PDF có chữ: vị trí lấy chính xác từ lớp chữ của PDF.
  - Trang scan / ảnh: **Windows OCR** dò vị trí từng dòng / ô chữ trên ảnh trang (khoảng 0,2 giây mỗi trang, lưu lại để lần sau
    mở ngay), rồi tô đúng các ô khớp câu trả lời. Dùng được với mọi model OCR của Ollama.
  - Tô theo độ phủ: dòng khớp nhất trước, rồi thêm các dòng mang thêm số liệu / từ mới của câu trả lời; không tô các hàng na ná nhau.
  - AI tóm tắt / diễn đạt lại nên không dòng nào khớp rõ: tô tối đa 3 dòng gần nhất và ghi chú rõ là gần đúng.
- Tab **📝 Văn bản** (và Word, Excel, Markdown, txt): chữ đã trích, đoạn được trích dẫn có nền vàng.

**Lịch sử trò chuyện.** Tự lưu sau mỗi câu trả lời vào `chat_history/chats.db` (không đưa lên GitHub). Cột "Lịch sử trò chuyện"
cho xem lại, chat tiếp, tìm trong tên lẫn nội dung, ✎ đổi tên, 🗑 xóa; mở lại app thì cuộc trò chuyện đang dở được mở lại.

**Bảng, Excel, biểu đồ.** "Lập bảng…" → bảng kèm nút **Xuất Excel**; "vẽ biểu đồ cột / đường / tròn…" → biểu đồ kèm
**Xuất Excel (kèm biểu đồ)**.

**Tìm kiếm qua internet.** Tick "Tìm kiếm qua internet" thì câu hỏi được gửi tới máy tìm kiếm (`ddgs`, không cần khóa API),
AI đọc vài trang kết quả đầu và trả lời kèm link nguồn. Mặc định tắt vì câu hỏi sẽ rời khỏi máy.

**Chọn model theo bộ nhớ.** Đầu thẻ Chatbot có ô **💡 Gợi ý cho máy này**: đề xuất bộ ba model trả lời / lập chỉ mục / OCR
trong các model đã tải, nút **Dùng gợi ý này** chọn cả ba. Mỗi model trong ô chọn có nhãn ✓ vừa máy / △ vừa sát / ✗ quá lớn.
Model trả lời và model lập chỉ mục chạy **cùng lúc** nên được tính chung bộ nhớ; model OCR chạy **một mình**.
Bảng tham khảo (tag mặc định trên thư viện Ollama, bản Q4; "bộ nhớ" = VRAM của card rời, hoặc ~75% RAM trên máy bộ nhớ chung):

| Bộ nhớ cho model | Model trả lời | Model lập chỉ mục | Model OCR |
|---|---|---|---|
| 8 GB | `gemma3:4b` (~3,3 GB) | `qwen3-embedding:0.6b` (~0,6 GB) | `qwen3-vl:2b-instruct` (~1,9 GB) |
| 16 GB | `gemma3:12b` (~8 GB) | `qwen3-embedding:0.6b` | `qwen3-vl:8b-instruct` (~6 GB) |
| 24 GB | `gpt-oss:20b` (~14 GB) | `qwen3-embedding:8b` (~4,7 GB) | `qwen3-vl:8b-instruct` |
| 32–48 GB | `gemma3:27b` (~17 GB) / `qwen3:30b` (~19 GB) | `qwen3-embedding:8b` | `qwen3-vl:8b-instruct` |
| 96 GB (máy 128 GB bộ nhớ chung) | `gpt-oss:120b` (~65 GB) | `qwen3-embedding:8b` | `qwen3-vl:8b-instruct` |

Dung lượng là xấp xỉ, có thể chênh tùy bản. Đổi model lập chỉ mục thì phải bấm "Cập nhật chỉ mục" một lần (không phải OCR lại).

Lưu ý:
- **Ngữ cảnh model trả lời** tự chọn theo bộ nhớ còn trống trong 65.536 / 32.768 / 16.384 / 8.192 token. Ollama không có lệnh
  ước lượng bộ nhớ như LM Studio nên app tính bằng công thức (dung lượng file + bộ nhớ ngữ cảnh), lệch về phía an toàn.
  App ghi nhớ ngữ cảnh đã chọn cho từng model và luôn gửi đúng con số đó (`num_ctx`), vì Ollama nạp lại model nếu ngữ cảnh đổi.
- Model có chế độ suy nghĩ (qwen3, gpt-oss…): khi trả lời từ tài liệu, phần suy nghĩ + trả lời giới hạn 8.192 token; chạm giới
  hạn hoặc hết ngữ cảnh mà chưa trả lời thì app tự hỏi lại với chế độ suy nghĩ tắt (`think: false`). App chỉ gửi `think` cho
  model có khả năng "thinking" (Ollama báo trong `/api/show`).
- Ô "Model lập chỉ mục" xếp model embedding lên đầu (Ollama báo khả năng "embedding"); model khác không dùng để lập chỉ mục được.
- Nút **Gỡ các model đã nạp** giải phóng bộ nhớ (Ollama `keep_alive: 0`); model cần dùng tự nạp lại ở câu hỏi kế tiếp.
  Model nạp qua app được giữ trong bộ nhớ 30 phút giữa các câu hỏi.
- AI vẫn có thể trả lời sai; tên tài liệu nguồn là để người dùng kiểm tra lại.

### Dùng model trên cloud

Chatbot có nút chuyển **💻 Trên máy / ☁ Cloud** ở trên ô chọn model. Bấm **⚙ Model cloud**, chọn dịch vụ, dán khóa API rồi bấm
**Lưu và kiểm tra**: app gọi thử dịch vụ và lấy danh sách model, sau đó các model này hiện trong ô chọn (nhóm theo dịch vụ).

- Dịch vụ có sẵn: OpenAI, Claude (Anthropic), Google Gemini, OpenRouter, DeepSeek, Groq, và "Dịch vụ khác" cho máy chủ bất kỳ theo
  chuẩn API của OpenAI (nhập địa chỉ, thường kết thúc bằng `/v1`).
- Khóa API chỉ lưu trên máy (`llm_cloud.json`, đã loại khỏi git); giao diện chỉ hiện khóa đã che. Gọi model cloud tính phí theo
  bảng giá của từng dịch vụ.
- Chỉ phần trả lời chạy trên cloud: OCR, lập chỉ mục và tìm tài liệu vẫn chạy trên máy. Câu hỏi và các đoạn tài liệu liên quan
  (không phải cả kho tài liệu) được gửi tới dịch vụ cloud.
- Model Claude đời mới bị bộ lọc an toàn từ chối thì máy chủ Anthropic tự chuyển sang model dự phòng (`fallbacks: "default"`).

## Dịch tin

Tab **Dịch tin**: dán link một bài báo (vd. TechPowerUp, Notebookcheck…) rồi bấm **Lấy bài**. App tải trang, tách phần thân bài
(bỏ menu, quảng cáo, bình luận), tải ảnh về máy (ảnh thu nhỏ thì lấy bản lớn), rồi dịch sang tiếng Việt bằng model đang chọn.
Bản dịch hiện dần từng đoạn.

- Model dịch có nút **Trên máy / Cloud** như Chatbot. Model trên máy nên từ 12B trở lên để văn mượt; model 4B dịch đúng ý nhưng
  câu chữ còn cứng.
- **Song ngữ** hiện bản gốc dưới mỗi đoạn dịch. **Lưu HTML** xuất một file có sẵn ảnh bên trong, mở bằng trình duyệt hoặc Word.
  **Dừng** giữa chừng thì phần đã dịch vẫn được lưu; bấm **Dịch tiếp** để dịch nốt.
- Một số trang (vd. videocardz.com) chặn tải tự động bằng Cloudflare; app báo rõ và không tìm cách vượt lớp chặn. Khi đó mở bài trên
  trình duyệt, bấm Ctrl+A, Ctrl+C rồi dán vào ô **Dán nội dung bài**, hoặc lưu trang bằng Ctrl+S (kiểu "Trang web, chỉ HTML") rồi
  chọn file. Nên giữ link ở ô trên để ảnh tải đúng.
- Bài đã dịch lưu ở `translations/` (không đưa lên GitHub). Bản dịch dùng để đọc nội bộ; đăng lại công khai thì cần lưu ý bản quyền
  của trang gốc.

Mã nguồn: `aibench/translate.py` (tải trang, tách bài, dịch), `aibench/llmcloud.py` (model cloud).

## Video: chép lời, tải clip, dịch

Tab **Video**: dán link YouTube (video dài hoặc Shorts), TikTok, Facebook (video, reel) hoặc Instagram (reel, bài đăng) rồi bấm
**Lấy video**. App nhận ra nền tảng ngay khi dán link, đọc tiêu đề, kênh, thời lượng, ảnh bìa và xem video có sẵn phụ đề không.

- **📝 Chép lời** lấy toàn bộ lời nói trong video:
  - Video có sẵn phụ đề (phần lớn video YouTube có phụ đề tự động) thì lấy phụ đề luôn: vài giây, không tốn gì.
  - Không có phụ đề, hoặc chọn **Luôn nghe giọng nói**, thì app tải phần âm thanh rồi chuyển giọng nói thành chữ:
    **Trên máy** bằng Whisper (faster-whisper). Trên máy Windows ARM, Whisper chạy bằng CPU (thư viện ctranslate2 cho ARM chưa có bản dùng GPU);
    chọn model small hoặc base cho nhanh. Máy x64 có GPU NVIDIA thì chạy GPU. Lần đầu app tự tải model Whisper (large-v3-turbo 1,6 GB; small 0,5 GB) vào `whisper_models/`.
    Chép lời xong app nhả model ngay để trả VRAM cho LM Studio / Ollama.
    **Cloud** bằng API chép lời của OpenAI (whisper-1) hoặc Groq (whisper-large-v3-turbo), dùng khóa đã nhập ở ⚙ Model cloud.
    Âm thanh được cắt từng đoạn 20 phút trước khi gửi; tính phí theo phút âm thanh.
  - Chọn **Ngôn ngữ nói trong video** nếu Whisper nhận sai ngôn ngữ.
- Bản chép lời xem được ở hai kiểu: **⏱ Có mốc thời gian** (bấm mốc để tua tới đoạn đó) hoặc **📄 Lời thô** (gộp thành đoạn văn
  để lấy kịch bản). Ô **Từ … đến …** chỉ lấy lời trong một khoảng thời gian (gõ `1:30` hoặc bấm ◷ để lấy thời điểm đang phát).
  **📋 Copy** chép đúng phần đang xem vào clipboard; **.txt** / **.srt** lưu thành file.
- **⬇ Tải clip**: chọn chất lượng (tốt nhất, 1080p, 720p, 480p hoặc chỉ âm thanh MP3). App tải và ghép hình + tiếng thành file
  `.mp4` (ưu tiên H.264 + AAC để mở được ở mọi trình phát), lưu ở `videos/<mã video>/` và trình duyệt lưu một bản vào thư mục
  Tải xuống. Có trình phát ngay trong app; dòng đang nói được tô sáng theo video.
- **Dịch sang** 14 ngôn ngữ (Việt, Anh, Trung, Nhật, Hàn, Pháp, Đức, Tây Ban Nha, Bồ Đào Nha, Nga, Thái, Indonesia, Hindi, Ả Rập)
  bằng model **Trên máy / Cloud** như Dịch tin. Xem **Bản gốc**, **Bản dịch** hoặc **Song ngữ**; Copy và .txt/.srt lấy theo kiểu
  đang xem.
- Video cần đăng nhập (Instagram, Facebook hay đòi): bấm **🍪 Cookie**, nạp file `cookies.txt` xuất từ trình duyệt bằng tiện ích
  "Get cookies.txt LOCALLY". File lưu ở `video_cookies/` trên máy, không đưa lên GitHub; nên dùng tài khoản phụ.
- YouTube cần bộ chạy JavaScript **deno** để lấy link video: bản x86 cài deno kèm app; máy Windows ARM tự tải deno bản ARM64
  chính thức (có kiểm tra SHA-256) vào `tools/` ở lần đầu lấy video YouTube.
- Chỉ tải video công khai hoặc video bạn có quyền xem; dùng lại nội dung của người khác cần tôn trọng bản quyền và điều khoản
  của từng nền tảng.

Mã nguồn: `aibench/video.py` (yt-dlp, faster-whisper, API chép lời cloud, dịch).

## Máy chủ AI cho máy con (API chuẩn OpenAI)

Tab **Máy chủ** biến máy này thành máy chủ AI: các máy khác (cùng mạng LAN hoặc ở bất kỳ đâu qua Internet) dùng model đang chạy
trên LM Studio / Ollama của máy này qua **API chuẩn OpenAI**, nên dùng được ngay với thư viện `openai` (Python, JavaScript),
Open WebUI, n8n, Continue, LibreChat, AnythingLLM, Dify…

- **Bật** mở một cổng riêng cho máy con (mặc định 8771) chỉ có `GET /v1/models`, `POST /v1/chat/completions` (có stream) và
  `POST /v1/embeddings`, cùng trang tài liệu API `/docs`. Giao diện quản trị (cổng 8770) vẫn chỉ mở trên máy này: máy con không
  thấy các lệnh xóa dữ liệu, cài đặt hay khóa API cloud.
- **Khóa API**: mỗi máy con / người dùng một khóa (`aib_…`), gửi trong header `Authorization: Bearer <khóa>`. Khóa chỉ hiện đầy đủ
  một lần lúc tạo, app chỉ lưu mã băm; **Thu hồi** có hiệu lực ngay. Mặc định khóa chỉ dùng model trên máy; tích **Cho dùng model
  cloud** thì khóa đó gọi được cả model cloud (`cloud:<dịch vụ>:<model>`), tính phí trên khóa cloud của máy này. Sai khóa 10 lần
  trong 10 phút thì IP đó bị chặn 10 phút.
- App tự nạp model với ngữ cảnh vừa VRAM khi máy con gọi (như Chatbot). **Chạy cùng lúc** giới hạn số yêu cầu xử lý song song,
  yêu cầu khác xếp hàng. Khi đang chạy benchmark, máy con nhận lỗi `server_busy` để kết quả đo không bị sai.
- **Truy cập qua Internet** bằng Cloudflare Tunnel: không cần mở cổng trên router, IP của máy không lộ ra. Lần đầu app tải
  `cloudflared` chính thức từ GitHub (~55 MB, kiểm tra SHA-256) vào `tools/`.
  - **Link tạm**: `https://….trycloudflare.com`, không cần tài khoản, nhưng đổi mỗi lần bật lại.
  - **Tên miền riêng**: trên dash.cloudflare.com → Networking → Tunnels tạo tunnel, lấy token, ở Routes → Published application trỏ tên
    miền (vd. `ai.congty.vn`) tới `http://localhost:8771`; dán token và địa chỉ công khai vào app. Địa chỉ cố định, có HTTPS.
  - **Tự bật khi mở app** để máy chủ luôn sẵn sàng sau khi khởi động lại.
- **Cho máy trong cùng mạng LAN kết nối thẳng** (tùy chọn): cổng máy con nghe trên mọi địa chỉ; bấm **🛡 Mở tường lửa** và đồng ý
  hộp thoại quản trị của Windows để thêm quy tắc tường lửa (mạng Private/Domain).
- **Kết nối từ máy con** có sẵn code mẫu Python, JavaScript, curl và cách điền cho các công cụ, đã điền địa chỉ, model và khóa vừa
  tạo. **Yêu cầu gần đây** ghi khóa nào gọi gì, từ IP nào, mất bao lâu, bao nhiêu token (`gateway_log.jsonl`).
- Cấu hình (mã băm khóa, token tunnel) lưu ở `gateway.json`; hai file này không đưa lên GitHub.

```python
from openai import OpenAI
client = OpenAI(base_url="https://ai.congty.vn/v1", api_key="aib_…")
r = client.chat.completions.create(model="gemma4:e2b", messages=[{"role": "user", "content": "Xin chào"}])
print(r.choices[0].message.content)
```

### Chat tích hợp cho web khác (vd. web bán hàng)

Tab **Máy chủ** → **Chat tích hợp cho web khác** → **+ Tạo khóa chat**: tạo khóa riêng để gắn khung chat AI vào web của khách.

- Khóa này **chỉ trò chuyện**: không vào được tài liệu, tin, video, embedding hay web app. Model, lời dặn, độ dài trả lời do máy chủ
  quyết định; web có gửi model hay tham số khác cũng bị bỏ qua, và không biết tên model thật.
- Giới hạn chỉnh được cho từng khóa: câu / phút và câu / ngày của mỗi khách, câu / ngày của cả web, độ dài câu hỏi và câu trả lời, số câu
  trả lời cùng lúc (các câu khác xếp hàng, hàng đầy thì báo bận).
- **💬 Chat thử** mở trang bán hàng giả lập ngay trên máy này. **📦 Tải bộ mẫu cho lập trình viên** gồm khung chat, backend mẫu Node.js và
  tài liệu API ([examples/webchat](examples/webchat/README.md)), đã điền sẵn địa chỉ máy chủ; khóa thì gửi riêng.
- Khóa phải nằm ở **backend** của web, không đặt trong JavaScript của trang. Backend gửi mã ẩn danh của từng khách (trường `user`) và, nếu
  muốn AI tư vấn giá hay tồn kho, gửi kèm thông tin sản phẩm liên quan (tin nhắn `system`).
- Nên chọn cùng model với nhân viên (hoặc model cloud): máy một GPU phải nạp lại model mỗi khi đổi qua lại.
- Nhật ký chỉ ghi mã băm rút gọn của khách, không ghi nội dung chat. Khách chỉ thấy câu báo chung khi có lỗi; lỗi thật xem ở **Yêu cầu gần
  đây** (đưa chuột vào cột Model).

### Web app cho điện thoại và các tính năng cho máy con

Mở **địa chỉ máy chủ** (vd. `https://….trycloudflare.com` hoặc `https://ai.congty.vn`) bằng trình duyệt điện thoại hoặc máy tính là vào web
app AI Bench Spark: đăng nhập bằng tài khoản (tên, mật khẩu) hoặc khóa API (phiên đăng nhập giữ trong cookie HttpOnly, lần sau không phải nhập lại), rồi **Thêm vào màn hình
chính** để dùng như app thật (Android: Chrome → ⋮; iPhone: Safari → Chia sẻ). Không cần App Store, máy chủ cập nhật là app cập nhật.

- **Trò chuyện**: bật 📚 để hỏi **kho tài liệu dùng chung** trên máy chủ (có trích nguồn, chạm vào số nguồn để xem trang gốc có tô vàng và đoạn được
  trích và ảnh trang PDF), bật 🌐 để tìm thêm trên Internet, hoặc tắt cả hai để trò chuyện bình thường. Đăng nhập bằng
  tài khoản thì lịch sử lưu trên máy chủ, đổi thiết bị vẫn còn; bằng khóa API thì chỉ lưu trên máy đang dùng.
- **Dịch tin**: dán link bài báo, máy chủ lấy bài kèm ảnh và dịch sang tiếng Việt.
- **Video**: dán link YouTube / TikTok / Facebook / Instagram; máy chủ chép lời bằng GPU, dịch bản chép lời, tải clip (xem ngay
  trên điện thoại hoặc tải về).
- **Tài liệu**: xem danh sách tài liệu. Khóa được tích **Cho tải tài liệu lên** (tab Máy chủ) thì tải được file lên; file lưu ở
  `Tai_lieu/Tu may con/` trên ổ cứng máy chủ và tự lập chỉ mục bằng model embedding / OCR của lần lập chỉ mục gần nhất
  (ghi ở `chat_index.json`). Tài liệu chỉ nằm trên máy chủ, không lưu trên máy con.
- Việc dài (dịch bài, chép lời, dịch, tải clip) chạy **nền trên máy chủ**: điện thoại khóa màn hình hay mất sóng thì việc vẫn
  chạy tiếp, mở lại là xem tiếp được.
- **Bài dịch tin và video là của riêng từng người**: mỗi khóa chỉ thấy, chạy việc và tải file của bài / video mình đã lấy (máy chủ ghi ở `gateway_owners.json`); danh sách hiện trên web app lưu ngay trên máy / trình duyệt của người dùng. Kho tài liệu thì dùng chung.
- Máy con không xóa được gì, không mở file trên máy chủ, không thấy cookie hay khóa cloud của máy chủ.

#### Tài khoản, mật khẩu và vai trò

Tab **Tài khoản** trên máy chủ: tạo tài khoản (app tự sinh mật khẩu tạm và soạn sẵn nội dung để gửi), đổi vai trò, khóa, đặt lại
mật khẩu, đăng xuất mọi thiết bị, xóa. Chỉ quản lý được ở máy chủ; cổng máy con không có lệnh quản lý nào.

| | Quản trị | Nhân viên | Khách |
|---|---|---|---|
| Trò chuyện | ✓ | ✓ | ✓ |
| Hỏi đáp tài liệu chung | ✓ | ✓ | Tùy chọn |
| Dịch tin, video | ✓ | ✓ | – |
| Tải tài liệu lên | ✓ | Tùy chọn | – |
| Tự chọn model (cả cloud) | ✓ | – | – |

- **Model cho nhân viên và khách**: quản trị viên chọn một model ở đầu tab Tài khoản; Nhân viên và Khách luôn dùng model đó khi trò
  chuyện, dịch tin, dịch video và không thấy ô chọn model. Máy chủ tự đặt model này vào yêu cầu nên máy con không đổi được. Chưa
  chọn thì Nhân viên và Khách chưa dùng được. Khóa API vẫn tự chọn model như trước.
- Người dùng phải đổi mật khẩu tạm ở lần đăng nhập đầu, sau đó tự đổi trong Cài đặt. Quên mật khẩu thì quản trị viên đặt lại.
- Quyền kiểm tra ở máy chủ; đổi vai trò, khóa tài khoản có hiệu lực ngay với thiết bị đang đăng nhập.
- Mật khẩu chỉ lưu mã băm scrypt. Trong 10 phút: sai 5 lần (cùng tài khoản, cùng IP) thì chặn IP đó với tài khoản đó, sai 20 lần từ
  nhiều IP thì tạm không nhận đăng nhập mới vào tài khoản. Phiên hết hạn sau 30 ngày không dùng (12 giờ nếu không chọn ghi nhớ).
- Vào qua Internet bằng `http://` thì tự chuyển sang `https://`.
- Lịch sử trò chuyện lưu không mã hóa trong `accounts/chats/`: app không có màn hình xem lịch sử của người khác, nhưng ai dùng được
  máy chủ đều mở được file. Nên báo cho người dùng biết. Thư mục `accounts/` không đưa lên GitHub; hãy sao lưu thư mục này.
- Khóa API vẫn dùng như cũ cho phần mềm (n8n, Open WebUI, AI Bench Client…).

API cho các tính năng này (cùng khóa, cùng cổng): `GET /v1/me`, `POST /v1/login`, `POST /v1/password`,
`GET|PUT|DELETE /v1/chats/{id}` (chỉ tài khoản), `GET /v1/docs`, `POST /v1/docs/ask` (NDJSON từng dòng),
`GET /v1/docs/doc?path=`, `GET /v1/docs/page?path=&page=`, `POST /v1/docs/marks` (khung tô vàng trên trang), `POST /v1/docs/upload?name=` (thân yêu cầu là nội dung file), `GET|POST /v1/news`,
`POST /v1/news/{id}/run`, `GET|POST /v1/video`, `POST /v1/video/{id}/transcript|translate|download`;
các lệnh chạy nền trả về job, theo dõi bằng `GET /v1/jobs/{id}?since=n`, hủy bằng `DELETE /v1/jobs/{id}`.

Mã nguồn: `aibench/gateway.py` (API chuẩn OpenAI, khóa, đường hầm), `aibench/remote.py` (tính năng, job, tải lên, web app),
`aibench/web/mobile.html` (web app).

**App cho máy con (không cần lập trình):** app Windows `AI Bench Client.exe` (trò chuyện, đính kèm file để hỏi, dịch, viết và tóm tắt) nằm trong thư mục `client/` của repo [AI-benchmark](https://github.com/vietlanvietlan2000-crypto/AI-benchmark/tree/main/client). App dùng chung được cho máy chủ ARM này vì API giống hệt nhau.

### Trang Giới thiệu, bản quyền và link tải

Tab **Giới thiệu** trên máy chủ (web app máy con: **Cài đặt → Về AI Bench Spark**) ghi tác giả, phiên bản, giấy phép, link cài đặt và
danh sách link phần mềm khác (vd. MSI Afterburner, thư mục Google Drive), mỗi link có tên và ghi chú tự đặt. Tên tác giả nằm trong `aibench/about.py` và `LICENSE`, không sửa
được từ giao diện. Mỗi phần chọn được cách lấy ở ô **Cấu hình link**:

- **Tự động**: link cài đặt là kho GitHub của phần mềm này; danh sách phần mềm khác đọc từ `aibench/about.json` trên nhánh `main` của kho
  [AI-benchmark](https://github.com/vietlanvietlan2000-crypto/AI-benchmark) (dùng chung cho cả bản x86 và ARM). Tác giả thêm mục
  `{"name": "...", "url": "https://...", "note": "..."}` vào `links` trong file đó là mọi máy đang để tự động nhận link mới sau tối đa khoảng 6 giờ, hoặc ngay khi bấm **Lấy link mới ngay**. Mất mạng thì dùng link lần trước.
- **Bằng tay**: dán link cài đặt khác; thêm, đặt tên, sắp xếp, bỏ từng link phần mềm khác (tối đa 30) ngay trên máy chủ, lưu ở `about_config.json` (chỉ nằm trên máy đó). Chỉ nhận link `https://`.

Chưa có link nào thì web app máy con không hiện mục Phần mềm khác. Thư mục Drive phải chia sẻ "Bất kỳ ai có đường liên kết".

## Cấu trúc

```
aibench/
  core.py              Module, Param, Context, tự nạp module, chạy và lưu kết quả
  runtime.py           Chọn runtime (Ollama / LM Studio), lưu ở runtime.json
  ollama.py            Gọi Ollama: hỏi đáp (stream, đo TTFT/tok/s), embedding, nạp/gỡ model, danh sách model
  llmcloud.py          Model cloud (chuẩn OpenAI + Claude), khóa API lưu ở llm_cloud.json
  translate.py         Dịch tin: tải bài báo, tách thân bài + ảnh, dịch sang tiếng Việt
  video.py             Video: lấy video YouTube/TikTok/Facebook/Instagram, chép lời (phụ đề / Whisper / cloud), tải clip, dịch
  gateway.py           Máy chủ cho máy con: API chuẩn OpenAI có khóa, Cloudflare Tunnel ra Internet, nhật ký
  about.py             Trang Giới thiệu: tác giả, bản quyền, link cài đặt và link phần mềm khác (about.json: link mặc định)
  accounts.py          Tài khoản web app: mật khẩu, vai trò, phiên đăng nhập, lịch sử trò chuyện theo tài khoản
  remote.py            Máy chủ cho máy con: tra tài liệu, dịch tin, video, job chạy nền, tải tài liệu lên, web app điện thoại
  lmstudio.py          Gọi LM Studio, cùng các hàm với ollama.py (nạp/gỡ model qua lệnh lms)
  engine.py            Model đang chạy bằng GPU / tràn sang CPU / chỉ CPU (Ollama /api/ps); RAM của máy
  gpu.py               Lấy mẫu GPU bằng nvidia-smi (%, bộ nhớ, nhiệt độ, công suất); bộ nhớ chung → RAM
  rag.py               Đọc file, OCR, chỉ mục, tìm kiếm hai ngôn ngữ
  pages.py             Vẽ trang gốc, Windows OCR dò vị trí chữ, chọn chỗ tô vàng
  chat.py              API chatbot; history.py  lịch sử hội thoại; websearch.py  tìm kiếm internet
  setup.py             Trình cài đặt từng bước (ARM64, Ollama, model)
  server.py            API + chạy job nền (FastAPI)
  web/index.html       Giao diện
  modules/             gpu_benchmark.py, vision_benchmark.py, invoice_analysis.py
Invoice_Ana/           Ảnh hóa đơn, file Excel mẫu, file kết quả
results/               Kết quả đã lưu
```

Cấu hình qua biến môi trường: `AIBENCH_RUNTIME` (`ollama` / `lmstudio`), `AIBENCH_OLLAMA_URL` (mặc định `http://127.0.0.1:11434`),
`AIBENCH_LM_URL` (mặc định `http://localhost:1234`), `AIBENCH_GPU_INDEX` (mặc định `0`).

## Thêm tính năng mới

Tạo 1 file trong `aibench/modules/`, không cần sửa server hay giao diện:

```python
# aibench/modules/email_analysis.py
from ..core import Context, Module, Param

class EmailAnalysis(Module):
    id = "email_analysis"
    name = "Phân tích email"
    description = "Tóm tắt và phân loại một email."
    category = "app"
    params = [
        Param("model", "Model", "model"),
        Param("email", "Nội dung email", "textarea", ""),
    ]

    async def run(self, ctx: Context, p: dict) -> dict:
        s = await ctx.lm.chat(p["model"], [
            {"role": "system", "content": "Tóm tắt email, nêu mức độ khẩn cấp và việc cần làm."},
            {"role": "user", "content": p["email"]},
        ], max_tokens=1024)
        return {
            "summary": [{"label": "Tốc độ", "value": round(s.gen_tps, 1), "unit": "tok/s"}],
            "text": s.text,
        }

MODULE = EmailAnalysis()
```

Kiểu tham số hiện có: `model`, `int`, `bool`, `text`, `textarea`, `select`.
`run()` trả về `summary` (ô số liệu), `tables`, `charts`, `text` — giao diện tự hiển thị.

Với phân tích ảnh (X-quang): `ctx.lm.chat()` nhận `messages` chuẩn OpenAI nên gửi được ảnh dạng
`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` tới model thị giác
(các model ghi "thị giác" trong danh sách). Việc còn thiếu là thêm kiểu tham số `image` (ô tải ảnh) vào giao diện.

## Giấy phép

Miễn phí theo giấy phép [MIT](LICENSE): ai cũng được dùng, sửa và chia sẻ lại, kể cả cho mục đích thương mại, miễn là giữ dòng ghi bản quyền.
