# Web Demo — Detect AI Image

Giao diện web chạy độc lập với các script huấn luyện và đánh giá, sử dụng các mô hình và hàm xử lý chung trong `src/`.

## 1. Tính năng

- Upload ảnh JPEG, PNG, WebP, TIFF, DNG; giữ nguyên byte gốc để trích xuất EXIF, XMP, DNG và C2PA.
- Phân loại bằng **Multi-Head Residual Correction (RC)** với ba nhánh Semantic (S), Forensic (F), Provenance (P). Giao diện hiện tại dùng RC mặc định và bật cả hiệu chỉnh ΔS, ΔP.
- Chọn VLM **Gemma 4 26B A4B** hoặc **Qwen 3.8 27B** qua Cloudflare Workers AI; hiển thị thinking (nếu bật) và báo cáo theo luồng.
- Dịch báo cáo Semantic sang tiếng Việt theo yêu cầu, luôn tắt thinking cho request dịch. Bản dịch chỉ dùng trên giao diện; báo cáo tiếng Anh gốc vẫn là đầu vào của pipeline phân loại.
- Backend có hỗ trợ các chế độ Semantic thủ công, cache và các mô hình khác (S, P, F, SFP, RCCA, SCCA); giao diện demo hiện chỉ chọn RC. Có thể đối chiếu cache SHA-256 nếu dữ liệu benchmark được cung cấp.

## 2. Cài đặt môi trường

Cần Python 3.11, Git, PyTorch/torchvision tương thích và kết nối Internet cho lần tải backbone/cache đầu tiên. GPU CUDA được khuyến nghị; ứng dụng có thể dùng CPU nhưng chạy chậm hơn.

Nếu chưa có repository, clone đúng nhánh demo (không cần merge vào `main`):

```powershell
git clone --branch web-demo --single-branch https://github.com/TranTheHung2312332/evidences-fusion-for-ai-img-detection.git
cd evidences-fusion-for-ai-img-detection
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu đã có môi trường Python chạy được dự án (ví dụ `aide-env`), dùng môi trường đó thay vì tạo lại. Cài PyTorch phù hợp với GPU theo [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/) trước khi cài các package còn lại. Chạy các lệnh từ thư mục gốc repository:

```powershell
python -m pip install -r requirements.txt -r web_demo/requirements.txt sentencepiece "protobuf>=7.36.1,<8" accelerate
python -m pip install --no-deps git+https://github.com/openai/CLIP.git
python -m pip check
```

Lưu ý: OpenAI CLIP là package từ GitHub, không phải `pip install clip`. SentencePiece cần Protobuf runtime tương thích (phiên bản SentencePiece sinh mã Protobuf 7.36.1 cần runtime từ 7.36.1 trở lên). Nếu cài trong môi trường có ràng buộc phiên bản khác, hãy dùng môi trường riêng và kiểm tra bằng `pip check`.

## 3. Tải mô hình

Nguồn checkpoint: [Google Drive — `MyDrive/GProject/weights`](https://drive.google.com/drive/folders/10LYKJKyyr7n67SKo56iT1xlULboQnCly). Link giữ nguyên quyền truy cập của Drive; nếu chưa có quyền, yêu cầu quyền truy cập từ chủ thư mục.

Tải các file sau và đặt vào thư mục **`weight/`** tại gốc repository (không phải `web_demo/weight/`):

```text
weight/
├── s.pt
├── p.pt
├── spai.pth
└── rc/
    └── rc.pt
```

| Checkpoint trên Drive | Vai trò trong demo |
| --- | --- |
| `s.pt` | Encoder/classifier Semantic (S) |
| `p.pt` | Encoder/classifier Provenance (P) |
| `spai.pth` | Backbone Forensic (F) |
| `rc/rc.pt` | Fusion Residual Correction (RC) |

`rc.pt` cũng có thể đặt trực tiếp tại `weight/rc.pt`. Không cần `sfp.pt`, `rcca.pt` hay `scca.pt` khi chỉ chạy RC trên giao diện. Không cần tải cả dataset để phân tích ảnh mới. Không commit checkpoint vào Git.

Nếu dùng thư mục khác, đặt biến môi trường `DETECT_AI_WEIGHT_DIR` trỏ tới thư mục đó.

Thiết lập SPAI và cache DeBERTa:

```powershell
python web_demo/setup_spai.py
```

Script clone đúng phiên bản SPAI vào `web_demo/.cache/spai_repo/`, tải `spai.pth` nếu chưa có và chuẩn bị Hugging Face cache từ cấu hình `s.pt`. Lần đầu chạy có thể cần tải thêm tokenizer/config từ Hugging Face. C2PA và ExifTool hỗ trợ đọc metadata; ứng dụng vẫn có cơ chế đọc metadata thay thế nếu không có ExifTool.

## 4. Thiết lập Cloudflare Worker

Hai VLM chạy trên Cloudflare, không cần tải trọng số Gemma/Qwen về máy.

1. Tạo Worker trong tài khoản Cloudflare có Workers AI.
2. Chép nội dung [`worker.js`](worker.js) vào mã nguồn Worker.
3. Thêm **Workers AI binding** với tên biến `AI`.
4. Khuyến nghị thiết lập secret `API_KEY` để giới hạn truy cập Worker; không ghi giá trị secret vào Git.
5. Deploy và lấy URL HTTPS của Worker.

Worker hỗ trợ `GET` để xem danh sách model, `POST` JSON với `prompt`, ảnh PNG/JPEG dạng data URI (không bắt buộc), `model` (`gemma` hoặc `qwen`), `thinking`, `seed`, `temperature`. Khi `debug: true` trả SSE gốc, còn mặc định lọc stream thành văn bản.

Trong PowerShell, thiết lập URL và (nếu đã cấu hình secret) API key cho server Python:

```powershell
$env:WORKER_URL = "https://YOUR-WORKER.YOUR-SUBDOMAIN.workers.dev"
$env:API_KEY = "YOUR_WORKER_SECRET"
$env:VLM_SEED = "42"
$env:VLM_TEMPERATURE = "0.0"
```

Nếu Worker không có secret thì bỏ dòng thiết lập `API_KEY`. Có thể tăng `VLM_TEMPERATURE` nếu muốn đầu ra đa dạng hơn; seed và temperature cố định chỉ giúp tăng tính nhất quán, không đảm bảo kết quả tuyệt đối giống nhau.

Kiểm tra Worker trước khi chạy demo:

```powershell
$headers = @{}
if ($env:API_KEY) { $headers.Authorization = "Bearer $env:API_KEY" }
Invoke-RestMethod -Uri $env:WORKER_URL -Headers $headers
$body = @{ prompt = "Say hello"; model = "gemma"; thinking = $false } | ConvertTo-Json
Invoke-RestMethod -Uri $env:WORKER_URL -Method Post -Headers $headers -ContentType "application/json" -Body $body
```

## 5. Chạy demo

```powershell
python web_demo/app.py
```

Mở **http://127.0.0.1:8000**, chọn ảnh, chọn VLM và nhấn Phân tích & Dự đoán. Nút Dịch sang tiếng Việt xuất hiện khi có báo cáo Semantic.

Tùy chọn host, port và project root:

```powershell
python web_demo/app.py --host 127.0.0.1 --port 8000 --root D:\detect_ai_image
```

Server sử dụng `ThreadingHTTPServer` của thư viện chuẩn Python, không cần Flask/FastAPI. Khi đổi cấu hình môi trường hoặc sửa Python, khởi động lại server.
