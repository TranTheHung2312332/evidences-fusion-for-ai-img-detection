# Web Demo — Detect AI Image

Thư mục độc lập chứa giao diện web và backend suy luận cho dự án **Detect AI Image**, tách biệt hoàn toàn với `src/`, `scripts/`, `notebooks/`.

## 1. Tính năng

- Upload trực tiếp ảnh (`JPEG`, `PNG`, `WebP`, `TIFF`, `DNG`) — giữ nguyên byte gốc để trích xuất EXIF / XMP / DNG / C2PA.
- Chạy và so sánh cùng lúc các mô hình có trong `weight/`:
  - **RC** (`weight/rc.pt`) — Multi-Head Residual Correction + hiển thị attention gate 4 head cho `S` và `P`.
  - **RCCA** (`weight/rcca.pt`) — Routed Coalition Cross-Attention (ModernBERT-base).
  - **SFP** (`weight/sfp.pt`) — MLP Late Fusion (`S + F + P`).
  - **SCCA** (`weight/scca.pt`) — Separate Coalition Cross-Attention.
  - **S** (`weight/s.pt`) & **P** (`weight/p.pt`) & **F** (SPAI zero-shot).
- Hỗ trợ 3 chế độ nhánh Semantic (`S`): tự động gọi Google AI Studio API (`GEMINI_API_KEY`), nhập tay báo cáo 3 phần, hoặc bỏ qua `S`.
- Hỗ trợ đối chiếu cache SHA-256 nếu ảnh upload trùng với tập `validation`/`test`.

## 2. Chạy Web Demo

Sử dụng Python environment đã cài PyTorch/Transformers (ví dụ `aide-env`):

```bash
D:\Anaconda\envs\aide-env\python.exe web_demo/app.py
```

Sau đó mở trình duyệt tại: **http://127.0.0.1:8000**

_(Không cần cài thêm Flask/FastAPI — server dùng thư viện chuẩn Python `ThreadingHTTPServer`.)_

### Tùy chọn dòng lệnh

```bash
python web_demo/app.py --host 127.0.0.1 --port 8000 --root D:\detect_ai_image
```

## 3. Kích hoạt đầy đủ nhánh Forensic `F` (SPAI)

Nếu `weight/spai.pth` và các thư viện của SPAI (`yacs`, `timm`, `einops`, `ftfy`, `regex`, `scipy`) chưa được cài, các mô hình `RCCA`, `SCCA`, `S`, `P` vẫn chạy bình thường. Để kích hoạt live `F` (SPAI) và chạy đầy đủ `RC` / `SFP` cho ảnh mới bất kỳ, chạy một lần:

```bash
D:\Anaconda\envs\aide-env\python.exe web_demo/setup_spai.py
```

Lệnh này sẽ:

1. Cài các package còn thiếu trong `web_demo/requirements.txt`.
2. Clone đúng commit repo `mever-team/spai` vào `web_demo/.cache/spai_repo/`.
3. Tải checkpoint `weight/spai.pth` qua `gdown`.
