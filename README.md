# Xóa Logo Gemini

Công cụ xóa logo ngôi sao Gemini và nhãn `AI` trên ảnh kiến trúc, giữ nguyên độ nét gốc nhờ cắt khung `512x512` native với mô hình `big-LaMa`.

## 1. Dùng trên Web (GitHub Pages — miễn phí, chạy 100% trên trình duyệt)

- Không cần backend server, ảnh không bị gửi lên mạng.
- Chạy bằng ONNX Runtime Web (WASM CPU) trực tiếp trên trình duyệt, tự động xử lý ngay khi thả/dán ảnh và có thanh kéo diff `Cũ` / `Mới` (toàn ảnh và góc `1:1`).
- Lần đầu mở web, trình duyệt sẽ tải `lama_fp32.onnx` (~198 MB) từ Hugging Face Hub và lưu cache cục bộ trong trình duyệt cho các lần sau (hoặc bạn có thể nạp trực tiếp file `lama_fp32.onnx` có sẵn trên máy).

### Cách deploy lên GitHub Pages
1. Tạo repository mới trên GitHub và đẩy toàn bộ thư mục dự án này lên nhánh `main` (lưu ý không đẩy các file `.onnx`/`.pt` > 100 MB; `.gitignore` đã loại sẵn).
2. Vào **Settings -> Pages**.
3. Ở mục **Build and deployment**, chọn **Deploy from a branch**, nhánh `main`, thư mục `/ (root)` rồi bấm **Save**.

### Chạy thử local
```powershell
cd "G:\My Drive\vibe\Project\xoa-logo-gemini"
python -m http.server 8765
```
Sau đó mở `http://localhost:8765`.

## 2. Bản Desktop Windows (`.py` / `.exe`)

Thư mục `desktop/` chứa đầy đủ mã nguồn cho máy Windows:
- `xoa_logo_app.py`: Bản ONNX dùng cho đóng gói `.exe` (chạy độc lập không cần Python).
- `xoa_logo.py` & `xoa_logo.bat`: Bản PyTorch CLI / kéo thả.
- `build_exe.ps1`: Script build lại `xoa_logo.exe` bằng `uv` + `PyInstaller`.
