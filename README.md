# Hướng Dẫn Tải, Cài Đặt và Chạy Chương Trình Web (CSO & WCA)

Ứng dụng web mô phỏng và so sánh hai thuật toán tối ưu hóa **Cat Swarm Optimization (CSO)** và **Water Cycle Algorithm (WCA)** được xây dựng bằng **Python** và **Streamlit**.

---

## 1. Yêu cầu hệ thống

- **Python** phiên bản **3.9 trở lên** ([tải Python tại đây](https://www.python.org/downloads/)).
  > Lưu ý khi cài đặt trên Windows: hãy tích chọn **"Add python.exe to PATH"**.
- **Git** (nếu tải mã nguồn bằng dòng lệnh) ([tải Git tại đây](https://git-scm.com/downloads)).

---

## 2. Tải mã nguồn

Bạn có thể chọn một trong hai cách sau:

### Cách 1: Dùng Git (Khuyên dùng)

Mở Terminal (hoặc PowerShell / Command Prompt trên Windows) và chạy lệnh:

```bash
git clone https://github.com/xptchac/cso-wca.git
cd cso-wca
```

### Cách 2: Tải trực tiếp file ZIP

1. Truy cập kho lưu trữ: `https://github.com/xptchac/cso-wca`
2. Nhấn nút **Code** → chọn **Download ZIP**.
3. Giải nén file vừa tải về và mở Terminal tại thư mục dự án vừa giải nén.

---

## 3. Cài đặt môi trường và thư viện

### Bước 1: Tạo và kích hoạt môi trường ảo (khuyến khích)

**Trên Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Trên Windows (Command Prompt / CMD):**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Trên macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Bước 2: Cài đặt các thư viện cần thiết

Chạy lệnh sau tại thư mục gốc của dự án (nơi chứa file `requirements.txt`):

```bash
pip install -r requirements.txt
```

Các thư viện sẽ được cài đặt gồm: `numpy`, `matplotlib`, `pandas`, `streamlit`.

---

## 4. Chạy chương trình web

Từ thư mục gốc của dự án, chạy lệnh:

```bash
streamlit run app.py
```

Sau khi chạy thành công, trình duyệt sẽ tự động mở ứng dụng. Nếu trình duyệt không tự mở, hãy truy cập thủ công vào địa chỉ hiển thị trên Terminal, mặc định là:

```text
http://localhost:8501
```

Để dừng chương trình, quay lại cửa sổ Terminal và nhấn **`Ctrl + C`**.

---

## 5. Xử lý một số lỗi thường gặp

- **Lỗi không tìm thấy lệnh `streamlit`:**
  Chạy thay thế bằng lệnh:
  ```bash
  python -m streamlit run app.py
  ```
- **Lỗi trùng cổng `8501`:**
  Chỉ định một cổng khác (ví dụ `8502`):
  ```bash
  streamlit run app.py --server.port 8502
  ```
- **Lỗi bị chặn kích hoạt `.venv` trên Windows PowerShell (`ExecutionPolicy`):**
  Chạy lệnh sau rồi kích hoạt lại môi trường ảo:
  ```powershell
  Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
  ```
