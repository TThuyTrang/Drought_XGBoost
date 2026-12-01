# Hướng dẫn Vận hành Ứng dụng Dự báo Hạn hán ĐBSCL (SPEI-3)

Tài liệu này hướng dẫn cách khởi tạo dữ liệu người dùng (seed), chạy ứng dụng Streamlit có phân quyền (RBAC), sử dụng tài khoản demo và chạy bộ kiểm thử tự động.

---

## 1. Kiến trúc mã nguồn ứng dụng

```text
src/drought_prediction/
├── data/          # Đọc CSV/parquet, chuẩn hóa 13 tên tỉnh ĐBSCL (provinces.py)
├── auth/          # SQLite schema (db.py), PBKDF2 hash (security.py), RBAC (permissions.py), service.py
├── services/      # Cảnh báo (alerts.py), báo cáo thực địa (field_reports.py), kịch bản (scenarios.py), dự báo t+1 (forecast_run.py)
└── inference/     # Nạp mô hình XGBoost, Random Forest, LSTM & dự báo kịch bản (predictor.py)

app/
├── main.py        # Bộ định tuyến (navigation) & màn hình đăng nhập
├── ui/            # Session, guard phân quyền, cache file/model, biểu đồ dùng chung
└── views/         # 7 trang chức năng: monitor, alerts, field_reports, sandbox, models, data, admin

scripts/
└── seed_users.py  # Khởi tạo bảng SQLite và tài khoản mẫu

tests/             # Bộ kiểm thử pytest + Streamlit AppTest
```

---

## 2. Cài đặt môi trường

Dự án quản lý phụ thuộc bằng `uv`:

```bash
uv sync
```

---

## 3. Khởi tạo cơ sở dữ liệu & Seed tài khoản demo

Cơ sở dữ liệu SQLite mặc định lưu tại `data/drought_app.db` (có thể đổi bằng biến môi trường `DROUGHT_APP_DB_PATH`).

Chạy lệnh seed tài khoản mẫu:

**PowerShell (Windows):**
```powershell
$env:DEMO_MODE = "1"
$env:PYTHONPATH = "src;."
uv run python scripts/seed_users.py
```

**Bash (Linux / macOS):**
```bash
DEMO_MODE=1 PYTHONPATH=src:. uv run python scripts/seed_users.py
```

### Tùy chọn khi seed
- **Đặt lại mật khẩu / tài khoản mẫu về mặc định:**
  ```powershell
  $env:DEMO_MODE = "1"
  $env:PYTHONPATH = "src;."
  uv run python scripts/seed_users.py --reset
  ```
- **Đặt mật khẩu mạnh riêng thay cho mật khẩu demo:**
  ```powershell
  $env:SEED_PASSWORD = "MatKhauManh@2026"
  $env:PYTHONPATH = "src;."
  uv run python scripts/seed_users.py --reset
  ```

> **Cảnh báo bảo mật — Mật khẩu yếu:**
> Nếu không đặt biến môi trường `SEED_PASSWORD`, script sẽ dùng mật khẩu demo mặc định là `123456`. Mật khẩu này **rất yếu** và **chỉ dành cho môi trường học tập/demo cục bộ** (script sẽ in cảnh báo khi `DEMO_MODE != 1`). Khi triển khai thực tế, bắt buộc đặt `SEED_PASSWORD` mạnh (tối thiểu 6 ký tự, khuyến nghị từ 12 ký tự trở lên) hoặc dùng trang **Quản trị** để đặt lại mật khẩu cho toàn bộ tài khoản.

---

## 4. Tài khoản Demo & Phân quyền (RBAC)

| Tài khoản | Mật khẩu mặc định | Vai trò | Phạm vi tỉnh | Trang được phép truy cập |
| :--- | :--- | :--- | :--- | :--- |
| `admin` | `123456` (hoặc `SEED_PASSWORD`) | `ADMIN` | Toàn vùng (13 tỉnh) | Giám sát, Cảnh báo, Báo cáo thực địa, Dự báo thử, Mô hình, Dữ liệu, Quản trị |
| `canbo_camau` | `123456` | `OFFICER` | Cà Mau | Giám sát, Cảnh báo (Cà Mau), Báo cáo thực địa (Cà Mau), Dự báo thử (lưu kịch bản Cà Mau), Mô hình, Dữ liệu |
| `canbo_angiang` | `123456` | `OFFICER` | An Giang | Giám sát, Cảnh báo (An Giang), Báo cáo thực địa (An Giang), Dự báo thử (lưu kịch bản An Giang), Mô hình, Dữ liệu |
| `nongdan` | `123456` | `VIEWER` | Cà Mau | Giám sát, Báo cáo thực địa (gửi & xem của mình), Dự báo thử (chỉ xem, không lưu) |

*Lưu ý bảo mật đăng nhập:* Nhập sai mật khẩu 5 lần liên tiếp sẽ tự động khóa tài khoản trong 5 phút. Mọi thao tác ghi dữ liệu, tải CSV và quản trị đều được ghi vào bảng `audit_logs` (chỉ thêm mới, không thể sửa/xóa).

---

## 5. Khởi chạy ứng dụng Streamlit

**PowerShell (Windows):**
```powershell
$env:DEMO_MODE = "1"
uv run streamlit run app/main.py
```

**Bash (Linux / macOS):**
```bash
DEMO_MODE=1 uv run streamlit run app/main.py
```

Mở trình duyệt tại địa chỉ hiển thị trên terminal (mặc định `http://localhost:8501`) và đăng nhập bằng một trong 4 tài khoản ở mục 4.

---

## 6. Cách chạy bộ kiểm thử (Pytest & AppTest)

### Chạy toàn bộ bộ kiểm thử hiện hành (102 tests)
**PowerShell (Windows):**
```powershell
$env:PYTHONPATH = "src;."
uv run pytest -v `
  tests/test_e2e_roles.py `
  tests/test_admin.py `
  tests/test_forecast_run.py `
  tests/test_predictor_and_scenarios.py `
  tests/test_field_reports.py `
  tests/test_alerts.py `
  tests/test_auth.py `
  tests/test_data_layer.py `
  tests/test_monitor_app.py `
  tests/test_upgraded_evaluation.py
```

### Chạy riêng kiểm thử E2E phân quyền theo vai trò
```powershell
$env:PYTHONPATH = "src;."
uv run pytest -v tests/test_e2e_roles.py
```

*Ghi chú:* File `tests/test_pipeline.py` là test cũ từ trước khi tái cấu trúc (tham chiếu lớp `DroughtDBManager` cũ), do đó nên chạy danh sách các file test nêu trên hoặc bỏ qua file này bằng `--ignore=tests/test_pipeline.py`:

```powershell
$env:PYTHONPATH = "src;."
uv run pytest -v tests/ --ignore=tests/test_pipeline.py
```
