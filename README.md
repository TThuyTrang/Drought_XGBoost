# DroughtLens ĐBSCL — Hệ thống Dự báo Hạn hán Lưu vực Mê Kông (XGBoost Basin-Aware)

Hệ thống giám sát, dự báo hạn hán khí tượng – thủy văn (chỉ số **SPEI-3m**) và mô phỏng kịch bản thượng nguồn Mê Kông cho **13 tỉnh Đồng bằng sông Cửu Long (ĐBSCL)**, vận hành tinh gọn trên duy nhất mô hình **XGBoost (Basin-Aware)** (`models/basin_aware_v2/xgboost_basin_v2.ubj`).

---

## 1. Kiến trúc XGBoost-Only

- **Mô hình duy nhất, siêu nhẹ, chuẩn sản xuất:** Chỉ sử dụng định dạng chuẩn hóa `XGBoost UBJSON (.ubj)` — không cần PyTorch hay trọng số nặng, cài đặt môi trường nhanh chóng với `uv sync`.
- **29 đặc trưng liên lưu vực (Basin-Aware):** Kết hợp dữ liệu khí tượng nội địa ĐBSCL (ERA5-Land 0.1°, 326 ô lưới), thủy văn thượng nguồn sông Mê Kông (mưa, PET, độ ẩm đất, độ trễ 1–3 tháng), dao động ENSO ONI và chu kỳ thủy văn điều hòa (`hydro_sin`, `hydro_cos`, `is_dry_inflow_season`, `is_coastal_zone`).
- **Học phần dư (Residual ΔSPEI):** Dự báo biến thiên $\Delta\text{SPEI} = \text{SPEI}_{t+1} - \text{SPEI}_t$ rồi hoàn nguyên $\widehat{\text{SPEI}}_{t+1} = \text{SPEI}_t + \widehat{\Delta\text{SPEI}}$, hỗ trợ dự báo cuộn `t+1..t+3` và mô phỏng kịch bản What-If theo thời gian thực.

---

## 2. Hiệu năng mô hình XGBoost (Basin-Aware)

| Tập dữ liệu / Hạng mục đánh giá | Số mẫu | RMSE | MAE | $R^2$ | Ghi chú |
|---|---:|---:|---:|---:|---|
| **Train (2000–2018)** | 72,372 | `0.0868` | `0.0654` | `0.9926` | Bias `-0.0000` |
| **Validation (2019–2021)** | 11,736 | `0.2150` | `0.1727` | `0.9598` | Early Stopping |
| **Test (2022–2025)** | 15,648 | **`0.2237`** | **`0.1752`** | **`0.9395`** | WMO 5 mức: `84.08%` / Macro F1 `0.6935` |
| **Đợt hạn lịch sử 2023–2024** | — | **`0.1460`** | — | — | Độ chính xác cao trong mùa kiệt cực đoan |

---

## 3. Cấu trúc dự án

```text
Drought_XGBoost/
├── app/                              # Ứng dụng Web Streamlit (4 trang, RBAC 3 vai trò)
│   ├── main.py                       # Entrypoint điều hướng
│   ├── config.py                     # Cấu hình ứng dụng & DEMO_MODE
│   ├── components/                   # Theme, Top Navbar, Sidebar, UI Cards
│   └── pages/
│       ├── 0_Trang_chu.py            # Bản tin thời tiết, hạn hán 13 tỉnh & khuyến nghị nông hộ
│       ├── 1_Giam_sat_Ban_do.py      # Bản đồ Folium 13 tỉnh & xu hướng khí tượng
│       ├── 2_Du_bao_Kich_ban.py      # Dự báo & What-If kịch bản thượng nguồn (XGBoost)
│       └── 4_Quan_tri_He_thong.py    # Health Monitor (Gold/Silver/XGBoost .ubj/SQLite), MLOps & RBAC
├── src/drought_prediction/           # Core Python package
│   ├── models/
│   │   ├── future_forecaster.py      # Engine suy luận XGBoost .ubj (t+1..t+3 & What-If)
│   │   └── evaluate_models.py        # Đánh giá vùng ven biển / nội địa cho XGBoost
│   ├── data_processing/data_loader.py
│   ├── analytics/                    # Phân loại WMO, khuyến nghị, lịch âm & tin tức ĐBSCL
│   ├── spatial/spatial_mapping.py    # Bản đồ hành chính 13 tỉnh ĐBSCL
│   ├── database/db_manager.py        # Quản trị SQLite (users, forecast_logs, MLOps runs, alerts)
│   └── system_health.py              # Kiểm tra sức khỏe Gold/Silver/XGBoost .ubj/SQLite
├── scripts/
│   ├── 03_monthly_auto_update.py     # Pipeline MLOps cập nhật hàng tháng & phát cảnh báo nông hộ
│   ├── 04_retrain_models.py          # Retrain XGBoost Champion vs. Challenger & Promotion Gate
│   └── reset_demo_passwords.py       # Đặt lại mật khẩu tài khoản demo
├── models/basin_aware_v2/
│   └── xgboost_basin_v2.ubj          # Artifact mô hình XGBoost (Basin-Aware) duy nhất
├── data/                             # Dữ liệu Bronze, Silver, Gold Basin-Aware Parquet & SQLite DB
├── notebooks/                        # 01 Bronze → 02 Silver → 03 Gold → 04 XGBoost → 05 Evaluation
├── reports/basin_aware_v2/           # Biểu đồ Silver/Gold/XGBoost & báo cáo metrics
└── tests/                            # Bộ kiểm thử tự động pytest (pipeline, MLOps, RBAC, AppTest)
```

---

## 4. Hướng dẫn cài đặt & khởi chạy

### Cài đặt môi trường nhẹ với `uv`
```bash
uv sync
```

### Khởi chạy ứng dụng Web Streamlit
```bash
uv run streamlit run app/main.py
```

### Chạy kiểm thử tự động
```bash
PYTHONPATH=.:src uv run pytest -v
```

### Vận hành Pipeline MLOps
```bash
# Chạy mô phỏng cập nhật hàng tháng (dry-run)
uv run python scripts/03_monthly_auto_update.py --mode simulate --dry-run

# Huấn luyện lại XGBoost Champion vs. Challenger (dry-run)
uv run python scripts/04_retrain_models.py --dry-run --fast-dev
```
