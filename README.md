# 🏠 Phân tích giá thuê phòng trọ Hà Nội

> Một phòng trọ ở Hà Nội "đáng giá" bao nhiêu — và điều gì **thực sự** quyết định giá thuê?

Dự án phân tích dữ liệu end-to-end: **thu thập dữ liệu → làm sạch → phân tích thống kê → mô hình dự đoán → dashboard tương tác**,
trên **4.483 tin đăng cho thuê** tại Hà Nội (1.346 phòng trọ, 1.849 căn hộ, 1.288 nhà nguyên căn) thu thập từ Chợ Tốt.

**Công nghệ:** Python · Pandas · Requests · Statsmodels · Scikit-learn · LightGBM · SHAP · Matplotlib/Seaborn · Plotly · Streamlit

---

## 📌 Kết quả chính

| # | Phát hiện |
|---|---|
| 1 | Giá phòng trọ trung vị **~3,7 triệu/tháng cho ~25 m²**; 55% tin nằm trong khoảng 3–5 triệu. |
| 2 | **Diện tích** quyết định giá nhiều nhất, nhưng giá tăng chậm hơn diện tích: diện tích +10% → giá chỉ +7%. |
| 3 | Đắt nhất là vành đai **3–7 km** từ Hồ Gươm (Đống Đa, Thanh Xuân, Cầu Giấy…), **không phải** lõi trung tâm. **Long Biên** rẻ nhất (~2,5 tr) dù chỉ cách trung tâm ~3,5 km. |
| 4 | Khi so sánh **cùng loại phòng**, chênh lệch giữa các quận nội thành **không có ý nghĩa thống kê** → *loại phòng* quan trọng hơn *địa chỉ*. |
| 5 | Tiện ích thực sự làm tăng giá: **thang máy +15%**, **studio +11%**, **chung cư mini +7%**, **mới xây +6%**; nội thất **đầy đủ +23%**, **cao cấp +31%** (so với cơ bản). |
| 6 | Tin **môi giới** trông đắt hơn 11%, nhưng **sau khi kiểm soát loại phòng thì chênh lệch ≈ 0%**. |
| 7 | Giá điện phổ biến **4.000đ/số**; **cọc 1 tháng** là chuẩn (82% tin có ghi cọc). |
| 8 | Mô hình LightGBM + văn bản dự đoán giá với sai số trung bình **~0,66 triệu (MAPE 19%)**, R² = 0,56. |

### 💡 Phát hiện thú vị nhất: "Phòng có điều hòa lại *rẻ hơn*?"

![So sánh thô vs. kiểm soát](reports/figures/06_tho_vs_kiem_soat.png)

So sánh thô cho thấy tin có ghi "khép kín", "nóng lạnh", "điều hòa" **rẻ hơn** 8–18%. Lý do: đây là tiện ích *mặc định* ở phòng tầm trung trở lên
nên người đăng không ghi; chỉ phòng **giá rẻ, nhỏ, ở xa** mới cần liệt kê chúng. Đây là **biến gây nhiễu (confounding)**.
Sau khi dùng hồi quy để kiểm soát diện tích, quận và nội thất, hiệu ứng gần như biến mất — và các tiện ích *thực sự* tạo ra giá trị
(thang máy, studio) mới lộ diện.

<table>
<tr>
<td><img src="reports/figures/03_gia_theo_quan.png" alt="Giá theo quận"></td>
<td><img src="reports/figures/04_vi_tri.png" alt="Bản đồ và khoảng cách"></td>
</tr>
</table>

---

## 🔬 Phương pháp

### 1. Thu thập dữ liệu — [`src/crawl.py`](src/crawl.py)
- Dùng API công khai của Chợ Tốt (đã kiểm tra `robots.txt` cho phép), **giới hạn tốc độ** 1 request/1,2 s, có retry + exponential backoff.
- **Bảo vệ quyền riêng tư ngay từ khâu thu thập:** loại bỏ tên/ID người đăng, avatar, số nhà; **che số điện thoại** trong mô tả bằng regex;
  **làm tròn tọa độ** về ~100 m.
- Mỗi lần chạy lưu một snapshot theo ngày → có thể chạy định kỳ để theo dõi biến động giá.

### 2. Làm sạch & đặc trưng — [`src/clean.py`](src/clean.py)

| Bước | Số tin còn lại |
|---|---|
| Dữ liệu thô | 4.483 |
| Bỏ tin đăng lại (trùng tiêu đề + giá + diện tích + phường) | 4.416 |
| Bỏ tin **rao bán** bị đăng nhầm mục cho thuê ("Bán phòng trọ… 40 tỷ") | 4.411 |
| Lọc giá/diện tích theo ngưỡng hợp lý từng loại hình | 4.384 |
| Bỏ ngoại lai 1% hai đầu theo giá/m² | **4.331** |

- **Giữ lại tin thiếu diện tích** (~43% phòng trọ) thay vì xóa: chúng vẫn có ích cho phân tích theo giá; LightGBM xử lý được giá trị thiếu.
- Trích xuất **20 tiện ích** từ văn bản tiếng Việt bằng regex (điều hòa, gác xép, thang máy, giờ giấc tự do, ở ghép/KTX…), giá điện, tiền cọc,
  khoảng cách tới trung tâm (công thức Haversine).
- Regex diện tích được thiết kế để **không bắt nhầm khoảng cách** ("cách chợ 100m" ≠ 100 m²).

### 3. Phân tích thống kê — [`notebooks/01_phan_tich.ipynb`](notebooks/01_phan_tich.ipynb)
- EDA: phân bố giá, so sánh loại hình, giá theo quận/khoảng cách, giá theo diện tích.
- **Hồi quy hedonic** (OLS trên log giá, sai số chuẩn bền vững HC3) để ước lượng tác động % của từng tiện ích/quận khi đã kiểm soát các yếu tố khác.

![Tác động của tiện ích](reports/figures/hedonic_amenities.png)

### 4. Mô hình dự đoán — [`src/model.py`](src/model.py)

5-fold cross-validation trên 1.321 tin phòng trọ:

| Mô hình | MAE (triệu) | MAPE | R² |
|---|---|---|---|
| Baseline: trung vị theo quận | 1,01 | 33,4% | 0,04 |
| Ridge (đặc trưng có cấu trúc) | 0,77 | 22,8% | 0,42 |
| Chỉ văn bản: TF-IDF + Ridge | 0,76 | 22,6% | 0,38 |
| LightGBM | 0,72 | 20,8% | 0,47 |
| LightGBM + ràng buộc đơn điệu *(dùng cho dashboard)* | 0,78 | 22,5% | 0,40 |
| **⭐ LightGBM + văn bản (stacking)** | **0,66** | **18,8%** | **0,56** |

**Các quyết định kỹ thuật đáng chú ý:**
- **Stacking không rò rỉ dữ liệu:** dự đoán từ văn bản (TF-IDF) được đưa vào LightGBM như một đặc trưng; với tập train,
  đặc trưng này được tạo bằng **CV lồng nhau** để mô hình không "nhìn trộm" nhãn.
- **Ràng buộc đơn điệu (monotone constraints):** mô hình thường học được tương quan gây nhiễu ở trên — tích thêm "điều hòa" làm giá ước tính
  *giảm* từ 3,8 → 2,7 triệu. Mô hình cho dashboard được ràng buộc để thêm tiện ích / diện tích thì giá không giảm.
  Đánh đổi: R² 0,47 → 0,40, đổi lại hành vi **hợp lý và dễ giải thích** cho người dùng.
- **Khoảng giá trung thực:** khoảng giá trên dashboard lấy từ phân vị của **phần dư out-of-fold** (tương tự split-conformal) → phủ đúng **80%**
  tin mà mô hình chưa thấy.
- **Giải thích mô hình bằng SHAP.**
- **Phát hiện tin "giá hời":** tin có giá thực thấp hơn ≥20% so với dự đoán out-of-fold (đã loại tin ở ghép/KTX vốn không so sánh được).

### 5. Dashboard — [`app/dashboard.py`](app/dashboard.py)
Streamlit app giao diện sáng, chữ lớn dễ đọc (theme trong [`.streamlit/config.toml`](.streamlit/config.toml), font Fraunces + Be Vietnam Pro).
Thay vì đưa số liệu lên trước, trang đi theo câu hỏi của người thuê:

1. **Tìm theo ngân sách** — kéo ngân sách, tiêu đề cho biết thuê được bao nhiêu % phòng; bản đồ ô làm sáng các quận vừa túi tiền,
   chọn quận để xem giá trung vị và "phí vị trí" so với Hoàng Mai.
2. **Phòng này nên giá bao nhiêu?** — mô hình LightGBM thật: chọn quận, diện tích, nội thất, đặc điểm → giá hợp lý + khoảng 80%.
3. **Trả thêm cho gì là đáng?** — các hệ số hồi quy có ý nghĩa thống kê.
4. **Rẻ bất thường** — thẻ tin giá hời trong ngân sách đã chọn, kèm link tin gốc.
5. **Khám phá dữ liệu** — bản đồ, phân bố giá, bảng dữ liệu cho cả 3 loại hình.

---

## 🚀 Chạy dự án

```bash
# 1. Cài đặt
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt   # requirements.txt nếu chỉ cần chạy dashboard

# 2. Pipeline
python -m src.crawl     # thu thập dữ liệu mới (~3 phút)  — có thể bỏ qua, dùng data/processed sẵn có
python -m src.clean     # làm sạch + tạo đặc trưng
python -m src.model     # hồi quy hedonic + huấn luyện, đánh giá mô hình

# 3. Xem kết quả
jupyter notebook notebooks/01_phan_tich.ipynb
streamlit run app/dashboard.py
```

## 📁 Cấu trúc

```
hanoi-rent/
├── src/
│   ├── config.py          # đường dẫn, tham số
│   ├── crawl.py           # thu thập dữ liệu (rate limit, ẩn thông tin cá nhân)
│   ├── clean.py           # làm sạch, trích xuất tiện ích từ văn bản
│   └── model.py           # hồi quy hedonic, CV 6 mô hình, SHAP, tìm giá hời
├── notebooks/
│   └── 01_phan_tich.ipynb # phân tích chính (có lời giải thích)
├── app/dashboard.py       # Streamlit dashboard
├── data/
│   ├── raw/               # snapshot JSONL (không đưa lên git)
│   └── processed/         # listings.parquet / .csv, dự đoán
├── models/                # hệ số hồi quy, metrics.json, mô hình
└── reports/figures/       # biểu đồ
```

## ⚠️ Hạn chế & hướng phát triển

- **Một nguồn, một thời điểm** (tin đăng trong ~6 tuần, 11–12/2026, trên Chợ Tốt) → có thể lệch về phân khúc đăng trên Chợ Tốt.
  *Hướng phát triển:* lên lịch crawler định kỳ (cron / Airflow) để theo dõi biến động theo mùa (mùa nhập học tháng 8–9), thêm nguồn khác.
- **Giá đăng ≠ giá chốt** thực tế.
- ~43% tin thiếu diện tích; tiện ích được suy ra từ văn bản nên "không nhắc tới" ≠ "không có".
- Hồi quy cho thấy **tương quan có kiểm soát**, không phải quan hệ nhân quả.
- Dùng quận/huyện **cũ** (trước sắp xếp đơn vị hành chính 2025) vì quen thuộc với người đọc; dữ liệu vẫn có cột `phuong_moi` theo địa giới mới.

## 🔒 Đạo đức dữ liệu

Dữ liệu chỉ dùng cho mục đích học tập/phân tích. Không lưu thông tin cá nhân người đăng; số điện thoại được che; tọa độ được làm tròn.
Crawler tuân thủ `robots.txt` và giới hạn tốc độ để không gây tải cho máy chủ.
