"""Cấu hình chung cho dự án."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"

for _p in (DATA_RAW, DATA_PROCESSED, FIGURES, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

# --- Nguồn dữ liệu: API công khai của Chợ Tốt (robots.txt cho phép thu thập) ---
API_URL = "https://gateway.chotot.com/v1/public/ad-listing"
REGION_HANOI = 12000

# Mã danh mục -> tên ngắn dùng trong dự án
CATEGORIES = {
    1050: "phong_tro",   # Phòng trọ  (đối tượng phân tích chính)
    1010: "can_ho",      # Căn hộ / chung cư cho thuê  (để so sánh)
    1020: "nha_o",       # Nhà nguyên căn cho thuê     (để so sánh)
}

PAGE_SIZE = 50
REQUEST_DELAY_SEC = 1.2   # lịch sự với server: ~1 request / 1.2 giây
USER_AGENT = "Mozilla/5.0 (educational data-analysis project)"

# Nhóm quận nội thành / ngoại thành (dùng cho phân tích)
INNER_DISTRICTS = {
    "Quận Ba Đình", "Quận Hoàn Kiếm", "Quận Hai Bà Trưng", "Quận Đống Đa",
    "Quận Tây Hồ", "Quận Cầu Giấy", "Quận Thanh Xuân", "Quận Hoàng Mai",
    "Quận Long Biên", "Quận Hà Đông", "Quận Bắc Từ Liêm", "Quận Nam Từ Liêm",
}

# Tọa độ Hồ Hoàn Kiếm - dùng làm "trung tâm" để tính khoảng cách
CENTER_LAT, CENTER_LON = 21.0285, 105.8522
