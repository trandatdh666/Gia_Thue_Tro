"""Làm sạch dữ liệu thô + tạo đặc trưng (feature engineering).

Đầu vào : data/raw/*.jsonl  (snapshot mới nhất của mỗi danh mục)
Đầu ra  : data/processed/listings.parquet  (+ bản .csv để mở bằng Excel)

Cách chạy:  python -m src.clean
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (CATEGORIES, CENTER_LAT, CENTER_LON, DATA_PROCESSED,
                        DATA_RAW, INNER_DISTRICTS)
from src.crawl import mask_phone

# --------------------------------------------------------------------------
# 1. Đọc dữ liệu
# --------------------------------------------------------------------------

def latest_snapshot(cat_name: str) -> Path | None:
    files = sorted(DATA_RAW.glob(f"{cat_name}_*.jsonl"))
    return files[-1] if files else None


def load_raw() -> pd.DataFrame:
    frames = []
    for cat_name in CATEGORIES.values():
        path = latest_snapshot(cat_name)
        if path is None:
            print(f"! Chưa có dữ liệu cho {cat_name}")
            continue
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        df = pd.DataFrame(rows)
        # Che SĐT lần nữa (phòng khi snapshot cũ được tạo bởi bộ lọc yếu hơn)
        for col in ("subject", "body"):
            df[col] = df[col].map(mask_phone)
        df["loai"] = cat_name
        frames.append(df)
        print(f"Đọc {len(df):5d} tin từ {path.name}")
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# 2. Trích xuất tiện ích từ văn bản (tiêu đề + mô tả)
# --------------------------------------------------------------------------
# Regex viết cho tiếng Việt có dấu, so khớp không phân biệt hoa thường.
AMENITY_PATTERNS: dict[str, str] = {
    "dieu_hoa":       r"điều ho[àa]|máy lạnh|\bđh\b",
    "nong_lanh":      r"nóng lạnh|bình nóng",
    "may_giat":       r"máy giặt",
    "tu_lanh":        r"tủ lạnh",
    "gac_xep":        r"gác xép|gác lửng|\bgác\b",
    "khep_kin":       r"khép kín|wc riêng|vệ sinh riêng|vs riêng|nhà tắm riêng",
    "ban_cong":       r"ban công",
    "cua_so":         r"cửa sổ",
    "thang_may":      r"thang máy",
    "bep_rieng":      r"bếp riêng|kệ bếp|tủ bếp|bếp từ|bếp nấu",
    "gio_tu_do":      r"giờ giấc tự do|giờ tự do|tự do giờ|không chung chủ|ko chung chủ|k chung chủ",
    "an_ninh":        r"vân tay|camera|bảo vệ|an ninh",
    "pccc":           r"pccc|phòng cháy|chữa cháy",
    "cho_de_xe":      r"để xe|nhà xe|hầm xe",
    "ccmn":           r"chung cư mini|\bccmn\b",
    "studio":         r"studio",
    "duplex":         r"duplex",
    "moi_xay":        r"mới xây|mới tinh|mới 100|nhà mới|phòng mới",
    "gan_dai_hoc":    r"đại học|\bđh [a-zà-ỹ]|gần trường|sinh viên",
    # Thuê giường / ở ghép / KTX (không phải thuê nguyên phòng)
    "o_ghep":         (r"ở ghép|ở chung|share phòng|tuyển người|pass slot|\bslot\b|\bktx\b|"
                       r"ký túc|kí túc|giường tầng|sleep ?box|homestay giường|\bnữ ở\b|\bnam ở\b"),
}
AMENITY_COLS = list(AMENITY_PATTERNS)

_compiled = {k: re.compile(v, re.IGNORECASE) for k, v in AMENITY_PATTERNS.items()}

# Giá điện: "điện 3,5k", "điện 4k/số", "điện 3.800đ", "điện: 4000"
ELEC_RE = re.compile(
    r"điện[^\d\n]{0,12}(\d{1,2}(?:[.,]\d{1,3})?)\s*(k|nghìn|ngàn|đ|vnđ|/số|/kw)?",
    re.IGNORECASE)


def parse_electricity(text: str) -> float | None:
    """Trả về giá điện (nghìn đồng / số). None nếu không tìm thấy hợp lệ."""
    for m in ELEC_RE.finditer(text):
        num = m.group(1).replace(",", ".")
        try:
            v = float(num)
        except ValueError:
            continue
        # "3.800" (đồng) -> 3.8 ; "3800" -> 3.8 ; "4" hoặc "4k" -> 4
        if v >= 1000:
            v = v / 1000
        elif v >= 100:  # "380" gần như không phải giá điện
            continue
        if 1.5 <= v <= 6:  # giá điện thuê trọ thực tế 2.5k - 5k
            return v
    return None


# Đơn vị rõ ràng: 25m2, 25 m², 25 mét vuông
SIZE_RE = re.compile(
    r"(?<![\d.,])(\d{1,3}(?:[.,]\d)?)\s*(?:m2|m²|m\s*vuông|mét vuông|met vuong)",
    re.IGNORECASE)
# "m" trơn chỉ chấp nhận ngay sau từ khóa diện tích (tránh "cách 50m", "ra đường 100m")
SIZE_KW_RE = re.compile(
    r"(?:diện tích|\bdt\b|\bdtsd\b|rộng)\s*[:\-]?\s*(?:khoảng|tầm|~)?\s*"
    r"(\d{1,3}(?:[.,]\d)?)\s*m\b",
    re.IGNORECASE)


def parse_size(text: str, lo: float = 8, hi: float = 400) -> float | None:
    """Lấy diện tích (m²) đầu tiên hợp lệ xuất hiện trong văn bản."""
    for m in [*SIZE_RE.finditer(text), *SIZE_KW_RE.finditer(text)]:
        try:
            v = float(m.group(1).replace(",", "."))
        except ValueError:
            continue
        if lo <= v <= hi:
            return v
    return None


# Tin "bán" bị đăng nhầm vào mục cho thuê (trừ "bán kính", "bán hàng", "bán thời gian")
SELL_RE = re.compile(r"\bbán\b(?!\s*(?:kính|hàng|thời gian|trú))", re.IGNORECASE)


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    text = (df["subject"].fillna("") + " \n " + df["body"].fillna("")).str.lower()
    for col, rx in _compiled.items():
        df[col] = text.str.contains(rx).astype(int)
    df["gia_dien_k"] = text.map(parse_electricity)
    df["do_dai_mo_ta"] = df["body"].fillna("").str.len()
    return df


# --------------------------------------------------------------------------
# 3. Làm sạch & đặc trưng số
# --------------------------------------------------------------------------

def haversine_km(lat, lon, lat0=CENTER_LAT, lon0=CENTER_LON):
    lat, lon = np.radians(lat), np.radians(lon)
    lat0, lon0 = np.radians(lat0), np.radians(lon0)
    a = (np.sin((lat - lat0) / 2) ** 2
         + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


FURNISHING = {1: "Cao cấp", 2: "Đầy đủ", 3: "Cơ bản", 4: "Nhà trống"}

# Ngưỡng hợp lệ theo từng loại hình (giá: triệu/tháng, diện tích: m²)
VALID_RANGE = {
    "phong_tro": dict(price=(0.5, 20), size=(8, 80)),
    "can_ho":    dict(price=(2, 150),  size=(15, 400)),
    "nha_o":     dict(price=(2, 300),  size=(15, 1000)),
}


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log: dict[str, int] = {"ban_dau": len(df)}

    df = df.drop_duplicates("list_id")
    log["sau_bo_trung_id"] = len(df)

    # Tin đăng lại: cùng tiêu đề + giá + diện tích + phường -> giữ 1
    df = df.drop_duplicates(["loai", "subject", "price", "size", "ward"])
    log["sau_bo_tin_dang_lai"] = len(df)

    # Bỏ tin rao BÁN đăng nhầm mục
    df = df[~df["subject"].fillna("").str.contains(SELL_RE)].copy()
    log["sau_bo_tin_rao_ban"] = len(df)

    # Bổ sung diện tích còn thiếu bằng cách đọc tiêu đề + mô tả
    text = df["subject"].fillna("") + " \n " + df["body"].fillna("")
    missing = df["size"].isna()
    df["dien_tich_tu_mo_ta"] = 0
    df.loc[missing, "size"] = text[missing].map(parse_size)
    df.loc[missing & df["size"].notna(), "dien_tich_tu_mo_ta"] = 1
    log["dien_tich_bo_sung_tu_mo_ta"] = int(df["dien_tich_tu_mo_ta"].sum())

    # Diện tích có thể thiếu: GIỮ tin (vẫn dùng được cho phân tích giá),
    # chỉ loại tin có diện tích nằm ngoài khoảng hợp lý.
    df = df[df["price"].notna()].copy()
    df["gia_trieu"] = df["price"] / 1e6
    df["dien_tich"] = df["size"].astype(float)

    mask = pd.Series(False, index=df.index)
    for loai, r in VALID_RANGE.items():
        m = ((df["loai"] == loai)
             & df["gia_trieu"].between(*r["price"])
             & (df["dien_tich"].between(*r["size"]) | df["dien_tich"].isna()))
        mask |= m
    df = df[mask].copy()
    log["sau_loc_gia_dien_tich"] = len(df)

    df["gia_m2_nghin"] = df["gia_trieu"] * 1000 / df["dien_tich"]

    # Loại ngoại lai về giá/m² theo từng loại hình (1% mỗi đầu); tin thiếu diện tích giữ nguyên
    grp = df.groupby("loai")["gia_m2_nghin"]
    lo, hi = grp.transform(lambda s: s.quantile(0.01)), grp.transform(lambda s: s.quantile(0.99))
    df = df[df["gia_m2_nghin"].between(lo, hi) | df["gia_m2_nghin"].isna()].copy()
    log["sau_loc_ngoai_lai_gia_m2"] = len(df)

    # Vị trí
    df = df.rename(columns={"area_name": "quan", "ward_name": "phuong_cu",
                            "ward_name_v3": "phuong_moi", "street_name": "duong"})
    df["noi_thanh"] = df["quan"].isin(INNER_DISTRICTS).astype(int)
    ok = df["latitude"].between(20.5, 21.5) & df["longitude"].between(105.2, 106.2)
    df.loc[~ok, ["latitude", "longitude"]] = np.nan
    df["kc_trung_tam_km"] = haversine_km(df["latitude"], df["longitude"])

    # Nội thất, môi giới, tiền cọc
    df["noi_that"] = df.get("furnishing_rent").map(FURNISHING).fillna("Không rõ")
    df["moi_gioi"] = df.get("company_ad").fillna(False).astype(bool).astype(int)
    if "deposit" in df:
        df["coc_thang"] = (df["deposit"] / df["price"]).where(df["deposit"] > 0)
        df.loc[~df["coc_thang"].between(0.2, 12), "coc_thang"] = np.nan

    # Thời gian đăng
    df["ngay_dang"] = pd.to_datetime(df["list_time"], unit="ms").dt.tz_localize(
        "UTC").dt.tz_convert("Asia/Ho_Chi_Minh").dt.tz_localize(None)

    df = add_text_features(df)
    df["so_tien_ich"] = df[[c for c in AMENITY_COLS
                            if c not in ("ccmn", "studio", "duplex", "o_ghep",
                                         "gan_dai_hoc", "moi_xay")]].sum(axis=1)
    return df, log


KEEP = [
    "list_id", "loai", "subject", "body", "gia_trieu", "dien_tich", "gia_m2_nghin",
    "quan", "phuong_cu", "phuong_moi", "duong", "latitude", "longitude",
    "kc_trung_tam_km", "noi_thanh", "noi_that", "moi_gioi", "coc_thang",
    "number_of_images", "ngay_dang", "crawl_date", "rooms", "toilets",
    "gia_dien_k", "do_dai_mo_ta", "dien_tich_tu_mo_ta", "so_tien_ich", *AMENITY_COLS,
]


def main() -> None:
    raw = load_raw()
    df, log = clean(raw)
    df = df[[c for c in KEEP if c in df.columns]].reset_index(drop=True)

    print("\nPhễu làm sạch:")
    for k, v in log.items():
        print(f"  {k:28s} {v:6d}")
    print("\nSố tin theo loại hình:\n", df["loai"].value_counts().to_string())

    df.to_parquet(DATA_PROCESSED / "listings.parquet", index=False)
    df.drop(columns=["body"]).to_csv(DATA_PROCESSED / "listings.csv",
                                     index=False, encoding="utf-8-sig")
    (DATA_PROCESSED / "cleaning_log.json").write_text(
        json.dumps(log, indent=2), encoding="utf-8")
    print(f"\nĐã lưu -> {DATA_PROCESSED / 'listings.parquet'}")


if __name__ == "__main__":
    main()
