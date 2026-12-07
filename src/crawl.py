"""Thu thập tin cho thuê tại Hà Nội từ API công khai của Chợ Tốt.

Nguyên tắc:
  * Gọi API chậm (REQUEST_DELAY_SEC giữa 2 request), có retry + backoff.
  * KHÔNG lưu thông tin cá nhân: bỏ tên/ID người đăng, avatar, số nhà;
    che số điện thoại trong tiêu đề & mô tả; làm tròn tọa độ (~100 m).
  * Mỗi lần chạy lưu một snapshot JSONL theo ngày -> có thể chạy lại
    nhiều ngày để theo dõi biến động giá.

Cách chạy:
    python -m src.crawl                 # tất cả danh mục
    python -m src.crawl --cat 1050      # chỉ phòng trọ
"""
from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from datetime import date

import requests

from src.config import (API_URL, CATEGORIES, DATA_RAW, PAGE_SIZE,
                        REGION_HANOI, REQUEST_DELAY_SEC, USER_AGENT)

# Các trường bị loại bỏ (thông tin cá nhân hoặc vô ích cho phân tích)
DROP_FIELDS = {
    "account_id", "account_name", "account_oid", "avatar", "full_name",
    "seller_info", "shop", "shop_alias", "street_number", "streetnumber_display",
    "image", "images", "image_thumbnails", "thumbnail_image", "webp_image",
    "videos", "special_display_images", "inspection_images", "pty_map",
    "pty_map_v2", "cta_buttons", "label_campaigns", "business_days",
    "average_rating_for_seller", "total_rating_for_seller", "sold_ads",
    "location", "feature_params",
}

# SĐT Việt Nam: 0xxx xxx xxx, +84..., có thể chứa dấu chấm/cách/gạch.
# Người đăng hay "lách" bộ lọc: dùng chữ O thay số 0, chữ số Unicode in đậm (𝟬𝟵𝟭…).
# -> chuẩn hóa NFKC, rồi che MỌI dãy >= 9 chữ số (chấp nhận che nhầm vài dãy số khác).
PHONE_RE = re.compile(r"(?:\+?84|[0Oo])(?:[\s.\-]?\d){8,10}")
LONG_DIGITS_RE = re.compile(r"\d(?:[\s.\-]?\d){8,}")


def mask_phone(text: str | None) -> str | None:
    if not text:
        return text
    text = unicodedata.normalize("NFKC", text)
    text = PHONE_RE.sub("[SĐT]", text)
    return LONG_DIGITS_RE.sub("[SĐT]", text)


def sanitize(ad: dict) -> dict:
    out = {}
    for k, v in ad.items():
        if k in DROP_FIELDS:
            continue
        # chỉ giữ giá trị đơn giản (số, chuỗi, bool) cho dễ xử lý
        if isinstance(v, (dict, list)):
            continue
        out[k] = v
    for k in ("subject", "body"):
        out[k] = mask_phone(out.get(k))
    for k in ("latitude", "longitude"):
        if isinstance(out.get(k), (int, float)):
            out[k] = round(out[k], 3)  # ~100 m, đủ cho phân tích theo khu vực
    return out


def fetch_page(session: requests.Session, cg: int, offset: int,
               retries: int = 4) -> dict:
    params = {"region_v2": REGION_HANOI, "cg": cg, "st": "u",
              "limit": PAGE_SIZE, "o": offset}
    for attempt in range(retries):
        try:
            r = session.get(API_URL, params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code} (offset={offset}), thử lại...")
        except requests.RequestException as e:
            print(f"  Lỗi mạng: {e}, thử lại...")
        time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"Không lấy được trang cg={cg} offset={offset}")


def crawl_category(session: requests.Session, cg: int) -> list[dict]:
    name = CATEGORIES[cg]
    first = fetch_page(session, cg, 0)
    total = first.get("total") or 0
    print(f"[{name}] tổng số tin theo API: {total}")

    seen: dict[int, dict] = {}
    page, offset = first, 0
    while True:
        ads = page.get("ads") or []
        for ad in ads:
            ad = sanitize(ad)
            seen[ad["list_id"]] = ad
        print(f"  offset={offset:5d}  +{len(ads):2d}  -> {len(seen)} tin duy nhất")
        offset += PAGE_SIZE
        if not ads or offset >= total:
            break
        time.sleep(REQUEST_DELAY_SEC)
        page = fetch_page(session, cg, offset)
    return list(seen.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", type=int, nargs="*", default=list(CATEGORIES))
    args = ap.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    today = date.today().isoformat()

    for cg in args.cat:
        ads = crawl_category(session, cg)
        path = DATA_RAW / f"{CATEGORIES[cg]}_{today}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for ad in ads:
                ad["crawl_date"] = today
                f.write(json.dumps(ad, ensure_ascii=False) + "\n")
        print(f"[{CATEGORIES[cg]}] đã lưu {len(ads)} tin -> {path.name}\n")
        time.sleep(REQUEST_DELAY_SEC)


if __name__ == "__main__":
    main()
