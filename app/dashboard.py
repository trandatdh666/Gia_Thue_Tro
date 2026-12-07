"""Dashboard giá thuê phòng trọ Hà Nội — giao diện sáng, chữ lớn.

Trang đi theo câu hỏi của người thuê:
  1. Với ngân sách X, tôi thuê được gì?        (dữ liệu thật)
  2. Phòng này nên giá bao nhiêu?              (mô hình LightGBM thật)
  3. Trả thêm cho gì là đáng?                  (hồi quy hedonic)
  4. Tin nào rẻ bất thường?                    (dự đoán out-of-fold)
  5. Khám phá dữ liệu (bản đồ, phân bố, bảng)  (cho người muốn xem sâu)

Chạy:  streamlit run app/dashboard.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROCESSED, MODELS  # noqa: E402
from src.model import LABELS  # noqa: E402

st.set_page_config(page_title="Trọ.hn — giá thuê trọ Hà Nội", page_icon="🏠", layout="wide")

# ----------------------------------------------------------------- Bảng màu
# Giao diện sáng: nền xám xanh rất nhạt, khối trắng, chữ xanh đen
INK, PANEL, LINE = "#F4F6F8", "#FFFFFF", "#DDE3EA"
# Chữ đậm, chữ phụ vẫn đạt độ tương phản >= 7:1 trên nền trắng
TEXT, MUTED, SOFT = "#0E1726", "#4A5568", "#2D3748"
# AMBER chỉ dùng làm NỀN (chữ tối đặt lên); chữ nhấn dùng ACCENT (cam đậm) cho đủ tương phản
AMBER, AMBER_INK, TEAL, ACCENT = "#F2B544", "#1A1406", "#0F766E", "#B45309"
SERIF = "Fraunces, Georgia, serif"

# Bản đồ ô: vị trí gần đúng theo địa lý (5 cột x 4 hàng)
TILE_LAYOUT = [
    "Quận Bắc Từ Liêm", "Quận Tây Hồ", "", "", "",
    "Quận Nam Từ Liêm", "Quận Cầu Giấy", "Quận Ba Đình", "Quận Hoàn Kiếm", "Quận Long Biên",
    "Quận Hà Đông", "Quận Thanh Xuân", "Quận Đống Đa", "Quận Hai Bà Trưng", "",
    "", "", "Quận Hoàng Mai", "Huyện Thanh Trì", "",
]
MIN_LISTINGS = 20  # quận có ít tin hơn: không đủ tin cậy để hiển thị giá


def short(q: str) -> str:
    return q.replace("Quận ", "").replace("Huyện ", "")


def fmt(v: float, nd: int = 1) -> str:
    """Số kiểu Việt Nam: 3,5"""
    return f"{v:.{nd}f}".replace(".", ",")


def num(n: int) -> str:
    """Số nguyên có dấu chấm phân cách hàng nghìn: 1.321"""
    return f"{n:,}".replace(",", ".")


def show(markup: str) -> None:
    """Chèn HTML; bỏ thụt đầu dòng để Markdown không biến nó thành khối code."""
    st.markdown("\n".join(line.strip() for line in markup.splitlines()),
                unsafe_allow_html=True)


# ----------------------------------------------------------------- CSS
show(f"""
<style>
.block-container {{max-width: 1480px; padding-top: 1rem; padding-bottom: 4rem}}
header[data-testid="stHeader"] {{background: transparent}}
h1, h2, h3 {{letter-spacing: -0.015em}}
/* Nhãn widget to, đậm, sáng */
[data-testid="stWidgetLabel"] p {{font-size: 22px !important; font-weight: 600; color: {TEXT}}}
[data-testid="stSliderThumbValue"] {{font-size: 22px; font-weight: 700}}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{font-size: 19px; color: {MUTED} !important; opacity: 1 !important}}
.eyebrow {{font-size: 19px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: {ACCENT}}}
.muted {{color: {MUTED}; font-size: 20px}}
.lead {{color: {SOFT}; font-size: 23px; line-height: 1.6}}
.stats {{display: flex; flex-direction: column; gap: 12px; margin-top: 8px}}
.stat {{background: {PANEL}; border: 1px solid {LINE}; border-radius: 16px; padding: 18px 22px; display: flex; align-items: center; gap: 22px}}
.stat b {{min-width: 150px}}
.stat b {{font-family: {SERIF}; font-size: 41px; font-weight: 700; color: {TEXT}; line-height: 1.1; white-space: nowrap}}
.stat span {{font-size: 20px; color: {MUTED}; line-height: 1.4}}
.tiles {{display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px}}
.tile {{box-shadow: 0 1px 2px rgba(14,23,38,.06); min-height: 128px; border-radius: 14px; padding: 12px 14px; box-sizing: border-box; gap: 8px;
        display: flex; flex-direction: column; justify-content: space-between; border: 3px solid transparent}}
.tile small {{font-size: 19px; font-weight: 700; line-height: 1.2}}
.tile b {{font-family: {SERIF}; font-size: 36px; line-height: 1}}
.legend {{display: flex; flex-wrap: wrap; gap: 18px; margin: 16px 0 20px; font-size: 19px; color: {SOFT}}}
.legend i {{display: inline-block; width: 18px; height: 18px; border-radius: 5px; vertical-align: -3px; margin-right: 8px}}
.detail {{background: {PANEL}; border: 1px solid {LINE}; border-radius: 16px; padding: 18px 20px; display: grid;
          grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 16px; margin-top: 6px}}
.detail span {{display: block; font-size: 19px; color: {MUTED}; margin-bottom: 4px}}
.detail b {{font-size: 29px}}
/* Khối ước tính: nền tối, kết quả nổi bật màu hổ phách */
.st-key-estimator {{background: {PANEL}; border-radius: 22px; padding: 32px; border: 1px solid {LINE}}}
.est-result {{display: flex; flex-direction: column; align-items: stretch; gap: 22px;
              margin-top: 16px; padding: 24px 28px; border-radius: 18px; background: {AMBER}; color: {AMBER_INK}}}
.est-result .lbl {{font-size: 22px; font-weight: 700}}
.est-big {{font-family: {SERIF}; font-size: 91px; font-weight: 700; line-height: 1; letter-spacing: -.03em}}
.est-big small {{font-size: 31px; font-weight: 600}}
.range {{position: relative; height: 16px; border-radius: 8px; background: #C98F22; margin-bottom: 10px}}
.range i {{position: absolute; top: -6px; width: 8px; height: 28px; border-radius: 4px; background: #FFF6E3;
           border: 2px solid {AMBER_INK}}}
.range-labels {{display: flex; justify-content: space-between; gap: 8px; white-space: nowrap; font-size: 22px; font-weight: 700}}
/* Khối "đáng tiền" */
.st-key-worth {{background: {PANEL}; border-radius: 22px; padding: 32px; border: 1px solid {LINE}}}
.worth-row {{display: flex; justify-content: space-between; align-items: center; padding: 14px 0;
             border-bottom: 1px solid {LINE}; font-size: 23px}}
.worth-row b {{font-family: {SERIF}; font-size: 31px; color: {TEAL}}}
/* Thẻ tin giá hời */
.deals {{display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 18px}}
.deal {{background: {PANEL}; border: 1px solid {LINE}; border-radius: 20px; padding: 24px;
        display: flex; flex-direction: column; gap: 14px}}
.deal .top {{display: flex; justify-content: space-between; align-items: center; font-size: 20px; color: {SOFT}}}
.deal .badge {{padding: 5px 12px; border-radius: 999px; background: {AMBER}; color: {AMBER_INK}; font-weight: 800}}
.deal .title {{font-size: 23px; font-weight: 600; line-height: 1.4; color: {TEXT}}}
.deal .price b {{font-family: {SERIF}; font-size: 43px}}
.deal .price s {{color: {MUTED}; margin-left: 10px; font-size: 23px}}
.deal a {{margin-top: auto; min-height: 52px; display: flex; align-items: center; justify-content: center;
          border-radius: 14px; background: {TEXT}; color: #FFFFFF !important; text-decoration: none;
          font-size: 22px; font-weight: 700}}
.deal a:hover {{background: #2A3748}}
.topbar {{display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 16px;
          padding-bottom: 20px; margin-bottom: 36px; border-bottom: 1px solid {LINE}}}
.topbar nav {{display: flex; flex-wrap: wrap; gap: 6px}}
.topbar nav a {{min-height: 48px; padding: 0 18px; display: inline-flex; align-items: center; border-radius: 999px;
                color: {SOFT} !important; text-decoration: none; font-size: 20px; font-weight: 500}}
.topbar nav a:hover {{background: #EEF1F4; color: {TEXT} !important}}
.logo {{font-family: {SERIF}; font-size: 41px; font-weight: 700; letter-spacing: -.02em}}
.hero {{font-family: {SERIF}; font-size: 77px; line-height: 1.05; font-weight: 500; margin: 16px 0 20px; text-wrap: balance}}
/* Màn hình hẹp: bản đồ ô -> danh sách 2 cột, chữ vừa màn hình */
@media (max-width: 760px) {{
  .hero {{font-size: 50px}}
  .tiles {{grid-template-columns: repeat(2, minmax(0, 1fr))}}
  .tiles > div:empty {{display: none}}
  .tile {{min-height: 0; flex-direction: row; align-items: center; padding: 14px}}
  .tile b {{font-size: 29px}}
  .est-big {{font-size: 67px}}
  .logo {{font-size: 34px}}
}}
</style>
""")


# ----------------------------------------------------------------- Dữ liệu
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PROCESSED / "listings.parquet")
    df["url"] = "https://www.chotot.com/" + df["list_id"].astype(str) + ".htm"
    return df


@st.cache_data
def load_predictions() -> pd.DataFrame:
    return pd.read_parquet(DATA_PROCESSED / "rooms_with_predictions.parquet")


@st.cache_resource
def load_model() -> dict:
    return joblib.load(MODELS / "lgbm_phong_tro.pkl")


@st.cache_data
def load_hedonic() -> pd.DataFrame:
    return pd.read_csv(MODELS / "hedonic_coefs.csv", index_col=0)


df = load_data()
rooms = df[df["loai"] == "phong_tro"]
hed = load_hedonic()
by_district = rooms.groupby("quan")["gia_trieu"].agg(["median", "size"])

# ----------------------------------------------------------------- Thanh trên cùng
show(f"""
<div class="topbar">
<div style="display:flex; align-items:baseline; gap:12px">
<span class="logo">Trọ<span style="color:{ACCENT}">.</span>hn</span>
<span class="muted">{num(len(rooms))} phòng trọ · cập nhật {pd.to_datetime(df['crawl_date'].max()):%d/%m/%Y}</span>
</div>
<nav aria-label="Mục chính">
<a href="#ngan-sach">Tìm theo ngân sách</a><a href="#uoc-tinh">Ước tính giá</a>
<a href="#dang-tien">Đáng tiền?</a><a href="#gia-hoi">Giá hời</a><a href="#kham-pha">Khám phá dữ liệu</a>
</nav>
</div>
""")

# ================================================================= 1. Ngân sách
st.markdown('<div id="ngan-sach"></div>', unsafe_allow_html=True)
left, right = st.columns([1, 1.3], gap="large")

with left:
    head = st.empty()  # tiêu đề nằm trên slider nhưng phụ thuộc giá trị của nó -> vẽ sau
    budget = st.slider("Kéo để đổi ngân sách mỗi tháng", 1.5, 8.0, 3.5, 0.5, key="budget", format="%.1f triệu")
    share = (rooms["gia_trieu"] <= budget).mean()
    with head.container():
        show(f"""
        <div class="eyebrow">Ngân sách của bạn</div>
        <h1 class="hero">
        Với <span style="color:{ACCENT}">{fmt(budget)} triệu</span>, bạn thuê được {share:.0%} phòng trọ Hà Nội.</h1>
        """)

    reliable = by_district[by_district["size"] >= MIN_LISTINGS]
    fit_n = int((reliable["median"] <= budget).sum())
    near = rooms[rooms["gia_trieu"].between(budget - 0.5, budget + 0.5) & rooms["dien_tich"].notna()]
    size_fit = f"{near['dien_tich'].median():.0f} m²" if len(near) >= 10 else "—"
    show(f"""
    <div class="stats">
    <div class="stat"><b>{fit_n}/{len(reliable)}</b><span>quận có giá trung vị vừa túi</span></div>
    <div class="stat"><b>{size_fit}</b><span>diện tích thường gặp ở mức giá này</span></div>
    <div class="stat"><b>+0,6 tr</b><span>tiền điện nếu dùng 150 số, giá 4k/số</span></div>
    </div>
    """)

with right:
    with st.container(border=False, key="mapbox"):
        st.markdown("### Quận nào vừa ngân sách?")
        tiles = []
        for q in TILE_LAYOUT:
            if not q:
                tiles.append('<div></div>')
                continue
            med, n = (by_district.loc[q, "median"], by_district.loc[q, "size"]) if q in by_district.index else (None, 0)
            if med is None or n < MIN_LISTINGS:
                bg, fg, price = "#EEF1F4", MUTED, "—"
            elif med <= budget:
                bg, fg, price = AMBER, AMBER_INK, fmt(med)
            else:
                bg, fg, price = "#E2E7ED", SOFT, fmt(med)
            ring = TEXT if q == st.session_state.get("picked", "Quận Cầu Giấy") else "transparent"
            tiles.append(f'<div class="tile" style="background:{bg}; color:{fg}; border-color:{ring}" '
                         f'title="{html.escape(q)}"><small>{short(q)}</small><b>{price}</b></div>')
        show(f'<div class="tiles">{"".join(tiles)}</div>'
             f'<div class="legend"><span><i style="background:{AMBER}"></i>Vừa ngân sách</span>'
             f'<span><i style="background:#E2E7ED; border:1px solid #B8C2CE"></i>Vượt ngân sách</span>'
             f'<span><i style="background:#EEF1F4; border:1px solid #B8C2CE"></i>Chưa đủ dữ liệu</span></div>')
        options = [q for q in TILE_LAYOUT if q and q in reliable.index]
        picked = st.selectbox("Xem chi tiết quận", options, key="picked",
                              index=options.index("Quận Cầu Giấy") if "Quận Cầu Giấy" in options else 0,
                              format_func=short)
        eff_key = f"Quận: {picked}"
        if picked == "Quận Hoàng Mai":
            eff, eff_color = "Mốc so sánh", TEXT
        elif eff_key in hed.index:
            p = hed.loc[eff_key, "pct"] * 100
            sig = hed.loc[eff_key, "p_value"] < 0.05
            eff = f"{'+' if p > 0 else '−'}{abs(p):.0f}%" + ("" if sig else ' <small style="font-weight:500; color:#4A5568">chưa rõ ràng</small>')
            eff_color = (ACCENT if p > 0 else TEAL) if sig else SOFT
        else:
            eff, eff_color = "—", SOFT
        show(f"""
        <div class="detail">
        <div><span>Giá trung vị</span><b>{fmt(by_district.loc[picked, 'median'])} tr</b></div>
        <div><span>Số tin</span><b>{by_district.loc[picked, 'size']}</b></div>
        <div><span>So với Hoàng Mai, cùng loại phòng</span><b style="color:{eff_color}">{eff}</b></div>
        </div>
                """)

st.write("")

# ================================================================= 2. Ước tính + 3. Đáng tiền
st.markdown('<div id="uoc-tinh"></div>', unsafe_allow_html=True)
est_col, worth_col = st.columns([3, 2], gap="medium")

with est_col:
    with st.container(key="estimator"):
        st.markdown("## Phòng này nên giá bao nhiêu?")
        bundle = load_model()
        q_opts = [q for q in bundle["categories"]["quan"] if q != "Khác"]
        a, b = st.columns(2)
        q_in = a.selectbox("Quận", q_opts, index=q_opts.index("Quận Cầu Giấy"), format_func=short, key="est_q")
        dt_in = b.slider("Diện tích (m²)", 10, 60, 25, key="est_size")
        nt_in = st.segmented_control("Nội thất", ["Cơ bản", "Đầy đủ", "Cao cấp"], default="Đầy đủ", key="est_nt")
        amen_map = {"Thang máy": "thang_may", "Studio": "studio", "Chung cư mini": "ccmn", "Mới xây": "moi_xay",
                    "Máy giặt": "may_giat", "Ban công": "ban_cong", "Gác xép": "gac_xep", "Ở ghép": "o_ghep"}
        amen_in = st.pills("Đặc điểm phòng", list(amen_map), selection_mode="multi", key="est_amen")

        loc = rooms[rooms["quan"] == q_in][["latitude", "longitude", "kc_trung_tam_km"]].median()
        row = {f: 0 for f in bundle["features"]}
        row.update(dien_tich=dt_in, latitude=loc["latitude"], longitude=loc["longitude"],
                   kc_trung_tam_km=loc["kc_trung_tam_km"], moi_gioi=0,
                   number_of_images=float(rooms["number_of_images"].median()),
                   quan=q_in, noi_that=nt_in or "Đầy đủ")
        for name in amen_in or []:
            row[amen_map[name]] = 1
        X = pd.DataFrame([row])[bundle["features"]]
        for c, levels in bundle["categories"].items():
            X[c] = pd.Categorical(X[c], categories=levels)
        pred = float(np.exp(bundle["model"].predict(X)[0]))
        lo, hi = pred * np.exp(bundle["resid_q10"]), pred * np.exp(bundle["resid_q90"])
        mark = (pred - lo) / (hi - lo) * 100
        show(f"""
        <div class="est-result">
        <div><div class="lbl">Giá hợp lý</div>
        <div class="est-big">{fmt(pred)}<small> tr/tháng</small></div></div>
        <div>
        <div class="range"><i style="left:calc({mark:.0f}% - 4px)"></i></div>
        <div class="range-labels">
        <span>{fmt(lo)} tr</span><span>8/10 phòng tương tự</span><span>{fmt(hi)} tr</span></div>
        </div></div>
        """)

with worth_col:
    with st.container(key="worth"):
        st.markdown('<div id="dang-tien"></div>', unsafe_allow_html=True)
        st.markdown("## Trả thêm cho gì là đáng?")
        sig = hed[(hed["p_value"] < 0.05) & (hed["pct"] > 0) & (hed.index != "log_dt")
                  & ~hed.index.str.startswith("Quận:")].sort_values("pct", ascending=False)
        names = {"Nội thất: Cao cấp": "Nội thất cao cấp", "Nội thất: Đầy đủ": "Nội thất đầy đủ"}
        rows_html = "".join(
            f'<div class="worth-row"><span>{names.get(i, LABELS.get(i, i))}</span><b>+{r.pct * 100:.0f}%</b></div>'
            for i, r in sig.iterrows() if i != "Nội thất: Không rõ")
        show(f"""
        <div class="eyebrow" style="color:{TEAL}">Đáng trả thêm</div>
        {rows_html}
        <div class="eyebrow" style="color:{SOFT}; margin-top:28px">Không làm giá đổi</div>
        <p class="lead" style="margin-top:10px">Điều hòa, nóng lạnh, khép kín, gác xép, ban công đều là
        tiêu chuẩn. Tin môi giới cũng không đắt hơn tin chính chủ khi so cùng loại phòng.</p>
        <p class="muted">Chênh lệch giá khi so cùng diện tích, quận và nội thất (hồi quy, p &lt; 0,05).</p>
        """)

st.write("")

# ================================================================= 4. Giá hời
st.markdown('<div id="gia-hoi"></div>', unsafe_allow_html=True)
pred_df = load_predictions()
deals = pred_df[(pred_df["chenh_lech_%"] <= -20) & (pred_df["o_ghep"] == 0)].sort_values("chenh_lech_%")
in_budget = deals[deals["gia_trieu"] <= budget]

h1, h2 = st.columns([3, 1], vertical_alignment="bottom")
with h1:
    st.markdown("## Rẻ bất thường")
    st.markdown(f'<p class="lead">Rẻ hơn ≥20% so với giá hợp lý mô hình dự đoán, trong ngân sách '
                f'{fmt(budget)} triệu. Có thể là giá hời, cũng có thể là tin mồi: hãy xem tận nơi.</p>',
                unsafe_allow_html=True)
n_show = h2.segmented_control("Hiện", [4, 8, 12], default=4, format_func=lambda n: f"{n} tin", key="n_deals")

cards = []
for _, d in in_budget.head(n_show or 4).iterrows():
    cards.append(f"""
    <article class="deal">
    <div class="top"><span>{'Ngoại thành' if d['quan'] == 'Khác' else short(str(d['quan']))}</span><span class="badge">{d['chenh_lech_%']:.0f}%</span></div>
    <div class="title">{html.escape(str(d['subject']))}</div>
    <div class="price"><b>{fmt(d['gia_trieu'])} tr</b><s>{fmt(d['gia_du_doan'])} tr</s></div>
    <a href="{d['url']}" target="_blank" rel="noopener">Xem tin gốc</a>
    </article>""")
if cards:
    show(f'<div class="deals">{"".join(cards)}</div>')
else:
    st.info("Không có tin rẻ bất thường nào trong ngân sách này.")
st.caption(f"{len(in_budget)} tin phù hợp · tổng cộng {len(deals)} tin rẻ bất thường (đã loại tin ở ghép, KTX).")

st.write("")

# ================================================================= 5. Khám phá dữ liệu
st.markdown('<div id="kham-pha"></div>', unsafe_allow_html=True)
st.markdown("## Khám phá dữ liệu")
LOAI = {"phong_tro": "Phòng trọ", "can_ho": "Căn hộ", "nha_o": "Nhà nguyên căn"}
loai = st.segmented_control("Loại hình", list(LOAI), default="phong_tro", format_func=LOAI.get, key="loai") \
    or "phong_tro"
d = df[df["loai"] == loai]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Số tin", num(len(d)))
k2.metric("Giá trung vị", f"{fmt(d['gia_trieu'].median())} tr")
k3.metric("Diện tích trung vị", f"{d['dien_tich'].median():.0f} m²")
k4.metric("Giá / m²", f"{d['gia_m2_nghin'].median():.0f}k")

PLOT = dict(template="plotly_white", paper_bgcolor=PANEL, plot_bgcolor=PANEL,
            font=dict(family="Be Vietnam Pro, sans-serif", color=TEXT))
tab_map, tab_dist, tab_table = st.tabs(["Bản đồ", "Phân bố giá", "Bảng dữ liệu"])

with tab_map:
    m = d.dropna(subset=["latitude", "longitude"])
    fig = px.scatter_map(
        m, lat="latitude", lon="longitude", color="gia_trieu",
        color_continuous_scale=["#FFE3A3", AMBER, "#C2410C", "#7C2D12"],
        range_color=(m["gia_trieu"].quantile(.05), m["gia_trieu"].quantile(.95)),
        hover_name="subject", hover_data={"gia_trieu": ":.1f", "dien_tich": True, "quan": True,
                                          "latitude": False, "longitude": False},
        labels={"gia_trieu": "Giá (tr)", "dien_tich": "m²", "quan": "Quận"},
        zoom=11, center={"lat": 21.015, "lon": 105.82}, height=560, map_style="carto-positron")
    fig.update_traces(marker=dict(size=8, opacity=0.8))
    fig.update_layout(**PLOT, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption("Tọa độ đã làm tròn khoảng 100 m để bảo vệ quyền riêng tư.")

with tab_dist:
    fig = px.histogram(d, x="gia_trieu", nbins=40, color_discrete_sequence=[AMBER],
                       labels={"gia_trieu": "Giá (triệu/tháng)"})
    fig.add_vline(d["gia_trieu"].median(), line_dash="dash", line_color=TEAL, annotation_text="Trung vị")
    fig.update_layout(**PLOT, yaxis_title="Số tin", bargap=0.06, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")

with tab_table:
    st.dataframe(
        d[["subject", "quan", "gia_trieu", "dien_tich", "noi_that", "url"]].sort_values("gia_trieu"),
        column_config={
            "subject": "Tiêu đề", "quan": "Quận",
            "gia_trieu": st.column_config.NumberColumn("Giá (tr)", format="%.1f"),
            "dien_tich": "m²", "noi_that": "Nội thất",
            "url": st.column_config.LinkColumn("Link", display_text="Xem tin")},
        hide_index=True, width="stretch", height=420)

show(f"""
<div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:12px; margin-top:32px;
padding-top:20px; border-top:1px solid {LINE}; font-size:16px; color:{MUTED}">
<span>{num(len(df))} tin cho thuê trên Chợ Tốt. Đã ẩn thông tin người đăng.</span>
<span>Giá đăng có thể khác giá chốt.</span>
</div>
""")
