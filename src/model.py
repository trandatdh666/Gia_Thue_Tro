"""Mô hình hóa giá thuê PHÒNG TRỌ Hà Nội.

Phần 1 - Hồi quy hedonic (OLS, log giá):
    Ước lượng mỗi tiện ích / đặc điểm làm giá thay đổi bao nhiêu %
    KHI ĐÃ KIỂM SOÁT diện tích và quận -> tránh kết luận sai do biến gây nhiễu.

Phần 2 - Mô hình dự đoán:
    So sánh 5 mô hình bằng 5-fold cross-validation:
      (a) Baseline: giá trung vị theo quận
      (b) Ridge regression (one-hot)
      (c) Chỉ văn bản: TF-IDF + Ridge
      (d) LightGBM trên đặc trưng có cấu trúc (dự đoán log giá)
          + biến thể có ràng buộc đơn điệu (monotone constraints)
      (e) Stacking: LightGBM + dự đoán từ văn bản  <- chính xác nhất
    Sau đó huấn luyện LightGBM có ràng buộc đơn điệu (cho công cụ ước tính trên
    dashboard) trên toàn bộ dữ liệu, kèm KHOẢNG giá hợp lý tính từ phần dư
    out-of-fold, và dùng dự đoán out-of-fold của (e) để tìm tin "giá hời".

Cách chạy:  python -m src.model
"""
from __future__ import annotations

import json
import warnings

import joblib
import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.clean import AMENITY_COLS
from src.config import DATA_PROCESSED, FIGURES, MODELS

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
SEED = 42

# Nhãn tiếng Việt cho biểu đồ
LABELS = {
    "dieu_hoa": "Điều hòa", "nong_lanh": "Nóng lạnh", "may_giat": "Máy giặt",
    "tu_lanh": "Tủ lạnh", "gac_xep": "Gác xép", "khep_kin": "Khép kín",
    "ban_cong": "Ban công", "cua_so": "Cửa sổ", "thang_may": "Thang máy",
    "bep_rieng": "Bếp riêng", "gio_tu_do": "Giờ tự do/không chung chủ",
    "an_ninh": "An ninh (vân tay/camera)", "pccc": "PCCC", "cho_de_xe": "Chỗ để xe",
    "ccmn": "Chung cư mini", "studio": "Studio", "duplex": "Duplex",
    "moi_xay": "Mới xây", "gan_dai_hoc": "Gần trường ĐH / cho SV",
    "o_ghep": "Ở ghép", "moi_gioi": "Tin môi giới", "dien_tich": "Diện tích",
    "kc_trung_tam_km": "Khoảng cách tới Hồ Gươm", "latitude": "Vĩ độ",
    "longitude": "Kinh độ", "number_of_images": "Số ảnh", "quan": "Quận",
    "noi_that": "Nội thất", "so_tien_ich": "Số tiện ích",
}

NUM_FEATURES = ["dien_tich", "latitude", "longitude", "kc_trung_tam_km",
                "number_of_images", "moi_gioi", *AMENITY_COLS]
CAT_FEATURES = ["quan", "noi_that"]
FEATURES = NUM_FEATURES + CAT_FEATURES

# Ràng buộc đơn điệu cho mô hình ƯỚC TÍNH GIÁ trên dashboard:
#   +1: thêm tiện ích / tăng diện tích thì giá không được giảm
#   -1: ở ghép / thuê giường thì giá không được tăng
# Lý do: không ràng buộc, mô hình học được "tin có nhắc tới điều hòa/khép kín thì rẻ hơn"
# (biến gây nhiễu từ cách viết tin) -> người dùng tích thêm tiện ích lại thấy giá GIẢM.
# Đánh đổi: R² CV giảm (xem metrics.json), nhưng hành vi hợp lý, dễ giải thích.
_MONO_NEG, _MONO_FREE = {"o_ghep"}, {"gan_dai_hoc"}
MONOTONE = [
    (-1 if f in _MONO_NEG else 0 if f in _MONO_FREE else 1)
    if f in (*AMENITY_COLS, "dien_tich") else 0
    for f in FEATURES
]


def load_rooms() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PROCESSED / "listings.parquet")
    df = df[df["loai"] == "phong_tro"].reset_index(drop=True)
    # Gộp quận/huyện ít tin (<15) thành "Khác" để mô hình ổn định
    counts = df["quan"].value_counts()
    df["quan"] = df["quan"].where(df["quan"].map(counts) >= 15, "Khác")
    df["quan"] = df["quan"].fillna("Khác")
    return df


# --------------------------------------------------------------------------
# Phần 1: Hồi quy hedonic
# --------------------------------------------------------------------------

def hedonic_regression(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=["dien_tich"]).copy()
    d["log_gia"] = np.log(d["gia_trieu"])
    d["log_dt"] = np.log(d["dien_tich"])
    amen = [c for c in AMENITY_COLS if d[c].sum() >= 20]
    formula = ("log_gia ~ log_dt + " + " + ".join(amen) + " + moi_gioi"
               " + C(quan, Treatment('Quận Hoàng Mai'))"
               " + C(noi_that, Treatment('Cơ bản'))")
    res = smf.ols(formula, data=d).fit(cov_type="HC3")  # sai số chuẩn bền vững

    (MODELS / "hedonic_summary.txt").write_text(str(res.summary()), encoding="utf-8")
    print(f"\n[Hedonic OLS] n={int(res.nobs)}  R²={res.rsquared:.3f}  "
          f"R²adj={res.rsquared_adj:.3f}")

    ci = res.conf_int()
    out = pd.DataFrame({
        "he_so": res.params, "p_value": res.pvalues,
        "ci_lo": ci[0], "ci_hi": ci[1],
    }).drop(index="Intercept")
    # log-linear: thay đổi % = exp(b) - 1 (riêng log_dt là độ co giãn, giữ nguyên)
    is_elasticity = out.index == "log_dt"
    for src, dst in (("he_so", "pct"), ("ci_lo", "pct_ci_lo"), ("ci_hi", "pct_ci_hi")):
        out[dst] = np.where(is_elasticity, out[src], np.exp(out[src]) - 1)
    # "C(quan, Treatment('Quận Hoàng Mai'))[T.Quận Ba Đình]" -> "Quận: Quận Ba Đình"
    out.index = (out.index.str.replace(r"C\(quan.*?\)\)\[T\.", "Quận: ", regex=True)
                 .str.replace(r"C\(noi_that.*?\)\)\[T\.", "Nội thất: ", regex=True)
                 .str.replace("]", ""))
    out.to_csv(MODELS / "hedonic_coefs.csv", encoding="utf-8-sig")
    print(f"  Độ co giãn giá theo diện tích: {res.params['log_dt']:.2f} "
          f"(diện tích +10% -> giá +{res.params['log_dt']*10:.1f}%)")

    _plot_hedonic(out, amen + ["moi_gioi"])
    return out


def _plot_hedonic(out: pd.DataFrame, cols: list[str]) -> None:
    d = out.loc[cols].copy()
    d["label"] = [LABELS.get(c, c) for c in d.index]
    d = d.sort_values("pct")
    sig = d["p_value"] < 0.05
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = np.where(~sig, "#b0b0b0", np.where(d["pct"] > 0, "#2a9d8f", "#e76f51"))
    ax.barh(d["label"], d["pct"] * 100, color=colors)
    ax.errorbar(d["pct"] * 100, d["label"],
                xerr=[(d["pct"] - d["pct_ci_lo"]) * 100, (d["pct_ci_hi"] - d["pct"]) * 100],
                fmt="none", ecolor="#333", elinewidth=1, capsize=2)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("Chênh lệch giá thuê (%) khi đã kiểm soát diện tích, quận, nội thất")
    ax.set_title("Mỗi tiện ích ảnh hưởng giá phòng trọ bao nhiêu?\n"
                 "(màu xám = không có ý nghĩa thống kê, p ≥ 0.05; thanh đen = KTC 95%)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "hedonic_amenities.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Phần 2: Mô hình dự đoán
# --------------------------------------------------------------------------

def _lgb(objective="regression", alpha=None, monotone=False) -> lgb.LGBMRegressor:
    params = dict(n_estimators=700, learning_rate=0.03, num_leaves=15,
                  min_child_samples=15, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
                  verbose=-1)
    if objective == "quantile":
        params.update(objective="quantile", alpha=alpha)
    if monotone:
        params.update(monotone_constraints=MONOTONE,
                      monotone_constraints_method="advanced")
    return lgb.LGBMRegressor(**params)


def _prep_lgb(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in CAT_FEATURES:
        X[c] = X[c].astype("category")
    return X


def _ridge() -> object:
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    return make_pipeline(pre, RidgeCV(alphas=np.logspace(-2, 3, 20)))


def _text(df: pd.DataFrame) -> pd.Series:
    return (df["subject"].fillna("") + " " + df["body"].fillna("")).str.lower()


def _text_model() -> object:
    """TF-IDF (từ đơn + cụm 2 từ) + Ridge: dự đoán log giá chỉ từ văn bản."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                        max_features=20000),
        Ridge(alpha=3.0))


def _oof_text(text: pd.Series, ly: np.ndarray, seed: int = 1) -> np.ndarray:
    """Dự đoán out-of-fold của mô hình văn bản (dùng làm đặc trưng stacking,
    tránh rò rỉ: mỗi dòng được dự đoán bởi mô hình KHÔNG thấy dòng đó)."""
    out = np.zeros(len(text))
    for a, b in KFold(5, shuffle=True, random_state=seed).split(text):
        out[b] = _text_model().fit(text.iloc[a], ly[a]).predict(text.iloc[b])
    return out


def _metrics(y, p) -> dict:
    return {"MAE_trieu": round(mean_absolute_error(y, p), 3),
            "MAPE_%": round(mean_absolute_percentage_error(y, p) * 100, 1),
            "R2": round(r2_score(y, p), 3)}


def cross_validate(df: pd.DataFrame) -> tuple[dict, np.ndarray]:
    X, y = df[FEATURES], df["gia_trieu"].values
    ly, text = np.log(y), _text(df)
    kf = KFold(5, shuffle=True, random_state=SEED)
    oof = {k: np.zeros(len(df)) for k in
           ("baseline", "ridge", "text_tfidf", "lightgbm", "lightgbm_monotone",
            "lightgbm_text")}

    for tr, te in kf.split(X):
        # (a) Baseline: trung vị theo quận
        med = df.iloc[tr].groupby("quan")["gia_trieu"].median()
        oof["baseline"][te] = df.iloc[te]["quan"].map(med).fillna(np.median(y[tr]))
        # (b) Ridge trên log giá
        r = _ridge().fit(X.iloc[tr], np.log(y[tr]))
        oof["ridge"][te] = np.exp(r.predict(X.iloc[te]))
        # (c) LightGBM trên log giá
        m = _lgb().fit(_prep_lgb(X.iloc[tr]), ly[tr])
        oof["lightgbm"][te] = np.exp(m.predict(_prep_lgb(X.iloc[te])))
        mm = _lgb(monotone=True).fit(_prep_lgb(X.iloc[tr]), ly[tr])
        oof["lightgbm_monotone"][te] = np.exp(mm.predict(_prep_lgb(X.iloc[te])))
        # (d) Chỉ văn bản: TF-IDF + Ridge
        t = _text_model().fit(text.iloc[tr], ly[tr])
        text_te = t.predict(text.iloc[te])
        oof["text_tfidf"][te] = np.exp(text_te)
        # (e) Stacking: LightGBM + dự đoán từ văn bản làm 1 đặc trưng.
        #     Đặc trưng văn bản cho tập train là OOF lồng nhau -> không rò rỉ.
        text_tr = _oof_text(text.iloc[tr], ly[tr])
        ms = _lgb().fit(_prep_lgb(X.iloc[tr]).assign(text_pred=text_tr), ly[tr])
        oof["lightgbm_text"][te] = np.exp(
            ms.predict(_prep_lgb(X.iloc[te]).assign(text_pred=text_te)))

    results = {k: _metrics(y, v) for k, v in oof.items()}
    has_size = df["dien_tich"].notna().values
    results["lightgbm_text (tin có diện tích)"] = _metrics(
        y[has_size], oof["lightgbm_text"][has_size])
    results["lightgbm_text (tin thiếu diện tích)"] = _metrics(
        y[~has_size], oof["lightgbm_text"][~has_size])
    print("\n[5-fold CV] Sai số dự đoán giá phòng trọ:")
    print(pd.DataFrame(results).T.to_string())
    return results, oof


def train_final(df: pd.DataFrame, oof_monotone: np.ndarray) -> dict:
    """Mô hình cho dashboard: LightGBM có ràng buộc đơn điệu.

    Khoảng giá: LightGBM không hỗ trợ ràng buộc đơn điệu với hàm mục tiêu quantile,
    nên dùng phân vị 10% / 90% của PHẦN DƯ out-of-fold (log giá thực - log dự đoán).
    Khoảng = dự đoán × exp(phân vị). Vì phần dư lấy từ dữ liệu mô hình chưa thấy,
    tỷ lệ phủ ~80% là trung thực (tương tự split-conformal prediction).
    """
    X, y = _prep_lgb(df[FEATURES]), df["gia_trieu"].values
    model = _lgb(monotone=True).fit(X, np.log(y))
    resid = np.log(y) - np.log(oof_monotone)
    r10, r90 = np.quantile(resid, [0.1, 0.9])
    categories = {c: list(X[c].cat.categories) for c in CAT_FEATURES}
    joblib.dump({"model": model, "resid_q10": float(r10), "resid_q90": float(r90),
                 "features": FEATURES, "categories": categories},
                MODELS / "lgbm_phong_tro.pkl")
    cover = np.mean((resid >= r10) & (resid <= r90))
    print(f"\n[Khoảng giá] dự đoán × [{np.exp(r10):.2f}, {np.exp(r90):.2f}] "
          f"— tỷ lệ phủ out-of-fold: {cover:.0%}")

    # SHAP: giải thích mô hình
    explainer = shap.TreeExplainer(model)
    sv = explainer(X)
    sv.feature_names = [LABELS.get(f, f) for f in FEATURES]
    plt.figure()
    shap.plots.bar(sv, max_display=15, show=False)
    plt.title("Mức độ quan trọng của đặc trưng (mean |SHAP|, thang log giá)")
    plt.tight_layout()
    plt.savefig(FIGURES / "shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    plt.figure()
    shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(FIGURES / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    return {"interval_multiplier": [round(float(np.exp(r10)), 3), round(float(np.exp(r90)), 3)],
            "interval_coverage_oof": round(float(cover), 3)}


def find_deals(df: pd.DataFrame, oof_pred: np.ndarray) -> pd.DataFrame:
    """Tin có giá thấp hơn >= 20% so với mức mô hình dự đoán (out-of-fold).
    Bỏ qua tin ở ghép / KTX (thuê giường) vì không so sánh được với thuê nguyên phòng."""
    d = df[["list_id", "subject", "quan", "phuong_moi", "gia_trieu", "dien_tich",
            "noi_that", "latitude", "longitude", "o_ghep"]].copy()
    d["gia_du_doan"] = oof_pred.round(2)
    d["chenh_lech_%"] = ((d["gia_trieu"] / d["gia_du_doan"] - 1) * 100).round(1)
    d["url"] = "https://www.chotot.com/" + d["list_id"].astype(str) + ".htm"
    d.to_parquet(DATA_PROCESSED / "rooms_with_predictions.parquet", index=False)
    deals = d[(d["chenh_lech_%"] <= -20) & (d["o_ghep"] == 0)].sort_values("chenh_lech_%")
    print(f"\n[Giá hời] {len(deals)} tin rẻ hơn ≥20% so với dự đoán "
          f"({len(deals) / len(d):.0%} tổng số tin)")
    return deals


def main() -> None:
    df = load_rooms()
    print(f"Số tin phòng trọ dùng để mô hình hóa: {len(df)}")
    hedonic_regression(df)
    results, oof = cross_validate(df)
    interval = train_final(df, oof["lightgbm_monotone"])
    find_deals(df, oof["lightgbm_text"])
    (MODELS / "metrics.json").write_text(
        json.dumps({"n": len(df), "cv": results, "dashboard_interval": interval},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
