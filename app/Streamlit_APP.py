import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import lightgbm as lgb

st.set_page_config(page_title="ML15 - Dự báo Năng lượng Tòa nhà (BDG2)", layout="wide")

WORK_DIR = os.environ.get("WORK_DIR", os.path.join(os.path.dirname(__file__), "..", "data", "processed"))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "models"))
METER_NAMES = {0: "electricity (Điện)", 1: "chilledwater (Nước lạnh)", 2: "steam (Hơi nước)", 3: "hotwater (Nước nóng)"}

@st.cache_data
def load_metadata():
    bldg = pd.read_parquet(os.path.join(WORK_DIR, "building_features.parquet"))
    daily = pd.read_parquet(os.path.join(WORK_DIR, "app_daily_2017.parquet"))
    return bldg, daily

@st.cache_data
def load_shap_data():
    weather = pd.read_parquet(os.path.join(WORK_DIR, "weather_features.parquet"))
    cal = pd.read_parquet(os.path.join(WORK_DIR, "calendar_features.parquet"))
    stats = pd.read_parquet(os.path.join(WORK_DIR, "meter_hour_stats_2016.parquet"))
    return weather, cal, stats

@st.cache_resource
def load_model():
    model_path = os.path.join(MODEL_DIR, "lgbm_final_2016.txt")
    feat_path = os.path.join(MODEL_DIR, "features.json")
    if not (os.path.exists(model_path) and os.path.exists(feat_path)):
        return None, None
    booster = lgb.Booster(model_file=model_path)
    with open(feat_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return booster, meta["features"]

st.title("🏢 Dự báo Năng lượng Tòa nhà & Đo lường Tiết kiệm (BDG2 - ML15)")
st.caption("Mô hình LightGBM huấn luyện trên năm 2016 (đã lọc chuỗi lỗi) — Đánh giá & mô phỏng trên năm 2017.")

bldg, daily = load_metadata()
if daily.empty:
    st.error("Chưa có dữ liệu. Hãy chạy notebook `04_analysis_and_export.ipynb` trước.")
    st.stop()

# --- SIDEBAR ---
st.sidebar.header("⚙️ Tùy chọn hiển thị")
bldg_list = sorted(daily["building_id"].astype(str).unique())
sel_bldg = st.sidebar.selectbox("Chọn tòa nhà (building_id)", bldg_list)

bldg_meters = sorted(daily[daily["building_id"].astype(str) == sel_bldg]["meter"].unique())
sel_meter = st.sidebar.selectbox("Chọn loại công tơ", bldg_meters, format_func=lambda m: METER_NAMES.get(m, str(m)))

granularity = st.sidebar.radio("Độ phân giải thời gian", ["Theo ngày (Daily)", "Theo tuần (Weekly)"])

st.sidebar.divider()
st.sidebar.subheader("🌱 Mô phỏng đo tiết kiệm (Retrofit)")
retrofit_date = st.sidebar.date_input("Ngày bắt đầu cải tạo", value=pd.Timestamp("2017-07-01").date(),
                                      min_value=pd.Timestamp("2017-01-01").date(),
                                      max_value=pd.Timestamp("2017-12-31").date())
reduction_pct = st.sidebar.slider("Mức giảm giả định sau cải tạo (%)", min_value=0, max_value=50, value=15, step=1)

# --- LỌC DỮ LIỆU ---
sub = daily[(daily["building_id"].astype(str) == sel_bldg) & (daily["meter"] == sel_meter)].copy()
sub = sub.sort_values("date")
info = bldg[bldg["building_id"].astype(str) == sel_bldg].iloc[0]

# --- METRICS TỔNG QUAN ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Khu vực (site_id)", str(info["site_id"]))
c2.metric("Mục đích sử dụng", str(info["primaryspaceusage"]))
sqm = np.expm1(float(info["log_sqm"])) if pd.notna(info["log_sqm"]) else np.nan
c3.metric("Diện tích sàn", f"{sqm:,.0f} m²" if pd.notna(sqm) else "N/A")
rmsle_b = float(np.sqrt(np.mean((np.log1p(sub["pred_kwh"].clip(0)) - np.log1p(sub["meter_reading"].clip(0))) ** 2)))
c4.metric("RMSLE 2017 (trung bình ngày)", f"{rmsle_b:.4f}")

# --- TÍNH TIẾT KIỆM ---
# Số liệu 2017 không có cải tạo thật, nên "thực tế sau cải tạo" = số đo thật x (1 - mức giảm giả định).
# Tiết kiệm = mức nền dự báo - thực tế sau cải tạo (gồm cả sai số của mô hình).
hours = sub["n_hours"] if "n_hours" in sub else 24
sub["after_retrofit"] = sub["date"] >= pd.Timestamp(retrofit_date)
before_mask = ~sub["after_retrofit"]
actual_before = float((sub["meter_reading"] * hours)[before_mask].sum())
pred_before = float((sub["pred_kwh"] * hours)[before_mask].sum())
nmbe = (actual_before - pred_before) / actual_before * 100 if actual_before > 0 else np.nan

calibrate = st.sidebar.checkbox("Hiệu chỉnh mức nền theo giai đoạn trước cải tạo", value=False)
if calibrate and pred_before > 0 and actual_before > 0:
    sub["pred_kwh"] = sub["pred_kwh"] * (actual_before / pred_before)

sub["simulated_actual"] = np.where(sub["after_retrofit"], sub["meter_reading"] * (1 - reduction_pct / 100.0), sub["meter_reading"])
after = sub[sub["after_retrofit"]]
after_hours = after["n_hours"] if "n_hours" in after else 24
total_baseline = float((after["pred_kwh"] * after_hours).sum())
total_after = float((after["simulated_actual"] * after_hours).sum())
total_saved = total_baseline - total_after
assumed_saved = float((after["meter_reading"] * after_hours).sum()) * reduction_pct / 100.0

# --- VẼ BIỂU ĐỒ DỰ BÁO VS THỰC TẾ ---
plot_df = sub.set_index("date")[["meter_reading", "pred_kwh", "simulated_actual"]]
if granularity == "Theo tuần (Weekly)":
    plot_df = plot_df.resample("W").mean()

fig = go.Figure()
fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["meter_reading"], mode="lines", name="Thực tế 2017", line=dict(color="#1f77b4", width=1.8)))
fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["pred_kwh"], mode="lines", name="Mức nền dự báo (Baseline)", line=dict(color="#ff7f0e", width=1.8, dash="dash")))
if reduction_pct > 0:
    after_plot = plot_df[plot_df.index >= pd.Timestamp(retrofit_date)]
    fig.add_trace(go.Scatter(x=after_plot.index, y=after_plot["simulated_actual"], mode="lines",
                             name=f"Giả định sau cải tạo (-{reduction_pct}%)", line=dict(color="#2ca02c", width=2.2)))

fig.add_vline(x=pd.Timestamp(retrofit_date), line_dash="dot", line_color="green")
fig.update_layout(title=f"Tiêu thụ năng lượng 2017 — {sel_bldg} | {METER_NAMES.get(sel_meter, sel_meter)}",
                  xaxis_title="Thời gian", yaxis_title="Tiêu thụ trung bình (kWh/giờ)",
                  hovermode="x unified", height=430)
st.plotly_chart(fig, use_container_width=True)

st.subheader("📊 Kết quả mô phỏng tiết kiệm năng lượng")
sc1, sc2, sc3, sc4 = st.columns(4)
sc1.metric("Số ngày sau cải tạo", f"{len(after)} ngày")
sc2.metric("Mức nền dự báo (kWh)", f"{total_baseline:,.0f}")
sc3.metric("Thực tế sau cải tạo, giả định (kWh)", f"{total_after:,.0f}")
saved_pct = f"{total_saved / total_baseline * 100:.1f}% mức nền" if total_baseline > 0 else None
sc4.metric("Tiết kiệm so với mức nền (kWh)", f"{total_saved:,.0f}", saved_pct, delta_color="off")
st.caption(f"Phần tiết kiệm do giả định -{reduction_pct}% là {assumed_saved:,.0f} kWh. "
           f"Chênh lệch còn lại ({total_saved - assumed_saved:,.0f} kWh) là sai số của mức nền.")
if pd.notna(nmbe):
    msg = f"Trước ngày cải tạo, NMBE của mức nền là {nmbe:+.1f}% (dương là đoán thấp)."
    if abs(nmbe) > 10:
        st.warning(msg + " Lệch quá 10% nên con số tiết kiệm của công tơ này không đáng tin.")
    else:
        st.info(msg)

# --- GIẢI THÍCH SHAP ---
TEMP_PREFIX = ("airTemperature", "temp_", "HDH_", "CDH_")

def group_of(feature):
    if feature.startswith(TEMP_PREFIX):
        return "Nhiệt độ"
    if feature == "hour":
        return "Giờ"
    if feature == "primaryspaceusage":
        return "Mục đích sử dụng"
    if feature in ("m_hour_mean", "m_hour_median"):
        return "Mức tiêu thụ quen thuộc theo giờ"
    if feature in ("dayofweek", "month", "is_weekend", "is_holiday"):
        return "Lịch (thứ, tháng, ngày lễ)"
    if feature in ("building_id", "site_id", "meter", "log_sqm", "building_age", "numberoffloors"):
        return "Đặc điểm tòa nhà, công tơ"
    return "Thời tiết khác"

def build_day(day):
    weather, cal, stats = load_shap_data()
    site = str(info["site_id"])
    start = pd.Timestamp(day)
    end = start + pd.Timedelta(days=1)
    w = weather[(weather["site_id"].astype(str) == site) & (weather["timestamp"] >= start) & (weather["timestamp"] < end)].copy()
    c = cal[(cal["site_id"].astype(str) == site) & (cal["timestamp"] >= start) & (cal["timestamp"] < end)].drop(columns="site_id")
    x = w.drop(columns="site_id").merge(c, on="timestamp", how="left")
    st_b = stats[(stats["building_id"].astype(str) == sel_bldg) & (stats["meter"] == sel_meter)]
    x = x.merge(st_b[["hour", "m_hour_mean", "m_hour_median"]], on="hour", how="left")
    # kiểu dữ liệu phải giống lúc train: 3 cột category, meter là số nguyên
    for col, value in [("building_id", sel_bldg), ("site_id", site), ("primaryspaceusage", str(info["primaryspaceusage"]))]:
        x[col] = pd.Categorical([value] * len(x), categories=bldg[col].cat.categories)
    x["meter"] = np.int8(sel_meter)
    for col in ["log_sqm", "building_age", "numberoffloors"]:
        x[col] = np.float32(info[col])
    return x

st.divider()
st.subheader("🔍 Đóng góp của nhiệt độ, giờ, mục đích sử dụng vào dự báo (SHAP)")
booster, feats = load_model()
if booster is None:
    st.info("Không tìm thấy model `models/lgbm_final_2016.txt`. Hãy chạy `04_analysis_and_export.ipynb` trước.")
else:
    shap_day = st.date_input("Chọn một ngày để giải thích", value=pd.Timestamp("2017-07-05").date(),
                             min_value=pd.Timestamp("2017-01-01").date(), max_value=pd.Timestamp("2017-12-31").date())
    x = build_day(shap_day)
    # pred_contrib của LightGBM trả về giá trị SHAP (TreeSHAP); cột cuối là giá trị nền
    contrib = booster.predict(x[feats], pred_contrib=True)
    values = pd.DataFrame(contrib[:, :-1], columns=feats, index=x["hour"].to_numpy())
    grouped = values.T.groupby(group_of).sum().T

    st.markdown("**Đóng góp trung bình trong ngày** (dương: đẩy dự báo lên, âm: kéo xuống)")
    mean_c = grouped.mean().sort_values()
    fig_s = go.Figure(go.Bar(x=mean_c.values, y=mean_c.index, orientation="h",
                             marker_color=["#d62728" if v > 0 else "#1f77b4" for v in mean_c.values]))
    fig_s.update_layout(height=360, xaxis_title="SHAP (thang log1p kWh)")
    st.plotly_chart(fig_s, use_container_width=True)

    st.markdown("**Theo từng giờ**")
    st.line_chart(grouped[["Nhiệt độ", "Giờ", "Mục đích sử dụng"]])
    st.caption(f"Giá trị nền {contrib[0, -1]:.3f}; cộng mọi đóng góp ra log1p(kWh) dự báo. "
               "Một phần ảnh hưởng của giờ nằm trong 'Mức tiêu thụ quen thuộc theo giờ'.")
