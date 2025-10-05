import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta, date
from geopy.geocoders import Nominatim
from streamlit_folium import st_folium
import folium

# --------------------------- #
# Conversion & weather funcs
# --------------------------- #
def c_to_f(tc): return tc * 9 / 5 + 32
def f_to_c(tf): return (tf - 32) * 5 / 9
def ms_to_mph(ms): return ms * 2.2369362921

def heat_index_celsius(t_c, rh):
    t_f = c_to_f(t_c)
    HI = (-42.379 + 2.04901523 * t_f + 10.14333127 * rh
          - 0.22475541 * t_f * rh - 0.00683783 * t_f ** 2
          - 0.05481717 * rh ** 2 + 0.00122874 * t_f ** 2 * rh
          + 0.00085282 * t_f * rh ** 2 - 0.00000199 * t_f ** 2 * rh ** 2)
    return f_to_c(HI)

def wind_chill_celsius(t_c, v_ms):
    v_mph = ms_to_mph(v_ms)
    t_f = c_to_f(t_c)
    if t_f > 50 or v_mph < 3:
        return t_c
    wc_f = 35.74 + 0.6215 * t_f - 35.75 * (v_mph ** 0.16) + 0.4275 * t_f * (v_mph ** 0.16)
    return f_to_c(wc_f)

def apparent_temperature_c(t_c, rh, v_ms):
    if t_c >= 26.7:
        return heat_index_celsius(t_c, rh)
    elif t_c <= 10.0:
        return wind_chill_celsius(t_c, v_ms)
    else:
        return t_c

# --------------------------- #
# NASA POWER API with caching
# --------------------------- #
@st.cache_data(show_spinner=False)
def fetch_power_daily(lat, lon, start, end):
    base = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "latitude": f"{lat:.5f}",
        "longitude": f"{lon:.5f}",
        "community": "RE",
        "parameters": "T2M,RH2M,WS2M,PRECTOTCORR",
        "start": start.strftime("%Y%m%d"),
        "end": end.strftime("%Y%m%d"),
        "format": "JSON"
    }
    r = requests.get(base, params=params, timeout=40)
    r.raise_for_status()
    js = r.json()
    if "properties" not in js or "parameter" not in js["properties"]:
        return pd.DataFrame()
    param = js["properties"]["parameter"]
    if "PRECTOTCORR" in param:
        param["PRECTOT"] = param["PRECTOTCORR"]
    dates = sorted(set().union(*[set(param[k].keys()) for k in param.keys()]))
    data = {"date": [datetime.strptime(d, "%Y%m%d").date() for d in dates]}
    for k, series in param.items():
        data[k] = [series.get(d, np.nan) for d in dates]
    return pd.DataFrame(data).sort_values("date").reset_index(drop=True)

def collect_window_samples(lat, lon, target, years=20, window_days=7):
    all_rows = []
    progress = st.progress(0)
    total = years

    # Loop over each year
    for i, y in enumerate(range(target.year - years + 1, target.year + 1)):
        try:
            anchor = date(y, target.month, target.day)
        except ValueError:
            anchor = date(y, 2, 28)
        start = anchor - timedelta(days=window_days)
        end = anchor + timedelta(days=window_days)

        # Fetch daily data for this year & window (cache per unique call)
        @st.cache_data(show_spinner=False, persist="disk")
        def fetch_cached(lat, lon, start, end):
            return fetch_power_daily(lat, lon, start, end)

        df = fetch_cached(lat, lon, start, end)
        if not df.empty:
            df["year"] = y
            all_rows.append(df)

        progress.progress((i + 1) / total)
    progress.empty()
    return pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()

# --------------------------- #
# Classification
# --------------------------- #
def classify_conditions(df, very_hot_hi_c=41.0, very_cold_wc_c=-18.0,
                        very_windy_ms=13.9, very_wet_mm=35.6):
    for col in ["T2M", "RH2M", "WS2M", "PRECTOT"]:
        if col not in df.columns:
            df[col] = np.nan
    df["HI_C"] = [heat_index_celsius(t, rh) for t, rh in zip(df["T2M"], df["RH2M"])]
    df["WC_C"] = [wind_chill_celsius(t, v) for t, v in zip(df["T2M"], df["WS2M"])]
    df["AT_C"] = [apparent_temperature_c(t, rh, v) for t, rh, v in zip(df["T2M"], df["RH2M"], df["WS2M"])]
    df["very_hot"] = (df["HI_C"] >= very_hot_hi_c)
    df["very_cold"] = (df["WC_C"] <= very_cold_wc_c)
    df["very_windy"] = (df["WS2M"] >= very_windy_ms)
    df["very_wet"] = (df["PRECTOT"] >= very_wet_mm)
    df["very_uncomfortable"] = (df["AT_C"] >= 32.0) | (df["AT_C"] <= 0.0)
    return df

def summarize_probabilities(df):
    n = len(df)
    return {
        key: 100 * df[key].sum() / n for key in
        ["very_hot", "very_cold", "very_windy", "very_wet", "very_uncomfortable"]
    }

# --------------------------- #
# Streamlit App
# --------------------------- #
st.set_page_config(page_title="Will It Rain On My Parade?", page_icon="🌦️", layout="wide")

# CSS & floating animation
st.markdown("""
<style>
body { background: linear-gradient(135deg, #1f2937, #3b82f6, #8b5cf6); color: white; }
.stButton>button { background: linear-gradient(270deg, #6366F1, #4F46E5, #8B5CF6); color: white; border-radius:12px; font-weight:bold; transition:0.3s;}
.stButton>button:hover { transform: scale(1.1); box-shadow: 0 0 25px rgba(139,92,246,0.8);}
@keyframes float {0% {transform: translateY(0px);} 50% {transform: translateY(-10px);} 100% {transform: translateY(0px);}
}
.floating { animation: float 2s ease-in-out infinite; }
</style>
""", unsafe_allow_html=True)

st.title("🌤️ Will It Rain On My Parade?")
st.caption("**NASA Earth Science Challenge** – Personalized analysis for your event weather conditions.")

# --------------------------- #
# Sidebar Inputs
# --------------------------- #
with st.sidebar:
    st.header("🗺️ Event Location")
    location_name = st.text_input("Enter city or place:", "Tirunelveli")

    geolocator = Nominatim(user_agent="vlms_app")
    location = None
    try:
        location = geolocator.geocode(location_name, timeout=10)
    except:
        st.warning("⚠️ Geocoding timeout or failed, using default.")
    if location:
        lat, lon = location.latitude, location.longitude
        st.success(f"📌 Address: {location.address}")
    else:
        st.warning("❌ Could not find the location. Using default coordinates (Tirunelveli).")
        lat, lon = 8.7139, 77.7567
        location_name = "Tirunelveli"

    target_date = st.date_input("📅 Select Date", value=date.today())
    years = st.slider("Years to sample", 10, 40, 20)
    window = st.slider("± Days around date", 0, 15, 7)

    st.header("⚙️ Thresholds")
    hot = st.number_input("Very hot ≥ (°C)", 35.0, 50.0, 41.0)
    cold = st.number_input("Very cold ≤ (°C)", -30.0, 0.0, -18.0)
    wind = st.number_input("Very windy ≥ (m/s)", 5.0, 25.0, 13.9)
    rain = st.number_input("Very wet ≥ (mm)", 10.0, 100.0, 35.6)
    run = st.button("🚀 Analyze Weather Likelihoods")

# --------------------------- #
# Map Visualization
# --------------------------- #
st.subheader(f"📍 Map of {location_name}")
m = folium.Map(location=[lat, lon], zoom_start=12, tiles="CartoDB dark_matter")
folium.CircleMarker(
    location=[lat, lon],
    radius=12,
    color="#8B5CF6",
    fill=True,
    fill_color="#6366F1",
    fill_opacity=0.7,
    popup=f"<b>{location_name}</b><br>Lat: {lat:.3f}, Lon: {lon:.3f}"
).add_to(m)

# --------------------------- #
# Run Analysis
# --------------------------- #
if "results" not in st.session_state:
    st.session_state.results = None

if run or st.session_state.results is not None:
    if st.session_state.results is None:
        with st.spinner("Fetching NASA data..."):
            df = collect_window_samples(lat, lon, target_date, years, window)
            if df.empty:
                st.error("No data returned. Try a nearby location or different date.")
            else:
                df = classify_conditions(df, hot, cold, wind, rain)
                summary = summarize_probabilities(df)
                st.session_state.results = (df, summary)
    else:
        df, summary = st.session_state.results

    if df is not None and not df.empty:
        st.success("✅ Analysis complete!")

        # Glowing metric cards
        st.subheader("📊 Weather Likelihoods")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("🔥 Very Hot", f"{summary['very_hot']:.1f}%")
        c2.metric("❄️ Very Cold", f"{summary['very_cold']:.1f}%")
        c3.metric("🌬️ Very Windy", f"{summary['very_windy']:.1f}%")
        c4.metric("🌧️ Very Wet", f"{summary['very_wet']:.1f}%")
        c5.metric("🥵 Uncomfortable", f"{summary['very_uncomfortable']:.1f}%")

        # Add animated icons on map
        weather_icons = {
            "very_hot": "🔥",
            "very_cold": "❄️",
            "very_windy": "🌬️",
            "very_wet": "🌧️",
            "very_uncomfortable": "🥵"
        }
        for key, prob in summary.items():
            if prob > 20:
                folium.Marker(
                    location=[lat, lon],
                    icon=folium.DivIcon(html=f"""<div class='floating' style="font-size:32px">{weather_icons[key]}</div>"""),
                    popup=f"{key.replace('_',' ').title()}: {prob:.1f}%"
                ).add_to(m)

        # Show map
        st_folium(m, width=900, height=500)

        # Detailed table
        with st.expander("View detailed NASA daily samples"):
            st.dataframe(df[["date","year","T2M","RH2M","WS2M","PRECTOT","HI_C","WC_C","AT_C"]])

        st.caption("🌍 Source: NASA POWER (MERRA-2). Visualization powered by Folium + Streamlit.")
        st.caption("Developed by [VLMS].")
