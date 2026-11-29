import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import load_and_clean_csv
from generate_report import generate_insight_report

# ========== CONFIG ==========
st.set_page_config(page_title="Wine Quality Forecast", layout="wide")
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
SCHEMA_PATH = DATA_DIR / "schema.json"
METRICS_PATH = DATA_DIR / "metrics.json"
REGION_PROFILE_PATH = DATA_DIR / "region_profiles.json"

# ========== LOADERS ==========
@st.cache_resource
def load_model(): return joblib.load(MODELS_DIR / "model.pkl")

@st.cache_data
def load_schema():
    with open(SCHEMA_PATH) as f: return json.load(f)

@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f: return json.load(f)

@st.cache_data
def load_region_profiles():
    with open(REGION_PROFILE_PATH, encoding="utf-8") as f: return json.load(f)

@st.cache_data
def load_feature_stats():
    """Observed min/max/median per schema feature across all regional datasets."""
    target = schema.get("target", "wine_quality_score")
    feats = [f for f in schema["features"] if f != target]
    frames = []
    for path in DATA_DIR.glob("*.csv"):
        df = pd.read_csv(path)
        keep = [c for c in feats if c in df.columns]
        if keep:
            frames.append(df[keep])
    if not frames:
        return {}
    all_data = pd.concat(frames, ignore_index=True)
    stats = {}
    for feat in all_data.columns:
        col = pd.to_numeric(all_data[feat], errors="coerce")
        if col.notna().any():
            stats[feat] = {
                "min": float(col.min()),
                "max": float(col.max()),
                "median": float(col.median()),
            }
    return stats

def get_region_file_map():
    files = list(DATA_DIR.glob("*.csv"))
    def extract_region_name(path):
        name = path.stem.lower()
        for word in ["combined", "filled", "-", "_"]:
            name = name.replace(word, "")
        return name.strip().title()
    return {extract_region_name(f): f for f in files}

def prettify(name): return name.replace("_", " ").title()

# region_profiles.json is keyed by Greek names; datasets use English names.
REGION_PROFILE_KEY = {
    "Amyntaio": "Αμύνταιο",
    "Cephalonia": "Ρομπόλα Κεφαλληνίας",
    "Chania": "Χανιά",
    "Drama": "Δράμα",
    "Epanomi": "Επανομή",
    "Heraklion": "Ηράκλειο",
    "Koropi": "Ρετσίνα Κορωπίου / Ρετσίνα Κρωπίας",
    "Lemnos": "Λήμνος",
    "Mantineia": "Μαντινεία",
    "Messinia": "Μεσσηνία",
    "Naoussa": "Νάουσα",
    "Nemea": "Νεμέα",
    "Patras": "Πάτρα",
    "Rapsani": "Ραψάνη",
    "Samos": "Σάμος",
    "Santorini": "Σαντορίνη",
    "Zitsa": "Ζίτσα",
}

def get_region_profile(region):
    return region_profiles.get(REGION_PROFILE_KEY.get(region, region), {})

# ========== INIT ==========
model = load_model()
schema = load_schema()
metrics = load_metrics()
region_profiles = load_region_profiles()

page = st.sidebar.radio("Navigation", [
    "🏠 Overview", "📂 Explore Data", "📈 Train New Model",
    "🔍 Predict Sample", "📊 Advanced Analytics", "📄 Reports", "⬇️ Export"
])

# ========== PAGE: OVERVIEW ==========
if page == "🏠 Overview":
    st.title("Wine Quality Forecasting Dashboard")
    st.metric("R²", f"{metrics['r2']:.3f}")
    st.metric("RMSE", f"{metrics['rmse']:.3f}")
    st.metric("MAE", f"{metrics['mae']:.3f}")
    st.write(f"**Trained On:** {metrics.get('trained_on', 'N/A')}")
    st.write(f"**Dataset:** {metrics.get('dataset', 'N/A')}")
    st.write(f"**Features:** {metrics.get('num_features', 'N/A')}")
    st.write(f"**Samples:** {metrics.get('num_samples', 'N/A')}")

# ========== PAGE: EXPLORE ==========
elif page == "📂 Explore Data":
    st.title("📂 Explore Wine Region Datasets")
    region_map = get_region_file_map()
    selected_region = st.selectbox("Choose a region", list(region_map.keys()))
    if selected_region:
        df = load_and_clean_csv(region_map[selected_region])
        profile = get_region_profile(selected_region)

        st.markdown(f"""
        ### {profile.get('emoji', '')} {selected_region}
        **Designation:** {profile.get('designation', 'N/A')}  
        **Climate:** {profile.get('climate', 'N/A')}  
        **Varietals:** *{profile.get('varietal', 'N/A')}*  
        **Registered:** {profile.get('registered', 'N/A')}  
        {profile.get('description', '')}
        """)

        if "lat" in profile and "lon" in profile:
            st.map(pd.DataFrame([{"lat": profile["lat"], "lon": profile["lon"]}]), zoom=8)

        st.dataframe(df.head())
        st.write("📊 Summary Statistics")
        st.dataframe(df.describe())


#part 2


# ========== PAGE: TRAIN ==========
elif page == "📈 Train New Model":
    st.title("📈 Train New Model from Dataset")
    train_file = st.file_uploader("Upload training data", type="csv")
    if train_file:
        df = load_and_clean_csv(train_file)
        st.write("Dataset preview", df.head())

        target = "wine_quality_score"
        if target not in df.columns:
            st.error(f"Uploaded dataset must contain the target column '{target}'.")
            st.stop()
        train_feats = [f for f in schema["features"] if f != target]
        X = df[train_feats]
        y = df[target]

        if st.button("Train Model"):
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            model = XGBRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            timestamp = datetime.now().strftime("%Y-%m-%d")
            version_name = f"model_{timestamp}.pkl"
            joblib.dump(model, MODELS_DIR / version_name)
            joblib.dump(model, MODELS_DIR / "model.pkl")

            new_metrics = {
                "r2": r2_score(y_test, y_pred),
                "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
                "mae": mean_absolute_error(y_test, y_pred),
                "algorithm": "XGBoost",
                "trained_on": timestamp,
                "dataset": train_file.name,
                "num_features": len(train_feats),
                "num_samples": len(df)
            }

            with open(METRICS_PATH, "w") as f:
                json.dump(new_metrics, f, indent=2)

            st.success(f"✅ Model trained and saved as {version_name}")

# ========== PAGE: PREDICT ==========
elif page == "🔍 Predict Sample":
    st.title("🔍 Predict Wine Quality")
    target = schema.get("target", "wine_quality_score")
    predict_feats = [f for f in schema["features"] if f != target]
    stats = load_feature_stats()

    st.caption(
        f"Defaults are the training-data median per feature. "
        f"The target column `{target}` is not an input — the model expects it as missing (NaN), "
        f"so the score can't leak its own answer."
    )

    # ---- sample loader: seed session_state before inputs instantiate ----
    region_map = get_region_file_map()
    scol1, scol2 = st.columns([3, 1])
    sample_region = scol1.selectbox("Load a real observed day", ["(manual entry)"] + list(region_map.keys()))
    if scol2.button("🎲 Random sample"):
        if sample_region == "(manual entry)":
            st.warning("Pick a region first to load a real observation.")
        else:
            df = load_and_clean_csv(region_map[sample_region])
            row = df.sample(1).iloc[0]
            for feat in predict_feats:
                if feat in df.columns and pd.notna(row[feat]):
                    st.session_state[f"in_{feat}"] = float(row[feat])
            st.info(f"Loaded a real observation from {sample_region} — adjust any field, then Predict.")

    # ---- initialize defaults (training median) before widgets render ----
    for feat in predict_feats:
        st.session_state.setdefault(f"in_{feat}", stats.get(feat, {}).get("median", 0.0))

    cols = st.columns(3)
    for i, feat in enumerate(predict_feats):
        s = stats.get(feat)
        help_txt = (
            f"Observed range: {s['min']:.2f} – {s['max']:.2f}" if s
            else "No stats in regional datasets — value is extrapolated by the model."
        )
        cols[i % 3].number_input(prettify(feat), help=help_txt, key=f"in_{feat}")

    inputs = {f: float(st.session_state[f"in_{f}"]) for f in predict_feats}

    if st.button("Predict"):
        # validation: out-of-distribution checks against training ranges
        oor = [
            f"{prettify(f)} (observed {s['min']:.2f} – {s['max']:.2f})"
            for f, v in inputs.items()
            if (s := stats.get(f)) and not (s["min"] <= v <= s["max"])
        ]
        zero_like = sum(
            1 for f, v in inputs.items()
            if v == 0.0 and abs(stats.get(f, {}).get("median", 1.0)) > 0
        )
        if zero_like > len(predict_feats) / 2:
            st.error(
                "Most inputs are 0 while the training data is not — this vector is "
                "outside anything the model has seen, so no score would be meaningful. "
                "Load a real sample or enter realistic values."
            )
            st.stop()
        if oor:
            st.warning(
                f"{len(oor)} input(s) outside the observed training range — the "
                f"prediction is an extrapolation: {', '.join(oor[:10])}"
                + (" …" if len(oor) > 10 else "")
            )

        input_df = pd.DataFrame([inputs])
        expected = list(getattr(model, "feature_names_in_", schema["features"]))
        for col in expected:
            if col not in input_df.columns:
                input_df[col] = np.nan  # target + any schema/CSV gaps → missing, not 0
        input_df = input_df[expected]

        pred = model.predict(input_df)[0]
        st.success(f"Predicted Wine Quality Score: **{round(pred, 2)}**")

# ========== PAGE: ANALYTICS ==========
elif page == "📊 Advanced Analytics":
    st.title("📊 Advanced KPI Insights")
    region_map = get_region_file_map()
    selected_region = st.selectbox("Choose region for analysis", list(region_map.keys()))

    if selected_region:
        df = load_and_clean_csv(region_map[selected_region])
        target = "wine_quality_score"

        if target not in df.columns:
            st.error(f"Target '{target}' not in dataset.")
        else:
            corr_df = df.corr(numeric_only=True)[target].drop(target).to_frame(name="Correlation")
            st.dataframe(corr_df.sort_values(by="Correlation", key=abs, ascending=False).head(15))

            st.subheader("📌 Visualize Top Feature")
            top_feat = st.selectbox("Select a KPI", corr_df.dropna().sort_values(by="Correlation", key=abs, ascending=False).index.tolist())

            fig1, ax1 = plt.subplots()
            sns.scatterplot(data=df, x=top_feat, y=target, ax=ax1)
            sns.regplot(data=df, x=top_feat, y=target, ax=ax1, scatter=False, color='red')
            st.pyplot(fig1)

            fig2, ax2 = plt.subplots()
            sns.boxplot(data=df, x=top_feat, ax=ax2)
            st.pyplot(fig2)


# part3


# ========== PAGE: REPORTS ==========
elif page == "📄 Reports":
    st.title("📄 Generate Scientific PDF Report")
    region_map = get_region_file_map()
    selected_region = st.selectbox("Choose region to analyze", list(region_map.keys()))

    if selected_region:
        df = load_and_clean_csv(region_map[selected_region])
        profile = get_region_profile(selected_region)
        target = "wine_quality_score"

        if target in df.columns:
            st.markdown(f"""
            ### {profile.get('emoji', '')} {selected_region}
            **Climate:** {profile.get('climate', 'N/A')}  
            **Varietals:** *{profile.get('varietal', 'N/A')}*  
            {profile.get('description', '')}
            """)

            if "lat" in profile and "lon" in profile:
                st.map(pd.DataFrame([{"lat": profile["lat"], "lon": profile["lon"]}]), zoom=7)

            corr_df = df.corr(numeric_only=True)[target].drop(target).to_frame(name="Correlation")
            top_feat = st.selectbox("Choose Top KPI to Plot", corr_df.dropna().sort_values(by="Correlation", key=abs, ascending=False).index.tolist())

            scatter_fig, ax1 = plt.subplots()
            sns.scatterplot(data=df, x=top_feat, y=target, ax=ax1)
            sns.regplot(data=df, x=top_feat, y=target, ax=ax1, scatter=False, color='red')

            boxplot_fig, ax2 = plt.subplots()
            sns.boxplot(data=df, x=top_feat, ax=ax2)

            include_appendix = st.checkbox("Include full correlation matrix (Appendix)", value=False)
            dashboard_url = st.text_input("Streamlit App URL for QR Code", value="https://your-streamlit-app")

            region_description = f"{selected_region} — {profile.get('climate', 'N/A')} region, notable for {profile.get('varietal', 'N/A')}. {profile.get('description', '')}"

            if st.button("Generate PDF Report"):
                pdf_path = generate_insight_report(
                    regions=region_description,
                    date_range="2024–2028",
                    correlation_df=corr_df,
                    scatter_fig=scatter_fig,
                    boxplot_fig=boxplot_fig,
                    metrics=metrics,
                    include_appendix=include_appendix,
                    dashboard_url=dashboard_url
                )
                with open(pdf_path, "rb") as f:
                    st.download_button("Download PDF Report", f, file_name="wine_insight_report.pdf")

# ========== PAGE: EXPORT ==========
elif page == "⬇️ Export":
    st.title("⬇️ Export Tools")
    if st.button("Download Model"):
        with open(MODELS_DIR / "model.pkl", "rb") as f:
            st.download_button("Download Model File", f.read(), "model.pkl")

    with open(SCHEMA_PATH) as f:
        st.download_button("Download Schema", f.read(), "schema.json")

    with open(METRICS_PATH) as f:
        st.download_button("Download Metrics", f.read(), "metrics.json", mime="application/json")

# ========== FOOTER ==========
st.sidebar.markdown("---")
st.sidebar.markdown("👨‍🔬 Built by Baltzakis Themistoklis")
 
