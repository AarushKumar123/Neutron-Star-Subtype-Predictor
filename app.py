import os
import math
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from datetime import datetime

#Page setup 
st.set_page_config(
    page_title="Neutron Star Subtype Predictor",
    page_icon="🌌",
    layout="wide"
)

st.markdown(
    """
    <style>

    [data-testid="stAppViewContainer"] {
    background-image: url("https://images.pexels.com/photos/1252890/pexels-photo-1252890.jpeg?cs=srgb&dl=pexels-krisof-1252890.jpg&fm=jpg");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

    /* Sidebar background */
    [data-testid="stSidebar"] {
        background-color: #111827;
    }

    .big-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin-bottom: 0.25rem;
        color: white;
    }

    .subtle {
        color: #a8afc2;
    }

    .card {
        padding: 1rem;
        border-radius: 14px;
        border: 1px solid rgba(150,150,150,0.25);
        background-color: #141a2a;
    }

    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="big-title">Neutron Star Subtype Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtle">Predict subtype using Mass (M☉) and Magnetic Field Strength (G)</div>', unsafe_allow_html=True)
st.write("")

# ---------------- Load dataset + model ----------------
DATA_FILE = "Dataset for Neutron Star Predictions.xlsx"
MODEL_FILE = "rf_neutron_star_model.joblib"
FEEDBACK_FILE = "feedback_responses.csv"

@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df = df.rename(columns={"Mass (M☉)": "Mass", "Magnetic Strength (G)": "Bfield"})
    return df

def convert_10_power_string(value) -> float:
    """Converts '10^12.90' -> 10**12.90."""
    if pd.isna(value):
        return float("nan")
    s = str(value).strip().replace(" ", "")
    if s.startswith("10^"):
        exponent = float(s.replace("10^", ""))
        return 10 ** exponent
    return float(s)

@st.cache_resource
def load_model(path: str):
    return joblib.load(path)

# Fail nicely if files missing
if not os.path.exists(DATA_FILE):
    st.error(f"Missing dataset file: {DATA_FILE}. Put it in the same folder as app.py.")
    st.stop()

if not os.path.exists(MODEL_FILE):
    st.error(f"Missing model file: {MODEL_FILE}. Run train_model.py first to generate it.")
    st.stop()

raw_df = load_dataset(DATA_FILE)

# Convert Bfield to numeric in a separate df for plotting + min/max guidance
df = raw_df.copy()
df["Bfield_num"] = df["Bfield"].apply(convert_10_power_string)
df = df.dropna(subset=["Type", "Mass", "Bfield_num"]).reset_index(drop=True)

model = load_model(MODEL_FILE)

# Guidance ranges (overall + per subtype)
overall_mass_min, overall_mass_max = float(df["Mass"].min()), float(df["Mass"].max())
overall_logB_min, overall_logB_max = float(df["Bfield_num"].apply(lambda x: math.log10(x)).min()), float(df["Bfield_num"].apply(lambda x: math.log10(x)).max())

ranges_by_type = {}
for t in df["Type"].unique():
    sub = df[df["Type"] == t]
    ranges_by_type[t] = {
        "mass_min": float(sub["Mass"].min()),
        "mass_max": float(sub["Mass"].max()),
        "logB_min": float(sub["Bfield_num"].apply(lambda x: math.log10(x)).min()),
        "logB_max": float(sub["Bfield_num"].apply(lambda x: math.log10(x)).max()),
    }

# ---------------- Layout ----------------
left, right = st.columns([1, 1.2], gap="large")

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Enter Inputs")

    st.caption("Tip: Magnetic field strength is easiest as the exponent **x** in **10^x G**.")

    mass = st.number_input(
        "Mass (M☉)",
        min_value=0.5,
        max_value=3.0,
        value=1.40,
        step=0.01
    )

    b_mode = st.radio("Magnetic Field Input Type", ["Exponent (10^x G)", "Gauss (G)"], horizontal=True)

    if b_mode == "Exponent (10^x G)":
        b_exp = st.number_input(
            "Magnetic Field Exponent x (meaning 10^x G)",
            min_value=6.0,
            max_value=16.0,
            value=12.0,
            step=0.01
        )
        bfield_numeric = 10 ** float(b_exp)
        user_logB = float(b_exp)
    else:
        b_gauss = st.number_input(
            "Magnetic Field Strength (G)",
            min_value=1e6,
            max_value=1e16,
            value=1e12,
            step=1e10,
            format="%.3e"
        )
        bfield_numeric = float(b_gauss)
        user_logB = math.log10(bfield_numeric)

    # Guidance + validation
    st.markdown("### Recommended Input Ranges (from dataset)")
    st.write(f"**Mass:** {overall_mass_min:.2f} to {overall_mass_max:.2f} M☉")
    st.write(f"**Magnetic field exponent (log10 G):** {overall_logB_min:.2f} to {overall_logB_max:.2f}")

    warn_msgs = []
    if not (overall_mass_min <= mass <= overall_mass_max):
        warn_msgs.append("Mass is outside the dataset range. Prediction may be unreliable.")
    if not (overall_logB_min <= user_logB <= overall_logB_max):
        warn_msgs.append("Magnetic field is outside the dataset range. Prediction may be unreliable.")

    if warn_msgs:
        st.warning(" ".join(warn_msgs))

    predict_clicked = st.button("Predict Subtype", use_container_width=True)

    if predict_clicked:
        # Hard errors for clearly invalid values
        if mass <= 0:
            st.error("Mass must be positive.")
        elif bfield_numeric <= 0:
            st.error("Magnetic field must be positive.")
        else:
            pred = model.predict([[mass, bfield_numeric]])[0]
            st.success(f"**Predicted Subtype: {pred}**")

            # Show subtype ranges to help user understand output
            r = ranges_by_type.get(pred)
            if r:
                st.info(
                    f"Typical dataset ranges for **{pred}**:\n\n"
                    f"- Mass: {r['mass_min']:.2f} to {r['mass_max']:.2f} M☉\n"
                    f"- log10(B): {r['logB_min']:.2f} to {r['logB_max']:.2f}"
                )

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Visualizations")

    # Scatter plot: Mass vs log10(B)
    st.markdown("**Scatter Plot:** Mass vs log10(Magnetic Field) by subtype")
    fig1 = plt.figure()
    df_plot = df.copy()
    df_plot["log10_B"] = df_plot["Bfield_num"].apply(lambda x: math.log10(x))

    for t in df_plot["Type"].unique():
        sub = df_plot[df_plot["Type"] == t]
        plt.scatter(sub["Mass"], sub["log10_B"], label=t)

    plt.xlabel("Mass (M☉)")
    plt.ylabel("log10(B [G])")
    plt.title("Dataset Distribution")
    plt.legend()
    plt.tight_layout()
    st.pyplot(fig1)

    # Feature importance bar chart (from trained RF)
    st.markdown("**Chart:** Feature importance (Random Forest)")
    fig2 = plt.figure()
    importances = model.feature_importances_
    plt.bar(["Mass", "Magnetic Field"], importances)
    plt.ylabel("Importance")
    plt.title("Which feature matters more?")
    plt.tight_layout()
    st.pyplot(fig2)

    st.markdown("</div>", unsafe_allow_html=True)



st.write("")
