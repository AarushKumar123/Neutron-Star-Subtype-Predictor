import pandas as pd
import math
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib


# ---------- Helpers ----------
def convert_10_power_string(value) -> float:
    """
    Converts strings like '10^12.90' into numeric values: 10**12.90.
    If the value is already numeric, it returns it as float.
    """
    if pd.isna(value):
        return float("nan")

    s = str(value).strip().replace(" ", "")
    if s.startswith("10^"):
        exponent = float(s.replace("10^", ""))
        return 10 ** exponent

    return float(s)


def predict_subtype(model, mass_msun: float, bfield_exponent: float) -> str:
    """
    Predicts subtype for a single star.
    You enter magnetic field as the exponent (x in 10^x).
    Example: bfield_exponent=12.9 means 10^12.9 G
    """
    bfield_numeric = 10 ** float(bfield_exponent)
    return model.predict([[float(mass_msun), bfield_numeric]])[0]


# ---------- Main ----------
def main():
    # 1) Load dataset
    file_path = "Dataset for Neutron Star Predictions.xlsx"
    df = pd.read_excel(file_path)

    # 2) Rename columns (matches your sheet)
    df = df.rename(columns={
        "Mass (M☉)": "Mass",
        "Magnetic Strength (G)": "Bfield"
    })

    # 3) Convert magnetic field strings ("10^x") -> numeric
    df["Bfield"] = df["Bfield"].apply(convert_10_power_string)

    # 4) Drop missing rows
    df = df.dropna(subset=["Type", "Mass", "Bfield"]).reset_index(drop=True)

    # ---------------- REALISTIC PART: add measurement uncertainty ----------------
    # Set a seed so results are repeatable (important for class)
    rng = np.random.default_rng(42)

    # Mass uncertainty: ~±0.03 solar masses (small but realistic)
    df["Mass"] = df["Mass"] + rng.normal(0, 0.03, size=len(df))

    # Magnetic field uncertainty: add noise in log-space (dex)
    # 0.15 dex ≈ about 40% typical scatter (reasonable)
    df["Bfield"] = df["Bfield"] * (10 ** rng.normal(0, 0.60, size=len(df)))

    # 5) Features and label
    X = df[["Mass", "Bfield"]]
    y = df["Type"]

    # ---------------- REALISTIC EVALUATION: cross-validation ----------------
    base_model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=2,
        class_weight="balanced"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(base_model, X, y, cv=cv)

    print("\n📌 5-Fold Cross-Validation Accuracy (%):", (cv_scores * 100).round(2).tolist())
    print(f"✅ Mean CV Accuracy: {cv_scores.mean() * 100:.2f}%")
    print(f"📉 Std Dev: {cv_scores.std() * 100:.2f}%\n")

    # 6) Train/test split (still do this for confusion matrix + sample predictions)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 7) Train final model
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=2,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    # 8) Evaluate (accuracy % on this one test split)
    test_preds = model.predict(X_test)
    acc = accuracy_score(y_test, test_preds) * 100
    print(f"✅ Test Split Accuracy: {acc:.2f}%\n")

    # 9) Show subtype predictions for some test rows
    results = X_test.copy()
    results["Actual Subtype"] = y_test.values
    results["Predicted Subtype"] = test_preds
    print("🧾 Sample predictions (from test set):")
    print(results.head(10).to_string(index=False))

    # 10) Confusion matrix + report
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_preds))

    print("\nClassification Report:")
    print(classification_report(y_test, test_preds))

    # 11) Key features (feature importance)el
    importances_series = pd.Series(
        model.feature_importances_,
        index=["Mass", "Magnetic Field Strength (G)"]
    ).sort_values(ascending=False)

    print("\n⭐ Key Features (Feature Importance):")
    for name, val in importances_series.items():
        print(f"- {name}: {val:.4f}")

    # 12) Save model
    joblib.dump(model, "rf_neutron_star_model.joblib")
    print("\n💾 Saved model as rf_neutron_star_model.joblib")

    # ---------------- VISUALIZATIONS (INSIDE MAIN) ----------------

    # A) Scatter plot: Mass vs log10(Bfield), colored by subtype
    df["log10_B"] = df["Bfield"].apply(lambda x: math.log10(x))

    plt.figure()
    for subtype in df["Type"].unique():
        subset = df[df["Type"] == subtype]
        plt.scatter(subset["Mass"], subset["log10_B"], label=subtype)

    plt.xlabel("Mass (Solar Masses)")
    plt.ylabel("log10(Magnetic Field Strength [G])")
    plt.title("Neutron Star Subtypes by Mass and Magnetic Field (with Noise)")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # B) Feature importance bar chart
    plt.figure()
    plt.bar(["Mass", "Magnetic Field Strength"], model.feature_importances_)
    plt.title("Feature Importance (Random Forest)")
    plt.ylabel("Importance Score")
    plt.tight_layout()
    plt.show()

    # 13) Let YOU type inputs and see subtype
    print("\n--- Try your own prediction ---")
    try:
        mass_in = float(input("Enter mass (in solar masses, M☉): ").strip())
        b_exp = float(input("Enter magnetic field exponent x (for 10^x G): ").strip())
        pred_subtype = predict_subtype(model, mass_in, b_exp)
        print(f"\n🔮 Predicted Subtype: {pred_subtype}\n")
    except Exception:
        print("\n(Stopped custom prediction input.)")


if __name__ == "__main__":
    main()
