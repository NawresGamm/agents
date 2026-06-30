"""
AGENT 2 — Entraînement ML Multi-Output
Cibles : TS_MPa, WVP, biodegradation_percent, water_solubility_percent,
         EAB_percent, moisture_content_percent, DPPH, contact_angle_deg
Algorithmes : Random Forest vs XGBoost — comparaison automatique
Sortie : models/*.pkl  +  output/metrics.json  +  figures/*.png
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
INPUT_CSV   = "./output/dataset_bioplastic_rag.csv"
MODELS_DIR  = "./models"
FIGURES_DIR = "./figures"
OUTPUT_DIR  = "./output"
METRICS_JSON = os.path.join(OUTPUT_DIR, "metrics.json")

# Variables cibles (multi-output)
TARGET_COLS = [
    "TS_MPa",
    "WVP",
    "biodegradation_percent",
    "water_solubility_percent",
    "EAB_percent",
    "moisture_content_percent",
    "DPPH",
    "contact_angle_deg",
]

# Features (variables d'entrée)
FEATURE_COLS = [
    "cellulose_percent", "hemicellulose_percent", "lignin_percent",
    "protein_percent", "lipid_percent",
    "thickness_mm",
    "TPC", "TFC",
    "UV_transmittance_percent",
    "year",
]

# ─────────────────────────────────────────────
# CHARGEMENT & NETTOYAGE
# ─────────────────────────────────────────────
def load_and_clean(csv_path: str) -> pd.DataFrame:
    print(f"\n{'═'*55}")
    print("  [AGENT 2] Chargement du dataset")
    print(f"{'═'*55}")

    df = pd.read_csv(csv_path)
    print(f"  Lignes brutes       : {len(df)}")
    print(f"  Colonnes disponibles: {list(df.columns)}")

    # Garder seulement les colonnes utiles
    available_features = [c for c in FEATURE_COLS if c in df.columns]
    available_targets  = [c for c in TARGET_COLS  if c in df.columns]

    print(f"\n  Features utilisées  : {available_features}")
    print(f"  Cibles utilisées    : {available_targets}")

    # Convertir en numérique
    for col in available_features + available_targets:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Supprimer les lignes où TOUTES les cibles sont NaN
    df_clean = df.dropna(subset=available_targets, how="all")
    print(f"  Lignes après nettoyage : {len(df_clean)}")

    return df_clean, available_features, available_targets


# ─────────────────────────────────────────────
# PRÉPARATION DES DONNÉES
# ─────────────────────────────────────────────
def prepare_data(df: pd.DataFrame, features: list, targets: list):
    X = df[features].copy()
    Y = df[targets].copy()

    # Imputation des valeurs manquantes
    imputer_X = SimpleImputer(strategy="median")
    imputer_Y = SimpleImputer(strategy="median")

    X_imp = imputer_X.fit_transform(X)
    Y_imp = imputer_Y.fit_transform(Y)

    X_df = pd.DataFrame(X_imp, columns=features)
    Y_df = pd.DataFrame(Y_imp, columns=targets)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X_df, Y_df, test_size=0.2, random_state=42
    )

    print(f"\n  Train : {len(X_train)} | Test : {len(X_test)}")
    return X_train, X_test, Y_train, Y_test, imputer_X


# ─────────────────────────────────────────────
# CONSTRUCTION DES MODÈLES
# ─────────────────────────────────────────────
def build_models():
    models = {}

    # ── Random Forest ──
    rf_base = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=42,
    )
    models["RandomForest"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  MultiOutputRegressor(rf_base)),
    ])

    # ── XGBoost ──
    try:
        from xgboost import XGBRegressor
        xgb_base = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        )
        models["XGBoost"] = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  MultiOutputRegressor(xgb_base)),
        ])
        print("  XGBoost disponible ✅")
    except ImportError:
        print("  XGBoost non installé — pip install xgboost")

    return models


# ─────────────────────────────────────────────
# ÉVALUATION PAR CIBLE
# ─────────────────────────────────────────────
def evaluate_model(model, X_test, Y_test, model_name: str) -> dict:
    Y_pred = model.predict(X_test)
    Y_pred_df = pd.DataFrame(Y_pred, columns=Y_test.columns)

    results = {"model": model_name, "per_target": {}, "global": {}}
    r2_list, rmse_list, mae_list = [], [], []

    for col in Y_test.columns:
        y_true = Y_test[col].values
        y_pred = Y_pred_df[col].values

        r2   = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae  = mean_absolute_error(y_true, y_pred)

        results["per_target"][col] = {
            "R2": round(float(r2), 4),
            "RMSE": round(float(rmse), 4),
            "MAE": round(float(mae), 4),
        }
        r2_list.append(r2)
        rmse_list.append(rmse)
        mae_list.append(mae)

    results["global"] = {
        "mean_R2":   round(float(np.mean(r2_list)), 4),
        "mean_RMSE": round(float(np.mean(rmse_list)), 4),
        "mean_MAE":  round(float(np.mean(mae_list)), 4),
    }
    return results, Y_pred_df


# ─────────────────────────────────────────────
# FIGURES
# ─────────────────────────────────────────────
def plot_comparison(all_results: list, targets: list):
    """Graphique de comparaison R² entre modèles."""
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(targets))
    width = 0.35
    colors = ["#1D9E75", "#7F77DD"]

    for i, res in enumerate(all_results):
        r2_vals = [res["per_target"].get(t, {}).get("R2", 0) for t in targets]
        offset = (i - len(all_results) / 2 + 0.5) * width
        bars = ax.bar(x + offset, r2_vals, width, label=res["model"],
                      color=colors[i % len(colors)], alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, r2_vals):
            if val > 0.05:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xlabel("Variable cible", fontsize=11)
    ax.set_ylabel("Score R²", fontsize=11)
    ax.set_title("Comparaison RF vs XGBoost — Score R² par cible", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(targets, rotation=30, ha="right", fontsize=9)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.legend(fontsize=10)
    ax.set_ylim(-0.1, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "comparison_r2.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure sauvée : {path}")
    return path


def plot_predicted_vs_actual(best_model_name: str, Y_test: pd.DataFrame, Y_pred_df: pd.DataFrame, targets: list):
    """Scatter plots prédit vs réel pour chaque cible."""
    n = len(targets)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten()

    for i, target in enumerate(targets):
        ax = axes[i]
        y_t = Y_test[target].values
        y_p = Y_pred_df[target].values
        r2  = r2_score(y_t, y_p)

        ax.scatter(y_t, y_p, alpha=0.6, color="#1D9E75", edgecolors="white", s=50)
        mn = min(y_t.min(), y_p.min())
        mx = max(y_t.max(), y_p.max())
        ax.plot([mn, mx], [mn, mx], "r--", linewidth=1, label="Idéal")
        ax.set_title(f"{target}\nR²={r2:.3f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Réel", fontsize=8)
        ax.set_ylabel("Prédit", fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Prédit vs Réel — {best_model_name}", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, f"pred_vs_actual_{best_model_name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure sauvée : {path}")
    return path


def plot_metrics_heatmap(all_results: list, targets: list):
    """Heatmap des R² pour tous les modèles."""
    data = {}
    for res in all_results:
        data[res["model"]] = [res["per_target"].get(t, {}).get("R2", 0) for t in targets]

    df_heat = pd.DataFrame(data, index=targets)
    fig, ax = plt.subplots(figsize=(max(6, len(all_results) * 2.5), max(5, len(targets) * 0.6)))
    sns.heatmap(df_heat, annot=True, fmt=".2f", cmap="RdYlGn",
                vmin=-0.2, vmax=1.0, linewidths=0.5,
                ax=ax, cbar_kws={"label": "R²"})
    ax.set_title("Heatmap R² — Modèles × Cibles", fontsize=13, fontweight="bold")
    ax.set_xlabel("Modèle")
    ax.set_ylabel("Variable cible")
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "heatmap_r2.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure sauvée : {path}")
    return path


# ─────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────
def run_ml_agent(csv_path: str = INPUT_CSV) -> dict:
    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR,  exist_ok=True)

    # 1. Chargement
    df, features, targets = load_and_clean(csv_path)
    if len(df) < 5:
        raise ValueError(f"Pas assez de données : {len(df)} lignes après nettoyage.")

    # 2. Préparation
    X_train, X_test, Y_train, Y_test, _ = prepare_data(df, features, targets)

    # 3. Modèles
    models = build_models()
    all_results = []
    all_preds   = {}

    print(f"\n{'─'*55}")
    print("  Entraînement des modèles...")
    print(f"{'─'*55}")

    for name, pipeline in models.items():
        print(f"\n  ▶ {name}...")
        pipeline.fit(X_train, Y_train)

        # Sauvegarde
        model_path = os.path.join(MODELS_DIR, f"{name.lower()}_multioutput.pkl")
        joblib.dump(pipeline, model_path)
        print(f"    Sauvegardé : {model_path}")

        # Évaluation
        results, Y_pred_df = evaluate_model(pipeline, X_test, Y_test, name)
        all_results.append(results)
        all_preds[name] = Y_pred_df

        print(f"    R² moyen : {results['global']['mean_R2']}")
        for t, m in results["per_target"].items():
            print(f"      {t:35s} R²={m['R2']:6.3f}  RMSE={m['RMSE']:8.3f}")

    # 4. Meilleur modèle
    best = max(all_results, key=lambda r: r["global"]["mean_R2"])
    print(f"\n  ✅ Meilleur modèle : {best['model']} (R² moyen = {best['global']['mean_R2']})")

    # 5. Figures
    print(f"\n  Génération des figures...")
    fig_comparison = plot_comparison(all_results, targets)
    fig_heatmap    = plot_metrics_heatmap(all_results, targets)
    fig_scatter    = plot_predicted_vs_actual(
        best["model"], Y_test, all_preds[best["model"]], targets
    )

    # 6. Sauvegarde métriques
    output = {
        "best_model": best["model"],
        "features": features,
        "targets": targets,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "results": all_results,
        "figures": {
            "comparison": fig_comparison,
            "heatmap": fig_heatmap,
            "scatter": fig_scatter,
        }
    }
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  Métriques sauvées : {METRICS_JSON}")
    print(f"\n{'═'*55}")
    print("  AGENT 2 TERMINÉ ✅")
    print(f"{'═'*55}\n")

    return output


if __name__ == "__main__":
    run_ml_agent()
