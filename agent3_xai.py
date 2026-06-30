"""
AGENT 3 — Rapport XAI / SHAP + PDF
Charge le meilleur modèle, calcule les SHAP values,
génère les graphiques, appelle Gemini pour l'interprétation,
puis assemble un rapport PDF complet.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import shap
import textwrap
from datetime import datetime
from dotenv import load_dotenv

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage,
    Table, TableStyle, PageBreak, HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

import google.generativeai as genai

warnings.filterwarnings("ignore")
load_dotenv()

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODELS_DIR   = "./models"
FIGURES_DIR  = "./figures"
OUTPUT_DIR   = "./output"
METRICS_JSON = os.path.join(OUTPUT_DIR, "metrics.json")
INPUT_CSV    = "./output/dataset_bioplastic_rag.csv"
OUTPUT_PDF   = os.path.join(OUTPUT_DIR, "rapport_xai_shap.pdf")

GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY", "")

TARGET_COLS = [
    "TS_MPa", "WVP", "biodegradation_percent",
    "water_solubility_percent", "EAB_percent",
    "moisture_content_percent", "DPPH", "contact_angle_deg",
]
FEATURE_COLS = [
    "cellulose_percent", "hemicellulose_percent", "lignin_percent",
    "protein_percent", "lipid_percent", "thickness_mm",
    "TPC", "TFC", "UV_transmittance_percent", "year",
]

# ─────────────────────────────────────────────
# CHARGEMENT MODÈLE + DONNÉES
# ─────────────────────────────────────────────
def load_artifacts(metrics_path: str):
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    best_name = metrics["best_model"]
    model_path = os.path.join(MODELS_DIR, f"{best_name.lower()}_multioutput.pkl")
    pipeline = joblib.load(model_path)
    print(f"  Modèle chargé : {model_path}")

    features = metrics["features"]
    targets  = metrics["targets"]

    df = pd.read_csv(INPUT_CSV)
    for col in features + targets:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy="median")
    X = pd.DataFrame(imp.fit_transform(df[features]), columns=features)
    Y = pd.DataFrame(imp.fit_transform(df[targets]),  columns=targets)

    return pipeline, best_name, X, Y, features, targets, metrics


# ─────────────────────────────────────────────
# CALCUL SHAP
# ─────────────────────────────────────────────
def compute_shap(pipeline, X: pd.DataFrame, features: list, targets: list, best_name: str):
    print(f"\n  Calcul des SHAP values ({best_name})...")
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Extraire le scaler + le MultiOutputRegressor
    scaler    = pipeline.named_steps["scaler"]
    estimator = pipeline.named_steps["model"]
    X_scaled  = pd.DataFrame(scaler.transform(X), columns=features)

    shap_figures = {}
    all_shap_vals = {}

    for i, target in enumerate(targets):
        sub_model = estimator.estimators_[i]
        print(f"    → {target}")

        try:
            explainer = shap.TreeExplainer(sub_model)
            shap_values = explainer.shap_values(X_scaled)
        except Exception:
            explainer  = shap.KernelExplainer(sub_model.predict, shap.sample(X_scaled, 50))
            shap_values = explainer.shap_values(X_scaled)

        all_shap_vals[target] = shap_values

        # ── Summary plot (beeswarm) ──
        fig, ax = plt.subplots(figsize=(9, 5))
        shap.summary_plot(shap_values, X_scaled, feature_names=features,
                          show=False, plot_type="dot")
        plt.title(f"SHAP — {target}", fontsize=12, fontweight="bold")
        plt.tight_layout()
        path_bee = os.path.join(FIGURES_DIR, f"shap_beeswarm_{target}.png")
        plt.savefig(path_bee, dpi=130, bbox_inches="tight")
        plt.close()

        # ── Bar plot (importance moyenne) ──
        mean_abs = np.abs(shap_values).mean(axis=0)
        sorted_idx = np.argsort(mean_abs)[::-1]
        top_n = min(8, len(features))
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.barh(
            [features[j] for j in sorted_idx[:top_n]][::-1],
            mean_abs[sorted_idx[:top_n]][::-1],
            color="#1D9E75", edgecolor="white", alpha=0.85
        )
        ax.set_xlabel("Valeur SHAP moyenne |val|", fontsize=10)
        ax.set_title(f"Importance des features — {target}", fontsize=11, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        path_bar = os.path.join(FIGURES_DIR, f"shap_bar_{target}.png")
        plt.savefig(path_bar, dpi=130, bbox_inches="tight")
        plt.close()

        shap_figures[target] = {"beeswarm": path_bee, "bar": path_bar,
                                  "top_feature": features[sorted_idx[0]],
                                  "top_shap": round(float(mean_abs[sorted_idx[0]]), 4)}

    print(f"    {len(shap_figures)} cibles analysées ✅")
    return shap_figures, all_shap_vals


# ─────────────────────────────────────────────
# GÉNÉRATION TEXTE VIA GEMINI
# ─────────────────────────────────────────────
def generate_interpretation(metrics: dict, shap_figures: dict, features: list) -> dict:
    if not GEMINI_API_KEY:
        print("  ⚠ Clé Gemini absente — textes de remplacement utilisés")
        return _fallback_texts(metrics, shap_figures)

    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-2.0-flash")
    texts = {}

    print("\n  Génération des interprétations via Gemini...")

    # ── Résumé global ──
    results_summary = json.dumps(metrics.get("results", []), indent=2)
    prompt_global = f"""Tu es un expert en emballages bioplastiques et en apprentissage automatique.
Rédige en français un paragraphe de 150 mots résumant ces résultats de comparaison RF vs XGBoost :

{results_summary}

Explique clairement quel modèle est le meilleur et pourquoi, en citant les R² moyens.
Adopte un ton académique adapté à un mémoire de master."""
    try:
        resp = model.generate_content(prompt_global)
        texts["global_summary"] = resp.text.strip()
    except Exception as e:
        texts["global_summary"] = _fallback_texts(metrics, shap_figures)["global_summary"]

    # ── Interprétation SHAP par cible ──
    shap_interpretations = {}
    for target, info in shap_figures.items():
        target_metrics = {}
        for res in metrics.get("results", []):
            target_metrics[res["model"]] = res["per_target"].get(target, {})

        prompt_shap = f"""Variable cible : {target}
Feature la plus influente (SHAP) : {info['top_feature']} (valeur SHAP = {info['top_shap']})
Métriques : {json.dumps(target_metrics)}

En 80 mots maximum, en français, explique l'influence de {info['top_feature']} sur {target}
dans le contexte des films bioplastiques. Adopte un ton académique."""
        try:
            resp = model.generate_content(prompt_shap)
            shap_interpretations[target] = resp.text.strip()
        except Exception:
            shap_interpretations[target] = (
                f"La feature {info['top_feature']} est la plus influente pour prédire "
                f"{target} avec une valeur SHAP moyenne de {info['top_shap']}."
            )

    texts["shap_interpretations"] = shap_interpretations
    print("  Interprétations générées ✅")
    return texts


def _fallback_texts(metrics: dict, shap_figures: dict) -> dict:
    best = metrics.get("best_model", "RandomForest")
    results = metrics.get("results", [])
    r2_str = " | ".join(
        f"{r['model']}: R²={r['global']['mean_R2']}" for r in results
    )
    return {
        "global_summary": (
            f"Deux algorithmes d'apprentissage automatique multi-output ont été comparés "
            f"sur le dataset de films bioplastiques : {r2_str}. "
            f"Le modèle {best} obtient les meilleures performances globales. "
            f"Ces résultats démontrent la faisabilité d'une approche prédictive "
            f"pour les propriétés des films d'emballage bioplastiques."
        ),
        "shap_interpretations": {
            t: f"La feature {info['top_feature']} est la plus déterminante pour {t} "
               f"(SHAP moyen = {info['top_shap']})."
            for t, info in shap_figures.items()
        }
    }


# ─────────────────────────────────────────────
# GÉNÉRATION PDF
# ─────────────────────────────────────────────
def build_pdf(metrics: dict, shap_figures: dict, texts: dict,
              features: list, targets: list, best_name: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    doc = SimpleDocTemplate(
        OUTPUT_PDF, pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2.5*cm, bottomMargin=2*cm
    )

    styles = getSampleStyleSheet()
    # Styles personnalisés
    s_title   = ParagraphStyle("MyTitle",   parent=styles["Title"],
                                fontSize=20, spaceAfter=6, textColor=colors.HexColor("#0F6E56"),
                                alignment=TA_CENTER, fontName="Helvetica-Bold")
    s_h1      = ParagraphStyle("MyH1",      parent=styles["Heading1"],
                                fontSize=14, textColor=colors.HexColor("#0F6E56"),
                                spaceBefore=16, spaceAfter=6, fontName="Helvetica-Bold")
    s_h2      = ParagraphStyle("MyH2",      parent=styles["Heading2"],
                                fontSize=11, textColor=colors.HexColor("#1D9E75"),
                                spaceBefore=10, spaceAfter=4, fontName="Helvetica-Bold")
    s_body    = ParagraphStyle("MyBody",    parent=styles["Normal"],
                                fontSize=10, leading=16, alignment=TA_JUSTIFY)
    s_caption = ParagraphStyle("Caption",   parent=styles["Normal"],
                                fontSize=9,  leading=13, textColor=colors.HexColor("#5F5E5A"),
                                alignment=TA_CENTER)
    s_center  = ParagraphStyle("Center",    parent=styles["Normal"],
                                fontSize=10, alignment=TA_CENTER)
    s_meta    = ParagraphStyle("Meta",      parent=styles["Normal"],
                                fontSize=9,  textColor=colors.HexColor("#888780"),
                                alignment=TA_CENTER)

    story = []
    W = 17 * cm  # largeur utile

    # ═══════════════════════════════════════
    # PAGE DE TITRE
    # ═══════════════════════════════════════
    story.append(Spacer(1, 3*cm))
    story.append(Paragraph("Rapport d'Analyse XAI et SHAP", s_title))
    story.append(Paragraph("Films bioplastiques — Emballages durables", s_title))
    story.append(Spacer(1, 0.5*cm))
    story.append(HRFlowable(width=W, thickness=2, color=colors.HexColor("#1D9E75")))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(
        f"Modèle sélectionné : <b>{best_name}</b> &nbsp;&nbsp;|&nbsp;&nbsp; "
        f"Cibles : {len(targets)} &nbsp;&nbsp;|&nbsp;&nbsp; "
        f"Features : {len(features)}",
        s_center
    ))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        f"Généré le {datetime.now().strftime('%d/%m/%Y à %H:%M')} &nbsp;&nbsp;|&nbsp;&nbsp; "
        f"Pipeline LangGraph — Agent 3",
        s_meta
    ))
    story.append(PageBreak())

    # ═══════════════════════════════════════
    # 1. RÉSUMÉ EXÉCUTIF
    # ═══════════════════════════════════════
    story.append(Paragraph("1. Résumé exécutif", s_h1))
    story.append(HRFlowable(width=W, thickness=0.5, color=colors.HexColor("#1D9E75")))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(texts.get("global_summary", ""), s_body))
    story.append(Spacer(1, 0.5*cm))

    # ═══════════════════════════════════════
    # 2. COMPARAISON RF vs XGBoost
    # ═══════════════════════════════════════
    story.append(Paragraph("2. Comparaison des modèles RF vs XGBoost", s_h1))
    story.append(HRFlowable(width=W, thickness=0.5, color=colors.HexColor("#1D9E75")))
    story.append(Spacer(1, 0.3*cm))

    # Tableau récapitulatif
    results = metrics.get("results", [])
    if results:
        header = ["Modèle", "R² moyen", "RMSE moyen", "MAE moyen"]
        data = [header]
        for res in results:
            g = res["global"]
            data.append([
                res["model"],
                str(g["mean_R2"]),
                str(g["mean_RMSE"]),
                str(g["mean_MAE"]),
            ])
        tbl = Table(data, colWidths=[4.5*cm, 3.5*cm, 4*cm, 4*cm])
        tbl.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0), colors.HexColor("#1D9E75")),
            ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
            ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 9),
            ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.HexColor("#F1EFE8"), colors.white]),
            ("GRID",          (0, 0), (-1, -1), 0.3, colors.HexColor("#D3D1C7")),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph("Tableau 1 — Métriques globales par modèle", s_caption))
        story.append(Spacer(1, 0.4*cm))

    # Figure comparaison R²
    fig_comp = metrics.get("figures", {}).get("comparison", "")
    if fig_comp and os.path.exists(fig_comp):
        story.append(RLImage(fig_comp, width=W, height=9*cm))
        story.append(Paragraph("Figure 1 — Score R² par cible pour RF et XGBoost", s_caption))
        story.append(Spacer(1, 0.4*cm))

    # Heatmap
    fig_heat = metrics.get("figures", {}).get("heatmap", "")
    if fig_heat and os.path.exists(fig_heat):
        story.append(RLImage(fig_heat, width=W, height=7*cm))
        story.append(Paragraph("Figure 2 — Heatmap des scores R²", s_caption))
        story.append(Spacer(1, 0.4*cm))

    # Scatter prédit vs réel
    fig_scat = metrics.get("figures", {}).get("scatter", "")
    if fig_scat and os.path.exists(fig_scat):
        story.append(PageBreak())
        story.append(Paragraph("2.1 Valeurs prédites vs réelles — meilleur modèle", s_h2))
        story.append(RLImage(fig_scat, width=W, height=14*cm))
        story.append(Paragraph(
            f"Figure 3 — Scatter plots des valeurs prédites vs réelles ({best_name})", s_caption))

    # Tableau détaillé par cible
    story.append(PageBreak())
    story.append(Paragraph("2.2 Métriques détaillées par variable cible", s_h2))
    story.append(Spacer(1, 0.2*cm))

    header2 = ["Variable cible"] + [f"{r['model']}\nR²" for r in results] + \
              [f"{r['model']}\nRMSE" for r in results]
    data2 = [header2]
    for t in targets:
        row = [t]
        for res in results:
            row.append(str(res["per_target"].get(t, {}).get("R2", "N/A")))
        for res in results:
            row.append(str(res["per_target"].get(t, {}).get("RMSE", "N/A")))
        data2.append(row)

    col_w = [4.5*cm] + [2.5*cm] * (len(data2[0]) - 1)
    tbl2 = Table(data2, colWidths=col_w)
    tbl2.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), colors.HexColor("#0F6E56")),
        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 8),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.HexColor("#E1F5EE"), colors.white]),
        ("GRID",          (0, 0), (-1, -1), 0.3, colors.HexColor("#9FE1CB")),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(tbl2)
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph("Tableau 2 — Métriques détaillées R² et RMSE par cible", s_caption))

    # ═══════════════════════════════════════
    # 3. ANALYSE SHAP
    # ═══════════════════════════════════════
    story.append(PageBreak())
    story.append(Paragraph("3. Analyse XAI — SHAP Values", s_h1))
    story.append(HRFlowable(width=W, thickness=0.5, color=colors.HexColor("#1D9E75")))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "Les valeurs SHAP (SHapley Additive exPlanations) permettent d'expliquer localement "
        "et globalement les décisions du modèle, en attribuant à chaque feature une contribution "
        "quantifiée à la prédiction.", s_body
    ))
    story.append(Spacer(1, 0.4*cm))

    # SHAP par cible
    shap_interps = texts.get("shap_interpretations", {})
    fig_num = 4

    for i, (target, info) in enumerate(shap_figures.items()):
        story.append(Paragraph(f"3.{i+1}  {target}", s_h2))

        # Interprétation textuelle
        interp = shap_interps.get(target, "")
        if interp:
            story.append(Paragraph(interp, s_body))
            story.append(Spacer(1, 0.2*cm))

        # Feature la plus influente
        story.append(Paragraph(
            f"<b>Feature dominante :</b> {info['top_feature']} "
            f"(valeur SHAP moyenne = {info['top_shap']})", s_body
        ))
        story.append(Spacer(1, 0.2*cm))

        # Figures beeswarm + bar côte à côte
        figs_row = []
        if os.path.exists(info["beeswarm"]):
            figs_row.append(RLImage(info["beeswarm"], width=W*0.56, height=6*cm))
        if os.path.exists(info["bar"]):
            figs_row.append(RLImage(info["bar"], width=W*0.42, height=6*cm))

        if len(figs_row) == 2:
            tbl_fig = Table([figs_row], colWidths=[W*0.56, W*0.42])
            tbl_fig.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                          ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
            story.append(tbl_fig)
            story.append(Paragraph(
                f"Figure {fig_num} — SHAP beeswarm (gauche) et importance moyenne (droite) — {target}",
                s_caption
            ))
        elif len(figs_row) == 1:
            story.append(figs_row[0])
        fig_num += 1
        story.append(Spacer(1, 0.5*cm))

        # Saut de page tous les 2 cibles (sauf la dernière)
        if (i + 1) % 2 == 0 and i + 1 < len(shap_figures):
            story.append(PageBreak())

    # ═══════════════════════════════════════
    # 4. CONCLUSION
    # ═══════════════════════════════════════
    story.append(PageBreak())
    story.append(Paragraph("4. Conclusion", s_h1))
    story.append(HRFlowable(width=W, thickness=0.5, color=colors.HexColor("#1D9E75")))
    story.append(Spacer(1, 0.3*cm))

    best_r2 = next(
        (r["global"]["mean_R2"] for r in results if r["model"] == best_name), "N/A"
    )
    conclusion = (
        f"Cette étude a appliqué une approche d'apprentissage automatique multi-output "
        f"pour prédire simultanément {len(targets)} propriétés de films bioplastiques "
        f"à partir de {len(features)} variables compositionnelles et structurelles. "
        f"Le modèle <b>{best_name}</b> s'est révélé le plus performant avec un R² moyen "
        f"de <b>{best_r2}</b>. "
        f"L'analyse SHAP a permis d'identifier les features les plus déterminantes "
        f"pour chaque propriété cible, fournissant une interprétabilité essentielle "
        f"pour orienter la formulation de nouveaux films d'emballage durables. "
        f"Ces résultats constituent une base solide pour la conception assistée par IA "
        f"de bioplastiques aux propriétés optimisées."
    )
    story.append(Paragraph(conclusion, s_body))

    # ═══════════════════════════════════════
    # BUILD
    # ═══════════════════════════════════════
    doc.build(story)
    print(f"\n  PDF généré : {OUTPUT_PDF}")
    return OUTPUT_PDF


# ─────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────
def run_xai_agent():
    print(f"\n{'═'*55}")
    print("  [AGENT 3] Rapport XAI / SHAP")
    print(f"{'═'*55}")

    if not os.path.exists(METRICS_JSON):
        raise FileNotFoundError(
            f"Fichier metrics.json introuvable : {METRICS_JSON}\n"
            "Lance d'abord l'Agent 2 (agent2_ml.py)"
        )

    # 1. Chargement
    pipeline, best_name, X, Y, features, targets, metrics = load_artifacts(METRICS_JSON)

    # 2. SHAP
    shap_figures, _ = compute_shap(pipeline, X, Y, features, targets, best_name)

    # 3. Textes Gemini
    texts = generate_interpretation(metrics, shap_figures, features)

    # 4. PDF
    pdf_path = build_pdf(metrics, shap_figures, texts, features, targets, best_name)

    print(f"\n{'═'*55}")
    print("  AGENT 3 TERMINÉ ✅")
    print(f"  Rapport : {pdf_path}")
    print(f"{'═'*55}\n")
    return pdf_path


if __name__ == "__main__":
    run_xai_agent()
