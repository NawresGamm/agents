"""
pipeline.py — Orchestrateur LangGraph : Agent1 → Agent2 → Agent3
Lance les 3 agents en séquence via un graphe d'états.
Usage : python pipeline.py
"""

import os
import sys
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# ÉTAT PARTAGÉ ENTRE LES 3 AGENTS
# ─────────────────────────────────────────────
class PipelineState(TypedDict):
    # Agent 1
    pdf_folder:     str
    csv_path:       Optional[str]
    n_articles:     Optional[int]
    n_formulations: Optional[int]
    agent1_done:    bool
    agent1_error:   Optional[str]

    # Agent 2
    metrics_path:   Optional[str]
    best_model:     Optional[str]
    mean_r2:        Optional[float]
    agent2_done:    bool
    agent2_error:   Optional[str]

    # Agent 3
    pdf_report:     Optional[str]
    agent3_done:    bool
    agent3_error:   Optional[str]

    # Global
    errors:         list


# ─────────────────────────────────────────────
# NŒUD 1 — EXTRACTION RAG
# ─────────────────────────────────────────────
def node_rag_extraction(state: PipelineState) -> dict:
    print("\n" + "█"*55)
    print("  NŒUD 1 — EXTRACTION RAG")
    print("█"*55)

    try:
        # Import local du script RAG existant
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

        # Vérification que le dossier PDF existe
        pdf_folder = state.get("pdf_folder", "./pdfs")
        if not os.path.exists(pdf_folder):
            os.makedirs(pdf_folder, exist_ok=True)
            print(f"  ⚠ Dossier créé : {pdf_folder}")
            print("  ⚠ Aucun PDF trouvé — utilisation du CSV existant si disponible")

        from pathlib import Path
        pdfs = list(Path(pdf_folder).glob("*.pdf"))

        if not pdfs:
            # Vérifie si un CSV existe déjà
            csv_fallback = "./output/dataset_bioplastic_rag.csv"
            if os.path.exists(csv_fallback):
                import pandas as pd
                df = pd.read_csv(csv_fallback)
                print(f"  CSV existant trouvé : {len(df)} lignes")
                return {
                    "csv_path": csv_fallback,
                    "n_articles": 0,
                    "n_formulations": len(df),
                    "agent1_done": True,
                    "agent1_error": None,
                }
            else:
                raise FileNotFoundError(
                    f"Aucun PDF dans '{pdf_folder}' et aucun CSV existant."
                )

        # Import du pipeline RAG (ton script original)
        import importlib.util
        rag_path = os.path.join(os.path.dirname(__file__), "..", "rag_pipeline.py")
        if not os.path.exists(rag_path):
            # Fallback : chercher dans le répertoire courant
            rag_path = "./rag_pipeline.py"

        if os.path.exists(rag_path):
            spec = importlib.util.spec_from_file_location("rag_pipeline", rag_path)
            rag_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rag_mod)
            rag_mod.run_rag_pipeline(pdf_folder)
        else:
            print("  ⚠ rag_pipeline.py non trouvé — skipping (utilise CSV existant)")

        import pandas as pd
        csv_path = "./output/dataset_bioplastic_rag.csv"
        df = pd.read_csv(csv_path)

        return {
            "csv_path": csv_path,
            "n_articles": len(pdfs),
            "n_formulations": len(df),
            "agent1_done": True,
            "agent1_error": None,
        }

    except Exception as e:
        err = str(e)
        print(f"  ❌ Erreur Agent 1 : {err}")
        return {
            "agent1_done": False,
            "agent1_error": err,
            "errors": state.get("errors", []) + [f"Agent1: {err}"],
        }


# ─────────────────────────────────────────────
# NŒUD 2 — ENTRAÎNEMENT ML
# ─────────────────────────────────────────────
def node_ml_training(state: PipelineState) -> dict:
    print("\n" + "█"*55)
    print("  NŒUD 2 — ENTRAÎNEMENT ML")
    print("█"*55)

    if not state.get("agent1_done") and not os.path.exists("./output/dataset_bioplastic_rag.csv"):
        err = "Agent 1 non terminé — ML annulé"
        print(f"  ❌ {err}")
        return {
            "agent2_done": False,
            "agent2_error": err,
            "errors": state.get("errors", []) + [f"Agent2: {err}"],
        }

    try:
        from agents.agent2_ml import run_ml_agent
        csv = state.get("csv_path", "./output/dataset_bioplastic_rag.csv")
        result = run_ml_agent(csv)

        return {
            "metrics_path": "./output/metrics.json",
            "best_model":   result.get("best_model", ""),
            "mean_r2":      result.get("results", [{}])[0].get("global", {}).get("mean_R2"),
            "agent2_done":  True,
            "agent2_error": None,
        }
    except Exception as e:
        err = str(e)
        print(f"  ❌ Erreur Agent 2 : {err}")
        return {
            "agent2_done":  False,
            "agent2_error": err,
            "errors": state.get("errors", []) + [f"Agent2: {err}"],
        }


# ─────────────────────────────────────────────
# NŒUD 3 — RAPPORT XAI
# ─────────────────────────────────────────────
def node_xai_report(state: PipelineState) -> dict:
    print("\n" + "█"*55)
    print("  NŒUD 3 — RAPPORT XAI / SHAP")
    print("█"*55)

    if not state.get("agent2_done"):
        err = "Agent 2 non terminé — rapport annulé"
        print(f"  ❌ {err}")
        return {
            "agent3_done":  False,
            "agent3_error": err,
            "errors": state.get("errors", []) + [f"Agent3: {err}"],
        }

    try:
        from agents.agent3_xai import run_xai_agent
        pdf_path = run_xai_agent()
        return {
            "pdf_report":  pdf_path,
            "agent3_done": True,
            "agent3_error": None,
        }
    except Exception as e:
        err = str(e)
        print(f"  ❌ Erreur Agent 3 : {err}")
        return {
            "agent3_done":  False,
            "agent3_error": err,
            "errors": state.get("errors", []) + [f"Agent3: {err}"],
        }


# ─────────────────────────────────────────────
# ASSEMBLAGE DU GRAPHE
# ─────────────────────────────────────────────
def build_pipeline():
    builder = StateGraph(PipelineState)

    builder.add_node("rag_extraction", node_rag_extraction)
    builder.add_node("ml_training",    node_ml_training)
    builder.add_node("xai_report",     node_xai_report)

    builder.add_edge(START,             "rag_extraction")
    builder.add_edge("rag_extraction",  "ml_training")
    builder.add_edge("ml_training",     "xai_report")
    builder.add_edge("xai_report",      END)

    return builder.compile()


# ─────────────────────────────────────────────
# RÉSUMÉ FINAL
# ─────────────────────────────────────────────
def print_summary(final_state: dict):
    print("\n" + "═"*55)
    print("  RÉSUMÉ DU PIPELINE")
    print("═"*55)

    checks = [
        ("Agent 1 — Extraction RAG",   final_state.get("agent1_done"), final_state.get("agent1_error")),
        ("Agent 2 — Entraînement ML",  final_state.get("agent2_done"), final_state.get("agent2_error")),
        ("Agent 3 — Rapport XAI/SHAP", final_state.get("agent3_done"), final_state.get("agent3_error")),
    ]
    for label, done, err in checks:
        icon = "✅" if done else "❌"
        print(f"  {icon}  {label}")
        if err:
            print(f"       → {err}")

    if final_state.get("n_formulations"):
        print(f"\n  Formulations extraites : {final_state['n_formulations']}")
    if final_state.get("best_model"):
        print(f"  Meilleur modèle       : {final_state['best_model']}")
    if final_state.get("mean_r2"):
        print(f"  R² moyen              : {final_state['mean_r2']}")
    if final_state.get("pdf_report"):
        print(f"  Rapport PDF           : {final_state['pdf_report']}")
    print("═"*55 + "\n")


# ─────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Pipeline LangGraph — Bioplastiques")
    parser.add_argument("--pdfs",  default="./pdfs",   help="Dossier des PDFs")
    parser.add_argument("--start", default="agent1",
                        choices=["agent1", "agent2", "agent3"],
                        help="Agent de départ (agent2/3 si déjà extrait)")
    args = parser.parse_args()

    pipeline = build_pipeline()

    # Visualisation ASCII du graphe
    try:
        print("\nStructure du graphe :")
        print(pipeline.get_graph().draw_ascii())
    except Exception:
        print("START → rag_extraction → ml_training → xai_report → END")

    # État initial
    initial_state: PipelineState = {
        "pdf_folder":     args.pdfs,
        "csv_path":       None,
        "n_articles":     None,
        "n_formulations": None,
        "agent1_done":    False,
        "agent1_error":   None,
        "metrics_path":   None,
        "best_model":     None,
        "mean_r2":        None,
        "agent2_done":    False,
        "agent2_error":   None,
        "pdf_report":     None,
        "agent3_done":    False,
        "agent3_error":   None,
        "errors":         [],
    }

    # Reprise depuis agent2 ou agent3 si CSV/metrics déjà générés
    if args.start == "agent2":
        initial_state["agent1_done"] = True
        initial_state["csv_path"]    = "./output/dataset_bioplastic_rag.csv"
        print("  ▶ Démarrage depuis l'Agent 2")
    elif args.start == "agent3":
        initial_state["agent1_done"] = True
        initial_state["agent2_done"] = True
        initial_state["csv_path"]    = "./output/dataset_bioplastic_rag.csv"
        initial_state["metrics_path"]= "./output/metrics.json"
        print("  ▶ Démarrage depuis l'Agent 3")

    # Exécution
    final_state = pipeline.invoke(initial_state)
    print_summary(final_state)
