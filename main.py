"""
main.py - Point d'entrée principal du système multi-agents LangGraph
Usage : python main.py
"""
from dotenv import load_dotenv
from graph.graph import graph

load_dotenv()


def run_agents(task: str) -> str:
    """
    Lance le pipeline d'agents sur une tâche donnée.
    
    Args:
        task: La tâche ou question à traiter
    
    Returns:
        La réponse finale rédigée par l'agent Writer
    """
    print("\n" + "=" * 60)
    print(f"  TÂCHE : {task}")
    print("=" * 60 + "\n")

    # État initial
    initial_state = {
        "messages":     [],
        "task":         task,
        "plan":         "",
        "research":     "",
        "critique":     "",
        "final_answer": "",
    }

    # Exécution du graphe
    result = graph.invoke(initial_state)

    print("\n" + "=" * 60)
    print("  RÉPONSE FINALE")
    print("=" * 60)
    print(result["final_answer"])
    print("=" * 60 + "\n")

    return result["final_answer"]


def visualize_graph():
    """Affiche la structure du graphe en ASCII."""
    try:
        print("\nStructure du graphe :")
        print(graph.get_graph().draw_ascii())
    except Exception:
        print("START → Planner → Researcher → Critic → Writer → END")


if __name__ == "__main__":
    # Affiche la structure du graphe
    visualize_graph()

    # Exemple de tâche - change la question ici !
    task = "Explique les systèmes multi-agents et leur utilité dans l'IA moderne"

    run_agents(task)
