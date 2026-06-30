"""
test_install.py - Vérifie que toutes les bibliothèques sont bien installées
Lance ce fichier après le setup : python test_install.py
"""

tests = [
    ("langgraph",               "LangGraph"),
    ("langchain",               "LangChain"),
    ("langchain_core",          "LangChain Core"),
    ("langchain_community",     "LangChain Community"),
    ("langchain_google_genai",  "LangChain Google Gemini"),
    ("dotenv",                  "Python DotEnv"),
    ("chromadb",                "ChromaDB"),
    ("sentence_transformers",   "Sentence Transformers"),
    ("pypdf",                   "PyPDF"),
    ("langsmith",               "LangSmith"),
]

print("=" * 50)
print("   Vérification des installations")
print("=" * 50)

all_ok = True
for module, name in tests:
    try:
        __import__(module)
        print(f"  ✅  {name}")
    except ImportError:
        print(f"  ❌  {name}  <-- À installer !")
        all_ok = False

print("=" * 50)
if all_ok:
    print("  Tout est installé ! Tu peux démarrer.")
else:
    print("  Certaines bibliothèques manquent.")
    print("  Lance : pip install -r requirements.txt")
print("=" * 50)

# Test du graphe
if all_ok:
    try:
        from langgraph.graph import StateGraph, START, END
        print("\n  Test LangGraph : OK - Graphe importé avec succès !")
    except Exception as e:
        print(f"\n  Erreur LangGraph : {e}")
