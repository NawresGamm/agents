# 🤖 Agentic Mémoire - Système Multi-Agents LangGraph

Projet de système agentique pour mémoire de Master en IA.
Architecture : **Planner → Researcher → Critic → Writer**

---

## 🚀 Installation (première fois)

### Étape 1 : Double-clique sur `setup.bat`
Ce script fait tout automatiquement :
- Crée l'environnement virtuel
- Installe toutes les bibliothèques
- Vérifie l'installation

### Étape 2 : Configure tes clés API
Ouvre le fichier `.env` et remplis :
```
GOOGLE_API_KEY=ta_vraie_cle_ici
```
👉 Obtenir une clé Gemini gratuite : https://aistudio.google.com/apikey

---

## ▶️ Utilisation quotidienne

```bash
# 1. Activer l'environnement virtuel
venv\Scripts\activate

# 2. Lancer le système
python main.py
```

---

## 📁 Structure du projet

```
agentic_memoire/
├── main.py              ← Point d'entrée principal
├── test_install.py      ← Vérifie les installations
├── setup.bat            ← Installation automatique
├── requirements.txt     ← Liste des dépendances
├── .env                 ← Clés API (NE PAS partager !)
│
├── graph/
│   ├── state.py         ← État partagé entre agents
│   ├── nodes.py         ← Définition de chaque agent
│   └── graph.py         ← Assemblage du graphe
│
└── tools/
    └── search.py        ← Outil de recherche web
```

---

## 🏗️ Architecture des agents

```
START
  │
  ▼
┌─────────┐
│ Planner │  → Décompose la tâche en étapes
└─────────┘
  │
  ▼
┌────────────┐
│ Researcher │  → Recherche des informations détaillées
└────────────┘
  │
  ▼
┌────────┐
│ Critic │  → Évalue et identifie les manques
└────────┘
  │
  ▼
┌────────┐
│ Writer │  → Rédige la réponse finale structurée
└────────┘
  │
  ▼
 END
```

---

## 🔧 Personnalisation

Pour changer la tâche, modifie dans `main.py` :
```python
task = "Ta nouvelle question ici"
```

Pour modifier le comportement d'un agent, modifie les prompts dans `graph/nodes.py`.

---

## 📦 Bibliothèques utilisées

| Bibliothèque | Rôle |
|---|---|
| `langgraph` | Orchestration du graphe d'agents |
| `langchain-google-genai` | Connexion à Gemini |
| `chromadb` | Base vectorielle pour RAG |
| `sentence-transformers` | Embeddings pour RAG |
| `duckduckgo-search` | Recherche web gratuite |
| `langsmith` | Visualisation et débogage |
