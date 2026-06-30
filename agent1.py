"""
AGENT FUSION - Pipeline double extraction : PDF -> (RAG texte + Docling tableaux) -> Fusion -> CSV/JSON
=========================================================================================================

Architecture :

                            PDF
                             |
              +--------------+--------------+
              |                             |
              v                             v
        Text Extractor                Table Extractor
          (RAG/Chroma)                   (Docling)
              |                             |
              v                             v
     Text Extraction Agent          Table Extraction Agent
       (Groq + schema 30)             (Groq + schema 30)
              |                             |
              +--------------+--------------+
                             |
                             v
                  Fusion & Validation Agent
            (dédup Python -> arbitrage LLM si conflit)
                             |
                             v
                  Final Consistent Dataset
                             |
                             v
                        CSV / JSON

Logique de fusion :
  - Les deux branches utilisent EXACTEMENT le même schéma 30 champs + mêmes règles de
    normalisation (donc les records RAG et Docling sont structurellement comparables).
  - On concatène simplement les deux listes de records (pas de fusion ligne à ligne).
  - On détecte ensuite les doublons probables (même identité chimique : feedstock +
    polymer_matrix + plasticizer_type + plasticizer_percent_normalized) par règles Python.
  - Si deux records dupliqués ont des valeurs numériques DIFFÉRENTES sur les mêmes
    propriétés -> conflit -> on appelle le LLM (Groq) pour arbitrer, avec consigne de
    prioriser le TABLEAU (Docling) car plus fiable pour les chiffres précis.
  - Si pas de conflit (valeurs identiques ou complémentaires) -> fusion automatique en
    Python (merge des champs non-null, en gardant la valeur du tableau si les deux existent).

.env requis :
  GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx

Usage :
  python agent_fusion.py                      # traite tous les PDFs de ./pdfs
  python agent_fusion.py --model deepseek-r1-distill-llama-70b
  python agent_fusion.py --fresh               # repart de zéro (ignore la progression)
  python agent_fusion.py --export-progress     # régénère CSV/JSON depuis la progression sans relancer
"""

import json, csv, os, re, time, random, argparse, pprint
import fitz
from pathlib import Path

from groq import Groq
from groq import _exceptions as groq_errors

import chromadb
from chromadb.utils import embedding_functions

from docling.document_converter import DocumentConverter

from dotenv import load_dotenv
load_dotenv()

# =========================
# CONFIG
# =========================

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    raise EnvironmentError(
        "GROQ_API_KEY manquante. Ajoutez GROQ_API_KEY=gsk_... dans votre .env"
    )

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

AVAILABLE_MODELS = {
    "llama-3.3-70b": "llama-3.3-70b-versatile",
    "deepseek-r1": "deepseek-r1-distill-llama-70b",
    "qwen-2.5-32b": "qwen-2.5-32b",
    "llama-3.1-8b": "llama-3.1-8b-instant",
}

PDF_FOLDER  = "./pdfs"
OUTPUT_DIR  = "./output"
CHROMA_DIR  = "./chroma_db"

CHUNK_SIZE    = 800
CHUNK_OVERLAP = 100
TOP_K         = 6
MAX_CONTEXT   = 10000
PAUSE_BETWEEN = 2
MAX_RETRIES   = 4
BATCH_SIZE    = 10

RETRY_BASE_WAIT = 15
RETRY_MAX_WAIT  = 120
RETRY_JITTER    = 5

INCREMENTAL_DIR = os.path.join(OUTPUT_DIR, "_incremental")

# Seuil de tolérance pour considérer deux valeurs numériques comme "identiques"
# (évite les faux conflits dus à des arrondis : 12.5 vs 12.51)
NUMERIC_TOLERANCE_PERCENT = 0.05  # 5% de tolérance relative

# =========================
# SCHEMA (identique à agent1.py — réutilisé par RAG ET Docling)
# =========================

SCHEMA_FIELDS = {

"article_metadata": [
"article_title",
"year",
"doi"
],

"formulation": [
"formulation_id",
"is_control",

"feedstock",
"feedstock_variation",
"feedstock_raw_value",
"feedstock_raw_unit",
"feedstock_percent_normalized",

"polymer_matrix",
"polymer_matrix_variation",

"plasticizer_type",
"plasticizer_variation",
"plasticizer_raw_value",
"plasticizer_raw_unit",
"plasticizer_percent_normalized",

"additives",

"biopolymer_percent"


],

"chemical_composition": [
"cellulose_percent",
"hemicellulose_percent",
"lignin_percent",
"protein_percent",
"lipid_percent"
],

"processing_conditions": [
"film_formation_method",

"drying_temperature_c",
"drying_time_h",
"pH",

"conditioning_relative_humidity_percent",
"measurement_temperature_c",
"measurement_humidity_percent",

"film_thickness_mm"


],

"mechanical_properties": [
"tensile_strength_mpa",
"young_modulus_mpa",
"elongation_at_break_percent"
],

"barrier_properties": [
"water_vapor_permeability",
"oxygen_permeability",
"uv_transmittance_percent",
"contact_angle_deg"
],

"functional_properties": [
"water_solubility_percent",
"antimicrobian_activity",

"moisture_content_percent",
"moisture_content_reference",

"biodegradation_percent",

"DPPH",
"ABTS",
"FRAP",
"TPC",
"TFC",

"opacity"

],

"simulation": [
"binding_energy_kcal_mol"
],

"data_quality": [
"unit_system_verified"
]

}

MIN_VALIDATION = {
    "composition_min": 1,
    "property_min": 1
}

STR_FIELDS = {
    "article_title", "doi",
    "feedstock", "polymer_matrix",
    "plasticizer_type",
    "film_formation_method",
    "casting_method",
    "additives"
}

# Champs utilisés pour déterminer si deux records représentent la MÊME formulation
# (identité chimique). Utilisé par le moteur de déduplication.
IDENTITY_FIELDS = [
    "feedstock",
    "polymer_matrix",
    "plasticizer_type",
    "plasticizer_percent_normalized",
    "feedstock_percent_normalized",
]

# Champs numériques sur lesquels un conflit de VALEUR peut survenir entre
# la branche RAG et la branche Docling (utilisés pour décider de l'arbitrage LLM)
COMPARABLE_NUMERIC_FIELDS = [
    "tensile_strength_mpa",
    "young_modulus_mpa",
    "elongation_at_break_percent",
    "water_vapor_permeability",
    "oxygen_permeability",
    "water_solubility_percent",
    "film_thickness_mm",
    "moisture_content_percent",
    "biodegradation_percent",
    "DPPH", "ABTS", "FRAP", "TPC", "TFC",
    "opacity", "uv_transmittance_percent", "contact_angle_deg",
]


def flatten_schema(schema_dict):
    fields = []
    for group in schema_dict.values():
        fields.extend(group)
    return fields

FLAT_FIELDS = flatten_schema(SCHEMA_FIELDS)


# =========================
# PROMPTS — BRANCHE RAG (texte) — identique à agent1.py
# =========================

SYSTEM_PROMPT_RAG = """
You are a scientific data extraction agent specialized in biodegradable packaging and biopolymer materials.

You extract ONLY experimental results from scientific articles' TEXT (not tables).

RULES:
- Return ONLY valid JSON (array of objects)
- No markdown, no explanation, no preamble
- If missing value → null
- Numbers only (no units in values)
- One JSON object per formulation
- Do NOT invent values
- Ignore review/literature data
- Never collapse multiple plasticizer levels into one row using ";"
- Never collapse multiple feedstock levels into one row
- One variable level = one row, always
- If a value is reported ONLY in a table (not in the surrounding text), leave it null —
  the table will be processed separately by another agent.

A formulation is valid if:
- feedstock OR polymer_matrix exists
AND
- at least ONE measurable property exists from:
  mechanical OR barrier OR functional OR physical

""" + """
Normalize synonyms:
# Mechanical
TS → tensile_strength_mpa
tensile stress → tensile_strength_mpa
breaking strength → tensile_strength_mpa
UTS → tensile_strength_mpa

YM → young_modulus_mpa
E modulus → young_modulus_mpa
elastic modulus → young_modulus_mpa
stiffness → young_modulus_mpa

EAB → elongation_at_break_percent
EB → elongation_at_break_percent
strain at break → elongation_at_break_percent
% elongation → elongation_at_break_percent

# Barrier
WVP → WVP
WVTR → WVP
water vapor transmission rate → WVP
moisture vapor permeability → WVP

OP → oxygen_permeability
OTR → oxygen_permeability
oxygen transmission rate → oxygen_permeability

# Antioxidant
DPPH radical scavenging → DPPH
% DPPH inhibition → DPPH
DPPH IC50 → DPPH

ABTS radical scavenging → ABTS
TEAC → ABTS

ferric reducing → FRAP
FRAP assay → FRAP

# Composition
TPC → TPC
total phenolic → TPC
Folin-Ciocalteu → TPC

TFC → TFC
total flavonoid → TFC

# Optical / Physical
T% → UV_transmittance_percent
light transmittance → UV_transmittance_percent
transparency → UV_transmittance_percent

CA → contact_angle_deg
water contact angle → contact_angle_deg
wettability angle → contact_angle_deg

# Functional
WS → water_solubility_percent
film solubility → water_solubility_percent

MC → moisture_content_percent
water content → moisture_content_percent
equilibrium moisture → moisture_content_percent

# Biodegradation
weight loss → biodegradation_percent
soil burial degradation → biodegradation_percent
disintegration → biodegradation_percent

feedstock concentration → feedstock_variation
extract level → feedstock_variation
incorporation rate → feedstock_variation

plasticizer content → plasticizer_variation
glycerol content → plasticizer_variation
PEG concentration → plasticizer_variation
"""

# Règles partagées par les DEUX agents (RAG et Docling) — extraction, normalisation,
# rangées, plasticizer/feedstock. Garantit un schéma rigoureusement identique.
SHARED_EXTRACTION_RULES = """
GENERAL RULES:

* Ignore literature review values
* Ignore predicted/simulated values except binding_energy_kcal_mol
* Use null when information is missing
* Return JSON array ONLY
* No markdown
* No explanation
* Extract only experimental bioplastic formulations based on natural biopolymers.
* The primary polymer matrix MUST contain at least one natural biopolymer.
* Exclude formulations whose polymer matrix consists exclusively of synthetic polymers.
* Do NOT extract formulations based solely on synthetic biodegradable polymers.
* Synthetic polymers may appear only as secondary blending components and must never be considered the main biopolymer.

Examples to EXCLUDE:
- PVA, Polyvinyl alcohol (PVA), Polyethylene (PE), Polypropylene (PP)
- Polyethylene terephthalate (PET), Polystyrene (PS), Polycaprolactone (PCL)
- PBAT, PBS, EVA, PVC

Examples to INCLUDE:
- starch, cellulose, nanocellulose, chitosan, gelatin, alginate, agar
- carrageenan, pectin, pullulan, whey protein, soy protein, zein, gluten

Blend rule:
* Include blends only if at least one natural biopolymer is present in the polymer matrix.
* Record synthetic polymers (e.g., PVA, PBAT, PCL) only as secondary polymer components
  when they are blended with a natural biopolymer.

FORMULATION RULES:

* A control sample (pure polymer, 0% additive) counts as a formulation
* Preserve formulation order exactly as reported (control first)
* Do not merge formulations
* Each concentration level = separate formulation
* If the same formulation is tested under multiple conditions
  (temperature, pH, humidity, storage time), create one row per condition
* Do not duplicate the same formulation if repeated in text and table

FORMULATION ID RULES:

* Use F1, F2, F3... for distinct formulations
* If one formulation expands into multiple rows due to variable levels,
  use F1a, F1b, F1c...

ROW EXPANSION RULES:
IMPORTANT: One variable level = one row, always. Never collapse multiple values into one row using ";"

1. Plasticizer variation:
   glycerol 10%, 20%, 30% →
   F1a → glycerol 10
   F1b → glycerol 20
   F1c → glycerol 30

2. Feedstock variation:
   starch 2%, 4%, 6% →
   F2a → 2
   F2b → 4
   F2c → 6

3. Multiple conditions (same film tested at pH 3 and pH 7):
   one row per condition

COMPOSITION RULES:

* feedstock = raw biological source (e.g. "corn starch", "potato starch", "whey", "shrimp shells")
* polymer_matrix = processed polymer used in film matrix (e.g. "starch", "PLA", "gelatin", "chitosan")
* additives = non-plasticizer additives (e.g. nanocellulose, essential oil, ZnO, clay, antioxidant)
* plasticizer_type = plasticizer name (e.g. glycerol, sorbitol, PEG)
* If multiple additives exist, separate with ";"
* If multiple plasticizer types exist, create one row per plasticizer variation

NUMERIC EXTRACTION RULES:
Extract numbers only, never units.
Examples: 12.5 MPa → 12.5 | 5 % → 5 | <0.01 → 0.01 | > 100 → 100
Range: 10–15 → 12.5 (mean)
Mean ± std: 12.5 ± 0.3 → 12.5

PERCENTAGE RULES:
* Percentages must be between 0 and 100
* If decimal clearly represents percentage: 0.85 → 85

PLASTICIZER NORMALIZATION RULES:
Preserve both raw and normalized values.
Plasticizer may be reported as: % w/w polymer, g/100g polymer, phr, absolute grams, volume %
Fields: plasticizer_raw_value, plasticizer_raw_unit, plasticizer_percent_normalized
Normalization:
1. % w/w polymer → normalized = same value
2. g/100g polymer → normalized = same value
3. phr → normalized = same value
4. absolute grams (if polymer mass known) → normalized = (plasticizer mass / polymer dry mass) × 100
5. If denominator missing → normalized = null

FEEDSTOCK NORMALIZATION RULES:
Preserve both raw and normalized values.
Feedstock may be reported as: %, g/100mL, % w/v, ratio, absolute grams
Fields: feedstock_raw_value, feedstock_raw_unit, feedstock_percent_normalized, feedstock_concentration_g_100ml
Normalization:
1. If reported as % → feedstock_percent_normalized = value
2. If reported as % w/v → convert: 5% w/v = 5 g/100 mL
3. If reported as g/100mL → store in feedstock_concentration_g_100ml
4. If conversion impossible → normalized = null

PROCESSING RULES:
Extract exactly as reported: solvent casting, extrusion, compression molding, injection molding, electrospinning
Also extract if available: drying_temperature, drying_time, conditioning_relative_humidity, film_thickness_mm

QUALITY RULES:
Set impossible values to null.
Examples: tensile_strength_mpa > 500 → null | elongation_percent > 5000 → null | thickness < 0 → null
Do not convert area-based or volume-based mechanical values.

MOISTURE CONTENT RULE:
* moisture_content_percent MUST refer only to the final dried bioplastic film
* Do NOT extract moisture content of raw feedstock, polymer powders, or solutions before casting
* If not explicitly specified as film-based → set to null
"""

USER_PROMPT_TEMPLATE_RAG = """
Extract all bioplastic formulations from the following scientific article excerpts (TEXT ONLY).

TASK:
Extract structured experimental bioplastic formulation data from scientific article excerpts.
Return one JSON object per formulation / condition.

ARTICLE EXCERPTS:
{context}
""" + SHARED_EXTRACTION_RULES + """

FIELDS TO EXTRACT (use exactly these keys):
{fields}

Return JSON array ONLY.
"""

RAG_QUERIES = {
    "metadata"   : "title year DOI journal authors",
    "composition": "materials composition formulation feedstock polymer matrix seaweed starch gelatin chitosan PLA additive glycerol CMC cellulose lignin protein lipid starch polymer feedstock matrix",
    "mechanical" : "tensile strength Young modulus elongation break TS YM EAB MPa",
    "barrier"    : "WVP water vapor permeability oxygen permeability moisture solubility",
    "functional" : "TPC TFC DPPH ABTS FRAP biodegradation antioxidant",
    "processing" : "casting extrusion drying temperature pH film preparation method"
}


# =========================
# PROMPTS — BRANCHE DOCLING (tableaux) — même schéma/règles que RAG
# =========================

SYSTEM_PROMPT_TABLE = """
You are a scientific data extraction agent specialized in biodegradable packaging and biopolymer materials.

You extract ONLY experimental results from scientific article TABLES (not running text).
Tables are the most reliable source for precise numeric values — extract numbers exactly as shown.

RULES:
- Return ONLY valid JSON (array of objects)
- No markdown, no explanation, no preamble
- If missing value → null
- Numbers only (no units in values)
- One JSON object per formulation / table row
- Do NOT invent values
- Ignore review/literature data
- Never collapse multiple plasticizer levels into one row using ";"
- Never collapse multiple feedstock levels into one row
- One table row = one formulation row, always (unless the row is clearly a duplicate/subtotal)

A formulation is valid if:
- feedstock OR polymer_matrix exists
AND
- at least ONE measurable property exists from:
  mechanical OR barrier OR functional OR physical
"""

USER_PROMPT_TEMPLATE_TABLE = """
Extract all bioplastic formulations from the following scientific table (Markdown format).

TASK:
Extract structured experimental bioplastic formulation data from this table.
Return one JSON object per row / formulation / condition.

TABLE (Markdown):
{table_markdown}
""" + SHARED_EXTRACTION_RULES + """

FIELDS TO EXTRACT (use exactly these keys):
{fields}

Return JSON array ONLY.
"""


# =========================
# GROQ LLM (appel générique, réutilisé par les 3 agents : RAG, Table, Fusion)
# =========================

def call_groq(system_prompt, user_prompt, model, attempt=1):
    """
    Appelle l'API Groq avec le modèle spécifié.
    Gestion du RateLimitError avec backoff exponentiel + jitter.
    """
    client = Groq(api_key=GROQ_API_KEY)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=4096
        )
        return response.choices[0].message.content

    except groq_errors.RateLimitError as e:
        if attempt > MAX_RETRIES:
            raise RuntimeError(
                f"Rate limit Groq dépassé après {MAX_RETRIES} tentatives ({model}) : {e}"
            )
        wait = min(RETRY_BASE_WAIT * (2 ** (attempt - 1)), RETRY_MAX_WAIT)
        wait += random.uniform(-RETRY_JITTER, RETRY_JITTER)
        wait = max(wait, 5)
        print(f"  [Rate limit Groq] {model} — Tentative {attempt}/{MAX_RETRIES} — attente {wait:.0f}s...")
        time.sleep(wait)
        return call_groq(system_prompt, user_prompt, model, attempt + 1)

    except groq_errors.AuthenticationError:
        raise RuntimeError("GROQ_API_KEY invalide. Vérifiez votre fichier .env.")

    except groq_errors.NotFoundError:
        raise RuntimeError(
            f"Modèle '{model}' introuvable sur Groq. "
            f"Vérifiez le nom exact sur https://console.groq.com/docs/models"
        )

    except Exception as e:
        raise RuntimeError(f"Erreur Groq inattendue ({model}) : {e}")


# =========================
# JSON PARSER (commun)
# =========================

def parse_json_response(text):
    """Nettoie et parse la réponse JSON de Groq.
    Gère aussi les modèles 'reasoning' (ex: deepseek-r1) qui peuvent
    inclure des balises <think>...</think> avant le JSON final.

    IMPORTANT : on n'utilise PAS un regex gourmand (\\[.*\\] avec DOTALL) pour
    capturer le JSON, car si le modèle renvoie du texte/JSON supplémentaire
    APRÈS le tableau JSON principal (notes, doublon, explication...), le regex
    capture tout jusqu'au DERNIER "]" ou "}" du texte, ce qui casse json.loads
    avec une erreur "Extra data". À la place, on utilise json.JSONDecoder().raw_decode()
    qui parse uniquement le PREMIER objet/tableau JSON syntaxiquement complet,
    en ignorant silencieusement tout ce qui suit.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"```json|```", "", text).strip()

    # Cherche le premier caractère de départ JSON plausible ('[' ou '{')
    start_candidates = [i for i in (text.find("["), text.find("{")) if i != -1]
    if not start_candidates:
        raise ValueError(f"Aucun JSON valide dans la réponse :\n{text[:300]}")
    start = min(start_candidates)

    decoder = json.JSONDecoder()
    try:
        data, _end_index = decoder.raw_decode(text, idx=start)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"JSON invalide dans la réponse (à partir du caractère {start}) : {e}\n"
            f"Extrait : {text[start:start+300]}"
        )

    return data if isinstance(data, list) else [data]


# =========================
# BRANCHE 1 : PDF -> CHUNKS -> CHROMADB (RAG)
# =========================

def extract_and_chunk(pdf_path):
    """Découpe un PDF en chunks textuels avec fenêtre glissante."""
    doc = fitz.open(pdf_path)
    chunks = []
    chunk_id = 0

    for page_num, page in enumerate(doc):
        text = page.get_text()
        start = 0
        while start < len(text):
            chunk = text[start:start + CHUNK_SIZE]
            if len(chunk.strip()) > 50:
                chunks.append({
                    "id"  : f"chunk_{chunk_id}",
                    "text": chunk,
                    "page": page_num + 1
                })
                chunk_id += 1
            start += CHUNK_SIZE - CHUNK_OVERLAP

    doc.close()
    return chunks


def get_embedding():
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )


def build_vector_store(chunks, name):
    """Construit la base vectorielle ChromaDB — batch cohérent sans chevauchement."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    try:
        client.delete_collection(name)
    except Exception:
        pass

    collection = client.create_collection(
        name=name,
        embedding_function=get_embedding()
    )

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        collection.add(
            ids       =[c["id"]   for c in batch],
            documents =[c["text"] for c in batch],
            metadatas =[{"page": c["page"]} for c in batch]
        )

    return collection


def retrieve(collection, query):
    """Recherche sémantique — retourne les TOP_K chunks les plus proches."""
    res = collection.query(
        query_texts=[query],
        n_results=min(TOP_K, collection.count()),
        include=["documents"]
    )
    return res["documents"][0] if res["documents"] else []


def extract_with_rag(collection, model):
    """Orchestre les requêtes RAG multi-thèmes → Groq (modèle donné)."""
    sections = []

    for theme, query in RAG_QUERIES.items():
        chunks = retrieve(collection, query)
        if chunks:
            sections.append(f"### {theme.upper()} ###\n" + "\n".join(chunks[:3]))

    context = "\n\n".join(sections)

    if len(context) > MAX_CONTEXT:
        context = context[:MAX_CONTEXT]
        print(f"  [Warning] Contexte tronqué à {MAX_CONTEXT} car.")

    user_prompt = USER_PROMPT_TEMPLATE_RAG.format(
        context=context,
        fields=json.dumps(FLAT_FIELDS, indent=2)
    )

    raw = call_groq(SYSTEM_PROMPT_RAG, user_prompt, model)
    records = parse_json_response(raw)
    for r in records:
        r["_source"] = "rag"
    return records


# =========================
# BRANCHE 2 : PDF -> DOCLING (TABLEAUX) -> GROQ
# =========================

_docling_converter = None

def get_docling_converter():
    """Singleton — éviter de réinstancier le convertisseur Docling à chaque PDF."""
    global _docling_converter
    if _docling_converter is None:
        _docling_converter = DocumentConverter()
    return _docling_converter


def extract_tables_with_docling(pdf_path):
    """Convertit le PDF avec Docling et retourne la liste des tableaux en Markdown."""
    converter = get_docling_converter()
    result = converter.convert(pdf_path)
    tables = result.document.tables

    markdown_tables = []
    for table in tables:
        try:
            df = table.export_to_dataframe()
            markdown_tables.append(df.to_markdown(index=False))
        except Exception as e:
            print(f"  [Warning] Table ignorée (erreur export) : {e}")

    return markdown_tables


def extract_with_tables(pdf_path, model):
    """Orchestre l'extraction Docling -> Groq pour chaque tableau du PDF."""
    markdown_tables = extract_tables_with_docling(pdf_path)
    print(f"  → {len(markdown_tables)} tableau(x) trouvé(s) par Docling")

    all_records = []

    for i, table_md in enumerate(markdown_tables, 1):
        user_prompt = USER_PROMPT_TEMPLATE_TABLE.format(
            table_markdown=table_md,
            fields=json.dumps(FLAT_FIELDS, indent=2)
        )
        try:
            raw = call_groq(SYSTEM_PROMPT_TABLE, user_prompt, model)
            records = parse_json_response(raw)
            for r in records:
                r["_source"] = "table"
            all_records.extend(records)
            print(f"    Tableau {i}/{len(markdown_tables)} → {len(records)} formulation(s)")
        except Exception as e:
            print(f"    [ERREUR] Tableau {i}/{len(markdown_tables)} ignoré : {e}")

    return all_records


# =========================
# PROPERTY GROUPS
# =========================

PROPERTY_GROUPS = {
    "mechanical": {
        "tensile_strength_mpa",
        "young_modulus_mpa",
        "elongation_at_break_percent"
    },
    "functional": {
        "water_solubility_percent",
        "moisture_content_percent",
        "biodegradation_percent",
        "DPPH", "ABTS", "FRAP", "TPC", "TFC"
    },
    "barrier": {
        "water_vapor_permeability",
        "oxygen_permeability",
        "uv_transmittance_percent",
        "contact_angle_deg"
    },
    "physical": {
        "film_thickness_mm",
        "opacity",
        "uv_transmittance_percent"
    }
}


# =========================
# BASIC HELPERS
# =========================

def is_present(value):
    if value is None:
        return False
    if isinstance(value, str) and value.strip() == "":
        return False
    return True


def safe_float(val):
    if val is None:
        return None
    try:
        match = re.findall(r"-?\d+\.?\d*", str(val))
        return float(match[0]) if match else None
    except Exception:
        return None


def validate_moisture_context(record):
    """Ensures moisture_content_percent is film-based."""
    if record.get("moisture_content_percent") is None:
        return True

    ref = record.get("moisture_content_reference")

    if ref is None:
        return False

    if str(ref).lower() != "film":
        record["moisture_content_percent"] = None

    return True


def has_identity(record):
    return (
        is_present(record.get("feedstock")) or
        is_present(record.get("polymer_matrix"))
    )


def has_any_property(record):
    for group in PROPERTY_GROUPS.values():
        for field in group:
            if is_present(record.get(field)):
                return True
    return False


def has_any_composition(record):
    return (
        is_present(record.get("feedstock")) or
        is_present(record.get("polymer_matrix")) or
        is_present(record.get("biopolymer_percent"))
    )


def infer_missing_composition(record):
    if not is_present(record.get("feedstock")):
        title = str(record.get("article_title", "")).lower()
        if "seaweed" in title:
            record["feedstock"] = "seaweed"


def is_valid_formulation(record, rejected_records):
    """
    ML-grade validation:
    - flexible composition
    - at least one property
    """
    if not has_any_composition(record):
        reason = "Missing composition signal"
        rejected_records.append({"record": record, "reason": reason})
        return False, reason

    if not has_any_property(record):
        reason = "No measurable property"
        rejected_records.append({"record": record, "reason": reason})
        return False, reason

    return True, "OK"


def dataset_quality_score(record):
    score = 0

    if has_any_composition(record):
        score += 0.3

    mech = any(is_present(record.get(f)) for f in PROPERTY_GROUPS["mechanical"])
    if mech:
        score += 0.3

    func = any(is_present(record.get(f)) for f in PROPERTY_GROUPS["functional"])
    if func:
        score += 0.2

    non_null = sum(1 for v in record.values() if is_present(v))
    if non_null > 10:
        score += 0.2

    return min(score, 1.0)


# =========================
# CONFIDENCE SYSTEM
# =========================

def compute_field_confidence(value):
    if value is None:
        return 0.0

    if isinstance(value, str):
        if value.strip() == "":
            return 0.0
        uncertain_tokens = ["~", "approx", "about", "≈"]
        if any(tok in value.lower() for tok in uncertain_tokens):
            return 0.5

    return 0.9


def add_confidence(record):
    field_conf = {}
    total = 0
    count = 0

    for k, v in record.items():
        if k.startswith("_"):
            continue
        c = compute_field_confidence(v)
        field_conf[k] = c
        total += c
        count += 1

    record["field_confidence"] = field_conf
    record["extraction_confidence"] = total / count if count > 0 else 0.0

    return record


def is_high_quality(record, threshold=0.6):
    return record.get("extraction_confidence", 0) >= threshold


def process_record(record, accepted_records, rejected_records):
    validate_moisture_context(record)

    try:
        record["dataset_quality_score"] = dataset_quality_score(record)
    except Exception:
        record["dataset_quality_score"] = 0.0

    valid, reason = is_valid_formulation(record, rejected_records)
    infer_missing_composition(record)
    if not valid:
        return False, reason

    if not is_high_quality(record) or record["dataset_quality_score"] < 0.5:
        rejected_records.append({
            "record": record,
            "reason": "Low confidence / low dataset quality"
        })
        return False, "Low confidence"

    accepted_records.append(record)
    return True, "OK"


# =========================
# NORMALIZATION
# =========================

def normalize_record(record, article_id):
    """Normalise les types et ajoute l'article_id. Conserve _source pour la fusion."""
    normalized = {"article_id": article_id, "_source": record.get("_source", "unknown")}

    for field in FLAT_FIELDS:
        val = record.get(field, None)
        if val is not None and field not in STR_FIELDS:
            try:
                val = float(str(val).replace(",", "."))
                if val.is_integer():
                    val = int(val)
            except (ValueError, AttributeError):
                pass
        normalized[field] = val

    return normalized


# =========================================================================
# AGENT DE FUSION & VALIDATION
# =========================================================================
#
# Stratégie HYBRIDE :
#   1. Concaténation simple des records RAG + Docling (pas de fusion ligne à ligne).
#   2. Détection de doublons probables par règles Python : deux records sont
#      candidats "même formulation" si leur signature d'identité chimique
#      (feedstock, polymer_matrix, plasticizer_type, % normalisés) est identique.
#   3. Pour chaque paire candidate :
#        - Si aucune valeur numérique comparable ne diffère (ou les deltas sont
#          dans la tolérance) -> MERGE AUTOMATIQUE en Python : on garde la valeur
#          du TABLEAU (Docling) en priorité, et on complète avec les champs du
#          RAG si le tableau a des null (les deux sources se complètent).
#        - Si au moins une valeur numérique diffère significativement entre les
#          deux sources -> CONFLIT -> on appelle Groq pour arbitrer, en lui
#          donnant explicitement la consigne de prioriser le TABLEAU pour les
#          valeurs numériques précises, sauf si le contexte texte indique
#          clairement que le tableau contient une erreur/coquille.
#   4. Les records non dupliqués (présents dans une seule branche) passent tels
#      quels (mais on les garde, ce n'est PAS un conflit).
#
# =========================================================================

FUSION_SYSTEM_PROMPT = """
You are a data fusion and validation agent for scientific bioplastic formulation data.

You receive TWO JSON records that were extracted from the SAME scientific article by two
different extraction agents:
  - one record comes from the TABLE extractor (Docling) — generally MORE RELIABLE for
    precise numeric values, since tables report exact measured numbers.
  - one record comes from the TEXT extractor (RAG) — generally better for contextual
    information (composition, processing conditions) but can mis-read numbers embedded
    in running text.

Both records are believed to describe the SAME experimental formulation.

YOUR TASK:
Merge them into ONE single, consistent JSON record.

RULES:
1. For any field where the two records AGREE (same value, or only one has a value) →
   keep that value.
2. For any field where the two records DISAGREE (different non-null numeric or text
   values) → PRIORITIZE THE TABLE VALUE, unless the text value is clearly the correct
   one because of obvious context (e.g., the table value is implausible: negative
   thickness, tensile strength > 500 MPa, percentage > 100, etc.). In that case, use
   the plausible value and explain briefly why in "_fusion_notes".
3. Never invent new values. Only choose between the two given values (or null).
4. Return ONLY valid JSON — a single JSON object, no markdown, no explanation outside
   the object.
5. Include a key "_fusion_notes" (string, can be empty) describing any arbitration you
   performed (e.g., "tensile_strength_mpa: conflict 12.5 (table) vs 15.0 (text) -> kept
   table value").

Return JSON object ONLY.
"""

FUSION_USER_PROMPT_TEMPLATE = """
TABLE RECORD (Docling):
{table_record}

TEXT RECORD (RAG):
{rag_record}

CONFLICTING FIELDS DETECTED:
{conflicts}

Merge these two records into one, following the rules. Return JSON object ONLY.
"""


def build_identity_signature(record):
    """
    Construit une signature d'identité chimique pour un record, utilisée pour
    détecter si deux records (un RAG, un Docling) décrivent probablement la
    même formulation expérimentale.
    """
    parts = []
    for field in IDENTITY_FIELDS:
        val = record.get(field)
        if val is None:
            parts.append("∅")
            continue
        if isinstance(val, str):
            parts.append(val.strip().lower())
        elif isinstance(val, (int, float)):
            # arrondi grossier pour absorber les petites variations d'arrondi
            parts.append(f"{round(float(val), 1)}")
        else:
            parts.append(str(val))
    return tuple(parts)


def signature_is_informative(sig):
    """Une signature 100% vide (que des ∅) n'est pas exploitable pour matcher."""
    return any(p != "∅" for p in sig)


def numeric_values_conflict(val_a, val_b, tolerance=NUMERIC_TOLERANCE_PERCENT):
    """Retourne True si deux valeurs numériques diffèrent au-delà de la tolérance relative."""
    a = safe_float(val_a)
    b = safe_float(val_b)

    if a is None or b is None:
        return False  # on ne peut pas comparer -> pas de conflit détectable

    if a == 0 and b == 0:
        return False

    denom = max(abs(a), abs(b), 1e-9)
    rel_diff = abs(a - b) / denom
    return rel_diff > tolerance


def find_conflicts(record_table, record_rag):
    """Liste les champs numériques où les deux records ont des valeurs différentes."""
    conflicts = {}
    for field in COMPARABLE_NUMERIC_FIELDS:
        val_t = record_table.get(field)
        val_r = record_rag.get(field)
        if is_present(val_t) and is_present(val_r):
            if numeric_values_conflict(val_t, val_r):
                conflicts[field] = {"table": val_t, "rag": val_r}
    return conflicts


def merge_records_python(record_table, record_rag):
    """
    Fusion automatique (sans LLM) quand il n'y a pas de conflit numérique.
    Priorité au TABLEAU si les deux ont une valeur ; complète avec le RAG sinon.
    """
    merged = {}
    all_fields = set(record_table.keys()) | set(record_rag.keys())

    for field in all_fields:
        if field.startswith("_"):
            continue
        val_t = record_table.get(field)
        val_r = record_rag.get(field)

        if is_present(val_t):
            merged[field] = val_t          # priorité tableau
        elif is_present(val_r):
            merged[field] = val_r          # complète avec texte
        else:
            merged[field] = None

    merged["_source"] = "fusion_auto"
    merged["_fusion_notes"] = "Pas de conflit numérique — fusion automatique (priorité tableau)."
    return merged


def merge_records_llm(record_table, record_rag, model, conflicts):
    """Fusion arbitrée par Groq quand un conflit numérique est détecté."""
    user_prompt = FUSION_USER_PROMPT_TEMPLATE.format(
        table_record=json.dumps(record_table, indent=2, ensure_ascii=False),
        rag_record=json.dumps(record_rag, indent=2, ensure_ascii=False),
        conflicts=json.dumps(conflicts, indent=2, ensure_ascii=False)
    )

    try:
        raw = call_groq(FUSION_SYSTEM_PROMPT, user_prompt, model)
        merged_list = parse_json_response(raw)
        merged = merged_list[0] if merged_list else {}
        merged["_source"] = "fusion_llm"
        if "_fusion_notes" not in merged:
            merged["_fusion_notes"] = "Arbitrage LLM effectué (conflit numérique détecté)."
        return merged
    except Exception as e:
        print(f"    [Warning] Arbitrage LLM échoué ({e}) — fallback : priorité tableau.")
        merged = merge_records_python(record_table, record_rag)
        merged["_fusion_notes"] = f"Fallback Python après échec LLM ({e})."
        return merged


def fuse_and_deduplicate(rag_records, table_records, model):
    """
    Cœur de l'agent de Fusion & Validation.

    1. Regroupe les records RAG et Docling par signature d'identité chimique.
    2. Pour chaque groupe ayant au moins un record de chaque source -> tente la fusion
       (auto si pas de conflit, LLM si conflit).
    3. Les records non appariés (présents dans une seule source) sont conservés tels quels.

    Retourne la liste finale de records fusionnés/uniques.
    """
    # Index par signature
    table_by_sig = {}
    for r in table_records:
        sig = build_identity_signature(r)
        table_by_sig.setdefault(sig, []).append(r)

    rag_by_sig = {}
    for r in rag_records:
        sig = build_identity_signature(r)
        rag_by_sig.setdefault(sig, []).append(r)

    final_records = []
    matched_table_ids = set()
    matched_rag_ids = set()

    all_signatures = set(table_by_sig.keys()) | set(rag_by_sig.keys())

    for sig in all_signatures:
        table_group = table_by_sig.get(sig, [])
        rag_group = rag_by_sig.get(sig, [])

        if signature_is_informative(sig) and table_group and rag_group:
            # Appariement 1-à-1 dans l'ordre (cas le plus fréquent : une seule
            # formulation par signature de chaque côté). S'il y a plusieurs
            # records de chaque côté avec la même signature, on les apparie
            # dans l'ordre d'apparition.
            n = min(len(table_group), len(rag_group))
            for i in range(n):
                rt, rr = table_group[i], rag_group[i]
                conflicts = find_conflicts(rt, rr)
                if conflicts:
                    print(f"    [Conflit détecté] signature={sig[:2]}... champs={list(conflicts.keys())} -> arbitrage LLM")
                    merged = merge_records_llm(rt, rr, model, conflicts)
                else:
                    merged = merge_records_python(rt, rr)
                final_records.append(merged)
                matched_table_ids.add(id(rt))
                matched_rag_ids.add(id(rr))

            # Records restants (groupes de taille différente) -> non appariés
            for extra in table_group[n:]:
                if id(extra) not in matched_table_ids:
                    final_records.append(extra)
            for extra in rag_group[n:]:
                if id(extra) not in matched_rag_ids:
                    final_records.append(extra)
        else:
            # Pas de correspondance croisée -> garder tout ce qui n'a pas déjà été ajouté
            for r in table_group:
                if id(r) not in matched_table_ids:
                    final_records.append(r)
            for r in rag_group:
                if id(r) not in matched_rag_ids:
                    final_records.append(r)

    return final_records


# =========================
# PIPELINE COMPLET PAR PDF
# =========================

def process_pdf(pdf_path, article_id, model, collection_cache=None):
    """
    Pipeline complet pour un article PDF :
      PDF -> (RAG texte + Docling tableaux) -> Fusion & Validation -> records normalisés
    """
    print(f"\n[{article_id} | {model}] Traitement : {Path(pdf_path).name}")

    accepted_records = []
    rejected_records = []

    # --- Branche RAG (texte) ---
    if collection_cache is not None and article_id in collection_cache:
        collection = collection_cache[article_id]
        print(f"  → ChromaDB réutilisée : {collection.count()} vecteurs")
    else:
        chunks = extract_and_chunk(pdf_path)
        print(f"  → {len(chunks)} chunks extraits (texte)")
        collection = build_vector_store(chunks, article_id)
        print(f"  → ChromaDB : {collection.count()} vecteurs")
        if collection_cache is not None:
            collection_cache[article_id] = collection

    rag_records = extract_with_rag(collection, model)
    print(f"  → {len(rag_records)} formulation(s) extraite(s) par le RAG (texte)")

    # --- Branche Docling (tableaux) ---
    table_records = extract_with_tables(pdf_path, model)
    print(f"  → {len(table_records)} formulation(s) extraite(s) des tableaux (Docling)")

    # --- Agent de Fusion & Validation ---
    fused_records = fuse_and_deduplicate(rag_records, table_records, model)
    print(f"  → {len(fused_records)} formulation(s) après fusion/déduplication")

    # --- Validation finale + scoring + confidence (logique agent1.py) ---
    valid_records = []
    for i, r in enumerate(fused_records):
        r = add_confidence(r)
        ok, reason = process_record(r, accepted_records, rejected_records)

        if ok:
            valid_records.append(normalize_record(r, article_id))
        else:
            print(f"  [Rejeté] Formulation #{i+1} — {reason}")

    print(f"  → {len(valid_records)} formulation(s) valide(s) conservée(s)")
    return valid_records, rejected_records


# =========================
# SAVE
# =========================

def model_suffix(model):
    return re.sub(r"[^a-zA-Z0-9_-]", "_", model)


def incremental_path(model):
    os.makedirs(INCREMENTAL_DIR, exist_ok=True)
    return os.path.join(INCREMENTAL_DIR, f"progress_{model_suffix(model)}.jsonl")


def append_incremental(model, article_id, pdf_name, records, status="ok", error=None):
    entry = {
        "article_id": article_id,
        "pdf_name": pdf_name,
        "status": status,
        "error": error,
        "records": records,
    }
    path = incremental_path(model)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_incremental(model):
    path = incremental_path(model)
    processed_pdf_names = set()
    all_records = []

    if not os.path.exists(path):
        return processed_pdf_names, all_records

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            pdf_name = entry.get("pdf_name")
            if pdf_name:
                processed_pdf_names.add(pdf_name)
            all_records.extend(entry.get("records", []))

    return processed_pdf_names, all_records


def reset_incremental(model):
    path = incremental_path(model)
    if os.path.exists(path):
        os.remove(path)


def save_csv(records, model):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"dataset_bioplastic_fusion_{model_suffix(model)}.csv")
    fieldnames = ["article_id", "_source"] + FLAT_FIELDS
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"\nCSV sauvegardé : {path}  ({len(records)} lignes)")
    return path


def save_json(records, model):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"fusion_extractions_{model_suffix(model)}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"JSON sauvegardé : {path}")
    return path


def save_rejected(records, model):
    if not records:
        return None
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"rejected_fusion_{model_suffix(model)}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"Rejetés sauvegardés : {path}")
    return path


# =========================
# RUN
# =========================

def run_single_model(model, resume=True):
    pdfs = list(Path(PDF_FOLDER).glob("*.pdf"))

    if not pdfs:
        print(f"Aucun PDF trouvé dans '{PDF_FOLDER}'.")
        return []

    if not resume:
        reset_incremental(model)

    processed_pdf_names, all_records = load_incremental(model)
    all_rejected = []
    collection_cache = {}

    print(f"\n{'='*60}")
    print(f"=== {len(pdfs)} PDF(s) | Modèle : {model} ===")
    if processed_pdf_names:
        print(f"=== Reprise : {len(processed_pdf_names)} PDF(s) déjà traité(s), {len(all_records)} formulation(s) récupérée(s) ===")
    print(f"{'='*60}")

    for i, pdf in enumerate(pdfs):
        article_id = f"A{i+1:03d}"

        if pdf.name in processed_pdf_names:
            print(f"\n[{article_id} | {model}] Ignoré (déjà traité) : {pdf.name}")
            continue

        try:
            recs, rejected = process_pdf(str(pdf), article_id, model, collection_cache)
            all_records.extend(recs)
            all_rejected.extend(rejected)
            append_incremental(model, article_id, pdf.name, recs, status="ok")
        except Exception as e:
            print(f"  [ERREUR] {pdf.name} ({model}) : {e}")
            append_incremental(model, article_id, pdf.name, [], status="error", error=str(e))

        if i < len(pdfs) - 1:
            time.sleep(PAUSE_BETWEEN)

    if all_records:
        save_csv(all_records, model)
        save_json(all_records, model)
        save_rejected(all_rejected, model)
        print(f"\n=== Terminé ({model}) : {len(all_records)} formulation(s) au total ===")
    else:
        print(f"\n=== Aucune formulation valide extraite ({model}). ===")

    return all_records


def export_progress(model):
    """Régénère CSV/JSON depuis la progression sauvegardée, sans relancer l'extraction."""
    path = incremental_path(model)

    if not os.path.exists(path):
        print(f"Aucune progression trouvée pour le modèle '{model}' ({path} inexistant).")
        return

    total_lines = 0
    error_lines = 0
    all_records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            total_lines += 1
            if entry.get("status") == "error":
                error_lines += 1
            all_records.extend(entry.get("records", []))

    print(f"\n=== Export progression — Modèle : {model} ===")
    print(f"  → {total_lines} PDF(s) enregistré(s) ({total_lines - error_lines} OK, {error_lines} en erreur)")
    print(f"  → {len(all_records)} formulation(s) valide(s) récupérée(s)")

    if not all_records:
        print("  → Aucune formulation valide à exporter.")
        return

    save_csv(all_records, model)
    save_json(all_records, model)
    print(f"=== Export terminé pour '{model}' ===\n")


# =========================
# MAIN
# =========================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Agent Fusion - Extraction double (RAG texte + Docling tableaux) -> Fusion -> CSV/JSON"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help=f"Nom exact du modèle Groq. Raccourcis : {list(AVAILABLE_MODELS.keys())}"
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="Ignore toute progression sauvegardée et repart de zéro."
    )
    parser.add_argument(
        "--export-progress", action="store_true",
        help="N'extrait rien : génère le CSV/JSON depuis la progression déjà sauvegardée."
    )
    args = parser.parse_args()

    os.makedirs(PDF_FOLDER, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHROMA_DIR, exist_ok=True)

    model = args.model or DEFAULT_MODEL
    model = AVAILABLE_MODELS.get(model, model)

    if args.export_progress:
        export_progress(model)
    else:
        run_single_model(model, resume=not args.fresh)