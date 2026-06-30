

import os
import json
from groq import Groq
from docling.document_converter import DocumentConverter

# ==========================================================
# CONFIGURATION
# ==========================================================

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

MODEL = "llama-3.3-70b-versatile"
PDF_PATH = r"C:\Users\gammo\Desktop\table\pdfs\polymers-15-02884.pdf" 


client = Groq(api_key=GROQ_API_KEY)

# ==========================================================
# SYSTEM PROMPT
# ==========================================================

SYSTEM_PROMPT = """
You are an expert in scientific table extraction.

Your task is to extract ONLY experimental formulations from scientific tables.

Rules:

- Return ONLY valid JSON.
- No markdown.
- No explanation.
- One JSON object per experimental row.
- Missing values must be null.
- Never invent values.

Extract:

- formulation_id
- feedstock
- polymer_matrix
- plasticizer_type
- additives
- tensile_strength_mpa
- young_modulus_mpa
- elongation_at_break_percent
- water_vapor_permeability
- oxygen_permeability
- water_solubility_percent
- film_thickness_mm
"""

# ==========================================================
# CALL GROQ
# ==========================================================

def call_groq(table_markdown):

    prompt = f"""
Extract all formulations from this scientific table.

TABLE

{table_markdown}

Return ONLY JSON.
"""

    response = client.chat.completions.create(

        model=MODEL,

        temperature=0,

        messages=[

            {
                "role":"system",
                "content":SYSTEM_PROMPT
            },

            {
                "role":"user",
                "content":prompt
            }

        ]

    )

    return response.choices[0].message.content

# ==========================================================
# PARSE JSON
# ==========================================================

def parse_json(text):

    text = text.strip()

    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]

    elif "```" in text:
        text = text.split("```")[1].split("```")[0]

    return json.loads(text)

# ==========================================================
# MAIN
# ==========================================================

converter = DocumentConverter()

print("Reading PDF...")

result = converter.convert(PDF_PATH)

tables = result.document.tables

print(f"{len(tables)} table(s) found.\n")

for i, table in enumerate(tables,1):

    print("="*80)

    print(f"TABLE {i}")

    print("="*80)

    df = table.export_to_dataframe()

    markdown = df.to_markdown(index=False)

    print(markdown)

    print("\nSending to Groq...\n")

    response = call_groq(markdown)

    try:

        data = parse_json(response)

        print(json.dumps(data,indent=4,ensure_ascii=False))

    except:

        print(response)

    print("\n\n")