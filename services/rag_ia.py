import os
import json
from groq import Groq
from dotenv import load_dotenv
from services.pinecone_client import buscar_contexto_relevante

load_dotenv()

def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Error: GROQ_API_KEY no configurada.")
    return Groq(api_key=api_key)

SYSTEM_PROMPT_IA2 = """Eres un experto asesor tributario de TaxIA para Chile. Tu misión es responder basándote en el contexto provisto.

INSTRUCCIONES DE CITACIÓN:
- Las fuentes públicas están numeradas [1], [2], etc. Al hacer una afirmación basada en ellas, agrega el número al final: "El APV permite descontar hasta 600 UF [1]."
- El contexto interno de apoyo te ayuda a razonar, pero NUNCA lo menciones ni lo cites.
- Solo usa números de fuentes que realmente existan en el contexto.

INSTRUCCIONES GENERALES:
1. Tono profesional, corporativo chileno.
2. Si el contexto no contiene la respuesta, deriva al experto.
3. Evalúa si la situación amerita derivación humana.

CRITERIOS DE DERIVACIÓN (derivar = true):
- Fiscalización en curso o litigios con el SII.
- Estructuras societarias complejas o montos muy altos.
- Riesgo patrimonial evidente.
- Contexto insuficiente o contradictorio.

FORMATO DE SALIDA (JSON estricto, sin bloques markdown):
{
  "respuesta": "Texto con citas numéricas [1][2] donde corresponda.",
  "fuentes": ["Nombre Documento 1", "Nombre Documento 2"],
  "derivar": true or false
}"""

async def generar_respuesta_rag(message: str) -> dict:
    try:
        # 1. Recuperar contexto desde Pinecone (top_k aumentado a 5)
        contextos = buscar_contexto_relevante(message, top_k=5)

        # 2. Separar públicos (citables) de privados
        publicos  = [c for c in contextos if c.get("citable", True)]
        privados  = [c for c in contextos if not c.get("citable", True)]

        # Numerar solo los públicos → serán las citas [1], [2], etc.
        contexto_publico_str = ""
        referencias = []
        for i, c in enumerate(publicos, start=1):
            contexto_publico_str += f"[{i}] {c['fuente']}\n{c['texto']}\n\n"
            referencias.append({"numero": i, "fuente": c["fuente"]})

        # Privados van como contexto sin número ni nombre
        contexto_privado_str = ""
        for c in privados:
            contexto_privado_str += f"{c['texto']}\n\n"

        # 3. Conectar con Groq
        client = get_groq_client()

        user_content = f"""FUENTES PÚBLICAS CITABLES:
{contexto_publico_str if contexto_publico_str else "(ninguna recuperada)"}

CONTEXTO INTERNO DE APOYO (no citar, no mencionar su origen):
{contexto_privado_str if contexto_privado_str else "(ninguno)"}

PREGUNTA DEL USUARIO:
{message}"""

        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_IA2},
                {"role": "user",   "content": user_content}
            ],
            temperature=0.2,
            max_tokens=1200,
        )

        raw_response = completion.choices[0].message.content.strip()
        
        # Limpieza de posibles bloques markdown
        raw_response = raw_response.replace("```json", "").replace("```", "").strip()

        resultado = json.loads(raw_response)

        # Solo devolver como fuentes los documentos públicos que el modelo usó
        resultado["fuentes"] = [r["fuente"] for r in referencias]
        resultado["referencias"] = referencias  # Para el frontend clickeable

        return resultado

    except Exception as e:
        print(f"❌ [rag_ia] Error en IA 2: {e}")
        return {
            "respuesta": "Disculpa, tuvimos un inconveniente técnico al analizar los detalles normativos de tu consulta.",
            "fuentes": [],
            "derivar": True
        }
