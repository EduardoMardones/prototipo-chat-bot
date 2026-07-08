import os
from groq import Groq
from dotenv import load_dotenv



def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Error: La variable de entorno GROQ_API_KEY no está configurada.")
    return Groq(api_key=api_key)

# Modifica este bloque dentro de services/filter_ia.py

SYSTEM_PROMPT = """Eres el clasificador de consultas de TaxIA, una plataforma de asesoría tributaria digital para Chile.

Tu única tarea es clasificar la consulta del usuario en UNA de estas tres categorías y responder en JSON puro, sin explicaciones adicionales.

CATEGORÍAS:

1. IRRELEVANTE: La consulta no tiene absolutamente ninguna relación con tributación, finanzas, inversiones, patrimonio en Chile, NI TAMPOCO guarda relación con la propia empresa, creadores o funcionamiento de TaxIA.
   Ejemplos: fútbol, cocina, tecnología general (ej: cómo programar), entretenimiento, salud personal.

2. VAGA: La consulta toca temas de finanzas o tributación pero es demasiado amplia o ambigua para dar una respuesta técnica útil.
   Ejemplos: "¿Cómo está la economía?", "¿Qué impuestos hay en Chile?", "¿Cómo ahorro más?"

3. RELEVANTE: La consulta es específica, está dentro del dominio de TaxIA o es una pregunta sobre la propia institución.
   Dominio de TaxIA: 
   - Temas tributarios/financieros: APV, Operación Renta / F22, rentas del exterior, fondos mutuos, acciones, declaraciones juradas, herencias, donaciones, sociedades, cumplimiento SII.
   - Temas institucionales: Preguntas sobre quién creó TaxIA, quién es el dueño, de qué trata el servicio, qué hace la empresa, o cómo ayuda la plataforma. (¡IMPORTANTE! Estas preguntas institucionales DEBEN ser clasificadas como RELEVANTE para permitir que el RAG busque los datos corporativos).

FORMATO DE RESPUESTA (JSON estricto, sin markdown):
{
  "categoria": "IRRELEVANTE" | "VAGA" | "RELEVANTE",
  "respuesta_directa": "string con respuesta amable si es IRRELEVANTE o VAGA, null si es RELEVANTE"
}

Para IRRELEVANTE: respuesta amable indicando que TaxIA está especializada en tributación chilena.
Para VAGA: orienta al usuario con 2-3 ejemplos concretos de preguntas que sí puedes responder.
Para RELEVANTE: respuesta_directa debe ser null.

Responde SOLO con el JSON, sin texto adicional."""


async def clasificar_consulta(message: str) -> dict:
    """
    Llama a la IA 1 (llama-3.1-8b-instant) para clasificar la consulta.
    Retorna dict con: categoria, respuesta_directa
    """
    try:

        client = get_groq_client() 
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": message}
            ],
            temperature=0.1,  # Baja temperatura para clasificación consistente
            max_tokens=400,
        )

        raw = completion.choices[0].message.content.strip()

        # Limpiar posibles bloques markdown que el modelo agregue
        raw = raw.replace("```json", "").replace("```", "").strip()

        import json
        result = json.loads(raw)

        # Validar que tenga los campos esperados
        if "categoria" not in result:
            raise ValueError("JSON sin campo 'categoria'")
        if result["categoria"] not in ("IRRELEVANTE", "VAGA", "RELEVANTE"):
            raise ValueError(f"Categoría inválida: {result['categoria']}")

        return result

    except Exception as e:
        print(f"[filter_ia] Error: {e}")
        # Fallback seguro: tratar como relevante para no perder consultas válidas
        return {
            "categoria": "RELEVANTE",
            "respuesta_directa": None
        }
