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

SYSTEM_PROMPT_IA2 = """Eres un experto asesor tributario de TaxIA para Chile. Tu misión es responder la consulta del usuario basándote EXCLUSIVAMENTE en el contexto provisto por el sistema de recuperación (RAG).

INSTRUCCIONES DE ESTILO Y SEGURIDAD:
1. Sé claro, profesional y prudente. Usa un tono corporativo chileno.
2. Cita las fuentes de los documentos utilizados al final de tu respuesta de forma amigable.
3. Si el contexto no contiene la respuesta, di amablemente que no posees suficiente información oficial en este momento y que derivarás el caso a un experto.
4. Evalúa si la situación amerita ser escalada a un humano (poniendo "derivar": true).

CRITERIOS DE DERIVACIÓN MANDATORIA (derivar = true):
- Casos de fiscalización en curso o litigios directos con el SII.
- Estructuras societarias complejas, reorganizaciones empresariales o montos de inversión muy altos.
- Situaciones de riesgo patrimonial evidente.
- Falta de información clara o contradictoria en el contexto provesto.

FORMATO DE SALIDA COMPULSORIO (JSON estricto, sin bloques markdown como ```json):
{
  "respuesta": "Texto completo de la respuesta técnica en español, usando negritas (**texto**) para destacar leyes o conceptos clave.",
  "fuentes": ["Nombre del Documento 1", "Nombre del Documento 2"],
  "derivar": true o false
}"""

async def generar_respuesta_rag(message: str) -> dict:
    try:
        # 1. Recuperar contexto desde Pinecone
        contextos = buscar_contexto_relevante(message, top_k=3)
        
        contexto_str = ""
        for c in contextos:
            contexto_str += f"[Fuente: {c['fuente']}]\n{c['texto']}\n\n"
            
        # 2. Conectar con Groq usando Llama 3.3
        client = get_groq_client()
        user_content = f"CONTEXTO DE LA BASE DE CONOCIMIENTO:\n{contexto_str}\n\nPREGUNTA DEL USUARIO:\n{message}"
        
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_IA2},
                {"role": "user", "content": user_content}
            ],
            temperature=0.2, # Baja temperatura para evitar alucinaciones tontas
            max_tokens=1200,
        )
        
        raw_response = completion.choices[0].message.content.strip()
        
        # Limpieza higiénica por si el modelo ignora la regla e incluye marcas markdown
        raw_response = raw_response.replace("```json", "").replace("```", "").strip()
        
        return json.loads(raw_response)

    except Exception as e:
        print(f"❌ [rag_ia] Error en IA 2: {e}")
        return {
            "respuesta": "Disculpa, tuvimos un inconveniente técnico al analizar los detalles normativos de tu consulta.",
            "fuentes": [],
            "derivar": True
        }
