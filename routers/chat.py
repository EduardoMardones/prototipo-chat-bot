from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional
from services.filter_ia import clasificar_consulta
from services.rag_ia import generar_respuesta_rag  # <-- Nueva importación

router = APIRouter()

class ChatRequest(BaseModel):
    message: str
    session_id: str

class ContactoExperto(BaseModel):
    nombre: str
    email: str
    disponibilidad: str

class ChatResponse(BaseModel):
    respuesta: str
    categoria: str
    fuentes: list[str]
    derivar: bool
    contacto_experto: Optional[ContactoExperto] = None

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    print(f"[{request.session_id}] Mensaje entrante: {request.message}")

    # ── IA 1: Clasificación inicial de intenciones ──
    clasificacion = await clasificar_consulta(request.message)
    categoria = clasificacion["categoria"]

    print(f"[{request.session_id}] Categoría asignada: {categoria}")

    # ── Flujo A: No requiere revisar normativas (IRRELEVANTE / VAGA) ──
    if categoria in ("IRRELEVANTE", "VAGA"):
        return ChatResponse(
            respuesta=clasificacion["respuesta_directa"],
            categoria=categoria,
            fuentes=[],
            derivar=False,
        )

    # ── Flujo B: Consulta RELEVANTE tributaria -> RAG + IA 2 ──
    resultado_ia2 = await generar_respuesta_rag(request.message)
    
    # Asignar un experto por defecto si el modelo decide derivar la consulta
    contacto = None
    if resultado_ia2["derivar"]:
        contacto = ContactoExperto(
            nombre="Sebastián Morales",
            email="smorales@taxia.cl",
            disponibilidad="Lunes a viernes, 09:00 a 18:00"
        )

    return ChatResponse(
        respuesta=resultado_ia2["respuesta"],
        categoria="RELEVANTE",
        fuentes=resultado_ia2["fuentes"],
        derivar=resultado_ia2["derivar"],
        contacto_experto=contacto
    )
