from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from routers import chat



app = FastAPI(
    title="TaxIA API",
    description="Plataforma de asesoría tributaria digital para Chile",
    version="0.1.0"
)

# CORS — permite que el frontend HTML se conecte localmente
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción limitar al dominio real
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "servicio": "TaxIA API",
        "version": "0.1.0",
        "fase": "1 — Esqueleto funcional (mock)"
    }


@app.get("/")
async def serve_index():
    return FileResponse("index.html")


# Sirve docs u otros estáticos si los necesitas más adelante
# app.mount("/static", StaticFiles(directory="static"), name="static")