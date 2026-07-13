import os
import glob
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME")
index = pc.Index(index_name)

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def procesar_y_subir_pdf(pdf_path: str, doc_name: str, tipo: str, chunk_size: int = 600, chunk_overlap: int = 100):
    if not os.path.exists(pdf_path):
        print(f"❌ Error: No se encontró el archivo en {pdf_path}")
        return

    print(f"📖 Leyendo {pdf_path} [{tipo.upper()}]...")
    reader = PdfReader(pdf_path)
    texto_completo = ""
    for page in reader.pages:
        texto_completo += page.extract_text() + "\n"

    palabras = texto_completo.split()
    chunks = []
    i = 0
    while i < len(palabras):
        chunks.append(" ".join(palabras[i : i + chunk_size]))
        i += (chunk_size - chunk_overlap)

    print(f"🧩 Se generaron {len(chunks)} fragmentos. Indexando...")

    for idx, chunk in enumerate(chunks):
        if len(chunk.strip()) < 50:
            continue

        embedding = model.encode(chunk).tolist()
        vector_id = f"{doc_name}_{idx}"

        # ← AQUÍ está la clave: metadata con tipo y citable
        metadata = {
            "text": chunk,
            "source": doc_name,
            "tipo": tipo,                        # "publico" o "privado"
            "citable": tipo == "publico",        # True solo si es público
        }

        index.upsert(vectors=[(vector_id, embedding, metadata)])

    print(f"✅ '{doc_name}' indexado como [{tipo}]")


if __name__ == "__main__":
    carpetas = {
        "docs/publicos": "publico",
        "docs/privados": "privado",
    }

    for carpeta, tipo in carpetas.items():
        archivos = glob.glob(os.path.join(carpeta, "*.pdf"))
        if not archivos:
            print(f"📁 Sin PDFs en '{carpeta}' — se omite")
            continue
        for ruta in archivos:
            nombre_doc = os.path.splitext(os.path.basename(ruta))[0]
            print(f"\n--- Procesando: {nombre_doc} ---")
            procesar_y_subir_pdf(ruta, nombre_doc, tipo)
