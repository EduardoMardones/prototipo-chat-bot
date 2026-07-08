import os
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

load_dotenv()

# 1. Inicializar Pinecone y Modelo
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME")
index = pc.Index(index_name)

# Modelo de embeddings (384 dimensiones)
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def procesar_y_subir_pdf(pdf_path: str, doc_name: str, chunk_size: int = 600, chunk_overlap: int = 100):
    if not os.path.exists(pdf_path):
        print(f"❌ Error: No se encontró el archivo en {pdf_path}")
        return

    print(f"📖 Leyendo {pdf_path}...")
    reader = PdfReader(pdf_path)
    texto_completo = ""
    
    # Extraer texto por páginas anotando la procedencia si se quiere detallar más
    for page_num, page in enumerate(reader.pages):
        texto_completo += page.extract_text() + "\n"

    # Chunking con solapamiento básico por caracteres/palabras aproximadas
    # (Para el prototipo, una aproximación por palabras es limpia y efectiva)
    palabras = texto_completo.split()
    chunks = []
    
    i = 0
    while i < len(palabras):
        chunk_palabras = palabras[i : i + chunk_size]
        chunks.append(" ".join(chunk_palabras))
        i += (chunk_size - chunk_overlap)

    print(f"🧩 Se generaron {len(chunks)} fragmentos. Indexando en Pinecone...")

    # 2. Subir vectores en lotes (Upsert)
    for idx, chunk in enumerate(chunks):
        if len(chunk.strip()) < 50: 
            continue  # Ignorar fragmentos casi vacíos
        
        # Generar embedding numérico
        embedding = model.encode(chunk).tolist()
        vector_id = f"{doc_name}_{idx}"
        
        # Metadatos requeridos por la IA 2 más adelante
        metadata = {
            "text": chunk,
            "source": doc_name
        }
        
        index.upsert(vectors=[(vector_id, embedding, metadata)])
        
    print(f"✅ ¡Documento '{doc_name}' indexado con éxito en Pinecone!")


if __name__ == "__main__":
    import glob

    carpeta_docs = "docs"
    # Busca todos los archivos que terminen en .pdf dentro de la carpeta docs
    archivos_pdf = glob.glob(os.path.join(carpeta_docs, "*.pdf"))

    if not archivos_pdf:
        print(f"📁 No se encontraron archivos PDF en la carpeta '{carpeta_docs}'")
    else:
        for ruta_completa in archivos_pdf:
            # Extrae el nombre del archivo sin la extensión .pdf
            nombre_base = os.path.basename(ruta_completa)
            nombre_doc = os.path.splitext(nombre_base)[0]
            
            print(f"\n--- Procesando archivo: {nombre_base} ---")
            procesar_y_subir_pdf(ruta_completa, nombre_doc)
