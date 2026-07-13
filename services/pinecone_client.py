import os
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME")
index = pc.Index(index_name)

# Usamos el mismo modelo con el que indexamos
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def buscar_contexto_relevante(query: str, top_k: int = 3) -> list:
    """
    Transforma la consulta del usuario a vector y busca los fragmentos
    más similares en Pinecone devolviendo el texto y su fuente.
    """
    try:
        query_vector = model.encode(query).tolist()
        
        resultado = index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True
        )
        
        contextos = []
        for match in resultado.get("matches", []):
            if "metadata" in match:
                contextos.append({
                    "texto": match["metadata"].get("text", ""),
                    "fuente": match["metadata"].get("source", "Documento"),
                    "tipo":    match.metadata.get("tipo", "publico"), 
                    "citable": match.metadata.get("citable", True),
                })
        return contextos
    except Exception as e:
        print(f"❌ [pinecone_client] Error al buscar: {e}")
        return []
