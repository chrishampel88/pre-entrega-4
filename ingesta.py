"""Lee documentos JSON y guarda sus fragmentos en Pinecone Serverless."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

CARPETA_DATOS = Path(__file__).parent / "data"
MODELO_EMBEDDINGS = "text-embedding-3-small"
DIMENSION = 1536


def cargar_documentos() -> list[Document]:
    """Carga el JSON de ejemplo y lo divide en fragmentos con metadatos."""
    archivo = CARPETA_DATOS / "documentos.json"
    registros = json.loads(archivo.read_text(encoding="utf-8"))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2600,
        chunk_overlap=200,
    )
    documentos: list[Document] = []
    for registro in registros:
        doc_id = registro["id"]
        original = Document(
            page_content=registro["text"],
            metadata={
                "documento_id": doc_id,
                "source": archivo.name,
                "pagina": 1,  # En este dataset cada registro es un documento breve
                "categoria": registro["category"],
                "author": registro["author"],
            },
        )
        for numero, fragmento in enumerate(splitter.split_documents([original]), 1):
            fragmento.metadata["chunk_id"] = f"{doc_id}-{numero}"
            documentos.append(fragmento)
    if not documentos:
        raise ValueError("No se encontraron documentos en data/documentos.json")
    return documentos


def crear_indice_si_hace_falta(api_key: str, nombre: str) -> None:
    """Crea el índice vectorial con la dimensión de text-embedding-3-small."""
    pc = Pinecone(api_key=api_key)
    if nombre not in pc.list_indexes().names():
        print(f"Creando índice {nombre}...")
        pc.create_index(
            name=nombre,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    else:
        print(f"El índice {nombre} ya existe.")
        descripcion = pc.describe_index(nombre)
        if descripcion.dimension != DIMENSION:
            raise ValueError(
                f"Dimensión incorrecta: {descripcion.dimension} (se requieren {DIMENSION})."
            )


def main() -> None:
    load_dotenv()
    pinecone_key = os.getenv("PINECONE_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    nombre = os.getenv("INDEX_NAME", "pre-entrega-4")
    namespace = os.getenv("NAMESPACE", "curso-rag")
    if not pinecone_key or not openai_key:
        raise ValueError("Faltan PINECONE_API_KEY u OPENAI_API_KEY en .env")

    crear_indice_si_hace_falta(pinecone_key, nombre)
    documentos = cargar_documentos()
    embeddings = OpenAIEmbeddings(model=MODELO_EMBEDDINGS, api_key=openai_key)
    store = PineconeVectorStore.from_existing_index(
        index_name=nombre, embedding=embeddings, namespace=namespace
    )
    # IDs estables: ejecutar dos veces actualiza los mismos registros (upsert).
    ids = [doc.metadata["chunk_id"] for doc in documentos]
    store.add_documents(documents=documentos, ids=ids)
    print(f"Ingesta finalizada: {len(documentos)} fragmentos en {nombre}/{namespace}.")


if __name__ == "__main__":
    main()
