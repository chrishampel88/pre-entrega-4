"""Búsqueda híbrida: BM25 local + similitud vectorial de Pinecone."""

import os

from dotenv import load_dotenv
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from ingesta import MODELO_EMBEDDINGS, cargar_documentos


class RAGSystem:
    """Recupera hasta cinco fragmentos combinando palabras y significado."""

    def __init__(self) -> None:
        load_dotenv()
        if not os.getenv("PINECONE_API_KEY") or not os.getenv("OPENAI_API_KEY"):
            raise ValueError("Configurá PINECONE_API_KEY y OPENAI_API_KEY en .env")

        nombre = os.getenv("INDEX_NAME", "pre-entrega-4")
        namespace = os.getenv("NAMESPACE", "curso-rag")
        embeddings = OpenAIEmbeddings(model=MODELO_EMBEDDINGS)
        vectorstore = PineconeVectorStore.from_existing_index(
            index_name=nombre,
            embedding=embeddings,
            namespace=namespace,
        )
        vectorial = vectorstore.as_retriever(search_kwargs={"k": 5})

        # BM25 se construye a partir de los mismos documentos JSON que ingestamos.
        documentos = cargar_documentos()
        bm25 = BM25Retriever.from_documents(documentos)
        bm25.k = 5

        self.recuperador = EnsembleRetriever(
            retrievers=[vectorial, bm25],
            weights=[0.5, 0.5],
            id_key="chunk_id",  # Evita duplicar el mismo fragmento al fusionar.
        )

    def buscar(self, pregunta: str, k: int = 5) -> list[Document]:
        """Devuelve los primeros k documentos del ranking combinado."""
        return self.recuperador.invoke(pregunta)[:k]


def main() -> None:
    import sys

    pregunta = " ".join(sys.argv[1:]) or "¿Cuántos días de vacaciones establece la política?"
    rag = RAGSystem()
    for numero, documento in enumerate(rag.buscar(pregunta), start=1):
        print(f"{numero}. {documento.metadata['documento_id']} ({documento.metadata['categoria']})")
        print(f"   {documento.page_content[:170]}...\n")


if __name__ == "__main__":
    main()
