"""Evalúa el recuperador con cinco consultas sobre quince documentos (Golden Set)."""

import json
from pathlib import Path

from rag import RAGSystem

ARCHIVO_PRUEBAS = Path(__file__).parent / "golden_set.json"


def main() -> None:
    pruebas = json.loads(ARCHIVO_PRUEBAS.read_text(encoding="utf-8"))
    rag = RAGSystem()
    precision_total = 0.0
    recall_total = 0.0

    for prueba in pruebas:
        pregunta = prueba["pregunta"]
        # Todas las respuestas correctas se etiquetaron por documento de origen.
        relevantes = set(prueba["documentos_relevantes"])
        resultados = rag.buscar(pregunta, k=5)
        recuperados = [doc.metadata.get("documento_id", "") for doc in resultados]

        # Precision@5: número de resultados relevantes dividido por 5.
        aciertos = sum(doc_id in relevantes for doc_id in recuperados)
        precision = aciertos / 5
        # Recall@5 a nivel documento: documentos relevantes distintos recuperados.
        recall = len(set(recuperados) & relevantes) / len(relevantes)
        precision_total += precision
        recall_total += recall
        print(f"Pregunta: {pregunta}")
        print(f"Esperado: {sorted(relevantes)}")
        print(f"Recuperado: {recuperados}")
        print(f"Precision@5: {precision:.2f} | Recall@5: {recall:.2f}\n")

    total = len(pruebas)
    print("--- RESUMEN ---")
    print(f"Preguntas evaluadas: {total}")
    print(f"Precision@5 promedio: {precision_total / total:.2f}")
    print(f"Recall@5 promedio: {recall_total / total:.2f}")


if __name__ == "__main__":
    main()
