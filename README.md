# Pre-entrega 4 — Sistema RAG con Pinecone

Proyecto educativo: guarda quince documentos breves de ejemplo en **Pinecone Serverless**, combina recuperación **vectorial + BM25** y evalúa la búsqueda con **Precision@5** y **Recall@5**.

No es un chatbot: la consigna evalúa el módulo de recuperación, no la generación de una respuesta con un LLM.

## Archivos

- `data/documentos.json`: los 5 documentos del ejemplo del profesor y 10 documentos adicionales sencillos (legal, recursos humanos y finanzas).
- `ingesta.py`: carga, fragmenta, crea el índice si falta y sube los vectores.
- `rag.py`: clase `RAGSystem` con `PineconeVectorStore`, `BM25Retriever` y `EnsembleRetriever`.
- `evaluate.py`: corre cinco preguntas y calcula las métricas.
- `golden_set.json`: preguntas y documentos relevantes conocidos.

## Requisitos

Python 3.12 o superior, cuenta de Pinecone y créditos de OpenAI API. El modelo `text-embedding-3-small` genera vectores de 1536 dimensiones con su configuración predeterminada.

## Instalación en Windows / Git Bash

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

Copiar `.env.example` a `.env` y reemplazar las claves:

```dotenv
PINECONE_API_KEY=clave_privada_de_pinecone
OPENAI_API_KEY=clave_privada_de_openai
INDEX_NAME=pre-entrega-4
NAMESPACE=curso-rag
```

**Nunca subir `.env` a GitHub.**

## 1. Crear y poblar el índice

```bash
python ingesta.py
```

El script verifica si existe `INDEX_NAME`. Si no, lo crea en AWS `us-east-1`, con métrica `cosine` y 1536 dimensiones. Genera embeddings de los textos y los guarda en el namespace configurado. En los metadatos se incluyen `source` (archivo JSON), `pagina` (1 por registro), `categoria`, `author`, `documento_id`, `chunk_id` y el texto en la clave `text`, gestionada por `PineconeVectorStore`.

Se usa `RecursiveCharacterTextSplitter` con límite de **2600 caracteres** por chunk. Como los quince textos del dataset son muy cortos, cada uno queda en **un solo chunk**. Esto simplifica la práctica; para documentos largos el mismo splitter los dividirá en fragmentos. El tamaño por caracteres no garantiza exactamente 500–800 tokens.

Se usan IDs estables para actualizar los fragmentos al repetir la ingesta. Si se cambia el contenido y baja el número de fragmentos, podrían quedar registros viejos: en ese caso limpiar el namespace antes de volver a cargar.

## 2. Buscar con recuperación híbrida

```bash
python rag.py "¿Cuántos días de vacaciones establece la política?"
```

`RAGSystem` combina la búsqueda vectorial en Pinecone con un índice BM25 **local**, construido leyendo los mismos registros de `data/documentos.json`. El `EnsembleRetriever` fusiona ambos rankings con pesos 0.5/0.5 y devuelve los primeros cinco resultados. Para evitar duplicados utiliza `chunk_id`.

**Importante:** BM25 no se almacena dentro de Pinecone en este ejemplo. Para una búsqueda híbrida consistente, mantener el JSON local sincronizado con los registros cargados en Pinecone.

## 3. Evaluar con Golden Set

```bash
python evaluate.py
```

Se ejecutan 5 preguntas contra el recuperador, correspondientes a los 5 documentos originales del ejemplo. Hay 15 documentos en total, por lo que recuperar 5 ya no implica recuperar todo el dataset. Cada una tiene identificadores de documentos relevantes previamente etiquetados. Se calculan:

- **Precision@5** = (fragmentos recuperados cuyo `documento_id` es relevante) / 5.
- **Recall@5** = (documentos relevantes distintos recuperados) / (documentos relevantes esperados).

Como en este dataset cada documento genera un único fragmento, ambas métricas están alineadas a nivel documento. En datasets con fragmentación múltiple haría falta etiquetar relevancia por chunk para medir con más rigor.

### Resultados de evaluación

Se evaluaron 15 documentos utilizando 5 preguntas del Golden Set.

| Métrica | Resultado |
|---|---|
| Preguntas evaluadas | 5 |
| Precision@5 promedio | 0.20 (20 %) |
| Recall@5 promedio | 1.00 (100 %) |

El documento esperado apareció entre los primeros cinco resultados
en todas las consultas. En cuatro de las cinco preguntas apareció
en la primera posición.

La Precision@5 fue de 0.20 porque cada pregunta tiene un único
documento marcado como relevante y el sistema devuelve cinco
resultados. Por lo tanto, ese es el máximo posible con este
Golden Set.

Los resultados corresponden a un dataset educativo pequeño.

## Notas

- El índice remoto y las llamadas a OpenAI pueden generar costos.
- La ejecución requiere conexión a Internet.
- Para consultar Pinecone se necesita haber ejecutado primero `python ingesta.py`.
- No subas tokens, claves ni `.env` al repositorio público.

## Dataset de ejemplo

Los cinco textos originales siguen el ejercicio de clase: contrato de hosting y NDA (`legal`), política de licencias y onboarding (`hr`) y presupuesto anual (`finanzas`). Se agregaron diez ejemplos similares: privacidad, términos de soporte, mantenimiento informático (`legal`); capacitación, trabajo remoto, evaluación de desempeño (`hr`); reintegros, facturación, marketing y pagos (`finanzas`). Los campos `id` permiten comparar resultados en el Golden Set.

**Nota de la evaluación:** ahora hay 15 documentos y se recuperan los 5 primeros, por lo que Recall@5 puede revelar si falta el documento esperado. En cada pregunta del Golden Set hay un solo documento etiquetado como relevante; por eso, el valor máximo de Precision@5 para estas cinco preguntas es 0.20 (1 acierto de 5). Esto no significa que la búsqueda sea mala: es una consecuencia del etiquetado elegido para el ejercicio.
