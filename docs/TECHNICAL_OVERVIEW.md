# Technical Overview

Este documento describe la tecnologia usada en `rag-diabetes-api`, sus capas internas y como fluye una pregunta desde el cliente hasta el LLM.

## Stack

| Area | Tecnologia | Uso |
| --- | --- | --- |
| API | FastAPI | Endpoints HTTP, OpenAPI y validacion de entrada/salida |
| Modelado | Pydantic | Contratos de request/response y configuracion |
| Configuracion | pydantic-settings + `.env` | Variables runtime para rutas, LLM y vector store |
| Corpus | JSONL | Formato auditable de chunks ADA |
| Ingesta | requests + BeautifulSoup | Descarga y limpieza de HTML desde `diabetes.org` |
| Recuperacion base | scikit-learn TF-IDF | Fallback local sin embeddings |
| Vector store | Chroma | Indice persistente local en `data/index/chroma` |
| Embeddings | sentence-transformers | Modelo local `sentence-transformers/all-MiniLM-L6-v2` |
| Sesiones | SQLite | Historial conversacional persistente |
| LLM | Ollama/generic HTTP | Generacion final mediante adaptador configurable |
| Tests backend | pytest + FastAPI TestClient | API, ingestion, CORS y LLM client |
| Tests frontend | Playwright | HTML conversacional con API mockeada |

## Arquitectura de carpetas

```text
rag-diabetes-api/
├── conversation_test.html       # Cliente local de prueba
├── data/
│   ├── ada_sources.json         # Fuentes ADA homologadas
│   ├── sources.json             # Registro general de fuentes
│   ├── documents/
│   │   ├── ada_documents.jsonl  # Chunks procesados
│   │   └── seed_documents.jsonl # Corpus semilla
│   ├── conversations.sqlite     # Sesiones locales, ignorado por git
│   └── index/chroma/            # Indice vectorial, ignorado por git
├── docs/
│   └── TECHNICAL_OVERVIEW.md
├── scripts/
│   └── ingest_ada.py
├── src/
│   ├── main.py                  # FastAPI y wiring
│   ├── config.py                # Settings desde entorno/.env
│   ├── schemas.py               # Modelos Pydantic
│   ├── conversation.py          # SQLite, historial y prompt
│   ├── llm.py                   # Adaptadores LLM HTTP/Ollama
│   └── rag/
│       ├── documents.py         # Carga JSON/JSONL
│       └── retriever.py         # Chroma + TF-IDF fallback
└── tests/
    ├── test_api.py
    ├── test_ingestion.py
    ├── test_llm.py
    └── e2e/conversation_test.spec.ts
```

## Flujo RAG

### 1. Ingesta

El script `scripts/ingest_ada.py` ejecuta este pipeline:

1. Lee `data/ada_sources.json`.
2. Valida que cada URL pertenezca a `diabetes.org`.
3. Descarga HTML con `requests`.
4. Limpia elementos no utiles con BeautifulSoup: scripts, estilos, formularios, SVG, etc.
5. Extrae texto principal desde `<main>`, `role=main` o `body`.
6. Filtra lineas promocionales repetitivas.
7. Fragmenta el texto en chunks.
8. Escribe `data/documents/ada_documents.jsonl`.
9. Opcionalmente genera embeddings y hace upsert en Chroma.

Cada chunk conserva:

```json
{
  "id": "ada-a1c-003",
  "source_id": "ada",
  "title": "Understanding A1C",
  "url": "https://diabetes.org/about-diabetes/a1c",
  "topic": "a1c",
  "language": "en",
  "text": "..."
}
```

### 2. Recuperacion

La clase principal es `ConversationalRetriever`.

En arranque:

1. Carga documentos JSONL.
2. Crea siempre un recuperador TF-IDF.
3. Intenta abrir Chroma.
4. Si Chroma existe y contiene datos recuperables, usa Chroma.
5. Si Chroma no esta disponible, usa TF-IDF.

Esto permite desarrollo rapido aunque falten `chromadb` o `sentence-transformers`.

### 3. Query conversacional

Para preguntas de seguimiento, el recuperador combina:

- ultima pregunta del usuario;
- resumen simple del historial reciente.

Formato interno:

```text
Conversation summary: user: ... assistant: ...
Latest question: ...
```

No es memoria semantica avanzada; es una estrategia simple para mejorar recuperacion en follow-ups.

### 4. Prompt

`src/conversation.py` construye el prompt final con:

- reglas clinicas educativas;
- historial reciente;
- contexto ADA recuperado;
- mensaje del usuario.

Reglas clave:

- usar solo contexto recuperado;
- citar fuentes;
- no diagnosticar;
- no prescribir ni cambiar medicacion;
- escalar casos sensibles a profesionales sanitarios.

### 5. Generacion

`src/llm.py` expone:

- `LLMClient`: interfaz base;
- `DisabledLLMClient`: usado si no hay LLM configurado;
- `HTTPLLMClient`: adaptador HTTP generico/Ollama.

Para Ollama:

```env
LLM_PROVIDER=ollama
LLM_API_URL=http://macbook-pro.tailcc6985.ts.net:11434/api/generate
LLM_MODEL=gemma4
LLM_TIMEOUT_SECONDS=120
```

Payload enviado a Ollama:

```json
{
  "model": "gemma4",
  "prompt": "...",
  "stream": false
}
```

La respuesta se lee desde:

```json
{
  "response": "..."
}
```

El cliente generico tambien acepta respuestas con `answer`, `text`, `content`, `response` o `choices[0].message.content`.

## Endpoints

### `POST /retrieve`

Modo herramienta RAG para otro LLM.

Entrada:

```json
{
  "question": "What A1C level diagnoses diabetes?",
  "conversation_history": [],
  "top_k": 4,
  "topic": "a1c"
}
```

Salida:

```json
{
  "question": "...",
  "retrieval_query": "...",
  "citations": [
    {
      "document_id": "ada-a1c-003",
      "source_id": "ada",
      "title": "Understanding A1C",
      "url": "https://diabetes.org/about-diabetes/a1c",
      "score": 0.2732,
      "excerpt": "...",
      "topic": "a1c",
      "language": "en"
    }
  ]
}
```

### `POST /chat`

Modo conversacional completo.

Entrada:

```json
{
  "session_id": null,
  "message": "What are common diabetes symptoms?",
  "top_k": 4,
  "dry_run": false
}
```

Comportamiento:

1. Crea o reutiliza sesion.
2. Recupera historial.
3. Recupera contexto ADA.
4. Construye prompt.
5. Guarda mensaje de usuario.
6. Si `dry_run=true`, devuelve prompt y contexto sin llamar al LLM.
7. Si `dry_run=false`, llama al LLM y guarda respuesta.

### Sesiones

```text
POST   /sessions
GET    /sessions/{session_id}
DELETE /sessions/{session_id}
```

Persistencia en SQLite:

- tabla `sessions`;
- tabla `messages`;
- indice por `session_id`.

### Otros endpoints

```text
GET  /health
GET  /sources
GET  /sources/ada
GET  /corpus
GET  /documents
POST /query
```

`/query` queda como compatibilidad legacy.

## Configuracion

Variables soportadas:

| Variable | Default | Descripcion |
| --- | --- | --- |
| `DOCUMENTS_PATH` | `data/documents/ada_documents.jsonl` | Corpus JSONL |
| `ADA_SOURCES_PATH` | `data/ada_sources.json` | Fuentes ADA |
| `SOURCES_PATH` | `data/sources.json` | Registro de fuentes |
| `CHROMA_PATH` | `data/index/chroma` | Persistencia Chroma |
| `CHROMA_COLLECTION` | `ada_diabetes` | Coleccion vectorial |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Modelo de embeddings |
| `CONVERSATIONS_PATH` | `data/conversations.sqlite` | SQLite de sesiones |
| `LLM_PROVIDER` | `generic` | `generic` u `ollama` |
| `LLM_API_URL` | `None` | URL HTTP del proveedor |
| `LLM_API_KEY` | `None` | Bearer token opcional |
| `LLM_MODEL` | `None` | Modelo del proveedor |
| `LLM_TIMEOUT_SECONDS` | `30` | Timeout LLM |

## CORS y cliente HTML

`conversation_test.html` puede abrirse directamente desde disco. En ese caso el navegador envia `Origin: null`.

La API habilita CORS para:

- `null`;
- `http://127.0.0.1:8601`;
- `http://localhost:8601`;
- `http://127.0.0.1:8000`;
- `http://localhost:8000`.

## Testing

### Backend

```bash
.venv/bin/python -m pytest
```

Cubre:

- health/corpus;
- retrieval;
- chat y sesiones;
- CORS para el HTML local;
- validacion de URLs ADA;
- chunking;
- metadata de ingestion;
- payload Ollama `stream:false`.

### Frontend HTML

```bash
npm run test:conversation
```

Cubre:

- estado inicial;
- crear/cargar/borrar sesion;
- envio de chat con y sin `dry_run`;
- renderizado de citas;
- error 503 del LLM;
- encoding de `session_id`;
- vista movil.

La suite mockea la API con Playwright, por lo que no necesita Uvicorn levantado.

## Limitaciones actuales

- El corpus inicial esta en ingles.
- La recuperacion con historial usa un resumen concatenado, no una memoria semantica.
- Chroma solo se usa si existe una coleccion poblada; si no, se usa TF-IDF.
- No hay ranking clinico especializado mas alla de similitud textual/vectorial.
- El LLM debe respetar el prompt, pero no se aplica verificacion automatica de factualidad posterior a la generacion.

## Proximas mejoras razonables

- Reingesta periodica y versionado de corpus.
- Metricas de evaluacion RAG con preguntas esperadas.
- Reranker local.
- Traduccion controlada ES/EN para consultas en espanol.
- UI servida por FastAPI para evitar abrir HTML desde disco.
- Observabilidad de latencia por ingestion, retrieval y LLM.
