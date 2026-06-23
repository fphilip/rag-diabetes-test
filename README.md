# Diabetes RAG API

API conversacional para responder preguntas educativas sobre diabetes usando fuentes homologadas de la American Diabetes Association, recuperacion aumentada, citas trazables y un LLM local/remoto configurable.

El proyecto esta pensado para dos escenarios:

- **RAG como herramienta**: un LLM externo llama a `POST /retrieve` y recibe chunks, scores, citas y metadatos.
- **Chat completo**: un usuario llama a `POST /chat`; la API guarda sesion, recupera contexto ADA, construye un prompt clinico seguro y consulta el LLM configurado.

## Que incluye

- Corpus ADA curado desde `diabetes.org`.
- Ingesta HTML: descarga, limpieza, chunking y JSONL auditable.
- Recuperacion conversacional con historial reciente.
- Chroma persistente con embeddings locales cuando esta disponible.
- Fallback TF-IDF para desarrollo rapido sin dependencias pesadas.
- Sesiones persistidas en SQLite.
- Cliente LLM HTTP configurable con soporte para Ollama.
- HTML local para probar conversaciones.
- Tests Python y Playwright.

## Demo rapida

Arranca la API:

```bash
cd /Users/fphilip/devel-projects/mlops-diabetes/rag-diabetes-api
.venv/bin/python -m uvicorn src.main:app --host 127.0.0.1 --port 8601
```

Abre el cliente de prueba:

```text
/Users/fphilip/devel-projects/mlops-diabetes/rag-diabetes-api/conversation_test.html
```

En el HTML:

- `API base`: `http://127.0.0.1:8601`
- `dry_run`: activado para inspeccionar prompt/contexto sin LLM
- `dry_run`: desactivado para usar el LLM configurado

Pregunta sugerida:

```text
What A1C level diagnoses diabetes?
```

Documentacion OpenAPI:

```text
http://127.0.0.1:8601/docs
```

## Configuracion LLM

La app lee variables desde `.env`.

Ejemplo con Ollama remoto por Tailscale:

```env
LLM_PROVIDER=ollama
LLM_API_URL=http://macbook-pro.tailcc6985.ts.net:11434/api/generate
LLM_MODEL=gemma4
LLM_TIMEOUT_SECONDS=120
```

Con `LLM_PROVIDER=ollama`, la API envia `stream:false` a `/api/generate` y lee la respuesta desde el campo `response`.

Si no hay LLM configurado:

- `/retrieve` sigue funcionando.
- `/chat` funciona con `dry_run=true`.
- `/chat` con `dry_run=false` devuelve `503`.

## Endpoints principales

### Recuperar contexto

```bash
curl -X POST http://127.0.0.1:8601/retrieve \
  -H "Content-Type: application/json" \
  -d '{"question":"What A1C level diagnoses diabetes?","top_k":3,"topic":"a1c"}'
```

Devuelve chunks relevantes, citas, scores, URL, titulo, topico e idioma.

### Conversar

```bash
curl -X POST http://127.0.0.1:8601/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"What are common diabetes symptoms?","top_k":3,"dry_run":false}'
```

### Sesiones

```bash
curl -X POST http://127.0.0.1:8601/sessions
curl http://127.0.0.1:8601/sessions/{session_id}
curl -X DELETE http://127.0.0.1:8601/sessions/{session_id}
```

### Compatibilidad legacy

```bash
curl -X POST http://127.0.0.1:8601/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What are common diabetes symptoms?","top_k":3}'
```

`/query` se mantiene como endpoint legacy y delega en el recuperador nuevo.

## Corpus disponible

Fuentes configuradas en `data/ada_sources.json`:

- Warning Signs and Symptoms of Diabetes
- Diabetes Diagnosis
- Diabetes Prevention
- Understanding Type 2 Diabetes
- Understanding A1C
- Diabetes & Food
- Treatment & Care

Corpus procesado:

```text
data/documents/ada_documents.jsonl
```

## Reingestar fuentes ADA

Generar JSONL y, si estan instaladas las dependencias, poblar Chroma:

```bash
python3 scripts/ingest_ada.py \
  --sources data/ada_sources.json \
  --output data/documents/ada_documents.jsonl \
  --chroma-path data/index/chroma \
  --collection ada_diabetes
```

Solo JSONL, sin Chroma:

```bash
python3 scripts/ingest_ada.py --skip-chroma
```

## Tests

Tests de API, ingestion y LLM:

```bash
.venv/bin/python -m pytest
```

Tests del HTML conversacional:

```bash
npm run test:conversation
```

La suite Playwright mockea la API, asi que no necesita tener FastAPI levantado.

## Seguridad clinica

El sistema esta disenado como asistente educativo. El prompt de chat exige:

- Responder solo con contexto recuperado.
- Citar fuentes.
- No diagnosticar.
- No recomendar cambios de medicacion.
- Derivar a profesionales sanitarios ante sintomas graves, urgencias, embarazo, hipoglucemia, hiperglucemia o decisiones terapeuticas.

## Mas detalle tecnico

Lee [docs/TECHNICAL_OVERVIEW.md](docs/TECHNICAL_OVERVIEW.md) para arquitectura, flujo RAG, modelos, persistencia, endpoints, configuracion y estrategia de tests.
