# NASA Space Exploration & Systems Engineering - RAG Document Assistant

A complete, locally-hosted **Retrieval-Augmented Generation (RAG)** web application that answers questions over official public-domain NASA PDFs with grounded, page-cited responses and strict out-of-scope refusal.

- **Track:** Core Track (Text-only RAG Assistant)
- **LLM:** Local **Ollama** (`qwen2.5:1.5b`) - runs 100% locally on CPU with no paid API keys
- **Vector Store:** Persisted **ChromaDB** (`1,891` chunks, ~20.1 MB) using `all-MiniLM-L6-v2` embeddings and hybrid dense + case-insensitive acronym retrieval

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Ingestion (notebooks/rag_pipeline.ipynb)"]
        PDFs["6 NASA PDFs<br/>(535 pages)"] --> Clean["Text Extraction & Cleaning<br/>(pypdf)"]
        Clean --> Chunk["Sentence-Aware Chunking<br/>(900 chars, 180 overlap)"]
        Chunk --> Embed1["all-MiniLM-L6-v2<br/>(384-dim cosine)"]
        Embed1 --> Store[("Persisted ChromaDB<br/>backend/data/vector_store/")]
    end

    subgraph Runtime["Live Application"]
        User["User (Browser)"] --> UI["Streamlit Frontend<br/>frontend/app.py (:8501)"]
        UI -->|"POST /query<br/>GET /health"| API["FastAPI Backend<br/>backend/app/main.py (:8000)"]
        API -->|"Hybrid Dense + Acronym Retrieval"| Store
        Store -->|"Top-k Chunks (>= 0.30 sim)"| API
        API -->|"Grounded Citation Prompt"| Ollama["Local Ollama<br/>qwen2.5:1.5b (:11434)"]
        Ollama -->|"Cited Answer"| API
        API -->|"JSON {answer, sources}"| UI
    end
```

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Ingestion & Evaluation** | Python 3.11, Jupyter, `pypdf`, `pandas` | PDF parsing, text cleaning, chunking, and 12-question evaluation |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | 384-dim normalized semantic embeddings |
| **Vector Database** | `ChromaDB` (`PersistentClient`, cosine space) | Persisted disk index loaded once at backend startup |
| **Local LLM** | `Ollama` (`qwen2.5:1.5b`) | Local grounded generation with `[filename, p. X]` citations |
| **Backend API** | `FastAPI`, `Uvicorn`, `Pydantic v2`, `pydantic-settings` | `GET /health`, `POST /query`, CORS, lifespan loading |
| **Frontend UI** | `Streamlit`, `requests`, `python-dotenv` | Chat interface, cited sources expander, health status sidebar |
| **Testing & Packaging** | `pytest`, `httpx`, `Dockerfile` | Automated `TestClient` suite (8 tests) & containerization |

---

## Project Structure

```text
rag-assistant-project/
├── notebooks/
│   ├── rag_pipeline.ipynb          # End-to-end ingestion, chunking, retrieval, evaluation, export
│   └── eval_results.json           # Saved 12-question evaluation output
├── data/
│   └── raw/
│       └── SOURCES.md              # Download commands for the 6 public-domain NASA PDFs (excluded from Git)
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app, CORS middleware, lifespan startup loader
│   │   ├── api/routes/query.py     # GET /health and POST /query endpoints
│   │   ├── core/config.py          # Environment & rag_config.json settings
│   │   ├── schemas/query.py        # QueryRequest, QueryResponse, HealthResponse
│   │   ├── services/
│   │   │   ├── retrieval.py        # Persisted ChromaDB hybrid dense + acronym retriever
│   │   │   └── generation.py       # Prompt template & local Ollama client
│   │   └── utils/logging_config.py # Structured stdout logging
│   ├── data/vector_store/          # Persisted ChromaDB index (19 MB) + rag_config.json
│   ├── tests/test_query.py         # Pytest TestClient suite (happy path, 422, health, refusal)
│   ├── .env.example
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app.py                      # Streamlit chat UI
│   ├── api_client.py               # Backend HTTP wrapper reading API_BASE_URL from env
│   ├── .env.example
│   └── requirements.txt
├── docs/screenshots/               # App & Swagger UI screenshots
├── .gitignore
└── README.md
```

---

## Domain & Data Description

The corpus consists of **6 official public-domain NASA PDFs** (**535 total pages**, ~1.2M extracted characters, **1,891 indexed chunks**) downloaded from `nasa.gov` and the NASA Technical Reports Server (`ntrs.nasa.gov`):

| File | Pages | Size | Topic |
|---|---:|---:|---|
| `artemis_plan.pdf` | 74 | 36.9 MB | NASA's Lunar Exploration Program Overview (Artemis, HLS, Gateway) |
| `iss_reference_guide_2015.pdf` | 116 | 38.9 MB | International Space Station Utilization & Research Facilities |
| `jwst_observatory_status.pdf` | 36 | 4.6 MB | James Webb Space Telescope Orbit, Mirror, Sunshield & Launch |
| `mars_2020_jezero_crater_overview.pdf` | 2 | 0.5 MB | Mars 2020 Perseverance Rover First Science Campaign (Jezero Crater) |
| `moon_to_mars_architecture_2025.pdf` | 10 | 0.7 MB | NASA Moon to Mars Architecture (IAC 2025) |
| `nasa_systems_engineering_handbook.pdf` | 297 | 3.8 MB | NASA Systems Engineering Handbook (NASA/SP-2016-6105 Rev 2) |

> **Note on raw PDFs:** Because the 6 raw PDFs total ~85 MB (>50 MB GitHub recommendation), `data/raw/*.pdf` is excluded in `.gitignore`. The pre-built ChromaDB vector store (`backend/data/vector_store/`, **~20.1 MB**) is included so you can run the app immediately without rebuilding. To re-download the raw PDFs and re-run `notebooks/rag_pipeline.ipynb`, follow the commands in [`data/raw/SOURCES.md`](data/raw/SOURCES.md).

### Vector Store & Metadata Schema

The persisted vector database (`backend/data/vector_store/`) uses **ChromaDB** (`PersistentClient`) with HNSW cosine distance (`hnsw:space: cosine`) and collection name `nasa_rag_docs`:

| Field | Type | Description |
|---|---|---|
| `id` | `string` | Deterministic chunk key: `<filename>::p<page>::c<chunk_index>` |
| `embedding` | `float32[384]` | L2-normalized `all-MiniLM-L6-v2` vector |
| `document` | `string` | Cleaned chunk text prepended with `[Document \| File \| Page]` header |
| `metadata.source` | `string` | Source PDF filename (e.g., `artemis_plan.pdf`) |
| `metadata.doc_title` | `string` | Human-readable document title |
| `metadata.page` | `int` | 1-based page number in the source PDF |
| `metadata.chunk_index` | `int` | 0-based chunk index within the page |

Exported pipeline parameters (`chunk_size`, `chunk_overlap`, `embedding_model`, `top_k`, `min_similarity`, `documents`, etc.) are saved alongside the index in `backend/data/vector_store/rag_config.json` and loaded automatically by the backend at startup.

---

## Setup & Running Locally

### Prerequisites
- **Python 3.10 or 3.11** (3.11 recommended)
- **Ollama** installed ([ollama.com/download](https://ollama.com/download))
- **Git**

### 1. Clone & Create Virtual Environment

```bash
git clone https://github.com/ayman-yasser/rag-assistant-project.git
cd rag-assistant-project

# macOS / Linux:
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell):
# python -m venv .venv
# .venv\Scripts\Activate.ps1
```

### 2. Start Ollama & Pull the Local LLM

```bash
ollama serve                     # Keep running in Terminal 1
ollama pull qwen2.5:1.5b
```

### 3. Backend Setup (FastAPI)

```bash
# Install CPU-only PyTorch first on CPU-only machines to keep installs compact:
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements.txt

# macOS / Linux:
cp backend/.env.example backend/.env
# Windows (PowerShell):
# Copy-Item backend\.env.example backend\.env

cd backend
uvicorn app.main:app --reload --port 8000
```

Verify the backend at **http://localhost:8000/docs** (Swagger UI) or **http://localhost:8000/health**.

> **Running Backend via Docker:** When running `backend/Dockerfile` in a container against Ollama on your host machine, pass `-e OLLAMA_BASE_URL=http://host.docker.internal:11434`.

Run the automated backend test suite:

```bash
cd backend
pytest -v tests/test_query.py
```

### 4. Frontend Setup (Streamlit)

Open a new terminal (with `.venv` activated):

```bash
pip install -r frontend/requirements.txt

# macOS / Linux:
cp frontend/.env.example frontend/.env
# Windows (PowerShell):
# Copy-Item frontend\.env.example frontend\.env

cd frontend
streamlit run app.py --server.port 8501
```

Open **http://localhost:8501** in your browser.

### 5. (Optional) Re-run the Ingestion & Evaluation Notebook

```bash
pip install jupyter pandas pypdf
# First download the 6 NASA PDFs listed in data/raw/SOURCES.md, then:
jupyter notebook notebooks/rag_pipeline.ipynb
```

---

## Environment Variables

### Backend (`backend/.env`)

| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | `NASA RAG Document Assistant API` | FastAPI application title |
| `VECTOR_STORE_DIR` | `data/vector_store` | Path to persisted ChromaDB directory |
| `COLLECTION_NAME` | `nasa_rag_docs` | ChromaDB collection name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformer model for query encoding |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama server base URL |
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Ollama model tag used for generation |
| `TOP_K` | `5` | Maximum chunks passed to the LLM prompt |
| `MIN_SIMILARITY` | `0.30` | Minimum cosine similarity threshold for grounding |
| `LLM_TEMPERATURE` | `0.1` | Sampling temperature (low to reduce hallucination) |
| `LLM_MAX_TOKENS` | `300` | Maximum tokens generated per response |
| `CORS_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Comma-separated allowed frontend origins |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

### Frontend (`frontend/.env`)

| Variable | Default | Description |
|---|---|---|
| `API_BASE_URL` | `http://localhost:8000` | FastAPI backend URL (**required**, never hard-coded) |
| `REQUEST_TIMEOUT_SECONDS` | `120` | HTTP request timeout for local CPU inference |

---

## API Reference

### `GET /`
Returns basic API metadata and links to `/docs`, `/health`, and `/query`.

### `GET /health`
Returns service status, loaded vector store chunk count, Ollama connectivity/model readiness, and indexed document filenames.

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "vector_store_chunks": 1891,
  "embedding_model": "all-MiniLM-L6-v2",
  "ollama_model": "qwen2.5:1.5b",
  "ollama_connected": true,
  "ollama_model_ready": true,
  "documents": [
    "artemis_plan.pdf",
    "iss_reference_guide_2015.pdf",
    "jwst_observatory_status.pdf",
    "mars_2020_jezero_crater_overview.pdf",
    "moon_to_mars_architecture_2025.pdf",
    "nasa_systems_engineering_handbook.pdf"
  ]
}
```

### `POST /query`
Retrieves grounded passages from ChromaDB, calls local Ollama, and returns a cited answer.

- **Request Body:** `{"question": "<string, 3–1000 chars>"}`
- **Response (`200 OK`):** `{"answer": "<string>", "sources": ["<filename> (p. <n>)"]}`
- **Errors:** `422 Unprocessable Entity` (empty/invalid question), `503 Service Unavailable` (Ollama unreachable)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What launch vehicle will launch JWST and what orbit will it operate in?"}'
```

```json
{
  "answer": "JWST will be launched by an Ariane 5 to an orbit around L2. [jwst_observatory_status.pdf, p. 5]",
  "sources": [
    "jwst_observatory_status.pdf (p. 5)",
    "jwst_observatory_status.pdf (p. 27)",
    "jwst_observatory_status.pdf (p. 19)"
  ]
}
```

---

## Evaluation Results (Phase 2.6)

Evaluated end-to-end across **12 test questions** (10 in-domain spanning all 6 NASA PDFs + 2 out-of-scope grounding checks) using `qwen2.5:1.5b` (full raw results in [`notebooks/eval_results.json`](notebooks/eval_results.json)):

- **In-domain retrieval hit rate:** **10 / 10 (100%)**
- **In-domain factual accuracy:** **9 / 10 fully accurate**, **1 / 10 partial** (Q4 multi-rack blending on `qwen2.5:1.5b`)
- **Out-of-scope refusal rate:** **2 / 2 (100%)**

| # | Question | Top Retrieved Source | Summary of Grounded Answer | Context Relevant? | Grounded / Correct? |
|---:|---|---|---|---|---|
| 1 | Which three U.S. companies did NASA select for the Artemis HLS? | `artemis_plan.pdf (p. 21)` | Blue Origin, Dynetics, and SpaceX `[artemis_plan.pdf, p. 21]` | Yes | Yes |
| 2 | What is the role of the lunar Gateway outpost in Artemis? | `artemis_plan.pdf (p. 20)` | Staging point for human/robotic lunar missions & Mars simulation | Yes | Yes |
| 3 | Why run protein crystallization experiments aboard the ISS? | `iss_reference_guide_2015.pdf (p. 16)` | Microgravity avoids sedimentation/convection for larger drug-design crystals | Yes | Yes |
| 4 | What is MELFI on the ISS and what is its purpose? | `iss_reference_guide_2015.pdf (p. 10)` | Correctly identifies MELFI freezer, but blends CIR combustion rack into 2nd sentence* | Yes | Partial* |
| 5 | What launch vehicle launches JWST and what orbit will it use? | `jwst_observatory_status.pdf (p. 5)` | Launched by an Ariane 5 to an orbit around L2 | Yes | Yes |
| 6 | What are JWST's main components and cold-side temperature? | `jwst_observatory_status.pdf (p. 3)` | ISIM, Solar Array, Spacecraft Bus, Secondary/Primary Mirrors, Sunshield; ~40K | Yes | Yes |
| 7 | What geological formations did Perseverance study in Jezero Crater? | `mars_2020_jezero_crater_overview.pdf (p. 1)` | Máaz and Séítah formations on the Jezero crater floor | Yes | Yes |
| 8 | Why does Moon to Mars use the Moon before sending humans to Mars? | `moon_to_mars_architecture_2025.pdf (p. 1)` | Stepping stone to prove capabilities, gain flight experience, and build infrastructure | Yes | Yes |
| 9 | What are the three sets of common technical processes in NPR 7123.1? | `nasa_systems_engineering_handbook.pdf (p. 15)` | System Design, Product Realization, and Technical Management Processes | Yes | Yes |
| 10 | What is Project Phase E in the NASA Program/Project Life Cycle? | `nasa_systems_engineering_handbook.pdf (p. 41)` | Operations and Sustainment - mission results and system performance | Yes | Yes |
| 11 | What was the final score of the 2022 FIFA World Cup final? | *None (below threshold)* | Refused: *"I could not find enough information in the provided NASA documents..."* | N/A | Yes (Refused) |
| 12 | What is the exact 2026 commercial launch price/kg for SpaceX Starship? | *None (refused)* | Refused: *"I could not find enough information in the provided NASA documents..."* | N/A | Yes (Refused) |

*\*Failure cases & mitigations:*
1. **Rare acronym misses (`MELFI`):** Upgraded from pure dense search to **hybrid dense + case-insensitive acronym lookup** (`where_document={"$contains": ...}`).
2. **Multi-rack blending on Q4:** On dense ISS glossary pages, `qwen2.5:1.5b` blended a neighboring Combustion Integrated Rack (CIR) description into MELFI's purpose. We added an explicit anti-blending rule to `SYSTEM_PROMPT` and graded Q4 honestly as `Partial` (upgrading to a 3B+ local model such as `qwen2.5:3b` resolves this).
3. **Omitted inline citation tags:** Because `qwen2.5:1.5b` omitted `[filename, p. X]` tags on 9/10 answers in the initial notebook run, both `backend/app/services/generation.py` and `notebooks/rag_pipeline.ipynb` now include a deterministic citation fallback.

---

## Screenshots

> Add your local captures into `docs/screenshots/` after running the backend (`:8000`) and Streamlit frontend (`:8501`):

- **Grounded Cited Answer (Streamlit UI):** `docs/screenshots/chat_cited_answer.png`
- **Out-of-Scope Refusal (Streamlit UI):** `docs/screenshots/out_of_scope_refusal.png`
- **FastAPI Interactive API Docs (`/docs`):** `docs/screenshots/swagger_docs.png`


