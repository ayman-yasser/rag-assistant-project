# NASA Space Exploration & Systems Engineering - RAG Document Assistant

A complete, locally-hosted **Retrieval-Augmented Generation (RAG)** web application that answers questions over official public-domain NASA PDFs with grounded, page-cited responses and strict out-of-scope refusal.

- **Track:** Core Track (Text-only RAG Assistant)
- **LLM:** Local **Ollama** (`qwen2.5:1.5b`) - runs 100% locally on CPU with no paid API keys
- **Vector Store:** Persisted **ChromaDB** (`1,891` chunks, 19 MB) using `all-MiniLM-L6-v2` embeddings and hybrid dense + exact-acronym retrieval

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

> **Note on raw PDFs:** Because the 6 raw PDFs total ~85 MB (>50 MB GitHub recommendation), `data/raw/*.pdf` is excluded in `.gitignore`. The pre-built ChromaDB vector store (`backend/data/vector_store/`, **19 MB**) is included so you can run the app immediately without rebuilding. To re-download the raw PDFs and re-run `notebooks/rag_pipeline.ipynb`, follow the commands in [`data/raw/SOURCES.md`](data/raw/SOURCES.md).

---

## Setup & Running Locally

### Prerequisites
- **Python 3.10 or 3.11** (3.11 recommended)
- **Ollama** installed ([ollama.com/download](https://ollama.com/download))
- **Git**

### 1. Clone & Create Virtual Environment

```bash
git clone https://github.com/<your-username>/rag-assistant-app.git
cd rag-assistant-app

python3.11 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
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

cp backend/.env.example backend/.env

cd backend
uvicorn app.main:app --reload --port 8000
```

Verify the backend at **http://localhost:8000/docs** (Swagger UI) or **http://localhost:8000/health**.

Run the automated backend test suite:

```bash
cd backend
pytest -v tests/test_query.py
```

### 4. Frontend Setup (Streamlit)

Open a new terminal (with `.venv` activated):

```bash
pip install -r frontend/requirements.txt
cp frontend/.env.example frontend/.env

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

### `GET /health`
Returns service status, loaded vector store chunk count, and Ollama connectivity.

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "vector_store_chunks": 1891,
  "embedding_model": "all-MiniLM-L6-v2",
  "ollama_model": "qwen2.5:1.5b",
  "ollama_connected": true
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

Evaluated end-to-end across **12 test questions** (10 in-domain spanning all 6 NASA PDFs + 2 out-of-scope grounding checks):

- **In-domain retrieval hit rate:** **10 / 10 (100%)**
- **Out-of-scope refusal rate:** **2 / 2 (100%)**

| # | Question | Top Retrieved Source | Summary of Grounded Answer | Context Relevant? | Grounded / Correct? |
|---:|---|---|---|---|---|
| 1 | Which three U.S. companies did NASA select for the Artemis HLS? | `artemis_plan.pdf (p. 21)` | Blue Origin, Dynetics, and SpaceX `[artemis_plan.pdf, p. 21]` | Yes | Yes |
| 2 | What is the role of the lunar Gateway outpost in Artemis? | `artemis_plan.pdf (p. 20)` | Staging point for human/robotic lunar missions & Mars simulation | Yes | Yes |
| 3 | Why run protein crystallization experiments aboard the ISS? | `iss_reference_guide_2015.pdf (p. 16)` | Microgravity avoids sedimentation/convection for larger drug-design crystals | Yes | Yes |
| 4 | What is MELFI on the ISS and what is its purpose? | `iss_reference_guide_2015.pdf (p. 10)` | Minus Eighty-Degree Laboratory Freezer for biological/life science samples* | Yes | Yes* |
| 5 | What launch vehicle launches JWST and what orbit will it use? | `jwst_observatory_status.pdf (p. 5)` | Launched by an Ariane 5 to an orbit around L2 | Yes | Yes |
| 6 | What are JWST's main components and cold-side temperature? | `jwst_observatory_status.pdf (p. 3)` | ISIM, Solar Array, Spacecraft Bus, Secondary/Primary Mirrors, Sunshield; ~40K | Yes | Yes |
| 7 | What geological formations did Perseverance study in Jezero Crater? | `mars_2020_jezero_crater_overview.pdf (p. 1)` | Máaz and Séítah formations on the Jezero crater floor | Yes | Yes |
| 8 | Why does Moon to Mars use the Moon before sending humans to Mars? | `moon_to_mars_architecture_2025.pdf (p. 1)` | Stepping stone to prove capabilities, gain flight experience, and build infrastructure | Yes | Yes |
| 9 | What are the three sets of common technical processes in NPR 7123.1? | `nasa_systems_engineering_handbook.pdf (p. 15)` | System Design, Product Realization, and Technical Management Processes | Yes | Yes |
| 10 | What is Project Phase E in the NASA Program/Project Life Cycle? | `nasa_systems_engineering_handbook.pdf (p. 41)` | Operations and Sustainment - mission results and system performance | Yes | Yes |
| 11 | What was the final score of the 2022 FIFA World Cup final? | *None (below threshold)* | Refused: *"I could not find enough information in the provided NASA documents..."* | N/A | Yes (Refused) |
| 12 | What is the exact 2026 commercial launch price/kg for SpaceX Starship? | *None (refused)* | Refused: *"I could not find enough information in the provided NASA documents..."* | N/A | Yes (Refused) |

*\*Iterative mitigation note:* Pure dense retrieval initially missed the exact acronym `MELFI` and caused a hallucinated expansion; upgrading to **hybrid dense + exact-acronym lookup** (`where_document={"$contains": ...}`) retrieved the true MELFI definition on p. 10/13/18 (with minor multi-rack blending on the second sentence of Q4).


