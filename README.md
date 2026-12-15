# FolderBraino — Universal Localhost Folder RAG

**FolderBraino** turns any local folder on your laptop (PDFs, scanned CamScanner notes, images, Office docs, spreadsheets, text, code, and audio/video) into a private, searchable, citation-backed AI knowledge base running on `localhost`.

Your attached folders stay **100% untouched (read-only)**—all indexes and extracted thumbnails live inside FolderBraino's own `.folderbrain_data/` directory.

---

## Key Features

- **100% Localhost-First Privacy**: Runs completely locally via built-in **FastEmbed** (`fastembed/bge-small-en-v1.5` quantized ONNX embeddings), **Ollama** (`qwen2.5:1.5b` ultra-fast CPU mode / `qwen2.5:3b` / `llama3.2-vision`), local persistent **Qdrant** (on-disk, no Docker), **SQLite FTS5** BM25, **WinOCR** (Windows `Media.Ocr`) + **RapidOCR**, and **FlashRank** reranking.
- **Optional Cloud Mode**: Switch to **Google Gemini API** (`gemini-embedding-001` + `gemini-3.5-flash-lite`) inside **Settings** whenever you want fast cloud ingestion without a GPU.
- **Built-in Live Model Analyzer & 1-Click Pull**: Inspect installed Ollama models, check capability readiness (`EMBED`, `VISION`, `CHAT`), auto-configure the best installed models, or pull missing models directly from the web UI.
- **Universal File Parsers**:
  - **PDFs (`.pdf`)**: `docling` / `pymupdf` text extraction + guarded `lines_strict` table detection + automatic local **WinOCR / RapidOCR** on scanned pages & figures + optional Vision LLM figure captioning.
  - **Images & Photos (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`)**: Local RapidOCR + Vision OCR/scene analysis with raw image inspection during Q&A.
  - **Office Docs (`.docx`, `.pptx`)**: Heading, table, slide, and speaker-notes extraction.
  - **Spreadsheets & Data (`.xlsx`, `.csv`, `.tsv`, `.json`)**: Schema overview + Markdown row-group tables via `pandas` & `openpyxl`.
  - **Text & Code (`.txt`, `.md`, `.html`, `.py`, `.js`, `.ts`, `.jsx`, `.tsx`, `.java`, `.cpp`, `.sql`, `.yaml`)**: Heading-aware Markdown splitting & Python AST / block-aware code splitting.
  - **Audio & Video (`.mp3`, `.wav`, `.m4a`, `.mp4`, `.mov`)**: Optional `[MM:SS]` timestamped transcription via `faster-whisper` (requires `ffmpeg`; skips gracefully if absent).
- **Incremental Sync, Delete & Live Watcher**: SHA-256 change detection skips unchanged files, cleans up edits/deletes automatically, lets you delete individual files or clear all indexed files from the sidebar, and monitors folders in real time with `watchdog`.
- **Hybrid Retrieval + Reranking**: Filtered Qdrant dense search + stopword-aware SQLite FTS5 BM25 + Reciprocal Rank Fusion (`k=60`) + local FlashRank reranking + clickable inline citations and Evidence Drawer.

---

## Install from GitHub

### Prerequisites
- **Python 3.11+**
- **Node.js 20+** and **npm**
- **[Ollama](https://ollama.com/)** (recommended for 100% private Local Mode) — or a Google Gemini API key for Cloud Mode

### Option 1: One-Command Setup (Recommended)

#### Windows (PowerShell)
```powershell
git clone https://github.com/bynishanth/folderbraino.git
cd folderbraino
.\setup.ps1
.\start.ps1
```

#### macOS / Linux
```bash
git clone https://github.com/bynishanth/folderbraino.git
cd folderbraino
chmod +x setup.sh start.sh
./setup.sh
./start.sh
```

Then open **http://127.0.0.1:5173** in your browser.

### Option 2: Manual Setup

```bash
git clone https://github.com/bynishanth/folderbraino.git
cd folderbraino

# 1. Backend
python -m venv backend/.venv
# Windows: backend\.venv\Scripts\activate
# macOS/Linux: source backend/.venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env

# 2. Frontend
cd frontend
npm install
cd ..

# 3. Start Backend & Frontend (two terminals)
uvicorn backend.main:app --host 127.0.0.1 --port 8010
cd frontend && npm run dev
```

### Pull Recommended Local Ollama Models
Embeddings (`fastembed/bge-small-en-v1.5`) and OCR (`winocr` / `rapidocr`) run built-in on CPU with zero Ollama pull required. Only a lightweight chat model is needed:

```bash
ollama pull qwen2.5:1.5b       # Ultra-fast CPU laptop chat LLM (~986 MB, recommended for 16 GB RAM / iGPU)
# Optional alternatives:
ollama pull qwen2.5:3b         # Balanced local chat LLM (~1.9 GB)
ollama pull qwen2.5vl:3b       # or llama3.2-vision for multimodal image/diagram inspection
```
*(You can also pull models and auto-configure them directly from **Settings -> Live Model Analysis** in the web UI.)*

---

## Running Tests

```bash
# Windows
.\backend\.venv\Scripts\python.exe -m pytest backend/tests -v

# macOS / Linux
./backend/.venv/bin/python -m pytest backend/tests -v
```
