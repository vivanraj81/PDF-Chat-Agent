# PDF Chat Agent

PDF Chat Agent lets you ask questions about a text-based PDF. It uses retrieval-augmented generation (RAG): relevant passages are retrieved from the document and provided to Google Gemini to help produce an answer with source page metadata.

## Features

- Upload a PDF and ask questions in a Streamlit web app.
- Retrieve relevant passages instead of sending the entire PDF with every question.
- View the source page metadata and inspect retrieved text chunks.
- Build and query a locally persisted Chroma database from the command line.
- Validate the web upload size and detect PDFs with no extractable text.

Scanned PDFs are not OCR-processed. The web app keeps the active PDF and chat in the current Streamlit session; uploading a different PDF replaces the active document.

## RAG workflow

1. `PyPDFLoader` extracts text and page metadata from the PDF.
2. `RecursiveCharacterTextSplitter` splits the text into chunks of 1,000 characters with 150 characters of overlap.
3. Gemini creates embeddings for the chunks, which are stored in Chroma.
4. For each question, the retriever selects the four most relevant chunks.
5. Gemini generates an answer using the retrieved context; the app displays the source page metadata and retrieved chunks.

## Requirements

- Python 3.10 or later
- A Google AI Studio API key with access to the Gemini models used by this project

## Run the web app

Run these commands from the project directory.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

Copy-Item .env.example .env
# Edit .env and set GOOGLE_API_KEY to your API key.

streamlit run app.py
```

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
# Edit .env and set GOOGLE_API_KEY to your API key.

streamlit run app.py
```

Create an API key in [Google AI Studio](https://aistudio.google.com/app/apikey). Keep the key private; do not commit `.env`. For Streamlit Community Cloud, configure `GOOGLE_API_KEY` in the app's secrets.

**Data handling:** PDF text is sent to Google's Gemini APIs for embedding and question answering. Only upload documents you are permitted to share with those services.

## Use the command-line tools

Set `GOOGLE_API_KEY` in `.env`, then index a PDF:

```bash
python build_database.py --pdf path/to/document.pdf --db chroma_db
```

Ask questions using the saved database:

```bash
python ask_pdf.py --db chroma_db
```

`build_database.py` defaults to `sample.pdf` and `chroma_db`. `ask_pdf.py` defaults to `chroma_db`. At the question prompt, enter `quit`, `exit`, or `q` to stop.

## Utility scripts

| Script | Purpose |
|---|---|
| `hello_gemini.py` | Send a test request to Gemini to verify API access |
| `embeddings_playground.py` | Compare embeddings to demonstrate semantic search |

Both scripts require `GOOGLE_API_KEY` and make calls to the Google API.

## Configuration

The web app settings are defined near the top of `app.py`:

| Setting | Default | Description |
|---|---:|---|
| `CHAT_MODEL` | `gemini-2.5-flash` | Model used to answer questions |
| `EMBED_MODEL` | `models/gemini-embedding-001` | Model used to create embeddings |
| `CHUNK_SIZE` | `1000` | Chunk length in characters |
| `CHUNK_OVERLAP` | `150` | Overlap between adjacent chunks |
| `RETRIEVER_K` | `4` | Number of chunks retrieved per question |
| `MAX_FILE_SIZE_MB` | `20` | Maximum PDF size accepted by the web app |

The CLI scripts use the same chunking and model defaults where applicable. The CLI database is persisted to disk; the web app's Chroma database is held in memory for the session.

## Troubleshooting

- **API key not found:** Confirm `.env` exists in the project directory and contains `GOOGLE_API_KEY=...`, or configure the key in Streamlit secrets.
- **No extractable text:** The PDF may be scanned or image-only. Run OCR separately before using it.
- **PDF exceeds the limit:** The web app accepts PDFs up to 20 MB.
- **Command-line database missing:** Run `build_database.py` before `ask_pdf.py` and use the same `--db` directory for both commands.

## Project files

```text
app.py                    Streamlit web app
build_database.py         Create a persisted Chroma database from a PDF
ask_pdf.py                Ask questions using a persisted database
embeddings_playground.py  Demonstrate semantic search with embeddings
hello_gemini.py           Check Gemini API connectivity
requirements.txt          Pinned Python dependencies
.env.example              API key configuration template
```
"# PDF-Chat-Agent" 
"# PDF-Chat-Agent" 
