# Personal AI Knowledge Assistant (PAiKA)

PAiKA is a Retrieval-Augmented Generation (RAG) app that lets you upload your own documents and ask questions about them in plain language. Instead of relying on a model's general knowledge, it answers using only the content you've given it.

## Features

- Upload and chat with your own documents (TXT, MD, PDF, DOCX)
- Answers grounded in your uploaded content, not general model knowledge
- Two-stage retrieval: vector search followed by cross-encoder re-ranking for more relevant results
- Streaming responses as the model generates them
- Adjustable settings: toggle re-ranking, toggle streaming, control number of results retrieved
- Built-in analytics tab: query volume over time, response time distribution, success rate
- Document library tab: see what's been uploaded, file types, and chunk counts per file
- Export all chat history, usage logs, and stats as JSON

## Tech stack

| Purpose | Tool |
|---|---|
| Web UI | Streamlit |
| Vector database | ChromaDB |
| LLM | Groq API (Llama 3.3 70B) |
| Re-ranking | Sentence-Transformers (CrossEncoder) |
| Text chunking | LangChain (`RecursiveCharacterTextSplitter`) |
| Document parsing | PyPDF2, python-docx |
| Analytics/visualization | Pandas, Plotly |

## How it works

1. You upload a document. It's split into overlapping text chunks.
2. Each chunk is embedded and stored in a ChromaDB collection.
3. When you ask a question, the app retrieves the most similar chunks from the collection.
4. A cross-encoder re-ranks those chunks against your question to surface the most relevant ones.
5. The top chunks are passed to Llama 3.3 (via Groq) as context, and the answer streams back to you.

## Getting started

### Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com)

### Setup

```bash
git clone https://github.com/Aishwarya-jr2003/Personal-AI-Knowledge-Assistant.git
cd Personal-AI-Knowledge-Assistant

python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # macOS/Linux

pip install -r requirements.txt
```

### Configure your API key

Create `.streamlit/secrets.toml` in the project root:

```toml
GROQ_API_KEY = "your-groq-api-key-here"
```

### Run

```bash
streamlit run paika_complete.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`), upload a document, and start asking questions.

## Project structure

```
paika_complete.py      # Main Streamlit app
requirements.txt       # Python dependencies
.streamlit/             # Streamlit config and secrets (not committed)
```

## Troubleshooting

**`OSError: The paging file is too small for this operation to complete`** (Windows) — this happens when loading the re-ranking model if your system's virtual memory is set too low. Increase your Windows page file size (Advanced System Settings → Performance → Advanced → Virtual Memory) and restart.

## Roadmap

- Persistent multi-user document libraries
- Support for more file types (CSV, HTML, email)
- Source citation highlighting in answers
