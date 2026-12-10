# Internal Policies RAG Assistant (HR)

A chat that answers questions about the company's internal policies, based on the content of `politica_rh.pdf`.

## How it works

1. The PDF is loaded and split into 1000-character chunks with a 200-character overlap.
2. Each chunk is turned into an embedding (`gemini-embedding-001`) and stored in FAISS.
3. For each question, the most relevant chunks are sent as context to `gemini-3.5-flash-lite`.

## Tech stack

- Streamlit (UI)
- LangChain with LCEL (orchestration)
- FAISS (vector store)
- Google Gemini (embeddings and LLM)

## Prerequisites

- Python 3.9 or later (the Google libraries recommend 3.11+)
- A Gemini API key, created at https://aistudio.google.com/apikey

## Installation

```bash
git clone https://github.com/wellyngson/ai-agent-live.git
cd ai-agent-live
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your_key
```

## Running

```bash
streamlit run app_basic.py
```

The app opens at http://localhost:8501.
