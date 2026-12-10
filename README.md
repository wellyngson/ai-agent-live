# Assistente RAG de Políticas Internas (RH)

Chat que responde perguntas sobre as políticas internas da empresa, usando o conteúdo de `politica_rh.pdf`.

## Como funciona

1. O PDF é carregado e dividido em blocos de 1000 caracteres, com sobreposição de 200.
2. Cada bloco vira um embedding (`gemini-embedding-001`) armazenado no FAISS.
3. A cada pergunta, os blocos mais relevantes são enviados como contexto ao `gemini-3.5-flash-lite`.

## Tecnologias

- Streamlit (interface)
- LangChain com LCEL (orquestração)
- FAISS (banco vetorial)
- Google Gemini (embeddings e LLM)

## Pré-requisitos

- Python 3.9 ou superior (3.11+ recomendado pelas bibliotecas do Google)
- Chave de API do Gemini, gerada em https://aistudio.google.com/apikey

## Instalação

```bash
git clone https://github.com/wellyngson/ai-agent-live.git
cd ai-agent-live
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Crie um arquivo `.env` na raiz do projeto:

```
GOOGLE_API_KEY=sua_chave
```

## Execução

```bash
streamlit run app_basic.py
```

O app abre em http://localhost:8501.
