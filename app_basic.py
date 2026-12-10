"""
Assistente RAG de Políticas Internas (RH)
- Streamlit (interface)
- LangChain com LCEL (orquestração)
- FAISS (banco vetorial)
- OpenAI (embeddings + LLM)
"""

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

def load_pdf():
    loader = PyPDFLoader("politica_rh.pdf")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)

    return texts

@st.cache_resource
def create_vector_store():
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    return FAISS.from_documents(load_pdf(), embeddings)

def create_chain_agent():
    prompt_template = """
    Você é um assistente de IA especializado em responder perguntas sobre as políticas internas da empresa.
    Responda as perguntas de forma clara e objetiva, utilizando informações relevantes das políticas internas.
    Se a pergunta não estiver relacionada às políticas internas, informe educadamente que não pode fornecer uma resposta.
    
    Pergunta: {question}
    Context: {context}
    
    Resposta:"""

    prompt = ChatPromptTemplate.from_template(prompt_template)

    retriever = create_vector_store().as_retriever()

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2, max_tokens=500)

    return ({"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser())

st.title("Assistente RAG — Políticas Internas")

chain = create_chain_agent()

# inicia a lista de mensagens
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# exibe as mensagens na tela
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

prompt = st.chat_input("Pergunte sobre as políticas da empresa...")
if prompt :
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Buscando..."):
            answer = chain.invoke(prompt)
            st.write(answer)

    st.session_state["messages"].append({"role": "assistant", "content": answer})