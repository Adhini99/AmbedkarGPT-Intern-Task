# main.py
# Uses the exact LangChain imports requested:
# from langchain.document_loaders import TextLoader
# from langchain.text_splitters import CharacterTextSplitter
# from langchain.embeddings import HuggingFaceEmbeddings
# from langchain.vectorstores import Chroma
# from langchain.llms import Ollama
# from langchain.chains import RetrievalQA

from langchain.document_loaders import TextLoader
from langchain.text_splitters import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA

import os
import sys

# Config
SPEECH_FILE = "speech.txt"
CHROMA_DIR = "chroma_db"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3

def build_vectorstore(speech_path: str, persist_dir: str):
    if not os.path.exists(speech_path):
        raise FileNotFoundError(f"{speech_path} not found.")
    # 1) Load
    loader = TextLoader(speech_path, encoding="utf-8")
    docs = loader.load()

    # 2) Split
    splitter = CharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)

    # 3) Embeddings
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    # 4) Create Chroma vectorstore and persist
    vectordb = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=persist_dir)
    vectordb.persist()
    return vectordb

def load_vectorstore_if_exists(persist_dir: str, embeddings):
    if os.path.exists(persist_dir) and any(os.scandir(persist_dir)):
        return Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    return None

def get_ollama_llm():
    # Assumes ollama CLI installed and 'mistral' pulled locally.
    return Ollama(model="mistral")

def main():
    if not os.path.exists(SPEECH_FILE):
        print(f"Error: Put {SPEECH_FILE} in the project folder.")
        sys.exit(1)

    # Prepare embeddings + vectorstore (reuse if exists)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vectordb = load_vectorstore_if_exists(CHROMA_DIR, embeddings)
    if vectordb is None:
        print("Building vectorstore (this may take a moment)...")
        vectordb = build_vectorstore(SPEECH_FILE, CHROMA_DIR)
    else:
        print("Loaded existing Chroma vectorstore.")

    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": TOP_K})

    # LLM
    try:
        llm = get_ollama_llm()
    except Exception as e:
        print("Failed to create Ollama LLM. Make sure Ollama is installed and 'mistral' is pulled.")
        print("Error:", e)
        sys.exit(1)

    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)

    print("\nAmbedkarGPT - Q&A (based only on speech.txt). Type 'exit' or 'quit' to stop.")
    while True:
        try:
            query = input("\nEnter your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break
        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        try:
            print("Generating answer...")
            answer = qa.run(query)
            print("\nAnswer:\n", answer)
        except Exception as e:
            print("Error generating answer:", e)
            print("Ensure Ollama is running and the Mistral model is available.")

if __name__ == "__main__":
    main()

