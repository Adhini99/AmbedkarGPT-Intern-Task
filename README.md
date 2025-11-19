    # AmbedkarGPT-Intern-Task

This repository contains a simple command-line Retrieval-Augmented-Generation (RAG) prototype for answering
questions based solely on a short speech excerpt by Dr. B.R. Ambedkar.

## Project structure

```
AmbedkarGPT-Intern-Task/
├─ main.py
├─ requirements.txt
├─ README.md
└─ speech.txt
```

## Quick overview

The pipeline:
1. Load `speech.txt`.
2. Split the text into chunks (CharacterTextSplitter).
3. Create embeddings with `sentence-transformers/all-MiniLM-L6-v2` (HuggingFaceEmbeddings).
4. Store embeddings in local ChromaDB (persisted to `chroma_db`).
5. Use LangChain's `RetrievalQA` with Ollama (Mistral 7B) as the LLM to answer questions.

## Key LangChain imports used

```python
from langchain.document_loaders import TextLoader
from langchain.text_splitters import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
```

## Requirements & Setup

1. **Python 3.8+** recommended.

2. Install dependencies (preferably in a virtual environment):

```bash
pip install -r requirements.txt
```

3. **Install Ollama** (follow the official instructions). Quick setup:

```bash
curl -fsSL https://ollama.ai/install.sh | sh
ollama pull mistral
```

Make sure you have `ollama` installed and the `mistral` model pulled locally. The script expects Ollama to be available in your PATH.

4. Put `speech.txt` (already included) in the same folder.

## Run

```bash
python main.py
```

Enter questions at the prompt. Type `exit` or `quit` to stop.

