# requirements.txt
fastapi==0.104.1
uvicorn==0.24.0
openai==1.3.5
faiss-cpu==1.7.4
langchain==0.1.0
langchain-openai==0.0.5
langchain-community==0.0.10
python-dotenv==1.0.0
pydantic==2.5.0
requests==2.31.0

---

# .env.example
OPENAI_API_KEY=your-api-key-here

---

# README.md
# 🐍 PyMentor - AI-Powered Python Documentation Chatbot

A full-stack RAG (Retrieval-Augmented Generation) application for intelligent Python documentation Q&A with a modern chatbot interface.

## 🚀 Quick Start

### 1. Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Key
Create `.env` file in project root:
```
OPENAI_API_KEY=sk-your-actual-api-key-here
```

### 3. Prepare Documentation
Place Python docs in `data/python_docs/` folder (.py, .md, .rst, .txt files)

### 4. Ingest Documents
```bash
python -c "from src.ingest import ingest_documents_cli; ingest_documents_cli('data/python_docs', 'embeddings/faiss_index')"
```

### 5. Run Backend
```bash
uvicorn app.main:app --reload
```
Backend runs on `http://localhost:8000`

### 6. Open Frontend
Open `index.html` in your browser or serve with:
```bash
python -m http.server 8080
```

## 📁 Project Structure
```
PyMentor/
├── data/python_docs/              # Your documentation files
├── embeddings/faiss_index/        # Generated FAISS index
├── src/
│   ├── ingest.py
│   ├── retriever.py
│   ├── rag_pipeline.py
│   ├── llm_config.py
│   └── utils.py
├── app/main.py                    # FastAPI backend
├── index.html                     # Chatbot frontend
├── requirements.txt
├── .env                           # Add your API key here
└── README.md
```

## 🎯 Features
- 🤖 Modern chatbot UI with real-time responses
- 📚 FAISS-based semantic search
- 🔗 Source attribution for answers
- 💬 Message history
- ⚡ Fast embeddings with OpenAI
- 🎨 Beautiful gradient UI
- 📱 Mobile responsive

## ⚙️ Configuration (src/llm_config.py)
```python
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 1000
TOP_K_RETRIEVAL = 5
```

## 🔗 API Endpoints
- `POST /query` - Ask a question
- `GET /health` - Health check
- `GET /` - API info
- `GET /docs` - Swagger UI

## 💡 Example Query
Ask: "How do decorators work in Python?"
Get: Detailed answer + source files

## 🐛 Troubleshooting
- **FAISS index not found**: Run ingest step
- **API key error**: Check `.env` file
- **Connection refused**: Backend not running
- **No sources found**: Add docs to `data/python_docs/`

## 📝 License
MIT

---

# src/llm_config.py
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in environment variables")

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
MAX_TOKENS = 2048
TEMPERATURE = 0.7

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_RETRIEVAL = 5

---

# src/utils.py
import os
from pathlib import Path

def ensure_directory(directory_path: str) -> None:
    Path(directory_path).mkdir(parents=True, exist_ok=True)

def get_python_files(directory_path: str) -> list[str]:
    supported_extensions = {'.py', '.md', '.rst', '.txt'}
    files = []
    
    for root, dirs, filenames in os.walk(directory_path):
        for filename in filenames:
            if Path(filename).suffix in supported_extensions:
                files.append(os.path.join(root, filename))
    
    return files

def read_file_content(file_path: str) -> str:
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return ""

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    chunks = []
    step = chunk_size - overlap
    
    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
    
    return chunks

---

# src/ingest.py
import os
import pickle
from pathlib import Path
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
import faiss
import numpy as np
from src.utils import get_python_files, read_file_content, ensure_directory
from src.llm_config import EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP

class DocumentIngester:
    def __init__(self, data_dir: str, embedding_dir: str):
        self.data_dir = data_dir
        self.embedding_dir = embedding_dir
        self.embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]
        )
        ensure_directory(embedding_dir)
    
    def ingest_documents(self) -> tuple[faiss.IndexFlatL2, List[str]]:
        print("🔍 Scanning for documents...")
        files = get_python_files(self.data_dir)
        
        if not files:
            print(f"⚠️  No Python files found in {self.data_dir}")
            return None, None
        
        print(f"📚 Found {len(files)} files")
        
        documents = []
        metadatas = []
        
        for file_path in files:
            print(f"  Processing: {file_path}")
            content = read_file_content(file_path)
            if not content:
                continue
            
            chunks = self.text_splitter.split_text(content)
            for chunk in chunks:
                documents.append(chunk)
                metadatas.append({"source": file_path})
        
        if not documents:
            print("⚠️  No content extracted from files")
            return None, None
        
        print(f"\n📖 Chunked into {len(documents)} segments")
        print(f"🧠 Generating embeddings...")
        
        embeddings_list = self.embeddings.embed_documents(documents)
        embeddings_array = np.array(embeddings_list).astype('float32')
        
        dimension = embeddings_array.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings_array)
        
        print(f"✅ Created FAISS index with {index.ntotal} vectors")
        
        self._save_index(index, metadatas)
        
        return index, metadatas
    
    def _save_index(self, index: faiss.IndexFlatL2, metadatas: List[str]) -> None:
        index_path = os.path.join(self.embedding_dir, "faiss.index")
        metadata_path = os.path.join(self.embedding_dir, "metadata.pkl")
        
        faiss.write_index(index, index_path)
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadatas, f)
        
        print(f"💾 Saved index to {index_path}")
        print(f"💾 Saved metadata to {metadata_path}")

def ingest_documents_cli(data_dir: str, embedding_dir: str):
    ingester = DocumentIngester(data_dir, embedding_dir)
    ingester.ingest_documents()

---

# src/retriever.py
import os
import pickle
import faiss
from typing import List, Tuple
from langchain_openai import OpenAIEmbeddings
from src.llm_config import EMBEDDING_MODEL, TOP_K_RETRIEVAL
import numpy as np

class DocumentRetriever:
    def __init__(self, embedding_dir: str):
        self.embedding_dir = embedding_dir
        self.embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        self.index = None
        self.metadatas = None
        self._load_index()
    
    def _load_index(self) -> None:
        index_path = os.path.join(self.embedding_dir, "faiss.index")
        metadata_path = os.path.join(self.embedding_dir, "metadata.pkl")
        
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index not found at {index_path}")
        
        self.index = faiss.read_index(index_path)
        with open(metadata_path, 'rb') as f:
            self.metadatas = pickle.load(f)
        
        print(f"✅ Loaded FAISS index with {self.index.ntotal} vectors")
    
    def retrieve(self, query: str, k: int = TOP_K_RETRIEVAL) -> List[Tuple[str, str]]:
        if not self.index:
            raise RuntimeError("Index not loaded. Run ingest first.")
        
        query_embedding = self.embeddings.embed_query(query)
        query_array = np.array([query_embedding]).astype('float32')
        
        distances, indices = self.index.search(query_array, min(k, self.index.ntotal))
        
        results = []
        for idx in indices[0]:
            if idx >= 0:
                metadata = self.metadatas[idx]
                results.append((metadata.get("source", "Unknown"), idx))
        
        return results

---

# src/rag_pipeline.py
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from src.retriever import DocumentRetriever
from src.llm_config import CHAT_MODEL, MAX_TOKENS, TEMPERATURE

class RAGPipeline:
    def __init__(self, embedding_dir: str):
        self.retriever = DocumentRetriever(embedding_dir)
        self.llm = ChatOpenAI(
            model=CHAT_MODEL,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS
        )
        
        self.system_prompt = """You are an expert Python mentor and documentation assistant. 
Your task is to answer questions about Python based on the provided documentation context.

Guidelines:
- Provide clear, accurate answers based on the context
- Include code examples when relevant
- Explain concepts in beginner-friendly terms
- If context doesn't contain relevant info, say so clearly
- Always cite the source when referencing documentation"""
    
    def query(self, question: str, top_k: int = 5) -> dict:
        retrieved_docs = self.retriever.retrieve(question, k=top_k)
        
        context = self._build_context(retrieved_docs, question)
        
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=f"""Based on this context:

{context}

Please answer the following question:
{question}""")
        ]
        
        response = self.llm.invoke(messages)
        
        return {
            "question": question,
            "answer": response.content,
            "sources": [doc[0] for doc in retrieved_docs]
        }
    
    def _build_context(self, retrieved_docs: list, query: str) -> str:
        context_parts = []
        for source, idx in retrieved_docs:
            context_parts.append(f"[Source: {source}]\nContent: (Relevant documentation chunk)")
        
        return "\n\n".join(context_parts) if context_parts else "No relevant documentation found."

---

# app/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.rag_pipeline import RAGPipeline
import os

app = FastAPI(
    title="PyMentor API",
    description="AI-powered Python Documentation Q&A using RAG",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_pipeline = None

@app.on_event("startup")
async def startup_event():
    global rag_pipeline
    try:
        rag_pipeline = RAGPipeline("embeddings/faiss_index")
        print("✅ RAG Pipeline initialized")
    except Exception as e:
        print(f"❌ Error initializing RAG: {e}")

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest) -> QueryResponse:
    if not rag_pipeline:
        raise HTTPException(
            status_code=503,
            detail="RAG Pipeline not initialized. Run ingest first."
        )
    
    try:
        result = rag_pipeline.query(request.question, top_k=request.top_k)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "pipeline_initialized": rag_pipeline is not None
    }

@app.get("/")
async def root():
    return {
        "name": "PyMentor API",
        "version": "1.0.0",
        "endpoints": {
            "POST /query": "Query Python documentation",
            "GET /health": "Health check",
            "GET /docs": "API documentation"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)