# PyMentor - AI-Powered Python Documentation Q&A

A Retrieval-Augmented Generation (RAG) system for intelligent Python documentation querying using OpenAI's GPT and embeddings.

## 🎯 Features

- **RAG Pipeline**: Combines document retrieval with LLM responses
- **FAISS Indexing**: Fast similarity search over embedded documents
- **OpenAI Integration**: Uses GPT-4o-mini for chat and text-embedding-3-small for embeddings
- **FastAPI**: RESTful API for easy integration
- **Automatic Chunking**: Smart document segmentation with overlap

## 📋 Prerequisites

- Python 3.10+
- OpenAI API key
- pip or conda

## 🚀 Installation

### 1. Clone and Setup

```bash
mkdir PyMentor && cd PyMentor
git clone <your-repo> .
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your-api-key-here
```

### 5. Prepare Documentation

Place Python documentation files in `data/python_docs/`:
- `.py` files (source code)
- `.md` files (markdown documentation)
- `.rst` files (reStructuredText)
- `.txt` files (text files)

Example structure:
```
data/python_docs/
├── standard_library/
│   ├── os.md
│   ├── sys.md
│   └── collections.md
├── tutorials/
│   └── decorators.md
└── guides/
    └── asyncio_guide.md
```

## 📚 Usage

### Step 1: Ingest Documents

```bash
python -m src.ingest data/python_docs embeddings/faiss_index
```

This will:
- Scan all documentation files
- Split into chunks (1000 tokens, 200 overlap)
- Generate OpenAI embeddings
- Build FAISS index
- Save index and metadata

Output:
```
🔍 Scanning for documents...
📚 Found 50 files
📖 Chunked into 2847 segments
🧠 Generating embeddings...
✅ Created FAISS index with 2847 vectors
💾 Saved index and metadata
```

### Step 2: Start the API Server

```bash
uvicorn app.main:app --reload
```

Server will start at `http://localhost:8000`

### Step 3: Query Documentation

#### Using curl:
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How do I use list comprehensions in Python?",
    "top_k": 5
  }'
```

#### Using Python:
```python
import requests

response = requests.post(
    "http://localhost:8000/query",
    json={
        "question": "Explain decorators in Python",
        "top_k": 5
    }
)

result = response.json()
print(result["answer"])
print("Sources:", result["sources"])
```

#### Using OpenAPI UI:
Navigate to `http://localhost:8000/docs` for interactive Swagger UI

## 📖 API Endpoints

### POST /query
Query Python documentation with RAG

**Request:**
```json
{
  "question": "Your question here",
  "top_k": 5
}
```

**Response:**
```json
{
  "question": "How do decorators work?",
  "answer": "Detailed answer from GPT based on retrieved docs...",
  "sources": ["data/python_docs/decorators.md", ...]
}
```

### GET /health
Health check for the API

**Response:**
```json
{
  "status": "healthy",
  "pipeline_initialized": true
}
```

### GET /
Information about the API

## 🏗️ Project Structure

```
PyMentor/
├── data/
│   └── python_docs/               # Your documentation files
├── embeddings/
│   └── faiss_index/               # Generated FAISS index
│       ├── faiss.index
│       └── metadata.pkl
├── src/
│   ├── ingest.py                  # Document ingestion
│   ├── retriever.py               # FAISS retrieval
│   ├── rag_pipeline.py            # RAG chain
│   ├── llm_config.py              # Configuration
│   └── utils.py                   # Utilities
├── app/
│   └── main.py                    # FastAPI application
├── requirements.txt
├── .env                           # Environment variables
└── README.md
```

## ⚙️ Configuration

Edit `src/llm_config.py` to customize:

```python
# LLM Configuration
EMBEDDING_MODEL = "text-embedding-3-small"  # Embedding model
CHAT_MODEL = "gpt-4o-mini"                  # Chat model
MAX_TOKENS = 2048                           # Max response tokens
TEMPERATURE = 0.7                           # Creativity (0-1)

# RAG Configuration
CHUNK_SIZE = 1000                           # Characters per chunk
CHUNK_OVERLAP = 200                         # Overlap between chunks
TOP_K_RETRIEVAL = 5                         # Documents to retrieve
```

## 🔧 Troubleshooting

### FAISS Index Not Found
```
Error: FAISS index not found
Solution: Run the ingest script first
```

### OpenAI API Key Error
```
Error: OPENAI_API_KEY not found
Solution: Create .env file with your API key
```

### Out of Memory
```
Solution: Reduce CHUNK_SIZE or process docs in batches
```

### Slow Retrieval
```
Solution: Use text-embedding-3-small (faster) instead of large
```

## 💡 Example Queries

```python
queries = [
    "How do I write a Python decorator?",
    "Explain async/await in Python",
    "What's the difference between list and tuple?",
    "How do I handle exceptions in Python?",
    "Show me an example of context managers",
]
```

## 🎓 Advanced Usage

### Custom Document Processing

Edit `src/ingest.py`:
```python
def ingest_documents(self) -> tuple:
    # Add preprocessing logic
    for file_path in files:
        content = read_file_content(file_path)
        # Custom filtering/cleaning
        filtered_content = self.preprocess(content)
        chunks = self.text_splitter.split_text(filtered_content)
```

### Streaming Responses

Modify `app/main.py` to use streaming:
```python
from langchain.callbacks import StreamingStdOutCallbackHandler

response = self.llm.invoke(
    messages,
    callbacks=[StreamingStdOutCallbackHandler()]
)
```

## 📊 Performance Tips

- Use `text-embedding-3-small` for faster embeddings
- Increase `top_k` for more context but slower responses
- Adjust `CHUNK_SIZE` based on your documentation style
- Use CPU FAISS for small indexes, GPU for large ones

## 🔐 Security

- Never commit `.env` files
- Rotate API keys regularly
- Use minimal necessary OpenAI API permissions
- Consider rate limiting in production

## 📝 License

MIT License - Feel free to use and modify

## 🤝 Contributing

Contributions welcome! Please ensure proper error handling and documentation.

## 📞 Support

For issues, check:
1. `.env` file configuration
2. OpenAI API quota and limits
3. File permissions in `data/` directory
4. FAISS index generation logs