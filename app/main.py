# app/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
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

@app.get("/", include_in_schema=False)
async def root():
    # Try multiple paths to find index.html
    paths = [
        "static/index.html",
        "index.html",
        "app/static/index.html",
        "./static/index.html"
    ]
    
    for path in paths:
        if os.path.exists(path):
            return FileResponse(path, media_type="text/html")
    
    return {
        "error": "index.html not found",
        "searched_paths": paths,
        "current_dir": os.getcwd()
    }

# Serve static files (CSS, JS, etc.)
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse("static/favicon.ico", status_code=204) if os.path.exists("static/favicon.ico") else {"status": "no favicon"}

@app.get("/docs-ui")
async def api_docs():
    return {
        "name": "PyMentor API",
        "version": "1.0.0",
        "endpoints": {
            "POST /query": "Query Python documentation",
            "GET /health": "Health check",
            "GET /api/docs": "API documentation"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)