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