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
