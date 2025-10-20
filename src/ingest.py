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
