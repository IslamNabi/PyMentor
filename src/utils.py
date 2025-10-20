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
