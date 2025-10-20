# src/rag_pipeline.py
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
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
