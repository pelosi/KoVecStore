from typing import List, Optional
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings

class Context:
    def __init__(self, embedding: Embeddings):
        self.embedding = embedding
        self.vector_store: Optional[FAISS] = None
        self.vector_store_id: Optional[str] = None
        self.is_locally_stored: bool = False
        self.merged_store_ids: Optional[List[str]] = None
        self.chunked_document_ids: Optional[List[str]] = None

    def clear(self):
        self.vector_store = None
        self.vector_store_id = None
        self.is_locally_stored = False
        self.merged_store_ids = None
        self.chunked_document_ids = None