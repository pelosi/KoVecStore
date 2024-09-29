import os
import time
import uuid
from typing import List, Tuple
from langchain.schema import Document
from libs.config import Config
from libs.logger import Log
from libs.json_utils import save_to_json
from libs.types.retrieval_meta_types import Chunk, Metadata, RetrievalMetadata
from context import Context
from store_metadata_repo import StoreMetadataRepo

class Retriever:
    def __init__(self, context: Context, store_metadata_repo: StoreMetadataRepo):
        self._context = context
        self._store_metadata_repo = store_metadata_repo

    def retrieve(self, query: str, top_k: int = 5, is_save: bool = True) -> RetrievalMetadata:
        """유사 문서를 검색합니다."""
        if self._context.vector_store is None or self._context.vector_store_id is None or self._context.chunked_document_ids is None:
            raise RuntimeError("인덱스가 생성되지 않았습니다.")

        step_id = Log.start("문서 검색")

        # Step 1: 벡터 스토어에서 검색 실행
        results: List[Tuple[Document, float]] = self._context.vector_store.similarity_search_with_score(query, k=top_k) # type: ignore

        # Step 2: 검색 결과를 Chunk 형식으로 변환
        chunks: List[Chunk] = []
        for doc, score in results:
            index_metadata = doc.metadata # type: ignore
            metadata: Metadata = {
                "document_id": index_metadata["document_id"], # type: ignore
                "file_name": index_metadata["file_name"], # type: ignore
                "file_type": index_metadata["file_type"], # type: ignore
                "page_number": index_metadata["page_number"], # type: ignore
                "document_date": index_metadata["document_date"], # type: ignore
                "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "source": index_metadata["source"], # type: ignore
                "author": index_metadata["author"] # type: ignore
            }

            chunk: Chunk = {
                "content": doc.page_content,
                "score": float(score),
                "score_type": "faiss_similarity",
                "metadata": metadata
            }
            chunks.append(chunk)

        # Step 3: Retrieval 객체 생성 및 반환
        retrieval_meta: RetrievalMetadata = {
            "retrieval_id": str(uuid.uuid4()),
            "store_id": self._context.vector_store_id, 
            "request": {
                "query": query,
                "options": {
                    "top_k": top_k
                }
            },
            "response": {
                "chunks": chunks
            }
        }

        if is_save:
            output_json_path = f"{Config.METADATA_RETRIEVALS_DIR}/{retrieval_meta['retrieval_id']}.json"
            os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
            save_to_json(retrieval_meta, output_json_path)
            Log.i(f"검색 결과 저장 완료: \"{retrieval_meta['retrieval_id']}\"")

            store_metadata = self._store_metadata_repo.load(self._context.vector_store_id)
            if store_metadata:
                store_metadata["retrieval_ids"].append(retrieval_meta['retrieval_id'])
                self._store_metadata_repo.save(store_metadata)

        Log.end(step_id)

        return retrieval_meta
