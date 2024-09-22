import os
import json
from typing import List
from libs.config import Config
from libs.logger import Log
from libs.types.store_meta_types import StoreMetadata
from libs.time_utils import current_timestamp
from context import Context

class StoreMetadataRepo:
    def __init__(self, context: Context):
        self._context = context

    def create(self, vector_store_id: str, chunked_document_ids: List[str]) -> StoreMetadata:
        """벡터 스토어의 기본 메타데이터를 생성"""
        store_metadata: StoreMetadata = {
            "store_id": vector_store_id,
            "merged_store_ids": [],
            "chunked_document_ids": chunked_document_ids,
            "embedding_model_name": getattr(self._context.embedding, "get_model_name", lambda: None)(),
            "store_name": "faiss",
            "store_status": "pending",
            "is_locally_stored": self._context.is_locally_stored,
            "error_message": None,
            "started_at": current_timestamp(),
            "finished_at": None,
            "stored_at": None,
            "retrieval_ids": []
        }
        return store_metadata

    def save(self, store_metadata: StoreMetadata):
        """스토어 메타데이터를 JSON 파일로 저장"""
        path = os.path.join(Config.METADATA_INDEXES_DIR, f"{store_metadata["store_id"]}.json")

        with open(path, "w", encoding="utf-8") as f:
            json.dump(store_metadata, f, ensure_ascii=False, indent=4)

        Log.v(f"스토어 메타데이터 저장 완료: {store_metadata}")

    def load(self, store_id: str) -> StoreMetadata | None:
        """스토어 메타데이터를 JSON 파일에서 로드"""
        path = os.path.join(Config.METADATA_INDEXES_DIR, f"{store_id}.json")

        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                store_metadata: StoreMetadata = json.load(f)

            Log.v(f"스토어 메타데이터 로드 완료: {store_metadata}")
            return store_metadata
        else:
            Log.e(f"파일이 존재하지 않습니다", f"metadata_filepath: \"{path}\"")

    def delete(self, store_id: str):
        """스토어 메타데이터 JSON 파일을 삭제"""
        path = os.path.join(Config.METADATA_INDEXES_DIR, f"{store_id}.json")

        if os.path.exists(path):
            os.remove(path)
            Log.v(f"스토어 메타데이터 삭제 완료: \"{store_id}\"")
