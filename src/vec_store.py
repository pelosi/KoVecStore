import os
import uuid
from typing import List, Dict, Any, Callable, Optional
from libs.json_utils import load_json
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from libs.config import Config
from libs.logger import Log
from libs.types.chunk_types import ChunkedOutput
from libs.types.index_types import IndexMetadata
from libs.types.store_meta_types import StoreMetadata
from libs.types.retrieval_meta_types import RetrievalMetadata
from ko_embeddings import KoEmbeddings
from libs.time_utils import current_timestamp
from context import Context
from store_metadata_repo import StoreMetadataRepo
from retriever import Retriever

class VecStore:
    def __init__(self, embedding: Embeddings | None = None):
        self._context = Context(embedding=self._init_embedding() if embedding is None else embedding)
        self._store_metadata_repo = StoreMetadataRepo(self._context)
        self._retriever = Retriever(self._context, self._store_metadata_repo)

    @property
    def _is_index_ready(self) -> bool:
        return all([self._context.vector_store, self._context.vector_store_id, self._context.chunked_document_ids])

    def _init_embedding(self) -> KoEmbeddings:
        """임베딩 모델을 초기화합니다."""
        step_id = Log.start("임베딩 모델 로드")
        try:
            embedding = KoEmbeddings()
            Log.end(step_id)
            return embedding
        except Exception as e:
            Log.end(step_id)
            raise RuntimeError(f"임베딩 모델 로드 실패: {e}")

    def _create_index(self, chunked_outputs: List[ChunkedOutput], document_ids: List[str] | None) -> str:
        """여러 청킹 데이터로부터 인덱스를 생성합니다."""
        step_id = Log.start("인덱스 생성")
        texts: List[str] = []
        metadatas: List[IndexMetadata] = []

        for chunked_output in chunked_outputs:
            if isinstance(chunked_output, dict):
                Log.d("ChunkedOutput")
                for chunk in chunked_output["content"]["chunks"]:
                    texts.append(chunk["text"])
                    metadatas.append({
                        "document_id": chunked_output["content"]["document_id"], # 문서 chunk의 id
                        "file_name": chunk["metadata"]["file"]["name"],
                        "file_type": "pdf",
                        "page_number": chunk["metadata"]["page"]["number"],
                        "document_date": chunk["metadata"]["file"]["time"],
                        "source": "internal",
                        "author": "",
                    })

        if document_ids is None:
            self._context.chunked_document_ids = [output["content"]["document_id"] for output in chunked_outputs] # type: ignore
        else:
            self._context.chunked_document_ids = document_ids
        Log.i(f"인덱싱 대상 문서: {self._context.chunked_document_ids}")

        vector_store_id = str(uuid.uuid4())  # 새로운 Vector Store ID 생성

        # 메타데이터 저장
        store_metadata = self._store_metadata_repo.create(vector_store_id, self._context.chunked_document_ids)
        self._store_metadata_repo.save(store_metadata)

        self._context.vector_store = FAISS.from_texts(texts=texts, embedding=self._context.embedding, metadatas=metadatas) # type: ignore
        self._context.vector_store_id = vector_store_id
        Log.i(f"인덱스 생성 완료: \"{self._context.vector_store_id}\"")
        Log.end(step_id)

        # 메타데이터 저장
        store_metadata["store_status"] = "completed"
        store_metadata["finished_at"] = current_timestamp()
        self._store_metadata_repo.save(store_metadata)

        return self._context.vector_store_id

    def create_index(self, chunk_ids: List[str]) -> str:
        chunked_outputs = [load_json(f"{Config.CHUNKED_DIR}/{chunk_id}.json") for chunk_id in chunk_ids]
        return self._create_index(chunked_outputs, chunk_ids)

    def retrieve(self, query: str, top_k: int = 5, is_save: bool = True) -> RetrievalMetadata:
        return self._retriever.retrieve(query, top_k, is_save)

    def save_index(self) -> str:
        """인덱스를 로컬 파일로 저장합니다."""
        if not self._is_index_ready:
            raise RuntimeError("인덱스가 생성되지 않아 저장할 수 없습니다.")

        index_dir = f"{Config.INDEXES_DIR}/{self._context.vector_store_id}"
        os.makedirs(index_dir, exist_ok=True)

        step_id = Log.start("인덱스 저장")
        self._context.vector_store.save_local(index_dir) # type: ignore
        self._context.is_locally_stored = True
        Log.i(f"인덱스 저장 완료: \"{self._context.vector_store_id}\"")
        Log.end(step_id)

        store_metadata = self._store_metadata_repo.load(self._context.vector_store_id) # type: ignore
        if store_metadata:
            store_metadata["is_locally_stored"] = self._context.is_locally_stored
            store_metadata["stored_at"] = current_timestamp()
            self._store_metadata_repo.save(store_metadata)

        return self._context.vector_store_id # type: ignore

    def _resolve_index_ids(self, index_ids: List[str]) -> tuple[List[str], StoreMetadata | None]:
        """로드할 실제 인덱스 ID 목록과 기존 병합 메타데이터를 반환합니다."""
        existing_merged_metadata: StoreMetadata | None = None

        if len(index_ids) == 1:
            metadata = self._store_metadata_repo.load(index_ids[0])
            if metadata is not None and len(metadata["merged_store_ids"]) > 0:
                existing_merged_metadata = metadata

        if existing_merged_metadata is None or existing_merged_metadata["is_locally_stored"] is True:
            return index_ids, existing_merged_metadata
        else:
            return existing_merged_metadata["merged_store_ids"], existing_merged_metadata

    def _load_single_index(self, index_id: str, existing_merged_metadata: StoreMetadata | None) -> FAISS | None:
        """단일 인덱스를 로컬 파일에서 로드합니다. 실패 시 None을 반환합니다."""
        store_metadata = self._store_metadata_repo.load(index_id) if existing_merged_metadata is None or index_id != existing_merged_metadata["store_id"] else existing_merged_metadata

        if store_metadata is None or store_metadata["store_status"] != "completed":
            Log.e(f"인덱스 메타데이터가 없거나 완료되지 않음: \"{index_id}\"")
            return None

        index_path = f"{Config.INDEXES_DIR}/{index_id}"
        if not os.path.exists(index_path):
            store_metadata["store_status"] = "missing" if len(store_metadata["retrieval_ids"]) > 0 else "orphaned"
            self._store_metadata_repo.save(store_metadata)
            Log.e(f"인덱스 로드 실패: \"{index_id}\"")
            return None

        loaded_store: FAISS = FAISS.load_local(
            index_path,
            embeddings=self._context.embedding,
            allow_dangerous_deserialization=True)

        if self._context.chunked_document_ids is not None:
            self._context.chunked_document_ids.extend(store_metadata["chunked_document_ids"])

        Log.i(f"인덱스 로드 완료: \"{index_id}\"")
        return loaded_store

    def _finalize_merged_context(self, loaded_store_ids: List[str], existing_merged_metadata: StoreMetadata | None) -> None:
        """병합된 인덱스의 컨텍스트와 메타데이터를 최종 설정합니다."""
        if len(loaded_store_ids) > 1:
            if existing_merged_metadata is None:
                self._context.vector_store_id = str(uuid.uuid4()) # 신규 발급
                Log.i(f"다중 인덱스 병합 완료. 신규 벡터 스토어 ID: \"{self._context.vector_store_id}\"")

                # 메타데이터 저장
                if self._context.chunked_document_ids:
                    store_metadata = self._store_metadata_repo.create(self._context.vector_store_id, self._context.chunked_document_ids)
                    store_metadata["merged_store_ids"] = loaded_store_ids
                    store_metadata["store_status"] = "completed"
                    store_metadata["finished_at"] = current_timestamp()
                    self._store_metadata_repo.save(store_metadata)
            else:
                self._context.vector_store_id = existing_merged_metadata["store_id"]
                Log.i(f"다중 인덱스 병합 완료. 기존 벡터 스토어 ID: \"{self._context.vector_store_id}\"")

            self._context.merged_store_ids = loaded_store_ids
        elif len(loaded_store_ids) == 1:
            self._context.vector_store_id = loaded_store_ids[0]
            self._context.merged_store_ids = existing_merged_metadata["merged_store_ids"] if existing_merged_metadata else []

    def load_index(self, index_ids: List[str]) -> str | None:
        """로컬 파일에서 인덱스를 로드합니다."""
        step_id = Log.start("인덱스 로드")

        resolved_ids, existing_merged_metadata = self._resolve_index_ids(index_ids)

        combined_store: FAISS | None = None
        loaded_store_ids: List[str] = []

        for index_id in resolved_ids:
            loaded_store = self._load_single_index(index_id, existing_merged_metadata)
            if loaded_store is None:
                continue

            if combined_store is None:
                combined_store = loaded_store
                self._context.is_locally_stored = True
                self._context.merged_store_ids = []
                self._context.chunked_document_ids = []
            else:
                combined_store.merge_from(loaded_store)
                self._context.is_locally_stored = False

            self._context.vector_store = combined_store
            loaded_store_ids.append(index_id)

        self._finalize_merged_context(loaded_store_ids, existing_merged_metadata)

        Log.end(step_id)
        return self._context.vector_store_id

    def delete_index(self, index_ids: List[str]) -> None:
        """인덱스 파일을 삭제합니다."""
        step_id = Log.start("인덱스 삭제")
        for index_id in index_ids:
            index_path = f"{Config.INDEXES_DIR}/{index_id}"
            if os.path.exists(index_path):
                for file in os.listdir(index_path):
                    os.remove(os.path.join(index_path, file))
                os.rmdir(index_path)
                Log.i(f"인덱스 삭제 완료: \"{index_id}\"")
            if self._context.vector_store_id == index_id:
                self._context.is_locally_stored = False

            self._store_metadata_repo.delete(index_id)

        Log.end(step_id)

    def clear(self) -> None:
        """메모리의 벡터 스토어를 초기화합니다."""
        step_id = Log.start("벡터 스토어 초기화")
        self._context.clear()
        Log.i("벡터 스토어 초기화 완료")
        Log.end(step_id)

    def get_status(self) -> Dict[str, Any]:
        status: Dict[str, Any] = {
            "Vector Store ID": self._context.vector_store_id or 'Not set',
            "Vector Store Loaded": 'Yes' if self._context.vector_store else 'No',
            "Locally Stored": self._context.is_locally_stored,
            "Merged Store IDs": f"Count={len(self._context.merged_store_ids) if self._context.merged_store_ids else 0}, IDs={self._context.merged_store_ids}",
            "Chunked Documents": f"Count={len(self._context.chunked_document_ids) if self._context.chunked_document_ids else 0}, IDs={self._context.chunked_document_ids}",
            "Embedding Initialized": 'Yes' if self._context.embedding else 'No'
        }

        return status

    def batch_create_and_save(self, chunk_ids: List[str], callback: Optional[Callable[[str, str, int], None]] = None) -> List[str]:
        """여러 문서에 대해 인덱스를 생성 및 저장하는 배치 처리"""
        step_id = Log.start("배치 인덱싱 및 저장")

        total_count = len(chunk_ids)
        vector_store_ids: List[str] = []

        if callback:
            callback("batch_process", "started", 0)  # 시작 시 0%

        for i, chunk_id in enumerate(chunk_ids, start=1):
            self.create_index([chunk_id])
            vector_store_ids.append(self.save_index())

            # 진행 상황 계산 (i번째 작업 완료 후 진행률 업데이트)
            progress = int((i / total_count) * 100)
            if callback:
                callback(chunk_id, "in_progress", progress)

        Log.i(f"인덱스 생성 및 저장 완료: {vector_store_ids}")
        self.clear()
        Log.end(step_id)

        if callback:
            callback("batch_process", "completed", 100)  # 완료 시 100%

        return vector_store_ids

    def list_stored_index_ids(self) -> List[str]:
        """로컬에 저장된 인덱스 ID 목록을 반환합니다."""
        index_ids: List[str] = []

        for filename in os.listdir(Config.METADATA_INDEXES_DIR):
            if filename.endswith(".json"):
                store_metadata: StoreMetadata = load_json(os.path.join(Config.METADATA_INDEXES_DIR, filename))
                if (
                    store_metadata["store_status"] == "completed"
                    and store_metadata["is_locally_stored"] is True
                    and len(store_metadata["merged_store_ids"]) == 0
                ):
                    store_id = store_metadata["store_id"]
                    store_dir = os.path.join(Config.INDEXES_DIR, store_id)

                    if os.path.isdir(store_dir):
                        index_ids.append(store_id)
                    else:
                        Log.w(f"store_id {store_id}의 디렉토리가 존재하지 않음: {store_dir}")

        return index_ids
