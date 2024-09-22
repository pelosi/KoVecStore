from langchain.embeddings.base import Embeddings
from sentence_transformers import SentenceTransformer # type: ignore
import torch
from libs.logger import Log

class KoEmbeddings(Embeddings):
    _model = None

    def __init__(self):
        try:
            Log.d(f"CUDA 사용 가능: {torch.cuda.is_available()}")
            Log.d(f"CUDA 장치 수: {torch.cuda.device_count()}")
            Log.d(f"현재 CUDA 장치: {torch.cuda.current_device()}")
            Log.d(f"CUDA 장치 이름: {torch.cuda.get_device_name(torch.cuda.current_device())}")

            self._model_name: str = "dragonkue/bge-m3-ko"
            if KoEmbeddings._model is None:
                KoEmbeddings._model = SentenceTransformer(self._model_name, device="cuda" if torch.cuda.is_available() else "cpu") # type: ignore
        except Exception as e:
            raise RuntimeError(f"모델 로드 실패: {e}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]: # type: ignore
        embeddings = KoEmbeddings._model.encode(texts, batch_size=8) # type: ignore
        return embeddings.tolist()   # type: ignore

    def embed_query(self, text: str) -> list[float]: # type: ignore
        embedding = KoEmbeddings._model.encode([text]) # type: ignore
        return embedding[0].tolist() # type: ignore

    def get_model_name(self) -> str:
        return self._model_name
