# KoVecStore

FAISS-GPU 기반 벡터 인덱스 빌드·병합·검색 엔진입니다. RAG 파이프라인에서 청킹된 문서를 GPU 가속 임베딩(BGE-M3-KO)으로 벡터화하고, FAISS 인덱스로 구축하여 유사도 기반 검색을 수행합니다.

## 프로젝트 개요

RAG 시스템의 벡터 검색 계층을 직접 설계·구현한 프로젝트입니다. 다음 기술적 과제를 해결했습니다:

- **GPU 가속 벡터 인덱싱** — CUDA 기반 임베딩 추론과 FAISS-GPU 인덱스 빌드로 벡터화 파이프라인 구축
- **메모리 효율적 배치 처리** — 대량 문서 인덱싱 시 GPU 메모리 관리 및 배치 사이즈 튜닝
- **인덱스 병합 최적화** — 다수 인덱스를 FAISS `merge_from()`으로 O(1) 병합하여 통합 검색 지원
- **인덱스 라이프사이클 관리** — 상태 머신 기반 메타데이터로 인덱스 생성·저장·로드·삭제·병합 전 과정 추적

## 기술 스택

| 기술 | 역할 및 선택 이유 |
|------|-----------------|
| **FAISS** (faiss-gpu) | Meta의 C++ 벡터 유사도 검색 라이브러리. 내부적으로 BLAS 행렬 연산, SIMD 벡터화, OpenMP 멀티스레딩을 활용하며 CUDA GPU 가속을 지원. 대규모 벡터 인덱스의 고속 유사도 검색에 적합 |
| **PyTorch** (CUDA) | GPU 가속 텐서 연산 프레임워크. 임베딩 모델 추론 시 CUDA 디바이스 관리 및 메모리 할당 제어에 활용 |
| **SentenceTransformers** | Transformer 기반 임베딩 모델 추론 프레임워크. BGE-M3-KO 모델의 배치 인코딩 및 GPU 배치 처리 지원 |
| **LangChain** | 벡터스토어 인터페이스 추상화. FAISS 인덱스의 생성·저장·로드·병합·검색을 통합 인터페이스로 제공 |
| **BGE-M3-KO** | 한국어 특화 768차원 임베딩 모델. Dense retrieval 및 유사도 검색에 최적화 |

## 핵심 구현

### GPU 가속 임베딩 파이프라인

`KoEmbeddings` 클래스에서 CUDA 가용 여부를 런타임에 감지하고, GPU/CPU 조건부 배치를 수행합니다.

```python
# 런타임 CUDA 진단 — 디바이스 수, 이름, 현재 디바이스 로깅
SentenceTransformer(model_name, device="cuda" if torch.cuda.is_available() else "cpu")
```

- **싱글턴 모델 로딩** — 클래스 변수(`_model`)로 임베딩 모델을 1회만 로드하여 GPU 메모리 중복 할당 방지
- **배치 인코딩** — `embed_documents()`에서 `batch_size=8`로 GPU 메모리 사용량과 처리량의 균형 조정
- **단건 추론 최적화** — `embed_query()`는 단일 쿼리를 배치 없이 직접 인코딩하여 추론 지연 최소화
- **멀티 GPU 지원** — `CUDA_VISIBLE_DEVICES` 환경변수로 사용 GPU 지정

### 인덱스 병합 전략

다수의 독립 FAISS 인덱스를 메모리상에서 효율적으로 통합합니다.

```python
# FAISS merge_from()으로 인덱스 재빌드 없이 O(1) 병합
combined_store.merge_from(loaded_store)
```

- 병합된 인덱스의 구성 이력(`merged_store_ids`)을 메타데이터로 추적
- 이미 병합된 인덱스의 중복 병합을 방지하는 검증 로직 구현

### 배치 인덱싱과 메모리 관리

대량 문서를 일괄 인덱싱할 때 GPU 메모리 누수를 방지합니다.

```python
for chunk_id in chunk_ids:
    self.create_index([chunk_id])       # 인덱스 생성 (GPU 임베딩 추론)
    vector_store_ids.append(self.save_index())  # 디스크 영속화
    self.clear()                        # GPU 메모리 및 벡터스토어 참조 해제
    callback(chunk_id, "in_progress", progress)  # 진행률 콜백
```

- 각 iteration마다 `clear()`로 벡터스토어 참조를 명시적으로 해제하여 GC가 GPU 메모리를 회수할 수 있도록 설계
- 콜백 기반 진행률 추적으로 대량 배치 작업의 모니터링 지원

## 아키텍처

```
VecStore (인덱스 라이프사이클)
├── Context (런타임 상태 컨테이너)
│   ├── embedding: KoEmbeddings (GPU 임베딩 모델)
│   ├── vector_store: FAISS (벡터 인덱스)
│   └── 상태 플래그 (store_id, is_locally_stored, merged_store_ids)
├── Retriever (유사도 검색 실행)
│   └── similarity_search_with_score → Top-K 결과 + 점수
└── StoreMetadataRepo (메타데이터 영속화)
    └── JSON 기반 인덱스·검색 이력 CRUD
```

**설계 원칙:**

- **계층 분리** — 인덱스 관리(VecStore), 검색(Retriever), 상태(Context), 영속화(MetadataRepo)를 독립 모듈로 분리
- **의존성 주입** — `VecStore` 생성 시 임베딩 구현체를 외부에서 주입 가능 (모델 교체·테스트 용이)
- **상태 머신 기반 라이프사이클** — 인덱스 상태를 `pending → completed → missing/orphaned/failed`로 관리하여 비정상 종료·파일 유실 등 엣지 케이스 대응
- **타입 안전성** — `TypedDict` + `Literal` 기반 8개 커스텀 타입으로 인덱스·검색 메타데이터의 구조적 정합성 보장

## 데이터 파이프라인

```
[청킹된 문서 JSON] → [GPU 임베딩 벡터화] → [FAISS 인덱스 빌드] → [인덱스 저장] → [유사도 검색]
        ↓                    ↓                    ↓                  ↓              ↓
   청크 텍스트,         BGE-M3-KO            벡터 인덱스,         로컬 파일       Top-K 결과,
   메타데이터          CUDA GPU 추론        메타데이터 생성       영속화          점수, 메타데이터
```

## 프로젝트 구조

```
KoVecStore/
├── src/
│   ├── main.py                    # CLI 엔트리포인트
│   ├── vec_store.py               # 벡터 인덱스 빌드·저장·로드·병합·배치 처리
│   ├── retriever.py               # 유사도 검색 및 결과 메타데이터 생성
│   ├── context.py                 # 벡터스토어 런타임 컨텍스트
│   ├── store_metadata_repo.py     # 인덱스 메타데이터 CRUD
│   ├── ko_embeddings.py           # BGE-M3-KO GPU 임베딩 래퍼
│   └── libs/
│       ├── config.py              # 환경 설정 (.env 기반)
│       ├── logger.py              # 성능 측정 로거
│       ├── json_utils.py          # JSON 유틸리티
│       ├── time_utils.py          # 타임스탬프 유틸리티
│       ├── user_input.py          # CLI 입력 처리
│       └── types/
│           ├── chunk_types.py     # 청크 데이터 타입 정의
│           ├── index_types.py     # 인덱스 메타데이터 타입 정의
│           ├── retrieval_meta_types.py  # 검색 결과 타입 정의
│           └── store_meta_types.py     # 스토어 메타데이터 타입 정의
└── README.md
```

## 출력 구조

```
metadata/
├── indexes/
│   └── {store_id}.json            # 인덱스별 메타데이터 (상태, 병합 이력, 검색 이력)
└── retrievals/
    └── {retrieval_id}.json        # 검색 결과별 메타데이터

indexes/
└── {store_id}/                    # 인덱스별 FAISS 바이너리
    ├── index.faiss                # 벡터 데이터
    └── index.pkl                  # 메타데이터·설정
```
