from typing import TypedDict, List

class SplitOptions(TypedDict):
    chunk_size: int
    chunk_overlap: int
    separators: List[str]
    cross_page_overlap: bool

class Metadata(TypedDict):
    input_file: str
    parsed_document_id: str
    split_options: SplitOptions

class FileMetadata(TypedDict):
    name: str
    time: str

class PageChunkMetadata(TypedDict):
    index: int
    offset: int
    length: int
    is_last: bool

class PageMetadata(TypedDict):
    number: int
    chunk: PageChunkMetadata

class ChunkMetadata(TypedDict):
    file: FileMetadata
    page: PageMetadata
    
class Chunk(TypedDict):
    text: str
    metadata: ChunkMetadata

class ChunkedContent(TypedDict):
    document_id: str
    chunks: List[Chunk]

class ChunkedOutput(TypedDict):
    metadata: Metadata
    content: ChunkedContent