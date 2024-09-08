from typing import TypedDict

class IndexMetadata(TypedDict):
    document_id: str
    file_name: str
    file_type: str
    page_number: int
    document_date: str
    source: str
    author: str