import os
from dotenv import load_dotenv # type: ignore
from libs.logger import Log

load_dotenv()

class Config:
    Log.set_log_file()
    Log.set_console_output(False)

    """ 환경 설정 로드 """
    UPLOAD_DIR = os.getenv("UPLOADED_DOCUMENTS_PATH", "operations/docs/uploaded")
    PARSED_DIR = os.getenv("PARSED_DOCUMENTS_PATH", "operations/docs/parsed")
    CHUNKED_DIR = os.getenv("CHUNKED_DOCUMENTS_PATH", "operations/docs/chunked")
    INDEXES_DIR = os.getenv("INDEXES_PATH", "operations/indexes")
    
    METADATA_DIR = os.getenv("METADATA_PATH", "operations/metadata")
    METADATA_UPLOADED_DIR = os.path.join(METADATA_DIR, "uploaded")
    METADATA_PARSED_DIR = os.path.join(METADATA_DIR, "parsed")
    METADATA_CHUNKED_DIR = os.path.join(METADATA_DIR, "chunked")
    METADATA_INDEXES_DIR = os.path.join(METADATA_DIR, "indexes")
    METADATA_RETRIEVALS_DIR = os.path.join(METADATA_DIR, "retrievals")
    METADATA_ANSWERS_DIR = os.path.join(METADATA_DIR, "answers")

    @classmethod
    def ensure_directories(cls):
        """ 설정된 모든 디렉토리가 없으면 자동 생성 """
        directories = [
            cls.UPLOAD_DIR,
            cls.PARSED_DIR,
            cls.CHUNKED_DIR,
            cls.INDEXES_DIR,
            cls.METADATA_DIR,
            cls.METADATA_UPLOADED_DIR,
            cls.METADATA_PARSED_DIR,
            cls.METADATA_CHUNKED_DIR,
            cls.METADATA_INDEXES_DIR, 
            cls.METADATA_RETRIEVALS_DIR, 
            cls.METADATA_ANSWERS_DIR, 
        ]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)

Config.ensure_directories()
