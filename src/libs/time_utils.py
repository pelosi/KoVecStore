import time

def current_timestamp() -> str:
    """현재 UTC 타임스탬프 반환"""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())