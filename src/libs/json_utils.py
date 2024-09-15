import json
from typing import Any

def load_json(file_path: str) -> Any:
    pdf_data: Any
    with open(file_path, "r", encoding="utf-8") as file:
        pdf_data = json.load(file)
    return pdf_data

def save_to_json(data: Any, file_path: str) -> None:
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4, sort_keys=False)
