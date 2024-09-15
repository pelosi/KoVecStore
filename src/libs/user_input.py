from typing import List
import ast

def get_user_input(prompt: str) -> str:
    """사용자 입력을 받는 함수"""
    return input(prompt).strip()

def get_user_input_ids(prompt: str) -> List[str]:
    """사용자 입력을 받아 UUID 리스트로 변환하는 함수"""
    user_input = get_user_input(prompt)

    # 리스트 형태의 입력을 처리
    if user_input.startswith("[") and user_input.endswith("]"):
        try:
            parsed_list = ast.literal_eval(user_input)  # 문자열을 리스트로 변환
            if isinstance(parsed_list, list) and all(isinstance(item, str) for item in parsed_list): # type: ignore
                return [id.strip() for id in parsed_list] # type: ignore
        except (SyntaxError, ValueError):
            pass  # 쉼표 구분 파싱으로 대체

    # 쉼표로 구분된 입력 처리
    return [id.strip() for id in user_input.split(",") if id.strip()]