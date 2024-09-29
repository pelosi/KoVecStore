# 실행 방법: $ CUDA_VISIBLE_DEVICES=0,1 python src/main.py 

from typing import Dict, Any, List
from dotenv import load_dotenv # type: ignore
from libs.user_input import get_user_input, get_user_input_ids
from vec_store import VecStore

# 환경 변수 로드
load_dotenv()

def main():
    vec_store = VecStore()  # 프로그램 시작 시 VecStore 인스턴스 생성

    while True:
        print("\n메뉴를 선택하세요:")
        print("1. 인덱스 생성")
        print("2. 검색 수행")
        print("3. 인덱스 파일 저장")
        print("4. 인덱스 파일 로드")
        print("5. 인덱스 파일 삭제")
        print("6. 인덱스 파일 조회")
        print("7. 인덱스 배치 생성 및 저장")
        print("8. 인덱스 상태 조회")
        print("9. 인덱스 초기화")
        print("0. 프로그램 종료")

        menu_choice = get_user_input("메뉴 번호를 입력하세요: ")
        print("")

        if menu_choice == "0":
            print("프로그램을 종료합니다.")
            break

        try:
            if menu_choice == "1":
                chunk_ids = get_user_input_ids("하나 이상의 청크 문서 ID를 입력하세요 (쉼표로 구분): ")
                vec_store.create_index(chunk_ids)

            elif menu_choice == "2":
                query = get_user_input("검색 쿼리를 입력하세요: ")
                top_k = int(get_user_input("Top-K 개수를 입력하세요: "))

                vec_store.retrieve(query=query, top_k=top_k)

            elif menu_choice == "3":
                vec_store.save_index()

            elif menu_choice == "4":
                index_ids = get_user_input_ids("하나 이상의 인덱스 ID를 입력하세요 (쉼표로 구분): ")
                vec_store.load_index(index_ids)

            elif menu_choice == "5":
                index_ids = get_user_input_ids("하나 이상의 삭제할 인덱스 ID를 입력하세요 (쉼표로 구분): ")
                vec_store.delete_index(index_ids)

            elif menu_choice == "6":
                index_ids: List[str] = vec_store.list_stored_index_ids()
                print(f"Count={len(index_ids) if index_ids else 0}, IDs={index_ids}")

            elif menu_choice == "7":
                chunk_ids = get_user_input_ids("하나 이상의 청크 문서 ID를 입력하세요 (쉼표로 구분): ")
                vec_store.batch_create_and_save(chunk_ids)

            elif menu_choice == "8":
                status: Dict[str, Any] = vec_store.get_status()
                print("\n".join(f"{key}: {value}" for key, value in status.items()))

            elif menu_choice == "9":
                vec_store.clear()

        except Exception as e:
            print(f"오류가 발생했습니다: {e}")

if __name__ == "__main__":
    main()
