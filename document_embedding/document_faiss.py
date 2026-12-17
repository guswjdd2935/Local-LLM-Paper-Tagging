# ============================================================
# main_document_search.py
# 기존 TaxonomySearchEngine은 수정하지 않고,
# title + abstract 전체 문서 query로 FAISS 계층 검색 수행
# ============================================================

import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
import torch

from .search_space import (
    TaxonomySearchEngine,
    print_search_results,
)

# ============================================================
# 1. 경로 설정
# ============================================================

INDEX_DIR = Path("dataset/search_space")

PAPER_PATH = Path("dataset/raw_data_en_tag.xlsx")

OUTPUT_PATH = Path("./document_taxonomy_results.csv")


# ============================================================
# 2. 입력 데이터 컬럼명
# ============================================================

TITLE_COLUMN = "title"
ABSTRACT_COLUMN = "abstract"


# ============================================================
# 3. 검색 설정
# ============================================================

NODE_TOP_K = 5
FAISS_TOP_K_PER_PART = 100
MINIMUM_SIMILARITY = None

# 전체 문서 query는 taxonomy label과 exact match될 일이 거의 없으므로 0 권장
EXACT_MATCH_BONUS = 0.0


# ============================================================
# 4. 전처리 설정
# ============================================================

REMOVE_COMMON_RESEARCH_PHRASES = True
REMOVE_SPECIAL_CHARS = True
LOWERCASE = True

# TaxonomySearchEngine.make_query_parts()는 "/" 기준으로 query를 나누므로,
# 전체 문서를 하나의 query로 검색하려면 slash를 공백으로 바꾸는 것이 안전함.
REPLACE_SLASH_WITH_SPACE = True


PAPER_COMMON_PHRASES = [
    # 논문 일반 표현
    "this paper",
    "in this paper",
    "this article",
    "in this article",
    "this study",
    "in this study",
    "this work",
    "in this work",
    "this research",
    "in this research",
    "our paper",
    "our study",
    "our work",
    # 저자 행동 표현
    "we propose",
    "we proposed",
    "we present",
    "we presented",
    "we introduce",
    "we introduced",
    "we develop",
    "we developed",
    "we investigate",
    "we investigated",
    "we demonstrate",
    "we demonstrated",
    "we show",
    "we evaluate",
    "we analyze",
    "we examine",
    "we consider",
    "we address",
    # 연구 일반 표현
    "proposed method",
    "proposed approach",
    "proposed model",
    "proposed framework",
    "proposed algorithm",
    "experimental results",
    "extensive experiments",
    "results show",
    "results demonstrate",
    "the results",
    "the proposed",
    "state of the art",
    "state-of-the-art",
    "significant improvement",
    "high performance",
    "better performance",
    "existing methods",
    "previous methods",
    "recent years",
    "many studies",
]


# ============================================================
# 5. Text preprocessing
# ============================================================


def is_empty(value):
    if value is None:
        return True

    try:
        if pd.isna(value):
            return True
    except TypeError:
        pass

    return False


def clean_paper_text(value):
    """
    title / abstract 전처리.
    - unicode 정규화
    - lowercase
    - slash 제거
    - 특수문자 제거
    - 중복 공백 제거
    """

    if is_empty(value):
        return ""

    text = str(value)
    text = unicodedata.normalize("NFKC", text)

    if LOWERCASE:
        text = text.lower()

    text = re.sub(
        r"[\n\r\t]+",
        " ",
        text,
    )

    if REPLACE_SLASH_WITH_SPACE:
        text = text.replace("/", " ")

    if REMOVE_SPECIAL_CHARS:
        # 영어, 숫자, 한글, 공백, hyphen만 유지
        text = re.sub(
            r"[^a-zA-Z0-9가-힣\s\-]",
            " ",
            text,
        )

    # hyphen 주변 공백 정리
    text = re.sub(
        r"\s*-\s*",
        "-",
        text,
    )

    # 중복 공백 제거
    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    return text


def remove_common_research_phrases(text):
    """
    논문에 자주 등장하지만 태깅에 불필요한 표현 제거.
    """

    text = clean_paper_text(text)

    if not text:
        return ""

    phrases = sorted(
        PAPER_COMMON_PHRASES,
        key=len,
        reverse=True,
    )

    for phrase in phrases:
        phrase = clean_paper_text(phrase)

        if not phrase:
            continue

        text = re.sub(
            r"\b{}\b".format(re.escape(phrase)),
            " ",
            text,
        )

    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    return text


def preprocess_title_abstract(title, abstract):
    """
    title과 abstract를 각각 전처리한 뒤 하나의 document query로 결합.
    """

    if REMOVE_COMMON_RESEARCH_PHRASES:
        clean_title = remove_common_research_phrases(title)
        clean_abstract = remove_common_research_phrases(abstract)
    else:
        clean_title = clean_paper_text(title)
        clean_abstract = clean_paper_text(abstract)

    document_query = "{} {}".format(
        clean_title,
        clean_abstract,
    )

    document_query = re.sub(
        r"\s+",
        " ",
        document_query,
    ).strip()

    return {
        "clean_title": clean_title,
        "clean_abstract": clean_abstract,
        "document_query": document_query,
    }


# ============================================================
# 6. 모델 파라미터 확인
# ============================================================


def get_model_parameter_summary(engine):
    total_params = sum(parameter.numel() for parameter in engine.model.parameters())

    trainable_params = sum(
        parameter.numel() for parameter in engine.model.parameters() if parameter.requires_grad
    )

    non_trainable_params = total_params - trainable_params

    parameter_memory_mb = total_params * 4 / (1024**2)

    summary = {
        "model_name": engine.config.get("model_name"),
        "device": str(engine.device),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "non_trainable_parameters": non_trainable_params,
        "parameter_memory_mb_float32": parameter_memory_mb,
    }

    return summary


def print_model_parameter_summary(engine):
    summary = get_model_parameter_summary(engine)

    print("=" * 80)
    print("Model Parameter Summary")
    print("=" * 80)
    print("Model name               :", summary["model_name"])
    print("Device                   :", summary["device"])
    print("Total parameters         : {:,}".format(summary["total_parameters"]))
    print("Trainable parameters     : {:,}".format(summary["trainable_parameters"]))
    print("Non-trainable parameters : {:,}".format(summary["non_trainable_parameters"]))
    print("Parameter memory         : {:.2f} MB".format(summary["parameter_memory_mb_float32"]))


# ============================================================
# 7. 단일 논문 검색
# ============================================================


def search_single_paper(
    engine,
    title,
    abstract,
    node_top_k=NODE_TOP_K,
    faiss_top_k_per_part=FAISS_TOP_K_PER_PART,
    minimum_similarity=MINIMUM_SIMILARITY,
    exact_match_bonus=EXACT_MATCH_BONUS,
    verbose=True,
):
    """
    하나의 논문 title + abstract 전체를 query로 만들어 FAISS 계층 검색 수행.
    """

    start_time = time.perf_counter()

    preprocessed = preprocess_title_abstract(
        title=title,
        abstract=abstract,
    )

    query = preprocessed["document_query"]

    if not query:
        raise ValueError("title과 abstract에서 유효한 document query를 만들 수 없습니다.")

    results = engine.search(
        query=query,
        node_top_k=node_top_k,
        faiss_top_k_per_part=faiss_top_k_per_part,
        minimum_similarity=minimum_similarity,
        exact_match_bonus=exact_match_bonus,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    inference_time = time.perf_counter() - start_time

    output = {
        "title": title,
        "abstract": abstract,
        "clean_title": preprocessed["clean_title"],
        "clean_abstract": preprocessed["clean_abstract"],
        "document_query": query,
        "results": results,
        "inference_time_sec": inference_time,
    }

    if verbose:
        print("=" * 80)
        print("Document Query")
        print("=" * 80)
        print(query[:1000])

        print()
        print_search_results(results)

        print()
        print("=" * 80)
        print("Runtime")
        print("=" * 80)
        print("Single paper inference time: {:.4f} sec".format(inference_time))

    return output


# ============================================================
# 8. 여러 논문 검색
# ============================================================


def result_to_flat_row(
    paper_index,
    title,
    abstract,
    clean_title,
    clean_abstract,
    document_query,
    results,
    inference_time_sec,
    top_k=NODE_TOP_K,
):
    """
    한 논문의 검색 결과를 CSV 저장하기 좋은 형태로 변환.
    """

    row = {
        "paper_index": paper_index,
        "title": title,
        "abstract": abstract,
        "clean_title": clean_title,
        "clean_abstract": clean_abstract,
        "document_query": document_query,
        "inference_time_sec": inference_time_sec,
    }

    for rank in range(1, top_k + 1):
        if rank <= len(results):
            result = results[rank - 1]

            row[f"predicted_path_{rank}"] = result.get("path_text", "")
            row[f"predicted_label_{rank}"] = result.get("label", "")
            row[f"predicted_score_{rank}"] = result.get("score", "")
            row[f"predicted_depth_{rank}"] = result.get("depth", "")
            row[f"generated_from_slash_{rank}"] = result.get(
                "generated_from_slash",
                "",
            )
            row[f"origin_levels_{rank}"] = result.get(
                "origin_levels",
                "",
            )

            evidence_list = result.get("evidence", [])

            if evidence_list:
                best_evidence = evidence_list[0]

                row[f"matched_term_{rank}"] = best_evidence.get(
                    "matched_term",
                    "",
                )
                row[f"similarity_{rank}"] = best_evidence.get(
                    "similarity",
                    "",
                )
                row[f"faiss_id_{rank}"] = best_evidence.get(
                    "faiss_id",
                    "",
                )
            else:
                row[f"matched_term_{rank}"] = ""
                row[f"similarity_{rank}"] = ""
                row[f"faiss_id_{rank}"] = ""
        else:
            row[f"predicted_path_{rank}"] = ""
            row[f"predicted_label_{rank}"] = ""
            row[f"predicted_score_{rank}"] = ""
            row[f"predicted_depth_{rank}"] = ""
            row[f"generated_from_slash_{rank}"] = ""
            row[f"origin_levels_{rank}"] = ""
            row[f"matched_term_{rank}"] = ""
            row[f"similarity_{rank}"] = ""
            row[f"faiss_id_{rank}"] = ""

    return row


def search_paper_dataframe(
    engine,
    paper_df,
    title_column=TITLE_COLUMN,
    abstract_column=ABSTRACT_COLUMN,
    node_top_k=NODE_TOP_K,
    faiss_top_k_per_part=FAISS_TOP_K_PER_PART,
    minimum_similarity=MINIMUM_SIMILARITY,
    exact_match_bonus=EXACT_MATCH_BONUS,
    output_path=OUTPUT_PATH,
):
    """
    여러 논문에 대해 전체 문서 embedding 기반 FAISS 계층 검색 수행.
    """

    if title_column not in paper_df.columns:
        raise ValueError("입력 데이터에 title 컬럼이 없습니다: {}".format(title_column))

    if abstract_column not in paper_df.columns:
        raise ValueError("입력 데이터에 abstract 컬럼이 없습니다: {}".format(abstract_column))

    output_rows = []

    total_start_time = time.perf_counter()

    for paper_index, row in paper_df.iterrows():
        title = row.get(title_column, "")
        abstract = row.get(abstract_column, "")

        try:
            search_output = search_single_paper(
                engine=engine,
                title=title,
                abstract=abstract,
                node_top_k=node_top_k,
                faiss_top_k_per_part=faiss_top_k_per_part,
                minimum_similarity=minimum_similarity,
                exact_match_bonus=exact_match_bonus,
                verbose=False,
            )

            flat_row = result_to_flat_row(
                paper_index=paper_index,
                title=title,
                abstract=abstract,
                clean_title=search_output["clean_title"],
                clean_abstract=search_output["clean_abstract"],
                document_query=search_output["document_query"],
                results=search_output["results"],
                inference_time_sec=search_output["inference_time_sec"],
                top_k=node_top_k,
            )

            output_rows.append(flat_row)

            top_path = search_output["results"][0]["path_text"] if search_output["results"] else "None"

            print(
                "[Done] paper_index={} | top={}".format(
                    paper_index,
                    top_path,
                )
            )

        except Exception as error:
            print(
                "[Error] paper_index={} | {}".format(
                    paper_index,
                    error,
                )
            )

            error_row = {
                "paper_index": paper_index,
                "title": title,
                "abstract": abstract,
                "clean_title": "",
                "clean_abstract": "",
                "document_query": "",
                "inference_time_sec": "",
                "error": str(error),
            }

            output_rows.append(error_row)

    total_runtime_sec = time.perf_counter() - total_start_time

    result_df = pd.DataFrame(output_rows)

    if output_path is not None:
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        result_df.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig",
        )

        print()
        print("=" * 80)
        print("저장 완료")
        print("=" * 80)
        print("Output path:", output_path.resolve())

    print()
    print("=" * 80)
    print("Total Runtime")
    print("=" * 80)
    print("Total papers:", len(paper_df))
    print("Total runtime: {:.4f} sec".format(total_runtime_sec))

    if len(paper_df) > 0:
        print("Average runtime per paper: {:.4f} sec".format(total_runtime_sec / len(paper_df)))

    return result_df


# ============================================================
# 9. 실행 함수
# ============================================================


def run_single_example():
    """
    단일 논문 예시 실행.
    """

    engine = TaxonomySearchEngine(index_dir=INDEX_DIR)

    print_model_parameter_summary(engine)

    title = "Deep learning based lithium-ion battery fault detection"

    abstract = """
    This paper proposes a neural network method for detecting abnormal behavior
    in lithium-ion battery cells. The proposed model learns temporal degradation
    patterns and identifies early-stage fault indicators before severe failure occurs.
    """

    _ = search_single_paper(
        engine=engine,
        title=title,
        abstract=abstract,
        node_top_k=NODE_TOP_K,
        faiss_top_k_per_part=FAISS_TOP_K_PER_PART,
        minimum_similarity=MINIMUM_SIMILARITY,
        exact_match_bonus=EXACT_MATCH_BONUS,
        verbose=True,
    )


def run_csv_file():
    """
    CSV 파일에 들어 있는 여러 논문 검색.
    """

    engine = TaxonomySearchEngine(index_dir=INDEX_DIR)

    print_model_parameter_summary(engine)

    paper_df = pd.read_excel(PAPER_PATH)

    result_df = search_paper_dataframe(
        engine=engine,
        paper_df=paper_df,
        title_column=TITLE_COLUMN,
        abstract_column=ABSTRACT_COLUMN,
        node_top_k=NODE_TOP_K,
        faiss_top_k_per_part=FAISS_TOP_K_PER_PART,
        minimum_similarity=MINIMUM_SIMILARITY,
        exact_match_bonus=EXACT_MATCH_BONUS,
        output_path=OUTPUT_PATH,
    )

    print(result_df.head())


def main():

    # 단일 논문 테스트
    # run_single_example()

    # 여러 논문 CSV 처리
    run_csv_file()


if __name__ == "__main__":
    main()
