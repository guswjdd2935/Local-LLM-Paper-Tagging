from pathlib import Path

import pandas as pd

from .search_space import (
    TaxonomySearchEngine,
    clean_text,
)

INDEX_DIR = Path("dataset/search_space")

PAPER_PATH = Path("dataset/raw_data_en_tag.xlsx")

OUTPUT_PATH = Path("./document_FAISS.csv")


def make_document_query(title, abstract):
    title = clean_text(title)
    abstract = clean_text(abstract)

    query = f"{title} {abstract}"
    query = clean_text(query)

    if not query:
        return ""

    return query


def main():
    engine = TaxonomySearchEngine(index_dir=INDEX_DIR)

    paper_df = pd.read_excel(PAPER_PATH)

    output_rows = []

    for paper_index, row in paper_df.iterrows():
        title = row.get("title", "")
        abstract = row.get("abstract", "")

        query = make_document_query(
            title=title,
            abstract=abstract,
        )

        if not query:
            output_rows.append(
                {
                    "paper_index": paper_index,
                    "title": title,
                    "abstract": abstract,
                    "query": query,
                    "predicted_path_1": "",
                    "predicted_score_1": "",
                    "predicted_path_2": "",
                    "predicted_score_2": "",
                    "predicted_path_3": "",
                    "predicted_score_3": "",
                    "predicted_path_4": "",
                    "predicted_score_4": "",
                    "predicted_path_5": "",
                    "predicted_score_5": "",
                }
            )
            continue

        results = engine.search(
            query=query,
            node_top_k=5,
            faiss_top_k_per_part=100,
            minimum_similarity=None,
            exact_match_bonus=0.0,
        )

        output_row = {
            "paper_index": paper_index,
            "title": title,
            "abstract": abstract,
            "query": query,
        }

        for rank in range(1, 6):
            if rank <= len(results):
                result = results[rank - 1]

                output_row[f"predicted_path_{rank}"] = result["path_text"]
                output_row[f"predicted_label_{rank}"] = result["label"]
                output_row[f"predicted_score_{rank}"] = result["score"]
                output_row[f"predicted_depth_{rank}"] = result["depth"]

                evidence = result["evidence"][0] if result["evidence"] else {}

                output_row[f"matched_term_{rank}"] = evidence.get(
                    "matched_term",
                    "",
                )
                output_row[f"similarity_{rank}"] = evidence.get(
                    "similarity",
                    "",
                )
            else:
                output_row[f"predicted_path_{rank}"] = ""
                output_row[f"predicted_label_{rank}"] = ""
                output_row[f"predicted_score_{rank}"] = ""
                output_row[f"predicted_depth_{rank}"] = ""
                output_row[f"matched_term_{rank}"] = ""
                output_row[f"similarity_{rank}"] = ""

        output_rows.append(output_row)

        print(
            "[Done] paper_index={} | top={}".format(
                paper_index,
                results[0]["path_text"] if results else "None",
            )
        )

    result_df = pd.DataFrame(output_rows)

    result_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print("저장 완료:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
