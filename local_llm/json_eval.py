import argparse
import json
import re
from pathlib import Path

import pandas as pd


def safe_text(value):
    if value is None:
        return ""

    if isinstance(value, float) and pd.isna(value):
        return ""

    return str(value).strip()


def load_json_or_jsonl(input_path):
    input_path = Path(input_path)
    suffix = input_path.suffix.lower()

    if suffix == ".jsonl":
        rows = []
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    if suffix == ".json":
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # case 1: [ {...}, {...} ]
        if isinstance(data, list):
            return data

        # case 2: {"data": [...]} or {"results": [...]}
        if isinstance(data, dict):
            for key in ["data", "results", "items", "rows"]:
                if key in data and isinstance(data[key], list):
                    return data[key]

            # case 3: single object
            return [data]

    raise ValueError("지원하는 형식은 .json 또는 .jsonl 입니다.")


def normalize_tag(text):
    text = safe_text(text).lower()
    text = re.sub(r"\s+", " ", text)
    text = text.strip(".,;:()[]{}\"'`!?")
    return text


def extract_tags_from_record(record):
    """
    다양한 local LLM 저장 구조를 지원.

    예상 가능한 구조:
    1)
    {
      "row_index": 0,
      "title": "...",
      "abstract": "...",
      "llm_result": {
        "tags": [...]
      }
    }

    2)
    {
      "row_index": 0,
      "title": "...",
      "abstract": "...",
      "tags": [...]
    }

    3)
    {
      "row_index": 0,
      "title": "...",
      "abstract": "...",
      "response": {
        "tags": [...]
      }
    }
    """

    if "llm_result" in record and isinstance(record["llm_result"], dict):
        return record["llm_result"].get("tags", [])

    if "response" in record and isinstance(record["response"], dict):
        return record["response"].get("tags", [])

    if "result" in record and isinstance(record["result"], dict):
        return record["result"].get("tags", [])

    if "tags" in record and isinstance(record["tags"], list):
        return record["tags"]

    return []


def flatten_llm_json(input_path, output_path, baseline_name="local_llm_prompt_only"):
    records = load_json_or_jsonl(input_path)

    flat_rows = []

    for idx, record in enumerate(records):
        row_index = record.get("row_index", idx)

        title = safe_text(record.get("title", ""))
        abstract = safe_text(record.get("abstract", ""))

        tags = extract_tags_from_record(record)

        if not isinstance(tags, list):
            continue

        for rank, tag in enumerate(tags, start=1):
            if not isinstance(tag, dict):
                continue

            evidence_span = safe_text(tag.get("evidence_span", ""))

            canonical_tag = safe_text(tag.get("canonical_tag", tag.get("predicted_tag", "")))

            if not canonical_tag:
                canonical_tag = evidence_span

            tag_type = safe_text(tag.get("tag_type", "Other"))

            confidence = tag.get("confidence", "")

            try:
                confidence = float(confidence)
            except Exception:
                confidence = ""

            if not evidence_span and not canonical_tag:
                continue

            flat_rows.append(
                {
                    "row_index": row_index,
                    "title": title,
                    "abstract": abstract,
                    "rank": rank,
                    # eval에서 사용할 column
                    "evidence_span": evidence_span,
                    "predicted_tag": normalize_tag(canonical_tag),
                    "canonical_tag": normalize_tag(canonical_tag),
                    "tag_type": tag_type,
                    "confidence": confidence,
                    "baseline": baseline_name,
                }
            )

    out_df = pd.DataFrame(flat_rows)
    out_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Saved flattened CSV to {output_path}")
    print(f"num records: {len(records)}")
    print(f"num tags: {len(out_df)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_json", required=True)
    parser.add_argument("--output_csv", default="local_llm_flat_for_eval.csv")
    parser.add_argument("--baseline_name", default="local_llm_prompt_only")

    args = parser.parse_args()

    flatten_llm_json(
        input_path=args.input_json,
        output_path=args.output_csv,
        baseline_name=args.baseline_name,
    )
