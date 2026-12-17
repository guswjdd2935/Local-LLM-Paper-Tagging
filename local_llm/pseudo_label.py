import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from openai import OpenAI
from tqdm import tqdm

# ============================================================
# Basic utils
# ============================================================


def load_data(input_path: str, encoding: str = "utf-8") -> pd.DataFrame:
    input_path = Path(input_path)
    suffix = input_path.suffix.lower()

    if suffix == ".csv":
        try:
            return pd.read_csv(input_path, encoding=encoding)
        except UnicodeDecodeError:
            return pd.read_csv(input_path, encoding="cp949")

    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(input_path)

    raise ValueError(f"지원하지 않는 파일 형식입니다: {suffix}")


def safe_text(value) -> str:
    if value is None:
        return ""

    if pd.isna(value):
        return ""

    return str(value).strip()


def filter_english_rows(df: pd.DataFrame) -> pd.DataFrame:
    has_korean_df = df.applymap(lambda x: bool(re.search(r"[가-힣]", str(x))) if pd.notna(x) else False)
    row_has_korean = has_korean_df.any(axis=1)

    return df[~row_has_korean].copy()


def get_title_abstract(row: pd.Series, title_col: str, abstract_col: str) -> Dict[str, str]:
    title = safe_text(row.get(title_col, ""))
    abstract = safe_text(row.get(abstract_col, ""))

    return {"title": title, "abstract": abstract, "document_text": f"{title}\n{abstract}".strip()}


# ============================================================
# Structured output schema
# ============================================================

TAG_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "paper_language": {"type": "string", "enum": ["en", "ko", "mixed", "unknown"]},
        "tags": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "evidence_span": {
                        "type": "string",
                        "description": "Exact contiguous phrase copied from the title or abstract.",
                    },
                    "tag_type": {
                        "type": "string",
                        "enum": [
                            "Task",
                            "Method",
                            "Dataset",
                            "Domain",
                            "Material",
                            "Metric",
                            "ExperimentalCondition",
                            "Problem",
                            "Application",
                            "Other",
                        ],
                    },
                    "canonical_tag": {
                        "type": "string",
                        "description": "Normalized concise tag. Prefer noun phrase.",
                    },
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "reason": {
                        "type": "string",
                        "description": "Short reason for why this tag is appropriate.",
                    },
                },
                "required": ["evidence_span", "tag_type", "canonical_tag", "confidence", "reason"],
            },
        },
        "notes": {"type": "string"},
    },
    "required": ["paper_language", "tags", "notes"],
}


# ============================================================
# Prompt
# ============================================================

SYSTEM_PROMPT = """
You are an expert academic paper annotator.

Your task is to create pseudo-labels for training an academic paper tagging model.

You must assign tags using ONLY the paper title and abstract.
Do not use any external knowledge.
Do not use any candidate spans.
Do not infer tags that are not supported by the title or abstract.

Each tag must be grounded in an exact evidence span from the title or abstract.

Tagging rules:
1. evidence_span must be copied exactly from the title or abstract.
2. evidence_span must be a contiguous phrase.
3. canonical_tag must be a concise normalized noun phrase.
4. Do not use pronouns as tags.
5. Do not use verbs as tags.
6. Avoid generic standalone tags such as "method", "result", "study", "model", "data", "analysis".
7. Those generic words are allowed only when they are part of a specific technical phrase.
8. Prefer technical concepts, tasks, methods, datasets, domains, materials, metrics, experimental conditions, problems, and applications.
9. Return 3 to 10 tags if reliable tags exist.
10. If the abstract is too vague, return fewer tags.
11. If no reliable tag exists, return an empty tags list.

Tag type definitions:
- Task: what the paper tries to solve or perform.
- Method: algorithm, model, framework, technique, analysis method, experimental method.
- Dataset: dataset, benchmark, corpus, database.
- Domain: research field, area, or application domain.
- Material: chemical, biological, physical material.
- Metric: evaluation metric.
- ExperimentalCondition: experimental setting, parameter, condition.
- Problem: issue, limitation, challenge.
- Application: real-world application target.
- Other: only when none of the above fits.

Return JSON only.
"""


def build_user_prompt(
    row_index: Any,
    title: str,
    abstract: str,
    max_tags: int = 8,
) -> str:
    return f"""
Create pseudo-label tags for the following academic paper.

row_index:
{row_index}

Title:
{title}

Abstract:
{abstract}

Output constraints:
- Use ONLY the Title and Abstract above.
- Do NOT use candidate spans.
- Return at most {max_tags} tags.
- evidence_span must be an exact contiguous phrase from the Title or Abstract.
- canonical_tag should be normalized, concise, and noun-phrase-like.
- confidence must be between 0 and 1.
"""


# ============================================================
# OpenAI API call
# ============================================================


def call_openai_llm_only_tagging(
    client: OpenAI,
    model: str,
    row_index: Any,
    title: str,
    abstract: str,
    max_tags: int,
    max_output_tokens: int,
    temperature: float,
    max_retries: int = 5,
) -> Dict[str, Any]:

    user_prompt = build_user_prompt(
        row_index=row_index,
        title=title,
        abstract=abstract,
        max_tags=max_tags,
    )

    last_error = None

    for attempt in range(max_retries):
        try:
            response = client.responses.create(
                model=model,
                input=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "llm_only_paper_tagging_labels",
                        "schema": TAG_SCHEMA,
                        "strict": True,
                    }
                },
            )

            return json.loads(response.output_text)

        except Exception as e:
            last_error = e
            sleep_sec = min(2**attempt, 30)
            print(f"[WARN] row_index={row_index} attempt={attempt + 1} failed: {e}")
            print(f"[WARN] sleep {sleep_sec}s and retry...")
            time.sleep(sleep_sec)

    raise RuntimeError(f"OpenAI tagging failed after {max_retries} retries. Last error: {last_error}")


# ============================================================
# Validation / post-processing
# ============================================================

ALLOWED_TAG_TYPES = {
    "Task",
    "Method",
    "Dataset",
    "Domain",
    "Material",
    "Metric",
    "ExperimentalCondition",
    "Problem",
    "Application",
    "Other",
}


def find_exact_or_case_insensitive_span(evidence_span: str, document_text: str) -> str:
    evidence_span = safe_text(evidence_span)

    if not evidence_span:
        return ""

    if evidence_span in document_text:
        return evidence_span

    lower_doc = document_text.lower()
    lower_span = evidence_span.lower()

    idx = lower_doc.find(lower_span)

    if idx == -1:
        return ""

    return document_text[idx : idx + len(evidence_span)]


def normalize_canonical_tag(tag: str) -> str:
    tag = safe_text(tag)

    if not tag:
        return ""

    tag = re.sub(r"\s+", " ", tag)
    tag = tag.strip(".,;:()[]{}\"'`!?")

    return tag


def validate_and_fix_tags(result: Dict[str, Any], title: str, abstract: str) -> Dict[str, Any]:
    document_text = f"{title}\n{abstract}"

    fixed_tags = []
    seen = set()

    for tag in result.get("tags", []):
        if not isinstance(tag, dict):
            continue

        evidence_span = safe_text(tag.get("evidence_span", ""))
        evidence_span = find_exact_or_case_insensitive_span(
            evidence_span=evidence_span,
            document_text=document_text,
        )

        if not evidence_span:
            continue

        canonical_tag = normalize_canonical_tag(tag.get("canonical_tag", ""))

        if not canonical_tag:
            canonical_tag = evidence_span

        tag_type = safe_text(tag.get("tag_type", "Other"))

        if tag_type not in ALLOWED_TAG_TYPES:
            tag_type = "Other"

        try:
            confidence = float(tag.get("confidence", 0.0))
        except Exception:
            confidence = 0.0

        confidence = max(0.0, min(1.0, confidence))

        reason = safe_text(tag.get("reason", ""))

        key = (evidence_span.lower(), canonical_tag.lower(), tag_type)

        if key in seen:
            continue

        seen.add(key)

        fixed_tags.append(
            {
                "evidence_span": evidence_span,
                "tag_type": tag_type,
                "canonical_tag": canonical_tag,
                "confidence": confidence,
                "reason": reason,
                "is_from_text": True,
            }
        )

    result["tags"] = fixed_tags

    if result.get("paper_language") not in {"en", "ko", "mixed", "unknown"}:
        result["paper_language"] = "unknown"

    if "notes" not in result:
        result["notes"] = ""

    return result


# ============================================================
# Save helpers
# ============================================================


def append_jsonl(path: str, obj: Dict[str, Any]):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def flatten_result(row_index, title: str, abstract: str, result: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []

    for rank, tag in enumerate(result.get("tags", []), start=1):
        rows.append(
            {
                "row_index": row_index,
                "title": title,
                "abstract": abstract,
                "rank": rank,
                "evidence_span": tag.get("evidence_span", ""),
                "tag_type": tag.get("tag_type", ""),
                "canonical_tag": tag.get("canonical_tag", ""),
                "confidence": tag.get("confidence", 0.0),
                "is_from_text": tag.get("is_from_text", False),
                "reason": tag.get("reason", ""),
                "paper_language": result.get("paper_language", "unknown"),
                "notes": result.get("notes", ""),
                "label_source": "openai_llm_only",
            }
        )

    return rows


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_data", required=True)
    parser.add_argument("--output_jsonl", default="llm_only_pseudo_labels.jsonl")
    parser.add_argument("--output_csv", default="llm_only_pseudo_labels.csv")

    parser.add_argument("--title_col", default="title")
    parser.add_argument("--abstract_col", default="abstract")
    parser.add_argument("--encoding", default="utf-8")

    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_output_tokens", type=int, default=2000)
    parser.add_argument("--max_tags", type=int, default=8)

    parser.add_argument("--english_only", action="store_true")
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--target_row", type=int, default=None)

    parser.add_argument("--sleep_sec", type=float, default=0.2)

    args = parser.parse_args()

    client = OpenAI()

    df = load_data(args.input_data, encoding=args.encoding)

    if args.title_col not in df.columns:
        raise ValueError(f"title column '{args.title_col}'이 없습니다. 현재 columns: {list(df.columns)}")

    if args.abstract_col not in df.columns:
        raise ValueError(
            f"abstract column '{args.abstract_col}'이 없습니다. 현재 columns: {list(df.columns)}"
        )

    if args.english_only:
        df = filter_english_rows(df)
        print(f"English-only rows: {len(df)}")

    if args.target_row is not None:
        df = df.iloc[[args.target_row]].copy()

    if args.max_rows is not None:
        df = df.iloc[: args.max_rows].copy()

    if Path(args.output_jsonl).exists():
        os.remove(args.output_jsonl)

    flat_rows = []

    for row_index, row in tqdm(df.iterrows(), total=len(df), desc="OpenAI LLM-only pseudo-labeling"):
        text_info = get_title_abstract(
            row=row,
            title_col=args.title_col,
            abstract_col=args.abstract_col,
        )

        title = text_info["title"]
        abstract = text_info["abstract"]

        if not text_info["document_text"]:
            continue

        result = call_openai_llm_only_tagging(
            client=client,
            model=args.model,
            row_index=row_index,
            title=title,
            abstract=abstract,
            max_tags=args.max_tags,
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature,
        )

        result = validate_and_fix_tags(
            result=result,
            title=title,
            abstract=abstract,
        )

        full_obj = {
            "row_index": row_index,
            "title": title,
            "abstract": abstract,
            "llm_result": result,
        }

        append_jsonl(args.output_jsonl, full_obj)

        flat_rows.extend(
            flatten_result(
                row_index=row_index,
                title=title,
                abstract=abstract,
                result=result,
            )
        )

        time.sleep(args.sleep_sec)

    out_df = pd.DataFrame(flat_rows)
    out_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")

    print(f"Saved JSONL pseudo-labels to {args.output_jsonl}")
    print(f"Saved flat CSV pseudo-labels to {args.output_csv}")
