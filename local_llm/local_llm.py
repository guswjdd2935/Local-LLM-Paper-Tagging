import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# ============================================================
# Basic utils
# ============================================================


def load_data(input_path, encoding="utf-8"):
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


def safe_text(value):
    if value is None:
        return ""

    if isinstance(value, (list, tuple, np.ndarray)):
        values = []
        for v in value:
            if v is None:
                continue
            if pd.isna(v):
                continue

            v = str(v).strip()
            if v:
                values.append(v)

        return " ".join(values)

    if pd.isna(value):
        return ""

    return str(value).strip()


def filter_english_rows(df):
    has_korean_df = df.applymap(lambda x: bool(re.search(r"[가-힣]", str(x))) if pd.notna(x) else False)
    row_has_korean = has_korean_df.any(axis=1)
    return df[~row_has_korean].copy()


def get_title_abstract(row, title_col, abstract_col):
    title = safe_text(row.get(title_col, ""))
    abstract = safe_text(row.get(abstract_col, ""))

    document_text = f"{title}\n{abstract}".strip()

    return title, abstract, document_text


# ============================================================
# Support / hallucination check
# ============================================================


def normalize_for_match(text):
    text = safe_text(text).lower()
    text = re.sub(r"[_/\\\-]+", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def phrase_exists_in_document(phrase, document_text):
    phrase = safe_text(phrase)
    document_text = safe_text(document_text)

    if not phrase or not document_text:
        return False

    # 1. case-insensitive substring
    if phrase.lower() in document_text.lower():
        return True

    # 2. normalized substring
    norm_phrase = normalize_for_match(phrase)
    norm_doc = normalize_for_match(document_text)

    if not norm_phrase or not norm_doc:
        return False

    return norm_phrase in norm_doc


def normalize_tag(text):
    text = safe_text(text)
    text = re.sub(r"\s+", " ", text)
    text = text.strip(".,;:()[]{}\"'`!?")
    return text


# ============================================================
# Prompt
# ============================================================

SYSTEM_PROMPT = """
You are an expert annotator for academic paper tagging.

Your task is to generate tags using ONLY the given paper title and abstract.

Important rules:
1. Do not use external knowledge.
2. Do not use candidate spans.
3. Tags should be grounded in the title or abstract whenever possible.
4. evidence_span should be an exact contiguous phrase from the title or abstract.
5. canonical_tag should be a concise normalized noun phrase.
6. Do not use pronouns or verbs as tags.
7. Avoid generic standalone tags such as "method", "result", "study", "model", "data", or "analysis".
8. Return 3 to 10 tags if possible.
9. Output JSON only.

Allowed tag_type values:
Task, Method, Dataset, Domain, Material, Metric, ExperimentalCondition, Problem, Application, Other
"""


def build_prompt(row_index, title, abstract, max_tags=8):
    return f"""
{SYSTEM_PROMPT}

Return JSON in exactly this format:

{{
  "paper_language": "en",
  "tags": [
    {{
      "evidence_span": "exact phrase from title or abstract",
      "tag_type": "Task",
      "canonical_tag": "normalized tag",
      "confidence": 0.9
    }}
  ],
  "notes": ""
}}

row_index:
{row_index}

Title:
{title}

Abstract:
{abstract}

Constraints:
- Return at most {max_tags} tags.
- Do not include markdown.
- Do not include explanation outside JSON.
"""


# ============================================================
# Ollama call
# ============================================================


def strip_code_fences(text):
    text = safe_text(text)

    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*", "", text).strip()
        text = re.sub(r"```$", "", text).strip()

    return text


def extract_json_object(text):
    text = strip_code_fences(text)

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)

    if not match:
        raise ValueError(f"JSON object를 찾지 못했습니다: {text[:500]}")

    return json.loads(match.group(0))


def call_ollama(
    ollama_url,
    model,
    prompt,
    temperature=0.0,
    max_retries=3,
    timeout=180,
):
    url = ollama_url.rstrip("/") + "/api/generate"

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": temperature},
    }

    last_error = None

    for attempt in range(max_retries):
        try:
            response = requests.post(url, json=payload, timeout=timeout)
            response.raise_for_status()

            data = response.json()
            output_text = data.get("response", "")

            parsed = extract_json_object(output_text)
            return parsed, output_text

        except Exception as e:
            last_error = e
            sleep_sec = min(2**attempt, 10)
            print(f"[WARN] Ollama call failed attempt={attempt + 1}: {e}")
            print(f"[WARN] sleep {sleep_sec}s")
            time.sleep(sleep_sec)

    raise RuntimeError(f"Ollama call failed after {max_retries} retries. Last error: {last_error}")


# ============================================================
# Post-processing
# 핵심: unsupported tag를 제거하지 않고 그대로 저장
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


def postprocess_llm_result(result, title, abstract):
    document_text = f"{title}\n{abstract}".strip()

    if not isinstance(result, dict):
        result = {"paper_language": "unknown", "tags": [], "notes": "invalid result format"}

    tags = result.get("tags", [])

    if not isinstance(tags, list):
        tags = []

    fixed_tags = []

    for tag in tags:
        if not isinstance(tag, dict):
            continue

        raw_evidence_span = safe_text(tag.get("evidence_span", ""))
        raw_canonical_tag = safe_text(tag.get("canonical_tag", ""))

        evidence_span = normalize_tag(raw_evidence_span)
        canonical_tag = normalize_tag(raw_canonical_tag)

        if not canonical_tag:
            canonical_tag = evidence_span

        if not evidence_span and not canonical_tag:
            continue

        tag_type = safe_text(tag.get("tag_type", "Other"))

        if tag_type not in ALLOWED_TAG_TYPES:
            tag_type = "Other"

        confidence = tag.get("confidence", 0.0)

        try:
            confidence = float(confidence)
        except Exception:
            confidence = 0.0

        confidence = max(0.0, min(1.0, confidence))

        evidence_span_supported = phrase_exists_in_document(evidence_span, document_text)

        canonical_tag_supported = phrase_exists_in_document(canonical_tag, document_text)

        fixed_tags.append(
            {
                "raw_evidence_span": raw_evidence_span,
                "raw_canonical_tag": raw_canonical_tag,
                "evidence_span": evidence_span,
                "canonical_tag": canonical_tag,
                "tag_type": tag_type,
                "confidence": confidence,
                # hallucination 평가용
                "evidence_span_supported": evidence_span_supported,
                "canonical_tag_supported": canonical_tag_supported,
                "is_hallucinated_by_evidence": not evidence_span_supported,
                "is_hallucinated_by_tag": not canonical_tag_supported,
            }
        )

    paper_language = safe_text(result.get("paper_language", "unknown"))

    if paper_language not in {"en", "ko", "mixed", "unknown"}:
        paper_language = "unknown"

    notes = safe_text(result.get("notes", ""))

    return {
        "paper_language": paper_language,
        "tags": fixed_tags,
        "notes": notes,
    }


# ============================================================
# Save helpers
# ============================================================


def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_data", required=True)

    parser.add_argument("--output_csv", default="local_llm_prompt_only_raw.csv")
    parser.add_argument("--output_jsonl", default="local_llm_prompt_only_raw.jsonl")

    parser.add_argument("--title_col", default="title")
    parser.add_argument("--abstract_col", default="abstract")
    parser.add_argument("--encoding", default="utf-8")

    parser.add_argument("--english_only", action="store_true")
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--target_row", type=int, default=None)

    parser.add_argument("--ollama_url", default="http://localhost:11434")
    parser.add_argument("--ollama_model", default="qwen2.5:7b")

    parser.add_argument("--max_tags", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--sleep_sec", type=float, default=0.1)

    args = parser.parse_args()

    df = load_data(args.input_data, encoding=args.encoding)

    if args.title_col not in df.columns:
        raise ValueError(f"{args.title_col} column이 없습니다. 현재 columns: {list(df.columns)}")

    if args.abstract_col not in df.columns:
        raise ValueError(f"{args.abstract_col} column이 없습니다. 현재 columns: {list(df.columns)}")

    if args.english_only:
        df = filter_english_rows(df)
        print(f"English-only rows: {len(df)}")

    if args.target_row is not None:
        df = df.iloc[[args.target_row]].copy()

    if args.max_rows is not None:
        df = df.iloc[: args.max_rows].copy()

    if Path(args.output_jsonl).exists():
        Path(args.output_jsonl).unlink()

    output_rows = []

    for row_index, row in tqdm(df.iterrows(), total=len(df), desc="Local LLM prompt-only tagging"):
        title, abstract, document_text = get_title_abstract(
            row=row,
            title_col=args.title_col,
            abstract_col=args.abstract_col,
        )

        if not document_text:
            continue

        prompt = build_prompt(
            row_index=row_index,
            title=title,
            abstract=abstract,
            max_tags=args.max_tags,
        )

        try:
            parsed_result, raw_response = call_ollama(
                ollama_url=args.ollama_url,
                model=args.ollama_model,
                prompt=prompt,
                temperature=args.temperature,
            )

            processed_result = postprocess_llm_result(
                result=parsed_result,
                title=title,
                abstract=abstract,
            )

        except Exception as e:
            print(f"[ERROR] row_index={row_index}: {e}")

            raw_response = ""
            processed_result = {
                "paper_language": "unknown",
                "tags": [],
                "notes": f"error: {e}",
            }

        full_obj = {
            "row_index": row_index,
            "title": title,
            "abstract": abstract,
            "raw_response": raw_response,
            "llm_result": processed_result,
        }

        append_jsonl(args.output_jsonl, full_obj)

        for rank, tag in enumerate(processed_result.get("tags", []), start=1):
            output_rows.append(
                {
                    "row_index": row_index,
                    "title": title,
                    "abstract": abstract,
                    "rank": rank,
                    # eval용 주요 column
                    "evidence_span": tag.get("evidence_span", ""),
                    "predicted_tag": tag.get("canonical_tag", ""),
                    "canonical_tag": tag.get("canonical_tag", ""),
                    "tag_type": tag.get("tag_type", "Other"),
                    "confidence": tag.get("confidence", 0.0),
                    # raw 값
                    "raw_evidence_span": tag.get("raw_evidence_span", ""),
                    "raw_canonical_tag": tag.get("raw_canonical_tag", ""),
                    # support / hallucination flag
                    "evidence_span_supported": tag.get("evidence_span_supported", False),
                    "canonical_tag_supported": tag.get("canonical_tag_supported", False),
                    "is_hallucinated_by_evidence": tag.get("is_hallucinated_by_evidence", True),
                    "is_hallucinated_by_tag": tag.get("is_hallucinated_by_tag", True),
                    "paper_language": processed_result.get("paper_language", "unknown"),
                    "notes": processed_result.get("notes", ""),
                    "baseline": "local_llm_prompt_only",
                }
            )

        time.sleep(args.sleep_sec)

    out_df = pd.DataFrame(output_rows)
    out_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")

    print(f"\nSaved CSV to {args.output_csv}")
    print(f"Saved JSONL to {args.output_jsonl}")

    if len(out_df) > 0:
        evidence_hallucination_rate = out_df["is_hallucinated_by_evidence"].mean()
        tag_hallucination_rate = out_df["is_hallucinated_by_tag"].mean()

        print("\nQuick check:")
        print(f"Evidence hallucination rate: {evidence_hallucination_rate:.4f}")
        print(f"Canonical tag hallucination rate: {tag_hallucination_rate:.4f}")
