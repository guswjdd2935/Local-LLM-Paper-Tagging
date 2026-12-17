import argparse
import random
import re
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

random_seed = 42

torch.manual_seed(random_seed)
torch.cuda.manual_seed(random_seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(random_seed)
random.seed(random_seed)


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

    if pd.isna(value):
        return ""

    return str(value).strip()


def parse_comma_list(text):
    return [x.strip() for x in text.split(",") if x.strip()]


def normalize_space(text):
    text = safe_text(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_for_match(text):
    text = safe_text(text).lower()
    text = re.sub(r"[_/\\\-]+", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_tag_text(text):
    text = safe_text(text).lower()
    text = re.sub(r"[_/\\\-]+", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    generic_prefixes = [
        "use of",
        "uses of",
        "effect of",
        "effects of",
        "role of",
        "impact of",
        "based on",
        "using",
        "used for",
        "analysis of",
        "study of",
        "evaluation of",
        "performance of",
        "application of",
        "applications of",
        "development of",
        "implementation of",
        "comparison of",
        "investigation of",
        "proposed",
        "new",
        "novel",
    ]

    changed = True
    while changed:
        changed = False
        for prefix in generic_prefixes:
            prefix_space = prefix + " "
            if text.startswith(prefix_space):
                text = text[len(prefix_space) :].strip()
                changed = True

    bad_edges = {
        "of",
        "for",
        "to",
        "in",
        "on",
        "at",
        "by",
        "with",
        "without",
        "from",
        "into",
        "during",
        "through",
        "between",
        "among",
        "and",
        "or",
        "but",
        "the",
        "a",
        "an",
    }

    words = text.split()

    while words and words[0] in bad_edges:
        words = words[1:]

    while words and words[-1] in bad_edges:
        words = words[:-1]

    return " ".join(words).strip()


def choose_tag_text(row, tag_col="auto"):

    if tag_col != "auto":
        return safe_text(row.get(tag_col, ""))

    priority_cols = [
        "predicted_tag",
        "canonical_tag",
        "normalized_span_text",
        "span_text",
        "evidence_span",
    ]

    for col in priority_cols:
        if col in row.index:
            value = safe_text(row.get(col, ""))
            if value:
                return value

    return ""


def choose_support_text(row, support_col="auto"):

    if support_col != "auto":
        return safe_text(row.get(support_col, ""))

    priority_cols = [
        "evidence_span",
        "span_text",
        "normalized_span_text",
        "predicted_tag",
        "canonical_tag",
    ]

    for col in priority_cols:
        if col in row.index:
            value = safe_text(row.get(col, ""))
            if value:
                return value

    return ""


def phrase_exists_in_document(phrase, document_text, strict_match=False):
    phrase = safe_text(phrase)
    document_text = safe_text(document_text)

    if not phrase or not document_text:
        return False

    if strict_match:
        return phrase in document_text

    if phrase.lower() in document_text.lower():
        return True

    norm_phrase = normalize_for_match(phrase)
    norm_doc = normalize_for_match(document_text)

    if not norm_phrase or not norm_doc:
        return False

    return norm_phrase in norm_doc


def mean_pooling(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    pooled = summed / counts
    pooled = F.normalize(pooled, p=2, dim=1)
    return pooled


def encode_texts(texts, tokenizer, model, device, batch_size=32, max_length=512, desc="Encoding"):
    embeddings = []

    model.eval()

    for start in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch_texts = texts[start : start + batch_size]

        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        emb = mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
        embeddings.append(emb.detach().cpu().numpy().astype("float32"))

    return np.vstack(embeddings)


def text_duplicate_or_contained(a, b):
    a = normalize_tag_text(a)
    b = normalize_tag_text(b)

    if not a or not b:
        return False

    if a == b:
        return True

    if a in b or b in a:
        return True

    a_words = set(a.split())
    b_words = set(b.split())

    if not a_words or not b_words:
        return False

    overlap = len(a_words & b_words) / min(len(a_words), len(b_words))

    return overlap >= 0.8


def compute_diversity_for_group(group, tag_embedding_map, duplicate_threshold=0.85):
    tags = group["tag_text"].tolist()
    tags = [safe_text(t) for t in tags if safe_text(t)]

    n = len(tags)

    if n == 0:
        return {
            "num_tags": 0,
            "unique_tag_clusters": 0,
            "diversity_score": 0.0,
            "duplicate_tag_rate": 0.0,
            "duplicate_pair_rate": 0.0,
        }

    if n == 1:
        return {
            "num_tags": 1,
            "unique_tag_clusters": 1,
            "diversity_score": 1.0,
            "duplicate_tag_rate": 0.0,
            "duplicate_pair_rate": 0.0,
        }

    embeddings = np.vstack([tag_embedding_map[t] for t in tags])

    duplicate_pairs = 0
    total_pairs = n * (n - 1) / 2

    for i in range(n):
        for j in range(i + 1, n):
            text_dup = text_duplicate_or_contained(tags[i], tags[j])
            sim = float(np.dot(embeddings[i], embeddings[j]))

            if text_dup or sim >= duplicate_threshold:
                duplicate_pairs += 1

    # greedy clustering
    cluster_reps = []

    for i, tag in enumerate(tags):
        placed = False

        for rep_idx in cluster_reps:
            text_dup = text_duplicate_or_contained(tag, tags[rep_idx])
            sim = float(np.dot(embeddings[i], embeddings[rep_idx]))

            if text_dup or sim >= duplicate_threshold:
                placed = True
                break

        if not placed:
            cluster_reps.append(i)

    unique_clusters = len(cluster_reps)
    diversity_score = unique_clusters / n
    duplicate_tag_rate = 1.0 - diversity_score
    duplicate_pair_rate = duplicate_pairs / total_pairs if total_pairs > 0 else 0.0

    return {
        "num_tags": n,
        "unique_tag_clusters": unique_clusters,
        "diversity_score": float(diversity_score),
        "duplicate_tag_rate": float(duplicate_tag_rate),
        "duplicate_pair_rate": float(duplicate_pair_rate),
    }


# ============================================================
# Load prediction files
# ============================================================


def load_prediction_files(
    input_paths: List[str],
    baseline_names: List[str],
    encoding: str = "utf-8",
) -> pd.DataFrame:
    dfs = []

    for path, baseline in zip(input_paths, baseline_names):
        df = load_data(path, encoding=encoding)

        if "baseline" not in df.columns:
            df["baseline"] = baseline
        else:
            df["baseline"] = df["baseline"].fillna(baseline)
            df.loc[df["baseline"].astype(str).str.strip() == "", "baseline"] = baseline

        df["source_file"] = Path(path).name
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


# ============================================================
# Main evaluation
# ============================================================


def evaluate(
    input_paths: List[str],
    baseline_names: List[str],
    output_dir: str,
    model_name_or_path: str,
    title_col: str,
    abstract_col: str,
    row_col: str,
    tag_col: str,
    support_col: str,
    encoding: str,
    batch_size: int,
    max_doc_length: int,
    max_tag_length: int,
    duplicate_threshold: float,
    strict_match: bool,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_prediction_files(
        input_paths=input_paths,
        baseline_names=baseline_names,
        encoding=encoding,
    )

    if title_col not in df.columns:
        raise ValueError(f"title_col '{title_col}'이 없습니다. 현재 columns: {list(df.columns)}")

    if abstract_col not in df.columns:
        raise ValueError(f"abstract_col '{abstract_col}'이 없습니다. 현재 columns: {list(df.columns)}")

    if row_col not in df.columns:
        print(f"[WARN] row_col '{row_col}'이 없습니다. 현재 index를 row_index로 사용합니다.")
        df[row_col] = df.index

    df["title"] = df[title_col].apply(safe_text)
    df["abstract"] = df[abstract_col].apply(safe_text)
    df["document_text"] = (df["title"] + "\n" + df["abstract"]).apply(normalize_space)

    df["tag_text"] = df.apply(lambda row: choose_tag_text(row, tag_col=tag_col), axis=1)
    df["support_text"] = df.apply(lambda row: choose_support_text(row, support_col=support_col), axis=1)

    df["tag_text"] = df["tag_text"].apply(safe_text)
    df["support_text"] = df["support_text"].apply(safe_text)

    # tag_text가 비어 있는 행 제거
    df = df[df["tag_text"].str.len() > 0].copy()

    if len(df) == 0:
        raise ValueError("평가할 tag_text가 없습니다. tag_col 또는 입력 CSV columns를 확인하세요.")

    # Hallucination
    df["is_supported_by_text"] = df.apply(
        lambda row: phrase_exists_in_document(
            phrase=row["support_text"],
            document_text=row["document_text"],
            strict_match=strict_match,
        ),
        axis=1,
    )

    df["is_hallucinated"] = ~df["is_supported_by_text"]

    # Embedding
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModel.from_pretrained(model_name_or_path).to(device)
    model.eval()

    unique_docs = df["document_text"].drop_duplicates().tolist()
    unique_tags = df["tag_text"].drop_duplicates().tolist()

    doc_embeddings = encode_texts(
        texts=unique_docs,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_doc_length,
        desc="Encoding documents",
    )

    tag_embeddings = encode_texts(
        texts=unique_tags,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_tag_length,
        desc="Encoding tags",
    )

    doc_embedding_map = {text: doc_embeddings[i] for i, text in enumerate(unique_docs)}

    tag_embedding_map = {text: tag_embeddings[i] for i, text in enumerate(unique_tags)}

    # Semantic coherence
    coherence_scores = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Computing semantic coherence"):
        doc_emb = doc_embedding_map[row["document_text"]]
        tag_emb = tag_embedding_map[row["tag_text"]]
        sim = float(np.dot(doc_emb, tag_emb))
        coherence_scores.append(sim)

    df["semantic_coherence"] = coherence_scores

    # Per-document diversity
    per_doc_rows = []

    group_cols = ["baseline", row_col]

    for (baseline, row_index), group in tqdm(
        df.groupby(group_cols),
        desc="Computing diversity",
    ):
        diversity = compute_diversity_for_group(
            group=group,
            tag_embedding_map=tag_embedding_map,
            duplicate_threshold=duplicate_threshold,
        )

        num_tags = len(group)
        hallucinated_count = int(group["is_hallucinated"].sum())
        supported_count = int(group["is_supported_by_text"].sum())

        per_doc_rows.append(
            {
                "baseline": baseline,
                "row_index": row_index,
                "title": group["title"].iloc[0],
                "num_tags": num_tags,
                "supported_tag_count": supported_count,
                "hallucinated_tag_count": hallucinated_count,
                "hallucination_rate": hallucinated_count / num_tags if num_tags > 0 else 0.0,
                "support_rate": supported_count / num_tags if num_tags > 0 else 0.0,
                "mean_semantic_coherence": float(group["semantic_coherence"].mean()),
                "min_semantic_coherence": float(group["semantic_coherence"].min()),
                "max_semantic_coherence": float(group["semantic_coherence"].max()),
                "unique_tag_clusters": diversity["unique_tag_clusters"],
                "diversity_score": diversity["diversity_score"],
                "duplicate_tag_rate": diversity["duplicate_tag_rate"],
                "duplicate_pair_rate": diversity["duplicate_pair_rate"],
            }
        )

    per_doc_df = pd.DataFrame(per_doc_rows)

    # Summary per baseline
    summary_rows = []

    for baseline, group in df.groupby("baseline"):
        doc_group = per_doc_df[per_doc_df["baseline"] == baseline]

        total_tags = len(group)
        hallucinated_tags = int(group["is_hallucinated"].sum())

        summary_rows.append(
            {
                "baseline": baseline,
                "num_documents": int(doc_group["row_index"].nunique()),
                "total_tags": total_tags,
                "hallucination_rate": hallucinated_tags / total_tags if total_tags > 0 else 0.0,
                "mean_semantic_coherence": float(group["semantic_coherence"].mean()),
                "median_semantic_coherence": float(group["semantic_coherence"].median()),
                "mean_diversity_score": float(doc_group["diversity_score"].mean()) if len(doc_group) else 0.0,
                "mean_duplicate_tag_rate": float(doc_group["duplicate_tag_rate"].mean())
                if len(doc_group)
                else 0.0,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(
        by=["hallucination_rate", "mean_semantic_coherence", "mean_diversity_score"],
        ascending=[True, False, False],
    )

    # Save
    per_tag_path = output_dir / "evaluation_per_tag.csv"
    per_doc_path = output_dir / "evaluation_per_document.csv"
    summary_path = output_dir / "evaluation_summary.csv"

    save_cols = [
        "baseline",
        "source_file",
        row_col,
        "title",
        "abstract",
        "tag_text",
        "support_text",
        "is_supported_by_text",
        "is_hallucinated",
        "semantic_coherence",
    ]

    # 원본 column도 같이 보존하고 싶으면 뒤에 붙임
    extra_cols = [c for c in df.columns if c not in save_cols and c not in ["document_text"]]
    per_tag_df = df[save_cols + extra_cols].copy()

    per_tag_df.to_csv(per_tag_path, index=False, encoding="utf-8-sig")
    per_doc_df.to_csv(per_doc_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\nSaved evaluation files:")
    print(f"- per tag     : {per_tag_path}")
    print(f"- per document: {per_doc_path}")
    print(f"- summary     : {summary_path}")

    print("\n=== Evaluation Summary ===")
    print(summary_df)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_paths",
        required=True,
        help="비교할 baseline 결과 CSV 경로들. 쉼표로 구분. 예: keyword.csv,llm.csv,attention.csv",
    )

    parser.add_argument(
        "--baseline_names",
        default=None,
        help="baseline 이름들. 쉼표로 구분. 생략하면 파일명 사용.",
    )

    parser.add_argument("--output_dir", default="tagging_eval_results")

    parser.add_argument(
        "--model_name_or_path",
        default="allenai/scibert_scivocab_uncased",
        help="Semantic coherence 계산용 encoder.",
    )

    parser.add_argument("--title_col", default="title")
    parser.add_argument("--abstract_col", default="abstract")
    parser.add_argument("--row_col", default="row_index")

    parser.add_argument(
        "--tag_col",
        default="auto",
        help="semantic coherence/diversity에 사용할 tag column. auto면 predicted_tag > canonical_tag > normalized_span_text > span_text > evidence_span 순서.",
    )

    parser.add_argument(
        "--support_col",
        default="auto",
        help="hallucination 검사에 사용할 column. auto면 evidence_span > span_text > normalized_span_text > predicted_tag > canonical_tag 순서.",
    )

    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_doc_length", type=int, default=512)
    parser.add_argument("--max_tag_length", type=int, default=64)

    parser.add_argument(
        "--duplicate_threshold",
        type=float,
        default=0.85,
        help="tag embedding cosine similarity가 이 값 이상이면 의미 중복으로 판단.",
    )

    parser.add_argument(
        "--strict_match",
        action="store_true",
        help="켜면 hallucination 검사에서 대소문자/기호 normalize 없이 완전 substring만 인정.",
    )

    args = parser.parse_args()

    input_paths = parse_comma_list(args.input_paths)

    if args.baseline_names is None:
        baseline_names = [Path(p).stem for p in input_paths]
    else:
        baseline_names = parse_comma_list(args.baseline_names)

    if len(input_paths) != len(baseline_names):
        raise ValueError("input_paths 개수와 baseline_names 개수가 같아야 합니다.")

    evaluate(
        input_paths=input_paths,
        baseline_names=baseline_names,
        output_dir=args.output_dir,
        model_name_or_path=args.model_name_or_path,
        title_col=args.title_col,
        abstract_col=args.abstract_col,
        row_col=args.row_col,
        tag_col=args.tag_col,
        support_col=args.support_col,
        encoding=args.encoding,
        batch_size=args.batch_size,
        max_doc_length=args.max_doc_length,
        max_tag_length=args.max_tag_length,
        duplicate_threshold=args.duplicate_threshold,
        strict_match=args.strict_match,
    )
