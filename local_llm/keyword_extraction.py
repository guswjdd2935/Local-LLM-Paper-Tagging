import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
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


def row_to_text(row, columns):
    parts = []

    for col in columns:
        value = safe_text(row.get(col, ""))

        if value:
            parts.append(value)

    return "\n".join(parts)


# ============================================================
# Keyword filtering
# ============================================================

GENERIC_SINGLE_WORDS = {
    "method",
    "methods",
    "result",
    "results",
    "condition",
    "conditions",
    "study",
    "paper",
    "approach",
    "system",
    "model",
    "models",
    "data",
    "dataset",
    "datasets",
    "analysis",
    "using",
    "based",
    "proposed",
    "resulting",
    "fabricating",
    "effect",
    "effects",
    "performance",
    "experiment",
    "experiments",
    "evaluation",
    "problem",
    "task",
    "technique",
    "techniques",
    "algorithm",
    "algorithms",
    "framework",
    "process",
    "information",
    "time",
    "test",
    "tests",
    "case",
    "cases",
    "value",
    "values",
    "significant",
    "different",
    "important",
    "various",
    "several",
    "application",
    "applications",
    "article",
}

PRONOUN_WORDS = {
    "i",
    "me",
    "my",
    "mine",
    "myself",
    "we",
    "us",
    "our",
    "ours",
    "ourselves",
    "you",
    "your",
    "yours",
    "he",
    "him",
    "his",
    "she",
    "her",
    "hers",
    "they",
    "them",
    "their",
    "theirs",
    "it",
    "its",
    "itself",
    "this",
    "that",
    "these",
    "those",
}

GENERIC_PREFIXES = [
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

BAD_EDGE_WORDS = {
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

COMMON_VERBS = {
    "use",
    "uses",
    "used",
    "using",
    "show",
    "shows",
    "showed",
    "shown",
    "showing",
    "propose",
    "proposes",
    "proposed",
    "proposing",
    "present",
    "presents",
    "presented",
    "presenting",
    "demonstrate",
    "demonstrates",
    "demonstrated",
    "demonstrating",
    "investigate",
    "investigates",
    "investigated",
    "investigating",
    "analyze",
    "analyzes",
    "analyzed",
    "analyzing",
    "evaluate",
    "evaluates",
    "evaluated",
    "evaluating",
    "compare",
    "compares",
    "compared",
    "comparing",
    "obtain",
    "obtains",
    "obtained",
    "obtaining",
    "achieve",
    "achieves",
    "achieved",
    "achieving",
    "improve",
    "improves",
    "improved",
    "improving",
    "provide",
    "provides",
    "provided",
    "providing",
    "apply",
    "applies",
    "applied",
    "applying",
    "develop",
    "develops",
    "developed",
    "developing",
    "extract",
    "extracts",
    "extracted",
    "extracting",
    "predict",
    "predicts",
    "predicted",
    "predicting",
    "classify",
    "classifies",
    "classified",
    "classifying",
    "detect",
    "detects",
    "detected",
    "detecting",
}

TECHNICAL_ING_TERMS = {
    "learning",
    "training",
    "testing",
    "clustering",
    "ranking",
    "embedding",
    "modeling",
    "modelling",
    "mining",
    "monitoring",
    "retrieval",
    "reasoning",
    "tagging",
    "tracking",
    "matching",
    "sampling",
    "mapping",
    "processing",
    "forecasting",
    "segmentation",
}


def normalize_tag(text):
    text = safe_text(text).lower()

    if not text:
        return ""

    text = re.sub(r"[_/\\]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = text.strip(".,;:()[]{}\"'`!?")

    changed = True
    while changed:
        changed = False
        for prefix in GENERIC_PREFIXES:
            prefix_with_space = prefix + " "
            if text.startswith(prefix_with_space):
                text = text[len(prefix_with_space) :].strip()
                changed = True

    words = text.split()

    while words and words[0] in BAD_EDGE_WORDS:
        words = words[1:]

    while words and words[-1] in BAD_EDGE_WORDS:
        words = words[:-1]

    return " ".join(words).strip()


def is_bad_word(word):
    word = normalize_tag(word)

    if not word:
        return True

    if word in ENGLISH_STOP_WORDS:
        return True

    if word in PRONOUN_WORDS:
        return True

    if word in COMMON_VERBS:
        return True

    if len(word) < 3:
        return True

    if word.isdigit:
        pass

    if word.isdigit():
        return True

    if not re.search(r"[a-zA-Z]", word):
        return True

    if word.endswith("ing") and word not in TECHNICAL_ING_TERMS:
        return True

    if word.endswith("ed"):
        allowed_ed = {
            "embedded",
            "distributed",
            "supervised",
            "unsupervised",
            "semi-supervised",
            "structured",
            "unstructured",
        }
        if word not in allowed_ed:
            return True

    return False


def is_valid_tag_phrase(phrase):
    phrase = normalize_tag(phrase)

    if not phrase:
        return False

    words = phrase.split()

    if len(words) == 0:
        return False

    content_words = []

    for w in words:
        if w in PRONOUN_WORDS:
            return False

        if w in COMMON_VERBS:
            return False

        if is_bad_word(w):
            continue

        content_words.append(w)

    if len(content_words) == 0:
        return False

    if len(words) == 1 and words[0] in GENERIC_SINGLE_WORDS:
        return False

    return True


def tokenize_for_tfidf(text):
    text = safe_text(text).lower()

    # 영어/숫자/하이픈 포함 단어 추출
    raw_tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]*", text)

    tokens = []

    for tok in raw_tokens:
        tok = normalize_tag(tok)

        if not tok:
            continue

        if is_bad_word(tok):
            continue

        tokens.append(tok)

    return tokens


def custom_analyzer(max_ngram=4):
    def analyzer(text):
        tokens = tokenize_for_tfidf(text)

        terms = []

        for n in range(1, max_ngram + 1):
            for i in range(len(tokens) - n + 1):
                phrase = " ".join(tokens[i : i + n])
                phrase = normalize_tag(phrase)

                if is_valid_tag_phrase(phrase):
                    terms.append(phrase)

        return terms

    return analyzer


def remove_redundant_tags(tags, top_k):
    selected = []

    for item in tags:
        tag = normalize_tag(item["predicted_tag"])

        if not tag:
            continue

        if not is_valid_tag_phrase(tag):
            continue

        tag_words = set(tag.split())
        tag_len = len(tag.split())
        score = item["score"]

        should_add = True
        replace_index = None

        for idx, sel in enumerate(selected):
            sel_tag = sel["predicted_tag"]
            sel_words = set(sel_tag.split())
            sel_len = len(sel_tag.split())
            sel_score = sel["score"]

            if tag == sel_tag:
                should_add = False
                break

            if tag in sel_tag or sel_tag in tag:
                if tag_len > sel_len and score >= sel_score * 0.85:
                    replace_index = idx
                should_add = False
                break

            if tag_words and sel_words:
                overlap = len(tag_words & sel_words) / min(len(tag_words), len(sel_words))

                if overlap >= 0.8:
                    if tag_len > sel_len and score >= sel_score * 0.85:
                        replace_index = idx
                    should_add = False
                    break

        if replace_index is not None:
            selected[replace_index] = item

        elif should_add:
            selected.append(item)

        if len(selected) >= top_k:
            break

    return selected[:top_k]


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_data", required=True)
    parser.add_argument("--output_path", default="keyword_only_tags.csv")

    parser.add_argument("--title_col", default="title")
    parser.add_argument("--abstract_col", default="abstract")
    parser.add_argument("--encoding", default="utf-8")

    parser.add_argument("--english_only", action="store_true")
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--target_row", type=int, default=None)

    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--max_ngram", type=int, default=4)
    parser.add_argument("--min_df", type=int, default=1)
    parser.add_argument("--max_features", type=int, default=50000)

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

    input_columns = [args.title_col, args.abstract_col]

    docs = []
    row_indices = []
    titles = []
    abstracts = []

    for row_index, row in df.iterrows():
        title = safe_text(row.get(args.title_col, ""))
        abstract = safe_text(row.get(args.abstract_col, ""))

        text = row_to_text(row, input_columns)

        if not text:
            continue

        row_indices.append(row_index)
        titles.append(title)
        abstracts.append(abstract)
        docs.append(text)

    vectorizer = TfidfVectorizer(
        analyzer=custom_analyzer(max_ngram=args.max_ngram),
        min_df=args.min_df,
        max_features=args.max_features,
    )

    tfidf_matrix = vectorizer.fit_transform(docs)
    feature_names = vectorizer.get_feature_names_out()

    output_rows = []

    for doc_idx in tqdm(range(tfidf_matrix.shape[0]), desc="Keyword-only tagging"):
        row = tfidf_matrix.getrow(doc_idx)

        scored_terms = []

        for feature_idx, score in zip(row.indices, row.data):
            tag = feature_names[feature_idx]
            tag = normalize_tag(tag)

            if not is_valid_tag_phrase(tag):
                continue

            scored_terms.append({"predicted_tag": tag, "score": float(score)})

        scored_terms = sorted(scored_terms, key=lambda x: x["score"], reverse=True)
        selected_tags = remove_redundant_tags(scored_terms, top_k=args.top_k)

        print("=" * 100)
        print(f"row_index: {row_indices[doc_idx]}")
        print(f"title: {titles[doc_idx][:150]}")
        print("Keyword-only tags:")

        for rank, item in enumerate(selected_tags, start=1):
            print(f"{rank:2d}. {item['predicted_tag']:50s} | tfidf={item['score']:.6f}")

            output_rows.append(
                {
                    "row_index": row_indices[doc_idx],
                    "title": titles[doc_idx],
                    "abstract": abstracts[doc_idx],
                    "rank": rank,
                    "predicted_tag": item["predicted_tag"],
                    "score_type": "tfidf",
                    "score": item["score"],
                    "baseline": "keyword_only_tfidf",
                }
            )

    out_df = pd.DataFrame(output_rows)
    out_df.to_csv(args.output_path, index=False, encoding="utf-8-sig")

    print(f"\nSaved keyword-only tagging results to {args.output_path}")
