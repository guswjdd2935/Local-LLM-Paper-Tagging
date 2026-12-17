import argparse
import re

import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


# ==========================================================================
# NLTK resource
# ==========================================================================
def ensure_nltk_resources():
    try:
        nltk.pos_tag(["test"])
    except LookupError:
        try:
            nltk.download("averaged_perceptron_tagger_eng")
        except Exception:
            pass

        try:
            nltk.download("averaged_perceptron_tagger")
        except Exception:
            pass


# ==========================================================================
# Basic utils
# ==========================================================================
# data type 확인
def safe_text(value):
    if value is None:
        return ""

    if isinstance(value, (list, tuple, np.ndarray)):  # type 확인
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


def row_to_text(row, columns, include_col_name=False):
    parts = []

    for col in columns:
        value = safe_text(row.get(col, ""))

        if not value:
            continue

        if include_col_name:
            parts.append(f"{col}: {value}")
        else:
            parts.append(value)

    return "\n".join(parts)


# ==========================================================================
# Embedding
# ==========================================================================
def mean_pooling(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()

    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)

    pooled = summed / counts
    pooled = F.normalize(pooled, p=2, dim=1)

    return pooled


# ==========================================================================
# Filtering resources
# ==========================================================================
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
    "yourself",
    "yourselves",
    "he",
    "him",
    "his",
    "himself",
    "she",
    "her",
    "hers",
    "herself",
    "they",
    "them",
    "their",
    "theirs",
    "themselves",
    "it",
    "its",
    "itself",
    "this",
    "that",
    "these",
    "those",
    "who",
    "whom",
    "whose",
    "which",
    "what",
}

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

# Penn Treebank POS tags
BAD_POS_PREFIXES = {
    "VB",  # VB, VBD, VBG, VBN, VBP, VBZ
    "PRP",  # PRP, PRP$
}

BAD_POS_EXACT = {
    "MD",  # modal auxiliary: can, may, should...
    "WP",  # wh-pronoun
    "WP$",
}

NOUN_LIKE_POS_PREFIXES = {
    "NN",  # NN, NNS, NNP, NNPS
    "FW",  # foreign word / technical token
}

# VBG/VBN으로 잡힐 수 있지만 기술 용어로 살리고 싶은 단어
TECHNICAL_VERB_FORM_TERMS = {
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
    "retrieving",
    "reasoning",
    "tagging",
    "tracking",
    "matching",
    "sampling",
    "mapping",
    "processing",
    "forecasting",
    "scheduling",
    "segmentation",
    "supervised",
    "unsupervised",
    "semi-supervised",
    "distributed",
    "embedded",
    "structured",
    "unstructured",
}


# ==========================================================================
# Filtering functions
# ==========================================================================
def is_punctuation(word):
    return bool(re.fullmatch(r"[\W_]+", word))


# 단어 정규화
def normalize_word(word):
    word = safe_text(word).lower()
    word = word.strip(".,;:()[]{}\"'`!?")
    return word


# 사용가능한 단어인지 확인
def is_content_word(word):
    word = normalize_word(word)

    if not word:
        return False

    if word in ENGLISH_STOP_WORDS:
        return False

    if word in PRONOUN_WORDS:
        return False

    if len(word) < 3:
        return False

    if word.isdigit():
        return False

    if is_punctuation(word):
        return False

    if not re.search(r"[A-Za-z]", word):
        return False

    return True


def normalize_candidate_text(text):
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

    text = " ".join(words)
    text = re.sub(r"\s+", " ", text)
    text = text.strip(".,;:()[]{}\"'`!?")

    return text


def is_bad_pos(word, pos):
    word = normalize_word(word)

    if word in TECHNICAL_VERB_FORM_TERMS:
        return False

    if pos in BAD_POS_EXACT:
        return True

    if any(pos.startswith(prefix) for prefix in BAD_POS_PREFIXES):
        return True

    return False


def is_noun_like_pos(pos):
    return any(pos.startswith(prefix) for prefix in NOUN_LIKE_POS_PREFIXES)


def is_valid_by_nltk_pos(span_text, pos_cache):
    span_text = normalize_candidate_text(span_text)

    if not span_text:
        return False

    if span_text in pos_cache:
        return pos_cache[span_text]

    words = span_text.split()

    if len(words) == 0:
        pos_cache[span_text] = False
        return False

    for w in words:
        if normalize_word(w) in PRONOUN_WORDS:
            pos_cache[span_text] = False
            return False

    try:
        tagged = nltk.pos_tag(words)
    except LookupError:
        ensure_nltk_resources()
        tagged = nltk.pos_tag(words)

    has_noun_like = False
    valid_token_count = 0

    for word, pos in tagged:
        word_norm = normalize_word(word)

        if not word_norm:
            continue

        if word_norm in PRONOUN_WORDS:
            pos_cache[span_text] = False
            return False

        if is_bad_pos(word_norm, pos):
            pos_cache[span_text] = False
            return False

        if is_noun_like_pos(pos):
            has_noun_like = True

        if is_content_word(word_norm):
            valid_token_count += 1

    if valid_token_count == 0:
        pos_cache[span_text] = False
        return False

    if not has_noun_like:
        pos_cache[span_text] = False
        return False

    if len(words) == 1 and words[0] in GENERIC_SINGLE_WORDS:
        pos_cache[span_text] = False
        return False

    pos_cache[span_text] = True
    return True


def clean_span_items(span_items):
    cleaned = []

    for item in span_items:
        word = safe_text(item["word"])

        if not word:
            continue

        if is_punctuation(word):
            continue

        cleaned.append(item)

    if not cleaned:
        return []

    start = 0
    end = len(cleaned) - 1

    while start <= end and not is_content_word(cleaned[start]["word"]):
        start += 1

    while end >= start and not is_content_word(cleaned[end]["word"]):
        end -= 1

    if start > end:
        return []

    return cleaned[start : end + 1]


def is_valid_span(span_items, pos_cache):
    if not span_items:
        return False

    words = [x["word"] for x in span_items]
    span_text = " ".join(words).strip()

    if not span_text:
        return False

    normalized = normalize_candidate_text(span_text)

    if not normalized:
        return False

    if not is_valid_by_nltk_pos(normalized, pos_cache):
        return False

    return True


# ==========================================================================
# WordPiece token merge
# ==========================================================================
def merge_wordpiece_tokens(tokens, scores):
    words = []

    current_word = ""
    current_scores = []
    current_token_indices = []

    special_tokens = {"[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>"}

    for i, (tok, score) in enumerate(zip(tokens, scores)):
        if tok in special_tokens:
            continue

        if tok.startswith("##"):
            piece = tok[2:]

            if current_word:
                current_word += piece
                current_scores.append(float(score))
                current_token_indices.append(i)

            continue

        if current_word:
            words.append(
                {
                    "word": current_word,
                    "attention_score": float(sum(current_scores) / len(current_scores)),
                    "token_indices": current_token_indices,
                }
            )

        current_word = tok
        current_scores = [float(score)]
        current_token_indices = [i]

    if current_word:
        words.append(
            {
                "word": current_word,
                "attention_score": float(sum(current_scores) / len(current_scores)),
                "token_indices": current_token_indices,
            }
        )

    return words


def score_span(span_scores, score_mode):
    if score_mode == "sum":
        return float(sum(span_scores))

    if score_mode == "max":
        return float(max(span_scores))

    return float(sum(span_scores) / len(span_scores))


# ==========================================================================
# Redundancy removal
# ==========================================================================
def remove_redundant_spans(candidates, pos_cache, top_k=20):
    normalized_candidates = []

    for cand in candidates:
        normalized_text = normalize_candidate_text(cand["span_text"])

        if not normalized_text:
            continue

        if not is_valid_by_nltk_pos(normalized_text, pos_cache):
            continue

        new_cand = dict(cand)
        new_cand["normalized_span_text"] = normalized_text
        new_cand["predicted_tag"] = normalized_text

        normalized_candidates.append(new_cand)

    normalized_candidates = sorted(
        normalized_candidates,
        key=lambda x: x.get("combined_score", x.get("document_similarity", 0.0)),
        reverse=True,
    )

    selected = []

    for cand in normalized_candidates:
        cand_text = cand["normalized_span_text"]
        cand_words = set(cand_text.split())
        cand_len = len(cand_text.split())
        cand_score = cand.get("combined_score", cand.get("document_similarity", 0.0))

        should_add = True
        replace_index = None

        for idx, sel in enumerate(selected):
            sel_text = sel["normalized_span_text"]
            sel_words = set(sel_text.split())
            sel_len = len(sel_text.split())
            sel_score = sel.get("combined_score", sel.get("document_similarity", 0.0))

            if cand_text == sel_text:
                should_add = False
                break

            if cand_text in sel_text or sel_text in cand_text:
                if cand_len > sel_len and cand_score >= sel_score * 0.85:
                    replace_index = idx
                should_add = False
                break

            if len(cand_words) > 0 and len(sel_words) > 0:
                overlap = len(cand_words & sel_words) / min(len(cand_words), len(sel_words))

                if overlap >= 0.8:
                    if cand_len > sel_len and cand_score >= sel_score * 0.85:
                        replace_index = idx
                    should_add = False
                    break

        if replace_index is not None:
            selected[replace_index] = cand

        elif should_add:
            selected.append(cand)

        if len(selected) >= top_k:
            break

    selected = sorted(
        selected,
        key=lambda x: x.get("combined_score", x.get("document_similarity", 0.0)),
        reverse=True,
    )

    return selected[:top_k]


# ==========================================================================
# Core algorithm
# ==========================================================================
def extract_attention_span_candidates_with_doc_similarity(
    text,
    tokenizer,
    model,
    device,
    pos_cache,
    max_length=512,
    max_span_len=4,
    top_k_spans=50,
    score_mode="mean",
    layer_idx=-1,
    combined_alpha=0.3,
):
    text = safe_text(text)

    if not text:
        return []

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    ).to(device)

    with torch.no_grad():
        outputs = model(
            **inputs,
            output_attentions=True,
            return_dict=True,
        )

    input_ids = inputs["input_ids"][0].detach().cpu()
    tokens = tokenizer.convert_ids_to_tokens(input_ids.tolist())

    last_hidden_state = outputs.last_hidden_state[0]
    attention_mask = inputs["attention_mask"]

    document_embedding = mean_pooling(
        outputs.last_hidden_state,
        attention_mask,
    )

    attentions = outputs.attentions
    layer_attn = attentions[layer_idx][0]
    mean_attn = layer_attn.mean(dim=0)

    cls_attn = mean_attn[0].detach().cpu().tolist()

    word_items = merge_wordpiece_tokens(tokens, cls_attn)

    candidates = []

    for start in range(len(word_items)):
        for end in range(start, min(start + max_span_len, len(word_items))):
            raw_span_items = word_items[start : end + 1]
            span_items = clean_span_items(raw_span_items)

            if not is_valid_span(span_items, pos_cache):
                continue

            span_words = [x["word"] for x in span_items]
            span_attention_scores = [x["attention_score"] for x in span_items]
            span_text = " ".join(span_words).strip()
            normalized_span_text = normalize_candidate_text(span_text)

            if not normalized_span_text:
                continue

            token_indices = []
            for x in span_items:
                token_indices.extend(x["token_indices"])

            token_indices = sorted(set(token_indices))

            if len(token_indices) == 0:
                continue

            token_idx_tensor = torch.tensor(token_indices, device=device)

            span_embedding = last_hidden_state.index_select(
                0,
                token_idx_tensor,
            ).mean(dim=0, keepdim=True)

            span_embedding = F.normalize(span_embedding, p=2, dim=1)

            document_similarity = torch.matmul(span_embedding, document_embedding.T).item()

            span_attention_score = score_span(
                span_attention_scores,
                score_mode=score_mode,
            )

            candidates.append(
                {
                    "span_text": span_text,
                    "normalized_span_text": normalized_span_text,
                    "predicted_tag": normalized_span_text,
                    "attention_score": float(span_attention_score),
                    "document_similarity": float(document_similarity),
                    "start_word_index": start,
                    "end_word_index": end,
                    "token_indices": token_indices,
                }
            )

    if not candidates:
        return []

    best_by_span = {}

    for cand in candidates:
        key = cand["normalized_span_text"].lower()

        if key not in best_by_span:
            best_by_span[key] = cand
        else:
            old = best_by_span[key]
            if cand["attention_score"] > old["attention_score"]:
                best_by_span[key] = cand

    candidates = list(best_by_span.values())

    attn_values = [x["attention_score"] for x in candidates]
    min_attn = min(attn_values)
    max_attn = max(attn_values)

    sim_values = [x["document_similarity"] for x in candidates]
    min_sim = min(sim_values)
    max_sim = max(sim_values)

    final_candidates = []

    for cand in candidates:
        if max_attn > min_attn:
            norm_attn = (cand["attention_score"] - min_attn) / (max_attn - min_attn)
        else:
            norm_attn = 0.0

        if max_sim > min_sim:
            norm_sim = (cand["document_similarity"] - min_sim) / (max_sim - min_sim)
        else:
            norm_sim = 0.0

        combined_score = combined_alpha * norm_attn + (1.0 - combined_alpha) * norm_sim

        new_cand = dict(cand)
        new_cand["normalized_attention_score"] = float(norm_attn)
        new_cand["normalized_document_similarity"] = float(norm_sim)
        new_cand["combined_score"] = float(combined_score)

        final_candidates.append(new_cand)

    final_candidates = sorted(
        final_candidates,
        key=lambda x: x["combined_score"],
        reverse=True,
    )

    final_candidates = remove_redundant_spans(
        final_candidates,
        pos_cache=pos_cache,
        top_k=top_k_spans,
    )

    return final_candidates


# ==========================================================================
# Main
# ==========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_data", required=True)
    parser.add_argument("--output_path", default="span_docsim_nltk_tagging_results.csv")

    parser.add_argument(
        "--model_name_or_path",
        default="allenai/scibert_scivocab_uncased",
        help="영어 논문 초록이면 SciBERT 추천. DAPT 모델이 있으면 해당 경로 입력.",
    )

    parser.add_argument("--title_col", default="title")
    parser.add_argument("--abstract_col", default="abstract")
    parser.add_argument("--encoding", default="utf-8")

    parser.add_argument("--english_only", action="store_true")

    parser.add_argument(
        "--target_row",
        type=int,
        default=None,
        help="필터링 후 iloc 기준 특정 row만 실행. 예: 0",
    )

    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="앞에서부터 일부 row만 실행.",
    )

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_span_len", type=int, default=4)
    parser.add_argument("--top_k_spans", type=int, default=20)

    parser.add_argument(
        "--score_mode",
        default="mean",
        choices=["mean", "sum", "max"],
    )

    parser.add_argument(
        "--combined_alpha",
        type=float,
        default=0.3,
        help="최종 score에서 attention 비중. 0.3이면 attention 30%, document similarity 70%.",
    )

    args = parser.parse_args()

    ensure_nltk_resources()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.input_data, encoding=args.encoding)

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

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    model = AutoModel.from_pretrained(args.model_name_or_path, attn_implementation="eager").to(device)
    model.eval()

    pos_cache = {}

    output_rows = []
    input_columns = [args.title_col, args.abstract_col]

    for row_index, row in tqdm(df.iterrows(), total=len(df), desc="Extracting span tags"):
        title = safe_text(row.get(args.title_col, ""))
        abstract = safe_text(row.get(args.abstract_col, ""))

        text = row_to_text(
            row,
            columns=input_columns,
            include_col_name=False,
        )

        if not text:
            continue

        span_candidates = extract_attention_span_candidates_with_doc_similarity(
            text=text,
            tokenizer=tokenizer,
            model=model,
            device=device,
            pos_cache=pos_cache,
            max_length=args.max_length,
            max_span_len=args.max_span_len,
            top_k_spans=args.top_k_spans,
            score_mode=args.score_mode,
            layer_idx=-1,
            combined_alpha=args.combined_alpha,
        )

        print("=" * 100)
        print(f"row_index: {row_index}")
        print(f"title: {title[:150]}")
        print("Predicted noun-like tags from span candidates:")

        for rank, cand in enumerate(span_candidates, start=1):
            predicted_tag = cand.get("predicted_tag", cand["span_text"])
            normalized_span_text = cand.get("normalized_span_text", predicted_tag)

            print(
                f"{rank:2d}. {predicted_tag:50s} | "
                f"raw_span='{cand['span_text']}' | "
                f"attn={cand['attention_score']:.6f} | "
                f"doc_sim={cand['document_similarity']:.4f} | "
                f"combined={cand['combined_score']:.4f}"
            )

            output_rows.append(
                {
                    "row_index": row_index,
                    "title": title,
                    "abstract": abstract,
                    "rank": rank,
                    "predicted_tag": predicted_tag,
                    "span_text": cand["span_text"],
                    "normalized_span_text": normalized_span_text,
                    "attention_score": cand["attention_score"],
                    "normalized_attention_score": cand["normalized_attention_score"],
                    "document_similarity": cand["document_similarity"],
                    "normalized_document_similarity": cand["normalized_document_similarity"],
                    "combined_score": cand["combined_score"],
                    "start_word_index": cand["start_word_index"],
                    "end_word_index": cand["end_word_index"],
                    "token_indices": " ".join(map(str, cand["token_indices"])),
                }
            )

    out_df = pd.DataFrame(output_rows)
    out_df.to_csv(args.output_path, index=False, encoding="utf-8-sig")

    print(f"\nSaved results to {args.output_path}")
