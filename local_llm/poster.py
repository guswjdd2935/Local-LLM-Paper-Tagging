import argparse
import json
import os
import re
from collections import OrderedDict

import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoModel, AutoTokenizer

# ==========================================================================
# Single paper input
# ==========================================================================
# 아래 TITLE, ABSTRACT에 논문 1편의 제목과 초록을 직접 입력하면 됩니다.
# 터미널에서 --title, --abstract를 넣으면 이 값보다 우선 적용됩니다.
TITLE = """
여기에 논문 제목을 입력하세요.
"""

ABSTRACT = """
여기에 논문 초록을 입력하세요.
"""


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


def contains_korean(text):
    return bool(re.search(r"[가-힣]", safe_text(text)))


def count_words(text):
    text = safe_text(text)
    if not text:
        return 0
    return len(re.findall(r"\b\w+\b", text))


def make_output_dir(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def save_dataframe(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def print_section(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def print_dataframe(df, title, max_rows=None):
    print_section(title)
    if df is None or len(df) == 0:
        print("EMPTY")
        return

    if max_rows is None:
        print(df.to_string(index=False))
    else:
        print(df.head(max_rows).to_string(index=False))
        if len(df) > max_rows:
            print(f"... ({len(df) - max_rows} more rows saved to file)")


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

BAD_POS_PREFIXES = {
    "VB",  # verb family: VB, VBD, VBG, VBN, VBP, VBZ
    "PRP",  # personal pronoun / possessive pronoun
}

BAD_POS_EXACT = {
    "MD",  # modal auxiliary
    "WP",  # wh-pronoun
    "WP$",
}

NOUN_LIKE_POS_PREFIXES = {
    "NN",  # noun family: NN, NNS, NNP, NNPS
    "FW",  # foreign word / technical token
}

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

SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>"}


# ==========================================================================
# Filtering functions
# ==========================================================================
def is_punctuation(word):
    return bool(re.fullmatch(r"[\W_]+", safe_text(word)))


def normalize_word(word):
    word = safe_text(word).lower()
    word = word.strip(".,;:()[]{}\"'`!?")
    return word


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


def get_pos_validation(span_text, pos_cache):
    span_text = normalize_candidate_text(span_text)

    if not span_text:
        return {
            "valid": False,
            "reason": "empty_after_normalization",
            "pos_tags": "",
        }

    if span_text in pos_cache:
        return pos_cache[span_text]

    words = span_text.split()

    if len(words) == 0:
        result = {
            "valid": False,
            "reason": "empty_words",
            "pos_tags": "",
        }
        pos_cache[span_text] = result
        return result

    for w in words:
        if normalize_word(w) in PRONOUN_WORDS:
            result = {
                "valid": False,
                "reason": "contains_pronoun",
                "pos_tags": "",
            }
            pos_cache[span_text] = result
            return result

    try:
        tagged = nltk.pos_tag(words)
    except LookupError:
        ensure_nltk_resources()
        tagged = nltk.pos_tag(words)

    pos_tags = " ".join([f"{word}/{pos}" for word, pos in tagged])
    has_noun_like = False
    valid_token_count = 0

    for word, pos in tagged:
        word_norm = normalize_word(word)

        if not word_norm:
            continue

        if word_norm in PRONOUN_WORDS:
            result = {
                "valid": False,
                "reason": "contains_pronoun",
                "pos_tags": pos_tags,
            }
            pos_cache[span_text] = result
            return result

        if is_bad_pos(word_norm, pos):
            result = {
                "valid": False,
                "reason": f"bad_pos:{word_norm}/{pos}",
                "pos_tags": pos_tags,
            }
            pos_cache[span_text] = result
            return result

        if is_noun_like_pos(pos):
            has_noun_like = True

        if is_content_word(word_norm):
            valid_token_count += 1

    if valid_token_count == 0:
        result = {
            "valid": False,
            "reason": "no_content_word",
            "pos_tags": pos_tags,
        }
        pos_cache[span_text] = result
        return result

    if not has_noun_like:
        result = {
            "valid": False,
            "reason": "no_noun_like_pos",
            "pos_tags": pos_tags,
        }
        pos_cache[span_text] = result
        return result

    if len(words) == 1 and words[0] in GENERIC_SINGLE_WORDS:
        result = {
            "valid": False,
            "reason": "generic_single_word",
            "pos_tags": pos_tags,
        }
        pos_cache[span_text] = result
        return result

    result = {
        "valid": True,
        "reason": "valid",
        "pos_tags": pos_tags,
    }
    pos_cache[span_text] = result
    return result


def is_valid_by_nltk_pos(span_text, pos_cache):
    return bool(get_pos_validation(span_text, pos_cache)["valid"])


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


def validate_span_items(span_items, pos_cache):
    if not span_items:
        return {
            "valid": False,
            "reason": "empty_span_items",
            "normalized_span_text": "",
            "pos_tags": "",
        }

    words = [x["word"] for x in span_items]
    span_text = " ".join(words).strip()

    if not span_text:
        return {
            "valid": False,
            "reason": "empty_span_text",
            "normalized_span_text": "",
            "pos_tags": "",
        }

    normalized = normalize_candidate_text(span_text)

    if not normalized:
        return {
            "valid": False,
            "reason": "empty_after_normalization",
            "normalized_span_text": "",
            "pos_tags": "",
        }

    pos_result = get_pos_validation(normalized, pos_cache)

    return {
        "valid": bool(pos_result["valid"]),
        "reason": pos_result["reason"],
        "normalized_span_text": normalized,
        "pos_tags": pos_result.get("pos_tags", ""),
    }


# ==========================================================================
# WordPiece token merge
# ==========================================================================
def merge_wordpiece_tokens(tokens, scores):
    words = []

    current_word = ""
    current_scores = []
    current_token_indices = []

    for i, (tok, score) in enumerate(zip(tokens, scores)):
        if tok in SPECIAL_TOKENS:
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
                    "word_index": len(words),
                    "word": current_word,
                    "attention_score": float(sum(current_scores) / len(current_scores)),
                    "token_indices": current_token_indices,
                    "token_indices_str": " ".join(map(str, current_token_indices)),
                }
            )

        current_word = tok
        current_scores = [float(score)]
        current_token_indices = [i]

    if current_word:
        words.append(
            {
                "word_index": len(words),
                "word": current_word,
                "attention_score": float(sum(current_scores) / len(current_scores)),
                "token_indices": current_token_indices,
                "token_indices_str": " ".join(map(str, current_token_indices)),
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
# Preprocessing / tokenization debug
# ==========================================================================
def build_preprocessing_rows(title, abstract, combined_text):
    rows = [
        {
            "field": "title",
            "text": title,
            "num_characters": len(title),
            "num_words": count_words(title),
            "contains_korean": contains_korean(title),
        },
        {
            "field": "abstract",
            "text": abstract,
            "num_characters": len(abstract),
            "num_words": count_words(abstract),
            "contains_korean": contains_korean(abstract),
        },
        {
            "field": "combined_text_for_model",
            "text": combined_text,
            "num_characters": len(combined_text),
            "num_words": count_words(combined_text),
            "contains_korean": contains_korean(combined_text),
        },
    ]
    return rows


def build_token_rows(tokens, input_ids, attention_mask, token_type_ids, cls_attn):
    rows = []

    for idx, token in enumerate(tokens):
        rows.append(
            {
                "token_index": idx,
                "token": token,
                "input_id": int(input_ids[idx]),
                "attention_mask": int(attention_mask[idx]),
                "token_type_id": int(token_type_ids[idx]) if token_type_ids is not None else None,
                "is_special_token": token in SPECIAL_TOKENS,
                "is_wordpiece_continuation": token.startswith("##"),
                "cls_attention_score": float(cls_attn[idx]),
            }
        )

    return rows


# ==========================================================================
# Core algorithm with full debug outputs
# ==========================================================================
def extract_debug_outputs(
    text,
    tokenizer,
    model,
    device,
    pos_cache,
    max_length=512,
    max_span_len=4,
    top_k_spans=20,
    score_mode="mean",
    layer_idx=-1,
    combined_alpha=0.3,
    attention_map_top_n=20,
):
    text = safe_text(text)

    if not text:
        raise ValueError("title과 abstract가 모두 비어 있습니다.")

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    )

    model_inputs = inputs.to(device)

    with torch.no_grad():
        outputs = model(
            **model_inputs,
            output_attentions=True,
            return_dict=True,
        )

    input_ids_cpu = inputs["input_ids"][0].detach().cpu().tolist()
    attention_mask_cpu = inputs["attention_mask"][0].detach().cpu().tolist()
    token_type_ids_cpu = None
    if "token_type_ids" in inputs:
        token_type_ids_cpu = inputs["token_type_ids"][0].detach().cpu().tolist()

    tokens = tokenizer.convert_ids_to_tokens(input_ids_cpu)

    last_hidden_state = outputs.last_hidden_state[0]
    attention_mask = model_inputs["attention_mask"]

    document_embedding = mean_pooling(
        outputs.last_hidden_state,
        attention_mask,
    )

    attentions = outputs.attentions
    layer_attn = attentions[layer_idx][0]
    mean_attn = layer_attn.mean(dim=0).detach().cpu()
    cls_attn = mean_attn[0].detach().cpu().tolist()

    token_rows = build_token_rows(
        tokens=tokens,
        input_ids=input_ids_cpu,
        attention_mask=attention_mask_cpu,
        token_type_ids=token_type_ids_cpu,
        cls_attn=cls_attn,
    )

    word_items = merge_wordpiece_tokens(tokens, cls_attn)

    span_debug_rows = []
    valid_candidates = []

    for start in range(len(word_items)):
        for end in range(start, min(start + max_span_len, len(word_items))):
            raw_span_items = word_items[start : end + 1]
            raw_span_words = [x["word"] for x in raw_span_items]
            raw_span_text = " ".join(raw_span_words).strip()

            span_items = clean_span_items(raw_span_items)
            cleaned_span_words = [x["word"] for x in span_items]
            cleaned_span_text = " ".join(cleaned_span_words).strip()

            token_indices = []
            for x in span_items:
                token_indices.extend(x["token_indices"])
            token_indices = sorted(set(token_indices))

            validation = validate_span_items(span_items, pos_cache)
            normalized_span_text = validation["normalized_span_text"]

            row = {
                "raw_start_word_index": start,
                "raw_end_word_index": end,
                "raw_span_text": raw_span_text,
                "cleaned_span_text": cleaned_span_text,
                "normalized_span_text": normalized_span_text,
                "token_indices": " ".join(map(str, token_indices)),
                "is_valid_span": bool(validation["valid"]),
                "filter_reason": validation["reason"],
                "pos_tags": validation.get("pos_tags", ""),
                "attention_score": None,
                "document_similarity": None,
                "normalized_attention_score": None,
                "normalized_document_similarity": None,
                "combined_score": None,
                "is_final_tag": False,
            }

            if not validation["valid"] or len(token_indices) == 0:
                span_debug_rows.append(row)
                continue

            span_attention_scores = [x["attention_score"] for x in span_items]
            token_idx_tensor = torch.tensor(token_indices, device=device)

            span_embedding = last_hidden_state.index_select(
                0,
                token_idx_tensor,
            ).mean(dim=0, keepdim=True)

            span_embedding = F.normalize(span_embedding, p=2, dim=1)

            document_similarity = torch.matmul(
                span_embedding,
                document_embedding.T,
            ).item()

            span_attention_score = score_span(
                span_attention_scores,
                score_mode=score_mode,
            )

            cand = {
                "span_text": cleaned_span_text,
                "normalized_span_text": normalized_span_text,
                "predicted_tag": normalized_span_text,
                "attention_score": float(span_attention_score),
                "document_similarity": float(document_similarity),
                "start_word_index": start,
                "end_word_index": end,
                "token_indices": token_indices,
                "pos_tags": validation.get("pos_tags", ""),
            }
            valid_candidates.append(cand)

            row["attention_score"] = float(span_attention_score)
            row["document_similarity"] = float(document_similarity)
            span_debug_rows.append(row)

    if not valid_candidates:
        return {
            "tokens": tokens,
            "token_rows": token_rows,
            "word_rows": word_items,
            "span_debug_rows": span_debug_rows,
            "valid_candidates": [],
            "final_candidates": [],
            "important_token_rows": [],
            "attention_map_wide": pd.DataFrame(),
            "attention_map_long": pd.DataFrame(),
            "mean_attention_matrix": mean_attn,
        }

    best_by_span = OrderedDict()

    for cand in valid_candidates:
        key = cand["normalized_span_text"].lower()

        if key not in best_by_span:
            best_by_span[key] = cand
        else:
            old = best_by_span[key]
            if cand["attention_score"] > old["attention_score"]:
                best_by_span[key] = cand

    deduped_candidates = list(best_by_span.values())

    attn_values = [x["attention_score"] for x in deduped_candidates]
    min_attn = min(attn_values)
    max_attn = max(attn_values)

    sim_values = [x["document_similarity"] for x in deduped_candidates]
    min_sim = min(sim_values)
    max_sim = max(sim_values)

    scored_candidates = []

    for cand in deduped_candidates:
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

        scored_candidates.append(new_cand)

    scored_candidates = sorted(
        scored_candidates,
        key=lambda x: x["combined_score"],
        reverse=True,
    )

    final_candidates = remove_redundant_spans(
        scored_candidates,
        pos_cache=pos_cache,
        top_k=top_k_spans,
    )

    final_keys = set()
    for cand in final_candidates:
        final_keys.add((cand["normalized_span_text"], tuple(cand["token_indices"])))

    # span_debug_rows에 정규화 score와 최종 선택 여부 반영
    score_lookup = {}
    for cand in scored_candidates:
        score_lookup[(cand["normalized_span_text"], tuple(cand["token_indices"]))] = cand

    for row in span_debug_rows:
        if not row["is_valid_span"]:
            continue

        token_tuple = tuple(int(x) for x in row["token_indices"].split()) if row["token_indices"] else tuple()
        key = (row["normalized_span_text"], token_tuple)
        cand = score_lookup.get(key)

        if cand is not None:
            row["normalized_attention_score"] = cand["normalized_attention_score"]
            row["normalized_document_similarity"] = cand["normalized_document_similarity"]
            row["combined_score"] = cand["combined_score"]
            row["is_final_tag"] = key in final_keys

    important_token_rows, attention_map_wide, attention_map_long = build_important_token_attention_map(
        tokens=tokens,
        token_rows=token_rows,
        mean_attn=mean_attn,
        final_candidates=final_candidates,
        top_n=attention_map_top_n,
    )

    return {
        "tokens": tokens,
        "token_rows": token_rows,
        "word_rows": word_items,
        "span_debug_rows": span_debug_rows,
        "valid_candidates": scored_candidates,
        "final_candidates": final_candidates,
        "important_token_rows": important_token_rows,
        "attention_map_wide": attention_map_wide,
        "attention_map_long": attention_map_long,
        "mean_attention_matrix": mean_attn,
    }


# ==========================================================================
# Important token attention map
# ==========================================================================
def token_is_candidate_for_importance(row):
    token = row["token"]

    if row["attention_mask"] == 0:
        return False

    if row["is_special_token"]:
        return False

    stripped = token[2:] if token.startswith("##") else token

    if is_punctuation(stripped):
        return False

    if not re.search(r"[A-Za-z]", stripped):
        return False

    return True


def build_important_token_attention_map(tokens, token_rows, mean_attn, final_candidates, top_n=20):
    final_token_indices = []
    final_tag_by_token = {}

    for rank, cand in enumerate(final_candidates, start=1):
        tag = cand.get("predicted_tag", cand.get("normalized_span_text", cand.get("span_text", "")))
        for token_idx in cand.get("token_indices", []):
            if token_idx not in final_token_indices:
                final_token_indices.append(token_idx)
            final_tag_by_token.setdefault(token_idx, []).append(f"{rank}:{tag}")

    valid_token_rows = [row for row in token_rows if token_is_candidate_for_importance(row)]
    top_cls_token_indices = [
        row["token_index"]
        for row in sorted(valid_token_rows, key=lambda x: x["cls_attention_score"], reverse=True)
    ]

    selected_indices = []
    for idx in final_token_indices + top_cls_token_indices:
        if idx not in selected_indices:
            selected_indices.append(idx)
        if len(selected_indices) >= top_n:
            break

    selected_rows = []
    token_row_by_index = {row["token_index"]: row for row in token_rows}

    for order, idx in enumerate(selected_indices):
        row = token_row_by_index[idx]
        selected_rows.append(
            {
                "important_order": order + 1,
                "token_index": idx,
                "token": row["token"],
                "cls_attention_score": row["cls_attention_score"],
                "from_final_tag": idx in final_token_indices,
                "final_tags_containing_token": "; ".join(final_tag_by_token.get(idx, [])),
            }
        )

    labels = [f"{row['token']}[{row['token_index']}]" for row in selected_rows]

    matrix = []
    long_rows = []

    for source_row, source_label in zip(selected_rows, labels):
        source_idx = source_row["token_index"]
        wide_row = {"source_token": source_label}

        for target_row, target_label in zip(selected_rows, labels):
            target_idx = target_row["token_index"]
            score = float(mean_attn[source_idx, target_idx].item())
            wide_row[target_label] = score
            long_rows.append(
                {
                    "source_token_index": source_idx,
                    "source_token": source_row["token"],
                    "target_token_index": target_idx,
                    "target_token": target_row["token"],
                    "attention_score": score,
                }
            )

        matrix.append(wide_row)

    attention_map_wide = pd.DataFrame(matrix)
    attention_map_long = pd.DataFrame(long_rows)

    return selected_rows, attention_map_wide, attention_map_long


def save_attention_heatmap(attention_map_wide, output_path):
    if attention_map_wide is None or len(attention_map_wide) == 0:
        return False

    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib을 import할 수 없어 heatmap 이미지는 저장하지 않았습니다.")
        return False

    labels = attention_map_wide["source_token"].tolist()
    matrix = attention_map_wide.drop(columns=["source_token"]).values.astype(float)

    plt.figure(figsize=(max(8, len(labels) * 0.6), max(6, len(labels) * 0.5)))
    plt.imshow(matrix, aspect="auto")
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Target token")
    plt.ylabel("Source token")
    plt.title("Important Token Attention Map")
    plt.colorbar(label="Attention score")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return True


# ==========================================================================
# Main
# ==========================================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output_dir",
        default="single_paper_full_debug_outputs",
        help="중간 과정과 최종 결과를 저장할 폴더",
    )

    parser.add_argument(
        "--model_name_or_path",
        default="allenai/scibert_scivocab_uncased",
        help="영어 논문 초록이면 SciBERT 추천. DAPT 모델이 있으면 해당 경로 입력.",
    )

    parser.add_argument(
        "--title",
        default=None,
        help="명령행에서 직접 입력할 논문 제목. 입력하지 않으면 코드 안의 TITLE 값을 사용합니다.",
    )

    parser.add_argument(
        "--abstract",
        default=None,
        help="명령행에서 직접 입력할 논문 초록. 입력하지 않으면 코드 안의 ABSTRACT 값을 사용합니다.",
    )

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_span_len", type=int, default=4)
    parser.add_argument("--top_k_spans", type=int, default=20)
    parser.add_argument("--attention_map_top_n", type=int, default=20)
    parser.add_argument("--layer_idx", type=int, default=-1)

    parser.add_argument(
        "--score_mode",
        default="mean",
        choices=["mean", "sum", "max"],
        help="span 내부 token attention score를 합칠 방식",
    )

    parser.add_argument(
        "--combined_alpha",
        type=float,
        default=0.3,
        help="최종 score에서 attention 비중. 0.3이면 attention 30%, document similarity 70%.",
    )

    parser.add_argument(
        "--print_all",
        action="store_true",
        help="콘솔에도 모든 token/span/attention map 행을 출력합니다. 미사용 시 일부만 출력하고 전체는 CSV로 저장합니다.",
    )

    parser.add_argument(
        "--save_heatmap",
        action="store_true",
        help="중요 token attention map을 PNG heatmap으로도 저장합니다.",
    )

    args = parser.parse_args()

    ensure_nltk_resources()
    TITLE = """
    Grounded Paper Abstract Tagging System Using Local LLMs and Attention Scores
    """

    ABSTRACT = """
    This paper proposes an attention score-based automatic tagging system for abstracts of academic paper to support accurate reviewer assignment. Existing keyword-based methods have difficulty capturing the actual research topics of papers, while LLM-based methods may generate hallucinated tags that are not grounded in the original text. The proposed method uses SciBERT to extract attention-based candidate spans from titles and abstracts and ranks them by combining attention scores with document-span semantic similarity. Experimental results show that the proposed method reduces hallucination and improves semantic coherence compared with keyword extraction, demonstrating its effectiveness for reliable automatic tag generation.
    """

    output_dir = make_output_dir(args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    title = safe_text(args.title if args.title is not None else TITLE)
    abstract = safe_text(args.abstract if args.abstract is not None else ABSTRACT)
    combined_text = "\n".join([part for part in [title, abstract] if part])

    preprocessing_rows = build_preprocessing_rows(title, abstract, combined_text)
    preprocessing_df = pd.DataFrame(preprocessing_rows)
    save_dataframe(preprocessing_df, os.path.join(output_dir, "01_preprocessing_summary.csv"))

    run_config = {
        "model_name_or_path": args.model_name_or_path,
        "device": str(device),
        "max_length": args.max_length,
        "max_span_len": args.max_span_len,
        "top_k_spans": args.top_k_spans,
        "attention_map_top_n": args.attention_map_top_n,
        "layer_idx": args.layer_idx,
        "score_mode": args.score_mode,
        "combined_alpha": args.combined_alpha,
    }
    with open(os.path.join(output_dir, "00_run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    print_section("0. Run configuration")
    print(json.dumps(run_config, ensure_ascii=False, indent=2))

    print_dataframe(preprocessing_df, "1. Preprocessing output", max_rows=None)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    model = AutoModel.from_pretrained(args.model_name_or_path, attn_implementation="eager").to(device)
    model.eval()

    pos_cache = {}

    debug_outputs = extract_debug_outputs(
        text=combined_text,
        tokenizer=tokenizer,
        model=model,
        device=device,
        pos_cache=pos_cache,
        max_length=args.max_length,
        max_span_len=args.max_span_len,
        top_k_spans=args.top_k_spans,
        score_mode=args.score_mode,
        layer_idx=args.layer_idx,
        combined_alpha=args.combined_alpha,
        attention_map_top_n=args.attention_map_top_n,
    )

    token_df = pd.DataFrame(debug_outputs["token_rows"])
    word_attention_df = pd.DataFrame(debug_outputs["word_rows"])
    span_debug_df = pd.DataFrame(debug_outputs["span_debug_rows"])
    valid_span_df = pd.DataFrame(debug_outputs["valid_candidates"])
    final_tag_df = pd.DataFrame(debug_outputs["final_candidates"])
    important_token_df = pd.DataFrame(debug_outputs["important_token_rows"])
    attention_map_wide_df = debug_outputs["attention_map_wide"]
    attention_map_long_df = debug_outputs["attention_map_long"]

    if len(valid_span_df) > 0:
        valid_span_df = valid_span_df.copy()
        valid_span_df.insert(0, "candidate_rank", range(1, len(valid_span_df) + 1))
        valid_span_df["token_indices"] = valid_span_df["token_indices"].apply(
            lambda xs: " ".join(map(str, xs))
        )

    if len(final_tag_df) > 0:
        final_tag_df = final_tag_df.copy()
        final_tag_df.insert(0, "rank", range(1, len(final_tag_df) + 1))
        final_tag_df["token_indices"] = final_tag_df["token_indices"].apply(lambda xs: " ".join(map(str, xs)))

    save_dataframe(token_df, os.path.join(output_dir, "02_tokenizer_tokens.csv"))
    save_dataframe(word_attention_df, os.path.join(output_dir, "03_word_attention_scores.csv"))
    save_dataframe(span_debug_df, os.path.join(output_dir, "04_all_span_debug.csv"))
    save_dataframe(valid_span_df, os.path.join(output_dir, "05_valid_span_candidates_scored.csv"))
    save_dataframe(important_token_df, os.path.join(output_dir, "06_important_tokens.csv"))
    save_dataframe(
        attention_map_wide_df, os.path.join(output_dir, "07_important_token_attention_map_wide.csv")
    )
    save_dataframe(
        attention_map_long_df, os.path.join(output_dir, "08_important_token_attention_map_long.csv")
    )
    save_dataframe(final_tag_df, os.path.join(output_dir, "09_final_tags.csv"))

    if args.save_heatmap:
        heatmap_path = os.path.join(output_dir, "10_important_token_attention_heatmap.png")
        saved = save_attention_heatmap(attention_map_wide_df, heatmap_path)
        if saved:
            print(f"\nSaved heatmap image to {heatmap_path}")

    if args.print_all:
        max_rows = None
    else:
        max_rows = 30

    print_dataframe(
        token_df, "2. Tokenizer output: tokens + input ids + CLS attention score", max_rows=max_rows
    )
    print_dataframe(word_attention_df, "3. WordPiece-merged word attention scores", max_rows=max_rows)

    if args.print_all:
        print_dataframe(span_debug_df, "4. All span debug output: valid + rejected spans", max_rows=None)
    else:
        valid_only = span_debug_df[span_debug_df["is_valid_span"] == True].copy()
        print_dataframe(
            valid_only,
            "4. Valid span candidates only; rejected spans are saved in 04_all_span_debug.csv",
            max_rows=max_rows,
        )

    print_dataframe(valid_span_df, "5. Scored valid span candidates", max_rows=max_rows)
    print_dataframe(important_token_df, "6. Important tokens used for attention map", max_rows=None)
    print_dataframe(
        attention_map_wide_df,
        "7. Important token attention map, source token attends to target token",
        max_rows=None,
    )
    print_dataframe(final_tag_df, "8. Final tags", max_rows=None)

    print_section("Saved files")
    for filename in [
        "00_run_config.json",
        "01_preprocessing_summary.csv",
        "02_tokenizer_tokens.csv",
        "03_word_attention_scores.csv",
        "04_all_span_debug.csv",
        "05_valid_span_candidates_scored.csv",
        "06_important_tokens.csv",
        "07_important_token_attention_map_wide.csv",
        "08_important_token_attention_map_long.csv",
        "09_final_tags.csv",
    ]:
        print(os.path.join(output_dir, filename))


if __name__ == "__main__":
    main()
