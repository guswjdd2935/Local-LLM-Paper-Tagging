import argparse
import json
import re
import time
from pathlib import Path

import faiss
import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

DEFAULT_INPUT = "dataset/raw_data_en_tag.xlsx"
DEFAULT_SEARCH_SPACE = "dataset/search_space"
DEFAULT_MODEL = "allenai/scibert_scivocab_uncased"
LOCAL_FALLBACK_MODEL = "models/my_bert"

STOPWORDS = {
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "also",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "during",
    "each",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "of",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
}

GENERIC_SINGLE_WORDS = {
    "abstract",
    "accuracy",
    "algorithm",
    "algorithms",
    "analysis",
    "approach",
    "article",
    "case",
    "condition",
    "conditions",
    "data",
    "dataset",
    "datasets",
    "effect",
    "effects",
    "evaluation",
    "experiment",
    "experiments",
    "framework",
    "information",
    "method",
    "methods",
    "model",
    "models",
    "paper",
    "performance",
    "problem",
    "process",
    "proposed",
    "result",
    "results",
    "study",
    "system",
    "task",
    "technique",
    "techniques",
    "test",
    "tests",
    "time",
    "using",
    "value",
    "values",
}

BAD_EDGE_WORDS = STOPWORDS | {"-", "_"}
TOKEN_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9.+#&/-]*")
NOUN_POS_TAGS = {"NN", "NNS", "NNP", "NNPS"}


def safe_text(value):
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalize_phrase(text):
    text = safe_text(text).lower()
    text = text.replace("##", "")
    text = re.sub(r"[_/\\]+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9.+#& -]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" .,:;!?()[]{}\"'")
    words = text.split()
    while words and words[0] in BAD_EDGE_WORDS:
        words = words[1:]
    while words and words[-1] in BAD_EDGE_WORDS:
        words = words[:-1]
    return " ".join(words)


def is_valid_word(word):
    word = normalize_phrase(word)
    if not word or word in STOPWORDS:
        return False
    if len(word) < 2:
        return False
    if word.isdigit():
        return False
    return bool(TOKEN_WORD_RE.search(word))


def is_valid_phrase(phrase):
    phrase = normalize_phrase(phrase)
    if not phrase:
        return False
    words = phrase.split()
    if not words:
        return False
    content_words = [word for word in words if is_valid_word(word)]
    if not content_words:
        return False
    if len(words) == 1 and words[0] in GENERIC_SINGLE_WORDS:
        return False
    return True


def noun_pos_tags(words):
    try:
        return [pos for _, pos in nltk.pos_tag(words)]
    except LookupError:
        return ["NN" if is_valid_word(word) else "" for word in words]


def is_noun_phrase(phrase):
    phrase = normalize_phrase(phrase)
    if not is_valid_phrase(phrase):
        return False
    words = phrase.split()
    tags = noun_pos_tags(words)
    return bool(tags) and all(tag in NOUN_POS_TAGS for tag in tags)


def load_dataframe(path, title_col, abstract_col):
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported input file: {path}")

    missing = [col for col in [title_col, abstract_col] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}. Available columns: {list(df.columns)}")
    return df


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def select_device(device_arg):
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model_and_tokenizer(model_name, device, allow_local_fallback=True):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name, attn_implementation="eager").to(device)
        return tokenizer, model, model_name
    except Exception:
        if not allow_local_fallback or model_name == LOCAL_FALLBACK_MODEL:
            raise
        fallback_path = Path(LOCAL_FALLBACK_MODEL)
        if not fallback_path.exists():
            raise
        tokenizer = AutoTokenizer.from_pretrained(str(fallback_path))
        model = AutoModel.from_pretrained(str(fallback_path), attn_implementation="eager").to(device)
        return tokenizer, model, str(fallback_path)


def valid_token_mask(encoded):
    attention_mask = encoded["attention_mask"][0].bool()
    if "special_tokens_mask" in encoded:
        special_mask = encoded["special_tokens_mask"][0].bool()
        return attention_mask & ~special_mask
    return attention_mask


def mean_pool_embeddings(last_hidden_state, mask):
    mask = mask.to(last_hidden_state.device).float().unsqueeze(-1)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return F.normalize(summed / counts, p=2, dim=1)


def embed_texts(texts, tokenizer, model, device, batch_size=64, max_length=128):
    embeddings = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
                return_special_tokens_mask=True,
            )
            special_mask = encoded.pop("special_tokens_mask").to(device)
            encoded = {key: value.to(device) for key, value in encoded.items()}
            outputs = model(**encoded)
            mask = encoded["attention_mask"].bool() & ~special_mask.bool()
            pooled = mean_pool_embeddings(outputs.last_hidden_state, mask)
            embeddings.append(pooled.cpu().numpy().astype(np.float32))
    return np.ascontiguousarray(np.concatenate(embeddings, axis=0), dtype=np.float32)


def build_words(tokens, valid_positions):
    words = []
    current = None
    for pos in valid_positions:
        token = tokens[pos]
        if token.startswith("##") and current is not None:
            current["text"] += token[2:]
            current["token_indices"].append(pos)
            continue

        cleaned = token.lstrip("Ġ▁").strip()
        if not cleaned:
            continue

        if current is not None:
            words.append(current)
        current = {"text": cleaned, "token_indices": [pos]}

    if current is not None:
        words.append(current)

    words = [word for word in words if is_valid_word(word["text"])]
    pos_tags = noun_pos_tags([normalize_phrase(word["text"]) for word in words])
    for word, pos_tag in zip(words, pos_tags):
        word["pos_tag"] = pos_tag
    return words


def average_attention(attention_matrix, query_indices, key_indices):
    if not query_indices or not key_indices:
        return 0.0
    query = torch.tensor(query_indices, dtype=torch.long, device=attention_matrix.device)
    key = torch.tensor(key_indices, dtype=torch.long, device=attention_matrix.device)
    return float(attention_matrix.index_select(0, query).index_select(1, key).mean().item())


def span_embedding(token_embeddings, token_indices):
    idx = torch.tensor(token_indices, dtype=torch.long, device=token_embeddings.device)
    return F.normalize(token_embeddings.index_select(0, idx).mean(dim=0, keepdim=True), p=2, dim=1)


def collect_span_candidates(
    words,
    attention_matrix,
    token_embeddings,
    document_embedding,
    max_span_words,
    attention_quantile,
):
    if not words:
        return [], []

    adjacent_scores = []
    for left, right in zip(words, words[1:]):
        score = average_attention(attention_matrix, left["token_indices"], right["token_indices"])
        adjacent_scores.append(score)

    threshold = 0.0
    if adjacent_scores:
        threshold = float(np.quantile(np.asarray(adjacent_scores), attention_quantile))

    candidates = []
    for start in range(len(words)):
        span_token_indices = []
        internal_scores = []
        phrase_words = []

        for end in range(start, min(len(words), start + max_span_words)):
            if end > start:
                bridge_score = average_attention(
                    attention_matrix,
                    words[end - 1]["token_indices"],
                    words[end]["token_indices"],
                )
                if bridge_score < threshold:
                    break
                internal_scores.append(bridge_score)

            phrase_words.append(words[end]["text"])
            span_token_indices.extend(words[end]["token_indices"])
            phrase = normalize_phrase(" ".join(phrase_words))
            span_pos_tags = [word.get("pos_tag", "") for word in words[start : end + 1]]

            if not is_valid_phrase(phrase):
                continue
            if not span_pos_tags or not all(pos_tag in NOUN_POS_TAGS for pos_tag in span_pos_tags):
                continue

            cls_attention = average_attention(attention_matrix, [0], span_token_indices)
            internal_attention = float(np.mean(internal_scores)) if internal_scores else cls_attention
            attention_score = float((cls_attention + internal_attention) / 2.0)

            emb = span_embedding(token_embeddings, span_token_indices)
            cosine_score = float(F.cosine_similarity(emb, document_embedding, dim=1).item())
            final_score = attention_score + cosine_score

            candidates.append(
                {
                    "predicted_tag": phrase,
                    "attention_score": attention_score,
                    "cosine_score": cosine_score,
                    "final_score": final_score,
                    "start_word": start,
                    "end_word": end,
                    "token_indices": span_token_indices,
                    "pos_tags": span_pos_tags,
                }
            )

    return candidates


def deduplicate_tags(candidates, top_k):
    selected = []
    candidates = sorted(candidates, key=lambda item: item["final_score"], reverse=True)

    for item in candidates:
        tag = normalize_phrase(item["predicted_tag"])
        if not is_noun_phrase(tag):
            continue

        tag_words = set(tag.split())
        tag_len = len(tag.split())
        should_add = True

        for existing in selected:
            existing_tag = existing["predicted_tag"]
            existing_words = set(existing_tag.split())
            if tag == existing_tag:
                should_add = False
                break
            if tag in existing_tag or existing_tag in tag:
                should_add = False
                break
            if tag_words and existing_words:
                overlap = len(tag_words & existing_words) / min(len(tag_words), len(existing_words))
                if overlap >= 0.75:
                    should_add = False
                    break
            if abs(item["start_word"] - existing["start_word"]) <= 1 and tag_len == len(existing_tag.split()):
                should_add = False
                break

        if should_add:
            clean_item = dict(item)
            clean_item["predicted_tag"] = tag
            clean_item.pop("token_indices", None)
            selected.append(clean_item)
        if len(selected) >= top_k:
            break

    return selected


def extract_tags_for_text(
    text, tokenizer, model, device, top_k, max_length, max_span_words, attention_quantile
):
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=False,
        return_special_tokens_mask=True,
    )
    special_tokens_mask = encoded.pop("special_tokens_mask")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    encoded["special_tokens_mask"] = special_tokens_mask.to(device)

    model.eval()
    with torch.inference_mode():
        model_inputs = {key: value for key, value in encoded.items() if key != "special_tokens_mask"}
        outputs = model(**model_inputs, output_attentions=True)

    mask = valid_token_mask(encoded)
    valid_positions = mask.nonzero(as_tuple=False).flatten().tolist()
    input_ids = encoded["input_ids"][0].detach().cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    words = build_words(tokens, valid_positions)
    if not words:
        return [], []

    token_embeddings = outputs.last_hidden_state[0]
    document_embedding = mean_pool_embeddings(outputs.last_hidden_state, mask.unsqueeze(0))
    attention_matrix = outputs.attentions[-1][0].mean(dim=0)

    candidates = collect_span_candidates(
        words=words,
        attention_matrix=attention_matrix,
        token_embeddings=token_embeddings,
        document_embedding=document_embedding,
        max_span_words=max_span_words,
        attention_quantile=attention_quantile,
    )
    return deduplicate_tags(candidates, top_k=top_k), candidates


class HierarchySearcher:
    def __init__(self, search_space_dir):
        self.search_space_dir = Path(search_space_dir)
        self.index = faiss.read_index(str(self.search_space_dir / "search_space.faiss"))
        self.entries = load_json(self.search_space_dir / "search_entries.json")
        self.nodes = load_json(self.search_space_dir / "taxonomy_nodes.json")
        self.config = load_json(self.search_space_dir / "config.json")
        self.entries_by_id = {int(entry["faiss_id"]): entry for entry in self.entries}

    def search(self, tag, tokenizer, model, device, top_k):
        query_embedding = embed_texts(
            [tag],
            tokenizer=tokenizer,
            model=model,
            device=device,
            batch_size=1,
            max_length=int(self.config.get("max_length", 128)),
        )
        scores, indices = self.index.search(query_embedding, top_k)
        rows = []
        for rank, (score, faiss_id) in enumerate(zip(scores[0], indices[0]), start=1):
            if int(faiss_id) < 0:
                continue
            entry = self.entries_by_id.get(int(faiss_id))
            if entry is None:
                continue
            rows.append(
                {
                    "faiss_rank": rank,
                    "faiss_id": int(faiss_id),
                    "faiss_similarity": float(score),
                    "matched_term": entry.get("term", ""),
                    "entry_types": "|".join(entry.get("entry_types", [])),
                    "target_label": entry.get("target_label", ""),
                    "target_path": " > ".join(entry.get("target_path", [])),
                    "target_path_text": entry.get("target_path_text", ""),
                    "target_depth": entry.get("target_depth", ""),
                    "target_node_id": entry.get("target_node_id", ""),
                }
            )
        return rows


def make_span_rows(row_index, title, candidates):
    rows = []
    for rank, span in enumerate(
        sorted(candidates, key=lambda item: item["final_score"], reverse=True), start=1
    ):
        rows.append(
            {
                "row_index": row_index,
                "title": title,
                "span_rank": rank,
                "span": span["predicted_tag"],
                "attention_score": span["attention_score"],
                "cosine_score": span["cosine_score"],
                "final_score": span["final_score"],
                "span_start_word": span["start_word"],
                "span_end_word": span["end_word"],
                "span_word_count": span["end_word"] - span["start_word"] + 1,
                "pos_tags": "|".join(span.get("pos_tags", noun_pos_tags(span["predicted_tag"].split()))),
            }
        )
    return rows


def make_output_rows(row_index, title, abstract, tags):
    rows = []
    for rank, tag in enumerate(tags, start=1):
        rows.append(
            {
                "row_index": row_index,
                "title": title,
                "abstract": abstract,
                "tag_rank": rank,
                "final_tag": tag["predicted_tag"],
                "attention_score": tag["attention_score"],
                "cosine_score": tag["cosine_score"],
                "final_score": tag["final_score"],
                "span_start_word": tag["start_word"],
                "span_end_word": tag["end_word"],
            }
        )
    return rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--title_col", default="title")
    parser.add_argument("--abstract_col", default="abstract")
    parser.add_argument("--search_space_dir", default=DEFAULT_SEARCH_SPACE)
    parser.add_argument("--model_name", default=DEFAULT_MODEL)
    parser.add_argument("--output_dir", default="output/hierarchical")
    parser.add_argument("--top_k_tags", type=int, default=2)
    parser.add_argument("--faiss_top_k", type=int, default=2)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_span_words", type=int, default=5)
    parser.add_argument("--attention_quantile", type=float, default=0.75)
    parser.add_argument("--target_row", type=int, default=None)
    parser.add_argument("--start_row", type=int, default=0)
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no_local_fallback", action="store_true")
    parser.add_argument("--no_progress", action="store_true")
    parser.add_argument("--append", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = select_device(args.device)
    tokenizer, model, loaded_model_name = load_model_and_tokenizer(
        args.model_name,
        device=device,
        allow_local_fallback=not args.no_local_fallback,
    )
    hierarchy_searcher = HierarchySearcher(args.search_space_dir)

    df = load_dataframe(args.input, args.title_col, args.abstract_col)
    if args.target_row is not None:
        df = df.iloc[[args.target_row]].copy()
    else:
        if args.start_row < 0:
            raise ValueError("--start_row must be >= 0")
        df = df.iloc[args.start_row :].copy()
        if args.max_rows is not None:
            df = df.iloc[: args.max_rows].copy()

    tagging_rows = []
    hierarchy_rows = []
    span_rows = []
    sample_timings = []
    run_start = time.perf_counter()

    iterator = tqdm(df.iterrows(), total=len(df), desc="Hierarchical tagging", disable=args.no_progress)
    for row_index, row in iterator:
        title = safe_text(row.get(args.title_col, ""))
        abstract = safe_text(row.get(args.abstract_col, ""))
        text = "\n".join(part for part in [title, abstract] if part)
        if not text:
            continue

        sample_start = time.perf_counter()
        tags, spans = extract_tags_for_text(
            text=text,
            tokenizer=tokenizer,
            model=model,
            device=device,
            top_k=args.top_k_tags,
            max_length=args.max_length,
            max_span_words=args.max_span_words,
            attention_quantile=args.attention_quantile,
        )
        span_rows.extend(make_span_rows(row_index, title, spans))

        for tag_rank, tag in enumerate(tags, start=1):
            matches = hierarchy_searcher.search(
                tag=tag["predicted_tag"],
                tokenizer=tokenizer,
                model=model,
                device=device,
                top_k=args.faiss_top_k,
            )
            for match in matches:
                hierarchy_rows.append(
                    {
                        "row_index": row_index,
                        "title": title,
                        "tag_rank": tag_rank,
                        "final_tag": tag["predicted_tag"],
                        **match,
                    }
                )

        elapsed = time.perf_counter() - sample_start
        sample_timings.append(
            {
                "row_index": int(row_index),
                "inference_seconds": elapsed,
                "tag_count": len(tags),
            }
        )
        tagging_rows.extend(make_output_rows(row_index, title, abstract, tags))

    total_elapsed = time.perf_counter() - run_start
    processed_count = len(sample_timings)
    average_time = total_elapsed / processed_count if processed_count else 0.0

    tagging_path = output_dir / "tagging_results.csv"
    hierarchy_path = output_dir / "faiss_hierarchy_results.csv"
    span_path = output_dir / "span_candidates.csv"
    timings_csv_path = output_dir / "sample_timings_all.csv"

    append_tagging = args.append and tagging_path.exists()
    append_hierarchy = args.append and hierarchy_path.exists()
    append_span = args.append and span_path.exists()
    append_timings = args.append and timings_csv_path.exists()

    pd.DataFrame(tagging_rows).to_csv(
        tagging_path,
        mode="a" if append_tagging else "w",
        header=not append_tagging,
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(hierarchy_rows).to_csv(
        hierarchy_path,
        mode="a" if append_hierarchy else "w",
        header=not append_hierarchy,
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(span_rows).to_csv(
        span_path,
        mode="a" if append_span else "w",
        header=not append_span,
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(sample_timings).to_csv(
        timings_csv_path,
        mode="a" if append_timings else "w",
        header=not append_timings,
        index=False,
        encoding="utf-8-sig",
    )

    all_timings = (
        pd.read_csv(timings_csv_path).to_dict(orient="records")
        if timings_csv_path.exists()
        else sample_timings
    )
    first_timing = all_timings[0] if all_timings else {}
    write_json(output_dir / "sample_timing.json", first_timing)
    write_json(output_dir / "sample_timings_all.json", all_timings)
    all_processed_count = len(all_timings)
    all_total_seconds = float(sum(float(item.get("inference_seconds", 0.0)) for item in all_timings))
    all_average_seconds = all_total_seconds / all_processed_count if all_processed_count else 0.0
    write_json(
        output_dir / "summary_timing.json",
        {
            "processed_sample_count": all_processed_count,
            "current_chunk_sample_count": processed_count,
            "current_chunk_wall_seconds": total_elapsed,
            "total_inference_seconds": all_total_seconds,
            "average_inference_seconds_per_sample": all_average_seconds,
        },
    )
    write_json(
        output_dir / "config_used.json",
        {
            "input": args.input,
            "title_col": args.title_col,
            "abstract_col": args.abstract_col,
            "search_space_dir": args.search_space_dir,
            "requested_model_name": args.model_name,
            "loaded_model_name": loaded_model_name,
            "device": str(device),
            "top_k_tags": args.top_k_tags,
            "faiss_top_k": args.faiss_top_k,
            "tag_pos_constraint": "nouns_only",
            "noun_pos_tags": sorted(NOUN_POS_TAGS),
            "max_length": args.max_length,
            "max_span_words": args.max_span_words,
            "attention_quantile": args.attention_quantile,
            "target_row": args.target_row,
            "start_row": args.start_row,
            "max_rows": args.max_rows,
            "no_progress": args.no_progress,
            "append": args.append,
        },
    )

    print(f"Saved tagging results: {output_dir / 'tagging_results.csv'}")
    print(f"Saved hierarchy results: {output_dir / 'faiss_hierarchy_results.csv'}")
    print(f"Saved span candidates: {output_dir / 'span_candidates.csv'}")
    print(f"Processed samples: {processed_count}")
    print(f"Average seconds/sample: {average_time:.6f}")


if __name__ == "__main__":
    main()
