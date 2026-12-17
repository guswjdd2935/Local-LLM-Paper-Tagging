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
from tqdm.auto import tqdm

from .utils import (
    BAD_POS_EXACT,
    BAD_POS_PREFIXES,
    DEFAULT_DATA_PATH,
    DEFAULT_SEARCH_SPACE_DIR,
    NOUN_LIKE_POS_PREFIXES,
    TECHNICAL_VERB_FORM_TERMS,
    is_common_or_generic_word,
    is_content_word,
    load_checkpoint,
    masked_mean_pool,
    normalize_candidate_text,
    normalize_text,
    normalize_token,
    row_to_document,
    safe_text,
    split_dataframe,
    write_json,
)

DEFAULT_CHECKPOINT = "checkpoints/keyword_train/best"
DEFAULT_OUTPUT_DIR = "output/keyword_train"
TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9.+#&-]*")


def load_inference_dataframe(path, max_rows=None):
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported input file: {path}")

    required = ["title", "abstract"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}. Available columns: {list(df.columns)}")

    if max_rows is not None:
        df = df.iloc[:max_rows].copy()
    return df.reset_index(drop=False).rename(columns={"index": "source_row_index"})


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_DATA_PATH)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--search_space_dir", default=DEFAULT_SEARCH_SPACE_DIR)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target_row", type=int, default=None)
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--split", choices=["all", "train", "validation", "test"], default="all")
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--top_k_tags", type=int, default=2)
    parser.add_argument("--faiss_top_k", type=int, default=1)
    parser.add_argument("--min_span_words", type=int, default=2)
    parser.add_argument("--max_span_words", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no_progress", action="store_true")
    return parser.parse_args()


def select_device(device_arg):
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_valid_word(word):
    return is_content_word(word) and bool(TOKEN_RE.search(normalize_text(word)))


def noun_pos_tags(words):
    try:
        return [pos for _, pos in nltk.pos_tag(words)]
    except LookupError:
        return ["NN" if is_valid_word(word) else "" for word in words]


def build_words(tokens, valid_mask, scores):
    words = []
    current = None
    valid_positions = valid_mask.nonzero(as_tuple=False).flatten().tolist()
    for pos in valid_positions:
        token = tokens[pos]
        cleaned = normalize_token(token)
        if not cleaned:
            continue
        if token.startswith("##") and current is not None:
            current["text"] += cleaned
            current["token_indices"].append(pos)
            current["scores"].append(float(scores[pos]))
            continue
        if current is not None:
            words.append(current)
        current = {"text": cleaned, "token_indices": [pos], "scores": [float(scores[pos])]}
    if current is not None:
        words.append(current)

    words = [word for word in words if is_valid_word(word["text"])]
    pos_tags = noun_pos_tags([word["text"] for word in words])
    for word, pos_tag in zip(words, pos_tags):
        word["pos_tag"] = pos_tag
        word["score"] = float(np.mean(word["scores"]))
    return words


def is_bad_pos(word, pos_tag):
    word = normalize_text(word)
    if word in TECHNICAL_VERB_FORM_TERMS:
        return False
    if pos_tag in BAD_POS_EXACT:
        return True
    return any(pos_tag.startswith(prefix) for prefix in BAD_POS_PREFIXES)


def is_noun_like_pos(pos_tag):
    return any(pos_tag.startswith(prefix) for prefix in NOUN_LIKE_POS_PREFIXES)


def is_valid_span_text(words, pos_tags, common_terms, min_span_words, max_span_words):
    normalized = normalize_candidate_text(" ".join(words))
    if not normalized:
        return False, ""
    normalized_words = normalized.split()
    if len(normalized_words) < min_span_words or len(normalized_words) > max_span_words:
        return False, ""
    content_words = [word for word in normalized_words if is_content_word(word)]
    if not content_words:
        return False, ""
    if all(is_common_or_generic_word(word, common_terms) for word in content_words):
        return False, ""
    has_noun_like = False
    for word, pos_tag in zip(words, pos_tags):
        if is_bad_pos(word, pos_tag):
            return False, ""
        if is_noun_like_pos(pos_tag):
            has_noun_like = True
    if not has_noun_like:
        return False, ""
    return True, normalized


def remove_redundant_span_candidates(candidates):
    selected = []
    for cand in sorted(candidates, key=lambda item: item["importance_score"], reverse=True):
        cand_text = cand["span"]
        cand_words = set(cand_text.split())
        cand_len = len(cand_words)
        should_add = True
        replace_index = None
        for idx, sel in enumerate(selected):
            sel_text = sel["span"]
            sel_words = set(sel_text.split())
            sel_len = len(sel_words)
            if cand_text == sel_text:
                should_add = False
                break
            if cand_text in sel_text or sel_text in cand_text:
                if cand_len > sel_len and cand["importance_score"] >= sel["importance_score"] * 0.85:
                    replace_index = idx
                should_add = False
                break
            if cand_words and sel_words:
                overlap = len(cand_words & sel_words) / max(1, min(len(cand_words), len(sel_words)))
                if overlap >= 0.8:
                    if cand_len > sel_len and cand["importance_score"] >= sel["importance_score"] * 0.85:
                        replace_index = idx
                    should_add = False
                    break
        if replace_index is not None:
            selected[replace_index] = cand
        elif should_add:
            selected.append(cand)
    return sorted(selected, key=lambda item: item["importance_score"], reverse=True)


def make_span_candidates(words, min_span_words=2, max_span_words=5, common_terms=None):
    common_terms = set(common_terms or [])
    candidates = []
    for start in range(len(words)):
        phrase_words = []
        pos_tags = []
        scores = []
        for end in range(start, min(len(words), start + max_span_words)):
            phrase_words.append(words[end]["text"])
            pos_tags.append(words[end]["pos_tag"])
            scores.append(words[end]["score"])
            valid, normalized_phrase = is_valid_span_text(
                phrase_words,
                pos_tags,
                common_terms,
                min_span_words=min_span_words,
                max_span_words=max_span_words,
            )
            if not valid:
                continue
            candidates.append(
                {
                    "span": normalized_phrase,
                    "importance_score": float(np.mean(scores)),
                    "span_start_word": start,
                    "span_end_word": end,
                    "span_word_count": len(normalized_phrase.split()),
                    "pos_tags": "|".join(pos_tags),
                }
            )
    return remove_redundant_span_candidates(candidates)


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
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            token_embeddings, _ = model(
                input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
            )
            pooled = masked_mean_pool(token_embeddings, encoded["attention_mask"])
            embeddings.append(pooled.cpu().numpy().astype(np.float32))
    return np.ascontiguousarray(np.concatenate(embeddings, axis=0), dtype=np.float32)


class FaissHierarchySearcher:
    def __init__(self, search_space_dir):
        self.search_space_dir = Path(search_space_dir)
        self.index = faiss.read_index(str(self.search_space_dir / "search_space.faiss"))
        with (self.search_space_dir / "search_entries.json").open("r", encoding="utf-8") as file:
            entries = json.load(file)
        self.entries_by_id = {int(entry["faiss_id"]): entry for entry in entries}
        with (self.search_space_dir / "config.json").open("r", encoding="utf-8") as file:
            self.config = json.load(file)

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
                    "target_label": entry.get("target_label", ""),
                    "target_path": " > ".join(entry.get("target_path", [])),
                    "target_path_text": entry.get("target_path_text", ""),
                    "target_depth": entry.get("target_depth", ""),
                    "target_node_id": entry.get("target_node_id", ""),
                }
            )
        return rows


def infer_one(text, tokenizer, model, device, max_length, min_span_words, max_span_words, common_terms):
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=False,
        return_special_tokens_mask=True,
    )
    special_mask = encoded.pop("special_tokens_mask").to(device)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        _, token_scores = model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"])
    token_scores = token_scores[0].detach().cpu().numpy()
    valid_mask = (encoded["attention_mask"][0].bool() & ~special_mask[0].bool()).cpu()
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0].detach().cpu().tolist())
    words = build_words(tokens, valid_mask, token_scores)
    return make_span_candidates(
        words,
        min_span_words=min_span_words,
        max_span_words=max_span_words,
        common_terms=common_terms,
    )


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    tokenizer, model, checkpoint_config = load_checkpoint(args.checkpoint, device=device)
    common_terms = set(checkpoint_config.get("common_terms", []))
    searcher = FaissHierarchySearcher(args.search_space_dir)

    df = load_inference_dataframe(args.input, max_rows=None)
    split_counts = {"all": int(len(df))}
    if args.split != "all":
        train_df, validation_df, test_df = split_dataframe(
            df,
            seed=args.split_seed,
            train_ratio=0.6,
            val_ratio=0.1,
            test_ratio=0.3,
        )
        split_frames = {"train": train_df, "validation": validation_df, "test": test_df}
        split_counts.update({name: int(len(frame)) for name, frame in split_frames.items()})
        df = split_frames[args.split].copy()

    if args.target_row is not None:
        df = df.iloc[[args.target_row]].copy()
    elif args.max_rows is not None:
        df = df.iloc[: args.max_rows].copy()

    tagging_rows = []
    span_rows = []
    hierarchy_rows = []
    timings = []
    run_start = time.perf_counter()

    iterator = tqdm(df.iterrows(), total=len(df), desc="keyword inference", disable=args.no_progress)
    for row_index, row in iterator:
        text = row_to_document(row)
        if not text:
            continue
        sample_start = time.perf_counter()
        spans = infer_one(
            text=text,
            tokenizer=tokenizer,
            model=model,
            device=device,
            max_length=args.max_length,
            min_span_words=args.min_span_words,
            max_span_words=args.max_span_words,
            common_terms=common_terms,
        )
        for rank, span in enumerate(spans, start=1):
            span_rows.append(
                {
                    "row_index": int(row.get("source_row_index", row_index)),
                    "title": safe_text(row.get("title", "")),
                    "span_rank": rank,
                    **span,
                }
            )
        final_tags = spans[: args.top_k_tags]
        source_row_index = int(row.get("source_row_index", row_index))
        tag_texts = [tag["span"] for tag in final_tags]
        for tag_rank, tag in enumerate(final_tags, start=1):
            tagging_rows.append(
                {
                    "row_index": source_row_index,
                    "title": safe_text(row.get("title", "")),
                    "abstract": safe_text(row.get("abstract", "")),
                    "tag_rank": tag_rank,
                    "final_tag": tag["span"],
                    "importance_score": tag["importance_score"],
                    "span_start_word": tag["span_start_word"],
                    "span_end_word": tag["span_end_word"],
                    "span_word_count": tag.get("span_word_count", len(tag["span"].split())),
                }
            )
        if tag_texts:
            combined_query = " ; ".join(tag_texts)
            for match in searcher.search(combined_query, tokenizer, model, device, args.faiss_top_k):
                hierarchy_rows.append(
                    {
                        "row_index": source_row_index,
                        "title": safe_text(row.get("title", "")),
                        "final_tag_1": tag_texts[0] if len(tag_texts) > 0 else "",
                        "final_tag_2": tag_texts[1] if len(tag_texts) > 1 else "",
                        "tag_count": len(tag_texts),
                        "combined_faiss_query": combined_query,
                        **match,
                    }
                )
        elapsed = time.perf_counter() - sample_start
        timings.append(
            {
                "row_index": int(row.get("source_row_index", row_index)),
                "inference_seconds": elapsed,
                "tag_count": len(final_tags),
            }
        )

    total_elapsed = time.perf_counter() - run_start
    pd.DataFrame(tagging_rows).to_csv(output_dir / "tagging_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(span_rows).to_csv(output_dir / "span_candidates.csv", index=False, encoding="utf-8-sig")
    hierarchy_df = pd.DataFrame(hierarchy_rows)
    hierarchy_df.to_csv(output_dir / "faiss_hierarchy_results.csv", index=False, encoding="utf-8-sig")
    if not hierarchy_df.empty:
        distribution_specs = {
            "target_label": "faiss_distribution_by_target_label.csv",
            "target_path_text": "faiss_distribution_by_path.csv",
            "target_depth": "faiss_distribution_by_depth.csv",
            "matched_term": "faiss_distribution_by_matched_term.csv",
        }
        distribution_summary = {
            "total_faiss_rows": int(len(hierarchy_df)),
            "faiss_query_mode": "combined_top2_tags",
        }
        for column, filename in distribution_specs.items():
            if column not in hierarchy_df.columns:
                continue
            dist = hierarchy_df[column].fillna("").astype(str).value_counts().reset_index()
            dist.columns = [column, "count"]
            dist["ratio"] = dist["count"] / max(len(hierarchy_df), 1)
            dist.to_csv(output_dir / filename, index=False, encoding="utf-8-sig")
            distribution_summary[f"unique_{column}_count"] = int(len(dist))
            distribution_summary[f"top_{column}"] = dist.head(20).to_dict(orient="records")
        write_json(output_dir / "faiss_distribution_summary.json", distribution_summary)
    else:
        write_json(
            output_dir / "faiss_distribution_summary.json",
            {
                "total_faiss_rows": 0,
                "faiss_query_mode": "combined_top2_tags",
            },
        )
    pd.DataFrame(timings).to_csv(output_dir / "sample_timings_all.csv", index=False, encoding="utf-8-sig")
    write_json(output_dir / "sample_timing.json", timings[0] if timings else {})
    average_seconds = total_elapsed / len(timings) if timings else 0.0
    write_json(
        output_dir / "summary_timing.json",
        {
            "processed_sample_count": len(timings),
            "total_inference_seconds": total_elapsed,
            "average_inference_seconds_per_sample": average_seconds,
        },
    )
    write_json(
        output_dir / "config_used.json",
        {
            "input": args.input,
            "selected_split": args.split,
            "split_seed": args.split_seed,
            "split_counts": split_counts,
            "processed_rows_after_selection": int(len(df)),
            "checkpoint": args.checkpoint,
            "search_space_dir": args.search_space_dir,
            "checkpoint_config": checkpoint_config,
            "top_k_tags": args.top_k_tags,
            "faiss_top_k": args.faiss_top_k,
            "faiss_query_mode": "combined_top2_tags",
            "max_length": args.max_length,
            "min_span_words": args.min_span_words,
            "max_span_words": args.max_span_words,
            "common_terms_count": len(common_terms),
            "noun_only": True,
            "device": str(device),
        },
    )
    print(f"Saved tagging results: {output_dir / 'tagging_results.csv'}")
    print(f"Saved span candidates: {output_dir / 'span_candidates.csv'}")
    print(f"Saved FAISS hierarchy results: {output_dir / 'faiss_hierarchy_results.csv'}")
    print(f"Processed samples: {len(timings)}")
    if timings:
        print(f"First sample seconds: {timings[0]['inference_seconds']:.6f}")
    print(f"Average seconds/sample: {average_seconds:.6f}")


if __name__ == "__main__":
    main()
