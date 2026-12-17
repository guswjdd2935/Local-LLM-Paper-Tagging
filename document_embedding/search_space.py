import argparse
import csv
import gc
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

CSV_PATH = Path("dataset/한국연구재단학문분류표_영문.csv")
OUTPUT_DIR = Path("dataset/search_space")

MODEL_NAME = "allenai/scibert_scivocab_uncased"

BATCH_SIZE = 64
MAX_LENGTH = 128


# CSV의 실제 열 이름
MAJOR_COLUMN = "대분류명"
MIDDLE_COLUMN = "중분류명"
MINOR_COLUMN = "소분류명"
LABEL_COLUMN = "분류명 (영문)"


# 영문명이 비어 있는 행 보정
MANUAL_LABEL_FIXES = {
    3575: "Dental Hygiene",
    3576: "Clinical Dental Hygiene",
    3577: "Community Dental Hygiene",
    3578: "Dental Hygiene Education",
}


def clean_text(value):

    if value is None:
        return ""

    value = unicodedata.normalize("NFKC", str(value))
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def normalize_text(value):

    return clean_text(value).lower()


# 가끔가다가 분류명에 A/B이 있는 경우 A>B경로를 가지도록
def split_slash_hierarchy(label):

    label = clean_text(label)

    return [clean_text(segment) for segment in re.split(r"\s*/\s*", label) if clean_text(segment)]


def make_node_id(path_text):
    digest = hashlib.sha1(path_text.encode("utf-8")).hexdigest()[:16]

    return "N_" + digest


def infer_source_level(major, middle, minor, label):

    if not middle:
        return "major"

    if not minor:
        return "middle"

    if normalize_text(label) == normalize_text(minor):
        return "minor"

    return "detail"


def make_base_components(source_row):

    level = source_row["source_level"]

    major = source_row["major"]
    middle = source_row["middle"]
    minor = source_row["minor"]
    label = source_row["original_label"]

    if level == "major":
        return [
            {
                "base_level": "major",
                "label": major,
            }
        ]

    if level == "middle":
        return [
            {
                "base_level": "major",
                "label": major,
            },
            {
                "base_level": "middle",
                "label": middle,
            },
        ]

    if level == "minor":
        return [
            {
                "base_level": "major",
                "label": major,
            },
            {
                "base_level": "middle",
                "label": middle,
            },
            {
                "base_level": "minor",
                "label": minor,
            },
        ]

    if level == "detail":
        return [
            {
                "base_level": "major",
                "label": major,
            },
            {
                "base_level": "middle",
                "label": middle,
            },
            {
                "base_level": "minor",
                "label": minor,
            },
            {
                "base_level": "detail",
                "label": label,
            },
        ]


# ============================================================
# 4. CSV 읽기
# ============================================================


def read_source_rows(csv_path):
    csv_path = Path(csv_path)

    source_rows = []

    with csv_path.open(
        mode="r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        required_columns = {
            MAJOR_COLUMN,
            MIDDLE_COLUMN,
            MINOR_COLUMN,
            LABEL_COLUMN,
        }

        actual_columns = set(reader.fieldnames or [])
        # 일부 학문분류표는 열 이름 앞에 표 제목이 한 줄 있다.
        first_row = 2
        if MAJOR_COLUMN not in actual_columns:
            reader = csv.DictReader(file)
            actual_columns = set(reader.fieldnames or [])
            first_row = 3
        missing_columns = required_columns - actual_columns
        if missing_columns:
            raise ValueError(f"Missing taxonomy columns: {sorted(missing_columns)}")

        for csv_row_number, raw_row in enumerate(
            reader,
            start=first_row,
        ):
            major = clean_text(raw_row.get(MAJOR_COLUMN))
            middle = clean_text(raw_row.get(MIDDLE_COLUMN))
            minor = clean_text(raw_row.get(MINOR_COLUMN))
            label = clean_text(raw_row.get(LABEL_COLUMN))

            if not label and csv_path.name in {"final_disciplines.csv", CSV_PATH.name}:
                label = MANUAL_LABEL_FIXES.get(
                    csv_row_number - (first_row - 2),
                    "",
                )

            if not label:
                continue

            source_level = infer_source_level(
                major=major,
                middle=middle,
                minor=minor,
                label=label,
            )

            source_rows.append(
                {
                    "source_id": "SRC_{:05d}".format(csv_row_number),
                    "csv_row_number": csv_row_number,
                    "source_level": source_level,
                    "major": major,
                    "middle": middle,
                    "minor": minor,
                    "original_label": label,
                }
            )

    if not source_rows:
        raise ValueError(f"No usable taxonomy labels in {csv_path}")
    return source_rows


# /도 확장계층으로
def build_expanded_taxonomy(source_rows):

    nodes_by_path = {}
    source_to_generated = []

    for source_row in source_rows:
        components = make_base_components(source_row)

        expanded_path = []
        parent_id = None

        component_expansions = []

        for component in components:
            base_level = component["base_level"]
            original_component_label = component["label"]

            slash_segments = split_slash_hierarchy(original_component_label)

            if not slash_segments:
                raise ValueError(
                    "계층명을 분리할 수 없습니다. CSV 행: {}".format(source_row["csv_row_number"])
                )

            component_generated_from_slash = len(slash_segments) > 1

            generated_segment_ids = []

            for slash_index, segment in enumerate(slash_segments):
                expanded_path.append(segment)

                path_text = " > ".join(expanded_path)
                node_id = make_node_id(path_text)

                if path_text not in nodes_by_path:
                    nodes_by_path[path_text] = {
                        "node_id": node_id,
                        "label": segment,
                        "normalized_label": normalize_text(segment),
                        "parent_id": parent_id,
                        "depth": len(expanded_path),
                        "path": list(expanded_path),
                        "path_text": path_text,
                        "children_ids": set(),
                        "origin_levels": set(),
                        "generated_from_slash": False,
                        "terminal_source_rows": set(),
                    }

                node = nodes_by_path[path_text]

                node["origin_levels"].add(base_level)

                if component_generated_from_slash:
                    node["generated_from_slash"] = True

                generated_segment_ids.append(node_id)
                parent_id = node_id

            component_expansions.append(
                {
                    "base_level": base_level,
                    "original_component_label": (original_component_label),
                    "generated_from_slash": (component_generated_from_slash),
                    "slash_segments": slash_segments,
                    "generated_node_ids": generated_segment_ids,
                }
            )

        terminal_path_text = " > ".join(expanded_path)
        terminal_node = nodes_by_path[terminal_path_text]

        terminal_node["terminal_source_rows"].add(source_row["csv_row_number"])

        source_to_generated.append(
            {
                "source_id": source_row["source_id"],
                "csv_row_number": source_row["csv_row_number"],
                "source_level": source_row["source_level"],
                "original_label": source_row["original_label"],
                "original_columns": {
                    "major": source_row["major"],
                    "middle": source_row["middle"],
                    "minor": source_row["minor"],
                },
                "component_expansions": component_expansions,
                "generated_node_id": terminal_node["node_id"],
                "generated_label": terminal_node["label"],
                "expanded_depth": terminal_node["depth"],
                "expanded_path": terminal_node["path"],
                "expanded_path_text": terminal_node["path_text"],
            }
        )

    # node_id 기준 조회
    nodes_by_id = {node["node_id"]: node for node in nodes_by_path.values()}

    # 자식 목록 생성
    for node in nodes_by_id.values():
        parent_id = node["parent_id"]

        if parent_id is not None:
            if parent_id not in nodes_by_id:
                raise RuntimeError("부모 노드를 찾을 수 없습니다: {}".format(parent_id))

            nodes_by_id[parent_id]["children_ids"].add(node["node_id"])

    # JSON 저장 가능한 구조로 변환
    expanded_nodes = []

    for node in nodes_by_id.values():
        serializable_node = dict(node)

        serializable_node["children_ids"] = sorted(node["children_ids"])

        serializable_node["origin_levels"] = sorted(node["origin_levels"])

        serializable_node["terminal_source_rows"] = sorted(node["terminal_source_rows"])

        expanded_nodes.append(serializable_node)

    expanded_nodes.sort(
        key=lambda item: (
            item["depth"],
            item["path_text"],
        )
    )

    source_to_generated.sort(key=lambda item: item["csv_row_number"])

    return expanded_nodes, source_to_generated


def build_search_entries(expanded_nodes):
    """
    / 확장 후 생성된 각 계층 노드의 label만 검색 항목으로 만든다.

    - 원본 전체 라벨은 별도로 추가하지 않는다.
    - 공백/정규식 기반 개별 단어는 추가하지 않는다.
    - A/B는 taxonomy 확장 단계에서 A와 B 노드로 분리되므로,
      각 노드의 label이 각각 하나의 검색 항목이 된다.
    """

    nodes_by_id = {node["node_id"]: node for node in expanded_nodes}

    entry_map = {}

    def add_entry(term, target_node_id):
        term = clean_text(term)
        normalized_term = normalize_text(term)

        if not normalized_term:
            return

        key = (
            normalized_term,
            target_node_id,
        )

        if key in entry_map:
            return

        target_node = nodes_by_id[target_node_id]

        entry_map[key] = {
            "term": term,
            "normalized_term": normalized_term,
            "entry_types": ["node_label"],
            "target_node_id": target_node_id,
            "target_label": target_node["label"],
            "target_depth": target_node["depth"],
            "target_path": target_node["path"],
            "target_path_text": target_node["path_text"],
            "source_rows": [],
        }

    for node in expanded_nodes:
        add_entry(
            term=node["label"],
            target_node_id=node["node_id"],
        )

    search_entries = list(entry_map.values())

    # 항상 같은 순서로 FAISS ID가 생성되게 정렬
    search_entries.sort(
        key=lambda item: (
            item["target_path_text"],
            item["normalized_term"],
        )
    )

    for faiss_id, entry in enumerate(search_entries):
        entry["faiss_id"] = faiss_id

    return search_entries


def validate_search_entries(
    expanded_nodes,
    search_entries,
):
    """
    / 확장 후 생성된 모든 노드명이 정확히 검색 공간에 들어갔는지 검사한다.
    """

    entry_keys = {
        (
            entry["normalized_term"],
            entry["target_node_id"],
        )
        for entry in search_entries
    }

    expected_keys = {
        (
            normalize_text(node["label"]),
            node["node_id"],
        )
        for node in expanded_nodes
    }

    missing_keys = expected_keys - entry_keys
    unexpected_keys = entry_keys - expected_keys

    invalid_entry_types = [entry for entry in search_entries if entry["entry_types"] != ["node_label"]]

    if missing_keys:
        raise RuntimeError(
            "검색 공간에서 누락된 / 구간 노드가 있습니다. 예시: {}".format(list(missing_keys)[:10])
        )

    if unexpected_keys:
        raise RuntimeError(
            "검색 공간에 노드명 이외의 항목이 들어갔습니다. 예시: {}".format(list(unexpected_keys)[:10])
        )

    if invalid_entry_types:
        raise RuntimeError(
            "허용되지 않은 검색 항목 유형이 있습니다. 예시: {}".format(invalid_entry_types[:10])
        )

    print("/로 분리된 각 계층 구간 검색 항목 검증 완료")


# ============================================================
# 8. SciBERT 임베딩
# ============================================================


def mean_pool_without_special_tokens(
    last_hidden_state,
    attention_mask,
    special_tokens_mask,
):
    """
    [CLS], [SEP], [PAD]를 제외한 실제 토큰 벡터를 평균한다.
    """

    valid_token_mask = attention_mask.bool() & ~special_tokens_mask.bool()

    valid_token_mask = valid_token_mask.unsqueeze(-1)

    masked_hidden_state = last_hidden_state * valid_token_mask

    token_sum = masked_hidden_state.sum(dim=1)

    token_count = valid_token_mask.sum(dim=1).clamp(min=1)

    pooled_embedding = token_sum / token_count

    # 코사인 유사도 검색을 위해 L2 정규화
    pooled_embedding = F.normalize(
        pooled_embedding,
        p=2,
        dim=1,
    )

    return pooled_embedding


def embed_texts(
    texts,
    tokenizer,
    model,
    device,
    batch_size=64,
    max_length=128,
    show_progress=True,
):
    if not texts:
        raise ValueError("임베딩할 검색 항목이 없습니다.")

    all_embeddings = []

    batch_starts = range(
        0,
        len(texts),
        batch_size,
    )

    if show_progress:
        batch_starts = tqdm(
            batch_starts,
            desc="SciBERT embedding",
        )

    model.eval()

    with torch.inference_mode():
        for start_index in batch_starts:
            batch_texts = texts[start_index : start_index + batch_size]

            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
                return_special_tokens_mask=True,
            )

            special_tokens_mask = encoded.pop("special_tokens_mask").to(device)

            encoded = {key: value.to(device) for key, value in encoded.items()}

            outputs = model(**encoded)

            pooled = mean_pool_without_special_tokens(
                last_hidden_state=(outputs.last_hidden_state),
                attention_mask=(encoded["attention_mask"]),
                special_tokens_mask=(special_tokens_mask),
            )

            all_embeddings.append(pooled.cpu().numpy().astype(np.float32))

    embeddings = np.concatenate(
        all_embeddings,
        axis=0,
    )

    return np.ascontiguousarray(
        embeddings,
        dtype=np.float32,
    )


def build_search_space(
    csv_path=CSV_PATH,
    output_dir=OUTPUT_DIR,
    model_name=MODEL_NAME,
    batch_size=BATCH_SIZE,
    max_length=MAX_LENGTH,
):
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # CSV 읽기
    # --------------------------------------------------------

    source_rows = read_source_rows(csv_path)

    source_level_counts = Counter(row["source_level"] for row in source_rows)

    print("원본 CSV 행 수:", len(source_rows))
    print("원본 계층별 행 수:")
    print("  대분류:", source_level_counts["major"])
    print("  중분류:", source_level_counts["middle"])
    print("  소분류:", source_level_counts["minor"])
    print("  세분류:", source_level_counts["detail"])

    expanded_nodes, source_to_generated = build_expanded_taxonomy(source_rows)

    slash_node_count = sum(1 for node in expanded_nodes if node["generated_from_slash"])

    max_depth = max(node["depth"] for node in expanded_nodes)

    print()
    print("확장 계층 노드 수:", len(expanded_nodes))
    print("/로 만들어진 노드 수:", slash_node_count)
    print("최대 계층 깊이:", max_depth)

    # --------------------------------------------------------
    # / 확장 후 생성된 각 계층 구간만 검색 항목으로 생성
    # --------------------------------------------------------

    search_entries = build_search_entries(
        expanded_nodes=expanded_nodes,
    )

    validate_search_entries(
        expanded_nodes=expanded_nodes,
        search_entries=search_entries,
    )

    search_texts = [entry["term"] for entry in search_entries]

    print("검색 항목 수:", len(search_entries))
    print(
        "고유 검색 문자열 수:",
        len({entry["normalized_term"] for entry in search_entries}),
    )

    # --------------------------------------------------------
    # SciBERT 로드
    # --------------------------------------------------------

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print()
    print("임베딩 모델:", model_name)
    print("사용 장치:", device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModel.from_pretrained(model_name).to(device)

    embeddings = embed_texts(
        texts=search_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        show_progress=True,
    )

    embedding_dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(embedding_dimension)

    index.add(embeddings)

    faiss.write_index(
        index,
        str(output_dir / "search_space.faiss"),
    )

    with (output_dir / "taxonomy_nodes.json").open(
        mode="w",
        encoding="utf-8",
    ) as file:
        json.dump(
            expanded_nodes,
            file,
            ensure_ascii=False,
            indent=2,
        )

    with (output_dir / "source_to_generated.json").open(
        mode="w",
        encoding="utf-8",
    ) as file:
        json.dump(
            source_to_generated,
            file,
            ensure_ascii=False,
            indent=2,
        )

    with (output_dir / "search_entries.json").open(
        mode="w",
        encoding="utf-8",
    ) as file:
        json.dump(
            search_entries,
            file,
            ensure_ascii=False,
            indent=2,
        )

    config = {
        "source_csv": csv_path.name,
        "model_name": model_name,
        "embedding_dimension": int(embedding_dimension),
        "embedding_count": int(index.ntotal),
        "source_row_count": len(source_rows),
        "source_level_counts": dict(source_level_counts),
        "expanded_node_count": len(expanded_nodes),
        "slash_node_count": slash_node_count,
        "maximum_depth": max_depth,
        "search_entry_count": len(search_entries),
        "batch_size": batch_size,
        "max_length": max_length,
        "similarity": "cosine",
        "search_entry_rule": (
            "Only labels of slash-expanded taxonomy nodes are indexed; "
            "full slash-containing labels and individual words are excluded"
        ),
        "slash_rule": ("Every slash is expanded as a hierarchy: A/B becomes A > B"),
        "manual_label_fixes": (MANUAL_LABEL_FIXES),
    }

    with (output_dir / "config.json").open(
        mode="w",
        encoding="utf-8",
    ) as file:
        json.dump(
            config,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 70)
    print("검색 공간 생성 완료")
    print("저장 위치:", output_dir.resolve())
    print("FAISS 벡터 수:", index.ntotal)
    print("임베딩 차원:", index.d)
    print("=" * 70)

    # 빌드에 사용한 GPU 메모리 해제
    del embeddings
    del model
    del tokenizer

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class TaxonomySearchEngine:
    def __init__(self, index_dir=OUTPUT_DIR):
        self.index_dir = Path(index_dir)

        required_files = [
            "search_space.faiss",
            "taxonomy_nodes.json",
            "search_entries.json",
            "config.json",
        ]

        for filename in required_files:
            file_path = self.index_dir / filename

            if not file_path.exists():
                raise FileNotFoundError("필요한 파일이 없습니다: {}".format(file_path.resolve()))

        with (self.index_dir / "config.json").open(
            mode="r",
            encoding="utf-8",
        ) as file:
            self.config = json.load(file)

        with (self.index_dir / "taxonomy_nodes.json").open(
            mode="r",
            encoding="utf-8",
        ) as file:
            self.nodes = json.load(file)

        self.nodes_by_id = {node["node_id"]: node for node in self.nodes}

        with (self.index_dir / "search_entries.json").open(
            mode="r",
            encoding="utf-8",
        ) as file:
            self.search_entries = json.load(file)

        self.index = faiss.read_index(str(self.index_dir / "search_space.faiss"))

        if self.index.ntotal != len(self.search_entries):
            raise RuntimeError("FAISS 벡터 수와 search_entries 수가 일치하지 않습니다.")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(self.config["model_name"])

        self.model = AutoModel.from_pretrained(self.config["model_name"]).to(self.device)

        self.model.eval()

    def make_query_parts(self, query):
        query = clean_text(query)

        if not query:
            raise ValueError("검색어가 비어 있습니다.")

        # 검색어 전체나 개별 단어를 추가하지 않고,
        # /로 나눈 각 구간만 검색 단위로 사용한다.
        query_parts = split_slash_hierarchy(query)

        unique_query_parts = []
        seen = set()

        for query_part in query_parts:
            normalized = normalize_text(query_part)

            if not normalized:
                continue

            if normalized in seen:
                continue

            seen.add(normalized)
            unique_query_parts.append(query_part)

        if not unique_query_parts:
            raise ValueError("/로 분리할 수 있는 검색 구간이 없습니다.")

        return unique_query_parts

    def search(
        self,
        query,
        node_top_k=10,
        faiss_top_k_per_part=100,
        minimum_similarity=None,
        exact_match_bonus=0.15,
    ):
        query_parts = self.make_query_parts(query)

        query_embeddings = embed_texts(
            texts=query_parts,
            tokenizer=self.tokenizer,
            model=self.model,
            device=self.device,
            batch_size=max(1, len(query_parts)),
            max_length=self.config["max_length"],
            show_progress=False,
        )

        search_k = min(
            faiss_top_k_per_part,
            self.index.ntotal,
        )

        similarities, faiss_ids = self.index.search(
            query_embeddings,
            search_k,
        )
        node_part_scores = defaultdict(dict)
        node_part_evidence = defaultdict(dict)

        for query_part_index, query_part in enumerate(query_parts):
            normalized_query_part = normalize_text(query_part)

            for similarity, faiss_id in zip(
                similarities[query_part_index],
                faiss_ids[query_part_index],
            ):
                if faiss_id < 0:
                    continue

                similarity = float(similarity)

                if minimum_similarity is not None and similarity < minimum_similarity:
                    continue

                entry = self.search_entries[int(faiss_id)]

                exact_match = normalized_query_part == entry["normalized_term"]

                adjusted_score = similarity

                if exact_match:
                    adjusted_score += exact_match_bonus

                node_id = entry["target_node_id"]

                previous_score = node_part_scores[node_id].get(
                    query_part_index,
                    float("-inf"),
                )

                if adjusted_score > previous_score:
                    node_part_scores[node_id][query_part_index] = adjusted_score

                    node_part_evidence[node_id][query_part_index] = {
                        "query_part": query_part,
                        "matched_term": entry["term"],
                        "entry_types": (entry["entry_types"]),
                        "faiss_id": int(faiss_id),
                        "similarity": similarity,
                        "adjusted_score": (adjusted_score),
                        "exact_match": exact_match,
                    }

        ranked_results = []

        for node_id, part_score_map in node_part_scores.items():
            part_scores = list(part_score_map.values())

            if not part_scores:
                continue

            maximum_score = max(part_scores)
            mean_score = sum(part_scores) / len(part_scores)
            final_score = 0.65 * maximum_score + 0.35 * mean_score

            node = self.nodes_by_id[node_id]

            evidence = list(node_part_evidence[node_id].values())

            evidence.sort(
                key=lambda item: item["adjusted_score"],
                reverse=True,
            )

            ranked_results.append(
                {
                    "node_id": node_id,
                    "label": node["label"],
                    "depth": node["depth"],
                    "parent_id": node["parent_id"],
                    "path": node["path"],
                    # 검색된 노드 깊이까지만 반환
                    "path_text": node["path_text"],
                    "origin_levels": (node["origin_levels"]),
                    "generated_from_slash": (node["generated_from_slash"]),
                    "terminal_source_rows": (node["terminal_source_rows"]),
                    "score": float(final_score),
                    "matched_query_part_count": len(part_scores),
                    "evidence": evidence,
                }
            )

        # 점수가 같으면 더 얕은 노드를 우선
        ranked_results.sort(
            key=lambda item: (
                -item["score"],
                item["depth"],
                item["path_text"],
            )
        )

        results = ranked_results[:node_top_k]

        for rank, result in enumerate(
            results,
            start=1,
        ):
            result["rank"] = rank

        return results


def print_search_results(results):
    if not results:
        print("검색 결과가 없습니다.")
        return

    for result in results:
        print()
        print("=" * 80)
        print(
            "[{}] {}".format(
                result["rank"],
                result["path_text"],
            )
        )
        print("점수: {:.4f}".format(result["score"]))
        print("깊이:", result["depth"])
        print(
            "/ 확장 노드:",
            result["generated_from_slash"],
        )
        print(
            "원래 계층 종류:",
            result["origin_levels"],
        )

        print("검색 근거:")

        for evidence in result["evidence"][:5]:
            print(
                "  {} → {} | similarity={:.4f} | {}".format(
                    evidence["query_part"],
                    evidence["matched_term"],
                    evidence["similarity"],
                    evidence["entry_types"],
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a FAISS index over taxonomy labels.")
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model_name", default=MODEL_NAME)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max_length", type=int, default=MAX_LENGTH)
    args = parser.parse_args()
    build_search_space(args.csv, args.output_dir, args.model_name, args.batch_size, args.max_length)
