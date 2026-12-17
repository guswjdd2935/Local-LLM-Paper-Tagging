import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .label_utils import LABEL_ID_COLUMNS, LEVELS, normalize_label

COLUMN_CANDIDATES = {
    "title": ["title", "Title", "paper_title", "raw_data_title", "논문제목", "제목"],
    "abstract": ["abstract", "Abstract", "abst", "raw_data_abstract", "초록", "요약"],
    "major": ["major", "Major", "대분류", "large_category", "category_1"],
    "middle": ["middle", "Middle", "중분류", "medium_category", "category_2"],
    "minor": ["minor", "Minor", "소분류", "small_category", "category_3"],
    "detail": ["detail", "Detail", "세분류", "sub_category", "category_4"],
    "paper_id": ["paper_id", "Paper_ID", "id", "ID", "논문ID", "관리번호"],
}


def resolve_path(path: str, base_dir: Optional[Path] = None) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = (base_dir or Path.cwd()) / resolved
    return resolved.resolve()


def ensure_file_exists(path: Path, description: str) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"{description} file not found: {path}")


def _text_or_empty(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def _find_column(
    df: pd.DataFrame,
    logical_name: str,
    explicit_column: Optional[str] = None,
    required: bool = True,
) -> Optional[str]:
    if explicit_column:
        if explicit_column in df.columns:
            return explicit_column
        raise ValueError(f"Column override for '{logical_name}' was not found: {explicit_column}")

    candidates = COLUMN_CANDIDATES[logical_name]
    columns = list(df.columns)
    for candidate in candidates:
        if candidate in columns:
            return candidate

    normalized_lookup = {str(column).strip().lower(): column for column in columns}
    for candidate in candidates:
        match = normalized_lookup.get(candidate.strip().lower())
        if match is not None:
            return str(match)

    if required:
        raise ValueError(
            f"Could not find required '{logical_name}' column. "
            f"Candidates: {candidates}. Available columns: {columns}"
        )
    return None


def load_taxonomy_csv(path: Path) -> pd.DataFrame:
    ensure_file_exists(path, "Taxonomy CSV")
    last_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(
        f"Could not read taxonomy CSV with common Korean/UTF-8 encodings: {path}"
    ) from last_error


def load_paper_dataframe(
    paper_path: Path,
    column_overrides: Optional[Dict[str, Optional[str]]] = None,
    require_labels: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    ensure_file_exists(paper_path, "Paper data")
    raw_df = pd.read_excel(paper_path)
    if raw_df.empty:
        raise ValueError(f"Paper data file is empty: {paper_path}")

    column_overrides = column_overrides or {}
    column_map: Dict[str, Optional[str]] = {}
    column_map["title"] = _find_column(raw_df, "title", column_overrides.get("title"), required=True)
    column_map["abstract"] = _find_column(raw_df, "abstract", column_overrides.get("abstract"), required=True)
    column_map["paper_id"] = _find_column(
        raw_df, "paper_id", column_overrides.get("paper_id"), required=False
    )
    for level in LEVELS:
        column_map[level] = _find_column(
            raw_df,
            level,
            column_overrides.get(level),
            required=require_labels,
        )

    prepared = pd.DataFrame()
    prepared["source_row_index"] = raw_df.index.astype(int)
    if column_map["paper_id"]:
        prepared["paper_id"] = raw_df[column_map["paper_id"]].map(_text_or_empty)
    else:
        prepared["paper_id"] = raw_df.index.astype(str)

    prepared["title"] = raw_df[column_map["title"]].map(_text_or_empty)
    prepared["abstract"] = raw_df[column_map["abstract"]].map(_text_or_empty)
    prepared["paper_text"] = (prepared["title"] + " " + prepared["abstract"]).str.strip()

    for level in LEVELS:
        source_column = column_map[level]
        if source_column is None:
            prepared[level] = None
        else:
            prepared[level] = raw_df[source_column].map(normalize_label)

    prepared = prepared[prepared["paper_text"].str.len() > 0].reset_index(drop=True)
    prepared["row_id"] = np.arange(len(prepared), dtype=int)
    if prepared.empty:
        raise ValueError("No rows remain after removing records with both empty title and abstract.")
    return prepared, column_map


def _can_stratify(labels: pd.Series, test_size: float) -> bool:
    labels = labels.fillna("__MISSING__").astype(str)
    counts = labels.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        return False
    test_count = math.ceil(len(labels) * test_size)
    train_count = len(labels) - test_count
    return test_count >= len(counts) and train_count >= len(counts)


def _split_with_optional_stratify(
    indices: np.ndarray,
    labels: pd.Series,
    test_size: float,
    seed: int,
    split_name: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    strategy = {
        "split_name": split_name,
        "requested_stratify_column": "major",
        "stratified": False,
        "fallback_reason": None,
    }
    stratify = labels if _can_stratify(labels, test_size) else None
    if stratify is None:
        strategy["fallback_reason"] = (
            "Stratified split unavailable because class counts or split sizes are too small."
        )

    try:
        left, right = train_test_split(
            indices,
            test_size=test_size,
            random_state=seed,
            shuffle=True,
            stratify=stratify,
        )
        strategy["stratified"] = stratify is not None
        return np.asarray(left), np.asarray(right), strategy
    except ValueError as exc:
        strategy["fallback_reason"] = str(exc)
        left, right = train_test_split(
            indices,
            test_size=test_size,
            random_state=seed,
            shuffle=True,
            stratify=None,
        )
        return np.asarray(left), np.asarray(right), strategy


def create_train_valid_test_split(
    df: pd.DataFrame,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    if len(df) < 3:
        raise ValueError("At least 3 rows are required to create train/valid/test splits.")

    indices = np.arange(len(df))
    major_labels = df["major"].fillna("__MISSING__").astype(str)
    train_idx, temp_idx, first_strategy = _split_with_optional_stratify(
        indices,
        major_labels,
        test_size=max(0.2, 2 / len(df)),
        seed=seed,
        split_name="train_vs_valid_test",
    )

    temp_major_labels = major_labels.iloc[temp_idx]
    valid_idx, test_idx, second_strategy = _split_with_optional_stratify(
        temp_idx,
        temp_major_labels,
        test_size=0.5,
        seed=seed,
        split_name="valid_vs_test",
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    valid_df = df.iloc[valid_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    split_info = {
        "random_state": seed,
        "ratio": {"train": 0.8, "valid": 0.1, "test": 0.1},
        "counts": {"train": len(train_df), "valid": len(valid_df), "test": len(test_df)},
        "strategies": [first_strategy, second_strategy],
        "train_row_ids": train_df["row_id"].astype(int).tolist(),
        "valid_row_ids": valid_df["row_id"].astype(int).tolist(),
        "test_row_ids": test_df["row_id"].astype(int).tolist(),
        "train_paper_ids": train_df["paper_id"].astype(str).tolist(),
        "valid_paper_ids": valid_df["paper_id"].astype(str).tolist(),
        "test_paper_ids": test_df["paper_id"].astype(str).tolist(),
    }
    return train_df, valid_df, test_df, split_info


def save_data_splits(split_info: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(split_info, file, ensure_ascii=False, indent=2)


class PaperDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int) -> None:
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[index]
        encoded = self.tokenizer(
            row["paper_text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors=None,
        )
        item = {key: torch.tensor(value, dtype=torch.long) for key, value in encoded.items()}
        for level, column in LABEL_ID_COLUMNS.items():
            item[f"labels_{level}"] = torch.tensor(int(row.get(column, -100)), dtype=torch.long)
        return item
