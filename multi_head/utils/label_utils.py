import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

LEVELS = ["major", "middle", "minor", "detail"]
LABEL_ID_COLUMNS = {
    "major": "label_major",
    "middle": "label_middle",
    "minor": "label_minor",
    "detail": "label_detail",
}


def normalize_label(value: object) -> Optional[str]:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    return text


def _unique_normalized(values: Iterable[object]) -> List[str]:
    labels = {label for label in (normalize_label(value) for value in values) if label is not None}
    return sorted(labels)


def build_label_encoders(df: pd.DataFrame, label_columns: Dict[str, str]) -> Dict[str, Dict[str, object]]:
    encoders: Dict[str, Dict[str, object]] = {}
    for level in LEVELS:
        column = label_columns[level]
        classes = _unique_normalized(df[column])
        if not classes:
            raise ValueError(f"No non-empty labels found for hierarchy level '{level}' in column '{column}'.")
        label_to_id = {label: index for index, label in enumerate(classes)}
        id_to_label = {str(index): label for label, index in label_to_id.items()}
        encoders[level] = {
            "level": level,
            "column": column,
            "classes": classes,
            "label_to_id": label_to_id,
            "id_to_label": id_to_label,
            "ignore_index": -100,
        }
    return encoders


def apply_label_encoders(
    df: pd.DataFrame,
    encoders: Dict[str, Dict[str, object]],
    label_columns: Dict[str, str],
) -> pd.DataFrame:
    output = df.copy()
    for level in LEVELS:
        column = label_columns[level]
        label_to_id = encoders[level]["label_to_id"]
        label_ids = []
        for value in output[column]:
            label = normalize_label(value)
            label_ids.append(label_to_id[label] if label in label_to_id else -100)
        output[LABEL_ID_COLUMNS[level]] = label_ids
    return output


def inverse_label_id(label_id: int, encoder: Dict[str, object]) -> str:
    if int(label_id) == -100:
        return ""
    return str(encoder["id_to_label"].get(str(int(label_id)), ""))


def inverse_label_ids(label_ids: Iterable[int], encoder: Dict[str, object]) -> List[str]:
    return [inverse_label_id(label_id, encoder) for label_id in label_ids]


def label_counts(encoders: Dict[str, Dict[str, object]]) -> Dict[str, int]:
    return {level: len(encoders[level]["classes"]) for level in LEVELS}


def save_label_encoders(encoders: Dict[str, Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(encoders, file, ensure_ascii=False, indent=2)


def load_label_encoders(path: Path) -> Dict[str, Dict[str, object]]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)
