import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# =====================================================================================================================================
# 영문 실험은 한글이 포함된 행을 제외한다.
def data_split(df, val_ratio=0.1, test_ratio=0.1, mode="eng"):
    if mode == "eng":
        has_korean_df = df.map(lambda x: bool(re.search(r"[가-힣]", str(x))) if pd.notna(x) else False)
        row_has_korean = has_korean_df.any(axis=1)
        eng = df[~row_has_korean].copy()

        train, val = train_test_split(eng, test_size=val_ratio, random_state=42)
        val, test = train_test_split(val, test_size=test_ratio, random_state=42)

    else:
        train, val = train_test_split(df, test_size=val_ratio, random_state=42)
        val, test = train_test_split(val, test_size=test_ratio, random_state=42)

    train = train[["title", "abstract"]].astype(str)
    val = val[["title", "abstract"]].astype(str)
    test = test[["title", "abstract"]].astype(str)
    print(f"train: {len(train)}, validation: {len(val)}, test: {len(test)}")
    return train, val, test


# =====================================================================================================================================
# 모든 columns 돌면서 title + abstract (column 하나)
def combine_columns(row, input_cols):
    parts = []

    for col in input_cols:
        value = row.get(col, "")

        if pd.isna(value):
            continue

        if isinstance(value, list):
            value = " ".join([str(v).strip() for v in value if pd.notna(v)])
        else:
            value = str(value).strip()

        if value:
            parts.append(value)

    return "\n".join(parts)


# =====================================================================================================================================
# 모든 columns 돌면서 title + abstract (column 하나)
def build_text_dataset(df, input_cols):
    from datasets import Dataset

    texts = []

    for _, row in df.iterrows():
        text = combine_columns(row, input_cols)

        if isinstance(text, list):
            text = " ".join(map(str, text))

        text = str(text).strip()

        if text:
            texts.append(text)

    return Dataset.from_dict({"text": texts})


def safe_to_text(value):
    if value is None:
        return ""

    # list, tuple, ndarray 같은 경우 문자열로 합치기
    if isinstance(value, (list, tuple, np.ndarray)):
        items = []
        for v in value:
            if v is None:
                continue
            if pd.isna(v):
                continue
            v = str(v).strip()
            if v:
                items.append(v)
        return " ".join(items)

    # 일반 값 처리
    if pd.isna(value):
        return ""

    return str(value).strip()


def tokenize_function(examples, tokenizer):
    texts = examples["text"]

    # batched=True일 때 texts는 list여야 함
    texts = [safe_to_text(t) for t in texts]
    texts = [t for t in texts if t]

    return tokenizer(
        texts,
        truncation=True,
        max_length=512,
        padding=False,
    )
