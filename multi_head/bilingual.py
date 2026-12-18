"""Single SciBERT inference with optional Korean and English paper fields."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from .utils.label_utils import LEVELS, inverse_label_id, load_label_encoders
from .utils.model_registry import get_model_config
from .utils.model_utils import get_device, load_classifier

FIELDS = ("title", "abstract", "title_eng", "abstract_eng")
ORDER = ("title", "title_eng", "abstract", "abstract_eng")
DEFAULT = Path(__file__).resolve().parents[1] / "output/bilingual/selected"


def clean(value):
    if pd.isna(value):
        return ""
    text = " ".join(str(value).split())
    return "" if text.casefold() in {"nan", "none", "null", "<na>"} else text


def allocate(lengths, budget):
    """Share fairly, reallocating unused space to the longer field."""
    sizes = {}
    for key in sorted(lengths, key=lengths.get):
        sizes[key] = min(lengths[key], budget // (len(lengths) - len(sizes)))
        budget -= sizes[key]
    return sizes


def pack(parts, tok, limit=512, *, order=FIELDS):
    present = {k: parts[k] for k in order if parts.get(k)}
    if not present:
        raise ValueError("제목이나 초록을 하나 이상 입력해 주세요.")
    budget = limit - 1 - len(present)
    if budget < len(present):
        raise ValueError("입력 길이 제한이 너무 짧습니다.")
    titles = {k: len(v) for k, v in present.items() if k.startswith("title")}
    abstracts = {k: len(v) for k, v in present.items() if k.startswith("abstract")}
    sizes = allocate(titles, budget - len(abstracts))
    sizes.update(allocate(abstracts, budget - sum(sizes.values())))
    ids = [tok.cls_token_id]
    for key, values in present.items():
        ids.extend(values[: sizes[key]])
        ids.append(tok.sep_token_id)
    return ids


def encode_fields(row, tok):
    result = {}
    for k in FIELDS:
        text = clean(row.get(k))
        if text:
            result[k] = tok.encode(text, add_special_tokens=False, verbose=False)
    return result


@torch.inference_mode()
def predict_batch(ids, tok, model):
    inputs = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(
        next(model.parameters()).device
    )
    result = model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask)
    return [result[k + "_logits"].cpu() for k in LEVELS]


def load(folder=DEFAULT):
    folder = Path(folder)
    required = (
        "args.json",
        "label_encoders.json",
        "best_model/config.json",
        "best_model/tokenizer.json",
        "best_model/pytorch_model.bin",
    )
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{folder}에 {', '.join(missing)} 파일이 없습니다. paper_gui/README.md의 체크포인트 설치 방법을 확인하세요."
        )
    torch.set_num_threads(min(4, torch.get_num_threads()))
    enc = load_label_encoders(folder / "label_encoders.json")
    tok, model = load_classifier(
        folder / "best_model",
        enc,
        get_device(),
        get_model_config(
            str(json.loads((folder / "args.json").read_text())["model_id"])
        ),
    )
    return tok, model, enc


def classify(row, tok, model, encoders):
    parts = encode_fields(row, tok)
    ids = pack(parts, tok, order=ORDER)
    predictions = predict_batch([ids], tok, model)
    levels = []
    for level, values in zip(LEVELS, predictions):
        scores, indices = values[0].softmax(0).topk(min(3, values.shape[1]))
        levels.append(
            [
                {"label": inverse_label_id(i, encoders[level]), "score": score}
                for i, score in zip(indices.tolist(), scores.tolist())
            ]
        )
    return dict(
        fields=[key for key in ORDER if parts.get(key)],
        tokens=len(ids),
        truncated=len(ids) < 1 + sum(1 + len(v) for v in parts.values() if v),
        levels=levels,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    for k in FIELDS:
        parser.add_argument("--" + k)
    args = parser.parse_args()
    if not any(clean(vars(args)[k]) for k in FIELDS):
        parser.error("제목이나 초록을 하나 이상 입력해 주세요.")
    try:
        result = classify(vars(args), *load(args.folder))
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    result["labels"] = {
        key: items[0]["label"] for key, items in zip(LEVELS, result["levels"])
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
