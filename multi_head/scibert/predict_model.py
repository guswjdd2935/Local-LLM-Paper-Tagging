import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from ..utils.data_utils import PaperDataset, load_paper_dataframe, resolve_path
from ..utils.hierarchical_model import HierarchicalMultiHeadClassifier
from ..utils.label_utils import (
    LABEL_ID_COLUMNS,
    LEVELS,
    label_counts,
    load_label_encoders,
)
from ..utils.metrics import compute_hierarchical_metrics
from ..utils.model_utils import get_device, load_state_dict_safely
from .evaluate_model import build_prediction_dataframe, run_inference


def load_saved_model(
    model_dir: Path,
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, object, Dict[str, Dict[str, object]], Dict[str, object]]:
    device = device or get_device()
    model_config_path = model_dir / "model_config.json"
    label_encoder_path = model_dir / "label_encoders.json"
    state_path = model_dir / "pytorch_model.bin"
    if not model_config_path.exists():
        raise FileNotFoundError(f"model_config.json not found in model_dir: {model_dir}")
    if not label_encoder_path.exists():
        raise FileNotFoundError(f"label_encoders.json not found in model_dir: {model_dir}")
    if not state_path.exists():
        raise FileNotFoundError(f"pytorch_model.bin not found in model_dir: {model_dir}")

    with model_config_path.open("r", encoding="utf-8") as file:
        model_info = json.load(file)
    label_encoders = load_label_encoders(label_encoder_path)
    backbone_dir = model_dir / "backbone"
    backbone_source = str(backbone_dir) if backbone_dir.exists() else str(model_info.get("hf_model_name"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    backbone = AutoModel.from_pretrained(backbone_source)
    model = HierarchicalMultiHeadClassifier(
        backbone=backbone,
        num_labels=label_counts(label_encoders),
        dropout=float(model_info.get("dropout", 0.1)),
    )
    load_state_dict_safely(model, state_path, device)
    model.to(device)
    model.eval()
    return model, tokenizer, label_encoders, model_info


def _single_input_dataframe(title: str, abstract: str) -> pd.DataFrame:
    paper_text = f"{title or ''} {abstract or ''}".strip()
    if not paper_text:
        raise ValueError("At least one of --title, --abstract, or --text must be non-empty.")
    df = pd.DataFrame(
        [
            {
                "paper_id": "single_input",
                "title": title or "",
                "abstract": abstract or "",
                "paper_text": paper_text,
                **{level: None for level in LEVELS},
                **{column: -100 for column in LABEL_ID_COLUMNS.values()},
            }
        ]
    )
    return df


def predict_dataframe(
    model: torch.nn.Module,
    tokenizer,
    label_encoders: Dict[str, Dict[str, object]],
    df: pd.DataFrame,
    device: torch.device,
    max_length: int = 512,
    batch_size: int = 8,
) -> pd.DataFrame:
    for column in LABEL_ID_COLUMNS.values():
        if column not in df.columns:
            df[column] = -100
    dataloader = DataLoader(PaperDataset(df, tokenizer, max_length), batch_size=batch_size, shuffle=False)
    true_labels, pred_labels, _ = run_inference(model, dataloader, device, fp16=False)
    _, correctness = compute_hierarchical_metrics(
        true_labels=true_labels,
        pred_labels=pred_labels,
        inference_time_total_sec=0.0,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        trainable_parameter_count=sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    )
    return build_prediction_dataframe(df, true_labels, pred_labels, label_encoders, correctness)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict paper hierarchy labels with a saved classifier.")
    parser.add_argument(
        "--model_dir",
        default="output/scibert/experiments/model_7_scibert_scivocab_cased/best_model",
    )
    parser.add_argument("--paper_data_path", default=None)
    parser.add_argument("--output_path", default=None)
    parser.add_argument("--title", default="")
    parser.add_argument("--abstract", default="")
    parser.add_argument("--text", default=None)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--title_col", default=None)
    parser.add_argument("--abstract_col", default=None)
    parser.add_argument("--paper_id_col", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    model_dir = resolve_path(args.model_dir)
    model, tokenizer, label_encoders, _ = load_saved_model(model_dir, device)

    if args.paper_data_path:
        overrides = {
            "title": args.title_col,
            "abstract": args.abstract_col,
            "paper_id": args.paper_id_col,
        }
        df, _ = load_paper_dataframe(resolve_path(args.paper_data_path), overrides, require_labels=False)
        for level in LEVELS:
            if level not in df.columns:
                df[level] = None
            df[LABEL_ID_COLUMNS[level]] = -100
    else:
        title = args.title
        abstract = args.abstract
        if args.text:
            title = args.text
            abstract = ""
        df = _single_input_dataframe(title, abstract)

    predictions = predict_dataframe(
        model=model,
        tokenizer=tokenizer,
        label_encoders=label_encoders,
        df=df,
        device=device,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )

    if args.output_path:
        output_path = resolve_path(args.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() in {".xlsx", ".xls"}:
            predictions.to_excel(output_path, index=False)
        else:
            predictions.to_csv(output_path, index=False, encoding="utf-8-sig")
    else:
        print(predictions.to_string(index=False))


if __name__ == "__main__":
    main()
