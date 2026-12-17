import argparse
import gc
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..utils.data_utils import PaperDataset, load_paper_dataframe, resolve_path
from ..utils.label_utils import LEVELS, apply_label_encoders, load_label_encoders
from ..utils.metrics import compute_hierarchical_metrics
from ..utils.model_utils import count_parameters, get_device
from .evaluate_model import (
    COMPARISON_COLUMNS,
    build_prediction_dataframe,
    run_inference,
)
from .predict_model import load_saved_model

DEFAULT_EXPERIMENT_DIR = "output/scibert/experiments/model_7_scibert_scivocab_cased"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reload even-epoch checkpoints and run test-set inference.")
    parser.add_argument("--experiment_dir", default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--paper_data_path", default="dataset/raw_data_en_tag.xlsx")
    parser.add_argument("--output_dir_name", default="checkpoint_inference")
    parser.add_argument("--epochs", default="2,4,6,8,10")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=0)
    return parser.parse_args()


def load_test_dataframe(
    experiment_dir: Path, paper_data_path: Path, label_encoders: Dict[str, Dict[str, object]]
) -> pd.DataFrame:
    data_splits_path = experiment_dir / "data_splits.json"
    if not data_splits_path.exists():
        raise FileNotFoundError(f"data_splits.json not found: {data_splits_path}")

    with data_splits_path.open("r", encoding="utf-8") as file:
        split_info = json.load(file)

    df, _ = load_paper_dataframe(paper_data_path, split_info.get("column_map"), require_labels=True)
    df = apply_label_encoders(df, label_encoders, {level: level for level in LEVELS})
    test_row_ids = set(int(row_id) for row_id in split_info["test_row_ids"])
    test_df = df[df["row_id"].isin(test_row_ids)].copy().reset_index(drop=True)
    if test_df.empty:
        raise ValueError("The saved test split did not match any rows in the paper dataframe.")
    return test_df


def infer_checkpoint(
    checkpoint_dir: Path,
    epoch: int,
    test_df: pd.DataFrame,
    output_dir: Path,
    batch_size: int,
    max_length: int,
    num_workers: int,
) -> Dict[str, object]:
    device = get_device()
    model, tokenizer, label_encoders, model_info = load_saved_model(checkpoint_dir, device=device)
    dataset = PaperDataset(test_df, tokenizer, max_length=max_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    true_labels, pred_labels, inference_seconds = run_inference(model, dataloader, device=device, fp16=False)
    parameter_count, trainable_parameter_count = count_parameters(model)
    metrics, correctness = compute_hierarchical_metrics(
        true_labels=true_labels,
        pred_labels=pred_labels,
        inference_time_total_sec=inference_seconds,
        parameter_count=parameter_count,
        trainable_parameter_count=trainable_parameter_count,
    )
    metrics = {
        **model_info,
        **metrics,
        "epoch": epoch,
        "checkpoint_dir": str(checkpoint_dir),
        "num_test_samples": len(test_df),
    }
    predictions = build_prediction_dataframe(test_df, true_labels, pred_labels, label_encoders, correctness)

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(
        output_dir / f"loaded_checkpoint_predictions_epoch_{epoch}.csv", index=False, encoding="utf-8-sig"
    )
    predictions.to_excel(output_dir / f"loaded_checkpoint_predictions_epoch_{epoch}.xlsx", index=False)
    with (output_dir / f"loaded_checkpoint_metrics_epoch_{epoch}.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return metrics


def main() -> None:
    args = parse_args()
    experiment_dir = resolve_path(args.experiment_dir)
    paper_data_path = resolve_path(args.paper_data_path)
    output_dir = experiment_dir / args.output_dir_name
    epochs = [int(value.strip()) for value in args.epochs.split(",") if value.strip()]

    label_encoders = load_label_encoders(experiment_dir / "label_encoders.json")
    test_df = load_test_dataframe(experiment_dir, paper_data_path, label_encoders)
    print(f"Loaded test split: {len(test_df)} samples")

    rows: List[Dict[str, object]] = []
    for epoch in epochs:
        checkpoint_dir = experiment_dir / "checkpoints" / f"checkpoint_epoch_{epoch}"
        if not checkpoint_dir.exists():
            print(f"Skipping missing checkpoint: {checkpoint_dir}")
            continue
        print(f"Running inference from checkpoint epoch {epoch}: {checkpoint_dir}")
        metrics = infer_checkpoint(
            checkpoint_dir=checkpoint_dir,
            epoch=epoch,
            test_df=test_df,
            output_dir=output_dir,
            batch_size=args.batch_size,
            max_length=args.max_length,
            num_workers=args.num_workers,
        )
        rows.append(metrics)
        print(
            {
                "epoch": epoch,
                "major_accuracy": metrics["major_accuracy"],
                "middle_accuracy": metrics["middle_accuracy"],
                "minor_accuracy": metrics["minor_accuracy"],
                "detail_accuracy": metrics["detail_accuracy"],
                "full_path_accuracy": metrics["full_path_accuracy"],
                "hierarchical_score": metrics["hierarchical_score"],
            }
        )

    if not rows:
        raise FileNotFoundError(f"No requested checkpoints found in {experiment_dir / 'checkpoints'}")
    summary = pd.DataFrame(rows)
    for column in COMPARISON_COLUMNS:
        if column not in summary.columns:
            summary[column] = None
    summary_columns = COMPARISON_COLUMNS + ["checkpoint_dir", "num_test_samples"]
    summary[summary_columns].to_csv(
        output_dir / "loaded_checkpoint_inference_summary.csv", index=False, encoding="utf-8-sig"
    )
    with (output_dir / "loaded_checkpoint_inference_summary.json").open("w", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)
    print(f"Saved checkpoint inference outputs to: {output_dir}")


if __name__ == "__main__":
    main()
