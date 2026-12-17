import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..utils.data_utils import PaperDataset, load_paper_dataframe, resolve_path
from ..utils.label_utils import (
    LEVELS,
    apply_label_encoders,
    inverse_label_ids,
)
from ..utils.metrics import compute_hierarchical_metrics
from ..utils.model_utils import (
    count_parameters,
    get_device,
    move_batch_to_device,
    save_json,
)
from ..utils.time_utils import InferenceTimer

COMPARISON_COLUMNS = [
    "model_id",
    "model_name",
    "hf_model_name",
    "parameter_count",
    "parameter_count_billion",
    "trainable_parameter_count",
    "epoch",
    "inference_time_total_sec",
    "inference_time_per_sample_ms",
    "major_accuracy",
    "middle_accuracy",
    "minor_accuracy",
    "detail_accuracy",
    "full_path_accuracy",
    "hierarchical_score",
    "major_macro_f1",
    "middle_macro_f1",
    "minor_macro_f1",
    "detail_macro_f1",
    "major_weighted_f1",
    "middle_weighted_f1",
    "minor_weighted_f1",
    "detail_weighted_f1",
]


def _empty_label_dict() -> Dict[str, List[int]]:
    return {level: [] for level in LEVELS}


def run_inference(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    fp16: bool = False,
) -> Tuple[Dict[str, List[int]], Dict[str, List[int]], float]:
    model.eval()
    predictions = _empty_label_dict()
    true_labels = _empty_label_dict()
    use_amp = fp16 and device.type == "cuda"

    with InferenceTimer() as timer:
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating", leave=False):
                batch = move_batch_to_device(batch, device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        token_type_ids=batch.get("token_type_ids"),
                    )

                for level in LEVELS:
                    logits = outputs[f"{level}_logits"]
                    predictions[level].extend(torch.argmax(logits, dim=-1).detach().cpu().tolist())
                    true_labels[level].extend(batch[f"labels_{level}"].detach().cpu().tolist())

    return true_labels, predictions, timer.elapsed_seconds


def build_prediction_dataframe(
    df: pd.DataFrame,
    true_labels: Dict[str, Iterable[int]],
    pred_labels: Dict[str, Iterable[int]],
    label_encoders: Dict[str, Dict[str, object]],
    correctness: Dict[str, object],
) -> pd.DataFrame:
    output = pd.DataFrame()
    output["paper_id"] = df["paper_id"].astype(str).tolist()
    output["title"] = df["title"].astype(str).tolist()
    output["abstract"] = df["abstract"].astype(str).tolist()

    for level in LEVELS:
        output[f"true_{level}"] = inverse_label_ids(true_labels[level], label_encoders[level])
    for level in LEVELS:
        output[f"pred_{level}"] = inverse_label_ids(pred_labels[level], label_encoders[level])

    output["pred_full_tag"] = output[[f"pred_{level}" for level in LEVELS]].apply(
        lambda row: " > ".join([value for value in row.astype(str).tolist() if value]),
        axis=1,
    )
    for level in LEVELS:
        output[f"{level}_correct"] = correctness[level].astype(bool).tolist()
    output["full_path_correct"] = correctness["full_path"].astype(bool).tolist()
    output["hierarchical_score"] = correctness["hierarchical_score"].astype(float).tolist()
    return output[
        [
            "paper_id",
            "title",
            "abstract",
            "true_major",
            "true_middle",
            "true_minor",
            "true_detail",
            "pred_major",
            "pred_middle",
            "pred_minor",
            "pred_detail",
            "pred_full_tag",
            "major_correct",
            "middle_correct",
            "minor_correct",
            "detail_correct",
            "full_path_correct",
            "hierarchical_score",
        ]
    ]


def _print_eval_summary(metrics: Dict[str, object]) -> None:
    keys = [
        "model_id",
        "model_name",
        "epoch",
        "parameter_count",
        "parameter_count_billion",
        "trainable_parameter_count",
        "inference_time_total_sec",
        "inference_time_per_sample_ms",
        "major_accuracy",
        "middle_accuracy",
        "minor_accuracy",
        "detail_accuracy",
        "full_path_accuracy",
        "hierarchical_score",
    ]
    summary = {key: metrics.get(key) for key in keys}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def evaluate_and_save(
    model: torch.nn.Module,
    dataloader: DataLoader,
    dataframe: pd.DataFrame,
    label_encoders: Dict[str, Dict[str, object]],
    device: torch.device,
    experiment_dir: Path,
    epoch: int,
    model_info: Dict[str, object],
    fp16: bool = False,
    is_final: bool = False,
) -> Dict[str, object]:
    parameter_count = int(model_info.get("parameter_count") or count_parameters(model)[0])
    trainable_parameter_count = int(model_info.get("trainable_parameter_count") or count_parameters(model)[1])
    true_labels, pred_labels, inference_seconds = run_inference(model, dataloader, device, fp16=fp16)
    metrics, correctness = compute_hierarchical_metrics(
        true_labels=true_labels,
        pred_labels=pred_labels,
        inference_time_total_sec=inference_seconds,
        parameter_count=parameter_count,
        trainable_parameter_count=trainable_parameter_count,
    )
    metrics = {**model_info, **metrics, "epoch": int(epoch)}
    prediction_df = build_prediction_dataframe(
        dataframe, true_labels, pred_labels, label_encoders, correctness
    )

    eval_dir = experiment_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = eval_dir / f"test_results_epoch_{epoch}.csv"
    metrics_path = eval_dir / f"metrics_epoch_{epoch}.json"
    prediction_df.to_csv(prediction_path, index=False, encoding="utf-8-sig")
    save_json(metrics, metrics_path)

    if is_final:
        predictions_dir = experiment_dir / "predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)
        save_json(metrics, eval_dir / "final_metrics.json")
        pd.DataFrame([metrics])[COMPARISON_COLUMNS].to_csv(
            eval_dir / "final_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
        prediction_df.to_excel(predictions_dir / "final_predictions.xlsx", index=False)

    _print_eval_summary(metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved hierarchical classifier on a labeled paper file."
    )
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--paper_data_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--title_col", default=None)
    parser.add_argument("--abstract_col", default=None)
    parser.add_argument("--major_col", default=None)
    parser.add_argument("--middle_col", default=None)
    parser.add_argument("--minor_col", default=None)
    parser.add_argument("--detail_col", default=None)
    args = parser.parse_args()

    from .predict_model import load_saved_model

    device = get_device()
    model_dir = resolve_path(args.model_dir)
    model, tokenizer, label_encoders, model_info = load_saved_model(model_dir, device)
    paper_path = resolve_path(args.paper_data_path)
    overrides = {
        "title": args.title_col,
        "abstract": args.abstract_col,
        "major": args.major_col,
        "middle": args.middle_col,
        "minor": args.minor_col,
        "detail": args.detail_col,
    }
    df, _ = load_paper_dataframe(paper_path, overrides, require_labels=True)
    df = apply_label_encoders(df, label_encoders, {level: level for level in LEVELS})
    dataloader = DataLoader(
        PaperDataset(df, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=False
    )
    evaluate_and_save(
        model=model,
        dataloader=dataloader,
        dataframe=df,
        label_encoders=label_encoders,
        device=device,
        experiment_dir=resolve_path(args.output_dir),
        epoch=0,
        model_info=model_info,
        is_final=True,
    )


if __name__ == "__main__":
    main()
