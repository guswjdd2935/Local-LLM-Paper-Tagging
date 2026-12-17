"""Evaluate a checkpoint using the shared four-level classification metrics."""

import json
from pathlib import Path

from torch.utils.data import DataLoader

from .scibert.evaluate_model import build_prediction_dataframe, run_inference
from .utils.metrics import compute_hierarchical_metrics
from .utils.model_utils import count_parameters


def evaluate_model(
    model,
    dataset,
    encoders,
    device,
    output_dir,
    epoch,
    args,
    save_prefix="test",
    eval_subdir="eval",
    metrics_prefix="metrics",
):
    output_dir = Path(output_dir)
    eval_dir = output_dir / eval_subdir
    eval_dir.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    true_ids, pred_ids, elapsed = run_inference(model, loader, device)
    metrics, correctness = compute_hierarchical_metrics(true_ids, pred_ids, elapsed, *count_parameters(model))
    predictions = build_prediction_dataframe(dataset.df, true_ids, pred_ids, encoders, correctness)
    metrics.update(
        {
            "model_id": args.model_id,
            "model_name": args.model_name,
            "hf_model_name": args.loaded_hf_model_name,
            "epoch": int(epoch),
        }
    )

    predictions.to_csv(
        eval_dir / f"{save_prefix}_results_epoch_{epoch}.csv", index=False, encoding="utf-8-sig"
    )
    with open(eval_dir / f"{metrics_prefix}_epoch_{epoch}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(
        f"model_id={args.model_id} model_name={args.model_name} epoch={epoch} "
        f"parameter_count={metrics['parameter_count']} parameter_count_billion={metrics['parameter_count_billion']:.6f} "
        f"trainable_parameter_count={metrics['trainable_parameter_count']} "
        f"inference_time_total_sec={metrics['inference_time_total_sec']:.4f} "
        f"inference_time_per_sample_ms={metrics['inference_time_per_sample_ms']:.4f} "
        f"major_accuracy={metrics['major_accuracy']:.4f} middle_accuracy={metrics['middle_accuracy']:.4f} "
        f"minor_accuracy={metrics['minor_accuracy']:.4f} detail_accuracy={metrics['detail_accuracy']:.4f} "
        f"full_path_accuracy={metrics['full_path_accuracy']:.4f} hierarchical_score={metrics['hierarchical_score']:.4f}"
    )
    return metrics, predictions
