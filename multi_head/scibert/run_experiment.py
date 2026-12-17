import argparse
import json
import traceback
from pathlib import Path
from typing import Dict, List

import pandas as pd
from torch.utils.data import DataLoader

from ..utils.data_utils import (
    PaperDataset,
    create_train_valid_test_split,
    load_paper_dataframe,
    load_taxonomy_csv,
    resolve_path,
    save_data_splits,
)
from ..utils.hierarchical_model import HierarchicalMultiHeadClassifier
from ..utils.label_utils import (
    LEVELS,
    apply_label_encoders,
    build_label_encoders,
    label_counts,
    save_label_encoders,
)
from ..utils.model_registry import ModelConfig, get_model_configs
from ..utils.model_utils import (
    count_parameters,
    get_device,
    load_tokenizer_and_backbone,
    save_json,
    set_seed,
)
from .evaluate_model import COMPARISON_COLUMNS
from .train_hierarchical_classifier import train_model

DEFAULT_PAPER_DATA_PATH = "dataset/raw_data_en_tag.xlsx"
DEFAULT_TAXONOMY_CSV_PATH = "dataset/한국연구재단학문분류표_영문.csv"
DEFAULT_OUTPUT_ROOT = "output/scibert"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run supervised hierarchical multi-head paper classification experiments."
    )
    parser.add_argument("--model_id", default="7", help="Model number 1-8, or 'all'. Default: 7")
    parser.add_argument("--paper_data_path", default=DEFAULT_PAPER_DATA_PATH)
    parser.add_argument("--taxonomy_csv_path", default=DEFAULT_TAXONOMY_CSV_PATH)
    parser.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug_sample_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--title_col", default=None)
    parser.add_argument("--abstract_col", default=None)
    parser.add_argument("--major_col", default=None)
    parser.add_argument("--middle_col", default=None)
    parser.add_argument("--minor_col", default=None)
    parser.add_argument("--detail_col", default=None)
    parser.add_argument("--paper_id_col", default=None)
    return parser.parse_args()


def namespace_to_jsonable(args: argparse.Namespace) -> Dict[str, object]:
    return {key: value for key, value in vars(args).items()}


def write_model_comparison(rows: List[Dict[str, object]], output_root: Path) -> None:
    comparison_dir = output_root / "model_comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        df = pd.DataFrame(rows)
        for column in COMPARISON_COLUMNS:
            if column not in df.columns:
                df[column] = None
        df = df[COMPARISON_COLUMNS]
    else:
        df = pd.DataFrame(columns=COMPARISON_COLUMNS)
    df.to_csv(comparison_dir / "final_model_comparison.csv", index=False, encoding="utf-8-sig")
    with (comparison_dir / "final_model_comparison.json").open("w", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)


def _column_overrides(args: argparse.Namespace) -> Dict[str, object]:
    return {
        "title": args.title_col,
        "abstract": args.abstract_col,
        "major": args.major_col,
        "middle": args.middle_col,
        "minor": args.minor_col,
        "detail": args.detail_col,
        "paper_id": args.paper_id_col,
    }


def _effective_epochs(args: argparse.Namespace) -> int:
    if args.debug:
        return 1
    return args.epochs


def _prepare_data(args: argparse.Namespace, experiment_dir: Path):
    paper_path = resolve_path(args.paper_data_path)
    taxonomy_path = resolve_path(args.taxonomy_csv_path)
    taxonomy_df = load_taxonomy_csv(taxonomy_path)
    print(f"Loaded taxonomy CSV: {taxonomy_path} ({len(taxonomy_df)} rows)")

    papers_df, column_map = load_paper_dataframe(
        paper_path,
        column_overrides=_column_overrides(args),
        require_labels=True,
    )
    if args.debug:
        sample_size = min(args.debug_sample_size, len(papers_df))
        papers_df = (
            papers_df.sample(n=sample_size, random_state=args.seed)
            .sort_values("row_id")
            .reset_index(drop=True)
        )
        print(f"Debug mode enabled: using {sample_size} samples and 1 epoch.")

    label_columns = {level: level for level in LEVELS}
    encoders = build_label_encoders(papers_df, label_columns)
    papers_df = apply_label_encoders(papers_df, encoders, label_columns)
    train_df, valid_df, test_df, split_info = create_train_valid_test_split(papers_df, seed=args.seed)

    split_info["column_map"] = column_map
    split_info["paper_data_path"] = str(paper_path)
    split_info["taxonomy_csv_path"] = str(taxonomy_path)
    save_label_encoders(encoders, experiment_dir / "label_encoders.json")
    save_data_splits(split_info, experiment_dir / "data_splits.json")
    return train_df, valid_df, test_df, encoders, column_map, split_info


def run_single_experiment(
    config: ModelConfig, args: argparse.Namespace, output_root: Path
) -> Dict[str, object]:
    set_seed(args.seed)
    experiment_dir = output_root / "experiments" / config.output_dir_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Running model {config.model_id}: {config.display_name} ===")
    print(f"Experiment directory: {experiment_dir}")

    train_df, valid_df, test_df, encoders, column_map, split_info = _prepare_data(args, experiment_dir)
    args_dict = namespace_to_jsonable(args)
    args_dict.update(
        {
            "effective_epochs": _effective_epochs(args),
            "column_map": column_map,
            "split_counts": split_info["counts"],
            "model": config.to_dict(),
        }
    )
    save_json(args_dict, experiment_dir / "args.json")

    tokenizer, backbone, actual_hf_model_name = load_tokenizer_and_backbone(config)
    num_labels = label_counts(encoders)
    model = HierarchicalMultiHeadClassifier(backbone=backbone, num_labels=num_labels, dropout=args.dropout)
    device = get_device()
    model.to(device)
    parameter_count, trainable_parameter_count = count_parameters(model)

    model_info = {
        "model_id": config.model_id,
        "model_name": config.display_name,
        "hf_model_name": actual_hf_model_name,
        "configured_hf_model_name": config.hf_model_name,
        "fallback_hf_model_name": config.fallback_hf_model_name,
        "parameter_billion_hint": config.parameter_billion_hint,
        "parameter_count": parameter_count,
        "parameter_count_billion": parameter_count / 1e9,
        "trainable_parameter_count": trainable_parameter_count,
        "num_labels": num_labels,
        "dropout": args.dropout,
    }

    train_loader = DataLoader(
        PaperDataset(train_df, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        PaperDataset(test_df, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    print(f"Device: {device}")
    print(f"Train/valid/test counts: {len(train_df)}/{len(valid_df)}/{len(test_df)}")
    print(f"Parameter count: {parameter_count} ({parameter_count / 1e9:.6f}B)")

    final_metrics = train_model(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        test_loader=test_loader,
        test_df=test_df,
        label_encoders=encoders,
        device=device,
        experiment_dir=experiment_dir,
        model_info=model_info,
        training_args=args_dict,
        epochs=_effective_epochs(args),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        fp16=args.fp16,
        debug=args.debug,
    )
    return final_metrics


def main() -> None:
    args = parse_args()
    output_root = resolve_path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    configs = get_model_configs(args.model_id)
    comparison_rows: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []

    for config in configs:
        try:
            metrics = run_single_experiment(config, args, output_root)
            comparison_rows.append(metrics)
            write_model_comparison(comparison_rows, output_root)
        except Exception as exc:  # noqa: BLE001
            failure = {
                "model_id": config.model_id,
                "model_name": config.display_name,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            failures.append(failure)
            failures_path = output_root / "model_comparison" / "model_failures.json"
            failures_path.parent.mkdir(parents=True, exist_ok=True)
            with failures_path.open("w", encoding="utf-8") as file:
                json.dump(failures, file, ensure_ascii=False, indent=2)
            print(f"Model {config.model_id} failed: {failure['error']}")
            if str(args.model_id).strip().lower() != "all":
                raise SystemExit(1) from exc

    write_model_comparison(comparison_rows, output_root)
    if failures:
        print(f"Completed with {len(failures)} failure(s). See model_failures.json.")
    else:
        print("All requested experiments completed successfully.")


if __name__ == "__main__":
    main()
