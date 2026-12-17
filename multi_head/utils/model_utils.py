import json
import random
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .hierarchical_model import HierarchicalMultiHeadClassifier
from .label_utils import label_counts


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def _try_auto_load(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    backbone = AutoModel.from_pretrained(model_name)
    return tokenizer, backbone


def _try_sentence_transformer_backbone(model_name: str):
    from sentence_transformers import SentenceTransformer

    sentence_model = SentenceTransformer(model_name)
    for module in sentence_model._modules.values():
        auto_model = getattr(module, "auto_model", None)
        tokenizer = getattr(module, "tokenizer", None)
        if auto_model is not None and tokenizer is not None:
            return tokenizer, auto_model
    raise RuntimeError("SentenceTransformer model did not expose a transformer auto_model/tokenizer pair.")


def load_tokenizer_and_backbone(model_config) -> Tuple[object, torch.nn.Module, str]:
    attempts = []
    candidates = [model_config.hf_model_name]
    if model_config.fallback_hf_model_name:
        candidates.append(model_config.fallback_hf_model_name)

    for candidate in candidates:
        try:
            tokenizer, backbone = _try_auto_load(candidate)
            return tokenizer, backbone, candidate
        except Exception as exc:  # noqa: BLE001
            attempts.append(f"{candidate}: {type(exc).__name__}: {exc}")

    try:
        tokenizer, backbone = _try_sentence_transformer_backbone(model_config.hf_model_name)
        return tokenizer, backbone, model_config.hf_model_name
    except Exception as exc:  # noqa: BLE001
        attempts.append(
            f"SentenceTransformer fallback for {model_config.hf_model_name}: {type(exc).__name__}: {exc}"
        )

    joined_attempts = "\n".join(f"- {attempt}" for attempt in attempts)
    raise RuntimeError(
        "Failed to load backbone/tokenizer. Tried AutoModel, configured fallback, "
        f"and SentenceTransformer internal transformer.\n{joined_attempts}"
    )


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return int(total), int(trainable)


def save_json(data: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def save_model_bundle(
    model: torch.nn.Module,
    tokenizer,
    output_dir: Path,
    model_info: Dict[str, object],
    label_encoders: Optional[Dict[str, object]] = None,
    training_args: Optional[Dict[str, object]] = None,
    include_backbone: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_dir)
    torch.save(model.state_dict(), output_dir / "pytorch_model.bin")
    if include_backbone:
        model.backbone.save_pretrained(output_dir / "backbone")

    save_json(model_info, output_dir / "model_config.json")
    if label_encoders is not None:
        save_json(label_encoders, output_dir / "label_encoders.json")
    if training_args is not None:
        save_json(training_args, output_dir / "args.json")


def load_state_dict_safely(model: torch.nn.Module, state_path: Path, device: torch.device) -> None:
    state = torch.load(state_path, weights_only=True, map_location=device)
    model.load_state_dict(state)


def load_classifier(checkpoint_dir, encoders, device, model_config):
    """Load a classifier using its saved architecture and tokenizer, without a new model download."""
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    config = AutoConfig.from_pretrained(checkpoint_dir)
    args_path = checkpoint_dir.parent / "args.json"
    if args_path.is_file():
        saved = json.loads(args_path.read_text(encoding="utf-8"))
        if str(saved["model_id"]) != model_config.model_id:
            raise ValueError("The requested model ID does not match the checkpoint.")
    model = HierarchicalMultiHeadClassifier(
        backbone=AutoModel.from_config(config),
        num_labels=label_counts(encoders),
    )
    load_state_dict_safely(model, checkpoint_dir / "pytorch_model.bin", torch.device("cpu"))
    model.to(device)
    model.eval()
    return tokenizer, model
