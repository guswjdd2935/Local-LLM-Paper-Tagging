from pathlib import Path
from typing import Dict, Optional, Set

import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from ..utils.model_utils import move_batch_to_device, save_model_bundle
from .evaluate_model import evaluate_and_save


def evaluation_epochs(total_epochs: int, debug: bool = False) -> Set[int]:
    if debug:
        return {total_epochs}
    epochs = {epoch for epoch in range(2, min(total_epochs, 10) + 1, 2)}
    if not epochs:
        epochs.add(total_epochs)
    return epochs


def _training_step(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    fp16: bool,
    device: torch.device,
) -> torch.Tensor:
    batch = move_batch_to_device(batch, device)
    use_amp = fp16 and device.type == "cuda"
    with torch.amp.autocast("cuda", enabled=use_amp):
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch.get("token_type_ids"),
            labels_major=batch["labels_major"],
            labels_middle=batch["labels_middle"],
            labels_minor=batch["labels_minor"],
            labels_detail=batch["labels_detail"],
        )
    return outputs["loss"]


def train_model(
    model: torch.nn.Module,
    tokenizer,
    train_loader: DataLoader,
    test_loader: DataLoader,
    test_df: pd.DataFrame,
    label_encoders: Dict[str, Dict[str, object]],
    device: torch.device,
    experiment_dir: Path,
    model_info: Dict[str, object],
    training_args: Dict[str, object],
    epochs: int = 10,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    fp16: bool = False,
    debug: bool = False,
) -> Dict[str, object]:
    logs_dir = experiment_dir / "logs"
    checkpoints_dir = experiment_dir / "checkpoints"
    logs_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=fp16 and device.type == "cuda")
    eval_epochs = evaluation_epochs(epochs, debug=debug)
    train_log = []
    best_metric = -1.0
    best_metrics: Optional[Dict[str, object]] = None
    final_metrics: Optional[Dict[str, object]] = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=True)
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            loss = _training_step(model, batch, fp16=fp16, device=device)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach().cpu())
            progress.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}")

        avg_train_loss = running_loss / max(1, len(train_loader))
        train_log.append({"epoch": epoch, "train_loss": avg_train_loss})
        pd.DataFrame(train_log).to_csv(logs_dir / "train_log.csv", index=False, encoding="utf-8-sig")

        if epoch in eval_epochs:
            is_final = epoch == epochs
            final_metrics = evaluate_and_save(
                model=model,
                dataloader=test_loader,
                dataframe=test_df,
                label_encoders=label_encoders,
                device=device,
                experiment_dir=experiment_dir,
                epoch=epoch,
                model_info=model_info,
                fp16=fp16,
                is_final=is_final,
            )

            checkpoint_dir = checkpoints_dir / f"checkpoint_epoch_{epoch}"
            save_model_bundle(
                model=model,
                tokenizer=tokenizer,
                output_dir=checkpoint_dir,
                model_info={**model_info, "epoch": epoch},
                label_encoders=label_encoders,
                training_args=training_args,
                include_backbone=False,
            )

            current_metric = float(final_metrics.get("hierarchical_score", 0.0))
            if current_metric > best_metric:
                best_metric = current_metric
                best_metrics = final_metrics
                save_model_bundle(
                    model=model,
                    tokenizer=tokenizer,
                    output_dir=experiment_dir / "best_model",
                    model_info={**model_info, "epoch": epoch, "best_metric": current_metric},
                    label_encoders=label_encoders,
                    training_args=training_args,
                    include_backbone=True,
                )

    if final_metrics is None or int(final_metrics.get("epoch", -1)) != epochs:
        final_metrics = evaluate_and_save(
            model=model,
            dataloader=test_loader,
            dataframe=test_df,
            label_encoders=label_encoders,
            device=device,
            experiment_dir=experiment_dir,
            epoch=epochs,
            model_info=model_info,
            fp16=fp16,
            is_final=True,
        )

    save_model_bundle(
        model=model,
        tokenizer=tokenizer,
        output_dir=experiment_dir / "final_model",
        model_info={**model_info, "epoch": epochs},
        label_encoders=label_encoders,
        training_args=training_args,
        include_backbone=True,
    )

    if best_metrics is None:
        save_model_bundle(
            model=model,
            tokenizer=tokenizer,
            output_dir=experiment_dir / "best_model",
            model_info={
                **model_info,
                "epoch": epochs,
                "best_metric": final_metrics.get("hierarchical_score", 0.0),
            },
            label_encoders=label_encoders,
            training_args=training_args,
            include_backbone=True,
        )
    return final_metrics
