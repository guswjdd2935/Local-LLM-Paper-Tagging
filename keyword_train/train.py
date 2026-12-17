import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_NAME,
    KeywordBatchCollator,
    KeywordImportanceModel,
    KeywordTrainDataset,
    build_common_terms,
    load_checkpoint,
    load_keyword_dataframe,
    masked_mean_pool,
    query_guided_soft_infonce_loss,
    save_checkpoint,
    set_seed,
    split_dataframe,
    write_json,
)

DEFAULT_OUTPUT_DIR = "output/keyword_train"
DEFAULT_CHECKPOINT_DIR = "checkpoints/keyword_train"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", "--input", dest="data_path", default=DEFAULT_DATA_PATH)
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint_dir", default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--query_temperature", type=float, default=0.07)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--query_max_length", type=int, default=96)
    parser.add_argument("--common_df_threshold", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no_progress", action="store_true")
    return parser.parse_args()


def select_device(device_arg):
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(df, tokenizer, args, shuffle, common_terms=None):
    dataset = KeywordTrainDataset(df, common_terms=common_terms)
    collator = KeywordBatchCollator(
        tokenizer=tokenizer,
        max_length=args.max_length,
        query_max_length=args.query_max_length,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        collate_fn=collator,
    )


def run_epoch(
    model,
    loader,
    device,
    temperature,
    query_temperature,
    optimizer=None,
    scheduler=None,
    desc="train",
    no_progress=False,
):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_batches = 0
    total_usable_samples = 0

    context = torch.enable_grad() if is_train else torch.inference_mode()
    with context:
        for batch in tqdm(loader, desc=desc, leave=False, disable=no_progress):
            batch = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
            token_embeddings, token_scores = model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            )
            with torch.no_grad():
                query_outputs = model.encoder(
                    input_ids=batch["query_input_ids"],
                    attention_mask=batch["query_attention_mask"],
                )
                query_embeddings = masked_mean_pool(
                    query_outputs.last_hidden_state, batch["query_valid_mask"]
                )
            loss, usable_count = query_guided_soft_infonce_loss(
                token_embeddings=token_embeddings,
                token_scores=token_scores,
                query_embeddings=query_embeddings,
                valid_mask=batch["valid_mask"],
                query_valid_mask=batch["query_valid_mask"],
                temperature=temperature,
                query_temperature=query_temperature,
            )

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            total_loss += float(loss.detach().cpu().item())
            total_batches += 1
            total_usable_samples += usable_count

    average_loss = total_loss / max(total_batches, 1)
    return average_loss, total_usable_samples


def main():
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = select_device(args.device)
    df = load_keyword_dataframe(args.data_path, max_rows=args.max_rows)
    train_df, val_df, test_df = split_dataframe(
        df, seed=args.seed, train_ratio=0.6, val_ratio=0.1, test_ratio=0.3
    )

    split_summary = {
        "total_rows": len(df),
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "train_ratio": 0.6,
        "validation_ratio": 0.1,
        "test_ratio": 0.3,
        "seed": args.seed,
    }
    write_json(output_dir / "split_summary.json", split_summary)

    common_terms, common_term_rows = build_common_terms(
        train_df,
        df_threshold=args.common_df_threshold,
    )
    common_term_rows_df = pd.DataFrame(common_term_rows)
    common_term_rows_df.to_csv(output_dir / "common_terms_train_df.csv", index=False, encoding="utf-8-sig")
    write_json(
        output_dir / "common_terms_train_df.json",
        {
            "source_split": "train",
            "train_rows": len(train_df),
            "common_df_threshold": args.common_df_threshold,
            "common_terms_count": len(common_terms),
            "common_terms": sorted(common_terms),
        },
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = KeywordImportanceModel(args.model_name).to(device)

    train_loader = make_loader(train_df, tokenizer, args, shuffle=True, common_terms=common_terms)
    val_loader = make_loader(val_df, tokenizer, args, shuffle=False, common_terms=common_terms)
    test_loader = make_loader(test_df, tokenizer, args, shuffle=False, common_terms=common_terms)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = max(len(train_loader) * args.epochs, 1)
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    run_config = {
        "data_path": args.data_path,
        "model_name": args.model_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "temperature": args.temperature,
        "query_temperature": args.query_temperature,
        "max_length": args.max_length,
        "query_max_length": args.query_max_length,
        "common_df_source_split": "train",
        "common_df_threshold": args.common_df_threshold,
        "common_terms_count": len(common_terms),
        "common_terms": sorted(common_terms),
        "keyword_query_mode": "concat_5_keywords",
        "loss_type": "query_guided_soft_infonce",
        "save_every": args.save_every,
        "split": split_summary,
    }
    write_json(output_dir / "train_config.json", run_config)

    best_val_loss = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_usable = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            temperature=args.temperature,
            query_temperature=args.query_temperature,
            optimizer=optimizer,
            scheduler=scheduler,
            desc=f"epoch {epoch:03d} train",
            no_progress=args.no_progress,
        )
        val_loss, val_usable = run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            temperature=args.temperature,
            query_temperature=args.query_temperature,
            optimizer=None,
            scheduler=None,
            desc=f"epoch {epoch:03d} val",
            no_progress=args.no_progress,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "train_usable_samples": train_usable,
            "validation_usable_samples": val_usable,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(output_dir / "loss_history.csv", index=False, encoding="utf-8-sig")
        write_json(output_dir / "loss_history.json", history)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.6f} "
            f"validation_loss={val_loss:.6f} train_usable={train_usable} val_usable={val_usable}"
        )

        checkpoint_config = dict(run_config)
        checkpoint_config.update({"epoch": epoch, "validation_loss": val_loss})
        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(checkpoint_dir / f"epoch_{epoch:03d}", model, tokenizer, checkpoint_config)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(checkpoint_dir / "best", model, tokenizer, checkpoint_config)

    best_tokenizer, best_model, best_config = load_checkpoint(checkpoint_dir / "best", device=device)
    test_loader = make_loader(test_df, best_tokenizer, args, shuffle=False, common_terms=common_terms)
    test_loss, test_usable = run_epoch(
        model=best_model,
        loader=test_loader,
        device=device,
        temperature=args.temperature,
        query_temperature=args.query_temperature,
        optimizer=None,
        scheduler=None,
        desc="best test",
        no_progress=args.no_progress,
    )
    test_summary = {
        "test_loss": test_loss,
        "test_usable_samples": test_usable,
        "best_checkpoint": str(checkpoint_dir / "best"),
        "best_checkpoint_epoch": best_config.get("epoch"),
        "best_checkpoint_validation_loss": best_config.get("validation_loss"),
        "test_rows": len(test_df),
    }
    write_json(output_dir / "test_summary.json", test_summary)
    print(f"test_loss={test_loss:.6f} test_usable={test_usable} best_epoch={best_config.get('epoch')}")

    write_json(
        output_dir / "final_train_summary.json",
        {
            "best_validation_loss": best_val_loss,
            "best_epoch": min(history, key=lambda item: item["validation_loss"])["epoch"]
            if history
            else None,
            "test_loss": test_loss,
            "test_usable_samples": test_usable,
            "history_path": str(output_dir / "loss_history.csv"),
            "test_summary_path": str(output_dir / "test_summary.json"),
            "checkpoint_dir": str(checkpoint_dir),
        },
    )


if __name__ == "__main__":
    main()
