import argparse
import math
import os
import random

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from .text_utils import build_text_dataset, data_split, tokenize_function

# Main
if __name__ == "__main__":
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--num_train_epochs", type=float, default=3)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--output_dir", default="./checkpoint")

    parser.add_argument("--per_device_train_batch_size", type=int, default=16)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=16)

    args = parser.parse_args()

    df = pd.read_csv(args.data_root)
    train, val, test = data_split(df)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    model_name = "klue/roberta-base"
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train = build_text_dataset(train, ["title", "abstract"])
    val = build_text_dataset(val, ["title", "abstract"])

    train = train.map(
        tokenize_function,
        fn_kwargs={"tokenizer": tokenizer},
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing",
    )
    val = val.map(
        tokenize_function,
        fn_kwargs={"tokenizer": tokenizer},
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing",
    )

    data_collector = DataCollatorForLanguageModeling(tokenizer, mlm=True)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=val,
        data_collator=data_collector,
        processing_class=tokenizer,
    )

    trainer.train()

    eval_result = trainer.evaluate()
    eval_loss = eval_result.get("eval_loss", None)

    if eval_loss is not None:
        perplexity = math.exp(eval_loss)
        print(f"Eval loss: {eval_loss:.4f}")
        print(f"Perplexity: {perplexity:.4f}")

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Saved domain-adapted RoBERTa to {args.output_dir}")
