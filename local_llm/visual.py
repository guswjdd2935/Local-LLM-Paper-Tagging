import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


def load_data(input_path, encoding="utf-8"):
    input_path = Path(input_path)
    suffix = input_path.suffix.lower()

    if suffix == ".csv":
        try:
            return pd.read_csv(input_path, encoding=encoding)
        except UnicodeDecodeError:
            return pd.read_csv(input_path, encoding="cp949")

    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(input_path)

    raise ValueError(f"지원하지 않는 파일 형식입니다: {suffix}")


def safe_text(value):
    if value is None:
        return ""

    if pd.isna(value):
        return ""

    return str(value).strip()


def filter_english_rows(df):
    has_korean_df = df.applymap(lambda x: bool(re.search(r"[가-힣]", str(x))) if pd.notna(x) else False)
    row_has_korean = has_korean_df.any(axis=1)
    return df[~row_has_korean].copy()


def row_to_text(row, title_col, abstract_col):
    title = safe_text(row.get(title_col, ""))
    abstract = safe_text(row.get(abstract_col, ""))

    text = f"{title}\n{abstract}".strip()

    return title, abstract, text


def get_attention_outputs(
    text,
    tokenizer,
    model,
    device,
    max_length=512,
    layer_idx=-1,
    head_idx=-1,
):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    ).to(device)

    with torch.no_grad():
        outputs = model(
            **inputs,
            output_attentions=True,
            return_dict=True,
        )

    input_ids = inputs["input_ids"][0].detach().cpu()
    tokens = tokenizer.convert_ids_to_tokens(input_ids.tolist())

    attentions = outputs.attentions

    # attentions[layer] shape: [batch, heads, seq_len, seq_len]
    layer_attention = attentions[layer_idx][0]  # [heads, seq_len, seq_len]

    if head_idx == -1:
        # 모든 head 평균
        attention_matrix = layer_attention.mean(dim=0)
    else:
        # 특정 head만 사용
        attention_matrix = layer_attention[head_idx]

    attention_matrix = attention_matrix.detach().cpu()

    # [CLS] 또는 첫 번째 special token이 각 token을 보는 attention
    cls_attention = attention_matrix[0].detach().cpu()

    return tokens, attention_matrix, cls_attention


def save_cls_attention_csv(tokens, cls_attention, output_csv):
    rows = []

    for idx, (tok, score) in enumerate(zip(tokens, cls_attention.tolist())):
        rows.append(
            {
                "token_index": idx,
                "token": tok,
                "cls_attention_score": float(score),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")


def plot_attention_heatmap(
    tokens,
    attention_matrix,
    output_png,
    max_tokens_show=60,
    title="Attention Heatmap",
):
    show_len = min(len(tokens), max_tokens_show)

    show_tokens = tokens[:show_len]
    show_attention = attention_matrix[:show_len, :show_len].numpy()

    plt.figure(figsize=(14, 12))
    plt.imshow(show_attention, aspect="auto")
    plt.xticks(range(show_len), show_tokens, rotation=90, fontsize=8)
    plt.yticks(range(show_len), show_tokens, fontsize=8)
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_png, dpi=300)
    plt.close()


def print_top_cls_attention(tokens, cls_attention, top_k=20):
    special_or_bad = {
        "[CLS]",
        "[SEP]",
        "[PAD]",
        "<s>",
        "</s>",
        "<pad>",
        ".",
        ",",
        ":",
        ";",
        "-",
        "(",
        ")",
        "[",
        "]",
        "{",
        "}",
        "?",
        "!",
    }

    scored = []

    for idx, (tok, score) in enumerate(zip(tokens, cls_attention.tolist())):
        if tok in special_or_bad:
            continue

        scored.append(
            {
                "token_index": idx,
                "token": tok,
                "score": float(score),
            }
        )

    scored = sorted(scored, key=lambda x: x["score"], reverse=True)

    print("\nTop [CLS] attention tokens:")
    for item in scored[:top_k]:
        print(f"{item['token_index']:3d} | {item['token']:20s} | {item['score']:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_data", required=True)
    parser.add_argument("--model_name_or_path", default="allenai/scibert_scivocab_uncased")

    parser.add_argument("--title_col", default="title")
    parser.add_argument("--abstract_col", default="abstract")
    parser.add_argument("--encoding", default="utf-8")

    parser.add_argument("--english_only", action="store_true")
    parser.add_argument("--target_row", type=int, default=0)

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_tokens_show", type=int, default=60)

    parser.add_argument("--layer_idx", type=int, default=-1, help="-1이면 마지막 layer")

    parser.add_argument(
        "--head_idx", type=int, default=-1, help="-1이면 모든 head 평균, 0~head_num-1이면 특정 head"
    )

    parser.add_argument("--output_dir", default="./attention_outputs")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_data(args.input_data, encoding=args.encoding)

    if args.english_only:
        df = filter_english_rows(df)
        print(f"English-only rows: {len(df)}")

    if args.title_col not in df.columns:
        raise ValueError(f"{args.title_col} column이 없습니다. 현재 columns: {list(df.columns)}")

    if args.abstract_col not in df.columns:
        raise ValueError(f"{args.abstract_col} column이 없습니다. 현재 columns: {list(df.columns)}")

    row = df.iloc[args.target_row]

    title, abstract, text = row_to_text(
        row=row,
        title_col=args.title_col,
        abstract_col=args.abstract_col,
    )

    print("=" * 100)
    print(f"target_row: {args.target_row}")
    print(f"title: {title[:200]}")
    print("input preview:")
    print(text[:500])

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    model = AutoModel.from_pretrained(args.model_name_or_path, attn_implementation="eager").to(device)
    model.eval()

    tokens, attention_matrix, cls_attention = get_attention_outputs(
        text=text,
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_length=args.max_length,
        layer_idx=args.layer_idx,
        head_idx=args.head_idx,
    )

    print(f"\nnum tokens: {len(tokens)}")
    print(f"attention matrix shape: {attention_matrix.shape}")

    row_id = args.target_row

    heatmap_path = output_dir / f"attention_heatmap_row{row_id}.png"
    cls_csv_path = output_dir / f"cls_attention_row{row_id}.csv"

    title_text = f"Attention Heatmap | row={row_id} | layer={args.layer_idx} | head={args.head_idx}"

    plot_attention_heatmap(
        tokens=tokens,
        attention_matrix=attention_matrix,
        output_png=heatmap_path,
        max_tokens_show=args.max_tokens_show,
        title=title_text,
    )

    save_cls_attention_csv(
        tokens=tokens,
        cls_attention=cls_attention,
        output_csv=cls_csv_path,
    )

    print_top_cls_attention(
        tokens=tokens,
        cls_attention=cls_attention,
        top_k=20,
    )

    print(f"\nSaved heatmap to: {heatmap_path}")
    print(f"Saved [CLS] attention scores to: {cls_csv_path}")
