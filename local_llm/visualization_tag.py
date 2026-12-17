import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def safe_text(x):
    if x is None:
        return ""
    if pd.isna(x):
        return ""
    return str(x).strip()


def load_csv(path):
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp949")


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def shorten(text, max_len=35):
    text = safe_text(text)
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def get_topk(df, row_index, top_k=10):
    target = df[df["row_index"].astype(str) == str(row_index)].copy()

    if len(target) == 0:
        return target

    if "rank" in target.columns:
        target = target.sort_values("rank")
    elif "combined_score" in target.columns:
        target = target.sort_values("combined_score", ascending=False)

    target = target.head(top_k).copy()
    return target


def tag_set(df):
    if len(df) == 0:
        return set()
    return set([safe_text(x).lower() for x in df["predicted_tag"].tolist() if safe_text(x)])


def jaccard(a, b):
    if len(a) == 0 and len(b) == 0:
        return 1.0
    union = a | b
    inter = a & b
    if len(union) == 0:
        return 0.0
    return len(inter) / len(union)


# ============================================================
# Figure 1. Top-k comparison
# ============================================================


def plot_topk_comparison(att_df, cos_df, half_df, row_index, output_path, top_k=10):
    methods = [
        ("Attention only (α=1.0)", att_df),
        ("Cosine only (α=0.0)", cos_df),
        ("Half-and-half (α=0.5)", half_df),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=False)

    for ax, (title, df) in zip(axes, methods):
        target = get_topk(df, row_index, top_k=top_k)

        if len(target) == 0:
            ax.set_title(title)
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.axis("off")
            continue

        labels = [shorten(x, 28) for x in target["predicted_tag"].tolist()][::-1]
        scores = pd.to_numeric(target["combined_score"], errors="coerce").fillna(0).tolist()[::-1]

        bars = ax.barh(labels, scores)
        ax.set_title(title)
        ax.set_xlabel("Final Score")

        for bar, score in zip(bars, scores):
            ax.text(
                bar.get_width(),
                bar.get_y() + bar.get_height() / 2,
                f"{score:.3f}",
                va="center",
                ha="left",
                fontsize=9,
            )

    plt.suptitle(f"Top-{top_k} Tag Comparison | row_index={row_index}", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved: {output_path}")


# ============================================================
# Figure 2. Jaccard overlap heatmap
# ============================================================


def plot_jaccard_heatmap(att_df, cos_df, half_df, row_index, output_path, top_k=10):
    att_tags = tag_set(get_topk(att_df, row_index, top_k))
    cos_tags = tag_set(get_topk(cos_df, row_index, top_k))
    half_tags = tag_set(get_topk(half_df, row_index, top_k))

    labels = ["Attention", "Cosine", "Half-half"]
    sets = [att_tags, cos_tags, half_tags]

    mat = np.zeros((3, 3), dtype=float)

    for i in range(3):
        for j in range(3):
            mat[i, j] = jaccard(sets[i], sets[j])

    plt.figure(figsize=(6, 5))
    plt.imshow(mat, aspect="auto")
    plt.colorbar(label="Jaccard Similarity")

    plt.xticks(range(3), labels)
    plt.yticks(range(3), labels)
    plt.title(f"Tag Set Overlap Heatmap | row_index={row_index}")

    for i in range(3):
        for j in range(3):
            plt.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=11)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved: {output_path}")


# ============================================================
# Figure 3. Tag presence matrix
# ============================================================


def build_score_dict(df, row_index, top_k=10):
    target = get_topk(df, row_index, top_k)
    score_dict = {}

    for _, row in target.iterrows():
        tag = safe_text(row["predicted_tag"]).lower()
        score = pd.to_numeric(row.get("combined_score", 0), errors="coerce")
        if pd.isna(score):
            score = 0.0
        score_dict[tag] = float(score)

    return score_dict


def plot_tag_presence_matrix(att_df, cos_df, half_df, row_index, output_path, top_k=10):
    att_scores = build_score_dict(att_df, row_index, top_k)
    cos_scores = build_score_dict(cos_df, row_index, top_k)
    half_scores = build_score_dict(half_df, row_index, top_k)

    all_tags = sorted(set(att_scores) | set(cos_scores) | set(half_scores))

    if len(all_tags) == 0:
        print("No tags to visualize.")
        return

    matrix = []
    text_matrix = []

    for tag in all_tags:
        row_vals = []
        row_txt = []

        for d in [att_scores, cos_scores, half_scores]:
            score = d.get(tag, 0.0)
            row_vals.append(score)
            if tag in d:
                row_txt.append(f"{score:.2f}")
            else:
                row_txt.append("")

        matrix.append(row_vals)
        text_matrix.append(row_txt)

    matrix = np.array(matrix)

    display_tags = [shorten(t, 35) for t in all_tags]

    fig_h = max(5, 0.4 * len(all_tags) + 2)

    plt.figure(figsize=(8, fig_h))
    plt.imshow(matrix, aspect="auto")

    plt.colorbar(label="Final Score")
    plt.xticks(range(3), ["Attention", "Cosine", "Half-half"])
    plt.yticks(range(len(display_tags)), display_tags)
    plt.title(f"Tag Presence Matrix | row_index={row_index}")

    for i in range(len(all_tags)):
        for j in range(3):
            if text_matrix[i][j] != "":
                plt.text(j, i, text_matrix[i][j], ha="center", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved: {output_path}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--attention_csv", required=True)
    parser.add_argument("--cosine_csv", required=True)
    parser.add_argument("--half_csv", required=True)

    parser.add_argument("--row_index", type=int, required=True)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--output_dir", default="alpha_comparison_visuals")

    args = parser.parse_args()

    ensure_dir(args.output_dir)

    att_df = load_csv(args.attention_csv)
    cos_df = load_csv(args.cosine_csv)
    half_df = load_csv(args.half_csv)

    required_cols = ["row_index", "predicted_tag", "combined_score"]
    for name, df in [
        ("attention_csv", att_df),
        ("cosine_csv", cos_df),
        ("half_csv", half_df),
    ]:
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"{name}에 '{col}' column이 없습니다. 현재 columns: {list(df.columns)}")

    output_dir = Path(args.output_dir)

    plot_topk_comparison(
        att_df=att_df,
        cos_df=cos_df,
        half_df=half_df,
        row_index=args.row_index,
        output_path=output_dir / f"row_{args.row_index}_topk_comparison.png",
        top_k=args.top_k,
    )

    plot_jaccard_heatmap(
        att_df=att_df,
        cos_df=cos_df,
        half_df=half_df,
        row_index=args.row_index,
        output_path=output_dir / f"row_{args.row_index}_jaccard_heatmap.png",
        top_k=args.top_k,
    )

    plot_tag_presence_matrix(
        att_df=att_df,
        cos_df=cos_df,
        half_df=half_df,
        row_index=args.row_index,
        output_path=output_dir / f"row_{args.row_index}_tag_presence_matrix.png",
        top_k=args.top_k,
    )
