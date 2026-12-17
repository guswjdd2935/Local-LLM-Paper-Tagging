import argparse

import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from .text_utils import data_split


# tokenization 진행
def encode_text(
    title, abstract, tokenizer, encoder, max_length=512
):  # max_length == 512인 이유: roberta 최대 처리 token이 512
    text = f"{title}\n{abstract}"

    inputs = tokenizer(
        text,
        return_tensors="pt",  # pytorch -> Tensor로 변환
        truncation=True,  # max length 뒤에는 모두 자름
        max_length=max_length,
        padding="max_length",
    )

    inputs = {k: v.to(encoder.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = encoder(**inputs)

    token_embeddings = (
        outputs.last_hidden_state
    )  # [doc, seq_len, hidden_dim] hidden_dim: token을 표현하는 숫자의 개수 ex) [1, 512, 768]
    attention_mask = inputs[
        "attention_mask"
    ]  # 어디까지가 진짜 text고, 어디부터 padding인지 알려줌 [doc, seq_len] ex) [1, 512]

    return token_embeddings, attention_mask, inputs


# =====================================================================================================================================
# text concat
def row_to_text(row, columns, include_col_name):
    if columns is None:
        columns = row.index.tolist()

    parts = []

    for col in columns:
        value = row.get(col, "")

        if pd.isna(value):
            continue

        value = str(value).strip()

        if not value:
            continue

        if include_col_name:
            parts.append(f"{col}: {value}")
        else:
            parts.append(value)

    return "\n".join(parts)


# =====================================================================================================================================
# text concat
def text_return(df):
    target_columns = ["title", "abstract"]
    texts = []
    for idx, row in df.iterrows():
        text = row_to_text(row, columns=target_columns, include_col_name=False)

        if text:
            texts.append({"row_index": idx, "text": text})

    texts_df = pd.DataFrame(texts)
    return texts_df


# =====================================================================================================================================
# Main
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_data", required=True)
    parser.add_argument("--model_path", default="./checkpoint")

    args = parser.parse_args()

    data = pd.read_csv(args.input_data)
    train, val, test = data_split(data)

    model_path = args.model_path

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path, attn_implementation="eager").to(device)

    train = text_return(train)
    val = text_return(val)
    test = text_return(test)

    inputs = tokenizer(
        train["text"].iloc[0], return_tensors="pt", truncation=True, max_length=512, padding=True
    ).to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    attentions = outputs.attentions
    input_ids = inputs["input_ids"][0].detach().cpu()
    tokens = tokenizer.convert_ids_to_tokens(input_ids.tolist())

    # 마지막 layer attention
    last_layer_attn = attentions[-1]  # [1, heads, seq_len, seq_len]
    last_layer_attn = last_layer_attn[0]  # [heads, seq_len, seq_len]

    # 모든 head 평균
    mean_attn = last_layer_attn.mean(dim=0)  # [seq_len, seq_len]

    # RoBERTa의 첫 토큰 <s>가 각 token을 보는 attention
    cls_attn = mean_attn[0].detach().cpu()

    for i, (tok, score) in enumerate(zip(tokens, cls_attn.tolist())):
        print(f"{i:3d} | {tok:15s} | {score:.6f}")
