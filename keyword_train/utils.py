import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoModel, AutoTokenizer

DEFAULT_DATA_PATH = "dataset/english.xlsx"
DEFAULT_SEARCH_SPACE_DIR = "dataset/search_space"
DEFAULT_MODEL_NAME = "allenai/scibert_scivocab_uncased"
KEYWORD_COLUMNS = [f"keyword_{idx}" for idx in range(1, 6)]
NOUN_POS_TAGS = {"NN", "NNS", "NNP", "NNPS"}
STOPWORDS = {
    "i",
    "me",
    "my",
    "mine",
    "myself",
    "we",
    "us",
    "our",
    "ours",
    "ourselves",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
    "he",
    "him",
    "his",
    "himself",
    "she",
    "her",
    "hers",
    "herself",
    "they",
    "them",
    "their",
    "theirs",
    "themselves",
    "it",
    "its",
    "itself",
    "this",
    "that",
    "these",
    "those",
    "who",
    "whom",
    "whose",
    "which",
    "what",
    "method",
    "methods",
    "result",
    "results",
    "condition",
    "conditions",
    "study",
    "paper",
    "approach",
    "system",
    "model",
    "models",
    "data",
    "dataset",
    "datasets",
    "analysis",
    "using",
    "based",
    "proposed",
    "resulting",
    "fabricating",
    "effect",
    "effects",
    "performance",
    "experiment",
    "experiments",
    "evaluation",
    "problem",
    "task",
    "technique",
    "techniques",
    "algorithm",
    "algorithms",
    "framework",
    "process",
    "information",
    "time",
    "test",
    "tests",
    "case",
    "cases",
    "value",
    "values",
    "significant",
    "different",
    "important",
    "various",
    "several",
    "application",
    "applications",
    "article",
    "use of",
    "uses of",
    "effect of",
    "effects of",
    "role of",
    "impact of",
    "based on",
    "using",
    "used for",
    "analysis of",
    "study of",
    "evaluation of",
    "performance of",
    "application of",
    "applications of",
    "development of",
    "implementation of",
    "comparison of",
    "investigation of",
    "proposed",
    "new",
    "novel",
    "of",
    "for",
    "to",
    "in",
    "on",
    "at",
    "by",
    "with",
    "without",
    "from",
    "into",
    "during",
    "through",
    "between",
    "among",
    "and",
    "or",
    "but",
    "the",
    "a",
    "an",
}
TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9.+#&-]*")


GENERIC_SINGLE_WORDS = {
    "method",
    "methods",
    "result",
    "results",
    "condition",
    "conditions",
    "study",
    "paper",
    "approach",
    "system",
    "systems",
    "model",
    "models",
    "data",
    "dataset",
    "datasets",
    "analysis",
    "using",
    "based",
    "proposed",
    "resulting",
    "fabricating",
    "effect",
    "effects",
    "performance",
    "experiment",
    "experiments",
    "evaluation",
    "problem",
    "problems",
    "task",
    "technique",
    "techniques",
    "algorithm",
    "algorithms",
    "framework",
    "process",
    "information",
    "time",
    "test",
    "tests",
    "case",
    "cases",
    "value",
    "values",
    "significant",
    "different",
    "important",
    "various",
    "several",
    "application",
    "applications",
    "article",
    "new",
    "novel",
    "propose",
    "proposes",
    "used",
    "use",
    "order",
    "high",
    "low",
    "compared",
    "addition",
    "existing",
    "applied",
    "developed",
    "current",
    "present",
    "shows",
    "showed",
    "obtained",
    "improved",
    "better",
    "recently",
    "effective",
    "analyzed",
    "investigated",
    "designed",
}
GENERIC_PREFIXES = [
    "use of",
    "uses of",
    "effect of",
    "effects of",
    "role of",
    "impact of",
    "based on",
    "using",
    "used for",
    "analysis of",
    "study of",
    "evaluation of",
    "performance of",
    "application of",
    "applications of",
    "development of",
    "implementation of",
    "comparison of",
    "investigation of",
    "proposed",
    "new",
    "novel",
]
BAD_EDGE_WORDS = {
    "of",
    "for",
    "to",
    "in",
    "on",
    "at",
    "by",
    "with",
    "without",
    "from",
    "into",
    "during",
    "through",
    "between",
    "among",
    "and",
    "or",
    "but",
    "the",
    "a",
    "an",
}
BAD_POS_PREFIXES = {"VB", "PRP"}
BAD_POS_EXACT = {"MD", "WP", "WP$"}
NOUN_LIKE_POS_PREFIXES = {"NN", "FW"}
TECHNICAL_VERB_FORM_TERMS = {
    "learning",
    "training",
    "testing",
    "clustering",
    "ranking",
    "embedding",
    "modeling",
    "modelling",
    "mining",
    "monitoring",
    "retrieving",
    "reasoning",
    "tagging",
    "tracking",
    "matching",
    "sampling",
    "mapping",
    "processing",
    "forecasting",
    "scheduling",
    "segmentation",
    "supervised",
    "unsupervised",
    "semi-supervised",
    "distributed",
    "embedded",
    "structured",
    "unstructured",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_text(value):
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalize_text(text):
    text = safe_text(text).lower()
    text = text.replace("##", "")
    text = re.sub(r"[_/\\]+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9.+#& -]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .,:;!?()[]{}\"'")


def normalize_token(token):
    token = token.lstrip("Ġ▁").lower()
    token = token.replace("##", "")
    token = re.sub(r"[^a-zA-Z0-9.+#&-]+", "", token)
    return token.strip(".-_")


def normalize_word(word):
    word = normalize_text(word)
    return word.strip(".,;:()[]{}\"'`!?")


def is_punctuation(text):
    return bool(re.fullmatch(r"[\W_]+", safe_text(text)))


def is_content_word(word):
    word = normalize_word(word)
    if not word:
        return False
    if word in ENGLISH_STOP_WORDS or word in STOPWORDS:
        return False
    if len(word) < 3 or word.isdigit():
        return False
    if is_punctuation(word):
        return False
    return bool(re.search(r"[A-Za-z]", word))


def normalize_candidate_text(text):
    text = normalize_text(text)
    if not text:
        return ""
    changed = True
    while changed:
        changed = False
        for prefix in GENERIC_PREFIXES:
            prefix_with_space = prefix + " "
            if text.startswith(prefix_with_space):
                text = text[len(prefix_with_space) :].strip()
                changed = True
    words = text.split()
    while words and words[0] in BAD_EDGE_WORDS:
        words = words[1:]
    while words and words[-1] in BAD_EDGE_WORDS:
        words = words[:-1]
    return " ".join(words).strip(".,;:()[]{}\"'`!?")


def is_common_or_generic_word(word, common_terms=None):
    word = normalize_word(word)
    if not word:
        return True
    common_terms = common_terms or set()
    return (
        word in common_terms
        or word in GENERIC_SINGLE_WORDS
        or word in STOPWORDS
        or word in ENGLISH_STOP_WORDS
    )


def token_terms_from_text(text):
    terms = set()
    for match in TOKEN_RE.finditer(normalize_text(text)):
        term = normalize_token(match.group(0))
        if is_content_word(term):
            terms.add(term)
    return terms


def keyword_terms(keyword_values):
    terms = set()
    for value in keyword_values:
        text = normalize_text(value)
        if not text:
            continue
        for match in TOKEN_RE.finditer(text):
            token = normalize_token(match.group(0))
            if token and token not in STOPWORDS and len(token) > 1:
                terms.add(token)
    return terms


def load_keyword_dataframe(path=DEFAULT_DATA_PATH, max_rows=None):
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported data file: {path}")

    required = ["title", "abstract", *KEYWORD_COLUMNS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}. Available columns: {list(df.columns)}")

    if max_rows is not None:
        df = df.iloc[:max_rows].copy()
    return df.reset_index(drop=False).rename(columns={"index": "source_row_index"})


def split_dataframe(df, seed=42, train_ratio=0.6, val_ratio=0.1, test_ratio=0.3):
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train/val/test ratios must sum to 1.0")
    rng = np.random.default_rng(seed)
    indices = np.arange(len(df))
    rng.shuffle(indices)
    train_end = int(len(indices) * train_ratio)
    val_end = train_end + int(len(indices) * val_ratio)
    train_df = df.iloc[indices[:train_end]].reset_index(drop=True)
    val_df = df.iloc[indices[train_end:val_end]].reset_index(drop=True)
    test_df = df.iloc[indices[val_end:]].reset_index(drop=True)
    return train_df, val_df, test_df


def row_to_document(row):
    title = safe_text(row.get("title", ""))
    abstract = safe_text(row.get("abstract", ""))
    return "\n".join(part for part in [title, abstract] if part)


def build_common_terms(dataframe, df_threshold=0.05):
    total_docs = int(len(dataframe))
    counter = Counter()
    for _, row in dataframe.iterrows():
        counter.update(token_terms_from_text(row_to_document(row)))

    min_count = max(1, int(np.ceil(total_docs * df_threshold))) if total_docs else 1
    rows = []
    common_terms = set()
    for term, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        ratio = float(count / total_docs) if total_docs else 0.0
        row = {
            "term": term,
            "document_frequency": int(count),
            "document_frequency_ratio": ratio,
        }
        rows.append(row)
        if count >= min_count:
            common_terms.add(term)
    return common_terms, rows


def row_to_keywords(row):
    return [safe_text(row.get(col, "")) for col in KEYWORD_COLUMNS if safe_text(row.get(col, ""))]


def row_to_keyword_query(row, common_terms=None):
    filtered_keywords = []
    for keyword in row_to_keywords(row):
        normalized = normalize_candidate_text(keyword)
        words = normalized.split()
        if len(words) == 1 and is_common_or_generic_word(words[0], common_terms):
            continue
        if normalized:
            filtered_keywords.append(normalized)
    return " ; ".join(filtered_keywords)


class KeywordTrainDataset(torch.utils.data.Dataset):
    def __init__(self, dataframe, common_terms=None):
        self.rows = dataframe.to_dict(orient="records")
        self.common_terms = set(common_terms or [])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return {
            "row_index": int(row.get("source_row_index", index)),
            "document": row_to_document(row),
            "keywords": row_to_keywords(row),
            "keyword_query": row_to_keyword_query(row, self.common_terms),
        }


class KeywordBatchCollator:
    def __init__(self, tokenizer, max_length=512, query_max_length=96):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.query_max_length = query_max_length

    def __call__(self, examples):
        documents = [item["document"] for item in examples]
        keyword_queries = [item["keyword_query"] for item in examples]
        encoded = self.tokenizer(
            documents,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        valid_masks = encoded["attention_mask"].bool() & ~encoded["special_tokens_mask"].bool()
        query_encoded = self.tokenizer(
            keyword_queries,
            padding=True,
            truncation=True,
            max_length=self.query_max_length,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        query_valid_masks = (
            query_encoded["attention_mask"].bool() & ~query_encoded["special_tokens_mask"].bool()
        )
        encoded.pop("special_tokens_mask")
        query_encoded.pop("special_tokens_mask")
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "valid_mask": valid_masks,
            "query_input_ids": query_encoded["input_ids"],
            "query_attention_mask": query_encoded["attention_mask"],
            "query_valid_mask": query_valid_masks,
            "row_indices": torch.tensor([item["row_index"] for item in examples], dtype=torch.long),
        }


class KeywordImportanceModel(nn.Module):
    def __init__(self, model_name=DEFAULT_MODEL_NAME):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.importance_head = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state
        token_scores = self.importance_head(token_embeddings).squeeze(-1)
        return token_embeddings, token_scores


def token_infonce_loss(token_scores, positive_mask, valid_mask, temperature=0.07):
    logits = token_scores / temperature
    valid_logits = logits.masked_fill(~valid_mask, -1e9)
    positive_logits = logits.masked_fill(~positive_mask, -1e9)
    usable = positive_mask.any(dim=1) & valid_mask.any(dim=1)
    if not usable.any():
        return token_scores.sum() * 0.0, 0
    numerator = torch.logsumexp(positive_logits[usable], dim=1)
    denominator = torch.logsumexp(valid_logits[usable], dim=1)
    loss = -(numerator - denominator).mean()
    return loss, int(usable.sum().item())


def query_guided_soft_infonce_loss(
    token_embeddings,
    token_scores,
    query_embeddings,
    valid_mask,
    query_valid_mask,
    temperature=0.07,
    query_temperature=0.07,
):
    usable = valid_mask.any(dim=1) & query_valid_mask.any(dim=1)
    if not usable.any():
        return token_scores.sum() * 0.0, 0

    token_norm = F.normalize(token_embeddings, p=2, dim=-1)
    query_norm = F.normalize(query_embeddings, p=2, dim=-1)
    similarities = torch.sum(token_norm * query_norm.unsqueeze(1), dim=-1)
    teacher_logits = (similarities / query_temperature).masked_fill(~valid_mask, -1e9)
    teacher_weights = F.softmax(teacher_logits, dim=1).detach()

    score_logits = (token_scores / temperature).masked_fill(~valid_mask, -1e9)
    log_probs = F.log_softmax(score_logits, dim=1)
    per_sample_loss = -(teacher_weights * log_probs).sum(dim=1)
    loss = per_sample_loss[usable].mean()
    return loss, int(usable.sum().item())


def masked_mean_pool(token_embeddings, attention_mask):
    mask = attention_mask.bool().unsqueeze(-1).to(token_embeddings.device)
    summed = (token_embeddings * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)
    return F.normalize(summed / counts, p=2, dim=1)


def save_checkpoint(checkpoint_dir, model, tokenizer, config):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(checkpoint_dir / "encoder")
    tokenizer.save_pretrained(checkpoint_dir / "tokenizer")
    torch.save(model.importance_head.state_dict(), checkpoint_dir / "importance_head.pt")
    with (checkpoint_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)


def load_checkpoint(checkpoint_dir, device):
    checkpoint_dir = Path(checkpoint_dir)
    with (checkpoint_dir / "config.json").open("r", encoding="utf-8") as file:
        config = json.load(file)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir / "tokenizer")
    model = KeywordImportanceModel(str(checkpoint_dir / "encoder"))
    model.importance_head.load_state_dict(
        torch.load(checkpoint_dir / "importance_head.pt", weights_only=True, map_location="cpu")
    )
    model.to(device)
    model.eval()
    return tokenizer, model, config


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
