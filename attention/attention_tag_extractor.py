# ============================================================
# attention_tag_extractor.py
# SciBERT Attention-based Tag Extractor
# FAISS 검색 전 단계까지만 수행
# ============================================================

import re
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


class AttentionTagExtractor:
    def __init__(
        self,
        model_name: str = "allenai/scibert_scivocab_uncased",
        max_length: int = 512,
        attention_threshold: float = 0.03,
        top_n_tags: int = 10,
        alpha: float = 1.0,
        beta: float = 1.0,
        remove_special_chars: bool = True,
        lowercase: bool = True,
        device: Optional[str] = None,
    ):

        self.model_name = model_name
        self.max_length = max_length
        self.attention_threshold = attention_threshold
        self.top_n_tags = top_n_tags
        self.alpha = alpha
        self.beta = beta
        self.remove_special_chars = remove_special_chars
        self.lowercase = lowercase

        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        self.last_model_load_time_sec = None
        self.last_inference_time_sec = None

        self.research_stop_phrases = self._build_research_stop_phrases()

        start_time = time.perf_counter()

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        self.model = AutoModel.from_pretrained(
            self.model_name, attn_implementation="eager", output_attentions=True
        ).to(self.device)

        self.model.eval()

        self._sync_cuda()
        self.last_model_load_time_sec = time.perf_counter() - start_time

    # --------------------------------------------------------
    # 0. Utility
    # --------------------------------------------------------
    def _sync_cuda(self):
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        a_norm = np.linalg.norm(a)
        b_norm = np.linalg.norm(b)

        if a_norm == 0 or b_norm == 0:
            return 0.0

        return float(np.dot(a, b) / (a_norm * b_norm))

    # --------------------------------------------------------
    # 1. Model parameter check
    # --------------------------------------------------------
    def get_model_parameter_summary(self) -> Dict[str, Any]:
        total_params = sum(p.numel() for p in self.model.parameters())

        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        non_trainable_params = total_params - trainable_params

        param_memory_mb = total_params * 4 / (1024**2)

        return {
            "model_name": self.model_name,
            "device": self.device,
            "hidden_size": self.model.config.hidden_size,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "non_trainable_parameters": non_trainable_params,
            "parameter_memory_mb_float32": param_memory_mb,
            "model_load_time_sec": self.last_model_load_time_sec,
        }

    def print_model_parameter_summary(self):
        summary = self.get_model_parameter_summary()

        print("=" * 80)
        print("Model Parameter Summary")
        print("=" * 80)
        print(f"Model name               : {summary['model_name']}")
        print(f"Device                   : {summary['device']}")
        print(f"Hidden size              : {summary['hidden_size']}")
        print(f"Total parameters         : {summary['total_parameters']:,}")
        print(f"Trainable parameters     : {summary['trainable_parameters']:,}")
        print(f"Non-trainable parameters : {summary['non_trainable_parameters']:,}")
        print(f"Parameter memory         : {summary['parameter_memory_mb_float32']:.2f} MB")
        print(f"Model load time          : {summary['model_load_time_sec']:.4f} sec")

    def print_model_layers(self, max_layers: int = 50):
        print("=" * 80)
        print("Model Layers")
        print("=" * 80)

        for idx, (name, param) in enumerate(self.model.named_parameters()):
            if idx >= max_layers:
                print(f"... 생략됨: max_layers={max_layers}")
                break

            print(
                f"{idx:03d} | {name:70s} | "
                f"shape={tuple(param.shape)} | "
                f"params={param.numel():,} | "
                f"trainable={param.requires_grad}"
            )

    # --------------------------------------------------------
    # 2. Research stop phrases
    # --------------------------------------------------------
    def _build_research_stop_phrases(self) -> set:
        phrases = [
            # 논문 일반 표현
            "this paper",
            "in this paper",
            "this article",
            "in this article",
            "this study",
            "in this study",
            "this work",
            "in this work",
            "this research",
            "in this research",
            "the paper",
            "the article",
            "the study",
            "the work",
            "our paper",
            "our study",
            "our work",
            # 저자 행동 표현
            "we propose",
            "we proposed",
            "we present",
            "we presented",
            "we introduce",
            "we introduced",
            "we develop",
            "we developed",
            "we investigate",
            "we investigated",
            "we demonstrate",
            "we demonstrated",
            "we show",
            "we evaluate",
            "we analyze",
            "we examine",
            "we consider",
            "we address",
            # 연구에서 자주 나오는 일반 표현
            "proposed method",
            "proposed approach",
            "proposed model",
            "proposed framework",
            "proposed algorithm",
            "experimental results",
            "extensive experiments",
            "results show",
            "results demonstrate",
            "the results",
            "the proposed",
            "state of the art",
            "state-of-the-art",
            "significant improvement",
            "high performance",
            "better performance",
            "existing methods",
            "previous methods",
            "recent years",
            "many studies",
        ]

        return set(self.normalize_text(phrase) for phrase in phrases)

    # --------------------------------------------------------
    # 3. Text preprocessing
    # --------------------------------------------------------
    def normalize_text(self, text: Any) -> str:
        """
        특수문자 및 불필요한 공백 제거.
        """

        if text is None or pd.isna(text):
            return ""

        text = str(text)

        if self.lowercase:
            text = text.lower()

        text = re.sub(r"[\n\r\t]+", " ", text)

        if self.remove_special_chars:
            # 영어, 숫자, 한글, 공백, hyphen만 유지
            text = re.sub(r"[^a-zA-Z0-9가-힣\s\-]", " ", text)

        # hyphen 주변 공백 정리
        text = re.sub(r"\s*-\s*", "-", text)

        # 중복 공백 제거
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def normalize_for_matching(self, text: Any) -> str:

        text = self.normalize_text(text)
        text = text.replace("-", " ")
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def remove_research_phrases_from_text(self, text: Any) -> str:

        text = self.normalize_text(text)

        sorted_phrases = sorted(self.research_stop_phrases, key=len, reverse=True)

        for phrase in sorted_phrases:
            if not phrase:
                continue

            escaped = re.escape(phrase)

            text = re.sub(rf"\b{escaped}\b", " ", text)

        text = re.sub(r"\s+", " ", text).strip()

        return text

    def preprocess_title_abstract(self, title: Any, abstract: Any) -> Dict[str, str]:
        clean_title = self.remove_research_phrases_from_text(title)
        clean_abstract = self.remove_research_phrases_from_text(abstract)

        return {
            "title": clean_title,
            "abstract": clean_abstract,
            "text": f"{clean_title} {clean_abstract}".strip(),
        }

    # --------------------------------------------------------
    # 4. Encoding
    # --------------------------------------------------------
    def encode_text(self, title: Any, abstract: Any):

        preprocessed = self.preprocess_title_abstract(title, abstract)

        clean_title = preprocessed["title"]
        clean_abstract = preprocessed["abstract"]

        encoded = self.tokenizer(
            clean_title,
            clean_abstract,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
        )

        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)

        input_ids = encoded["input_ids"][0]
        attention_mask = encoded["attention_mask"][0]

        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)

        valid_indices = attention_mask.nonzero(as_tuple=True)[0]

        valid_tokens = [tokens[i] for i in valid_indices]

        token_embeddings = outputs.last_hidden_state[0][valid_indices]
        token_embeddings = token_embeddings.detach().cpu().numpy()

        attentions = outputs.attentions

        return {
            "tokens": valid_tokens,
            "token_embeddings": token_embeddings,
            "attentions": attentions,
            "valid_indices": valid_indices,
            "preprocessed": preprocessed,
        }

    # --------------------------------------------------------
    # 5. Attention score
    # --------------------------------------------------------
    def get_token_attention_scores(self, attentions, valid_indices):
        last_layer_attention = attentions[-1][0]
        # shape: [num_heads, seq_len, seq_len]

        mean_attention = last_layer_attention.mean(dim=0)
        # shape: [seq_len, seq_len]

        valid_attention_matrix = mean_attention[valid_indices][:, valid_indices]
        # shape: [valid_token_len, valid_token_len]

        token_scores = valid_attention_matrix.mean(dim=0)

        return {
            "token_scores": token_scores.detach().cpu().numpy(),
            "attention_matrix": valid_attention_matrix.detach().cpu().numpy(),
        }

    # --------------------------------------------------------
    # 6. WordPiece span cleaning
    # --------------------------------------------------------
    def clean_wordpiece_span(self, tokens: List[str]) -> str:

        words = []
        current_word = ""

        for token in tokens:
            if token in ["[CLS]", "[SEP]", "[PAD]"]:
                continue

            if token.startswith("##"):
                current_word += token[2:]
            else:
                if current_word:
                    words.append(current_word)
                current_word = token

        if current_word:
            words.append(current_word)

        span_text = " ".join(words)
        span_text = self.normalize_text(span_text)

        return span_text

    def is_research_stop_span(self, span_text: str) -> bool:
        normalized = self.normalize_for_matching(span_text)

        if normalized in self.research_stop_phrases:
            return True

        for phrase in self.research_stop_phrases:
            phrase_for_match = self.normalize_for_matching(phrase)

            if not phrase_for_match:
                continue

            if normalized.startswith(phrase_for_match + " "):
                return True

            if normalized.endswith(" " + phrase_for_match):
                return True

        return False

    def is_valid_span_text(self, span_text: str) -> bool:

        if not span_text:
            return False

        normalized = self.normalize_for_matching(span_text)

        if len(normalized) <= 1:
            return False

        if normalized.isdigit():
            return False

        if self.is_research_stop_span(normalized):
            return False

        generic_single_words = {
            "paper",
            "study",
            "article",
            "work",
            "research",
            "method",
            "approach",
            "model",
            "framework",
            "algorithm",
            "result",
            "results",
            "experiment",
            "experiments",
            "performance",
            "analysis",
            "data",
            "system",
            "problem",
            "task",
            "field",
            "area",
            "novel",
            "new",
            "effective",
            "efficient",
            "proposed",
            "based",
            "using",
            "used",
            "use",
            "various",
            "several",
            "different",
        }

        if normalized in generic_single_words:
            return False

        return True

    # --------------------------------------------------------
    # 7. Span construction
    # --------------------------------------------------------
    def build_spans(
        self,
        tokens: List[str],
        token_embeddings: np.ndarray,
        token_scores: np.ndarray,
        attention_matrix: np.ndarray,
    ) -> List[Dict[str, Any]]:

        spans = []

        current_tokens = []
        current_indices = []

        for i, token in enumerate(tokens):
            # special token을 만나면 현재 span을 종료
            if token in ["[CLS]", "[SEP]", "[PAD]"]:
                if current_tokens:
                    self._append_span(
                        spans=spans,
                        span_tokens=current_tokens,
                        span_indices=current_indices,
                        token_embeddings=token_embeddings,
                        token_scores=token_scores,
                    )

                current_tokens = []
                current_indices = []
                continue

            if not current_tokens:
                current_tokens = [token]
                current_indices = [i]
                continue

            prev_idx = current_indices[-1]

            pair_attention = (attention_matrix[prev_idx, i] + attention_matrix[i, prev_idx]) / 2

            if pair_attention >= self.attention_threshold:
                current_tokens.append(token)
                current_indices.append(i)
            else:
                self._append_span(
                    spans=spans,
                    span_tokens=current_tokens,
                    span_indices=current_indices,
                    token_embeddings=token_embeddings,
                    token_scores=token_scores,
                )

                current_tokens = [token]
                current_indices = [i]

        if current_tokens:
            self._append_span(
                spans=spans,
                span_tokens=current_tokens,
                span_indices=current_indices,
                token_embeddings=token_embeddings,
                token_scores=token_scores,
            )

        return spans

    def _append_span(
        self,
        spans: List[Dict[str, Any]],
        span_tokens: List[str],
        span_indices: List[int],
        token_embeddings: np.ndarray,
        token_scores: np.ndarray,
    ):
        span_text = self.clean_wordpiece_span(span_tokens)

        if not self.is_valid_span_text(span_text):
            return

        span_embedding = token_embeddings[span_indices].mean(axis=0)
        span_attention_score = float(np.mean(token_scores[span_indices]))

        spans.append(
            {
                "span": span_text,
                "tokens": span_tokens,
                "token_indices": span_indices,
                "attention_score": span_attention_score,
                "embedding": span_embedding,
            }
        )

    # --------------------------------------------------------
    # 8. Document embedding
    # --------------------------------------------------------
    def get_document_embedding(self, tokens: List[str], token_embeddings: np.ndarray) -> np.ndarray:
        valid_embeddings = []

        for token, embedding in zip(tokens, token_embeddings):
            if token not in ["[CLS]", "[SEP]", "[PAD]"]:
                valid_embeddings.append(embedding)

        if len(valid_embeddings) == 0:
            raise ValueError("유효한 token embedding이 없습니다.")

        valid_embeddings = np.array(valid_embeddings)

        document_embedding = valid_embeddings.mean(axis=0)

        return document_embedding

    # --------------------------------------------------------
    # 9. Tag scoring
    # --------------------------------------------------------
    def score_spans(
        self, spans: List[Dict[str, Any]], document_embedding: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        tag_score =
            alpha * attention_score + beta * document_similarity
        """

        scored_tags = []

        for span in spans:
            span_embedding = span["embedding"]

            document_similarity = self._cosine_similarity(span_embedding, document_embedding)

            tag_score = self.alpha * span["attention_score"] + self.beta * document_similarity

            scored_tags.append(
                {
                    "tag": span["span"],
                    "tokens": span["tokens"],
                    "token_indices": span["token_indices"],
                    "attention_score": float(span["attention_score"]),
                    "document_similarity": float(document_similarity),
                    "tag_score": float(tag_score),
                    "embedding": span_embedding.astype("float32"),
                }
            )

        scored_tags = sorted(scored_tags, key=lambda x: x["tag_score"], reverse=True)

        return scored_tags[: self.top_n_tags]

    # --------------------------------------------------------
    # 10. Full tag extraction
    # --------------------------------------------------------
    def extract_tags(self, title: Any, abstract: Any, return_embeddings: bool = True) -> Dict[str, Any]:

        start_time = time.perf_counter()

        encoded_output = self.encode_text(title=title, abstract=abstract)

        tokens = encoded_output["tokens"]
        token_embeddings = encoded_output["token_embeddings"]
        attentions = encoded_output["attentions"]
        valid_indices = encoded_output["valid_indices"]

        attention_output = self.get_token_attention_scores(attentions=attentions, valid_indices=valid_indices)

        token_scores = attention_output["token_scores"]
        attention_matrix = attention_output["attention_matrix"]

        spans = self.build_spans(
            tokens=tokens,
            token_embeddings=token_embeddings,
            token_scores=token_scores,
            attention_matrix=attention_matrix,
        )

        document_embedding = self.get_document_embedding(tokens=tokens, token_embeddings=token_embeddings)

        tags = self.score_spans(spans=spans, document_embedding=document_embedding)

        if not return_embeddings:
            for tag in tags:
                tag.pop("embedding", None)

        self._sync_cuda()
        inference_time = time.perf_counter() - start_time
        self.last_inference_time_sec = inference_time

        return {
            "preprocessed": encoded_output["preprocessed"],
            "tags": tags,
            "runtime": {"single_sample_inference_time_sec": inference_time},
        }

    # --------------------------------------------------------
    # 11. Repeated inference time measurement
    # --------------------------------------------------------
    def measure_single_sample_inference_time(
        self, title: Any, abstract: Any, repeat: int = 10, warmup: int = 2
    ) -> Dict[str, Any]:

        for _ in range(warmup):
            _ = self.extract_tags(title=title, abstract=abstract, return_embeddings=False)

        times = []

        for _ in range(repeat):
            start_time = time.perf_counter()

            _ = self.extract_tags(title=title, abstract=abstract, return_embeddings=False)

            self._sync_cuda()
            elapsed = time.perf_counter() - start_time
            times.append(elapsed)

        return {
            "repeat": repeat,
            "warmup": warmup,
            "mean_sec": float(np.mean(times)),
            "std_sec": float(np.std(times)),
            "min_sec": float(np.min(times)),
            "max_sec": float(np.max(times)),
            "all_times_sec": times,
        }


# ============================================================
# Print utility
# ============================================================


def print_tag_results(result: Dict[str, Any], show_tokens: bool = False):
    print("=" * 80)
    print("Preprocessed Input")
    print("=" * 80)
    print("Title   :", result["preprocessed"]["title"])
    print("Abstract:", result["preprocessed"]["abstract"][:500])

    print("\n" + "=" * 80)
    print("Extracted Tags")
    print("=" * 80)

    for idx, tag in enumerate(result["tags"], start=1):
        print(f"\n[{idx}] {tag['tag']}")
        print(f"    attention_score     : {tag['attention_score']:.6f}")
        print(f"    document_similarity : {tag['document_similarity']:.6f}")
        print(f"    tag_score           : {tag['tag_score']:.6f}")

        if show_tokens:
            print(f"    tokens              : {tag['tokens']}")

        if "embedding" in tag:
            print(f"    embedding shape     : {tag['embedding'].shape}")

    print("\n" + "=" * 80)
    print("Runtime")
    print("=" * 80)
    print(f"Single sample inference time: {result['runtime']['single_sample_inference_time_sec']:.4f} sec")
