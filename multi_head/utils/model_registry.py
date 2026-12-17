from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    display_name: str
    hf_model_name: str
    fallback_hf_model_name: Optional[str]
    parameter_billion_hint: float
    output_dir_name: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


MODEL_REGISTRY: Dict[str, ModelConfig] = {
    "1": ModelConfig(
        model_id="1",
        display_name="all-MiniLM-L6-v2",
        hf_model_name="sentence-transformers/all-MiniLM-L6-v2",
        fallback_hf_model_name="nreimers/MiniLM-L6-H384-uncased",
        parameter_billion_hint=0.022,
        output_dir_name="model_1_all_minilm_l6_v2",
    ),
    "2": ModelConfig(
        model_id="2",
        display_name="bge-small-en-v1.5",
        hf_model_name="BAAI/bge-small-en-v1.5",
        fallback_hf_model_name=None,
        parameter_billion_hint=0.033,
        output_dir_name="model_2_bge_small_en_v15",
    ),
    "3": ModelConfig(
        model_id="3",
        display_name="all-mpnet-base-v2",
        hf_model_name="sentence-transformers/all-mpnet-base-v2",
        fallback_hf_model_name="microsoft/mpnet-base",
        parameter_billion_hint=0.109,
        output_dir_name="model_3_all_mpnet_base_v2",
    ),
    "4": ModelConfig(
        model_id="4",
        display_name="bge-base-en-v1.5",
        hf_model_name="BAAI/bge-base-en-v1.5",
        fallback_hf_model_name=None,
        parameter_billion_hint=0.109,
        output_dir_name="model_4_bge_base_en_v15",
    ),
    "5": ModelConfig(
        model_id="5",
        display_name="specter2_base",
        hf_model_name="allenai/specter2_base",
        fallback_hf_model_name="allenai/specter2",
        parameter_billion_hint=0.110,
        output_dir_name="model_5_specter2_base",
    ),
    "6": ModelConfig(
        model_id="6",
        display_name="bge-large-en-v1.5",
        hf_model_name="BAAI/bge-large-en-v1.5",
        fallback_hf_model_name=None,
        parameter_billion_hint=0.335,
        output_dir_name="model_6_bge_large_en_v15",
    ),
    "7": ModelConfig(
        model_id="7",
        display_name="scibert_scivocab_cased",
        hf_model_name="allenai/scibert_scivocab_cased",
        fallback_hf_model_name=None,
        parameter_billion_hint=0.110,
        output_dir_name="model_7_scibert_scivocab_cased",
    ),
    "8": ModelConfig(
        model_id="8",
        display_name="scibert_scivocab_uncased",
        hf_model_name="allenai/scibert_scivocab_uncased",
        fallback_hf_model_name=None,
        parameter_billion_hint=0.110,
        output_dir_name="model_8_scibert_scivocab_uncased",
    ),
}


def get_model_config(model_id: str) -> ModelConfig:
    normalized = str(model_id).strip().lower()
    if normalized not in MODEL_REGISTRY:
        valid = ", ".join(list(MODEL_REGISTRY.keys()) + ["all"])
        raise ValueError(f"Unknown model_id '{model_id}'. Valid choices: {valid}")
    return MODEL_REGISTRY[normalized]


def get_model_configs(model_id: str) -> List[ModelConfig]:
    normalized = str(model_id).strip().lower()
    if normalized == "all":
        return [MODEL_REGISTRY[str(i)] for i in range(1, 9)]
    return [get_model_config(normalized)]
