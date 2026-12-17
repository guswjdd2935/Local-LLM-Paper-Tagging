from typing import Dict, Optional

import torch
import torch.nn as nn


class HierarchicalMultiHeadClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, num_labels: Dict[str, int], dropout: float = 0.1) -> None:
        super().__init__()
        self.backbone = backbone
        hidden_size = getattr(self.backbone.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(self.backbone.config, "d_model", None)
        if hidden_size is None:
            raise ValueError("Backbone config does not expose hidden_size or d_model.")

        self.dropout = nn.Dropout(dropout)
        self.major_head = nn.Linear(hidden_size, num_labels["major"])
        self.middle_head = nn.Linear(hidden_size, num_labels["middle"])
        self.minor_head = nn.Linear(hidden_size, num_labels["minor"])
        self.detail_head = nn.Linear(hidden_size, num_labels["detail"])
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def _call_backbone(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ):
        if token_type_ids is None:
            return self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        try:
            return self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
        except TypeError:
            return self.backbone(input_ids=input_ids, attention_mask=attention_mask)

    def _mean_pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def _pooled_representation(self, outputs, attention_mask: torch.Tensor) -> torch.Tensor:
        pooler_output = getattr(outputs, "pooler_output", None)
        if pooler_output is not None:
            return pooler_output

        last_hidden_state = getattr(outputs, "last_hidden_state", None)
        if last_hidden_state is None and isinstance(outputs, (tuple, list)) and outputs:
            last_hidden_state = outputs[0]
        if last_hidden_state is None:
            raise ValueError("Backbone output does not include pooler_output or last_hidden_state.")
        if last_hidden_state.size(1) > 0:
            return last_hidden_state[:, 0, :]
        return self._mean_pool(last_hidden_state, attention_mask)

    def _head_loss(self, logits: torch.Tensor, labels: Optional[torch.Tensor]) -> torch.Tensor:
        if labels is None or not torch.any(labels != -100):
            return logits.sum() * 0.0
        return self.loss_fn(logits, labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels_major: Optional[torch.Tensor] = None,
        labels_middle: Optional[torch.Tensor] = None,
        labels_minor: Optional[torch.Tensor] = None,
        labels_detail: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        outputs = self._call_backbone(input_ids, attention_mask, token_type_ids)
        representation = self.dropout(self._pooled_representation(outputs, attention_mask))
        major_logits = self.major_head(representation)
        middle_logits = self.middle_head(representation)
        minor_logits = self.minor_head(representation)
        detail_logits = self.detail_head(representation)

        losses = [
            self._head_loss(major_logits, labels_major),
            self._head_loss(middle_logits, labels_middle),
            self._head_loss(minor_logits, labels_minor),
            self._head_loss(detail_logits, labels_detail),
        ]
        total_loss = torch.stack(losses).sum()
        return {
            "loss": total_loss,
            "major_logits": major_logits,
            "middle_logits": middle_logits,
            "minor_logits": minor_logits,
            "detail_logits": detail_logits,
        }

    @property
    def heads(self) -> Dict[str, nn.Linear]:
        return {
            "major": self.major_head,
            "middle": self.middle_head,
            "minor": self.minor_head,
            "detail": self.detail_head,
        }
