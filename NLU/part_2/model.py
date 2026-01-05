from typing import Tuple
import torch
import torch.nn as nn
from transformers import BertModel

class JointBERT(nn.Module):
    def __init__(self, model_name: str, num_intents: int, num_slots: int, dropout: float = 0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.intent_classifier = nn.Linear(hidden_size, num_intents)
        self.slot_classifier = nn.Linear(hidden_size, num_slots)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        intent_labels: torch.Tensor | None = None,
        slot_labels: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        seq = out.last_hidden_state  # (B, L, H)
        cls = seq[:, 0, :]           # (B, H) — h1 ([CLS])

        cls = self.dropout(cls)
        seq = self.dropout(seq)

        intent_logits = self.intent_classifier(cls)      # (B, N_intents)
        slot_logits = self.slot_classifier(seq)          # (B, L, N_slots)

        loss = None
        if intent_labels is not None and slot_labels is not None:
            loss_intent = nn.CrossEntropyLoss()(intent_logits, intent_labels)
            loss_slot = nn.CrossEntropyLoss(ignore_index=-100)(
                slot_logits.view(-1, slot_logits.size(-1)),
                slot_labels.view(-1),
            )
            loss = loss_intent + loss_slot
        return loss, intent_logits, slot_logits