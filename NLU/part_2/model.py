from typing import Tuple
import torch
import torch.nn as nn
from transformers import BertModel

class JointBERT(nn.Module):
    """
    Transformer-based encoder-decoder model for joint intent classification and slot filling.
    """
    def __init__(
            self,
            model_name: str,
            num_intents: int,
            num_slots: int,
            dropout: float = 0.1
            ) -> None:
        """
        Joint BERT model for intent classification and slot filling.
        Args:
            model_name (str): Pretrained BERT model name.
            num_intents (int): Number of intent classes.
            num_slots (int): Number of slot labels.
            dropout (float): Dropout rate.
        """
        super().__init__()
        self.bert: BertModel = BertModel.from_pretrained(model_name)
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
        """
        Forward pass of the JointBERT model.
        given input, first computes BERT outputs, then classifies intent and slots.
        Args:
            input_ids (torch.Tensor): Input token IDs.
            attention_mask (torch.Tensor): Attention mask.
            token_type_ids (torch.Tensor): Token type IDs.
            intent_labels (torch.Tensor | None): Intent labels for computing loss.
            slot_labels (torch.Tensor | None): Slot labels for computing loss.
        Returns:
            Tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
                - loss (torch.Tensor | None): Combined loss if labels are provided, else None.
                - intent_logits (torch.Tensor): Logits for intent classification.
                - slot_logits (torch.Tensor): Logits for slot filling."""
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