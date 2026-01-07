# Add functions or classes used for data loading and preprocessing

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Union

from torch.utils.data import Dataset
from transformers import BertTokenizerFast
import torch


def load_atis_json(fp: Path) -> List[Dict[str, str]]:
    """
    Load ATIS data from a JSON file.
    Args:
        fp (Path): Path to the JSON file.
    Returns:
        List[Dict[str, str]]: List of examples with 'utterance', 'slots', and 'intent'.
    """
    with open(fp, "r", encoding="utf-8") as f:
        return json.load(f)


def build_label_maps(train_data: List[Dict[str, str]], test_data: List[Dict[str, str]]):
    """
    Build label maps for intents and slots from training and test data.
    Args:
        train_data (List[Dict[str, str]]): Training dataset.
        test_data (List[Dict[str, str]]): Test dataset.
    Returns:
        Tuple[Dict[str, int], Dict[int, str], Dict[str, int], Dict[int, str]]:
            - intent2id: Mapping from intent labels to IDs.
            - id2intent: Mapping from IDs to intent labels.
            - slot2id: Mapping from slot labels to IDs.
            - id2slot: Mapping from IDs to slot labels.
    """
    intents = set()
    slots = set()
    for split in (train_data, test_data):
        for ex in split:
            intents.add(ex["intent"]) 
            # alignment assumption: space-tokenized utterance aligns to slots
            for tag in ex["slots"].split():
                slots.add(tag)
    # Stable ordering
    intent_list = sorted(list(intents))
    slot_list = sorted(list(slots))

    intent2id = {lbl: i for i, lbl in enumerate(intent_list)}
    id2intent = {i: lbl for lbl, i in intent2id.items()}

    slot2id = {lbl: i for i, lbl in enumerate(slot_list)}
    id2slot = {i: lbl for lbl, i in slot2id.items()}

    return intent2id, id2intent, slot2id, id2slot

class AtisJointDataset(Dataset):
    """
    Tokenizes with WordPiece and builds slot labels aligned to the first sub-token per word.
    Non-first sub-tokens and special tokens get label -100 (ignored in CE loss).
    """
    def __init__(
        self,
        data: List[Dict[str, str]],
        tokenizer: BertTokenizerFast,
        max_len: int,
        slot2id: Dict[str, int],
        intent2id: Dict[str, int],
    ) -> None:
        """
        ATIS dataset for joint intent classification and slot filling.
        Args:
            data (List[Dict[str, str]]): List of examples.
            tokenizer (BertTokenizerFast): Pretrained BERT tokenizer.
            max_len (int): Maximum sequence length.
            slot2id (Dict[str, int]): Mapping from slot labels to IDs.
            intent2id (Dict[str, int]): Mapping from intent labels to IDs.
        """
        self.data = data
        self.tok = tokenizer
        self.max_len = max_len
        self.slot2id = slot2id
        self.intent2id = intent2id

    def __len__(self) -> int:
        """
        Returns the number of examples in the dataset.
        Returns:
            int: Number of examples.
        """
        return len(self.data)

    def __getitem__(
            self,
            idx: int
            ) -> Dict[str, torch.Tensor]:
        """
        Get a single example from the dataset.
        Args:
            idx (int): Index of the example.
        Returns:
            Dict[str, torch.Tensor]: Tokenized inputs and labels.
        """
        ex = self.data[idx]
        words = ex["utterance"].split()
        slot_tags = ex["slots"].split()
        assert len(words) == len(slot_tags), f"Token/slot length mismatch: {len(words)} vs {len(slot_tags)}\n{ex}"

        enc = self.tok(
            words,
            is_split_into_words=True,
            return_attention_mask=True,
            return_token_type_ids=True,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
        )

        # word_ids per position to locate first sub-token of each word
        word_ids = enc.word_ids()  # List[Optional[int]] length == max_len (after padding/truncation)

        # Build slot label ids aligned to tokens
        slot_label_ids = []
        prev_wid = None
        for wid in word_ids:
            if wid is None:
                slot_label_ids.append(-100)  # special/padding
            elif wid != prev_wid:
                slot_label_ids.append(self.slot2id[slot_tags[wid]])  # first sub-token of this word
            else:
                slot_label_ids.append(-100)  # subsequent sub-token of the same word
            prev_wid = wid

        # Replace None in word_ids with -1 for tensor conversion
        word_ids_tensor = [(-1 if wid is None else wid) for wid in word_ids]

        item = {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "token_type_ids": torch.tensor(enc.get("token_type_ids", [0] * self.max_len), dtype=torch.long),
            "slot_labels": torch.tensor(slot_label_ids, dtype=torch.long),
            "intent_label": torch.tensor(self.intent2id[ex["intent"]], dtype=torch.long),
            # Keep word_ids to reconstruct word-level predictions for F1
            "word_ids": torch.tensor(word_ids_tensor, dtype=torch.long),
        }
        return item
    
def compute_slot_f1(
    id2slot: Dict[int, str],
    slot_logits: torch.Tensor,
    slot_labels: torch.Tensor,
    word_ids: torch.Tensor,
) -> Tuple[List[List[Tuple[str, str]]], List[List[Tuple[str, str]]]]:
    """
    Compute slot F1 by reconstructing word-level predictions from token-level logits.
    Build ref/hyp sequences for CoNLL F1: only first sub-token per word.
    Returns (ref_sents, hyp_sents) where each is a list of sentences, each sentence is a list of
    (token_placeholder, tag) tuples.
    Args:
        id2slot (Dict[int, str]): Mapping from slot IDs to slot labels.
        slot_logits (torch.Tensor): Slot logits from the model (B, L, N_slots).
        slot_labels (torch.Tensor): True slot labels (B, L).
        word_ids (torch.Tensor): Word IDs per token position (B, L).
    Returns:
        Tuple[List[List[Tuple[str, str]]], List[List[Tuple[str, str]]]:
            - ref_sents: List of reference sentences with (word, slot) tuples.
            - hyp_sents: List of hypothesis sentences with (word, slot) tuples.
    """
    with torch.no_grad():
        pred_ids = slot_logits.argmax(dim=-1)  # (B, L)

    ref_sents: List[List[Tuple[str, str]]] = []  # type: ignore[valid-type]
    hyp_sents: List[List[Tuple[str, str]]] = []  # type: ignore[valid-type]

    B, L = pred_ids.size()
    for b in range(B):
        ref_sent: List[Tuple[str, str]] = []
        hyp_sent: List[Tuple[str, str]] = []
        prev_wid = -2
        for j in range(L):
            wid = int(word_ids[b, j].item())
            if wid < 0:
                continue  # special/pad
            if wid == prev_wid:
                continue  # not first sub-token
            prev_wid = wid

            gold_id = int(slot_labels[b, j].item())
            if gold_id == -100:
                continue
            pred_id = int(pred_ids[b, j].item())

            ref_sent.append(("X", id2slot[gold_id]))
            hyp_sent.append(("X", id2slot[pred_id]))
        if ref_sent:  # skip empty (fully truncated) sentences
            ref_sents.append(ref_sent)
            hyp_sents.append(hyp_sent)
    return ref_sents, hyp_sents

def dump_log_entry(
        log_entry: Dict,
        path: str = './logs',
        log_file: Union[str, None] = None
        ) -> None:
    """
    Append a single log entry to JSONL file
    Args:
        log_entry: Dictionary to log
        log_file: Optional filename (if None, generates timestamp-based name)
    """
    # Create base logs directory
    os.makedirs(path, exist_ok=True)

    # Generate filename if not provided
    if log_file is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = f"log-{timestamp}.jsonl"
    
    # Ensure .jsonl extension
    if not log_file.endswith('.jsonl'):
        log_file += '.jsonl'
    
    # Create full file path
    file_path = os.path.join(path, log_file)

    # Write log entry
    with open(file_path, 'a') as f:
        f.write(json.dumps(log_entry) + '\n')