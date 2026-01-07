from typing import Dict

import torch
from torch.utils.data import DataLoader
import torch.nn as nn

from model import JointBERT
from utils import compute_slot_f1
from conll import evaluate as conll_evaluate


def evaluate(model: JointBERT, loader: DataLoader, id2slot, id2intent, device: str = 'cuda:0') -> Dict[str, float]:
    model.eval()
    n, correct_intent = 0, 0
    all_ref, all_hyp = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            intent_labels = batch["intent_label"].to(device)
            slot_labels = batch["slot_labels"].to(device)
            word_ids = batch["word_ids"].to(device)

            loss, intent_logits, slot_logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                intent_labels=intent_labels,
                slot_labels=slot_labels,
            )

            # Intent accuracy
            pred_intent = intent_logits.argmax(dim=-1)
            correct_intent += (pred_intent == intent_labels).sum().item()
            n += input_ids.size(0)

            # Slot F1
            ref_sents, hyp_sents = compute_slot_f1(id2slot, slot_logits, slot_labels, word_ids)
            all_ref.extend([[(*t,) for t in sent] for sent in ref_sents])  # keep structure
            all_hyp.extend([[(*t,) for t in sent] for sent in hyp_sents])

    # CoNLL F1
    conll_res = conll_evaluate(all_ref, all_hyp)
    slot_f1 = float(conll_res["total"]["f"]) if "total" in conll_res else 0.0
    intent_acc = correct_intent / max(1, n)
    return {"intent_acc": intent_acc, "slot_f1": slot_f1}

def eval_loop(model: JointBERT, train_loader: DataLoader, dev_loader: DataLoader, optimizer, scheduler, id2slot, id2intent, device, EPOCHS):
    best_dev_slot_f1 = -1.0
    best_dev_intent_acc = -1.0
    best_dev_score = -1.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_type_ids=batch["token_type_ids"].to(device),
                intent_labels=batch["intent_label"].to(device),
                slot_labels=batch["slot_labels"].to(device),
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

        # Eval
        dev_metrics = evaluate(model, dev_loader, id2slot, id2intent)
        print(f"Epoch {epoch:02d} | train_loss={running_loss/len(train_loader):.4f} | "
            f"dev_intent_acc={dev_metrics['intent_acc']*100:.2f}% | dev_slot_f1={dev_metrics['slot_f1']*100:.2f}%")
        
        current_score = (dev_metrics['slot_f1'] + dev_metrics['intent_acc']) / 2
        # Track the best model by slot F1 (primary metric for slot filling)
        if current_score > best_dev_score:
            best_dev_score = current_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  -> New best model saved with combined score: {best_dev_score:.4f}")

    # Load best and test
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model

def train_loop(
    model, train_loader, dev_loader, optimizer, scheduler, device, EPOCHS, id2slot, id2intent, train_log=[]
):
    best_dev_score = -1.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_type_ids=batch["token_type_ids"].to(device),
                intent_labels=batch["intent_label"].to(device),
                slot_labels=batch["slot_labels"].to(device),
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

        # Eval
        dev_metrics = evaluate(model, dev_loader, id2slot, id2intent)
        print(f"Epoch {epoch:02d} | train_loss={running_loss/len(train_loader):.4f} | "
              f"dev_intent_acc={dev_metrics['intent_acc']*100:.2f}% | dev_slot_f1={dev_metrics['slot_f1']*100:.2f}%")
        
        current_score = (dev_metrics['slot_f1'] + dev_metrics['intent_acc']) / 2
        train_log.append({
            "epoch": epoch,
            "train_loss": running_loss / len(train_loader),
            "dev_intent_acc": dev_metrics['intent_acc'],
            "dev_slot_f1": dev_metrics['slot_f1'],
            "combined_score": current_score
        })
        if current_score > best_dev_score:
            best_dev_score = current_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  -> New best model saved with combined score: {best_dev_score:.4f}")

    return best_state, train_log