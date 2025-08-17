import copy
import numpy as np
import torch
from tqdm import tqdm
from model import ModelIAS_Modified
from conll import evaluate
from typing import Any
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
import torch.nn as nn
from utils import DEVICE, PAD_TOKEN, collate_fn, init_weights

def train_loop(data, optimizer, criterion_slots, criterion_intents, model, clip=5):
    model.train()
    loss_array = []
    for sample in data:
        optimizer.zero_grad() # Zeroing the gradient
        slots, intent = model(sample['utterances'], sample['slots_len'])
        loss_intent = criterion_intents(intent, sample['intents'])
        loss_slot = criterion_slots(slots, sample['y_slots'])
        loss = loss_intent + loss_slot # In joint training we sum the losses. 
                                       # Is there another way to do that?
        loss_array.append(loss.item())
        loss.backward() # Compute the gradient, deleting the computational graph
        # clip the gradient to avoid exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)  
        optimizer.step() # Update the weights
    return loss_array

def eval_loop(data, criterion_slots, criterion_intents, model, lang):
    model.eval()
    loss_array = []
    
    ref_intents = []
    hyp_intents = []
    
    ref_slots = []
    hyp_slots = []
    #softmax = nn.Softmax(dim=1) # Use Softmax if you need the actual probability
    with torch.no_grad(): # It used to avoid the creation of computational graph
        for sample in data:
            slots, intents = model(sample['utterances'], sample['slots_len'])
            loss_intent = criterion_intents(intents, sample['intents'])
            loss_slot = criterion_slots(slots, sample['y_slots'])
            loss = loss_intent + loss_slot 
            loss_array.append(loss.item())
            # Intent inference
            # Get the highest probable class
            out_intents = [lang.id2intent[x] 
                           for x in torch.argmax(intents, dim=1).tolist()] 
            gt_intents = [lang.id2intent[x] for x in sample['intents'].tolist()]
            ref_intents.extend(gt_intents)
            hyp_intents.extend(out_intents)
            
            # Slot inference 
            output_slots = torch.argmax(slots, dim=1)
            for id_seq, seq in enumerate(output_slots):
                length = sample['slots_len'].tolist()[id_seq]
                utt_ids = sample['utterance'][id_seq][:length].tolist()
                gt_ids = sample['y_slots'][id_seq].tolist()
                gt_slots = [lang.id2slot[elem] for elem in gt_ids[:length]]
                utterance = [lang.id2word[elem] for elem in utt_ids]
                to_decode = seq[:length].tolist()
                ref_slots.append([(utterance[id_el], elem) for id_el, elem in enumerate(gt_slots)])
                tmp_seq = []
                for id_el, elem in enumerate(to_decode):
                    tmp_seq.append((utterance[id_el], lang.id2slot[elem]))
                hyp_slots.append(tmp_seq)
    try:            
        results = evaluate(ref_slots, hyp_slots)
    except Exception as ex:
        # Sometimes the model predicts a class that is not in REF
        print("Warning:", ex)
        ref_s = set([x[1] for x in ref_slots])
        hyp_s = set([x[1] for x in hyp_slots])
        print(hyp_s.difference(ref_s))
        results = {"total":{"f":0}}
        
    report_intent = classification_report(ref_intents, hyp_intents, 
                                          zero_division=False, output_dict=True)
    return results, report_intent, loss_array

def build_model(lang, config: dict[str, Any]) -> torch.nn.Module:
    vocab_len = len(lang.word2id)
    nn_type = config.get('fixed', {}).get('model_type', None)
    if nn_type == 'ModelIAS_Modified':
        model = ModelIAS_Modified(
            hid_size=config['tunable']['hid_size'],
            out_slot=len(lang.slot2id),
            out_int=len(lang.intent2id),
            emb_size=config['tunable']['emb_size'],
            vocab_len=vocab_len,
            n_layer=config['tunable'].get('n_layers', 1),
            pad_index=PAD_TOKEN,
            dropout_rate=config['tunable'].get('dropout_rate', 0.3)
        ).to(DEVICE)
    else:
        raise ValueError(f"Unknown model type: {nn_type}")
    return model

def build_optimizer(config, model) -> torch.optim.Optimizer:
    opt_type = config['fixed'].get('optimizer_type', None)
    if opt_type == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=config['tunable']['lr'])
    elif opt_type == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=config['tunable']['lr'])
    else:
        raise ValueError(f"Unknown optimizer type: {opt_type}")
    return optimizer

def evaluate_config(train_dataset, dev_dataset, lang, config) -> tuple[nn.Module, float, float]:
    """Run same config 5 times and average, each run is done with max 200 epochs with patience for early stopping.
    Returns the best model found and f1 score along with intent accuracy"""
    
    train_loader = DataLoader(train_dataset, batch_size=config['tunable']['batch_size'], collate_fn=collate_fn, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=2*config['tunable']['batch_size'], collate_fn=collate_fn)

    n_epochs = 200
    runs = 5

    slot_f1s, intent_acc = [], []
    best_model = nn.Identity()
    best_f1 = 0
    best_intent_accuracy = 0
    
    for x in tqdm(range(0, runs)):
        # Create model using the config
        model = build_model(lang, config)
        model.apply(init_weights)

        optimizer = build_optimizer(config, model)
        criterion_slots = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)
        criterion_intents = nn.CrossEntropyLoss()
        
        patience = 3
        losses_train = []
        losses_dev = []
        sampled_epochs = []
        run_best_f1 = 0
        run_best_intent_accuracy = 0
        
        for epoch in range(1, n_epochs):
            loss = train_loop(train_loader, optimizer, criterion_slots, 
                            criterion_intents, model)
            if epoch % 5 == 0:
                sampled_epochs.append(epoch)
                losses_train.append(np.asarray(loss).mean())
                results_dev, intent_res, loss_dev = eval_loop(dev_loader, criterion_slots, 
                                                            criterion_intents, model, lang)
                losses_dev.append(np.asarray(loss_dev).mean())
                f1 = results_dev['total']['f']

                if (f1+intent_res['accuracy'])/2 > (run_best_f1+run_best_intent_accuracy)/2:
                    run_best_f1 = f1
                    run_best_intent_accuracy = intent_res['accuracy']
                    patience = 3
                else:
                    patience -= 1
                if patience <= 0: # Early stopping with patience
                    break # Not nice but it keeps the code clean

        results_test, intent_test, _ = eval_loop(dev_loader, criterion_slots, 
                                                criterion_intents, model, lang)
        intent_acc.append(intent_test['accuracy'])
        slot_f1s.append(results_test['total']['f'])
        
        # Keep track of best model across runs
        if results_test['total']['f'] > best_f1:
            best_f1 = results_test['total']['f']
            best_model = model
    
    slot_f1s = np.asarray(slot_f1s)
    intent_acc = np.asarray(intent_acc)
    print('Slot F1', round(slot_f1s.mean(),3), '+-', round(slot_f1s.std(),3))
    print('Intent Acc', round(intent_acc.mean(), 3), '+-', round(intent_acc.std(), 3))

    # Return best model, average F1 score and intent accuracy
    return best_model, float(slot_f1s.mean()), float(intent_acc.mean())

def config_to_key(config: dict[str, dict[str, Any]]) -> tuple:
    """Convert config dict to a hashable tuple for caching"""
    return tuple(sorted(config['tunable'].items()))

def hill_climbing_hyperparameter_search(train_dataset, dev_dataset, lang, initial_config: dict, hyperparams: dict[str, dict[str, list]]) -> tuple[nn.Module, dict, float, float, list[dict]]:
    config_cache = {}
    current_config = initial_config
    steps = []
    i = 0
    
    def get_or_evaluate_config(config) -> tuple[nn.Module, float, float]:
        """Get F1 from cache or evaluate if not cached"""
        key = config_to_key(config)
        if key in config_cache:
            print(f"  Using cached result: F1 = {config_cache[key][0]:.3f}, Intent Acc = {config_cache[key][1]:.3f}")
            return nn.Identity(), config_cache[key][0], config_cache[key][1]
        else:
            model, f1, intent_acc = evaluate_config(train_dataset, dev_dataset, lang, config)
            config_cache[key] = (f1, intent_acc)
            print(f"  Computed F1 = {f1:.3f} (cached)")
            return model, f1, intent_acc

    # Evaluate starting point
    current_model, current_f1, current_intent_accuracy = get_or_evaluate_config(current_config)

    while True:
        log_step = {
            'step': i,
            'initial_step_config': initial_config.copy() if i == 0 else None,
            'current_config': copy.deepcopy(current_config),
            'current_f1': current_f1,
            'current_intent_accuracy': current_intent_accuracy,
            'explored_configs': []
        }
        
        print(f"\n=== Step {i} ===")
        print(f"Current config: {current_config}")
        print(f"Current F1: {current_f1:.3f}")
        
        best_neighbor_config = None
        best_neighbor_model = current_model 
        best_neighbor_f1 = current_f1  # Start with current F1 as baseline
        best_neighbor_intent_acc = current_intent_accuracy
        
        # Try changing each hyperparameter one at a time
        for param_name, param_values in hyperparams['tunable'].items():
            if param_name not in current_config['tunable']:
                continue
                
            current_value = current_config['tunable'][param_name]
            try:
                current_idx = param_values.index(current_value)
            except ValueError:
                print(f"Warning: Current value {current_value} not in search space for {param_name}")
                continue
            
            # Try adjacent values (neighbors)
            neighbors = []
            if current_idx > 0:  # Can go down
                neighbors.append(param_values[current_idx - 1])
            if current_idx < len(param_values) - 1:  # Can go up
                neighbors.append(param_values[current_idx + 1])
            
            for neighbor_value in neighbors:
                # Create neighbor configuration
                neighbor_config = copy.deepcopy(current_config)
                neighbor_config['tunable'][param_name] = neighbor_value
                
                print(f"\nTrying {param_name}: {current_value} -> {neighbor_value}")
                model, neighbor_f1, neighbor_intent_accuracy = get_or_evaluate_config(neighbor_config)
                
                log_step['explored_configs'].append({
                    'config': neighbor_config,
                    'f1': neighbor_f1,
                    'intent_accuracy': neighbor_intent_accuracy
                })

                # Keep track of best neighbor
                if (neighbor_f1+neighbor_intent_accuracy)/2 > (best_neighbor_f1+best_neighbor_intent_acc)/2:
                    best_neighbor_f1 = neighbor_f1
                    best_neighbor_intent_acc = neighbor_intent_accuracy
                    best_neighbor_config = neighbor_config.copy()
                    best_neighbor_model = model

        # Check if we found relatively significant improvement
        if best_neighbor_config and (best_neighbor_f1+best_neighbor_intent_acc)/2 > (current_f1+current_intent_accuracy)/2 + 0.01 and i < 5:
            print(f"Found better value from F1: {current_f1:.3f} to {best_neighbor_f1:.3f} and from Intent Accuracy: {current_intent_accuracy:.3f} to {best_neighbor_intent_acc:.3f}")
            print(f"Moving from config: {current_config}")
            log_step['final_step_config'] = best_neighbor_config.copy()
            log_step['final_step_f1'] = best_neighbor_f1
            current_config = best_neighbor_config
            current_f1 = best_neighbor_f1
            current_intent_accuracy = best_neighbor_intent_acc
            current_model = best_neighbor_model
        else:
            print(f"\nNo improvement found or maximum iterations reached. Stopping hill climbing.")
            log_step['final_step_config'] = copy.deepcopy(current_config)
            log_step['final_step_f1'] = current_f1
            steps.append(log_step)
            break
            
        steps.append(log_step)
        i += 1

    print(f"\n=== Final Results ===")
    print(f"Total configurations evaluated: {len(config_cache)}")
    print(f"Best configuration: {current_config}")
    print(f"Best F1: {current_f1:.3f}")

    return current_model, current_config, current_f1, current_intent_accuracy, steps