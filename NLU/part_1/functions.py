import copy
import numpy as np
import torch
from tqdm import tqdm
from conll import evaluate
from typing import Any, Dict, List, Tuple
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import torch.nn as nn

from utils import PAD_TOKEN, Lang, build_model_factory, optimizer_factory, collate_fn, config_to_key, init_weights


def train_loop(
        data: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion_slots: nn.Module,
        criterion_intents: nn.Module,
        model: nn.Module,
        clip: float = 5
        ) -> List[float]:
    """
    Train the model for one epoch over the data provided.
    Returns the array of losses computed for each batch.
    Args:
        data: DataLoader providing the training data in batches
        optimizer: Optimizer to use for updating the model parameters
        criterion_slots: Loss function for slot filling
        criterion_intents: Loss function for intent detection
        model: The model to train
        clip: Gradient clipping value to prevent exploding gradients
    Returns:
        List of loss values for each batch"""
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


def eval_loop(
        data: DataLoader,
        criterion_slots: nn.Module,
        criterion_intents: nn.Module,
        model: nn.Module,
        lang: Lang
        ) -> Tuple[Dict, Dict, List[float]]:
    """
    Evaluate the model on the provided data.
    Returns the evaluation results for slots and intents along with the loss array.
    Args:
        data: DataLoader providing the evaluation data in batches
        criterion_slots: Loss function for slot filling
        criterion_intents: Loss function for intent detection
        model: The model to evaluate
        lang: Language object containing mappings for decoding
    Returns:
        Tuple containing:
            - results: Dictionary with slot filling evaluation results
            - report_intent: Dictionary with intent classification report
            - loss_array: List of loss values for each batch
    """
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

def evaluate_config(
        train_dataset: Dataset,
        dev_dataset: Dataset,
        lang: Lang,
        config: dict[str, dict[str, Any]]
        ) -> tuple[nn.Module, float, float]:
    """
    Run same config 5 times and average, each run is done with max 200 epochs with
    patience for early stopping.
    Returns the best model found and f1 score along with intent accuracy
    Evaluate a given hyperparameter configuration by training and validating the model.
    Returns the best model, average slot F1 score, and average intent accuracy across multiple runs
    Args:
        train_dataset: Dataset for training
        dev_dataset: Dataset for validation
        lang: Language object containing mappings for decoding
        config: Hyperparameter configuration dictionary
    Returns:
        Tuple containing:
            - best_model: The best performing model across runs
            - average_slot_f1: Average slot F1 score across runs
            - average_intent_accuracy: Average intent accuracy across runs
    """
    train_loader = DataLoader(train_dataset, batch_size=config['tunable']['batch_size'], collate_fn=collate_fn, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=2*config['tunable']['batch_size'], collate_fn=collate_fn)

    n_epochs = 200
    runs = 5

    slot_f1s, intent_acc = [], []
    best_model = nn.Identity()
    best_f1 = 0
    
    for x in tqdm(range(0, runs)):
        # Create model using the config
        model = build_model_factory(lang, config)
        model.apply(init_weights)

        optimizer = optimizer_factory(config, model)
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


def hill_climbing_hyperparameter_search(
        train_dataset: Dataset,
        dev_dataset: Dataset,
        lang: Lang,
        initial_config: Dict,
        hyperparams: Dict[str, Dict[str, List]]
        ) -> Tuple[nn.Module, Dict, float, float, List[Dict]]:
    """
    Perform steepest hill climbing hyperparameter search. Given an initial configuration, iteratively 
    explore neighboring configurations by changing one hyperparameter at a time.
    If a neighboring configuration yields a significantly better score((f1+intent accuracy)/2), move to 
    that configuration and repeat the process until no further improvements can be found or a maximum 
    number of iterations is reached.
    Returns the best model, configuration, F1 score, intent accuracy, and search steps.
    Args:
        train_dataset: Dataset for training
        dev_dataset: Dataset for validation
        lang: Language object containing mappings for decoding
        initial_config: Initial hyperparameter configuration dictionary
        hyperparams: Hyperparameter search space dictionary
    Returns:
        Tuple containing:
            - best_model: The best performing model found
            - best_config: The best hyperparameter configuration found
            - best_f1: Best slot F1 score achieved
            - best_intent_accuracy: Best intent accuracy achieved
            - steps: List of dictionaries logging each search step
    """
    config_cache = {}
    current_config = initial_config
    steps = []
    i = 0
    
    def get_or_evaluate_config(
            config: Dict[str, Dict[str, Any]]
            ) -> Tuple[nn.Module, float, float]:
        """Get F1 and intent accuracy from cache or evaluate if not cached
        Args:
            config: Hyperparameter configuration dictionary
        Returns:
            Tuple containing:
                - model: The model evaluated or retrieved from cache
                - f1: Slot F1 score
                - intent_acc: Intent accuracy
        """
        key = config_to_key(config)
        if key in config_cache:
            print(f"  Using cached result: F1 = {config_cache[key][0]:.3f}, Intent Acc = {config_cache[key][1]:.3f}")
            return nn.Identity(), config_cache[key][0], config_cache[key][1]
        else:
            model, f1, intent_acc = evaluate_config(train_dataset, dev_dataset, lang, config)
            config_cache[key] = (f1, intent_acc)
            print(f"  Computed F1 = {f1:.3f}, Intent Acc = {intent_acc:.3f} (cached)")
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