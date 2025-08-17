# since the file was empty with no hint on what to add in here, while the functions.py comment seemed in contrast with what I tought of adding into this file, given its name, I will use it as the main catalyst of the functions that will be called by main.py
import copy
from functools import partial
import math
from typing import Any
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import sys
import os
from utils import NonMonotonicAvSGD, build_model, build_optimizer, collate_fn, init_weights


def train_loop(data, optimizer, criterion, model, clip=5):
    model.train()
    loss_array = []
    number_of_tokens = []
    
    for sample in data:
        optimizer.zero_grad() # Zeroing the gradient
        output = model(sample['source'])
        loss = criterion(output, sample['target'])
        loss_array.append(loss.item() * sample["number_tokens"])
        number_of_tokens.append(sample["number_tokens"])
        loss.backward() # Compute the gradient, deleting the computational graph
        # clip the gradient to avoid exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)  
        optimizer.step() # Update the weights
        
    return sum(loss_array)/sum(number_of_tokens)

def eval_loop(data, eval_criterion, model):
    model.eval()
    loss_to_return = []
    loss_array = []
    number_of_tokens = []
    # softmax = nn.Softmax(dim=1) # Use Softmax if you need the actual probability
    with torch.no_grad(): # It used to avoid the creation of computational graph
        for sample in data:
            output = model(sample['source'])
            loss = eval_criterion(output, sample['target'])
            loss_array.append(loss.item())
            number_of_tokens.append(sample["number_tokens"])
            
    ppl = math.exp(sum(loss_array) / sum(number_of_tokens))
    loss_to_return = sum(loss_array) / sum(number_of_tokens)
    return ppl, loss_to_return

def evaluate_config(lang, train_dataset, dev_dataset, criterion_train, criterion_eval, config) -> tuple[torch.nn.Module, float]:
    clip = 5 # Clip the gradient
    model = build_model(lang, config)
    model.apply(init_weights)
    optimizer = build_optimizer(config, model)
    train_loader = DataLoader(train_dataset, batch_size=config['tunable']['batch_size'], collate_fn=partial(collate_fn, pad_token=lang.word2id["<pad>"]),  shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=2*config['tunable']['batch_size'], collate_fn=partial(collate_fn, pad_token=lang.word2id["<pad>"]))
    losses_train = []
    losses_dev = []
    sampled_epochs = []
    n_epochs = 100
    patience = 3
    best_ppl = float('inf')
    best_model = copy.deepcopy(model).to('cpu') # init best model
    pbar = tqdm(range(1,n_epochs))
    for epoch in pbar:
        if hasattr(model, 'reset_variational_mask'):
            model.reset_variational_mask()
        loss = train_loop(train_loader, optimizer, criterion_train, model, clip)    
        if epoch % 1 == 0:
            sampled_epochs.append(epoch)
            losses_train.append(np.asarray(loss).mean())
            ppl_dev, loss_dev = eval_loop(dev_loader, criterion_eval, model)
            losses_dev.append(np.asarray(loss_dev).mean())

            # NT-ASGD logic
            if isinstance(optimizer, NonMonotonicAvSGD):
                triggered = optimizer.check_trigger_averaging(loss_dev)
                original_params = None
                if optimizer.averaging_triggered:
                    # Save original parameters
                    original_params = [p.data.clone() for p in model.parameters()]

                # Test with averaged parameters
                optimizer.swap_to_averaged_params(model)
                ppl_dev_avg, _ = eval_loop(dev_loader, criterion_eval, model)

                # Use averaged result if better, otherwise restore original
                if ppl_dev_avg < ppl_dev:
                    ppl_dev = ppl_dev_avg
                else:
                    if original_params is not None:
                        for param, orig_param in zip(model.parameters(), original_params):
                            param.data.copy_(orig_param)

            pbar.set_description("PPL: %f" % ppl_dev)
            if  ppl_dev < best_ppl: # the lower, the better
                best_ppl = ppl_dev
                best_model = copy.deepcopy(model).to('cpu')
                patience = 3
            else:
                patience -= 1
                
            if patience <= 0: # Early stopping with patience
                break # Not nice but it keeps the code clean
    print(f"Best PPL: {best_ppl:.2f}")
    return best_model, best_ppl

def config_to_key(config: dict[str, dict[str, Any]]) -> tuple:
    """Convert config dict to a hashable tuple for caching"""
    return tuple(sorted(config['tunable'].items()))

def hill_climbing_hyperparameter_search(
        lang,
        train_dataset,
        dev_dataset,
        criterion_train,
        criterion_eval,
        initial_config: dict,
        hyperparams: dict[str, dict[str, list]]
        ) -> tuple[torch.nn.Module, dict, float, list[dict]]:
    config_cache = {}
    current_config = initial_config
    steps = []
    i=0
    log_matrix = {
        'step': 0,
        'initial_step_config': initial_config.copy(),
        'explored_configs': []
    }
    steps.append(log_matrix)

    def get_or_evaluate_config(config) -> tuple[torch.nn.Module, float]:
        """Get PPL from cache or evaluate if not cached"""
        key = config_to_key(config)
        if key in config_cache:
            print(f"  Using cached result: PPL = {config_cache[key]:.2f}")
            return torch.nn.Identity(), config_cache[key]
        else:
            model, ppl = evaluate_config(lang, train_dataset, dev_dataset, criterion_train, criterion_eval, config)
            config_cache[key] = ppl
            print(f"  Computed PPL = {ppl:.2f} (cached)")
            return model, ppl
    
    # Evaluate starting point
    current_model, current_ppl = get_or_evaluate_config(current_config)

    while True:
        log_step = log_matrix.copy()
        log_step['step'] = i
        log_step['current_config'] = copy.deepcopy(current_config)
        log_step['current_ppl'] = current_ppl
        print(f"Current config: {current_config}")
        print(f"Current PPL: {current_ppl:.2f}")
        
        best_neighbor_config = None
        best_neighbor_model = current_model # Assignment for pylance compliance
        best_neighbor_ppl = current_ppl  # Start with current PPL as baseline
        
        # Try changing each hyperparameter one at a time
        for param_name, param_values in hyperparams['tunable'].items():
            current_value = current_config['tunable'][param_name]
            current_idx = param_values.index(current_value)
            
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
                model, neighbor_ppl = get_or_evaluate_config(neighbor_config)
                log_step['explored_configs'].append({
                    'config': neighbor_config,
                    'ppl': neighbor_ppl
                })

                # Keep track of best neighbor
                if neighbor_ppl < best_neighbor_ppl:
                    best_neighbor_ppl = neighbor_ppl
                    best_neighbor_config = neighbor_config.copy()
                    best_neighbor_model = model

        # Check if we found relatively significant improvement
        if best_neighbor_config and best_neighbor_ppl < (current_ppl-2) and i < 5:
            print(f"Found better value from {current_ppl} to {best_neighbor_ppl}")
            print(f"Leaving config: {current_config}")
            log_step['final_step_config'] = best_neighbor_config.copy()
            log_step['final_step_ppl'] = best_neighbor_ppl
            current_config = best_neighbor_config
            current_ppl = best_neighbor_ppl
            current_model = best_neighbor_model
        else:
            print(f"\nNo improvement found or maximum iterations reached. Stopping hill climbing.")
            log_step['final_step_config'] = copy.deepcopy(current_config)
            log_step['final_step_ppl'] = current_ppl
            steps.append(log_step)
            break
        steps.append(log_step)  # Log the step
        i += 1

    print(f"\n=== Final Results ===")
    print(f"Total configurations evaluated: {len(config_cache)}")
    print(f"Best configuration: {current_config}")
    print(f"Best PPL: {current_ppl:.2f}")

    return current_model, current_config, current_ppl, steps