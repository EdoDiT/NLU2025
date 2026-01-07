from datetime import datetime
from functools import partial
import os
import torch
import numpy as np
import random
from torch.utils.data import DataLoader

from model import LM_LSTM
from utils import DEVICE, Lang, PennTreeBank, dump_log_entry, get_vocab, read_file
from functions import *

# Set seeds for reproducibility
torch.manual_seed(13)
np.random.seed(13)
random.seed(13)
if torch.cuda.is_available():
    torch.cuda.manual_seed(13)

INFERENCE_ONLY = False  # Set to True to only run inference on pre-trained models

if __name__ == "__main__":
    # Set up logs and environment
    script_dir = os.path.dirname(__file__)
    model_dir = os.path.join(script_dir, 'bin')
    log_dir = os.path.join(script_dir, 'logs')
    now = datetime.now()
    log_name = f"log-{now.year:04d}-{now.month:02d}-{now.day:02d}.jsonl"
    # Set up data
    train_raw = read_file(os.path.join(script_dir, "dataset/PennTreeBank/ptb.train.txt"))
    dev_raw = read_file(os.path.join(script_dir, "dataset/PennTreeBank/ptb.valid.txt"))
    test_raw = read_file(os.path.join(script_dir, "dataset/PennTreeBank/ptb.test.txt"))
    vocab = get_vocab(train_raw, ["<pad>", "<eos>"])
    lang = Lang(train_raw, ["<pad>", "<eos>"])
    vocab_len = len(lang.word2id)
    train_dataset = PennTreeBank(train_raw, lang)
    dev_dataset = PennTreeBank(dev_raw, lang)
    test_dataset = PennTreeBank(test_raw, lang)
    # Set up criteria and data loaders
    test_loader = DataLoader(
        test_dataset,
        batch_size=128, 
        collate_fn=partial(collate_fn, pad_token=lang.word2id["<pad>"])
    )
    criterion_train = torch.nn.CrossEntropyLoss(ignore_index=lang.word2id["<pad>"])
    criterion_eval = torch.nn.CrossEntropyLoss(ignore_index=lang.word2id["<pad>"], reduction='sum')
    if not INFERENCE_ONLY:
        # --------------------------------------------------------------
        # Baseline: Vanilla LSTM(best one from part 1)
        # --------------------------------------------------------------
        initial_config = {
            "fixed": {
                "model_type": "LSTM",
                "optimizer_type": "SGD"
            },
            "tunable": {
                "lr": 2.0,
                "hid_size": 400,
                "emb_size": 400,
                "batch_size": 32,
                "emb_dropout": 0.0,
                "out_dropout": 0.0,
                "n_layers": 1
            }
        }
        path = os.path.join(model_dir, 'vanilla_lstm_final_model.pt')
        vanilla_lstm_model = LM_LSTM(
            initial_config['tunable']['emb_size'],
            initial_config['tunable']['hid_size'],
            vocab_len, pad_index=lang.word2id["<pad>"]
        ).to(DEVICE)
        vanilla_lstm_model.load_state_dict(torch.load(path))
        vanilla_lstm_model.to(DEVICE)
        dev_loader = DataLoader(
            dev_dataset, batch_size=128,
            collate_fn=partial(collate_fn,pad_token=lang.word2id["<pad>"])
        )
        vanilla_lstm_dev_ppl, _ = eval_loop(dev_loader, criterion_eval, vanilla_lstm_model)
        vanilla_lstm_test_ppl, _ = eval_loop(test_loader, criterion_eval, vanilla_lstm_model)
        print('Vanilla LSTM Dev ppl: ', vanilla_lstm_dev_ppl)
        print('Vanilla LSTM Test ppl: ', vanilla_lstm_test_ppl)
        print(f"Baseline Configuration: {initial_config}")
        # If previous best config has different embedding and hidden size
        # try both configurations at the two different sizes and pick the best
        if initial_config['tunable']['emb_size'] != initial_config['tunable']['hid_size']:
            config1 = initial_config.copy()
            config1['tunable']['hid_size'] = config1['tunable']['emb_size']
            model1, ppl1 = evaluate_config(
                lang=lang,
                train_dataset=train_dataset,
                dev_dataset=dev_dataset,
                criterion_train=criterion_train,
                criterion_eval=criterion_eval,
                config=config1
                )
            config2 = config1.copy()
            config2['tunable']['emb_size'] = config2['tunable']['hid_size']
            model2, ppl2 = evaluate_config(
                lang=lang,
                train_dataset=train_dataset,
                dev_dataset=dev_dataset,
                criterion_train=criterion_train,
                criterion_eval=criterion_eval,
                config=config2
            )
            if ppl1 < ppl2:
                advanced_lstm_config = config1
                print(f"Adapted Dev PPL baseline to allow weight tying: {ppl1}")
                model1.to(DEVICE)
                test_ppl1, _ = eval_loop(test_loader, criterion_eval, model1)
                print(f"Adapted Test PPL baseline to allow weight tying: {test_ppl1}")
            else:
                advanced_lstm_config = config2
                print(f"Adapted Dev PPL baseline to allow weight tying: {ppl2}")
                model2.to(DEVICE)
                test_ppl2, _ = eval_loop(test_loader, criterion_eval, model2)
                print(f"Adapted Test PPL baseline to allow weight tying: {test_ppl2}")
        else:
            advanced_lstm_config = initial_config.copy()
        # Hyperparameter searches
        # --------------------------------------------------------------
        # Weight Tying
        # --------------------------------------------------------------
        advanced_lstm_config['tunable']['weight_tying'] = True
        weight_tying_model, weight_tying_dev_ppl = evaluate_config(
            lang=lang,
            train_dataset=train_dataset,
            dev_dataset=dev_dataset,
            criterion_train=criterion_train,
            criterion_eval=criterion_eval,
            config=advanced_lstm_config
            )
        print(f"Weight tying LSTM Dev PPL: {weight_tying_dev_ppl}")
        # Evaluate on test set
        weight_tying_model.to(DEVICE)
        weight_tying_test_ppl, _ = eval_loop(test_loader, criterion_eval, weight_tying_model)
        print(f"Weight tying LSTM Test PPL: {weight_tying_test_ppl}")
        print(f"Weight tying Configuration: {advanced_lstm_config}")
        # Log results
        log = {
            'name': 'Weight Tying LSTM',
            'desc': 'A LSTM model with weight tying',
            'search_space': {},
            'initial_config': {},
            'steps': [],
            'final_config': advanced_lstm_config,
            'final_dev_ppl': weight_tying_dev_ppl,
            'final_test_ppl': weight_tying_test_ppl
        }
        dump_log_entry(log_entry=log, path=log_dir, log_file=log_name)
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, 'weight_tying_lstm.pt')
        torch.save(weight_tying_model.state_dict(), path)
        # --------------------------------------------------------------
        # Variational Dropout
        # --------------------------------------------------------------
        variational_dropout_hyperparameters: Dict[str, Dict[str, List[Union[float, str]]]] = {
            'tunable': {
                'var_dropout_rate': [0.1, 0.2, 0.3, 0.5]
            }
        }
        variational_dropout_initial_config = advanced_lstm_config.copy()
        variational_dropout_initial_config['tunable']['var_dropout_rate'] = 0.1
        variational_dropout_initial_config['tunable']['variational_dropout'] = True
        (variational_dropout_model,
        variational_dropout_final_config,
        variational_dropout_final_dev_ppl,
        variational_dropout_steps
        ) = hill_climbing_hyperparameter_search(
            lang=lang,
            train_dataset=train_dataset,
            dev_dataset=dev_dataset,
            criterion_train=criterion_train,
            criterion_eval=criterion_eval,
            initial_config=variational_dropout_initial_config,
            hyperparams=variational_dropout_hyperparameters
            )
        print(f'Variational Dropout LSTM Dev PPL: {variational_dropout_final_dev_ppl}')
        # Evaluate on test set
        variational_dropout_model.to(DEVICE)
        variational_dropout_final_ppl, _ = eval_loop(test_loader, criterion_eval, variational_dropout_model)
        print(f'Variational Dropout LSTM Test PPL: {variational_dropout_final_ppl}')
        print(f'Variational Dropout Configuration: {variational_dropout_final_config}')
        # Log results
        log = {
            'name': 'Variational Dropout LSTM',
            'desc': 'A LSTM model with variational dropout',
            'search_space': variational_dropout_hyperparameters,
            'initial_config': variational_dropout_initial_config,
            'steps': variational_dropout_steps,
            'final_config': variational_dropout_final_config,
            'final_dev_ppl': variational_dropout_final_dev_ppl,
            'final_test_ppl': variational_dropout_final_ppl
        }
        dump_log_entry(log_entry=log, path=log_dir, log_file=log_name)
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, 'variational_dropout_lstm.pt')
        torch.save(variational_dropout_model.state_dict(), path)
        # --------------------------------------------------------------
        # Non Monotonic Averaged SGD
        # --------------------------------------------------------------
        nt_asgd_hyperparameters: Dict[str, Dict[str, List[Union[int, float, str]]]] = {
            'tunable': {
                'logging_interval': [1, 2, 3, 5],
                'non_monotone_interval': [3, 5, 7, 10, 15]
            }
        }
        nt_asgd_initial_config = variational_dropout_final_config.copy()
        nt_asgd_initial_config['fixed']['optimizer_wrapper'] = 'NonMonotonicAvSGD'
        nt_asgd_initial_config['tunable']['logging_interval'] = 1
        nt_asgd_initial_config['tunable']['non_monotone_interval'] = 5
        (nt_asgd_final_model,
        nt_asgd_final_config,
        nt_asgd_final_dev_ppl,
        nt_asgd_steps) = hill_climbing_hyperparameter_search(
            lang=lang,
            train_dataset=train_dataset,
            dev_dataset=dev_dataset,
            criterion_train=criterion_train,
            criterion_eval=criterion_eval,
            initial_config=nt_asgd_initial_config, 
            hyperparams=nt_asgd_hyperparameters
        )
        print(f'NonMonotonicAvSGD LSTM Dev PPL: {nt_asgd_final_dev_ppl}')
        # Evaluate on test set
        nt_asgd_final_model.to(DEVICE)
        nt_asgd_final_ppl, _ = eval_loop(test_loader, criterion_eval, nt_asgd_final_model)
        print(f'NonMonotonicAvSGD LSTM Test PPL: {nt_asgd_final_ppl}')
        print(f'NonMonotonicAvSGD LSTM Configuration: {nt_asgd_final_config}')
        # Log results
        log = {
            'name': 'NonMonotonicAvSGD LSTM',
            'desc': 'A LSTM model with non-monotonic average SGD',
            'search_space': nt_asgd_hyperparameters,
            'initial_config': nt_asgd_initial_config,
            'steps': nt_asgd_steps,
            'final_config': nt_asgd_final_config,
            'final_dev_ppl': nt_asgd_final_dev_ppl,
            'final_test_ppl': nt_asgd_final_ppl
        }
        dump_log_entry(log_entry=log, path=log_dir, log_file=log_name)
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, 'nt_asgd_lstm.pt')
        torch.save(nt_asgd_final_model.state_dict(), path)
    else:
        print("Running inference only mode...")
        
        # Find the most recent log file
        import json
        from utils import nn_model_factory
        
        log_files = [f for f in os.listdir(log_dir) if f.endswith('.jsonl')]
        if not log_files:
            print("No log files found in logs directory!")
        else:
            # Get the most recent log file
            log_files.sort(reverse=True)
            most_recent_log = os.path.join(log_dir, log_files[0])
            print(f"Loading log file: {log_files[0]}")
            
            # Read the JSONL file
            with open(most_recent_log, 'r') as f:
                log_entries = json.load(f)
            
            # Model name to weights file mapping (Part 2 models)
            model_weights_map = {
                'Weight Tying LSTM': 'weight_tying_lstm.pt',
                'Variational Dropout LSTM': 'variational_dropout_lstm.pt',
                'NonMonotonicAvSGD LSTM': 'nt_asgd_lstm.pt'
            }
            
            print("\n" + "="*70)
            print("INFERENCE RESULTS - PART 2")
            print("="*70 + "\n")
            
            # Process each log entry
            for entry in log_entries:
                model_name = entry.get('name', 'Unknown')
                final_config = entry.get('final_config', None)
                logged_dev_ppl = entry.get('final_dev_ppl', None)
                logged_test_ppl = entry.get('final_test_ppl', None)
                
                if final_config is None:
                    print(f"Skipping {model_name}: No final_config found\n")
                    continue
                
                print(f"Model: {model_name}")
                print(f"Description: {entry.get('desc', 'N/A')}")
                
                # Get weights filename
                weights_filename = model_weights_map.get(model_name, None)
                if weights_filename is None:
                    print(f"  Warning: No weights file mapping found, skipping...\n")
                    continue
                
                weights_path = os.path.join(model_dir, weights_filename)
                if not os.path.exists(weights_path):
                    print(f"  Warning: Weights file not found at {weights_path}, skipping...\n")
                    continue
                
                # Build the model using nn_model_factory
                model = nn_model_factory(lang=lang, config=final_config)
                
                # Load the model weights
                state_dict = torch.load(weights_path, map_location=DEVICE)
                model.load_state_dict(state_dict)
                model.to(DEVICE)
                
                # Evaluate on test set
                test_ppl, _ = eval_loop(test_loader, criterion_eval, model)
                
                # Print results
                print(f"  Configuration:")
                print(f"    - Model type: {final_config['fixed']['model_type']}")
                print(f"    - Optimizer: {final_config['fixed']['optimizer_type']}")
                if 'optimizer_wrapper' in final_config['fixed']:
                    print(f"    - Optimizer wrapper: {final_config['fixed']['optimizer_wrapper']}")
                print(f"    - Hidden size: {final_config['tunable']['hid_size']}")
                print(f"    - Embedding size: {final_config['tunable']['emb_size']}")
                print(f"    - Learning rate: {final_config['tunable']['lr']}")
                print(f"    - Batch size: {final_config['tunable']['batch_size']}")
                if 'emb_dropout' in final_config['tunable']:
                    print(f"    - Embedding dropout: {final_config['tunable']['emb_dropout']}")
                if 'out_dropout' in final_config['tunable']:
                    print(f"    - Output dropout: {final_config['tunable']['out_dropout']}")
                if 'wd' in final_config['tunable']:
                    print(f"    - Weight decay: {final_config['tunable']['wd']}")
                if 'weight_tying' in final_config['tunable']:
                    print(f"    - Weight tying: {final_config['tunable']['weight_tying']}")
                if 'variational_dropout' in final_config['tunable']:
                    print(f"    - Variational dropout: {final_config['tunable']['variational_dropout']}")
                if 'var_dropout_rate' in final_config['tunable']:
                    print(f"    - Var dropout rate: {final_config['tunable']['var_dropout_rate']}")
                if 'logging_interval' in final_config['tunable']:
                    print(f"    - Logging interval: {final_config['tunable']['logging_interval']}")
                if 'non_monotone_interval' in final_config['tunable']:
                    print(f"    - Non-monotone interval: {final_config['tunable']['non_monotone_interval']}")
                print(f"  Results:")
                if logged_dev_ppl is not None:
                    print(f"    - Logged Dev PPL: {logged_dev_ppl:.2f}")
                if logged_test_ppl is not None:
                    print(f"    - Logged Test PPL: {logged_test_ppl:.2f}")
                print(f"    - Current Test PPL: {test_ppl:.2f}")
                print()
            
            print("="*70)