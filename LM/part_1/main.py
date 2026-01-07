from datetime import datetime
from functools import partial
import copy
import os
from torch.utils.data import DataLoader
import torch
import numpy as np
import random

from utils import DEVICE, Lang, PennTreeBank, collate_fn, get_vocab, read_file, dump_log_entry
from functions import *


# Set seeds for reproducibility
torch.manual_seed(13)
np.random.seed(13)
random.seed(13)
if torch.cuda.is_available():
    torch.cuda.manual_seed(13)

ONLY_INFERENCE = False  # Set to True to skip training and only do inference with saved models and logs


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
    train_dataset = PennTreeBank(train_raw, lang)
    dev_dataset = PennTreeBank(dev_raw, lang)
    test_dataset = PennTreeBank(test_raw, lang)
    # Set up criteria and data loaders
    criterion_train = torch.nn.CrossEntropyLoss(ignore_index=lang.word2id["<pad>"])
    criterion_eval = torch.nn.CrossEntropyLoss(
        ignore_index=lang.word2id["<pad>"],
        reduction='sum'
        )
    test_loader = DataLoader(
        test_dataset,
        batch_size=128,
        collate_fn=partial(collate_fn, pad_token=lang.word2id["<pad>"])
        )
    if not ONLY_INFERENCE:
        # Hyperparameter searches
        # --------------------------------------------------------------
        # Vanilla RNN
        # --------------------------------------------------------------
        # Possible values hyperparameters can take
        vanilla_rnn_hyperparams = {
            "fixed": {
                'model_type': 'RNN',
                'optimizer_type': 'SGD',
            },
            'tunable': {
                'lr': [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
                'hid_size': [200, 300, 400],
                'emb_size': [200, 300, 400],
                'batch_size': [16, 32, 64, 128],
            }
        }
        vanilla_rnn_initial_config = {
            'fixed': {
                'model_type':'RNN',
                'optimizer_type': 'SGD',
                },
            'tunable': {
                'lr': 0.5,
                'hid_size': 300,
                'emb_size': 400,
                'batch_size': 32,
                'emb_dropout': 0.0,
                'out_dropout': 0.0,
                'n_layers': 1,

            }
        }
        print("Starting Vanilla RNN training+hyperparameter search...")
        (
            vanilla_rnn_final_model,
            vanilla_rnn_final_config,
            vanilla_rnn_final_dev_ppl,
            vanilla_rnn_steps
        ) = hill_climbing_hyperparameter_search(
            lang=lang,
            train_dataset=train_dataset,
            dev_dataset=dev_dataset,
            criterion_train=criterion_train,
            criterion_eval=criterion_eval,
            hyperparams=vanilla_rnn_hyperparams,
            initial_config=vanilla_rnn_initial_config
            )
        vanilla_rnn_final_model.to(DEVICE)
        # Evaluate on test set
        vanilla_rnn_final_test_ppl, _ = eval_loop(
            test_loader, criterion_eval,
            vanilla_rnn_final_model
            )
        print('Vanilla RNN Test ppl: ', vanilla_rnn_final_test_ppl)
        # Log results
        log = {
            'name': 'Vanilla RNN',
            'desc': 'A simple RNN model with basic hyperparameters',
            'search_space': vanilla_rnn_hyperparams,
            'initial_config': vanilla_rnn_initial_config,
            'steps': vanilla_rnn_steps,
            'final_config': vanilla_rnn_final_config,
            'final_dev_ppl': vanilla_rnn_final_dev_ppl,
            'final_test_ppl': vanilla_rnn_final_test_ppl
        }
        dump_log_entry(log_entry=log, path=log_dir, log_file=log_name)
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, 'vanilla_rnn.pt')
        torch.save(vanilla_rnn_final_model.state_dict(), path)
        # --------------------------------------------------------------
        # Vanilla LSTM
        # --------------------------------------------------------------
        vanilla_lstm_hyperparams = copy.deepcopy(vanilla_rnn_hyperparams)
        vanilla_lstm_hyperparams['fixed']['model_type'] = 'LSTM'
        vanilla_lstm_initial_config = {
            'fixed': {
                    'model_type': 'LSTM',
                    'optimizer_type': 'SGD'
                },
                'tunable': {
                    'lr': 2.0,
                    'hid_size': 400,
                    'emb_size': 400,
                    'batch_size': 32,
                    'emb_dropout': 0.0,
                    'out_dropout': 0.0,
                    'n_layers': 1
                }
        }
        print("Starting Vanilla LSTM training+hyperparameter search...")
        (vanilla_lstm_final_model,
        vanilla_lstm_final_config,
        vanilla_lstm_final_dev_ppl,
        vanilla_lstm_steps) = hill_climbing_hyperparameter_search(
            lang=lang,
            train_dataset=train_dataset,
            dev_dataset=dev_dataset,
            criterion_train=criterion_train,
            criterion_eval=criterion_eval,
            hyperparams=vanilla_lstm_hyperparams,
            initial_config=vanilla_lstm_initial_config
            )
        vanilla_lstm_final_model.to(DEVICE)
        # Evaluate on test set
        vanilla_lstm_final_test_ppl, _ = eval_loop(
            test_loader, criterion_eval,
            vanilla_lstm_final_model
            )
        print('Vanilla LSTM Test ppl: ', vanilla_lstm_final_test_ppl)
        # Log results
        log = {
            'name': 'Vanilla LSTM',
            'desc': 'A simple LSTM model with basic hyperparameters',
            'search_space': vanilla_lstm_hyperparams,
            'initial_config': vanilla_lstm_initial_config,
            'steps': vanilla_lstm_steps,
            'final_config': vanilla_lstm_final_config,
            'final_dev_ppl': vanilla_lstm_final_dev_ppl,
            'final_test_ppl': vanilla_lstm_final_test_ppl
        }
        dump_log_entry(log_entry=log, path=log_dir, log_file=log_name)
        path = os.path.join(model_dir, 'vanilla_lstm.pt')
        torch.save(vanilla_lstm_final_model.state_dict(), path)
        # --------------------------------------------------------------
        # Dropout model
        # --------------------------------------------------------------
        dropout_model_initial_config = {
            "fixed": {
                "model_type": "LSTM",
                "optimizer_type": "SGD"
            },
            "tunable": {
                "lr": 1.0,
                "hid_size": 400,
                "emb_size": 400,
                "batch_size": 32,
                "emb_dropout": 0.1,
                "out_dropout": 0.5,
                "n_layers": 1
            }
        }
        # Add dropout to the best vanilla model
        if vanilla_lstm_final_dev_ppl < vanilla_rnn_final_dev_ppl:
            print("Vanilla LSTM outperformed Vanilla RNN")
            dropout_model_initial_config['fixed']['model_type'] = 'LSTM'
            dropout_model_hyperparameters = copy.deepcopy(vanilla_lstm_hyperparams)
        else:
            print("Vanilla RNN outperformed Vanilla LSTM")
            dropout_model_initial_config['fixed']['model_type'] = 'RNN'
            dropout_model_hyperparameters = copy.deepcopy(vanilla_rnn_hyperparams)
        dropout_model_hyperparameters['tunable']['emb_dropout'] = [0.0, 0.1, 0.2, 0.3, 0.5]
        dropout_model_hyperparameters['tunable']['out_dropout'] = [0.0, 0.1, 0.2, 0.3, 0.5]
        print("Starting Dropout Model training+hyperparameter search...")
        (dropout_final_model,
        dropout_final_config,
        dropout_final_dev_ppl,
        dropout_final_steps
        ) = hill_climbing_hyperparameter_search(
            lang=lang,
            train_dataset=train_dataset,
            dev_dataset=dev_dataset,
            criterion_train=criterion_train,
            criterion_eval=criterion_eval,
            hyperparams=dropout_model_hyperparameters,
            initial_config=dropout_model_initial_config
            )
        dropout_final_model.to(DEVICE)
        # Evaluate on test set
        dropout_final_test_ppl, _ = eval_loop(
            test_loader, criterion_eval,
            dropout_final_model
            )
        print('Dropout Model Test ppl: ', dropout_final_test_ppl)
        # Log results
        log = {
            'name': 'Dropout Model',
            'desc': 'Previous best model with dropout regularization',
            'search_space': dropout_model_hyperparameters,
            'initial_config': dropout_model_initial_config,
            'steps': dropout_final_steps,
            'final_config': dropout_final_config,
            'final_dev_ppl': dropout_final_dev_ppl,
            'final_test_ppl': dropout_final_test_ppl
        }
        dump_log_entry(log_entry=log, path=log_dir, log_file=log_name)
        path = os.path.join(model_dir, 'dropout_model.pt')
        torch.save(dropout_final_model.state_dict(), path)
        # --------------------------------------------------------------
        # AdamW model
        # --------------------------------------------------------------
        # Decide whether to use dropout model or vanilla model as base
        if dropout_final_dev_ppl < vanilla_rnn_final_dev_ppl and \
            dropout_final_dev_ppl < vanilla_lstm_final_dev_ppl and \
            (dropout_final_config['tunable']['emb_dropout'] > 0.0 or\
            dropout_final_config['tunable']['out_dropout'] > 0.0):
            print("Dropout improved performance")
            optimizer_model_initial_config = {
            "fixed": {
                "model_type": "LSTM",
                "optimizer_type": "AdamW"
            },
            "tunable": {
                "lr": 0.001,
                "hid_size": 400,
                "emb_size": 400,
                "batch_size": 32,
                "emb_dropout": 0.2,
                "out_dropout": 0.5,
                "n_layers": 1,
                "wd": 0.1
            }
        }
            optimizer_model_hyperparameters = copy.deepcopy(dropout_model_hyperparameters)
        else:
            print("Dropout did not improve performance")
            # Choose best vanilla model
            optimizer_model_initial_config = copy.deepcopy(vanilla_lstm_final_config) if \
                vanilla_lstm_final_dev_ppl < vanilla_rnn_final_dev_ppl else\
                    copy.deepcopy(vanilla_rnn_final_config)
            optimizer_model_hyperparameters = copy.deepcopy(dropout_model_hyperparameters)
            optimizer_model_hyperparameters['tunable'].pop('emb_dropout', None)
            optimizer_model_hyperparameters['tunable'].pop('out_dropout', None)
        # Set AdamW as optimizer and add weight decay hyperparameter
        optimizer_model_hyperparameters['fixed']['optimizer_type'] = 'AdamW'
        optimizer_model_initial_config['fixed']['optimizer_type'] = 'AdamW'
        optimizer_model_hyperparameters['tunable']['lr'] = [0.0001, 0.0003, 0.001, 0.003, 0.01]
        optimizer_model_hyperparameters['tunable']['wd'] = [0.0, 0.0001, 0.001, 0.01, 0.1]
        optimizer_model_initial_config['tunable']['wd'] = 0.1
        optimizer_model_initial_config['tunable']['lr'] = 0.001
        print("Starting Optimizer Model training+hyperparameter search...")
        (optimizer_final_model,
        optimizer_final_config,
        optimizer_final_dev_ppl,
        optimizer_final_steps
        ) = hill_climbing_hyperparameter_search(
            lang=lang,
            train_dataset=train_dataset,
            dev_dataset=dev_dataset,
            criterion_train=criterion_train,
            criterion_eval=criterion_eval,
            hyperparams=optimizer_model_hyperparameters,
            initial_config=optimizer_model_initial_config
            )
        optimizer_final_model.to(DEVICE)
        # Evaluate on test set
        optimizer_final_test_ppl, _ = eval_loop(test_loader, criterion_eval, optimizer_final_model)
        print('Optimizer Model Test ppl: ', optimizer_final_test_ppl)
        # Log results
        log = {
            'name': 'Optimizer Model',
            'desc': 'Previous best model with Adam optimizer',
            'search_space': optimizer_model_hyperparameters,
            'initial_config': optimizer_model_initial_config,
            'steps': optimizer_final_steps,
            'final_config': optimizer_final_config,
            'final_dev_ppl': optimizer_final_dev_ppl,
            'final_test_ppl': optimizer_final_test_ppl
        }
        dump_log_entry(log_entry=log, path=log_dir, log_file=log_name)
        path = os.path.join(model_dir, 'adamw_model.pt')
        torch.save(optimizer_final_model.state_dict(), path)
        # --------------------------------------------------------------
        # Comparisons
        # --------------------------------------------------------------
        best_ppl = min(optimizer_final_dev_ppl, dropout_final_dev_ppl, vanilla_rnn_final_dev_ppl, vanilla_lstm_final_dev_ppl)
        log = {
            'name': 'Best Model',
            'desc': 'Best model across all experiments',
            'final_config': None,
            'final_dev_ppl': best_ppl
        }
        best_model = optimizer_final_model
        print(f"Best perplexity is: {best_ppl}, achieved by:")
        if best_ppl == optimizer_final_dev_ppl:
            log['final_config'] = optimizer_final_config
            log['final_test_ppl'] = optimizer_final_test_ppl
            best_model = optimizer_final_model
            print(optimizer_final_config)
        elif best_ppl == dropout_final_dev_ppl:
            print(dropout_final_config)
            log['final_config'] = dropout_final_config
            log['final_test_ppl'] = dropout_final_test_ppl
            best_model = dropout_final_model
        elif best_ppl == vanilla_rnn_final_dev_ppl:
            print(vanilla_rnn_final_config)
            log['final_config'] = vanilla_rnn_final_config
            log['final_test_ppl'] = vanilla_rnn_final_test_ppl
            best_model = vanilla_rnn_final_model
        elif best_ppl == vanilla_lstm_final_dev_ppl:
            print(vanilla_lstm_final_config)
            log['final_config'] = vanilla_lstm_final_config
            log['final_test_ppl'] = vanilla_lstm_final_test_ppl
            best_model = vanilla_lstm_final_model
        dump_log_entry(log_entry=log, path=log_dir, log_file=log_name)
        path = os.path.join(model_dir, 'hill_climbing_winner.pt')
        torch.save(best_model.state_dict(), path)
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
            
            # Model name to weights file mapping
            model_weights_map = {
                'Vanilla RNN': 'vanilla_rnn.pt',
                'Vanilla LSTM': 'vanilla_lstm.pt',
                'Dropout Model': 'dropout_model.pt',
                'Optimizer Model': 'adamw_model.pt',
                'Best Model': 'hill_climbing_winner.pt'
            }
            
            print("\n" + "="*70)
            print("INFERENCE RESULTS")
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
                print(f"  Results:")
                if logged_dev_ppl is not None:
                    print(f"    - Logged Dev PPL: {logged_dev_ppl:.2f}")
                if logged_test_ppl is not None:
                    print(f"    - Logged Test PPL: {logged_test_ppl:.2f}")
                print(f"    - Current Test PPL: {test_ppl:.2f}")
                print()
            
            print("="*70)