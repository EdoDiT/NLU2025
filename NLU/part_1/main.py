import os
from typing import Set
import random
import numpy as np
import torch
from torch.utils.data import DataLoader

from functions import *
from utils import *


SEED = 13
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

INFERENCE_ONLY = False  # Set to True to only run inference on saved models

if __name__ == "__main__":
    # Set up logs and environment
    script_dir = os.path.dirname(__file__)
    model_dir = os.path.join(script_dir, 'bin')
    now = datetime.now()
    log_name = f"log-part-1-{now.year:04d}-{now.month:02d}-{now.day:02d}.jsonl"
    # Set up data
    tmp_train_raw = load_data(os.path.join('dataset','ATIS','train.json'))
    test_raw = load_data(os.path.join('dataset','ATIS','test.json'))
    train_raw, dev_raw = train_dev_split(tmp_train_raw, portion=0.10)
    words = sum([x['utterance'].split() for x in train_raw], []) # No set() since we want to compute 
                                                            # the cutoff
    corpus = train_raw + dev_raw + test_raw # We do not want unk labels, 
                                            # however this depends on the research purpose
    slots: Set[str] = set(sum([line['slots'].split() for line in corpus],[]))
    intents: Set[str] = set([line['intent'] for line in corpus])
    lang = Lang(words, intents, slots, cutoff=0)
    # Set up data loaders
    train_dataset = IntentsAndSlots(train_raw, lang)
    dev_dataset = IntentsAndSlots(dev_raw, lang)
    test_dataset = IntentsAndSlots(test_raw, lang)
    test_loader = DataLoader(test_dataset, batch_size=64, collate_fn=collate_fn)
    if not INFERENCE_ONLY:
        # Hyperparameter searches
        # --------------------------------------------------------------
        # Model IAS Modified with SGD
        # --------------------------------------------------------------
        model_ias_sgd_hyperparams = {
            "fixed": {
                'model_type': 'ModelIAS_Modified',
                'optimizer_type': 'SGD',
            },
            'tunable': {
                'lr': [0.1, 0.5, 1.0, 2.0, 5.0],
                'hid_size': [200, 300, 400],
                'emb_size': [200, 300, 400],
                'batch_size': [16, 32, 64, 128],
                'dropout_rate': [0.1, 0.3, 0.5]
            }
        }

        model_ias_sgd_initial_config = {
            'fixed': {
                'model_type': 'ModelIAS_Modified',
                'optimizer_type': 'SGD',
            },
            'tunable': {
                'lr': 0.5,
                'hid_size': 300,
                'emb_size': 300,
                'batch_size': 32,
                'dropout_rate': 0.3,
                'n_layers': 1,
            }
        }

        print("Starting hill climbing hyperparameter search for Part 2.A...")
        (
            model_ias_sgd_final_model,
            model_ias_sgd_final_config,
            model_ias_sgd_final_dev_f1,
            model_ias_sgd_final_dev_intent_acc,
            model_ias_sgd_steps
        ) = hill_climbing_hyperparameter_search(
            train_dataset=train_dataset,
            dev_dataset=dev_dataset,
            lang=lang,
            hyperparams=model_ias_sgd_hyperparams,
            initial_config=model_ias_sgd_initial_config
        )

        # Evaluate on test set
        model_ias_sgd_final_model.to(DEVICE)
        criterion_slots = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)
        criterion_intents = nn.CrossEntropyLoss()
        results_test, intent_test, _ = eval_loop(test_loader, criterion_slots, criterion_intents, model_ias_sgd_final_model, lang)
        model_ias_sgd_final_test_f1 = results_test['total']['f']
        model_ias_sgd_final_test_intent_acc = intent_test['accuracy']
        print(f'Model IAS Modified SGD Test F1: {model_ias_sgd_final_test_f1:.3f}')
        print(f'Model IAS Modified SGD Test Intent Accuracy: {model_ias_sgd_final_test_intent_acc:.3f}')
        # Log results
        log = {
            'name': 'Model IAS Modified SGD',
            'desc': 'Bidirectional LSTM with dropout for intent and slot filling',
            'search_space': model_ias_sgd_hyperparams,
            'initial_config': model_ias_sgd_initial_config,
            'steps': model_ias_sgd_steps,
            'final_config': model_ias_sgd_final_config,
            'final_dev_f1': model_ias_sgd_final_dev_f1,
            'final_test_f1': model_ias_sgd_final_test_f1,
            'final_test_intent_acc': model_ias_sgd_final_test_intent_acc
        }
        dump_log_entry(log, log_file=log_name)
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, 'model_ias_sgd.pt')
        torch.save(model_ias_sgd_final_model.state_dict(), path)
        # --------------------------------------------------------------
        # Model IAS Modified with Adam
        # --------------------------------------------------------------
        model_ias_adam_hyperparams = {
            "fixed": {
                'model_type': 'ModelIAS_Modified',
                'optimizer_type': 'Adam',
            },
            'tunable': {
                # Typical Adam ranges for this kind of model
                'lr': [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
                'hid_size': [200, 300, 400],
                'emb_size': [200, 300, 400],
                'batch_size': [16, 32, 64, 128],
                'dropout_rate': [0.1, 0.3, 0.5]
            }
        }
        model_ias_adam_initial_config = {
            'fixed': {
                'model_type': 'ModelIAS_Modified',
                'optimizer_type': 'Adam',
            },
            'tunable': {
                'lr': 1e-3,
                'hid_size': 300,
                'emb_size': 300,
                'batch_size': 32,
                'dropout_rate': 0.3,
                'n_layers': 1,
            }
        }
        print("Starting hill climbing hyperparameter search for Part 2.A with Adam...")
        (
            model_ias_adam_final_model,
            model_ias_adam_final_config,
            model_ias_adam_final_dev_f1,
            model_ias_adam_final_dev_intent_acc,
            model_ias_adam_steps
        ) = hill_climbing_hyperparameter_search(
            train_dataset=train_dataset,
            dev_dataset=dev_dataset,
            lang=lang,
            hyperparams=model_ias_adam_hyperparams,
            initial_config=model_ias_adam_initial_config
        )
        # Evaluate on test set
        model_ias_adam_final_model.to(DEVICE)
        criterion_slots = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)
        criterion_intents = nn.CrossEntropyLoss()
        results_test, intent_test, _ = eval_loop(
            test_loader, criterion_slots, criterion_intents, model_ias_adam_final_model, lang
        )
        model_ias_adam_final_test_f1 = results_test['total']['f']
        model_ias_adam_final_test_intent_acc = intent_test['accuracy']
        print(f'Model IAS Modified Adam Test F1: {model_ias_adam_final_test_f1:.3f}')
        print(f'Model IAS Modified Adam Test Intent Accuracy: {model_ias_adam_final_test_intent_acc:.3f}')
        # Log results
        log = {
            'name': 'Model IAS Modified Adam - Part 2.A',
            'desc': 'Bidirectional LSTM with dropout for intent and slot filling',
            'search_space': model_ias_adam_hyperparams,
            'initial_config': model_ias_adam_initial_config,
            'steps': model_ias_adam_steps,
            'final_config': model_ias_adam_final_config,
            'final_dev_f1': model_ias_adam_final_dev_f1,
            'final_test_f1': model_ias_adam_final_test_f1,
            'final_test_intent_acc': model_ias_adam_final_test_intent_acc
        }
        dump_log_entry(log, log_file=log_name)
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, 'model_ias_adam.pt')
        torch.save(model_ias_adam_final_model.state_dict(), path)
        if (model_ias_sgd_final_dev_f1+model_ias_sgd_final_dev_intent_acc)/2 > (model_ias_adam_final_dev_f1+model_ias_adam_final_dev_intent_acc)/2:
            print("Model IAS Modified SGD outperformed Model IAS Modified Adam on the development set.")
        else:
            print("Model IAS Modified Adam outperformed Model IAS Modified SGD on the development set.")
    else:
        print("Running inference only mode...")
        
        # Find the most recent log file
        import json
        from utils import nn_model_factory
        
        log_dir = os.path.join(script_dir, 'logs')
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
            
            # Model name to weights file mapping (NLU Part 1 models)
            model_weights_map = {
                'Model IAS Modified SGD': 'model_ias_sgd.pt',
                'Model IAS Modified Adam - Part 2.A': 'model_ias_adam.pt'
            }
            
            # Set up criterion for evaluation
            criterion_slots = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)
            criterion_intents = nn.CrossEntropyLoss()
            
            print("\n" + "="*70)
            print("INFERENCE RESULTS - NLU PART 1")
            print("="*70 + "\n")
            
            # Process each log entry
            for entry in log_entries:
                model_name = entry.get('name', 'Unknown')
                final_config = entry.get('final_config', None)
                logged_dev_f1 = entry.get('final_dev_f1', None)
                logged_test_f1 = entry.get('final_test_f1', None)
                logged_test_intent_acc = entry.get('final_test_intent_acc', None)
                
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
                results_test, intent_test, _ = eval_loop(
                    test_loader, criterion_slots, criterion_intents, model, lang
                )
                test_f1 = results_test['total']['f']
                test_intent_acc = intent_test['accuracy']
                
                # Print results
                print(f"  Configuration:")
                print(f"    - Model type: {final_config['fixed']['model_type']}")
                print(f"    - Optimizer: {final_config['fixed']['optimizer_type']}")
                print(f"    - Hidden size: {final_config['tunable']['hid_size']}")
                print(f"    - Embedding size: {final_config['tunable']['emb_size']}")
                print(f"    - Learning rate: {final_config['tunable']['lr']}")
                print(f"    - Batch size: {final_config['tunable']['batch_size']}")
                if 'dropout_rate' in final_config['tunable']:
                    print(f"    - Dropout rate: {final_config['tunable']['dropout_rate']}")
                if 'n_layers' in final_config['tunable']:
                    print(f"    - Number of layers: {final_config['tunable']['n_layers']}")
                print(f"  Results:")
                if logged_dev_f1 is not None:
                    print(f"    - Logged Dev F1: {logged_dev_f1:.3f}")
                if logged_test_f1 is not None:
                    print(f"    - Logged Test F1: {logged_test_f1:.3f}")
                print(f"    - Current Test F1: {test_f1:.3f}")
                if logged_test_intent_acc is not None:
                    print(f"    - Logged Test Intent Acc: {logged_test_intent_acc:.3f}")
                print(f"    - Current Test Intent Acc: {test_intent_acc:.3f}")
                print()
            
            print("="*70)