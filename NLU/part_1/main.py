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