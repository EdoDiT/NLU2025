# Add functions or classes used for data loading and preprocessing
from collections import Counter
from datetime import datetime
import json
import os
from typing import Any
from sklearn.model_selection import train_test_split
import torch
import torch.utils.data as data
import torch.nn as nn

from NLU.part_1.model import ModelIAS_Modified

DEVICE = 'cuda:0'
PAD_TOKEN = 0

def load_data(path):
    '''
        input: path/to/data
        output: json 
    '''
    dataset = []
    with open(path) as f:
        dataset = json.loads(f.read())
    return dataset

def train_dev_split(tmp_train_raw, test_raw, portion=0.10):

    intents = [x['intent'] for x in tmp_train_raw] # We stratify on intents
    count_y = Counter(intents)

    labels = []
    inputs = []
    mini_train = []

    for id_y, y in enumerate(intents):
        if count_y[y] > 1: # If some intents occurs only once, we put them in training
            inputs.append(tmp_train_raw[id_y])
            labels.append(y)
        else:
            mini_train.append(tmp_train_raw[id_y])
    # Random Stratify
    X_train, X_dev, y_train, y_dev = train_test_split(inputs, labels, test_size=portion, 
                                                        random_state=42, 
                                                        shuffle=True,
                                                        stratify=labels)
    X_train.extend(mini_train)
    train_raw = X_train
    dev_raw = X_dev

    return train_raw, dev_raw
    # y_test = [x['intent'] for x in test_raw]

    # w2id = {'pad': PAD_TOKEN, 'unk': 1}  # Add 'unk' token at index 1
    # slot2id = {'pad': PAD_TOKEN}  # Pad token is 0
    # intent2id = {}

    # # Map the words only from the train set
    # for sample in train_raw:
    #     # Fix: use 'utterance' not 'tokens'
    #     for word in sample['utterance'].split():  
    #         if word not in w2id:
    #             w2id[word] = len(w2id)  # Remove +1, len(w2id) is already correct
        
    #     # Fix: split slots string into individual labels
    #     for slot in sample['slots'].split():  
    #         if slot not in slot2id:
    #             slot2id[slot] = len(slot2id)  # Remove +1
        
    #     if sample['intent'] not in intent2id:
    #         intent2id[sample['intent']] = len(intent2id)  # Remove +1 (no pad for intents)

class Lang():
    def __init__(self, words, intents, slots, cutoff=0):
        self.word2id = self.w2id(words, cutoff=cutoff, unk=True)
        self.slot2id = self.lab2id(slots)
        self.intent2id = self.lab2id(intents, pad=False)
        self.id2word = {v:k for k, v in self.word2id.items()}
        self.id2slot = {v:k for k, v in self.slot2id.items()}
        self.id2intent = {v:k for k, v in self.intent2id.items()}
        
    def w2id(self, elements, cutoff=0, unk=True):
        vocab = {'pad': PAD_TOKEN}
        if unk:
            vocab['unk'] = len(vocab)
        count = Counter(elements)
        for k, v in count.items():
            if v > cutoff:
                vocab[k] = len(vocab)
        return vocab
    
    def lab2id(self, elements, pad=True):
        vocab = {}
        if pad:
            vocab['pad'] = PAD_TOKEN
        for elem in elements:
                vocab[elem] = len(vocab)
        return vocab

class IntentsAndSlots (data.Dataset):
    # Mandatory methods are __init__, __len__ and __getitem__
    def __init__(self, dataset, lang, unk='unk'):
        self.utterances = []
        self.intents = []
        self.slots = []
        self.unk = unk
        
        for x in dataset:
            self.utterances.append(x['utterance'])
            self.slots.append(x['slots'])
            self.intents.append(x['intent'])

        self.utt_ids = self.mapping_seq(self.utterances, lang.word2id)
        self.slot_ids = self.mapping_seq(self.slots, lang.slot2id)
        self.intent_ids = self.mapping_lab(self.intents, lang.intent2id)

    def __len__(self):
        return len(self.utterances)

    def __getitem__(self, idx):
        utt = torch.Tensor(self.utt_ids[idx])
        slots = torch.Tensor(self.slot_ids[idx])
        intent = self.intent_ids[idx]
        sample = {'utterance': utt, 'slots': slots, 'intent': intent}
        return sample
    
    # Auxiliary methods
    
    def mapping_lab(self, data, mapper):
        return [mapper[x] if x in mapper else mapper[self.unk] for x in data]
    
    def mapping_seq(self, data, mapper): # Map sequences to number
        res = []
        for seq in data:
            tmp_seq = []
            for x in seq.split():
                if x in mapper:
                    tmp_seq.append(mapper[x])
                else:
                    tmp_seq.append(mapper[self.unk])
            res.append(tmp_seq)
        return res

def collate_fn(data):
    def merge(sequences):
        '''
        merge from batch * sent_len to batch * max_len 
        '''
        lengths = [len(seq) for seq in sequences]
        max_len = 1 if max(lengths)==0 else max(lengths)
        # Pad token is zero in our case
        # So we create a matrix full of PAD_TOKEN (i.e. 0) with the shape 
        # batch_size X maximum length of a sequence
        padded_seqs = torch.LongTensor(len(sequences),max_len).fill_(PAD_TOKEN)
        for i, seq in enumerate(sequences):
            end = lengths[i]
            padded_seqs[i, :end] = seq # We copy each sequence into the matrix
        # print(padded_seqs)
        padded_seqs = padded_seqs.detach()  # We remove these tensors from the computational graph
        return padded_seqs, lengths
    # Sort data by seq lengths
    data.sort(key=lambda x: len(x['utterance']), reverse=True) 
    new_item = {}
    for key in data[0].keys():
        new_item[key] = [d[key] for d in data]
        
    # We just need one length for packed pad seq, since len(utt) == len(slots)
    src_utt, _ = merge(new_item['utterance'])
    y_slots, y_lengths = merge(new_item["slots"])
    intent = torch.LongTensor(new_item["intent"])
    
    src_utt = src_utt.to(DEVICE) # We load the Tensor on our selected device
    y_slots = y_slots.to(DEVICE)
    intent = intent.to(DEVICE)
    y_lengths = torch.LongTensor(y_lengths).to(DEVICE)

    new_item["utterances"] = src_utt
    new_item["intents"] = intent
    new_item["y_slots"] = y_slots
    new_item["slots_len"] = y_lengths
    return new_item

def init_weights(mat):
    for m in mat.modules():
        if type(m) in [nn.GRU, nn.LSTM, nn.RNN]:
            for name, param in m.named_parameters():
                if 'weight_ih' in name:
                    for idx in range(4):
                        mul = param.shape[0]//4
                        torch.nn.init.xavier_uniform_(param[idx*mul:(idx+1)*mul])
                elif 'weight_hh' in name:
                    for idx in range(4):
                        mul = param.shape[0]//4
                        torch.nn.init.orthogonal_(param[idx*mul:(idx+1)*mul])
                elif 'bias' in name:
                    param.data.fill_(0)
        else:
            if type(m) in [nn.Linear]:
                torch.nn.init.uniform_(m.weight, -0.01, 0.01)
                if m.bias != None:
                    m.bias.data.fill_(0.01)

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

def dump_log_entry(log_entry, path= './logs', log_file=None):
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