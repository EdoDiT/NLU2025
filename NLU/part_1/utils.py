# Add functions or classes used for data loading and preprocessing
from collections import Counter
from datetime import datetime
import json
import os
from typing import Any, Dict, List, Set, Tuple
from sklearn.model_selection import train_test_split
import torch
import torch.utils.data as data
import torch.nn as nn

from model import ModelIAS_Modified

DEVICE = 'cuda:0'
PAD_TOKEN = 0


def config_to_key(config: Dict[str, Dict[str, Any]]) -> Tuple[Tuple[str, Any], ...]:
    """
    Convert config dict to a hashable tuple for caching
    Args:
        config: Hyperparameter configuration dictionary.
    Returns:
        A tuple representing the configuration to use as a cache key."""
    return tuple(sorted(config['tunable'].items()))


def load_data(
        path: str
        ) -> List[Dict[str, Any]]:
    """
    Load dataset from a JSON file
    Args:
        path: Path to the JSON file containing the dataset.
    Returns:
        A list of data samples loaded from the JSON file.
    """
    dataset = []
    with open(path) as f:
        dataset = json.loads(f.read())
    return dataset


def train_dev_split(
        tmp_train_raw: List[Dict[str, Any]],
        portion: float = 0.10
        ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split training data into training and development sets with stratification
    Args:
        tmp_train_raw: The original training dataset.
        portion: The proportion of the training data to use for the development set.
    Returns:
        A tuple containing the training and development datasets.
    """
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


class Lang():
    """
    Class to handle the mappings from words/labels to IDs and vice versa
    """
    def __init__(
            self,
            words: List[str],
            intents: Set[str],
            slots: Set[str],
            cutoff: int = 0
            ) -> None:
        """
        Initialize the Lang class with vocabularies and mappings
        Args:
            words (List[str]): List of words in the dataset.
            intents (List[str]): List of intents in the dataset.
            slots (List[str]): List of slots in the dataset.
            cutoff (int, optional): Minimum frequency for words to be included in the vocabulary. Defaults to 0.
        """
        self.word2id = self.w2id(words, cutoff=cutoff, unk=True)
        self.slot2id = self.lab2id(slots)
        self.intent2id = self.lab2id(intents, pad=False)
        self.id2word = {v:k for k, v in self.word2id.items()}
        self.id2slot = {v:k for k, v in self.slot2id.items()}
        self.id2intent = {v:k for k, v in self.intent2id.items()}
        
    def w2id(
            self,
            elements: List[str],
            cutoff: int = 0,
            unk: bool = True
            ) -> Dict[str, int]:
        """
        Create a word to ID mapping with optional cutoff and unknown token
        Args:
            elements (List[str]): List of words in the dataset.
            cutoff (int, optional): Minimum frequency for words to be included in the vocabulary. Defaults to 0.
            unk (bool, optional): Whether to include an 'unk' token for unknown words. Defaults to True.
        Returns:
            Dict[str, int]: A dictionary mapping words to their corresponding IDs.
        """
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
    """
    Dataset class for Intent and Slot Filling task
    """
    def __init__(
            self,
            dataset,
            lang,
            unk='unk'
            ) -> None:
        """
        Initialize the IntentsAndSlots dataset
        Args:
            dataset: The dataset containing utterances, slots, and intents.
            lang: The Lang object containing mappings.
            unk (str, optional): Token for unknown words. Defaults to 'unk'.
        """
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

    def __len__(self) -> int:
        """
        Return the number of samples in the dataset.
        Returns:
            int: Number of samples in the dataset.
        """
        return len(self.utterances)

    def __getitem__(
            self,
            idx
            ) -> Dict[str, Any]:
        """
        Retrieve a sample from the dataset by index
        Args:
            idx: Index of the sample to retrieve.
        Returns:
            A dictionary containing the utterance, slots, and intent for the sample.
        """
        utt = torch.Tensor(self.utt_ids[idx])
        slots = torch.Tensor(self.slot_ids[idx])
        intent = self.intent_ids[idx]
        sample = {'utterance': utt, 'slots': slots, 'intent': intent}
        return sample
    
    # Auxiliary methods
    
    def mapping_lab(
            self,
            data: List[str],
            mapper: Dict[str, int]
            ) -> List[int]:
        """
        ap labels to their corresponding IDs
        Args:
            data: List of labels to map.
            mapper: Dictionary mapping labels to IDs.
        Returns:
            List[int]: List of mapped label IDs.
        """
        return [mapper[x] if x in mapper else mapper[self.unk] for x in data]
 
    def mapping_seq(
            self,
            data: List[str],
            mapper: Dict[str, int]
            ) -> List[List[int]]:
        """
        Map sequences of tokens to their corresponding IDs
        Args:
            data: List of sequences (strings) to map.
            mapper: Dictionary mapping tokens to IDs.
        Returns:
            List[List[int]]: List of mapped sequences of token IDs.
        """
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


def collate_fn(
        data: List[Dict[str, Any]]
        ) -> Dict[str, Any]:
    """
    Custom collate function to pad sequences and create batch tensors
    Args:
        data: List of samples from the dataset.
    Returns:
        A dictionary containing batched and padded tensors for utterances, slots, intents, and lengths.
    """
    def merge(
            sequences: List[torch.Tensor]
            ) -> Tuple[torch.Tensor, List[int]]:
        """
        Pad sequences to the maximum length in the batch.
        merge from batch * sent_len to batch * max_len
        Args:
            sequences: List of sequences to pad.
        Returns:
            A tuple containing the padded sequences tensor and a list of original lengths."""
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


def init_weights(
        mat: torch.nn.Module
        ) -> None:
    """
    Initialize model weights
    Args:
        mat: The model whose weights to initialize.
    """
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


def build_model_factory(
        lang: Lang,
        config: dict[str, Any]
        ) -> torch.nn.Module:
    """
    Factory building the model based on configuration.
    Args:
        lang: The Lang object containing mappings for the vocabulary.
        config: Hyperparameter configuration dictionary.
    Returns:
        The initialized model.
    """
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

def optimizer_factory(
        config: dict[str, Any],
        model: torch.nn.Module
        ) -> torch.optim.Optimizer:
    """
    Factory building the optimizer based on configuration.
    Args:
        config: Hyperparameter configuration dictionary.
        model: The model to optimize.
    Returns:
        The initialized optimizer.
    """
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