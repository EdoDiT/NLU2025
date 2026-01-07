from datetime import datetime
import json
import os
from typing import Any, Dict, List, Tuple, Union
import torch
import torch.utils.data as data

from model import LM_LSTM, LM_RNN


DEVICE = 'cuda:0' # it can be changed with 'cpu' if you do not have a gpu


class NonMonotonicAvSGD:
    """Non-monotonically Triggered Average SGD wrapper following the paper algorithm"""
    def __init__(self,
                 optimizer: torch.optim.Optimizer,
                 logging_interval: int = 1,
                 non_monotone_interval: int = 5
                 ) -> None:
        """
        Initialize the NonMonotonicAvSGD wrapper.
        Args:
            optimizer (torch.optim.Optimizer): The base optimizer to wrap.
            logging_interval (int, optional): Interval for logging validation loss (L in paper). Defaults to 1.
            non_monotone_interval (int, optional): Non-monotone interval (n in paper). Defaults to 5.
        """
        self.optimizer = optimizer
        self.logging_interval = logging_interval  # L in paper
        self.non_monotone_interval = non_monotone_interval  # n in paper
        
        # Algorithm state variables
        self.sgd_step_counter = 0
        self.validation_step_counter = 0
        self.averaging_trigger_step = 0  # (when averaging starts)
        self.logs = []  # validation perplexity logs
        self.averaging_triggered = False
        
        # For computing averaged parameters
        self.averaged_params = None
        self.averaging_count = 0
        
    def step(self):
        """Take SGD step and update counters"""
        self.optimizer.step()
        self.sgd_step_counter += 1
        
        # Update averaged parameters if averaging has been triggered
        if self.averaging_triggered:
            self._update_averaged_params()
    
    def _update_averaged_params(self):
        """Update the running average of parameters"""
        if self.averaged_params is None:
            # Initialize with current parameters
            self.averaged_params = [p.data.clone() for p in self.optimizer.param_groups[0]['params']]
            self.averaging_count = 1
        else:
            # Update running average: new_avg = (old_avg * count + current) / (count + 1)
            self.averaging_count += 1
            for avg_param, param in zip(self.averaged_params, self.optimizer.param_groups[0]['params']):
                avg_param.mul_((self.averaging_count - 1) / self.averaging_count)
                avg_param.add_(param.data, alpha=1.0 / self.averaging_count)
    
    def check_trigger_averaging(
            self,
            val_loss: float
            ) -> bool:
        """Check if we should trigger averaging based on validation loss
        Args:
            val_loss (float): Current validation loss
        Returns:
            bool: True if averaging is triggered, False otherwise"""
        # Only check at logging intervals and if averaging not yet triggered
        if (self.sgd_step_counter % self.logging_interval) == 0 and not self.averaging_triggered:
            
            # Append current validation loss to logs
            self.logs.append(val_loss)
            
            # Check triggering condition: t > n and current loss > min of previous losses
            if self.validation_step_counter > self.non_monotone_interval:
                # Get minimum validation loss from interval [0, t-n-1]
                interval_end = self.validation_step_counter - self.non_monotone_interval
                min_prev_loss = min(self.logs[:interval_end])
                
                if val_loss > min_prev_loss:
                    self.averaging_trigger_step = self.sgd_step_counter  # Set trigger step
                    self.averaging_triggered = True
                    print(f"Triggered averaging at step {self.sgd_step_counter} (validation step {self.validation_step_counter})")
                    print(f"Current val loss: {val_loss:.4f}, Min previous: {min_prev_loss:.4f}")
                    return True
            
            self.validation_step_counter += 1  # Increment validation counter
        
        return False
    
    def get_averaged_params(self):
        """Return current averaged parameters"""
        return self.averaged_params
    
    def swap_to_averaged_params(
            self,
            model: torch.nn.Module
            ) -> None:
        """Temporarily swap model parameters to averaged parameters
        Args:
            model (torch.nn.Module): Model whose parameters to swap
        """
        if self.averaging_triggered and self.averaged_params is not None:
            for param, avg_param in zip(model.parameters(), self.averaged_params):
                param.data.copy_(avg_param)
    
    def zero_grad(self):
        """Zero gradients of the underlying optimizer"""
        self.optimizer.zero_grad()


def config_to_key(config: Dict[str, Dict[str, Any]]) -> Tuple[Tuple[str, Any], ...]:
    """
    Convert config dict to a hashable tuple for caching
    Args:
        config: Hyperparameter configuration dictionary.
    Returns:
        A tuple representing the configuration to use as a cache key."""
    return tuple(sorted(config['tunable'].items()))


def read_file(
        path: str,
        eos_token: str = "<eos>"
        ) -> List[str]:
    """
    Reads a text file and appends an end-of-sequence token to each line.
    Args:
        path (str): Path to the text file.
        eos_token (str, optional): End-of-sequence token to append. Defaults to "<eos>".
    Returns:
        List[str]: List of lines with appended end-of-sequence tokens.
    """
    output = []
    with open(path, "r") as f:
        for line in f.readlines():
            output.append(line.strip() + " " + eos_token)
    return output

def get_vocab(
        corpus: List[str],
        special_tokens: List[str] = []
        ) -> Dict[str, int]:
    """
    Builds a vocabulary mapping from tokens to unique integer IDs.
    Args:
        corpus (List[str]): List of sentences in the corpus.
        special_tokens (List[str], optional): List of special tokens to include in the vocabulary.
            Defaults to [].
    Returns:
        Dict[str, int]: Dictionary mapping tokens to their unique integer IDs.
    """
    output = {}
    i = 0 
    for st in special_tokens:
        output[st] = i
        i += 1
    for sentence in corpus:
        for w in sentence.split():
            if w not in output:
                output[w] = i
                i += 1
    return output

class Lang():
    """
    Language class to handle vocabulary mapping
    """
    def __init__(self,
                 corpus: List[str],
                 special_tokens: List[str] = []
                 ) -> None:
        """Initialize the Lang class with a corpus and optional special tokens.
        Args:
            corpus (List[str]): List of sentences in the corpus.
            special_tokens (List[str], optional): List of special tokens to include in the vocabulary.
                Defaults to [].
        """
        self.word2id = self.get_vocab(corpus, special_tokens)
        self.id2word = {v:k for k, v in self.word2id.items()}

    def get_vocab(self,
                  corpus: List[str],
                  special_tokens: List[str] = []
                  ) -> Dict[str, int]:
        """
        Builds a vocabulary mapping from tokens to unique integer IDs.
        Args:
            corpus (List[str]): List of sentences in the corpus.
            special_tokens (List[str], optional): List of special tokens to include in the vocabulary.
                Defaults to [].
        Returns:
            Dict[str, int]: Dictionary mapping tokens to their unique integer IDs.
        """
        output = {}
        i = 0 
        for st in special_tokens:
            output[st] = i
            i += 1
        for sentence in corpus:
            for w in sentence.split():
                if w not in output:
                    output[w] = i
                    i += 1
        return output
    
class PennTreeBank (data.Dataset):
    """
    Penn Tree Bank Dataset for Language Modeling
    """
    def __init__(self,
                 corpus: List[str],
                 lang: Lang
                 ) -> None:
        """
        Initialize the PennTreeBank dataset with source-target pairs.
        Args:
            corpus (List[str]): List of sentences in the corpus.
            lang (Lang): Language object containing vocabulary mapping.
        """
        self.source = []
        self.target = []
        
        for sentence in corpus:
            self.source.append(sentence.split()[0:-1])
            # We get from the first token till the second-last token
            self.target.append(sentence.split()[1:])
            # We get from the second token till the last token
        
        self.source_ids = self.mapping_seq(self.source, lang)
        self.target_ids = self.mapping_seq(self.target, lang)

    def __len__(self):
        """
        Returns the number of samples in the dataset.
        Returns:
            int: Number of samples in the dataset.
        """
        return len(self.source)

    def __getitem__(self,
                    idx: int
                    ) -> Dict[str, torch.Tensor]:
        """
        Retrieve a sample from the dataset by index.
        Args:
            idx (int): Index of the sample to retrieve.
        Returns:
            Dict[str, torch.Tensor]: Dictionary containing source and target tensors.
        """
        src= torch.LongTensor(self.source_ids[idx])
        trg = torch.LongTensor(self.target_ids[idx])
        sample = {'source': src, 'target': trg}
        return sample
    
    # Auxiliary methods
    
    def mapping_seq(self,
                    data: List[List[str]],
                    lang: Lang
                    ) -> List[List[int]]:
        """
        Map sequences of tokens to corresponding computed in Lang class.
        Args:
            data (List[List[str]]): List of token sequences.
            lang (Lang): Language object containing vocabulary mapping.
        Returns:
            List[List[int]]: List of sequences mapped to their corresponding token IDs.
        """
        res = []
        for seq in data:
            tmp_seq = []
            for x in seq:
                if x in lang.word2id:
                    tmp_seq.append(lang.word2id[x])
                else:
                    print('OOV found!')
                    print('You have to deal with that')
                    # PennTreeBank doesn't have OOV but "Trust is good, control is better!"
                    break
            res.append(tmp_seq)
        return res


def collate_fn(
        data: List[Dict[str, torch.Tensor]],
        pad_token: int
        ) -> Dict[str, torch.Tensor]:
    """
    Custom collate function to pad sequences in a batch.
    Args:
        data (List[Dict[str, torch.Tensor]]): List of samples from the dataset.
        pad_token (int): Token ID used for padding.
    Returns:
        Dict[str, torch.Tensor]: Dictionary containing padded source and target tensors,
            along with the number of tokens in the batch.
    """
    def merge(
            sequences: List[torch.Tensor]
            ) -> tuple[torch.Tensor, List[int]]:
        """
        Pad sequences to the maximum length in the batch.
        merge from batch * sent_len to batch * max_len 
        Args:
            sequences (List[torch.Tensor]): List of sequences to pad.
        Returns:
            tuple[torch.Tensor, List[int]]: Padded sequences and their original lengths.
        """
        lengths = [len(seq) for seq in sequences]
        max_len = 1 if max(lengths)==0 else max(lengths)
        # Pad token is zero in our case
        # So we create a matrix full of PAD_TOKEN (i.e. 0) with the shape 
        # batch_size X maximum length of a sequence
        padded_seqs = torch.LongTensor(len(sequences),max_len).fill_(pad_token)
        for i, seq in enumerate(sequences):
            end = lengths[i]
            padded_seqs[i, :end] = seq # We copy each sequence into the matrix
        padded_seqs = padded_seqs.detach()  # We remove these tensors from the computational graph
        return padded_seqs, lengths

    # Sort data by seq lengths

    data.sort(key=lambda x: len(x["source"]), reverse=True) 
    new_item = {}
    for key in data[0].keys():
        new_item[key] = [d[key] for d in data]

    source, _ = merge(new_item["source"])
    target, lengths = merge(new_item["target"])

    new_item["source"] = source.to(DEVICE)
    new_item["target"] = target.to(DEVICE)
    new_item["number_tokens"] = sum(lengths)
    return new_item


def init_weights(
        mat: torch.nn.Module
        ) -> None:
    """
    Initialize weights of the model using Xavier uniform for input-hidden weights,
    orthogonal for hidden-hidden weights, and uniform for linear layers.
    Args:
        mat (torch.nn.Module): Model whose weights need to be initialized.
    """
    for m in mat.modules():
        if type(m) in [torch.nn.GRU, torch.nn.LSTM, torch.nn.RNN]:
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
            if type(m) in [torch.nn.Linear]:
                torch.nn.init.uniform_(m.weight, -0.01, 0.01)
                if m.bias != None:
                    m.bias.data.fill_(0.01)

def nn_model_factory(
        lang: Lang,
        config: dict[str, Any]
        ) -> torch.nn.Module:
    """
    Build model based on configuration
    Args:
        lang (Lang): Language object containing vocabulary mapping.
        config (dict): Configuration dictionary
    Returns:
        torch.nn.Module: Configured model
    """
    vocab_len = len(lang.word2id)
    nn_type = config.get('fixed', {}).get('model_type', None)
    if nn_type == 'RNN':
        model = LM_RNN(
            emb_size=config['tunable']['emb_size'],
            hidden_size=config['tunable']['hid_size'],
            output_size=vocab_len,
            pad_index=lang.word2id["<pad>"],
            emb_dropout=config['tunable'].get('emb_dropout', 0.0),
            out_dropout=config['tunable'].get('out_dropout', 0.0),
            n_layers=config['tunable'].get('n_layers', 1)
        ).to(DEVICE)
    elif nn_type == 'LSTM':
        model = LM_LSTM(
            emb_size=config['tunable']['emb_size'],
            hidden_size=config['tunable']['hid_size'],
            output_size=vocab_len,
            pad_index=lang.word2id["<pad>"],
            emb_dropout=config['tunable'].get('emb_dropout', 0.0),
            out_dropout=config['tunable'].get('out_dropout', 0.0),
            n_layers=config['tunable'].get('n_layers', 1),
            weight_tying=config['tunable'].get('weight_tying', False),
            variational_dropout=config['tunable'].get('variational_dropout', False),
            var_dropout_rate=config['tunable'].get('var_dropout_rate', 0.0)
        ).to(DEVICE)
    else:
        raise ValueError(f"Unknown model type: {nn_type}")
    return model

def optimizer_factory(config, model) -> Union[torch.optim.Optimizer, NonMonotonicAvSGD]:
    opt_type = config['fixed'].get('optimizer_type', None)
    if opt_type == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=config['tunable']['lr'])
    elif opt_type == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=config['tunable']['lr'])
    else:
        raise ValueError(f"Unknown optimizer type: {opt_type}")
    opt_wrapper = config['fixed'].get('optimizer_wrapper', None)
    if opt_wrapper == 'NonMonotonicAvSGD':
        optimizer = NonMonotonicAvSGD(
            optimizer,
            logging_interval=config['tunable'].get('logging_interval', 1),
            non_monotone_interval=config['tunable'].get('non_monotone_interval', 5)
        )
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