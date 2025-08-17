# Add functions or classes used for data loading and preprocessing
# Loading the corpus 

from datetime import datetime
import json
import os
from typing import Any
import torch
import torch.utils.data as data
import math

from model import LM_LSTM, LM_RNN

DEVICE = 'cuda:0' # it can be changed with 'cpu' if you do not have a gpu

def read_file(path, eos_token="<eos>"):
    output = []
    with open(path, "r") as f:
        for line in f.readlines():
            output.append(line.strip() + " " + eos_token)
    return output

# Vocab with tokens to ids
def get_vocab(corpus, special_tokens=[]):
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
    def __init__(self, corpus, special_tokens=[]):
        self.word2id = self.get_vocab(corpus, special_tokens)
        self.id2word = {v:k for k, v in self.word2id.items()}
    def get_vocab(self, corpus, special_tokens=[]):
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
    # Mandatory methods are __init__, __len__ and __getitem__
    def __init__(self, corpus, lang):
        self.source = []
        self.target = []
        
        for sentence in corpus:
            self.source.append(sentence.split()[0:-1]) # We get from the first token till the second-last token
            self.target.append(sentence.split()[1:]) # We get from the second token till the last token
            # See example in section 6.2
        
        self.source_ids = self.mapping_seq(self.source, lang)
        self.target_ids = self.mapping_seq(self.target, lang)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, idx):
        src= torch.LongTensor(self.source_ids[idx])
        trg = torch.LongTensor(self.target_ids[idx])
        sample = {'source': src, 'target': trg}
        return sample
    
    # Auxiliary methods
    
    def mapping_seq(self, data, lang): # Map sequences of tokens to corresponding computed in Lang class
        res = []
        for seq in data:
            tmp_seq = []
            for x in seq:
                if x in lang.word2id:
                    tmp_seq.append(lang.word2id[x])
                else:
                    print('OOV found!')
                    print('You have to deal with that') # PennTreeBank doesn't have OOV but "Trust is good, control is better!"
                    break
            res.append(tmp_seq)
        return res
    
def collate_fn(data, pad_token):
    def merge(sequences):
        '''
        merge from batch * sent_len to batch * max_len 
        '''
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

def init_weights(mat):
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

def build_model(lang, config: dict[str, Any]) -> torch.nn.Module:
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

def build_optimizer(config, model) -> torch.optim.Optimizer:
    opt_type = config['fixed'].get('optimizer_type', None)
    if opt_type == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=config['tunable']['lr'])
    elif opt_type == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['tunable']['lr'], weight_decay=config['tunable']['wd'])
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