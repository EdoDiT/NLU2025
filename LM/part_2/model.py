# Add the class of your model only
# Here is where you define the architecture of your model using pytorch
import torch
import torch.nn as nn

class LM_RNN(nn.Module):
    def __init__(self, emb_size, hidden_size, output_size, pad_index=0, out_dropout=0.0,
                 emb_dropout=0.0, n_layers=1):
        super(LM_RNN, self).__init__()
        # Token ids to vectors, we will better see this in the next lab 
        self.embedding = nn.Embedding(output_size, emb_size, padding_idx=pad_index)
        self.emb_dropout = nn.Dropout(emb_dropout) if emb_dropout > 0.0 else nn.Identity()
        self.rnn = nn.RNN(emb_size, hidden_size, n_layers, bidirectional=False, batch_first=True)    
        self.pad_token = pad_index
        self.out_dropout = nn.Dropout(out_dropout) if out_dropout > 0.0 else nn.Identity()
        # Linear layer to project the hidden layer to our output space 
        self.output = nn.Linear(hidden_size, output_size)
        
    def forward(self, input_sequence):
        emb = self.embedding(input_sequence)
        emb = self.emb_dropout(emb)
        rnn_out, _  = self.rnn(emb)
        rnn_out = self.out_dropout(rnn_out)
        output = self.output(rnn_out).permute(0,2,1)
        return output
    
class LM_LSTM(nn.Module):
    def __init__(self, emb_size, hidden_size, output_size, pad_index=0, 
                 emb_dropout=0.0, out_dropout=0.0, n_layers=1, 
                 weight_tying=False, variational_dropout=False, var_dropout_rate=0.0):
        super(LM_LSTM, self).__init__()
        
        self.embedding = nn.Embedding(output_size, emb_size, padding_idx=pad_index)
        self.emb_dropout = nn.Dropout(emb_dropout) if emb_dropout > 0.0 else nn.Identity()
        
        # Variational dropout setup
        self.variational_dropout = variational_dropout
        self.var_dropout_rate = var_dropout_rate
        self.var_dropout_mask = None
        
        self.lstm = nn.LSTM(emb_size, hidden_size, n_layers, bidirectional=False, batch_first=True)
        self.pad_token = pad_index
        self.out_dropout = nn.Dropout(out_dropout) if out_dropout > 0.0 else nn.Identity()
        
        # Output layer
        self.output = nn.Linear(hidden_size, output_size)
        
        # Weight tying: share embedding and output weights
        if weight_tying:
            if emb_size != hidden_size:
                raise ValueError("For weight tying, embedding size must equal hidden size")
            self.output.weight = self.embedding.weight
            
    def apply_variational_dropout(self, x):
        """Apply variational dropout - same mask across time steps"""
        if not self.training or not self.variational_dropout:
            return x
        
        # Generate mask only if it doesn't exist or batch size changed
        self.var_dropout_mask = torch.bernoulli(
            torch.full((x.size(0), 1, x.size(2)), 1 - self.var_dropout_rate, device=x.device)
        ) / (1 - self.var_dropout_rate)
        
        return x * self.var_dropout_mask
        
    def forward(self, input_sequence):
        emb = self.embedding(input_sequence)
        emb = self.emb_dropout(emb)
        
        lstm_out, _ = self.lstm(emb)
        
        # Apply variational dropout
        if self.variational_dropout:
            lstm_out = self.apply_variational_dropout(lstm_out)
            
        lstm_out = self.out_dropout(lstm_out)
        output = self.output(lstm_out).permute(0,2,1)
        return output
    
    def reset_variational_mask(self):
        """Reset variational dropout mask - call this between epochs"""
        self.var_dropout_mask = None