import torch
import torch.nn as nn

class LM_RNN(nn.Module):
    def __init__(self,
                 emb_size: int,
                 hidden_size: int, 
                 output_size: int,
                 pad_index: int = 0,
                 out_dropout: float = 0.0,
                 emb_dropout: float = 0.0,
                 n_layers: int = 1
                 ) -> None:
        """
        A simple RNN based language model
        Args:
            emb_size (int): Size of the token embeddings
            hidden_size (int): Size of the RNN hidden layer
            output_size (int): Size of the output layer (vocabulary size)
            pad_index (int, optional): Index of the padding token. Defaults to 0.
            out_dropout (float, optional): Dropout rate after RNN layer. Defaults to 0.0.
            emb_dropout (float, optional): Dropout rate after embedding layer. Defaults to 0.0.
            n_layers (int, optional): Number of RNN layers. Defaults to 1.
        """
        super(LM_RNN, self).__init__()
        # Token ids to vectors, we will better see this in the next lab 
        self.embedding = nn.Embedding(output_size, emb_size, padding_idx=pad_index)
        self.emb_dropout = nn.Dropout(emb_dropout) if emb_dropout > 0.0 else nn.Identity()
        self.rnn = nn.RNN(emb_size, hidden_size, n_layers, bidirectional=False, batch_first=True)    
        self.pad_token = pad_index
        self.out_dropout = nn.Dropout(out_dropout) if out_dropout > 0.0 else nn.Identity()
        # Linear layer to project the hidden layer to our output space 
        self.output = nn.Linear(hidden_size, output_size)
        
    def forward(self,
                input_sequence: torch.Tensor
                ) -> torch.Tensor:
        """
        Given the input batch, it encodes it and returns the output logits
        Args:
            input_sequence (torch.Tensor): Tensor of shape (batch_size, seq_length)
                containing token ids
        Returns:
            torch.Tensor: Output logits of shape (batch_size, output_size, seq_length)"""
        emb = self.embedding(input_sequence)
        emb = self.emb_dropout(emb)
        rnn_out, _  = self.rnn(emb)
        rnn_out = self.out_dropout(rnn_out)
        output = self.output(rnn_out).permute(0,2,1)
        return output
    
class LM_LSTM(nn.Module):
    def __init__(
            self,
            emb_size: int,
            hidden_size: int,
            output_size: int,
            pad_index: int = 0, 
            emb_dropout: float = 0.0,
            out_dropout: float = 0.0,
            n_layers: int = 1, 
            weight_tying: bool = False,
            variational_dropout: bool = False,
            var_dropout_rate: float = 0.0
            )-> None:
        """
        An LSTM based language model with optional weight tying and variational dropout
        Args:
            emb_size (int): Size of the token embeddings
            hidden_size (int): Size of the LSTM hidden layer
            output_size (int): Size of the output layer (vocabulary size)
            pad_index (int, optional): Index of the padding token. Defaults to 0.
            emb_dropout (float, optional): Dropout rate after embedding layer. Defaults to 0.0.
            out_dropout (float, optional): Dropout rate after LSTM layer. Defaults to 0.0.
            n_layers (int, optional): Number of LSTM layers. Defaults to 1.
            weight_tying (bool, optional): Whether to tie weights between embedding and output layers.
                Defaults to False.
            variational_dropout (bool, optional): Whether to apply variational dropout. Defaults to False.
            var_dropout_rate (float, optional): Dropout rate for variational dropout. Defaults to 0.0.
        """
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
            
    def apply_variational_dropout(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply variational dropout - same mask across time steps
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_length, hidden_size)
        Returns:
            torch.Tensor: Tensor after applying variational dropout"""
        if not self.training or not self.variational_dropout:
            return x
        
        # Generate mask only if it doesn't exist or batch size changed
        self.var_dropout_mask = torch.bernoulli(
            torch.full((x.size(0), 1, x.size(2)), 1 - self.var_dropout_rate, device=x.device)
        ) / (1 - self.var_dropout_rate)
        
        return x * self.var_dropout_mask
        
    def forward(self, input_sequence: torch.Tensor) -> torch.Tensor:
        """
        Given the input batch, it encodes it, applies variational dropout if enabled,
        and returns the output logits
        Args:
            input_sequence (torch.Tensor): Tensor of shape (batch_size, seq_length)
                containing token ids
        Returns:
            torch.Tensor: Output logits of shape (batch_size, output_size, seq_length)
        """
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
        """Reset variational dropout mask - to be called between epochs"""
        self.var_dropout_mask = None