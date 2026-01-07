from typing import Tuple
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class ModelIAS_Modified(nn.Module):
    '''Model for intents and slots with bidirectionality and dropout'''

    def __init__(
            self,
            hid_size: int,
            out_slot: int,
            out_int: int,
            emb_size: int,
            vocab_len: int, 
            n_layer: int = 1,
            pad_index: int = 0,
            dropout_rate: float = 0.3
            ) -> None:
        """
        Initializes the ModelIAS_Modified with bidirectional LSTM and dropout.
        Args:
            hid_size: Hidden size of the LSTM.
            out_slot: Number of slot classes.
            out_int: Number of intent classes.
            emb_size: Size of the word embeddings.
            vocab_len: Size of the vocabulary.
            n_layer: Number of LSTM layers.
            pad_index: Index used for padding in the embeddings.
            dropout_rate: Dropout rate to apply after embeddings and LSTM layers.
        """
        super(ModelIAS_Modified, self).__init__()
        
        self.embedding = nn.Embedding(vocab_len, emb_size, padding_idx=pad_index)
        
        # Add bidirectionality
        self.utt_encoder = nn.LSTM(emb_size, hid_size, n_layer, bidirectional=True, batch_first=True)    
        
        # Adjust output layers for bidirectional LSTM (hidden size * 2)
        self.slot_out = nn.Linear(hid_size * 2, out_slot)
        self.intent_out = nn.Linear(hid_size * 2, out_int)
        
        # Dropout layer with configurable rate
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(
            self, 
        utterance: torch.Tensor,
        seq_lengths: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Embeds utterances, encodes them with a bidirectional LSTM, and predicts slots and intents.
        Args:
            utterance: Tensor of shape (batch_size, seq_len) containing word indices.
            seq_lengths: Tensor of shape (batch_size,) containing the lengths of each utterance.
        Returns:
            slots: Tensor of shape (batch_size, out_slot, seq_len) containing slot logits.
            intent: Tensor of shape (batch_size, out_int) containing intent logits.
        """
        # utterance.size() = batch_size X seq_len
        utt_emb = self.embedding(utterance) # utt_emb.size() = batch_size X seq_len X emb_size
        
        # Apply dropout to embeddings
        utt_emb = self.dropout(utt_emb)
        
        # pack_padded_sequence avoid computation over pad tokens reducing the computational cost
        packed_input = pack_padded_sequence(utt_emb, seq_lengths.cpu().numpy(), batch_first=True)
        
        # Process the batch with bidirectional LSTM
        packed_output, (last_hidden, cell) = self.utt_encoder(packed_input) 
       
        # Unpack the sequence
        utt_encoded, input_sizes = pad_packed_sequence(packed_output, batch_first=True)
        
        # Apply dropout to LSTM output
        utt_encoded = self.dropout(utt_encoded)
        
        forward_hidden = last_hidden[-2, :, :]  # Forward direction
        backward_hidden = last_hidden[-1, :, :] # Backward direction
        last_hidden = torch.cat((forward_hidden, backward_hidden), dim=1)
        
        # Apply dropout before final layers
        last_hidden = self.dropout(last_hidden)
        
        # Compute slot logits
        slots = self.slot_out(utt_encoded)
        # Compute intent logits
        intent = self.intent_out(last_hidden)
        
        # Slot size: batch_size, seq_len, classes 
        slots = slots.permute(0,2,1) # We need this for computing the loss
        # Slot size: batch_size, classes, seq_len
        return slots, intent