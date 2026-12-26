"""BERT -> BiGRU -> Softmax sentiment classifier."""
import torch
from torch import nn

class BertBiGRU(nn.Module):
    def __init__(self, bert, hidden=128, classes=2, dropout=0.3):
        super().__init__()
        self.bert = bert
        self.gru = nn.GRU(bert.config.hidden_size, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden*2, classes)

    def forward(self, input_ids, attention_mask):
        x = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        lengths = attention_mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)  # h: (2, batch, hidden)
        return self.fc(self.drop(torch.cat((h[0], h[1]), dim=1)))  # logits; softmax at inference
