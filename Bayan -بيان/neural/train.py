import torch
from torch import nn

class BiLSTM(nn.Module):
    def __init__(self, vocab_count, class_count, embed=64, hidden=64, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_count, embed, padding_idx=0)
        self.lstm = nn.LSTM(embed, hidden, bidirectional=True, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden, class_count)
        )

    def forward(self, x, positions):
        contexts, _ = self.lstm(self.emb(x))
        return self.head(contexts[torch.arange(x.size(0), device=x.device), positions])

def restrict(logits, chars, allowed):
    valid = torch.zeros_like(logits, dtype=torch.bool)
    for i, ch in enumerate(chars):
        options = allowed.get(ch)
        if options:
            valid[i, options] = True
        else:
            valid[i, :] = True
    return logits.masked_fill(~valid, -1e4)
