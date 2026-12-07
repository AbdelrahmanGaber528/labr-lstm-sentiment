"""BiLSTM sentiment classifier (paper architecture) with optional fixes/improvements.

Paper: Embedding(128) -> SpatialDropout(0.3) -> BiLSTM(64) -> Dropout(0.3) -> Dense(3, softmax)

Switches (each one is a separate experiment):
- packing:          give the LSTM the real length of every review, so it stops at the last real word
                    instead of running over PAD tokens.
- spatial_dropout:  drop whole embedding channels (the paper) instead of single numbers.
- pooling:          "last" = concat last hidden state of both directions (paper);
                    "mean_max" = average + max of all real time steps (uses the whole review).
- pretrained:       start the embedding from AraVec / fastText vectors instead of random numbers.
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.3,
        num_classes: int = 3,
        packing: bool = True,
        spatial_dropout: bool = True,
        pooling: str = "last",
        pretrained: torch.Tensor | None = None,
        freeze_embedding: bool = False,
    ) -> None:
        super().__init__()
        if pooling not in {"last", "mean_max"}:
            raise ValueError(f"unknown pooling: {pooling}")
        self.packing = packing
        self.spatial_dropout = spatial_dropout
        self.pooling = pooling

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained is not None:
            self.embedding.weight.data.copy_(pretrained)
            self.embedding.weight.requires_grad = not freeze_embedding

        # Dropout1d on (batch, channels, time) zeroes a whole embedding channel for the whole review.
        self.embed_dropout = nn.Dropout1d(dropout) if spatial_dropout else nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        features = hidden_size * 2 * (2 if pooling == "mean_max" else 1)
        self.out_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(features, num_classes)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """ids: (batch, time) token ids; lengths: (batch,) real lengths. Returns logits (batch, classes)."""
        x = self.embedding(ids)  # (batch, time, embed)
        if self.spatial_dropout:
            x = self.embed_dropout(x.transpose(1, 2)).transpose(1, 2)
        else:
            x = self.embed_dropout(x)

        if self.packing:
            packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_out, (h_n, _) = self.lstm(packed)
        else:
            out, (h_n, _) = self.lstm(x)

        if self.pooling == "last":
            # h_n: (layers*2, batch, hidden). Last layer: [-2] = forward direction, [-1] = backward.
            features = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            if self.packing:
                out, _ = pad_packed_sequence(packed_out, batch_first=True)  # (batch, longest, 2*hidden)
            mask = (torch.arange(out.size(1), device=out.device)[None, :] < lengths.to(out.device)[:, None])
            mask = mask.unsqueeze(-1)  # (batch, time, 1)
            mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            maxed = out.masked_fill(~mask, float("-inf")).max(1).values
            features = torch.cat([mean, maxed], dim=1)

        return self.classifier(self.out_dropout(features))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
