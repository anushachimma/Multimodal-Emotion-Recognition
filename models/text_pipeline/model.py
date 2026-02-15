"""
Text pipeline: Preprocessing -> Feature extraction (embeddings) -> Contextual modelling -> Classifier.
- Features: token embeddings (tokens x embed_dim).
- Contextual: BiLSTM or [CLS] from DistilBERT.
- Classifier: FC layers.
"""
import torch
import torch.nn as nn
from typing import Optional

from data.dataset import NUM_CLASSES


class ContextualModelLSTM(nn.Module):
    """BiLSTM over token embeddings (learns emotional meaning across tokens)."""

    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden: int = 128, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout
        )
        self.out_dim = hidden * 2

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # input_ids: (B, L)
        x = self.embed(input_ids)
        out, (h_n, _) = self.lstm(x)
        return out[:, -1, :]  # (B, 2*hidden)


class ContextualModelBERT(nn.Module):
    """Uses [CLS] output from a small transformer for contextual representation."""

    def __init__(self, pretrained_name: str = "distilbert-base-uncased", dropout: float = 0.3):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(pretrained_name)
        self.out_dim = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.dropout(out.last_hidden_state[:, 0, :])  # [CLS]


class TextClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, num_classes: int = NUM_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TextPipeline(nn.Module):
    """Full text pipeline. Use use_bert=True for DistilBERT, else LSTM over embeddings."""

    def __init__(
        self,
        use_bert: bool = True,
        pretrained_name: str = "distilbert-base-uncased",
        vocab_size: int = 10000,
        embed_dim: int = 128,
        contextual_hidden: int = 128,
        contextual_layers: int = 2,
        cls_hidden: int = 64,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.use_bert = use_bert
        if use_bert:
            self.contextual = ContextualModelBERT(pretrained_name, dropout)
        else:
            self.contextual = ContextualModelLSTM(vocab_size, embed_dim, contextual_hidden, contextual_layers, dropout)
        self.classifier = TextClassifier(self.contextual.out_dim, cls_hidden, num_classes, dropout)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.contextual(input_ids, attention_mask)
        return self.classifier(h)

    def get_contextual_representation(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.contextual(input_ids, attention_mask)
