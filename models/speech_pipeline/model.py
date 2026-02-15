"""
Speech pipeline: Preprocessing -> Feature extraction -> Temporal modelling -> Classifier.
- Features: log-mel spectrogram (time_steps x n_mels).
- Temporal: 2-layer BiLSTM.
- Classifier: FC layers.
"""
import torch
import torch.nn as nn
from typing import Tuple

from data.dataset import NUM_CLASSES

# Default feature dimensions (after mel extraction)
N_MELS = 40


class TemporalModel(nn.Module):
    """BiLSTM over time steps (learns emotional pattern over time)."""

    def __init__(self, input_dim: int = N_MELS, hidden: int = 128, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout
        )
        self.out_dim = hidden * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        out, (h_n, _) = self.lstm(x)
        # Use last time step of both directions
        return out[:, -1, :]  # (B, 2*hidden)


class SpeechClassifier(nn.Module):
    """Classifier head: representation -> emotion logits."""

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


class SpeechPipeline(nn.Module):
    """Full speech pipeline: feature input (B,T,F) -> temporal repr -> emotion logits. No preprocessing inside (done in dataset)."""

    def __init__(
        self,
        input_dim: int = N_MELS,
        temporal_hidden: int = 128,
        temporal_layers: int = 2,
        cls_hidden: int = 64,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.temporal = TemporalModel(input_dim, temporal_hidden, temporal_layers, dropout)
        self.classifier = SpeechClassifier(self.temporal.out_dim, cls_hidden, num_classes, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) log-mel
        h = self.temporal(x)
        return self.classifier(h)

    def get_temporal_representation(self, x: torch.Tensor) -> torch.Tensor:
        """Return (B, repr_dim) for visualization (e.g. t-SNE)."""
        return self.temporal(x)
