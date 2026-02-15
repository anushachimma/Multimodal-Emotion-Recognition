"""
Multimodal pipeline: Speech branch (Preprocess -> Features -> Temporal) + Text branch (Preprocess -> Features -> Contextual)
-> Fusion -> Classifier.
"""
import torch
import torch.nn as nn
from typing import Optional, Tuple

from data.dataset import NUM_CLASSES

# Reuse temporal and contextual building blocks (same arch as unimodal)
from models.speech_pipeline.model import TemporalModel
from models.text_pipeline.model import ContextualModelBERT, ContextualModelLSTM

N_MELS = 40


class FusionModule(nn.Module):
    """Combine speech and text representations into a unified representation."""

    def __init__(self, speech_dim: int, text_dim: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(speech_dim + text_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.out_dim = hidden

    def forward(self, h_speech: torch.Tensor, h_text: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([h_speech, h_text], dim=1)
        return self.linear(combined)


class FusionClassifier(nn.Module):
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


class FusionPipeline(nn.Module):
    """Full multimodal pipeline with accessors for temporal, contextual, and fusion representations (for visualization)."""

    def __init__(
        self,
        # Speech
        speech_input_dim: int = N_MELS,
        speech_hidden: int = 128,
        speech_layers: int = 2,
        # Text
        use_bert: bool = True,
        pretrained_name: str = "distilbert-base-uncased",
        vocab_size: int = 10000,
        text_embed_dim: int = 128,
        text_hidden: int = 128,
        text_layers: int = 2,
        # Fusion & classifier
        fusion_hidden: int = 128,
        cls_hidden: int = 64,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.temporal = TemporalModel(speech_input_dim, speech_hidden, speech_layers, dropout)
        if use_bert:
            self.contextual = ContextualModelBERT(pretrained_name, dropout)
        else:
            self.contextual = ContextualModelLSTM(vocab_size, text_embed_dim, text_hidden, text_layers, dropout)
        self.fusion = FusionModule(self.temporal.out_dim, self.contextual.out_dim, fusion_hidden, dropout)
        self.classifier = FusionClassifier(self.fusion.out_dim, cls_hidden, num_classes, dropout)

    def forward(
        self,
        mel: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_speech = self.temporal(mel)
        h_text = self.contextual(input_ids, attention_mask)
        h_fused = self.fusion(h_speech, h_text)
        return self.classifier(h_fused)

    def get_temporal_representation(self, mel: torch.Tensor) -> torch.Tensor:
        return self.temporal(mel)

    def get_contextual_representation(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.contextual(input_ids, attention_mask)

    def get_fusion_representation(
        self,
        mel: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_speech = self.temporal(mel)
        h_text = self.contextual(input_ids, attention_mask)
        return self.fusion(h_speech, h_text)
