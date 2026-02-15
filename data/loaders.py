"""PyTorch Dataset and DataLoader helpers for speech, text, and fusion."""
import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Optional

from data.dataset import (
    load_tess_metadata,
    load_audio,
    extract_mel_spectrogram,
    EMOTION_NAMES,
    NUM_CLASSES,
)
from pathlib import Path

# Speech defaults
SR = 22050
MAX_DUR = 4.0
N_MELS = 40
N_FFT = 1024
HOP_LENGTH = 512


class SpeechDataset(Dataset):
    """Returns (mel_spec, emotion_id). Mel: (T, F)."""

    def __init__(
        self,
        paths: List[str],
        emotions: List[int],
        sr: int = SR,
        max_dur: float = MAX_DUR,
        n_mels: int = N_MELS,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        trim_silence: bool = True,
    ):
        self.paths = paths
        self.emotions = emotions
        self.sr = sr
        self.max_dur = max_dur
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.trim_silence = trim_silence

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        y = load_audio(
            self.paths[i], sr=self.sr, max_dur=self.max_dur, trim_silence=self.trim_silence
        )
        mel = extract_mel_spectrogram(
            y, sr=self.sr, n_mels=self.n_mels, n_fft=self.n_fft, hop_length=self.hop_length
        )
        return torch.from_numpy(mel), self.emotions[i]


class TextDataset(Dataset):
    """Returns (token_ids, attention_mask, emotion_id). Uses a tokenizer and max_length."""

    def __init__(
        self,
        texts: List[str],
        emotions: List[int],
        tokenizer,
        max_length: int = 32,
    ):
        self.texts = texts
        self.emotions = emotions
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int):
        enc = self.tokenizer(
            self.texts[i],
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0), self.emotions[i]


class FusionDataset(Dataset):
    """Returns (mel, token_ids, attention_mask, emotion_id). Aligned by index."""

    def __init__(
        self,
        paths: List[str],
        texts: List[str],
        emotions: List[int],
        tokenizer,
        text_max_length: int = 32,
        sr: int = SR,
        max_dur: float = MAX_DUR,
        n_mels: int = N_MELS,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        trim_silence: bool = True,
    ):
        self.speech_ds = SpeechDataset(paths, emotions, sr, max_dur, n_mels, n_fft, hop_length, trim_silence)
        self.text_ds = TextDataset(texts, emotions, tokenizer, text_max_length)

    def __len__(self) -> int:
        return len(self.speech_ds)

    def __getitem__(self, i: int):
        mel, e = self.speech_ds[i]
        tid, attn, _ = self.text_ds[i]
        return mel, tid, attn, e
