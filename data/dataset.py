"""
Toronto Emotional Speech Set (TESS) data loader.
Supports Kaggle layout: dataset_root / OAF_angry / OAF_back_angry.wav, etc.
Emotion from folder name; transcript (target word) from filename.
"""
import os
import re
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import librosa

# TESS emotions (folder names may vary)
EMOTION_MAP = {
    "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "happiness": 3,
    "pleasant_surprise": 4,
    "pleasant surprise": 4,
    "surprise": 4,
    "sad": 5,
    "sadness": 5,
    "neutral": 6,
}
EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "pleasant_surprise", "sadness", "neutral"]
NUM_CLASSES = len(EMOTION_NAMES)


def _norm_emotion(folder_name: str) -> Optional[int]:
    folder_lower = folder_name.lower().strip().replace(" ", "_")
    for key, idx in EMOTION_MAP.items():
        if key.replace(" ", "_") in folder_lower or folder_lower.endswith(key.replace(" ", "_")):
            return idx
    if "surprise" in folder_lower:
        return 4
    return None


def _word_from_filename(fname: str, emotion_str: str) -> str:
    """Extract target word from filename, e.g. OAF_back_angry.wav -> back."""
    base = Path(fname).stem
    # Pattern: prefix_word_emotion or prefix_word
    for em in ["angry", "disgust", "fear", "happy", "pleasant_surprise", "sadness", "neutral", "surprise"]:
        base = re.sub(r"_" + em + r"$", "", base, flags=re.I)
    parts = base.split("_")
    if len(parts) >= 2:
        return parts[1]  # e.g. OAF_back -> back
    if len(parts) == 1 and parts[0]:
        return parts[0]
    return "unknown"


def load_tess_metadata(data_root: str) -> pd.DataFrame:
    """Scan data_root for all .wav files and build a table with path, emotion, transcript."""
    data_root = Path(data_root)
    rows = []
    for root, _, files in os.walk(data_root):
        for f in files:
            if not f.lower().endswith(".wav"):
                continue
            path = Path(root) / f
            folder = path.parent.name
            emotion_idx = _norm_emotion(folder)
            if emotion_idx is None:
                continue
            word = _word_from_filename(f, folder)
            rows.append({"path": str(path), "emotion": emotion_idx, "transcript": word})
    return pd.DataFrame(rows)


def load_audio(path: str, sr: int = 22050, max_dur: float = 4.0, trim_silence: bool = True) -> np.ndarray:
    """Load mono audio, resample to sr, optionally trim silence, pad/crop to max_dur."""
    y, orig_sr = librosa.load(path, sr=None, mono=True)
    if orig_sr != sr:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr)
    if trim_silence:
        y, _ = librosa.effects.trim(y, top_db=25, frame_length=512, hop_length=128)
    max_len = int(sr * max_dur)
    if len(y) > max_len:
        y = y[:max_len]
    elif len(y) < max_len:
        y = np.pad(y, (0, max_len - len(y)), mode="constant", constant_values=0)
    return y.astype(np.float32)


def extract_mel_spectrogram(
    y: np.ndarray,
    sr: int = 22050,
    n_mels: int = 40,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> np.ndarray:
    """Extract log-mel spectrogram (time_steps x n_mels)."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float32).T  # (time, n_mels)


def train_val_test_split(
    df: pd.DataFrame, val_ratio: float = 0.1, test_ratio: float = 0.15, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified split by emotion."""
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(df, test_size=test_ratio, stratify=df["emotion"], random_state=seed)
    train_df, val_df = train_test_split(
        train_df, test_size=val_ratio / (1 - test_ratio), stratify=train_df["emotion"], random_state=seed
    )
    return train_df, val_df, test_df
