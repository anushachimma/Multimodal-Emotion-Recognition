"""
Evaluate speech-only pipeline on test set; output accuracy and per-class metrics.
Usage: python -m models.speech_pipeline.test [--data_root PATH] [--checkpoint PATH]
"""
import argparse
import os
import sys
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data.dataset import load_tess_metadata, train_val_test_split
from data.loaders import SpeechDataset
from models.speech_pipeline.model import SpeechPipeline
from models.speech_pipeline import config as cfg
from data.dataset import EMOTION_NAMES


def collate_speech(batch):
    mels, labels = zip(*batch)
    max_t = max(m.shape[0] for m in mels)
    padded = [torch.nn.functional.pad(m, (0, 0, 0, max(0, max_t - m.shape[0]))) for m in mels]
    return torch.stack(padded), torch.tensor(labels, dtype=torch.long)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/tess")
    p.add_argument("--checkpoint", default="models/speech_pipeline/checkpoints/best.pt")
    p.add_argument("--batch_size", type=int, default=cfg.BATCH_SIZE)
    p.add_argument("--output_dir", default="Results", help="Directory to save accuracy table")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    if "config" in ckpt:
        c = ckpt["config"]
        model = SpeechPipeline(
            input_dim=c.get("N_MELS", cfg.N_MELS),
            temporal_hidden=c.get("SPEECH_HIDDEN", cfg.SPEECH_HIDDEN),
            temporal_layers=c.get("SPEECH_LAYERS", cfg.SPEECH_LAYERS),
            cls_hidden=c.get("SPEECH_CLS_HIDDEN", cfg.SPEECH_CLS_HIDDEN),
            dropout=c.get("DROPOUT", cfg.DROPOUT),
        )
    else:
        model = SpeechPipeline()
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    df = load_tess_metadata(args.data_root)
    _, _, test_df = train_val_test_split(df, seed=cfg.SEED)
    test_ds = SpeechDataset(
        test_df["path"].tolist(),
        test_df["emotion"].tolist(),
        sr=cfg.SR,
        max_dur=cfg.MAX_DUR,
        n_mels=cfg.N_MELS,
        n_fft=cfg.N_FFT,
        hop_length=cfg.HOP_LENGTH,
        trim_silence=cfg.TRIM_SILENCE,
    )
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_speech)

    all_pred, all_lab = [], []
    with torch.no_grad():
        for mel, lab in loader:
            mel = mel.to(device)
            logits = model(mel)
            pred = logits.argmax(1).cpu().numpy()
            all_pred.extend(pred)
            all_lab.extend(lab.numpy())

    acc = (torch.tensor(all_pred) == torch.tensor(all_lab)).float().mean().item()
    print("Speech-only test accuracy:", acc)
    print(classification_report(all_lab, all_pred, target_names=EMOTION_NAMES, digits=4))
    print("Confusion matrix:\n", confusion_matrix(all_lab, all_pred))

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "speech_accuracy.txt"), "w") as f:
        f.write(f"Speech-only test accuracy: {acc:.4f}\n\n")
        f.write(classification_report(all_lab, all_pred, target_names=EMOTION_NAMES, digits=4))
        f.write("\nConfusion matrix:\n")
        f.write(str(confusion_matrix(all_lab, all_pred)))
    print(f"Results written to {args.output_dir}/speech_accuracy.txt")


if __name__ == "__main__":
    main()
