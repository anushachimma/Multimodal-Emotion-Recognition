"""
Train multimodal (fusion) emotion recognition pipeline.
Usage: python -m models.fusion_pipeline.train [--data_root PATH] [--save_dir PATH]
"""
import argparse
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data.dataset import load_tess_metadata, train_val_test_split
from data.loaders import FusionDataset
from models.fusion_pipeline.model import FusionPipeline
from models.fusion_pipeline import config as cfg


def collate_fusion(batch):
    mels, inps, attns, labs = zip(*batch)
    max_t = max(m.shape[0] for m in mels)
    padded_mel = []
    for m in mels:
        if m.shape[0] < max_t:
            m = torch.nn.functional.pad(m, (0, 0, 0, max_t - m.shape[0]))
        padded_mel.append(m)
    return (
        torch.stack(padded_mel),
        torch.stack(inps),
        torch.stack(attns),
        torch.tensor(labs, dtype=torch.long),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/tess")
    p.add_argument("--save_dir", default="models/fusion_pipeline/checkpoints")
    p.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    p.add_argument("--batch_size", type=int, default=cfg.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=cfg.LR)
    args = p.parse_args()

    torch.manual_seed(cfg.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.PRETRAINED_NAME)

    df = load_tess_metadata(args.data_root)
    if len(df) == 0:
        raise FileNotFoundError(f"No data under {args.data_root}. Download TESS and set --data_root.")
    df["text"] = "Say the word " + df["transcript"]
    train_df, val_df, test_df = train_val_test_split(df, seed=cfg.SEED)

    train_ds = FusionDataset(
        train_df["path"].tolist(),
        train_df["text"].tolist(),
        train_df["emotion"].tolist(),
        tokenizer,
        text_max_length=cfg.TEXT_MAX_LENGTH,
        sr=cfg.SR,
        max_dur=cfg.MAX_DUR,
        n_mels=cfg.N_MELS,
        n_fft=cfg.N_FFT,
        hop_length=cfg.HOP_LENGTH,
        trim_silence=cfg.TRIM_SILENCE,
    )
    val_ds = FusionDataset(
        val_df["path"].tolist(),
        val_df["text"].tolist(),
        val_df["emotion"].tolist(),
        tokenizer,
        text_max_length=cfg.TEXT_MAX_LENGTH,
        sr=cfg.SR,
        max_dur=cfg.MAX_DUR,
        n_mels=cfg.N_MELS,
        n_fft=cfg.N_FFT,
        hop_length=cfg.HOP_LENGTH,
        trim_silence=cfg.TRIM_SILENCE,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fusion)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fusion)

    model = FusionPipeline(
        speech_input_dim=cfg.N_MELS,
        speech_hidden=cfg.SPEECH_HIDDEN,
        speech_layers=cfg.SPEECH_LAYERS,
        use_bert=cfg.TEXT_USE_BERT,
        pretrained_name=cfg.PRETRAINED_NAME,
        fusion_hidden=cfg.FUSION_HIDDEN,
        cls_hidden=cfg.CLS_HIDDEN,
        dropout=cfg.DROPOUT,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(args.save_dir, exist_ok=True)
    best_acc = 0.0

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for mel, inp, attn, lab in train_loader:
            mel = mel.to(device)
            inp, attn, lab = inp.to(device), attn.to(device), lab.to(device)
            opt.zero_grad()
            logits = model(mel, inp, attn)
            loss = criterion(logits, lab)
            loss.backward()
            opt.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for mel, inp, attn, lab in val_loader:
                mel = mel.to(device)
                inp, attn, lab = inp.to(device), attn.to(device), lab.to(device)
                logits = model(mel, inp, attn)
                pred = logits.argmax(1)
                correct += (pred == lab).sum().item()
                total += lab.size(0)
        val_acc = correct / total if total else 0
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "model": model.state_dict(),
                "config": {
                    "N_MELS": cfg.N_MELS, "SPEECH_HIDDEN": cfg.SPEECH_HIDDEN, "SPEECH_LAYERS": cfg.SPEECH_LAYERS,
                    "PRETRAINED_NAME": cfg.PRETRAINED_NAME, "TEXT_USE_BERT": cfg.TEXT_USE_BERT,
                    "FUSION_HIDDEN": cfg.FUSION_HIDDEN, "CLS_HIDDEN": cfg.CLS_HIDDEN, "DROPOUT": cfg.DROPOUT,
                },
            }, os.path.join(args.save_dir, "best.pt"))
            tokenizer.save_pretrained(args.save_dir)
        print(f"Epoch {epoch+1}/{args.epochs}  train_loss={train_loss:.4f}  val_acc={val_acc:.4f}  best={best_acc:.4f}")
    print(f"Best val accuracy: {best_acc:.4f}. Saved to {args.save_dir}/best.pt")


if __name__ == "__main__":
    main()
