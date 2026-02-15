"""
Train text-only emotion recognition pipeline.
Usage: python -m models.text_pipeline.train [--data_root PATH] [--save_dir PATH]
"""
import argparse
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data.dataset import load_tess_metadata, train_val_test_split
from data.loaders import TextDataset
from models.text_pipeline.model import TextPipeline
from models.text_pipeline import config as cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/tess")
    p.add_argument("--save_dir", default="models/text_pipeline/checkpoints")
    p.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    p.add_argument("--batch_size", type=int, default=cfg.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=cfg.LR)
    p.add_argument("--use_bert", action="store_true", default=True, help="Use DistilBERT (default)")
    p.add_argument("--no_bert", action="store_true", help="Use LSTM over embeddings only")
    args = p.parse_args()
    use_bert = args.use_bert and not args.no_bert

    torch.manual_seed(cfg.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tokenizer
    if use_bert:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg.PRETRAINED_NAME)
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")  # for vocab; we only use tokenizer

    df = load_tess_metadata(args.data_root)
    if len(df) == 0:
        raise FileNotFoundError(f"No data under {args.data_root}. Download TESS and set --data_root.")
    # Transcript: use "Say the word X" for richer context
    df["text"] = "Say the word " + df["transcript"]
    train_df, val_df, test_df = train_val_test_split(df, seed=cfg.SEED)

    train_ds = TextDataset(
        train_df["text"].tolist(),
        train_df["emotion"].tolist(),
        tokenizer,
        max_length=cfg.MAX_LENGTH,
    )
    val_ds = TextDataset(
        val_df["text"].tolist(),
        val_df["emotion"].tolist(),
        tokenizer,
        max_length=cfg.MAX_LENGTH,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    if use_bert:
        model = TextPipeline(
            use_bert=True,
            pretrained_name=cfg.PRETRAINED_NAME,
            cls_hidden=cfg.TEXT_CLS_HIDDEN,
            dropout=cfg.DROPOUT,
        )
    else:
        model = TextPipeline(
            use_bert=False,
            vocab_size=tokenizer.vocab_size,
            embed_dim=cfg.TEXT_EMBED_DIM,
            contextual_hidden=cfg.TEXT_HIDDEN,
            contextual_layers=cfg.TEXT_LAYERS,
            cls_hidden=cfg.TEXT_CLS_HIDDEN,
            dropout=cfg.DROPOUT,
        )
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(args.save_dir, exist_ok=True)
    best_acc = 0.0

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for inp, attn, lab in train_loader:
            inp, attn, lab = inp.to(device), attn.to(device), lab.to(device)
            opt.zero_grad()
            logits = model(inp, attn)
            loss = criterion(logits, lab)
            loss.backward()
            opt.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for inp, attn, lab in val_loader:
                inp, attn, lab = inp.to(device), attn.to(device), lab.to(device)
                logits = model(inp, attn)
                pred = logits.argmax(1)
                correct += (pred == lab).sum().item()
                total += lab.size(0)
        val_acc = correct / total if total else 0
        if val_acc > best_acc:
            best_acc = val_acc
            c = {
                "use_bert": use_bert,
                "pretrained_name": cfg.PRETRAINED_NAME if use_bert else None,
                "TEXT_CLS_HIDDEN": cfg.TEXT_CLS_HIDDEN,
                "DROPOUT": cfg.DROPOUT,
                "TEXT_EMBED_DIM": getattr(cfg, "TEXT_EMBED_DIM", 128),
                "TEXT_HIDDEN": getattr(cfg, "TEXT_HIDDEN", 128),
                "TEXT_LAYERS": getattr(cfg, "TEXT_LAYERS", 2),
                "vocab_size": tokenizer.vocab_size if not use_bert else None,
            }
            torch.save({"model": model.state_dict(), "config": c}, os.path.join(args.save_dir, "best.pt"))
            if use_bert:
                tokenizer.save_pretrained(args.save_dir)
        print(f"Epoch {epoch+1}/{args.epochs}  train_loss={train_loss:.4f}  val_acc={val_acc:.4f}  best={best_acc:.4f}")
    print(f"Best val accuracy: {best_acc:.4f}. Saved to {args.save_dir}/best.pt")


if __name__ == "__main__":
    main()
