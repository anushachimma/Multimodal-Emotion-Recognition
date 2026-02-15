"""
Evaluate text-only pipeline on test set.
Usage: python -m models.text_pipeline.test [--data_root PATH] [--checkpoint PATH]
"""
import argparse
import os
import sys
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data.dataset import load_tess_metadata, train_val_test_split
from data.loaders import TextDataset
from models.text_pipeline.model import TextPipeline
from models.text_pipeline import config as cfg
from data.dataset import EMOTION_NAMES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/tess")
    p.add_argument("--checkpoint", default="models/text_pipeline/checkpoints/best.pt")
    p.add_argument("--batch_size", type=int, default=cfg.BATCH_SIZE)
    p.add_argument("--output_dir", default="Results")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg_loaded = ckpt.get("config", {})

    use_bert = cfg_loaded.get("use_bert", True)
    if use_bert:
        from transformers import AutoTokenizer
        tokenizer_path = os.path.dirname(args.checkpoint)
        if os.path.exists(os.path.join(tokenizer_path, "tokenizer_config.json")):
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        else:
            tokenizer = AutoTokenizer.from_pretrained(cfg.PRETRAINED_NAME)
        model = TextPipeline(
            use_bert=True,
            pretrained_name=cfg_loaded.get("pretrained_name") or cfg.PRETRAINED_NAME,
            cls_hidden=cfg_loaded.get("TEXT_CLS_HIDDEN", cfg.TEXT_CLS_HIDDEN),
            dropout=cfg_loaded.get("DROPOUT", cfg.DROPOUT),
        )
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        model = TextPipeline(
            use_bert=False,
            vocab_size=cfg_loaded.get("vocab_size", tokenizer.vocab_size),
            embed_dim=cfg_loaded.get("TEXT_EMBED_DIM", cfg.TEXT_EMBED_DIM),
            contextual_hidden=cfg_loaded.get("TEXT_HIDDEN", cfg.TEXT_HIDDEN),
            contextual_layers=cfg_loaded.get("TEXT_LAYERS", cfg.TEXT_LAYERS),
            cls_hidden=cfg_loaded.get("TEXT_CLS_HIDDEN", cfg.TEXT_CLS_HIDDEN),
            dropout=cfg_loaded.get("DROPOUT", cfg.DROPOUT),
        )
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    df = load_tess_metadata(args.data_root)
    df["text"] = "Say the word " + df["transcript"]
    _, _, test_df = train_val_test_split(df, seed=cfg.SEED)
    test_ds = TextDataset(
        test_df["text"].tolist(),
        test_df["emotion"].tolist(),
        tokenizer,
        max_length=cfg.MAX_LENGTH,
    )
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    all_pred, all_lab = [], []
    with torch.no_grad():
        for inp, attn, lab in loader:
            inp, attn = inp.to(device), attn.to(device)
            logits = model(inp, attn)
            pred = logits.argmax(1).cpu().numpy()
            all_pred.extend(pred)
            all_lab.extend(lab.numpy())

    acc = (torch.tensor(all_pred) == torch.tensor(all_lab)).float().mean().item()
    print("Text-only test accuracy:", acc)
    print(classification_report(all_lab, all_pred, target_names=EMOTION_NAMES, digits=4))
    print("Confusion matrix:\n", confusion_matrix(all_lab, all_pred))

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "text_accuracy.txt"), "w") as f:
        f.write(f"Text-only test accuracy: {acc:.4f}\n\n")
        f.write(classification_report(all_lab, all_pred, target_names=EMOTION_NAMES, digits=4))
        f.write("\nConfusion matrix:\n")
        f.write(str(confusion_matrix(all_lab, all_pred)))
    print(f"Results written to {args.output_dir}/text_accuracy.txt")


if __name__ == "__main__":
    main()
