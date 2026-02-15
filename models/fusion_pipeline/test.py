"""
Evaluate fusion pipeline on test set.
Usage: python -m models.fusion_pipeline.test [--data_root PATH] [--checkpoint PATH]
"""
import argparse
import os
import sys
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data.dataset import load_tess_metadata, train_val_test_split
from data.loaders import FusionDataset
from models.fusion_pipeline.model import FusionPipeline
from models.fusion_pipeline import config as cfg
from data.dataset import EMOTION_NAMES


def collate_fusion(batch):
    mels, inps, attns, labs = zip(*batch)
    max_t = max(m.shape[0] for m in mels)
    padded_mel = [torch.nn.functional.pad(m, (0, 0, 0, max(0, max_t - m.shape[0]))) for m in mels]
    return torch.stack(padded_mel), torch.stack(inps), torch.stack(attns), torch.tensor(labs, dtype=torch.long)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/tess")
    p.add_argument("--checkpoint", default="models/fusion_pipeline/checkpoints/best.pt")
    p.add_argument("--batch_size", type=int, default=cfg.BATCH_SIZE)
    p.add_argument("--output_dir", default="Results")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    c = ckpt.get("config", {})

    from transformers import AutoTokenizer
    tokenizer_path = os.path.dirname(args.checkpoint)
    if os.path.exists(os.path.join(tokenizer_path, "tokenizer_config.json")):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(cfg.PRETRAINED_NAME)

    model = FusionPipeline(
        speech_input_dim=c.get("N_MELS", cfg.N_MELS),
        speech_hidden=c.get("SPEECH_HIDDEN", cfg.SPEECH_HIDDEN),
        speech_layers=c.get("SPEECH_LAYERS", cfg.SPEECH_LAYERS),
        use_bert=c.get("TEXT_USE_BERT", cfg.TEXT_USE_BERT),
        pretrained_name=c.get("PRETRAINED_NAME", cfg.PRETRAINED_NAME),
        fusion_hidden=c.get("FUSION_HIDDEN", cfg.FUSION_HIDDEN),
        cls_hidden=c.get("CLS_HIDDEN", cfg.CLS_HIDDEN),
        dropout=c.get("DROPOUT", cfg.DROPOUT),
    )
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    df = load_tess_metadata(args.data_root)
    df["text"] = "Say the word " + df["transcript"]
    _, _, test_df = train_val_test_split(df, seed=cfg.SEED)
    test_ds = FusionDataset(
        test_df["path"].tolist(),
        test_df["text"].tolist(),
        test_df["emotion"].tolist(),
        tokenizer,
        text_max_length=cfg.TEXT_MAX_LENGTH,
        sr=cfg.SR,
        max_dur=cfg.MAX_DUR,
        n_mels=cfg.N_MELS,
        n_fft=cfg.N_FFT,
        hop_length=cfg.HOP_LENGTH,
        trim_silence=cfg.TRIM_SILENCE,
    )
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fusion)

    all_pred, all_lab = [], []
    with torch.no_grad():
        for mel, inp, attn, lab in loader:
            mel = mel.to(device)
            inp, attn = inp.to(device), attn.to(device)
            logits = model(mel, inp, attn)
            pred = logits.argmax(1).cpu().numpy()
            all_pred.extend(pred)
            all_lab.extend(lab.numpy())

    acc = (torch.tensor(all_pred) == torch.tensor(all_lab)).float().mean().item()
    print("Fusion test accuracy:", acc)
    print(classification_report(all_lab, all_pred, target_names=EMOTION_NAMES, digits=4))
    print("Confusion matrix:\n", confusion_matrix(all_lab, all_pred))

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "fusion_accuracy.txt"), "w") as f:
        f.write(f"Fusion test accuracy: {acc:.4f}\n\n")
        f.write(classification_report(all_lab, all_pred, target_names=EMOTION_NAMES, digits=4))
        f.write("\nConfusion matrix:\n")
        f.write(str(confusion_matrix(all_lab, all_pred)))
    print(f"Results written to {args.output_dir}/fusion_accuracy.txt")


if __name__ == "__main__":
    main()
