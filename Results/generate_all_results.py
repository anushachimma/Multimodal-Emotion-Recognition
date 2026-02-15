"""
Generate accuracy table for all 3 model variants and save to Results/.
Run from project root. Requires trained checkpoints and TESS data.
  python -m Results.generate_all_results --data_root data/tess
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import load_tess_metadata, train_val_test_split, EMOTION_NAMES
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Import models and loaders
from data.loaders import SpeechDataset, TextDataset, FusionDataset
from models.speech_pipeline.model import SpeechPipeline
from models.speech_pipeline import config as speech_cfg
from models.text_pipeline.model import TextPipeline
from models.text_pipeline import config as text_cfg
from models.fusion_pipeline.model import FusionPipeline
from models.fusion_pipeline import config as fusion_cfg


def collate_speech(batch):
    mels, labels = zip(*batch)
    max_t = max(m.shape[0] for m in mels)
    padded = [torch.nn.functional.pad(m, (0, 0, 0, max(0, max_t - m.shape[0]))) for m in mels]
    return torch.stack(padded), torch.tensor(labels, dtype=torch.long)


def collate_fusion(batch):
    mels, inps, attns, labs = zip(*batch)
    max_t = max(m.shape[0] for m in mels)
    padded_mel = [torch.nn.functional.pad(m, (0, 0, 0, max(0, max_t - m.shape[0]))) for m in mels]
    return torch.stack(padded_mel), torch.stack(inps), torch.stack(attns), torch.tensor(labs, dtype=torch.long)


def evaluate_speech(data_root, checkpoint_path, device, batch_size=32):
    ckpt = torch.load(checkpoint_path, map_location=device)
    c = ckpt.get("config", {})
    model = SpeechPipeline(
        input_dim=c.get("N_MELS", speech_cfg.N_MELS),
        temporal_hidden=c.get("SPEECH_HIDDEN", speech_cfg.SPEECH_HIDDEN),
        temporal_layers=c.get("SPEECH_LAYERS", speech_cfg.SPEECH_LAYERS),
        cls_hidden=c.get("SPEECH_CLS_HIDDEN", speech_cfg.SPEECH_CLS_HIDDEN),
        dropout=c.get("DROPOUT", speech_cfg.DROPOUT),
    )
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    df = load_tess_metadata(data_root)
    _, _, test_df = train_val_test_split(df, seed=speech_cfg.SEED)
    ds = SpeechDataset(
        test_df["path"].tolist(),
        test_df["emotion"].tolist(),
        sr=speech_cfg.SR,
        max_dur=speech_cfg.MAX_DUR,
        n_mels=speech_cfg.N_MELS,
        n_fft=speech_cfg.N_FFT,
        hop_length=speech_cfg.HOP_LENGTH,
        trim_silence=speech_cfg.TRIM_SILENCE,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_speech)
    preds, labels = [], []
    with torch.no_grad():
        for mel, lab in loader:
            mel = mel.to(device)
            out = model(mel)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(lab.numpy())
    return labels, preds


def evaluate_text(data_root, checkpoint_path, device, batch_size=32):
    from transformers import AutoTokenizer
    ckpt = torch.load(checkpoint_path, map_location=device)
    c = ckpt.get("config", {})
    use_bert = c.get("use_bert", True)
    tokenizer_path = os.path.dirname(checkpoint_path)
    if os.path.exists(os.path.join(tokenizer_path, "tokenizer_config.json")):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(text_cfg.PRETRAINED_NAME)

    if use_bert:
        model = TextPipeline(
            use_bert=True,
            pretrained_name=c.get("pretrained_name") or text_cfg.PRETRAINED_NAME,
            cls_hidden=c.get("TEXT_CLS_HIDDEN", text_cfg.TEXT_CLS_HIDDEN),
            dropout=c.get("DROPOUT", text_cfg.DROPOUT),
        )
    else:
        model = TextPipeline(
            use_bert=False,
            vocab_size=c.get("vocab_size", tokenizer.vocab_size),
            embed_dim=c.get("TEXT_EMBED_DIM", text_cfg.TEXT_EMBED_DIM),
            contextual_hidden=c.get("TEXT_HIDDEN", text_cfg.TEXT_HIDDEN),
            contextual_layers=c.get("TEXT_LAYERS", text_cfg.TEXT_LAYERS),
            cls_hidden=c.get("TEXT_CLS_HIDDEN", text_cfg.TEXT_CLS_HIDDEN),
            dropout=c.get("DROPOUT", text_cfg.DROPOUT),
        )
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    df = load_tess_metadata(data_root)
    df["text"] = "Say the word " + df["transcript"]
    _, _, test_df = train_val_test_split(df, seed=text_cfg.SEED)
    ds = TextDataset(test_df["text"].tolist(), test_df["emotion"].tolist(), tokenizer, max_length=text_cfg.MAX_LENGTH)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    preds, labels = [], []
    with torch.no_grad():
        for inp, attn, lab in loader:
            inp, attn = inp.to(device), attn.to(device)
            out = model(inp, attn)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(lab.numpy())
    return labels, preds


def evaluate_fusion(data_root, checkpoint_path, device, batch_size=24):
    from transformers import AutoTokenizer
    ckpt = torch.load(checkpoint_path, map_location=device)
    c = ckpt.get("config", {})
    tokenizer_path = os.path.dirname(checkpoint_path)
    if os.path.exists(os.path.join(tokenizer_path, "tokenizer_config.json")):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(fusion_cfg.PRETRAINED_NAME)

    model = FusionPipeline(
        speech_input_dim=c.get("N_MELS", fusion_cfg.N_MELS),
        speech_hidden=c.get("SPEECH_HIDDEN", fusion_cfg.SPEECH_HIDDEN),
        speech_layers=c.get("SPEECH_LAYERS", fusion_cfg.SPEECH_LAYERS),
        use_bert=c.get("TEXT_USE_BERT", fusion_cfg.TEXT_USE_BERT),
        pretrained_name=c.get("PRETRAINED_NAME", fusion_cfg.PRETRAINED_NAME),
        fusion_hidden=c.get("FUSION_HIDDEN", fusion_cfg.FUSION_HIDDEN),
        cls_hidden=c.get("CLS_HIDDEN", fusion_cfg.CLS_HIDDEN),
        dropout=c.get("DROPOUT", fusion_cfg.DROPOUT),
    )
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    df = load_tess_metadata(data_root)
    df["text"] = "Say the word " + df["transcript"]
    _, _, test_df = train_val_test_split(df, seed=fusion_cfg.SEED)
    ds = FusionDataset(
        test_df["path"].tolist(),
        test_df["text"].tolist(),
        test_df["emotion"].tolist(),
        tokenizer,
        text_max_length=fusion_cfg.TEXT_MAX_LENGTH,
        sr=fusion_cfg.SR,
        max_dur=fusion_cfg.MAX_DUR,
        n_mels=fusion_cfg.N_MELS,
        n_fft=fusion_cfg.N_FFT,
        hop_length=fusion_cfg.HOP_LENGTH,
        trim_silence=fusion_cfg.TRIM_SILENCE,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fusion)
    preds, labels = [], []
    with torch.no_grad():
        for mel, inp, attn, lab in loader:
            mel = mel.to(device)
            inp, attn = inp.to(device), attn.to(device)
            out = model(mel, inp, attn)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(lab.numpy())
    return labels, preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/tess")
    p.add_argument("--output_dir", default="Results")
    p.add_argument("--speech_ckpt", default="models/speech_pipeline/checkpoints/best.pt")
    p.add_argument("--text_ckpt", default="models/text_pipeline/checkpoints/best.pt")
    p.add_argument("--fusion_ckpt", default="models/fusion_pipeline/checkpoints/best.pt")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    results = []
    # Speech
    if os.path.exists(args.speech_ckpt):
        y_true, y_pred = evaluate_speech(args.data_root, args.speech_ckpt, device)
        acc = accuracy_score(y_true, y_pred)
        results.append(("Speech-only", acc, y_true, y_pred))
    else:
        results.append(("Speech-only", None, [], []))
    # Text
    if os.path.exists(args.text_ckpt):
        y_true, y_pred = evaluate_text(args.data_root, args.text_ckpt, device)
        acc = accuracy_score(y_true, y_pred)
        results.append(("Text-only", acc, y_true, y_pred))
    else:
        results.append(("Text-only", None, [], []))
    # Fusion
    if os.path.exists(args.fusion_ckpt):
        y_true, y_pred = evaluate_fusion(args.data_root, args.fusion_ckpt, device)
        acc = accuracy_score(y_true, y_pred)
        results.append(("Fusion (Speech+Text)", acc, y_true, y_pred))
    else:
        results.append(("Fusion (Speech+Text)", None, [], []))

    # Write combined accuracy table
    out_path = os.path.join(args.output_dir, "All_3_model_variants_accuracy_table.txt")
    with open(out_path, "w") as f:
        f.write("Model Variant\tTest Accuracy\n")
        f.write("-" * 40 + "\n")
        for name, acc, _, _ in results:
            f.write(f"{name}\t{acc:.4f}\n" if acc is not None else f"{name}\tN/A (no checkpoint)\n")
    print(f"Written {out_path}")


if __name__ == "__main__":
    main()
