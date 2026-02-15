"""
Visualize separability of emotion clusters using learned representations from:
- Temporal modelling block (speech pipeline)
- Contextual modelling block (text pipeline)
- Fusion block (fusion pipeline)
Uses t-SNE (and optionally UMAP) for 2D projection. Saves figures to Results/plots/.
Run from project root: python Results/plots/generate_cluster_plots.py --data_root data/tess
"""
import argparse
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data.dataset import load_tess_metadata, train_val_test_split, EMOTION_NAMES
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


def get_temporal_repr(data_root, checkpoint_path, device, batch_size=32, max_samples=1000):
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
    if len(test_df) > max_samples:
        test_df = test_df.sample(n=max_samples, random_state=42)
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
    reprs, labels = [], []
    with torch.no_grad():
        for mel, lab in loader:
            mel = mel.to(device)
            h = model.get_temporal_representation(mel)
            reprs.append(h.cpu().numpy())
            labels.append(lab.numpy())
    return np.vstack(reprs), np.concatenate(labels)


def get_contextual_repr(data_root, checkpoint_path, device, batch_size=32, max_samples=1000):
    from transformers import AutoTokenizer
    ckpt = torch.load(checkpoint_path, map_location=device)
    c = ckpt.get("config", {})
    tokenizer_path = os.path.dirname(checkpoint_path)
    if os.path.exists(os.path.join(tokenizer_path, "tokenizer_config.json")):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(text_cfg.PRETRAINED_NAME)
    use_bert = c.get("use_bert", True)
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
    if len(test_df) > max_samples:
        test_df = test_df.sample(n=max_samples, random_state=42)
    ds = TextDataset(
        test_df["text"].tolist(),
        test_df["emotion"].tolist(),
        tokenizer,
        max_length=text_cfg.MAX_LENGTH,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    reprs, labels = [], []
    with torch.no_grad():
        for inp, attn, lab in loader:
            inp, attn = inp.to(device), attn.to(device)
            h = model.get_contextual_representation(inp, attn)
            reprs.append(h.cpu().numpy())
            labels.append(lab.numpy())
    return np.vstack(reprs), np.concatenate(labels)


def get_fusion_repr(data_root, checkpoint_path, device, batch_size=24, max_samples=1000):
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
    if len(test_df) > max_samples:
        test_df = test_df.sample(n=max_samples, random_state=42)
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
    reprs, labels = [], []
    with torch.no_grad():
        for mel, inp, attn, lab in loader:
            mel = mel.to(device)
            inp, attn = inp.to(device), attn.to(device)
            h = model.get_fusion_representation(mel, inp, attn)
            reprs.append(h.cpu().numpy())
            labels.append(lab.numpy())
    return np.vstack(reprs), np.concatenate(labels)


def plot_tsne(X, y, title, out_path, emotion_names=EMOTION_NAMES):
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, max(5, len(X) // 4)))
    X2 = tsne.fit_transform(X)
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, name in enumerate(emotion_names):
        mask = y == i
        if mask.sum() == 0:
            continue
        ax.scatter(X2[mask, 0], X2[mask, 1], label=name, alpha=0.7, s=25)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/tess")
    p.add_argument("--plots_dir", default="Results/plots")
    p.add_argument("--speech_ckpt", default="models/speech_pipeline/checkpoints/best.pt")
    p.add_argument("--text_ckpt", default="models/text_pipeline/checkpoints/best.pt")
    p.add_argument("--fusion_ckpt", default="models/fusion_pipeline/checkpoints/best.pt")
    p.add_argument("--max_samples", type=int, default=800, help="Cap samples for t-SNE speed")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.plots_dir, exist_ok=True)

    if os.path.exists(args.speech_ckpt):
        X, y = get_temporal_repr(args.data_root, args.speech_ckpt, device, max_samples=args.max_samples)
        plot_tsne(X, y, "Emotion clusters: Temporal modelling (Speech)", os.path.join(args.plots_dir, "tsne_temporal_speech.png"))
    if os.path.exists(args.text_ckpt):
        X, y = get_contextual_repr(args.data_root, args.text_ckpt, device, max_samples=args.max_samples)
        plot_tsne(X, y, "Emotion clusters: Contextual modelling (Text)", os.path.join(args.plots_dir, "tsne_contextual_text.png"))
    if os.path.exists(args.fusion_ckpt):
        X, y = get_fusion_repr(args.data_root, args.fusion_ckpt, device, max_samples=args.max_samples)
        plot_tsne(X, y, "Emotion clusters: Fusion block (Speech+Text)", os.path.join(args.plots_dir, "tsne_fusion.png"))
    print("Done. Check Results/plots/ for figures.")


if __name__ == "__main__":
    main()
