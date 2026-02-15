# Assignment 2: Multimodal Emotion Recognition

This project implements emotion recognition from **speech only**, **text only**, and **multimodal (speech + text)** using the Toronto Emotional Speech Set (TESS) dataset.

## Project Structure

```
project/
├── models/
│   ├── speech_pipeline/
│   │   ├── train.py
│   │   ├── test.py
│   │   ├── model.py
│   │   └── config.py
│   ├── text_pipeline/
│   │   ├── train.py
│   │   ├── test.py
│   │   ├── model.py
│   │   └── config.py
│   └── fusion_pipeline/
│       ├── train.py
│       ├── test.py
│       ├── model.py
│       └── config.py
├── data/
│   ├── dataset.py      # TESS loading, preprocessing, mel features
│   └── loaders.py       # PyTorch Datasets
├── Results/
│   ├── All_3_model_variants_accuracy_table.txt  # (generated)
│   ├── generate_all_results.py
│   ├── speech_accuracy.txt, text_accuracy.txt, fusion_accuracy.txt  # (generated)
│   └── plots/
│       ├── generate_cluster_plots.py
│       ├── tsne_temporal_speech.png
│       ├── tsne_contextual_text.png
│       └── tsne_fusion.png
├── README.md
└── requirements.txt
```

## Dataset: TESS (keep it inside the project)

- **Source:** [Toronto Emotional Speech Set (TESS)](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess) on Kaggle.
- **Content:** Speech samples with transcripts and emotion labels (7 classes: angry, disgust, fear, happy, pleasant surprise, sadness, neutral).

**Where to put the dataset so the project finds it:**

1. Download the zip from Kaggle and extract it.
2. You will get a folder like **"TESS Toronto emotional speech set data"** (with subfolders `OAF_angry`, `YAF_fear`, etc.).
3. **Option A (recommended):** Put that folder inside the project:
   - Rename it to **`tess`** and place it at **`project/data/tess`**  
   - So you have: `project/data/tess/OAF_angry/*.wav`, `project/data/tess/YAF_fear/*.wav`, etc.
4. **Option B:** Keep the original name and put it under **`project/data/`**  
   - So: `project/data/TESS Toronto emotional speech set data/OAF_angry/...`

The script will auto-detect the dataset in `data/tess`, `data/TESS Toronto emotional speech set data`, or `data/TESS`. To use a different path, run with `--data_root "your/path"`.

## Setup

1. **Install dependencies**

   ```bash
   cd c:\Users\a9966\OneDrive\Desktop\project
   pip install -r requirements.txt
   ```

2. **Put TESS in the project** (see "Dataset: TESS" above).  
   Example: extract the Kaggle zip and place the folder so you have **`project/data/tess/OAF_angry/`**, **`project/data/tess/YAF_fear/`**, etc.

---

## Run the whole project (one command)

From the project folder:

```bash
python run_all.py
```

This will: find the dataset in `data/tess` (or similar), **train** speech, text, and fusion models, **test** them, write the **accuracy table** to `Results/`, and generate **t-SNE plots** in `Results/plots/`.

- If the dataset is elsewhere:  
  `python run_all.py --data_root "C:\path\to\your\tess\folder"`
- Skip training (only test and generate results):  
  `python run_all.py --skip_train`
- Skip plots:  
  `python run_all.py --skip_plots`

## Training

From the **project root**:

```bash
# Speech-only
python -m models.speech_pipeline.train --data_root data/tess --save_dir models/speech_pipeline/checkpoints

# Text-only (uses DistilBERT by default)
python -m models.text_pipeline.train --data_root data/tess --save_dir models/text_pipeline/checkpoints

# Multimodal fusion
python -m models.fusion_pipeline.train --data_root data/tess --save_dir models/fusion_pipeline/checkpoints
```

## Testing

```bash
# Evaluate each pipeline and write accuracy + report to Results/
python -m models.speech_pipeline.test --data_root data/tess --checkpoint models/speech_pipeline/checkpoints/best.pt
python -m models.text_pipeline.test --data_root data/tess --checkpoint models/text_pipeline/checkpoints/best.pt
python -m models.fusion_pipeline.test --data_root data/tess --checkpoint models/fusion_pipeline/checkpoints/best.pt
```

## Results and Plots

- **Accuracy table (all 3 variants):**

  ```bash
  python Results/generate_all_results.py --data_root data/tess --output_dir Results
  ```

  Output: `Results/All_3_model_variants_accuracy_table.txt`.

- **Emotion cluster visualizations (t-SNE of temporal, contextual, fusion representations):**

  ```bash
  python Results/plots/generate_cluster_plots.py --data_root data/tess --plots_dir Results/plots
  ```

  Produces `tsne_temporal_speech.png`, `tsne_contextual_text.png`, `tsne_fusion.png` in `Results/plots/`.

- **PDF report (5–10 pages, with page numbers):**

  ```bash
  python Results/generate_report_pdf.py
  ```

  Output: `Results/Assignment2_Multimodal_Emotion_Recognition_Report.pdf`.  
  The report includes: Introduction, Objective, Dataset details, Model index (architecture table), Experiments & results (accuracy tables and per-model reports), Analysis (easiest/hardest emotions, when fusion helps, error analysis, cluster plots), and References.

## Architecture Summary (for Report)

- **Speech pipeline:** Preprocessing (resample, trim silence, fixed length) → Log-mel spectrogram (feature extraction) → BiLSTM (temporal modelling) → FC classifier.
- **Text pipeline:** Preprocessing (tokenize, max length) → Token embeddings / BERT (feature extraction) → Contextual modelling (BiLSTM or [CLS] from DistilBERT) → FC classifier.
- **Fusion pipeline:** Speech branch (same as above) + Text branch (same as above) → Fusion (concatenation + MLP) → FC classifier.

## Report Outline (Deliverables 2)

- **A. Architecture decisions:** For each block (preprocessing, feature extraction, temporal/contextual modelling, fusion, classifier), state the chosen architecture and justification.
- **B. Experiments:** Compare speech-only, text-only, and multimodal (accuracy tables and metrics).
- **C. Analysis:**
  - Which emotions are easiest/hardest to classify and why?
  - When does fusion help most?
  - Error analysis: 3–5 failure cases.
  - Visualize separability of emotion clusters using representations from the Temporal block, Contextual block, and Fusion block (use the generated t-SNE plots).

## License and Links

- Ensure your GitHub repo and any Drive links are **public** for evaluation.
- TESS: see [Kaggle](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess) and the [dataset description](https://tspace.library.utoronto.ca/handle/1807/24487).
