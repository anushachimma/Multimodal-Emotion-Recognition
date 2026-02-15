"""Fusion pipeline: speech + text branches, fusion, classifier."""
# Speech (same as speech_pipeline)
SR = 22050
MAX_DUR = 4.0
N_MELS = 40
N_FFT = 1024
HOP_LENGTH = 512
TRIM_SILENCE = True
SPEECH_HIDDEN = 128
SPEECH_LAYERS = 2

# Text
TEXT_MAX_LENGTH = 32
PRETRAINED_NAME = "distilbert-base-uncased"
TEXT_USE_BERT = True

# Fusion
FUSION_METHOD = "concat"  # concat | bilinear
FUSION_HIDDEN = 128

# Classifier
CLS_HIDDEN = 64
DROPOUT = 0.3
BATCH_SIZE = 24
LR = 1e-4
EPOCHS = 20
SEED = 42
