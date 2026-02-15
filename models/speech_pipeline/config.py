"""Speech pipeline config: preprocessing, feature extraction, temporal model, classifier."""
SR = 22050
MAX_DUR = 4.0
N_MELS = 40
N_FFT = 1024
HOP_LENGTH = 512
TRIM_SILENCE = True

# Temporal model (LSTM)
SPEECH_HIDDEN = 128
SPEECH_LAYERS = 2
DROPOUT = 0.3

# Classifier
SPEECH_CLS_HIDDEN = 64
BATCH_SIZE = 32
LR = 1e-3
EPOCHS = 30
SEED = 42
