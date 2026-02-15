"""Text pipeline config: preprocessing, feature extraction, contextual model, classifier."""
# Preprocessing
MAX_LENGTH = 32
VOCAB_SIZE = 10000  # for simple embedding; ignored if using pretrained tokenizer

# Contextual model (BiLSTM over embeddings)
TEXT_EMBED_DIM = 128
TEXT_HIDDEN = 128
TEXT_LAYERS = 2
DROPOUT = 0.3

# Pretrained option (set to None to use embedding + LSTM only)
PRETRAINED_NAME = "distilbert-base-uncased"  # or None

# Classifier
TEXT_CLS_HIDDEN = 64
BATCH_SIZE = 32
LR = 2e-5  # smaller for BERT; use 1e-3 for LSTM-only
EPOCHS = 10
SEED = 42
