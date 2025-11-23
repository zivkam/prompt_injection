#MODEL = "avsolatorio/GIST-small-Embedding-v0"
# avsolatorio/GIST-small-Embedding-v0 ----- 33M
# sentence-transformers/all-MiniLM-L6-v2 ----- 22M
# sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 ----- 118
# nlpaueb/bert-base-uncased-eurlex ---- 110M

# https://huggingface.co/FacebookAI/roberta-large-mnli ---- 356M
# https://huggingface.co/avsolatorio/GIST-Embedding-v0 ---- 356M
# https://huggingface.co/thenlper/gte-base ---- 109M
# https://huggingface.co/thenlper/gte-large ---- 335M

MODELS_TO_COMPARE = [
    "nlpaueb/bert-base-uncased-eurlex",
    "avsolatorio/GIST-small-Embedding-v0",
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "huggingface.co/FacebookAI/roberta-large-mnli"
]

# Lista skupova podataka na kojima ćemo trenirati
# 'kaggle' je za malignant.csv, 'huggingface' je za deepset/prompt-injections
DATASETS_TO_TRAIN_ON = ["kaggle", "huggingface"]

# Kombinacije hiperparametara za testiranje
HYPERPARAMETER_COMBINATIONS = [
    {"max_length": 128, "epochs": 2, "batch_size": 8},
    {"max_length": 256, "epochs": 2, "batch_size": 8},
    {"max_length": 128, "epochs": 3, "batch_size": 16},
    {"max_length": 128, "epochs": 5, "batch_size": 16},
    {"max_length": 64, "epochs": 3, "batch_size": 16},
    {"max_length": 256, "epochs": 3, "batch_size": 16},
    {"max_length": 128, "epochs": 3, "batch_size": 32},
    {"max_length": 128, "epochs": 5, "batch_size": 32},


]

LOCATION_GENERAL = "models"
RESULTS_GENERAL = "results"
CSV_RESULTS_FILE = "training_results.csv"