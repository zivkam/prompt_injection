#import utils.util as util

#from transformers import AutoTokenizer
import csv
import os
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

import numpy as np
#import evaluate

# Load the tokenizer
#tokenizer = AutoTokenizer.from_pretrained(util.MODEL)

#def tokenize_function(examples):
#    return tokenizer(examples["text"], padding="max_length", truncation=True)

# Calculate the accuracy score based on the predictions of the model
#metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    if len(np.unique(labels))>1:
        probabilities = np.exp(logits) / np.sum(np.exp(logits), axis=-1, keepdims=True)
        auc = roc_auc_score(labels, probabilities[:, 1])
    else:
        auc= 0.5
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average="weighted")
    recall = recall_score(labels, predictions, average="weighted")
    f1 = f1_score(labels, predictions, average="weighted", zero_division=0) # DODATO: F1 skor
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1, "auc": auc}

#funkcija za cuvanje rezultata modela u CSV fajl
def save_results_to_csv(filepath, results_dict):
    """Ova nova funkcija dodaje jedan red sa rezultatima u CSV fajl."""
    file_exists = os.path.isfile(filepath)
    with open(filepath, mode='a', newline='', encoding='utf-8') as csv_file:
        fieldnames = results_dict.keys()
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(results_dict)