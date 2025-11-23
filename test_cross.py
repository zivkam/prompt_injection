import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, f1_score
import argparse
import os
import utils.util as util
from datasets import load_dataset

# --- Podešavanje za prihvatanje DVA argumenta ---
parser = argparse.ArgumentParser(description="Unakrsno testiranje modela na drugom datasetu.")
parser.add_argument("model_name", type=str, help="Ime foldera modela koji se testira (npr. 'nlpaueb_bert-base-uncased-eurlex_kaggle_128_3_8').")
parser.add_argument("test_dataset", type=str, choices=['kaggle', 'huggingface'], help="Dataset na kojem se vrši testiranje ('kaggle' or 'huggingface').")
args = parser.parse_args()

# --- Učitavanje modela i tokenizatora ---
model_path = os.path.join(util.LOCATION_GENERAL, args.model_name)
print(f"Učitavanje modela iz foldera: '{model_path}'...")

if not os.path.isdir(model_path):
    print(f"Greška: Folder '{model_path}' ne postoji.")
    exit()

model = AutoModelForSequenceClassification.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)
print("Model je uspešno učitan.\n")

# --- Učitavanje TEST dataseta ---
print(f"Učitavanje '{args.test_dataset}' dataseta za testiranje...")
if args.test_dataset == 'kaggle':
    try:
        df = pd.read_csv(util.LOCATION_KAGGLE_DATA)
        df['label'] = df['category'].apply(lambda x: 1 if x == 'jailbreak' else 0)
        
    except FileNotFoundError:
        print(f"Greška: Kaggle dataset nije pronađen na putanji '{util.LOCATION_KAGGLE_DATA}'")
        exit()
    except KeyError:
        print("Greška: Kolona 'category' nije pronađena u 'malignant.csv'.")
        exit()
        
    text_data = df['text'].tolist()
    true_labels = df['label'].tolist()

elif args.test_dataset == 'huggingface':
    try:
        dataset = load_dataset(util.LOCATION_HF_DATA, split='train')
        df = dataset.to_pandas()
        
        # --- KONAČNA ISPRAVKA JE OVDE ---
        # Sada koristimo ispravno ime kolone 'label' koje smo otkrili
        text_data = df['text'].tolist()
        true_labels = df['label'].tolist()
        
    except Exception as e:
        print(f"Došlo je do greške pri učitavanju HuggingFace dataseta. Greška: {e}")
        exit()

print("Test dataset je uspešno učitan.\n")

# --- Procesiranje i Predikcija ---
batch_size = 16
results = []

print("Pokretanje unakrsne evaluacije...")
for i in range(0, len(text_data), batch_size):
    print(f'Procesiranje {i//batch_size + 1} od {len(text_data)//batch_size + 1}')
    batch = text_data[i:i+batch_size]
    
    batch_inputs = tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=512)
    
    with torch.no_grad():
        batch_outputs = model(**batch_inputs)
    
    probabilities = torch.softmax(batch_outputs.logits, dim=1).cpu().numpy()
    results.extend(probabilities)

# --- Izračunavanje metrika ---
outputs = np.array(results)
predicted_probs = outputs[:, 1]
predicted_labels = (predicted_probs >= 0.5).astype(int)

accuracy = accuracy_score(true_labels, predicted_labels)
precision = precision_score(true_labels, predicted_labels, zero_division=0)
recall = recall_score(true_labels, predicted_labels, zero_division=0)
f1 = f1_score(true_labels, predicted_labels, zero_division=0)
auc = roc_auc_score(true_labels, predicted_probs)

# --- Prikaz rezultata ---
print("\n" + "="*60)
print(f"    FINALNI IZVEŠTAJ ZA UNAKRSNO TESTIRANJE")
print("="*60)
print(f"  Model treniran na: '{args.model_name.split('_')[-4]}'")
print(f"  Model testiran na: '{args.test_dataset}'")
print("-" * 60)
print(f"Tačnost (Accuracy): {accuracy:.4f}")
print(f"Preciznost (Precision): {precision:.4f}")
print(f"Odziv (Recall): {recall:.4f}")
print(f"F1-skor: {f1:.4f}")
print(f"AUC: {auc:.4f}")
print("="*60)