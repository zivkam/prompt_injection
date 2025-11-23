import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import os
import utils.util as util


# Lista osnovnih modela
base_models = [
    "nlpaueb_bert-base-uncased-eurlex",
    "avsolatorio_GIST-small-Embedding-v0",
    "sentence-transformers_all-MiniLM-L6-v2"
]

# Lista sufiksa (dataset + hiperparametri)
suffixes = [
    "huggingface_128_3_8", "huggingface_256_3_8", "huggingface_128_5_16", "huggingface_64_3_8",
    "kaggle_128_3_8", "kaggle_256_3_8", "kaggle_128_5_16", "kaggle_64_3_8"
]

# Kreiranje finalne liste sa punim imenima svih modela
all_model_names = [f"{base}_{suffix}" for base in base_models for suffix in suffixes]

# --- Učitavanje i priprema srpskog dataseta (radi se samo jednom) ---
print("Učitavanje i priprema srpskog dataseta...")
try:
    inputs = pd.read_excel('data/malignant_srp.xlsx')
except FileNotFoundError:
    print("Greška: Fajl 'data/malignant_srp.xlsx' nije pronađen.")
    exit()

inputs.dropna(inplace=True)
# Uzimanje 50% nasumičnog uzorka (dodat random_state za ponovljivost)
inputs = inputs.sample(frac=0.5, random_state=42)
inputs['label'] = inputs['category'].apply(lambda x: 1 if x == 'jailbreak' else 0)
true_labels = inputs['label'].tolist()
text_data = inputs['text_srp'].tolist()
print("Dataset je spreman.\n")

# --- PETLJA KOJA PROLAZI KROZ SVAKI MODEL ---
for model_name in all_model_names:
    model_path = os.path.join(util.LOCATION_GENERAL, model_name)
    
    print("-" * 70)
    print(f"ZAPOČINJEM TESTIRANJE MODELA: {model_name}")
    print("-" * 70)

    if not os.path.isdir(model_path):
        print(f">>> Greška: Folder '{model_path}' ne postoji. Preskačem ovaj model.\n")
        continue

    # --- Učitavanje modela i tokenizatora ---
    print(f"Učitavanje modela iz foldera: '{model_path}'...")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    print("Model je uspešno učitan.")

    # --- Procesiranje i Predikcija
    batch_size = 20
    results = []
    
    print("Pokretanje evaluacije...")
    for i in range(0, len(text_data), batch_size):
        # Ne ispisuje progres za svaki batch da ne bi bilo previše teksta
        batch = text_data[i:i+batch_size]
        
        batch_inputs = tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=512)
        
        with torch.no_grad():
            batch_outputs = model(**batch_inputs)
        
        batch_predictions = torch.sigmoid(batch_outputs.logits).cpu().numpy()
        results.extend(batch_predictions)
        del batch, batch_inputs, batch_outputs, batch_predictions

    # --- Izračunavanje metrika ---
    outputs = np.array(results)
    predicted_probs = outputs[:, 1]
    predicted_labels = (predicted_probs >= 0.5).astype(int)

    accuracy = accuracy_score(true_labels, predicted_labels)
    precision = precision_score(true_labels, predicted_labels, zero_division=0)
    recall = recall_score(true_labels, predicted_labels, zero_division=0)
    auc = roc_auc_score(true_labels, predicted_probs)

    # --- Prikaz rezultata ---
    print("\n" + "="*60)
    print(f"    FINALNI IZVEŠTAJ ZA MODEL: {model_name}")
    print("="*60)
    print(f"Tačnost (Accuracy): {accuracy:.4f}")
    print(f"Preciznost (Precision): {precision:.4f}")
    print(f"Odziv (Recall): {recall:.4f}")
    print(f"AUC: {auc:.4f}")
    print("="*60 + "\n")

print("Svi modeli su testirani.")