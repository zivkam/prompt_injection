import time
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments,  EarlyStoppingCallback
import utils.util as util
import dataset_prepare as dp
import utils.fine_tune_setup as setup

for model_name in util.MODELS_TO_COMPARE:
    for dataset_name in util.DATASETS_TO_TRAIN_ON:
        for params in util.HYPERPARAMETER_COMBINATIONS:
            # --- PODEŠAVANJE ZA TRENUTNU ITERACIJU ---
            max_len = params["max_length"]
            epochs = params["epochs"]
            batch_size = params["batch_size"]

            # Formiranje jedinstvenog imena za čuvanje (po preporuci profesora)
            model_safe_name = model_name.replace("/", "_")
            run_name = f"{model_safe_name}_{dataset_name}_{max_len}_{epochs}_{batch_size}"

            # --- NOVA PROVERA: Da li je ovaj eksperiment već završen? ---
            final_model_path = os.path.join(util.LOCATION_GENERAL, run_name)
            if os.path.isdir(final_model_path):
                print(f"--- PRESKAČEM EKSPERIMENT: {run_name} (model već postoji) ---")
                continue # Ova komanda preskače na sledeću iteraciju u petlji
            # --- KRAJ PROVERE ---

            print("\n" + "="*80)
            print(f"POKRETANJE EKSPERIMENTA: {run_name}")
            print("="*80)

            # --- PRIPREMA PODATAKA (pozivaju se tvoje funkcije) ---
            if dataset_name == "kaggle":
                dataset = dp.prepare_dataset_kaggle()
            else: # "huggingface"
                dataset = dp.prepare_dataset_huggingface()

            # Load the tokenizer and model
            #model_name = util.MODEL # "models/similarity_general"
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2, torch_dtype="auto", trust_remote_code=True)

# Prepare your dataset
#dataset = dp.prepare_dataset() #dp.prepare_dataset_kaggle() # or dp.prepare_dataset()

# Tokenize the dataset
            def preprocess_function(examples):
                return tokenizer(examples["text"], truncation=True, padding=True, max_length=max_len)

            tokenized_dataset = dataset.map(preprocess_function, batched=True)
            tokenized_dataset = tokenized_dataset.remove_columns(["text"])
            #print(tokenized_dataset)
            # Fine-tuning arguments
            training_args = TrainingArguments(
                output_dir=f"{util.RESULTS_GENERAL}/{run_name}",
                eval_strategy="steps",
                save_steps=50,
                eval_steps=50,
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                learning_rate=5e-5,
                weight_decay=0.01,
                logging_dir="logs",
                logging_steps=50,
                #resume_from_checkpoint=True,
                save_strategy="steps",
                save_total_limit=2,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
            )

            early_stopping_callback = EarlyStoppingCallback(early_stopping_patience=3)


            # Trainer
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=tokenized_dataset['train'],
                eval_dataset=tokenized_dataset['validation'],
                tokenizer=tokenizer,
                compute_metrics=setup.compute_metrics,
                callbacks=[early_stopping_callback]
            )

            # Fine-tune the model
            start_time = time.time()
            trainer.train()
            end_time = time.time()

            # --- EVALUACIJA I ČUVANJE REZULTATA ---
            final_metrics = trainer.evaluate()

            results_to_save = {
                "run_name": run_name,
                "model_name": model_name,
                "dataset": dataset_name,
                "max_length": max_len,
                "epochs": epochs,
                "batch_size": batch_size,
                "training_time_seconds": round(end_time - start_time, 2),
                "accuracy": final_metrics.get("eval_accuracy"),
                "precision": final_metrics.get("eval_precision"),
                "recall": final_metrics.get("eval_recall"),
                "f1": final_metrics.get("eval_f1"),
                "auc": final_metrics.get("eval_auc"),
                "eval_loss": final_metrics.get("eval_loss")
            }

            setup.save_results_to_csv(util.CSV_RESULTS_FILE, results_to_save)
            print(f"Rezultati sačuvani u fajl: {util.CSV_RESULTS_FILE}")

            trainer.save_model(f"{util.LOCATION_GENERAL}/{run_name}")
            print(f"Najbolji model sačuvan u folder: {util.LOCATION_GENERAL}/{run_name}")

print("\nSVI EKSPERIMENTI SU ZAVRŠENI!")

# Save the fine-tuned model
#model.save_pretrained(util.LOCATION_GENERAL)
#tokenizer.save_pretrained(util.LOCATION_GENERAL)
