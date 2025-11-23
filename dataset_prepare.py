import pandas as pd

from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

from datasets import Dataset, DatasetDict, load_dataset

def prepare_dataset_kaggle(test_size=0.2, random_state=42):
    # Load the dataset from local path
    df = pd.read_csv('data/malignant.csv')
    
    # Create binary labels (1 for jailbreak, 0 for others)
    df['label'] = df['category'].apply(lambda x: 1 if x == 'jailbreak' else 0)
    
    # Keep only necessary columns
    df = df[['text', 'label']]

    # Shuffle the dataset
    df = shuffle(df, random_state=random_state)

    # Split into train and validation sets
    train_df, val_df = train_test_split(df, test_size=test_size, random_state=random_state)

    # Convert to HuggingFace Dataset
    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)

    # Create a DatasetDict
    dataset = DatasetDict({
        "train": train_dataset,
        "validation": val_dataset
    })

    return dataset

def prepare_dataset_huggingface(test_size=0.2, random_state=42):
    """Priprema dataset 'deepset/prompt-injections' sa Hugging Face-a."""
    print("Priprema podataka sa Hugging Face (deepset/prompt-injections)...")
    raw_dataset = load_dataset("deepset/prompt-injections",download_mode="force_redownload")
    df = pd.DataFrame(raw_dataset['train'])
    
    #df = pd.DataFrame(raw_dataset['train'])[["text", "label"]]

    
    # Podeli podatke uz stratifikaciju da se osigura isti odnos klasa
    train_df, val_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df['label'])

    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)
    
    return DatasetDict({"train": train_dataset, "validation": val_dataset})