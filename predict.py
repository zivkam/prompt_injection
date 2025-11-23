from itertools import product
from joblib import load

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def transform_text_to_array(input_text):
    result = []
    
    classes = input_text.split('.')
    for class_entry in classes:
        if ':' in class_entry: 
            class_label, items = class_entry.split(':', 1)
            items = [item.strip() for item in items.split(';') if item.strip()]
            result.extend([f"{class_label.strip()}: {item}" for item in items])
    return result

def generate_combinations(list1, list2):
    combinations = [[item1, item2] for item1, item2 in product(list1, list2)]
    return combinations

class SimilarityPredictor:
    def __init__(self, model_name, checkpoint_path, label_encoder_path):
        self.model_name = model_name
        self.checkpoint_path = checkpoint_path
        self.label_encoder_path = label_encoder_path
        # self.device = torch.device("cuda")
        
        # Load the tokenizer and model
        self.model = AutoModelForSequenceClassification.from_pretrained(self.checkpoint_path, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, device = 'cuda')

        # self.model = self.model.to('cuda')
        self.model.eval()  # Set the model to evaluation mode
        
        # Load label encoder
        self.label_encoder = load(self.label_encoder_path)

    def predict_outcome(self, good_1, good_2, return_all=False):
        text_1 = transform_text_to_array(good_1)
        text_2 = transform_text_to_array(good_2)

        texts = generate_combinations(text_1, text_2)

        text1 = [pair[0] for pair in texts]
        text2 = [pair[1] for pair in texts]

        inputs = self.tokenizer(text1, text2, return_tensors="pt", truncation=True, padding=True)
        # inputs = {key: value.to(self.device) for key, value in inputs.items()}
        outputs = self.model(**inputs)

        if return_all:
            outputs = torch.softmax(outputs.logits, dim=-1).cpu().detach().numpy()
            results = [
                {
                    "Text 1": texts[0],
                    "Text 2": texts[1],
                    "Class": dict(zip(self.label_encoder.classes_, sample_outputs))
                }
                for texts, sample_outputs in zip(texts, outputs)
            ]
            return results
        
        else:
            predicted_class = torch.argmax(outputs.logits, dim=1).cpu().detach().numpy()
            predicted_class = self.label_encoder.inverse_transform(predicted_class)
            predicted_proba = torch.max(torch.softmax(outputs.logits, dim=-1), dim=1)[0].cpu().detach().numpy()

            results = [
                {
                    "Text 1": text_pair[0],
                    "Text 2": text_pair[1],
                    "Class": {predicted_cls: proba}
                }
                for text_pair, predicted_cls, proba in zip(texts, predicted_class, predicted_proba)
            ]

            return results
        
class ReasoningPredictor:
    def __init__(self, model_name, checkpoint_path, label_encoder_path):
        self.model_name = model_name
        self.checkpoint_path = checkpoint_path
        self.label_encoder_path = label_encoder_path
        # self.device = torch.device("cuda")
        
        # Load the tokenizer and model
        self.model = AutoModelForSequenceClassification.from_pretrained(self.checkpoint_path, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, device = 'cuda')

        # self.model = self.model.to('cuda')
        self.model.eval()  # Set the model to evaluation mode
        
        # Load label encoder
        self.label_encoder = load(self.label_encoder_path)

    def predict_outcome(self, good_1, good_2, return_all=False):
        text_1 = transform_text_to_array(good_1)
        text_2 = transform_text_to_array(good_2)

        texts = generate_combinations(text_1, text_2)

        text1 = [pair[0] for pair in texts]
        text2 = [pair[1] for pair in texts]
    
        inputs = self.tokenizer(text1, text2, return_tensors="pt", truncation=True, padding=True)
        # inputs = {key: value.to(self.device) for key, value in inputs.items()}
        outputs = self.model(**inputs)

        if return_all:
            outputs = torch.sigmoid(outputs.logits).cpu().detach().numpy()
            results = [
                {
                    "Text 1": texts[0],
                    "Text 2": texts[1],
                    "Class": dict(zip(self.label_encoder.classes_, sample_outputs))
                }
                for texts, sample_outputs in zip(texts, outputs)
            ]
            return results
        
        else:
            predicted_probas = torch.sigmoid(outputs.logits).cpu().detach().numpy()

            binary_predictions = predicted_probas >= 0.5
            predicted_classes = self.label_encoder.inverse_transform(binary_predictions)
            rowwise_probas = [probas[mask] for probas, mask in zip(predicted_probas, binary_predictions)]

            results = [
                {
                    "Text 1": texts[0],
                    "Text 2": texts[1],
                    "Class": dict(zip(predicted_classes, rowwise_probas))
                }
                for texts, predicted_classes, rowwise_probas in zip(texts, predicted_classes, rowwise_probas)
            ]
            return results