"""
Fusion model architecture combining BERT and engineered features.
Includes Dataset class, Model class, EarlyStopping, and training/evaluation functions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from tqdm.auto import tqdm
import numpy as np

from .config import ADVANCED_CONFIG, device


class BERTFeaturesDataset(Dataset):
    """Dataset class for BERT + engineered features"""

    def __init__(self, texts, labels, features, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.features = features
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        feature_vec = self.features[idx]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'features': torch.tensor(feature_vec, dtype=torch.float),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class BERTWithFeaturesAdvanced(nn.Module):
    """Advanced fusion model combining BERT embeddings with engineered features"""

    def __init__(self, model_name, num_labels=2, num_features=50,
                 feature_hidden_dim=64, fusion_dim=128, dropout=0.3):
        super(BERTWithFeaturesAdvanced, self).__init__()

        self.bert = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels
        ).base_model

        config = self.bert.config
        hidden_size = config.hidden_size

        self.feature_encoder = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, feature_hidden_dim),
            nn.LayerNorm(feature_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden_size + feature_hidden_dim, fusion_dim * 2),
            nn.LayerNorm(fusion_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.classifier = nn.Linear(fusion_dim, num_labels)

    def forward(self, input_ids, attention_mask, features):
        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        # Handle both BERT (pooler) and XLM-R (mean pooling)
        if hasattr(bert_outputs, 'pooler_output') and bert_outputs.pooler_output is not None:
            bert_pooled = bert_outputs.pooler_output
        else:
            last_hidden_state = bert_outputs.last_hidden_state
            attention_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * attention_mask_expanded, 1)
            sum_mask = torch.clamp(attention_mask_expanded.sum(1), min=1e-9)
            bert_pooled = sum_embeddings / sum_mask

        feature_encoded = self.feature_encoder(features)
        combined = torch.cat([bert_pooled, feature_encoded], dim=1)
        fused = self.fusion(combined)
        logits = self.classifier(fused)

        return logits


class EarlyStopping:
    """Early stopping to prevent overfitting"""

    def __init__(self, patience=3, min_delta=0.0001, metric='f1', mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.metric = metric
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, epoch, val_results):
        score = val_results[self.metric]

        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False

        improved = score > self.best_score + self.min_delta if self.mode == 'max' else score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
            return False


def train_epoch(model, dataloader, optimizer, scheduler, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    predictions = []
    true_labels = []

    progress_bar = tqdm(dataloader, desc="Training")
    for batch in progress_bar:
        optimizer.zero_grad()

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        features = batch['features'].to(device)
        labels = batch['labels'].to(device)

        logits = model(input_ids, attention_mask, features)
        loss = criterion(logits, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), ADVANCED_CONFIG['max_grad_norm'])
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        preds = torch.argmax(logits, dim=1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())

        progress_bar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / len(dataloader)
    f1 = f1_score(true_labels, predictions, average='binary', zero_division=0)

    return avg_loss, f1


def evaluate(model, dataloader, criterion, device, return_predictions=False):
    """Evaluate model on validation/test set"""
    model.eval()
    total_loss = 0
    predictions = []
    probabilities = []
    true_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            features = batch['features'].to(device)
            labels = batch['labels'].to(device)

            logits = model(input_ids, attention_mask, features)
            loss = criterion(logits, labels)

            total_loss += loss.item()

            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            predictions.extend(preds.cpu().numpy())
            probabilities.extend(probs[:, 1].cpu().numpy())
            true_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(true_labels, predictions)
    precision = precision_score(true_labels, predictions, average='binary', zero_division=0)
    recall = recall_score(true_labels, predictions, average='binary', zero_division=0)
    f1 = f1_score(true_labels, predictions, average='binary', zero_division=0)

    results = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

    if return_predictions:
        results['predictions'] = predictions
        results['probabilities'] = probabilities
        results['true_labels'] = true_labels

    return results


def get_class_weights(labels):
    """Calculate class weights for imbalanced datasets"""
    weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(labels),
        y=labels
    )
    return torch.tensor(weights, dtype=torch.float).to(device)


print("Fusion model module loaded successfully!")
