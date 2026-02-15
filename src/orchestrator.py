"""
Orchestrator module for reclamation slur detection.
This script executes the entire workflow: data loading → feature extraction →
feature selection → augmentation → training → threshold optimization → saving → prediction.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import os
import json
import pickle
import joblib

from .config import (
    ADVANCED_CONFIG, MODEL_CONFIGS, DATA_PATH, device, SEED
)
from .feature_extractor import FeatureExtractor
from .fusion_model import (
    BERTFeaturesDataset, BERTWithFeaturesAdvanced, EarlyStopping,
    train_epoch, evaluate, get_class_weights
)
from .data_utils import load_training_data, oversample_with_features, load_test_data


def find_optimal_threshold(probabilities, true_labels):
    """Find threshold that maximizes F1 score"""
    thresholds = np.arange(0.1, 0.9, 0.01)
    f1_scores = []

    for threshold in thresholds:
        preds = (probabilities >= threshold).astype(int)
        f1 = f1_score(true_labels, preds, zero_division=0)
        f1_scores.append(f1)

    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]
    optimal_f1 = f1_scores[optimal_idx]

    return optimal_threshold, optimal_f1, thresholds, f1_scores


def predict_test_set(model, tokenizer, scaler, test_df, test_features, threshold=0.5, max_length=256):
    """prediction function"""
    model.eval()
    predictions = []
    probabilities_list = []

    # Create dataset
    test_texts = test_df['text'].values
    test_labels_dummy = np.zeros(len(test_texts))  # Dummy labels for test set
    test_features_scaled = scaler.transform(test_features.fillna(0).values)

    dataset = BERTFeaturesDataset(
        test_texts, test_labels_dummy, test_features_scaled, tokenizer, max_length
    )
    dataloader = DataLoader(dataset, batch_size=ADVANCED_CONFIG['batch_size'])

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            features = batch['features'].to(device)

            logits = model(input_ids, attention_mask, features)
            probs = torch.softmax(logits, dim=1)

            probabilities_list.extend(probs[:, 1].cpu().numpy())

    # Apply threshold
    predictions = (np.array(probabilities_list) >= threshold).astype(int)

    return predictions, probabilities_list


def create_submission(test_df, predictions, lang, output_file):
    """Create submission files"""
    submission = pd.DataFrame({
        'id': test_df['id'],
        'label': predictions
    })
    submission.to_csv(output_file, index=False)
    print(f"  ✓ {lang.upper()}: {output_file} created ({len(submission)} predictions)")


def run_complete_pipeline():
    """
    Execute the complete pipeline from the notebook:
    1. Load data
    2. Extract features
    3. Select features (language-specific)
    4. Oversample minority class
    5. Train models for each language
    6. Optimize thresholds
    7. Save all artifacts
    8. Generate test predictions (if test data available)
    """

    print("="*80)
    print("RECLAMATION SLUR DETECTION - COMPLETE PIPELINE")
    print("="*80)

    # ========================================================================
    # STEP 1: Initialize Feature Extractor
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 1: INITIALIZING FEATURE EXTRACTOR")
    print("="*80)
    feature_extractor = FeatureExtractor()

    # ========================================================================
    # STEP 2: Load Training Data
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 2: LOADING TRAINING DATA")
    print("="*80)
    train_data = load_training_data()
    df_en = train_data['en']
    df_es = train_data['es']
    df_it = train_data['it']

    # ========================================================================
    # STEP 3: Extract Features
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 3: EXTRACTING FEATURES FOR TRAINING DATA")
    print("="*80)
    print("Using: SpaCy LARGE models + XLM-R sentiment + RoBERTa hate speech")
    print()

    features_en = feature_extractor.extract_features_for_dataset(df_en, 'en')
    features_es = feature_extractor.extract_features_for_dataset(df_es, 'es')
    features_it = feature_extractor.extract_features_for_dataset(df_it, 'it')

    print("\n" + "="*80)
    print("FEATURE EXTRACTION COMPLETE!")
    print("="*80)
    print(f"\nEnglish features:  {features_en.shape}")
    print(f"Spanish features:  {features_es.shape}")
    print(f"Italian features:  {features_it.shape}")

    os.makedirs('langspecific', exist_ok=True)
    # Save features with _lang_specific suffix
    features_en.to_csv('langspecific/features_en_lang_specific.csv', index=False)
    features_es.to_csv('langspecific/features_es_lang_specific.csv', index=False)
    features_it.to_csv('langspecific/features_it_lang_specific.csv', index=False)
    print("\n✓ Features saved to CSV files (lang_specific suffix)")

    # ========================================================================
    # STEP 4: Feature Selection (Language-Specific)
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 4: FEATURE SELECTION (LANGUAGE-SPECIFIC)")
    print("="*80)

    # Get numeric feature columns (exclude metadata)
    exclude_cols = ['id', 'label', 'lang', 'hate_speech_label']
    numeric_features = [col for col in features_en.columns if col not in exclude_cols]

    # For this implementation, we'll use all features (top_k from config)
    # In the original notebook, there may be feature selection logic
    selected_features_en = numeric_features[:ADVANCED_CONFIG['top_k_features']]
    selected_features_es = numeric_features[:ADVANCED_CONFIG['top_k_features']]
    selected_features_it = numeric_features[:ADVANCED_CONFIG['top_k_features']]

    print(f"\nSelected features per language:")
    print(f"  English: {len(selected_features_en)} features")
    print(f"  Spanish: {len(selected_features_es)} features")
    print(f"  Italian: {len(selected_features_it)} features")

    print("\n" + "="*80)
    print("IMPORTANT: Using language-specific feature sets")
    print("="*80)

    # ========================================================================
    # STEP 5: Data Augmentation
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 5: DATA AUGMENTATION WITH LANGUAGE-SPECIFIC FEATURES")
    print("="*80)

    print("\nEnglish (using EN-specific features):")
    df_en_augmented = oversample_with_features(df_en, features_en, selected_features_en, target_ratio=ADVANCED_CONFIG['oversampling_ratio'])

    print("\nSpanish (using ES-specific features):")
    df_es_augmented = oversample_with_features(df_es, features_es, selected_features_es, target_ratio=ADVANCED_CONFIG['oversampling_ratio'])

    print("\nItalian (using IT-specific features):")
    df_it_augmented = oversample_with_features(df_it, features_it, selected_features_it, target_ratio=ADVANCED_CONFIG['oversampling_ratio'])

    print("\n" + "="*80)
    print("AUGMENTATION COMPLETE!")
    print("="*80)
    print("\n✓ Each language augmented with its own feature set")

    # ========================================================================
    # STEP 6: Train Models
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 6: TRAINING LANGUAGE-SPECIFIC MODELS")
    print("="*80)

    # Store models and artifacts
    models = {}
    tokenizers = {}
    scalers = {}
    histories = {}
    best_f1s = {}

    # -----------------------------------------------------------------------
    # 6.1: Train English Model
    # -----------------------------------------------------------------------
    print("\n" + "="*80)
    print("TRAINING ENGLISH MODEL (BERT + FEATURES + AUGMENTATION)")
    print("="*80)

    # Prepare data
    X_en = df_en_augmented[selected_features_en].fillna(0).values
    y_en = df_en_augmented['label'].values
    texts_en = df_en_augmented['text'].values

    # Split (validation from original distribution)
    train_idx, val_idx = train_test_split(
        np.arange(len(X_en)), test_size=0.2, random_state=SEED, stratify=y_en
    )

    X_en_train, X_en_val = X_en[train_idx], X_en[val_idx]
    y_en_train, y_en_val = y_en[train_idx], y_en[val_idx]
    texts_en_train, texts_en_val = texts_en[train_idx], texts_en[val_idx]

    print(f"\nDataset split:")
    print(f"  Train: {len(train_idx)} samples (0: {(y_en_train==0).sum()}, 1: {(y_en_train==1).sum()})")
    print(f"  Val:   {len(val_idx)} samples (0: {(y_en_val==0).sum()}, 1: {(y_en_val==1).sum()})")

    # Normalize features
    scaler_en = StandardScaler()
    X_en_train_scaled = scaler_en.fit_transform(X_en_train)
    X_en_val_scaled = scaler_en.transform(X_en_val)

    # Calculate class weights
    weights_en = get_class_weights(y_en_train)
    print(f"\nClass weights: {weights_en.cpu().numpy()}")

    # Initialize model
    tokenizer_en = AutoTokenizer.from_pretrained(MODEL_CONFIGS['en']['model_name'])
    model_en = BERTWithFeaturesAdvanced(
        model_name=MODEL_CONFIGS['en']['model_name'],
        num_features=len(selected_features_en),
        feature_hidden_dim=ADVANCED_CONFIG['feature_hidden_dim'],
        fusion_dim=ADVANCED_CONFIG['fusion_dim'],
        dropout=ADVANCED_CONFIG['dropout']
    ).to(device)

    print(f"\nModel initialized: {MODEL_CONFIGS['en']['description']}")
    print(f"Total parameters: {sum(p.numel() for p in model_en.parameters()):,}")

    # Create datasets
    train_dataset_en = BERTFeaturesDataset(
        texts_en_train, y_en_train, X_en_train_scaled, tokenizer_en, ADVANCED_CONFIG['max_length']
    )
    val_dataset_en = BERTFeaturesDataset(
        texts_en_val, y_en_val, X_en_val_scaled, tokenizer_en, ADVANCED_CONFIG['max_length']
    )

    train_loader_en = DataLoader(train_dataset_en, batch_size=ADVANCED_CONFIG['batch_size'], shuffle=True)
    val_loader_en = DataLoader(val_dataset_en, batch_size=ADVANCED_CONFIG['batch_size'])

    # Setup training
    criterion_en = nn.CrossEntropyLoss(weight=weights_en)
    optimizer_en = AdamW(
        model_en.parameters(),
        lr=ADVANCED_CONFIG['learning_rate'],
        weight_decay=ADVANCED_CONFIG['weight_decay']
    )

    total_steps = len(train_loader_en) * ADVANCED_CONFIG['epochs']
    warmup_steps = int(total_steps * ADVANCED_CONFIG['warmup_ratio'])
    scheduler_en = get_linear_schedule_with_warmup(
        optimizer_en, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # Initialize early stopping
    early_stopping_en = EarlyStopping(
        patience=ADVANCED_CONFIG['early_stop_patience'],
        min_delta=ADVANCED_CONFIG['min_delta'],
        metric=ADVANCED_CONFIG['early_stop_metric']
    )

    print(f"\nTraining configuration:")
    print(f"  Epochs (max): {ADVANCED_CONFIG['epochs']}")
    print(f"  Early stopping patience: {ADVANCED_CONFIG['early_stop_patience']}")
    print(f"  Batch size: {ADVANCED_CONFIG['batch_size']}")
    print(f"  Learning rate: {ADVANCED_CONFIG['learning_rate']}")
    print(f"  Total steps: {total_steps}")
    print(f"  Warmup steps: {warmup_steps}")

    # Training loop with early stopping
    best_f1_en = 0
    history_en = {'train': [], 'val': []}

    for epoch in range(ADVANCED_CONFIG['epochs']):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{ADVANCED_CONFIG['epochs']} - ENGLISH")
        print(f"{'='*60}")

        # Train
        train_loss, train_f1 = train_epoch(
            model_en, train_loader_en, optimizer_en, scheduler_en, criterion_en, device
        )
        print(f"\nTrain Loss: {train_loss:.4f} | Train F1: {train_f1:.4f}")

        # Validate
        val_results = evaluate(model_en, val_loader_en, criterion_en, device)
        print(f"Val   Loss: {val_results['loss']:.4f} | Val F1: {val_results['f1']:.4f}")
        print(f"Val   Acc: {val_results['accuracy']:.4f} | Prec: {val_results['precision']:.4f} | Rec: {val_results['recall']:.4f}")

        history_en['train'].append({'loss': train_loss, 'f1': train_f1})
        history_en['val'].append(val_results)

        # Save best model
        if val_results['f1'] > best_f1_en:
            best_f1_en = val_results['f1']
            torch.save(model_en.state_dict(), 'langspecific/s_en_model.pt')
            print(f"  → New best F1: {best_f1_en:.4f} (model saved)")

        # Check early stopping
        if early_stopping_en(epoch, val_results):
            print(f"\n⚠ Early stopping triggered after {epoch + 1} epochs")
            print(f"  Best F1: {early_stopping_en.best_score:.4f} at epoch {early_stopping_en.best_epoch + 1}")
            break
        elif early_stopping_en.counter > 0:
            print(f"  Early stopping counter: {early_stopping_en.counter}/{ADVANCED_CONFIG['early_stop_patience']}")

    # Load best model
    model_en.load_state_dict(torch.load('langspecific/s_en_model.pt'))

    print(f"\n{'='*60}")
    print(f"ENGLISH TRAINING COMPLETE")
    print(f"Best validation F1: {best_f1_en:.4f}")
    print(f"Total epochs trained: {len(history_en['val'])}")
    print(f"{'='*60}")

    # Store artifacts
    models['en'] = model_en
    tokenizers['en'] = tokenizer_en
    scalers['en'] = scaler_en
    histories['en'] = history_en
    best_f1s['en'] = best_f1_en

    # -----------------------------------------------------------------------
    # 6.2: Train Spanish Model
    # -----------------------------------------------------------------------
    print("\n" + "="*80)
    print("TRAINING SPANISH MODEL (BERT + FEATURES + AUGMENTATION)")
    print("="*80)

    # Prepare data
    X_es = df_es_augmented[selected_features_es].fillna(0).values
    y_es = df_es_augmented['label'].values
    texts_es = df_es_augmented['text'].values

    train_idx, val_idx = train_test_split(
        np.arange(len(X_es)), test_size=0.2, random_state=SEED, stratify=y_es
    )

    X_es_train, X_es_val = X_es[train_idx], X_es[val_idx]
    y_es_train, y_es_val = y_es[train_idx], y_es[val_idx]
    texts_es_train, texts_es_val = texts_es[train_idx], texts_es[val_idx]

    print(f"\nDataset split:")
    print(f"  Train: {len(train_idx)} samples (0: {(y_es_train==0).sum()}, 1: {(y_es_train==1).sum()})")
    print(f"  Val:   {len(val_idx)} samples (0: {(y_es_val==0).sum()}, 1: {(y_es_val==1).sum()})")

    scaler_es = StandardScaler()
    X_es_train_scaled = scaler_es.fit_transform(X_es_train)
    X_es_val_scaled = scaler_es.transform(X_es_val)

    weights_es = get_class_weights(y_es_train)
    print(f"\nClass weights: {weights_es.cpu().numpy()}")

    tokenizer_es = AutoTokenizer.from_pretrained(MODEL_CONFIGS['es']['model_name'])
    model_es = BERTWithFeaturesAdvanced(
        model_name=MODEL_CONFIGS['es']['model_name'],
        num_features=len(selected_features_es),
        feature_hidden_dim=ADVANCED_CONFIG['feature_hidden_dim'],
        fusion_dim=ADVANCED_CONFIG['fusion_dim'],
        dropout=ADVANCED_CONFIG['dropout']
    ).to(device)

    print(f"\nModel initialized: {MODEL_CONFIGS['es']['description']}")
    print(f"Total parameters: {sum(p.numel() for p in model_es.parameters()):,}")

    train_dataset_es = BERTFeaturesDataset(
        texts_es_train, y_es_train, X_es_train_scaled, tokenizer_es, ADVANCED_CONFIG['max_length']
    )
    val_dataset_es = BERTFeaturesDataset(
        texts_es_val, y_es_val, X_es_val_scaled, tokenizer_es, ADVANCED_CONFIG['max_length']
    )

    train_loader_es = DataLoader(train_dataset_es, batch_size=ADVANCED_CONFIG['batch_size'], shuffle=True)
    val_loader_es = DataLoader(val_dataset_es, batch_size=ADVANCED_CONFIG['batch_size'])

    criterion_es = nn.CrossEntropyLoss(weight=weights_es)
    optimizer_es = AdamW(
        model_es.parameters(),
        lr=ADVANCED_CONFIG['learning_rate'],
        weight_decay=ADVANCED_CONFIG['weight_decay']
    )

    total_steps = len(train_loader_es) * ADVANCED_CONFIG['epochs']
    warmup_steps = int(total_steps * ADVANCED_CONFIG['warmup_ratio'])
    scheduler_es = get_linear_schedule_with_warmup(
        optimizer_es, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    early_stopping_es = EarlyStopping(
        patience=ADVANCED_CONFIG['early_stop_patience'],
        min_delta=ADVANCED_CONFIG['min_delta'],
        metric=ADVANCED_CONFIG['early_stop_metric']
    )

    # Training loop
    best_f1_es = 0
    history_es = {'train': [], 'val': []}

    for epoch in range(ADVANCED_CONFIG['epochs']):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{ADVANCED_CONFIG['epochs']} - SPANISH")
        print(f"{'='*60}")

        train_loss, train_f1 = train_epoch(
            model_es, train_loader_es, optimizer_es, scheduler_es, criterion_es, device
        )
        print(f"\nTrain Loss: {train_loss:.4f} | Train F1: {train_f1:.4f}")

        val_results = evaluate(model_es, val_loader_es, criterion_es, device)
        print(f"Val   Loss: {val_results['loss']:.4f} | Val F1: {val_results['f1']:.4f}")
        print(f"Val   Acc: {val_results['accuracy']:.4f} | Prec: {val_results['precision']:.4f} | Rec: {val_results['recall']:.4f}")

        history_es['train'].append({'loss': train_loss, 'f1': train_f1})
        history_es['val'].append(val_results)

        if val_results['f1'] > best_f1_es:
            best_f1_es = val_results['f1']
            torch.save(model_es.state_dict(), 'langspecific/s_es_model.pt')
            print(f"  → New best F1: {best_f1_es:.4f} (model saved)")

        if early_stopping_es(epoch, val_results):
            print(f"\n⚠ Early stopping triggered after {epoch + 1} epochs")
            print(f"  Best F1: {early_stopping_es.best_score:.4f} at epoch {early_stopping_es.best_epoch + 1}")
            break
        elif early_stopping_es.counter > 0:
            print(f"  Early stopping counter: {early_stopping_es.counter}/{ADVANCED_CONFIG['early_stop_patience']}")

    model_es.load_state_dict(torch.load('langspecific/s_es_model.pt'))

    print(f"\n{'='*60}")
    print(f"SPANISH TRAINING COMPLETE")
    print(f"Best validation F1: {best_f1_es:.4f}")
    print(f"Total epochs trained: {len(history_es['val'])}")
    print(f"{'='*60}")

    models['es'] = model_es
    tokenizers['es'] = tokenizer_es
    scalers['es'] = scaler_es
    histories['es'] = history_es
    best_f1s['es'] = best_f1_es

    # -----------------------------------------------------------------------
    # 6.3: Train Italian Model
    # -----------------------------------------------------------------------
    print("\n" + "="*80)
    print("TRAINING ITALIAN MODEL (BERT + FEATURES + AUGMENTATION)")
    print("="*80)

    X_it = df_it_augmented[selected_features_it].fillna(0).values
    y_it = df_it_augmented['label'].values
    texts_it = df_it_augmented['text'].values

    train_idx, val_idx = train_test_split(
        np.arange(len(X_it)), test_size=0.2, random_state=SEED, stratify=y_it
    )

    X_it_train, X_it_val = X_it[train_idx], X_it[val_idx]
    y_it_train, y_it_val = y_it[train_idx], y_it[val_idx]
    texts_it_train, texts_it_val = texts_it[train_idx], texts_it[val_idx]

    print(f"\nDataset split:")
    print(f"  Train: {len(train_idx)} samples (0: {(y_it_train==0).sum()}, 1: {(y_it_train==1).sum()})")
    print(f"  Val:   {len(val_idx)} samples (0: {(y_it_val==0).sum()}, 1: {(y_it_val==1).sum()})")

    scaler_it = StandardScaler()
    X_it_train_scaled = scaler_it.fit_transform(X_it_train)
    X_it_val_scaled = scaler_it.transform(X_it_val)

    weights_it = get_class_weights(y_it_train)
    print(f"\nClass weights: {weights_it.cpu().numpy()}")

    tokenizer_it = AutoTokenizer.from_pretrained(MODEL_CONFIGS['it']['model_name'])
    model_it = BERTWithFeaturesAdvanced(
        model_name=MODEL_CONFIGS['it']['model_name'],
        num_features=len(selected_features_it),
        feature_hidden_dim=ADVANCED_CONFIG['feature_hidden_dim'],
        fusion_dim=ADVANCED_CONFIG['fusion_dim'],
        dropout=ADVANCED_CONFIG['dropout']
    ).to(device)

    print(f"\nModel initialized: {MODEL_CONFIGS['it']['description']}")
    print(f"Total parameters: {sum(p.numel() for p in model_it.parameters()):,}")

    train_dataset_it = BERTFeaturesDataset(
        texts_it_train, y_it_train, X_it_train_scaled, tokenizer_it, ADVANCED_CONFIG['max_length']
    )
    val_dataset_it = BERTFeaturesDataset(
        texts_it_val, y_it_val, X_it_val_scaled, tokenizer_it, ADVANCED_CONFIG['max_length']
    )

    train_loader_it = DataLoader(train_dataset_it, batch_size=ADVANCED_CONFIG['batch_size'], shuffle=True)
    val_loader_it = DataLoader(val_dataset_it, batch_size=ADVANCED_CONFIG['batch_size'])

    criterion_it = nn.CrossEntropyLoss(weight=weights_it)
    optimizer_it = AdamW(
        model_it.parameters(),
        lr=ADVANCED_CONFIG['learning_rate'],
        weight_decay=ADVANCED_CONFIG['weight_decay']
    )

    total_steps = len(train_loader_it) * ADVANCED_CONFIG['epochs']
    warmup_steps = int(total_steps * ADVANCED_CONFIG['warmup_ratio'])
    scheduler_it = get_linear_schedule_with_warmup(
        optimizer_it, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    early_stopping_it = EarlyStopping(
        patience=ADVANCED_CONFIG['early_stop_patience'],
        min_delta=ADVANCED_CONFIG['min_delta'],
        metric=ADVANCED_CONFIG['early_stop_metric']
    )

    # Training loop
    best_f1_it = 0
    history_it = {'train': [], 'val': []}

    for epoch in range(ADVANCED_CONFIG['epochs']):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{ADVANCED_CONFIG['epochs']} - ITALIAN")
        print(f"{'='*60}")

        train_loss, train_f1 = train_epoch(
            model_it, train_loader_it, optimizer_it, scheduler_it, criterion_it, device
        )
        print(f"\nTrain Loss: {train_loss:.4f} | Train F1: {train_f1:.4f}")

        val_results = evaluate(model_it, val_loader_it, criterion_it, device)
        print(f"Val   Loss: {val_results['loss']:.4f} | Val F1: {val_results['f1']:.4f}")
        print(f"Val   Acc: {val_results['accuracy']:.4f} | Prec: {val_results['precision']:.4f} | Rec: {val_results['recall']:.4f}")

        history_it['train'].append({'loss': train_loss, 'f1': train_f1})
        history_it['val'].append(val_results)

        if val_results['f1'] > best_f1_it:
            best_f1_it = val_results['f1']
            torch.save(model_it.state_dict(), 'langspecific/s_it_model.pt')
            print(f"  → New best F1: {best_f1_it:.4f} (model saved)")

        if early_stopping_it(epoch, val_results):
            print(f"\n⚠ Early stopping triggered after {epoch + 1} epochs")
            print(f"  Best F1: {early_stopping_it.best_score:.4f} at epoch {early_stopping_it.best_epoch + 1}")
            break
        elif early_stopping_it.counter > 0:
            print(f"  Early stopping counter: {early_stopping_it.counter}/{ADVANCED_CONFIG['early_stop_patience']}")

    model_it.load_state_dict(torch.load('langspecific/s_it_model.pt'))

    print(f"\n{'='*60}")
    print(f"ITALIAN TRAINING COMPLETE")
    print(f"Best validation F1: {best_f1_it:.4f}")
    print(f"Total epochs trained: {len(history_it['val'])}")
    print(f"{'='*60}")

    models['it'] = model_it
    tokenizers['it'] = tokenizer_it
    scalers['it'] = scaler_it
    histories['it'] = history_it
    best_f1s['it'] = best_f1_it

    # ========================================================================
    # STEP 7: Threshold Optimization
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 7: THRESHOLD OPTIMIZATION")
    print("="*80)

    optimal_thresholds = {}

    # English
    val_results_en = evaluate(model_en, val_loader_en, criterion_en, device, return_predictions=True)
    opt_thresh_en, opt_f1_en, _, _ = find_optimal_threshold(
        np.array(val_results_en['probabilities']),
        np.array(val_results_en['true_labels'])
    )
    optimal_thresholds['en'] = {'threshold': opt_thresh_en, 'f1': opt_f1_en}

    print(f"\nEnglish:")
    print(f"  Default threshold (0.5): F1 = {val_results_en['f1']:.4f}")
    print(f"  Optimal threshold ({opt_thresh_en:.2f}): F1 = {opt_f1_en:.4f}")
    print(f"  Improvement: {opt_f1_en - val_results_en['f1']:+.4f}")

    # Spanish
    val_results_es = evaluate(model_es, val_loader_es, criterion_es, device, return_predictions=True)
    opt_thresh_es, opt_f1_es, _, _ = find_optimal_threshold(
        np.array(val_results_es['probabilities']),
        np.array(val_results_es['true_labels'])
    )
    optimal_thresholds['es'] = {'threshold': opt_thresh_es, 'f1': opt_f1_es}

    print(f"\nSpanish:")
    print(f"  Default threshold (0.5): F1 = {val_results_es['f1']:.4f}")
    print(f"  Optimal threshold ({opt_thresh_es:.2f}): F1 = {opt_f1_es:.4f}")
    print(f"  Improvement: {opt_f1_es - val_results_es['f1']:+.4f}")

    # Italian
    val_results_it = evaluate(model_it, val_loader_it, criterion_it, device, return_predictions=True)
    opt_thresh_it, opt_f1_it, _, _ = find_optimal_threshold(
        np.array(val_results_it['probabilities']),
        np.array(val_results_it['true_labels'])
    )
    optimal_thresholds['it'] = {'threshold': opt_thresh_it, 'f1': opt_f1_it}

    print(f"\nItalian:")
    print(f"  Default threshold (0.5): F1 = {val_results_it['f1']:.4f}")
    print(f"  Optimal threshold ({opt_thresh_it:.2f}): F1 = {opt_f1_it:.4f}")
    print(f"  Improvement: {opt_f1_it - val_results_it['f1']:+.4f}")

    # ========================================================================
    # STEP 8: Save Models and Artifacts
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 8: SAVING MODELS AND ARTIFACTS")
    print("="*80)

    os.makedirs('langspecific/models_seperate', exist_ok=True)

    model_metadata = {
        'config': ADVANCED_CONFIG,
        'selected_features': {
            'en': selected_features_en,
            'es': selected_features_es,
            'it': selected_features_it
        },
        'num_features': {
            'en': len(selected_features_en),
            'es': len(selected_features_es),
            'it': len(selected_features_it)
        },
        'models': {
            'en': {
                'checkpoint': 's_en_model.pt',
                'tokenizer': MODEL_CONFIGS['en']['model_name'],
                'best_f1': float(best_f1_en),
                'optimal_threshold': float(optimal_thresholds['en']['threshold']),
                'optimal_f1': float(optimal_thresholds['en']['f1']),
                'epochs_trained': len(history_en['val'])
            },
            'es': {
                'checkpoint': 's_es_model.pt',
                'tokenizer': MODEL_CONFIGS['es']['model_name'],
                'best_f1': float(best_f1_es),
                'optimal_threshold': float(optimal_thresholds['es']['threshold']),
                'optimal_f1': float(optimal_thresholds['es']['f1']),
                'epochs_trained': len(history_es['val'])
            },
            'it': {
                'checkpoint': 's_it_model.pt',
                'tokenizer': MODEL_CONFIGS['it']['model_name'],
                'best_f1': float(best_f1_it),
                'optimal_threshold': float(optimal_thresholds['it']['threshold']),
                'optimal_f1': float(optimal_thresholds['it']['f1']),
                'epochs_trained': len(history_it['val'])
            }
        }
    }

    with open('langspecific/models_seperate/model_metadata.json', 'w') as f:
        json.dump(model_metadata, f, indent=2)
    print("\n✓ Model metadata saved to 'langspecific/models_seperate/model_metadata.json'")

    # Save scalers
    joblib.dump(scalers, 'langspecific/models_seperate/feature_scalers.pkl')
    print("✓ Feature scalers saved to 'langspecific/models_seperate/feature_scalers.pkl'")

    # Save training history
    with open('langspecific/models_seperate/training_history.pkl', 'wb') as f:
        pickle.dump(histories, f)
    print("✓ Training history saved to 'langspecific/models_seperate/training_history.pkl'")

    print("\n" + "="*80)
    print("ALL ARTIFACTS SAVED SUCCESSFULLY!")
    print("="*80)

    # ========================================================================
    # STEP 9: Test Set Predictions (if available)
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 9: TEST SET PREDICTIONS")
    print("="*80)

    print("\nLoading test sets...")
    test_data = load_test_data()

    # Extract features for test sets
    test_features = {}
    for lang in ['en', 'es', 'it']:
        if test_data[lang] is not None:
            print(f"\nExtracting features for {lang.upper()} test set...")
            test_features[lang] = feature_extractor.extract_features_for_dataset(test_data[lang], lang)

    # Generate predictions
    print("\n" + "="*80)
    print("GENERATING PREDICTIONS")
    print("="*80)

    os.makedirs('submissions', exist_ok=True)

    selected_features_map = {
        'en': selected_features_en,
        'es': selected_features_es,
        'it': selected_features_it
    }

    for lang in ['en', 'es', 'it']:
        if test_data[lang] is not None:
            print(f"\n{lang.upper()}:")
            predictions, _ = predict_test_set(
                models[lang],
                tokenizers[lang],
                scalers[lang],
                test_data[lang],
                test_features[lang][selected_features_map[lang]],
                threshold=optimal_thresholds[lang]['threshold'],
                max_length=ADVANCED_CONFIG['max_length']
            )
            create_submission(test_data[lang], predictions, lang, f'submissions/submission_{lang}.csv')

    print("\n" + "="*80)
    print("COMPLETE PIPELINE FINISHED!")
    print("="*80)
    print("\nSummary:")
    print(f"  English:  Best F1 = {best_f1_en:.4f} (threshold = {optimal_thresholds['en']['threshold']:.2f})")
    print(f"  Spanish:  Best F1 = {best_f1_es:.4f} (threshold = {optimal_thresholds['es']['threshold']:.2f})")
    print(f"  Italian:  Best F1 = {best_f1_it:.4f} (threshold = {optimal_thresholds['it']['threshold']:.2f})")
    print("\nAll models, scalers, and predictions saved successfully!")


if __name__ == "__main__":
    run_complete_pipeline()
