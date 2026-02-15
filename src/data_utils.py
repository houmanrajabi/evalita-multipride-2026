"""
Data loading and augmentation utilities for reclamation slur detection.
Handles training/test data loading and minority class oversampling.
"""

import pandas as pd
from .config import ADVANCED_CONFIG
from .config import DATA_PATH


def load_training_data():
    """Load training data for all languages"""
    df_en = pd.read_csv(f'{DATA_PATH}train_en.csv')
    df_es = pd.read_csv(f'{DATA_PATH}train_es.csv')
    df_it = pd.read_csv(f'{DATA_PATH}train_it.csv')

    print("Training data loaded:")
    print(f"  English:  {len(df_en)} samples (0: {(df_en['label']==0).sum()}, 1: {(df_en['label']==1).sum()})")
    print(f"  Spanish:  {len(df_es)} samples (0: {(df_es['label']==0).sum()}, 1: {(df_es['label']==1).sum()})")
    print(f"  Italian:  {len(df_it)} samples (0: {(df_it['label']==0).sum()}, 1: {(df_it['label']==1).sum()})")

    return {'en': df_en, 'es': df_es, 'it': df_it}


def oversample_with_features(df_text, df_features, selected_features, target_ratio=3.0, random_state=42):
    """
    Oversample minority class while maintaining text-feature alignment
    """
    # Merge text and features
    df_merged = df_text[['id', 'text', 'label']].merge(
        df_features[['id', 'label'] + selected_features],
        on='id'
    )
    df_merged['label'] = df_merged['label_x']  # Use label from text
    df_merged = df_merged.drop(['label_x', 'label_y'], axis=1)

    # Separate by class
    df_majority = df_merged[df_merged['label'] == 0]
    df_minority = df_merged[df_merged['label'] == 1]

    n_majority = len(df_majority)
    n_minority = len(df_minority)
    original_ratio = n_majority / n_minority if n_minority > 0 else float('inf')

    print(f"  Original: {n_majority} (class 0) vs {n_minority} (class 1) = {original_ratio:.2f}:1")

    # Calculate target
    n_minority_needed = int(n_majority / target_ratio)

    if n_minority_needed > n_minority:
        # Oversample
        df_minority_oversampled = df_minority.sample(
            n=n_minority_needed,
            replace=True,
            random_state=random_state
        )

        df_augmented = pd.concat([df_majority, df_minority_oversampled], axis=0)
        df_augmented = df_augmented.sample(frac=1, random_state=random_state).reset_index(drop=True)

        new_ratio = n_majority / n_minority_needed
        print(f"  Augmented: {n_majority} (class 0) vs {n_minority_needed} (class 1) = {new_ratio:.2f}:1")
    else:
        df_augmented = df_merged
        print(f"  No oversampling needed")

    return df_augmented


def load_test_data():
    """Load test data for all languages (if available)"""
    test_data = {}

    # Try to load each language's test set
    for lang in ['en', 'es', 'it']:
        try:
            test_df = pd.read_csv(f'{DATA_PATH}test_{lang}.csv')
            test_data[lang] = test_df
            print(f"  {lang.upper()}: {len(test_df)} samples")
        except FileNotFoundError:
            print(f"  {lang.upper()}: No test file found")
            test_data[lang] = None

    return test_data


print("Data utils module loaded successfully!")
