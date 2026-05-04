"""
Data loading and preprocessing module for genre classification.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path


def load_train_data(file_path):
    """
    Load training data from the provided file.
    Format: ID ::: TITLE ::: GENRE ::: DESCRIPTION
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and ':::' in line:
                parts = [p.strip() for p in line.split(':::')]
                if len(parts) >= 4:
                    data.append({
                        'id': parts[0],
                        'title': parts[1],
                        'genre': parts[2],
                        'description': parts[3]
                    })
    
    return pd.DataFrame(data)


def load_test_data(file_path):
    """
    Load test data from the provided file.
    Format: ID ::: TITLE ::: DESCRIPTION
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and ':::' in line:
                parts = [p.strip() for p in line.split(':::')]
                if len(parts) >= 3:
                    data.append({
                        'id': parts[0],
                        'title': parts[1],
                        'description': parts[2]
                    })
    
    return pd.DataFrame(data)


def preprocess_text(text):
    """
    Basic text preprocessing.
    """
    import re
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Remove special characters but keep spaces
    text = re.sub(r'[^a-z0-9\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def prepare_dataset(train_file_path, test_size=0.2, random_state=42):
    """
    Load and prepare dataset for ML pipeline.
    Returns: X_train, X_test, y_train, y_test
    """
    # Load data
    df_train = load_train_data(train_file_path)
    
    # Preprocess descriptions
    df_train['description'] = df_train['description'].apply(preprocess_text)
    
    # Remove empty descriptions
    df_train = df_train[df_train['description'].str.len() > 0]
    
    # Display genre distribution
    print("\nGenre Distribution in Training Data:")
    print(df_train['genre'].value_counts())
    print(f"\nTotal unique genres: {df_train['genre'].nunique()}")
    print(f"Total training samples: {len(df_train)}")
    
    # Split into train and test
    X = df_train['description'].values
    y = df_train['genre'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y
    )
    
    return X_train, X_test, y_train, y_test, df_train


def prepare_final_test_data(test_file_path):
    """
    Prepare final test data for prediction (without labels).
    """
    df_test = load_test_data(test_file_path)
    
    # Preprocess descriptions
    df_test['description'] = df_test['description'].apply(preprocess_text)
    
    # Remove empty descriptions
    df_test = df_test[df_test['description'].str.len() > 0]
    
    print(f"\nFinal test set size: {len(df_test)}")
    
    return df_test['description'].values, df_test
