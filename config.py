"""
Configuration settings for the genre classification model.
"""

# Data Configuration
DATA_CONFIG = {
    'train_file': 'train_data.txt',
    'test_file': 'test_data.txt',
    'test_size': 0.2,  # 20% of data for testing
    'random_state': 42,
}

# TF-IDF Vectorizer Configuration
TFIDF_CONFIG = {
    'max_features': 5000,  # Maximum number of features
    'max_df': 0.95,        # Ignore terms appearing in >95% of documents
    'min_df': 5,           # Ignore terms appearing in <5 documents
    'ngram_range': (1, 2), # Use both unigrams and bigrams
    'stop_words': 'english',
}

# Model Configuration
MODEL_CONFIG = {
    'Naive Bayes': {
        'alpha': 1.0,  # Laplace smoothing
    },
    'Logistic Regression': {
        'max_iter': 1000,
        'random_state': 42,
        'multi_class': 'multinomial',
    },
    'SVM': {
        'max_iter': 2000,
        'random_state': 42,
        'dual': 'auto',
    }
}

# Text Preprocessing Configuration
PREPROCESSING_CONFIG = {
    'lowercase': True,
    'remove_urls': True,
    'remove_special_chars': True,
    'remove_extra_whitespace': True,
    'min_text_length': 10,  # Minimum characters for a valid description
}

# Visualization Configuration
VISUALIZATION_CONFIG = {
    'figure_size': (14, 10),
    'dpi': 300,
    'color_palette': ['#FF6B6B', '#4ECDC4', '#45B7D1'],
    'save_format': 'png',
}

# Paths
PATHS = {
    'models_dir': 'saved_models',
    'results_dir': 'results',
    'plots_dir': '.',
}

# Feature Analysis
ANALYSIS_CONFIG = {
    'top_n_features': 10,
    'n_misclassified_samples': 5,
}

# Prediction Configuration
PREDICTION_CONFIG = {
    'default_model': 'Logistic Regression',
    'batch_size': 32,  # For batch predictions
}
