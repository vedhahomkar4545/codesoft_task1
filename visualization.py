"""
Visualization utilities for model evaluation.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np


def plot_model_comparison(models, trained_models, X_test, y_test, results):
    """
    Create a comparison plot of model performance metrics.
    """
    model_names = list(models.keys())
    
    if not model_names:
        print("No models to visualize")
        return
    
    # Extract metrics
    accuracies = [results[name]['accuracy'] for name in model_names]
    precisions = [results[name]['precision'] for name in model_names]
    recalls = [results[name]['recall'] for name in model_names]
    f1_scores = [results[name]['f1'] for name in model_names]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: Accuracy
    ax = axes[0, 0]
    bars = ax.bar(model_names, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax.set_ylabel('Accuracy', fontweight='bold')
    ax.set_title('Accuracy by Model')
    ax.set_ylim(0, 1)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom')
    
    # Plot 2: Precision
    ax = axes[0, 1]
    bars = ax.bar(model_names, precisions, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax.set_ylabel('Precision', fontweight='bold')
    ax.set_title('Precision by Model')
    ax.set_ylim(0, 1)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom')
    
    # Plot 3: Recall
    ax = axes[1, 0]
    bars = ax.bar(model_names, recalls, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax.set_ylabel('Recall', fontweight='bold')
    ax.set_title('Recall by Model')
    ax.set_ylim(0, 1)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom')
    
    # Plot 4: F1-Score
    ax = axes[1, 1]
    bars = ax.bar(model_names, f1_scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax.set_ylabel('F1-Score', fontweight='bold')
    ax.set_title('F1-Score by Model')
    ax.set_ylim(0, 1)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Model comparison plot saved as 'model_comparison.png'")
    plt.show()


def plot_confusion_matrices(models, trained_models, X_test, y_test):
    """
    Create confusion matrices for each model.
    """
    model_names = list(models.keys())
    
    if len(model_names) == 0:
        print("No models to visualize")
        return
    
    # Create figure with subplots
    n_models = len(model_names)
    cols = 3
    rows = (n_models + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
    if n_models == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    fig.suptitle('Confusion Matrices', fontsize=16, fontweight='bold')
    
    # Get unique labels
    unique_labels = np.unique(y_test)
    
    for idx, model_name in enumerate(model_names):
        model = trained_models[model_name]
        y_pred = model.predict(X_test)
        
        # Compute confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=unique_labels)
        
        # Plot
        ax = axes[idx]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=unique_labels, yticklabels=unique_labels,
                   cbar_kws={'label': 'Count'})
        ax.set_title(f'{model_name}', fontweight='bold')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
    
    # Hide extra subplots
    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("✓ Confusion matrices plot saved as 'confusion_matrices.png'")
    plt.show()


def plot_genre_distribution(df_train):
    """
    Plot genre distribution in training data.
    """
    genre_counts = df_train['genre'].value_counts()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    genres = genre_counts.index
    counts = genre_counts.values
    
    bars = ax.barh(genres, counts, color=plt.cm.Set3(np.linspace(0, 1, len(genres))))
    ax.set_xlabel('Number of Movies', fontweight='bold')
    ax.set_ylabel('Genre', fontweight='bold')
    ax.set_title('Genre Distribution in Training Data', fontsize=14, fontweight='bold')
    
    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2.,
                f'{int(width)}', ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('genre_distribution.png', dpi=300, bbox_inches='tight')
    print("✓ Genre distribution plot saved as 'genre_distribution.png'")
    plt.show()
