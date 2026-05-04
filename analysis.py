"""
Analysis utilities for understanding model decisions and feature importance.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer


def get_top_features_per_genre(model, vectorizer, X_train, y_train, genre, n_features=10):
    """
    Get top features (words/phrases) that are most indicative of a specific genre.
    """
    # Get feature names
    feature_names = vectorizer.get_feature_names_out()
    
    # Get model coefficients (works for Logistic Regression and Linear SVM)
    if hasattr(model, 'coef_'):
        coef = model.coef_
        classes = model.classes_
        
        # Find index of the genre
        genre_idx = np.where(classes == genre)[0]
        if len(genre_idx) == 0:
            return f"Genre '{genre}' not found"
        
        genre_idx = genre_idx[0]
        
        # Get top positive and negative features
        top_indices = np.argsort(coef[genre_idx])[-n_features:][::-1]
        bottom_indices = np.argsort(coef[genre_idx])[:n_features]
        
        top_features = [(feature_names[i], coef[genre_idx][i]) for i in top_indices]
        bottom_features = [(feature_names[i], coef[genre_idx][i]) for i in bottom_indices]
        
        return {
            'positive': top_features,
            'negative': bottom_features
        }
    
    return "Model does not support coefficient extraction"


def print_feature_analysis(model, vectorizer, X_train, y_train):
    """
    Print feature importance analysis for all genres.
    """
    print("\n" + "="*70)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*70)
    
    if not hasattr(model, 'classes_'):
        print("Model does not support this analysis")
        return
    
    for genre in model.classes_:
        print(f"\n🎬 {genre.upper()}")
        print("-" * 70)
        
        analysis = get_top_features_per_genre(model, vectorizer, X_train, y_train, genre, n_features=10)
        
        if isinstance(analysis, dict):
            print("Top positive indicators:")
            for feat, coef in analysis['positive']:
                print(f"  • {feat:30s} (weight: {coef:+.4f})")
            
            print("\nTop negative indicators:")
            for feat, coef in analysis['negative']:
                print(f"  • {feat:30s} (weight: {coef:+.4f})")
        else:
            print(analysis)


def plot_feature_importance_by_genre(model, vectorizer, X_train, y_train, save_path='feature_importance.png'):
    """
    Create visualization of top features per genre.
    """
    if not hasattr(model, 'coef_'):
        print("Model does not support coefficient extraction")
        return
    
    feature_names = vectorizer.get_feature_names_out()
    n_genres = len(model.classes_)
    n_features = 8
    
    fig, axes = plt.subplots(1, n_genres, figsize=(4*n_genres, 6))
    if n_genres == 1:
        axes = [axes]
    
    fig.suptitle('Top Features per Genre', fontsize=14, fontweight='bold')
    
    for idx, genre in enumerate(model.classes_):
        ax = axes[idx]
        
        genre_idx = np.where(model.classes_ == genre)[0][0]
        coef = model.coef_[genre_idx]
        
        top_indices = np.argsort(coef)[-n_features:][::-1]
        top_features = feature_names[top_indices]
        top_values = coef[top_indices]
        
        colors = ['green' if v > 0 else 'red' for v in top_values]
        ax.barh(range(len(top_features)), top_values, color=colors)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features)
        ax.set_xlabel('Coefficient Value')
        ax.set_title(genre)
        ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Feature importance plot saved as '{save_path}'")
    plt.show()


def vocabulary_stats(vectorizer):
    """
    Print statistics about the learned vocabulary.
    """
    feature_names = vectorizer.get_feature_names_out()
    
    print("\n" + "="*70)
    print("VOCABULARY STATISTICS")
    print("="*70)
    
    print(f"Total vocabulary size: {len(feature_names)}")
    print(f"Sample features:")
    print(f"  First 10: {', '.join(feature_names[:10])}")
    print(f"  Last 10: {', '.join(feature_names[-10:])}")
    print(f"  Random sample: {', '.join(np.random.choice(feature_names, 10))}")


def analyze_misclassifications(y_test, y_pred, X_test=None, n_samples=5):
    """
    Analyze and display misclassified examples.
    """
    misclassified_indices = np.where(y_test != y_pred)[0]
    
    print("\n" + "="*70)
    print(f"MISCLASSIFICATION ANALYSIS ({len(misclassified_indices)} total misclassified)")
    print("="*70)
    
    if len(misclassified_indices) == 0:
        print("✓ No misclassifications!")
        return
    
    # Sample random misclassifications
    sample_indices = np.random.choice(misclassified_indices, 
                                     size=min(n_samples, len(misclassified_indices)),
                                     replace=False)
    
    for i, idx in enumerate(sample_indices, 1):
        print(f"\nMisclassification {i}:")
        print(f"  True Genre: {y_test[idx]}")
        print(f"  Predicted Genre: {y_pred[idx]}")
        if X_test is not None:
            text = X_test[idx] if isinstance(X_test, np.ndarray) else X_test[idx]
            if hasattr(text, 'toarray'):  # If it's sparse
                text = str(text)
            print(f"  Text Preview: {str(text)[:100]}...")


def compare_model_predictions(models_dict, trained_models_dict, X_test_sample, vectorizer):
    """
    Compare predictions from different models for the same sample.
    """
    print("\n" + "="*70)
    print("CROSS-MODEL COMPARISON")
    print("="*70)
    
    X_tfidf = vectorizer.transform(X_test_sample)
    
    print(f"Sample text: {X_test_sample[0][:100]}...")
    print("\nPredictions by model:")
    print("-" * 70)
    
    for model_name, model in trained_models_dict.items():
        pred = model.predict(X_tfidf)[0]
        
        # Try to get confidence
        try:
            scores = model.decision_function(X_tfidf)[0]
            if isinstance(scores, np.ndarray):
                max_score = scores.max()
            else:
                max_score = scores
        except:
            max_score = None
        
        print(f"  {model_name:25s}: {pred:15s}", end="")
        if max_score is not None:
            print(f" (score: {max_score:+.4f})")
        else:
            print()
