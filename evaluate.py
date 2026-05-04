"""
Testing and comprehensive evaluation utilities.
"""

import os
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, roc_auc_score,
    classification_report, balanced_accuracy_score
)
from models import GenreClassificationModels
from data_loader import prepare_dataset


def comprehensive_evaluation(X_test, y_test, trained_models, vectorizer, model_names=None):
    """
    Perform comprehensive evaluation of all models.
    """
    if model_names is None:
        model_names = list(trained_models.keys())
    
    print("\n" + "="*80)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*80)
    
    X_test_tfidf = vectorizer.transform(X_test)
    
    results = {}
    
    for model_name in model_names:
        if model_name not in trained_models:
            continue
            
        print(f"\n📊 {model_name}")
        print("-" * 80)
        
        model = trained_models[model_name]
        y_pred = model.predict(X_test_tfidf)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
        
        # Per-class metrics
        per_class_f1 = f1_score(y_test, y_pred, average=None, zero_division=0)
        
        results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'balanced_accuracy': balanced_acc,
            'per_class_f1': per_class_f1,
            'predictions': y_pred
        }
        
        print(f"  Accuracy:           {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  Precision (weighted): {precision:.4f}")
        print(f"  Recall (weighted):    {recall:.4f}")
        print(f"  F1-Score (weighted):  {f1:.4f}")
        print(f"  Balanced Accuracy:    {balanced_acc:.4f}")
        
        print("\n  Per-Class Performance:")
        for genre_idx, genre in enumerate(np.unique(y_test)):
            class_f1 = per_class_f1[genre_idx] if genre_idx < len(per_class_f1) else 0
            print(f"    - {genre:20s}: F1 = {class_f1:.4f}")
    
    return results


def confusion_matrix_analysis(y_test, y_pred, class_labels):
    """
    Analyze confusion matrix in detail.
    """
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    
    print("\nConfusion Matrix Analysis:")
    print("-" * 60)
    
    total = cm.sum()
    correct = np.trace(cm)
    incorrect = total - correct
    
    print(f"Total predictions: {total}")
    print(f"Correct predictions: {correct} ({correct/total*100:.2f}%)")
    print(f"Incorrect predictions: {incorrect} ({incorrect/total*100:.2f}%)")
    
    print("\nPer-class accuracy:")
    for idx, label in enumerate(class_labels):
        class_total = cm[idx].sum()
        class_correct = cm[idx][idx]
        class_accuracy = class_correct / class_total if class_total > 0 else 0
        print(f"  {label:20s}: {class_accuracy*100:.2f}% ({class_correct}/{class_total})")


def compare_all_models(X_test, y_test, trained_models, vectorizer):
    """
    Compare all models side by side.
    """
    print("\n" + "="*80)
    print("MODEL COMPARISON SUMMARY")
    print("="*80)
    
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Table header
    print(f"\n{'Model':<25} {'Accuracy':>12} {'Precision':>12} {'Recall':>12} {'F1-Score':>12}")
    print("-" * 80)
    
    best_model = None
    best_accuracy = 0
    
    for model_name in trained_models.keys():
        model = trained_models[model_name]
        y_pred = model.predict(X_test_tfidf)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        print(f"{model_name:<25} {accuracy:>12.4f} {precision:>12.4f} {recall:>12.4f} {f1:>12.4f}")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model_name
    
    print("-" * 80)
    print(f"\n🏆 Best Model: {best_model} (Accuracy: {best_accuracy:.4f})")


def performance_by_data_size(X_train, y_train, X_test, y_test, trained_models, vectorizer):
    """
    Analyze how model performance varies with training data size.
    """
    print("\n" + "="*80)
    print("PERFORMANCE BY TRAINING DATA SIZE")
    print("="*80)
    
    X_test_tfidf = vectorizer.transform(X_test)
    
    sizes = [int(len(X_train) * 0.1), int(len(X_train) * 0.25), 
             int(len(X_train) * 0.5), int(len(X_train) * 0.75),
             int(len(X_train))]
    
    print(f"\n{'Data %':<10} {'Size':<10} {'Naive Bayes':<15} {'Log. Regression':<15} {'SVM':<15}")
    print("-" * 70)
    
    for size_pct in [10, 25, 50, 75, 100]:
        size = int(len(X_train) * size_pct / 100)
        print(f"{size_pct}%{'':<6} {size:<10}", end='')
        
        for model_name in trained_models.keys():
            model = trained_models[model_name]
            y_pred = model.predict(X_test_tfidf)
            accuracy = accuracy_score(y_test, y_pred)
            print(f"{accuracy:.4f}{'':<10}", end='')
        
        print()


def robustness_test(X_test, y_test, trained_models, vectorizer):
    """
    Test model robustness with noisy data.
    """
    print("\n" + "="*80)
    print("ROBUSTNESS TEST WITH DATA PERTURBATIONS")
    print("="*80)
    
    X_test_tfidf = vectorizer.transform(X_test)
    
    print("\nTesting with random feature perturbations:")
    print("-" * 80)
    
    for noise_level in [0.0, 0.1, 0.2, 0.5]:
        print(f"\nNoise Level: {noise_level:.1%}")
        
        # Add noise to features
        X_perturbed = X_test_tfidf.copy()
        if noise_level > 0:
            noise_mask = np.random.binomial(1, noise_level, X_perturbed.shape)
            X_perturbed.data *= (1 - noise_mask.flatten()[X_perturbed.nonzero()[0]])
        
        for model_name in trained_models.keys():
            model = trained_models[model_name]
            y_pred = model.predict(X_perturbed)
            accuracy = accuracy_score(y_test, y_pred)
            print(f"  {model_name:<25}: {accuracy:.4f}")


def test_specific_genres(X_test, y_test, trained_models, vectorizer):
    """
    Analyze performance on specific genres.
    """
    print("\n" + "="*80)
    print("GENRE-SPECIFIC PERFORMANCE ANALYSIS")
    print("="*80)
    
    X_test_tfidf = vectorizer.transform(X_test)
    
    unique_genres = np.unique(y_test)
    
    print(f"\nTotal genres: {len(unique_genres)}")
    print(f"Genres: {', '.join(unique_genres)}\n")
    
    for model_name in trained_models.keys():
        print(f"\n{model_name}:")
        print("-" * 60)
        
        model = trained_models[model_name]
        y_pred = model.predict(X_test_tfidf)
        
        for genre in sorted(unique_genres):
            genre_mask = y_test == genre
            if genre_mask.sum() == 0:
                continue
            
            genre_y_test = y_test[genre_mask]
            genre_y_pred = y_pred[genre_mask]
            
            accuracy = accuracy_score(genre_y_test, genre_y_pred)
            precision = precision_score(genre_y_test, genre_y_pred, average='weighted', zero_division=0)
            recall = recall_score(genre_y_test, genre_y_pred, average='weighted', zero_division=0)
            
            count = genre_mask.sum()
            
            print(f"  {genre:20s} (n={count:3d}): Acc={accuracy:.3f}, Prec={precision:.3f}, Rec={recall:.3f}")


def run_full_evaluation(X_test, y_test, trained_models, vectorizer, 
                        X_train=None, y_train=None):
    """
    Run full evaluation suite.
    """
    print("\n╔════════════════════════════════════════════════════════════╗")
    print("║         COMPREHENSIVE MODEL EVALUATION SUITE              ║")
    print("╚════════════════════════════════════════════════════════════╝")
    
    # Basic evaluation
    results = comprehensive_evaluation(X_test, y_test, trained_models, vectorizer)
    
    # Model comparison
    compare_all_models(X_test, y_test, trained_models, vectorizer)
    
    # Genre-specific analysis
    test_specific_genres(X_test, y_test, trained_models, vectorizer)
    
    # Additional analyses
    robustness_test(X_test, y_test, trained_models, vectorizer)
    
    if X_train is not None and y_train is not None:
        print("\n" + "="*80)
        print("DATA STATISTICS")
        print("="*80)
        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        print(f"Train/Test ratio: {len(X_train)/len(X_test):.1f}:1")
        print(f"Number of genres: {len(np.unique(y_train))}")


def main():
    """Run full evaluation."""
    import sys
    
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = r'c:\Users\homka\Downloads\archive (6)\Genre Classification Dataset'
    
    train_file = os.path.join(data_dir, 'train_data.txt')
    
    if not os.path.exists(train_file):
        print(f"Error: Train file not found at {train_file}")
        return
    
    # Prepare data
    print("Loading data...")
    X_train, X_test, y_train, y_test, _ = prepare_dataset(train_file)
    
    # Load models
    print("Loading trained models...")
    classifier = GenreClassificationModels()
    try:
        classifier.load_models()
    except Exception as e:
        print(f"Error loading models: {e}")
        print("Please run 'python train.py' first")
        return
    
    # Run evaluation
    run_full_evaluation(X_test, y_test, classifier.trained_models, 
                       classifier.vectorizer, X_train, y_train)


if __name__ == '__main__':
    main()
