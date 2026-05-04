#!/usr/bin/env python
"""
Movie Genre Classification - Complete Workflow Script

This script demonstrates the complete workflow from data preparation
to model training, evaluation, and prediction.

Usage:
    python workflow.py <dataset_path> [--quick] [--full]

Examples:
    python workflow.py "c:/path/to/dataset"
    python workflow.py "dataset" --full
"""

import os
import sys
import argparse
from pathlib import Path


def setup_environment():
    """Setup and verify environment."""
    print("🔧 Setting up environment...")
    
    try:
        import numpy
        import pandas
        import sklearn
        import matplotlib
        import seaborn
        import joblib
        print("✓ All dependencies available")
        return True
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        print("Run: pip install -r requirements.txt")
        return False


def train_models(data_path, quick_mode=False):
    """Train all models."""
    print("\n" + "="*70)
    print("📚 TRAINING MODELS")
    print("="*70)
    
    from data_loader import prepare_dataset
    from models import GenreClassificationModels
    from visualization import plot_model_comparison, plot_confusion_matrices
    
    train_file = os.path.join(data_path, 'train_data.txt')
    
    if not os.path.exists(train_file):
        print(f"✗ Train file not found: {train_file}")
        return False
    
    # Load data
    print("\n📂 Loading data...")
    X_train, X_test, y_train, y_test, df_train = prepare_dataset(train_file)
    
    # Train models
    print("\n🤖 Training classifiers...")
    classifier = GenreClassificationModels(
        max_features=3000 if quick_mode else 5000
    )
    classifier.train(X_train, y_train)
    
    # Evaluate
    print("\n📊 Evaluating models...")
    classifier.evaluate(X_test, y_test)
    
    # Detailed report
    if not quick_mode:
        classifier.detailed_report(X_test, y_test)
    
    # Save
    print("\n💾 Saving models...")
    classifier.save_models()
    
    # Visualizations
    if not quick_mode:
        print("\n📈 Generating visualizations...")
        X_test_tfidf = classifier.vectorizer.transform(X_test)
        plot_model_comparison(classifier.models, classifier.trained_models, 
                             X_test_tfidf, y_test, classifier.results)
        plot_confusion_matrices(classifier.models, classifier.trained_models, 
                               X_test_tfidf, y_test)
    
    return True


def evaluate_models(data_path):
    """Run comprehensive evaluation."""
    print("\n" + "="*70)
    print("📋 COMPREHENSIVE EVALUATION")
    print("="*70)
    
    from data_loader import prepare_dataset
    from models import GenreClassificationModels
    from evaluate import run_full_evaluation
    
    train_file = os.path.join(data_path, 'train_data.txt')
    
    if not os.path.exists(train_file):
        print(f"✗ Train file not found: {train_file}")
        return False
    
    # Load data
    X_train, X_test, y_train, y_test, _ = prepare_dataset(train_file)
    
    # Load models
    classifier = GenreClassificationModels()
    try:
        classifier.load_models()
    except FileNotFoundError:
        print("✗ Trained models not found. Train models first.")
        return False
    
    # Run evaluation
    run_full_evaluation(X_test, y_test, classifier.trained_models, 
                       classifier.vectorizer, X_train, y_train)
    
    return True


def analyze_models(data_path):
    """Perform advanced analysis."""
    print("\n" + "="*70)
    print("🔬 ADVANCED MODEL ANALYSIS")
    print("="*70)
    
    from data_loader import prepare_dataset
    from models import GenreClassificationModels
    from analysis import (
        print_feature_analysis,
        plot_feature_importance_by_genre,
        vocabulary_stats
    )
    
    train_file = os.path.join(data_path, 'train_data.txt')
    
    if not os.path.exists(train_file):
        print(f"✗ Train file not found: {train_file}")
        return False
    
    # Load data and models
    X_train, X_test, y_train, y_test, _ = prepare_dataset(train_file)
    
    classifier = GenreClassificationModels()
    try:
        classifier.load_models()
    except FileNotFoundError:
        print("✗ Trained models not found. Train models first.")
        return False
    
    # Analysis
    model = classifier.trained_models['Logistic Regression']
    
    print("\n📝 Feature Analysis:")
    print_feature_analysis(model, classifier.vectorizer, X_train, y_train)
    
    print("\n📚 Vocabulary Statistics:")
    vocabulary_stats(classifier.vectorizer)
    
    print("\n📊 Feature Importance by Genre:")
    plot_feature_importance_by_genre(model, classifier.vectorizer, X_train, y_train)
    
    return True


def make_predictions(data_path):
    """Make predictions on test data."""
    print("\n" + "="*70)
    print("🎬 MAKING PREDICTIONS")
    print("="*70)
    
    from data_loader import prepare_final_test_data
    from models import GenreClassificationModels
    
    test_file = os.path.join(data_path, 'test_data.txt')
    
    if not os.path.exists(test_file):
        print(f"⚠️  Test file not found: {test_file}")
        return True
    
    # Load models
    classifier = GenreClassificationModels()
    try:
        classifier.load_models()
    except FileNotFoundError:
        print("✗ Trained models not found. Train models first.")
        return False
    
    # Make predictions
    print("\n📂 Loading test data...")
    X_test, df_test = prepare_final_test_data(test_file)
    
    print(f"🔍 Predicting genres for {len(X_test)} movies...")
    predictions, confidence = classifier.predict_with_confidence(
        X_test, model_name='Logistic Regression'
    )
    
    # Display results
    print("\n📊 Predictions:")
    print("-" * 70)
    
    for i in range(min(20, len(predictions))):
        print(f"{i+1:2d}. {df_test.iloc[i]['title']:40s} → {predictions[i]:15s}", end="")
        if confidence is not None:
            print(f" ({confidence[i]:.1%})")
        else:
            print()
    
    # Save predictions
    output_file = 'predictions.txt'
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, (movie_id, genre, conf) in enumerate(zip(
            df_test['id'].values, predictions, confidence
        )):
            f.write(f"{movie_id}|{df_test.iloc[i]['title']}|{genre}|{conf:.2%}\n")
    
    print(f"\n✓ Predictions saved to {output_file}")
    return True


def run_examples():
    """Run example demonstrations."""
    print("\n" + "="*70)
    print("💡 RUNNING EXAMPLES")
    print("="*70)
    
    import examples
    
    print("\n📝 Example: Making Predictions")
    examples.example_predictions()
    
    print("\n📊 Example: Model Comparison")
    examples.example_cross_model_comparison()


def interactive_workflow(data_path):
    """Interactive menu for workflow."""
    print("\n" + "="*70)
    print("📋 MOVIE GENRE CLASSIFICATION - INTERACTIVE MENU")
    print("="*70)
    
    while True:
        print("\n🎯 Available Options:")
        print("  1. Train Models")
        print("  2. Evaluate Models")
        print("  3. Analyze Models")
        print("  4. Make Predictions")
        print("  5. Run Examples")
        print("  6. Full Workflow (1-5)")
        print("  0. Exit")
        
        choice = input("\nSelect option (0-6): ").strip()
        
        if choice == '1':
            train_models(data_path)
        elif choice == '2':
            evaluate_models(data_path)
        elif choice == '3':
            analyze_models(data_path)
        elif choice == '4':
            make_predictions(data_path)
        elif choice == '5':
            run_examples()
        elif choice == '6':
            train_models(data_path)
            evaluate_models(data_path)
            make_predictions(data_path)
            print("\n✓ Full workflow completed!")
        elif choice == '0':
            print("\n👋 Goodbye!")
            break
        else:
            print("❌ Invalid option. Please try again.")


def main():
    """Main workflow."""
    parser = argparse.ArgumentParser(
        description='Movie Genre Classification Complete Workflow'
    )
    parser.add_argument(
        'data_path',
        nargs='?',
        default=r'c:\Users\homka\Downloads\archive (6)\Genre Classification Dataset',
        help='Path to dataset directory'
    )
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Run in quick mode (fewer features, no detailed reports)'
    )
    parser.add_argument(
        '--full',
        action='store_true',
        help='Run full workflow (train, evaluate, analyze, predict)'
    )
    parser.add_argument(
        '--train',
        action='store_true',
        help='Train models'
    )
    parser.add_argument(
        '--evaluate',
        action='store_true',
        help='Evaluate trained models'
    )
    parser.add_argument(
        '--analyze',
        action='store_true',
        help='Analyze trained models'
    )
    parser.add_argument(
        '--predict',
        action='store_true',
        help='Make predictions on test data'
    )
    parser.add_argument(
        '--examples',
        action='store_true',
        help='Run example demonstrations'
    )
    
    args = parser.parse_args()
    
    # Setup
    print("╔════════════════════════════════════════════════════════════╗")
    print("║   MOVIE GENRE CLASSIFICATION - COMPLETE WORKFLOW          ║")
    print("╚════════════════════════════════════════════════════════════╝")
    
    if not setup_environment():
        return
    
    data_path = args.data_path
    
    # Verify data path
    if not os.path.exists(data_path):
        print(f"\n❌ Error: Data path not found: {data_path}")
        return
    
    print(f"\n📁 Using dataset: {data_path}")
    
    # Determine action
    if args.full:
        print("\n🔄 Running full workflow...")
        train_models(data_path, args.quick)
        evaluate_models(data_path)
        make_predictions(data_path)
        print("\n✓ Full workflow completed!")
    
    elif args.train:
        train_models(data_path, args.quick)
    
    elif args.evaluate:
        evaluate_models(data_path)
    
    elif args.analyze:
        analyze_models(data_path)
    
    elif args.predict:
        make_predictions(data_path)
    
    elif args.examples:
        run_examples()
    
    else:
        # Interactive mode if no specific action provided
        interactive_workflow(data_path)
    
    print("\n" + "="*70)
    print("✓ Workflow completed!")
    print("="*70)


if __name__ == '__main__':
    main()
