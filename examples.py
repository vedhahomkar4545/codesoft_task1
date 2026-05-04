"""
Advanced examples and testing utilities.
"""

import os
from models import GenreClassificationModels
from data_loader import prepare_dataset, prepare_final_test_data, preprocess_text
from analysis import (
    print_feature_analysis,
    plot_feature_importance_by_genre,
    vocabulary_stats,
    analyze_misclassifications,
    compare_model_predictions
)


def example_basic_training():
    """
    Example 1: Basic training and evaluation.
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: BASIC TRAINING AND EVALUATION")
    print("="*70)
    
    # Prepare data
    X_train, X_test, y_train, y_test, df_train = prepare_dataset(
        r'c:\Users\homka\Downloads\archive (6)\Genre Classification Dataset\train_data.txt'
    )
    
    # Train models
    classifier = GenreClassificationModels()
    classifier.train(X_train, y_train)
    
    # Evaluate
    classifier.evaluate(X_test, y_test)
    
    # Save
    classifier.save_models()


def example_feature_analysis():
    """
    Example 2: Analyze which features matter for each genre.
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: FEATURE IMPORTANCE ANALYSIS")
    print("="*70)
    
    # Load pre-trained model
    classifier = GenreClassificationModels()
    classifier.load_models()
    
    # Prepare data for analysis
    X_train, X_test, y_train, y_test, df_train = prepare_dataset(
        r'c:\Users\homka\Downloads\archive (6)\Genre Classification Dataset\train_data.txt'
    )
    
    # Get Logistic Regression model
    model = classifier.trained_models['Logistic Regression']
    
    # Print feature analysis
    print_feature_analysis(model, classifier.vectorizer, X_train, y_train)
    
    # Plot feature importance
    plot_feature_importance_by_genre(model, classifier.vectorizer, X_train, y_train)
    
    # Print vocabulary stats
    vocabulary_stats(classifier.vectorizer)


def example_predictions():
    """
    Example 3: Make predictions on custom texts.
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: CUSTOM PREDICTIONS")
    print("="*70)
    
    # Load model
    classifier = GenreClassificationModels()
    classifier.load_models()
    
    # Example movie descriptions
    examples = [
        "A brilliant detective with OCD investigates a series of gruesome murders in the city.",
        "Two rival ice skaters must put aside their differences to win the Olympics.",
        "An alien spacecraft crash-lands on Earth and an expert is called to communicate with them.",
        "A documentary exploring the hidden world of deep-sea creatures never before seen.",
        "A young orphan discovers he is a wizard and must attend a magical school.",
    ]
    
    print("\nMaking predictions using Logistic Regression:\n")
    
    for i, description in enumerate(examples, 1):
        # Preprocess
        processed = preprocess_text(description)
        
        # Predict with confidence
        predictions, confidence = classifier.predict_with_confidence(
            [processed], model_name='Logistic Regression'
        )
        
        print(f"{i}. Description: {description[:60]}...")
        print(f"   Predicted Genre: {predictions[0]}")
        if confidence is not None:
            print(f"   Confidence: {confidence[0]:.1%}")
        print()


def example_cross_model_comparison():
    """
    Example 4: Compare predictions across all models.
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: CROSS-MODEL COMPARISON")
    print("="*70)
    
    # Load model
    classifier = GenreClassificationModels()
    classifier.load_models()
    
    # Test description
    test_desc = [preprocess_text(
        "A group of teenagers face supernatural forces in their small hometown."
    )]
    
    print("\nComparing all models on the same description:\n")
    print("Description: 'A group of teenagers face supernatural forces...'")
    print("-" * 70)
    
    compare_model_predictions(
        classifier.models,
        classifier.trained_models,
        test_desc,
        classifier.vectorizer
    )


def example_misclassification_analysis():
    """
    Example 5: Analyze misclassified examples.
    """
    print("\n" + "="*70)
    print("EXAMPLE 5: MISCLASSIFICATION ANALYSIS")
    print("="*70)
    
    # Prepare data
    X_train, X_test, y_train, y_test, df_train = prepare_dataset(
        r'c:\Users\homka\Downloads\archive (6)\Genre Classification Dataset\train_data.txt'
    )
    
    # Load model
    classifier = GenreClassificationModels()
    classifier.load_models()
    
    # Make predictions
    X_test_tfidf = classifier.vectorizer.transform(X_test)
    model = classifier.trained_models['Logistic Regression']
    y_pred = model.predict(X_test_tfidf)
    
    # Analyze misclassifications
    analyze_misclassifications(y_test, y_pred, X_test, n_samples=5)


def example_batch_prediction():
    """
    Example 6: Batch prediction on final test set.
    """
    print("\n" + "="*70)
    print("EXAMPLE 6: BATCH PREDICTION ON TEST SET")
    print("="*70)
    
    # Load model
    classifier = GenreClassificationModels()
    classifier.load_models()
    
    # Prepare test data
    test_file = r'c:\Users\homka\Downloads\archive (6)\Genre Classification Dataset\test_data.txt'
    
    if os.path.exists(test_file):
        X_test, df_test = prepare_final_test_data(test_file)
        
        # Make predictions
        predictions = classifier.predict(X_test, model_name='Logistic Regression')
        predictions_conf, confidence = classifier.predict_with_confidence(
            X_test, model_name='Logistic Regression'
        )
        
        print(f"\nPredicted genres for {len(predictions)} movies:\n")
        
        for i in range(min(15, len(predictions))):
            print(f"{i+1:2d}. {df_test.iloc[i]['title']:40s} → {predictions[i]:15s}", end="")
            if confidence is not None:
                print(f" (confidence: {confidence[i]:.1%})")
            else:
                print()


def example_model_performance_stats():
    """
    Example 7: Get detailed performance statistics.
    """
    print("\n" + "="*70)
    print("EXAMPLE 7: DETAILED PERFORMANCE STATISTICS")
    print("="*70)
    
    # Prepare data
    X_train, X_test, y_train, y_test, df_train = prepare_dataset(
        r'c:\Users\homka\Downloads\archive (6)\Genre Classification Dataset\train_data.txt'
    )
    
    # Load and evaluate models
    classifier = GenreClassificationModels()
    classifier.load_models()
    classifier.evaluate(X_test, y_test)
    
    # Print detailed report
    print("\n" + "-"*70)
    print("DETAILED CLASSIFICATION REPORT")
    print("-"*70)
    classifier.detailed_report(X_test, y_test)


def run_all_examples():
    """
    Run all examples sequentially.
    """
    print("\n╔════════════════════════════════════════════════════════════╗")
    print("║           ADVANCED EXAMPLES AND DEMONSTRATIONS            ║")
    print("╚════════════════════════════════════════════════════════════╝")
    
    try:
        example_predictions()
        
        if os.path.exists('saved_models'):
            example_feature_analysis()
            example_cross_model_comparison()
            example_batch_prediction()
            example_model_performance_stats()
        else:
            print("\nNote: Some examples require trained models.")
            print("Run 'python train.py' first to train models.")
            
    except Exception as e:
        print(f"\nError running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    import sys
    
    # Run specific example if requested
    if len(sys.argv) > 1:
        example_name = sys.argv[1].lower()
        
        examples = {
            'basic': example_basic_training,
            'features': example_feature_analysis,
            'predictions': example_predictions,
            'compare': example_cross_model_comparison,
            'misclass': example_misclassification_analysis,
            'batch': example_batch_prediction,
            'stats': example_model_performance_stats,
            'all': run_all_examples,
        }
        
        if example_name in examples:
            examples[example_name]()
        else:
            print(f"Unknown example: {example_name}")
            print("Available examples:")
            for name in examples.keys():
                print(f"  - {name}")
    else:
        # Run all examples by default
        run_all_examples()
