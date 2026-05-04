"""
Main training script for genre classification model.
"""

import sys
import os
import numpy as np
from pathlib import Path

# Import custom modules
from data_loader import prepare_dataset, prepare_final_test_data, preprocess_text
from models import GenreClassificationModels
from visualization import plot_model_comparison, plot_confusion_matrices


def main():
    """Main training pipeline."""
    
    print("╔════════════════════════════════════════════════════════════╗")
    print("║          MOVIE GENRE CLASSIFICATION MODEL                 ║")
    print("║  Predicting genres based on plot descriptions             ║")
    print("╚════════════════════════════════════════════════════════════╝")
    
    # Check if data path is provided
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        # Default path
        data_dir = r'c:\Users\homka\Downloads\archive (6)\Genre Classification Dataset'
    
    train_file = os.path.join(data_dir, 'train_data.txt')
    test_file = os.path.join(data_dir, 'test_data.txt')
    
    if not os.path.exists(train_file):
        print(f"Error: Train file not found at {train_file}")
        return
    
    # Step 1: Load and prepare data
    print("\n" + "="*60)
    print("STEP 1: LOADING AND PREPARING DATA")
    print("="*60)
    
    X_train, X_test, y_train, y_test, df_train = prepare_dataset(train_file)
    
    print(f"\nDataset split:")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    print(f"  Training features (before vectorization): Text descriptions")
    
    # Step 2: Initialize and train models
    print("\n" + "="*60)
    print("STEP 2: INITIALIZING AND TRAINING MODELS")
    print("="*60)
    
    classifier = GenreClassificationModels(max_features=5000, max_df=0.95, min_df=5)
    classifier.train(X_train, y_train)
    
    # Step 3: Evaluate models
    print("\n" + "="*60)
    print("STEP 3: EVALUATING MODELS ON TEST SET")
    print("="*60)
    
    classifier.evaluate(X_test, y_test)
    
    # Step 4: Detailed report
    classifier.detailed_report(X_test, y_test)
    
    # Step 5: Save models
    print("\n" + "="*60)
    print("STEP 5: SAVING TRAINED MODELS")
    print("="*60)
    
    classifier.save_models('saved_models')
    
    # Step 6: Visualizations
    print("\n" + "="*60)
    print("STEP 6: GENERATING VISUALIZATIONS")
    print("="*60)
    
    X_test_tfidf = classifier.vectorizer.transform(X_test)
    plot_model_comparison(classifier.models, classifier.trained_models, 
                         X_test_tfidf, y_test, classifier.results)
    plot_confusion_matrices(classifier.models, classifier.trained_models, 
                           X_test_tfidf, y_test)
    
    # Step 7: Example predictions (if test file exists)
    if os.path.exists(test_file):
        print("\n" + "="*60)
        print("STEP 7: SAMPLE PREDICTIONS ON FINAL TEST SET")
        print("="*60)
        
        X_final_test, df_test = prepare_final_test_data(test_file)
        
        # Use Logistic Regression for final predictions
        predictions = classifier.predict(X_final_test, model_name='Logistic Regression')
        predictions_conf, confidence = classifier.predict_with_confidence(
            X_final_test, model_name='Logistic Regression'
        )
        
        print(f"\nPredictions for first 10 test samples:")
        print("-" * 60)
        
        for i in range(min(10, len(X_final_test))):
            print(f"\nSample {i+1}:")
            print(f"  Title: {df_test.iloc[i]['title']}")
            print(f"  Description: {X_final_test[i][:100]}...")
            print(f"  Predicted Genre: {predictions[i]}")
            if confidence is not None:
                print(f"  Confidence: {confidence[i]:.2%}")
    
    # Step 8: Interactive prediction
    print("\n" + "="*60)
    print("STEP 8: INTERACTIVE PREDICTION")
    print("="*60)
    
    print("\nYou can now use the model to predict genres for custom movie descriptions.")
    print("Run: python predict.py")
    
    print("\n" + "="*60)
    print("✓ TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)


if __name__ == '__main__':
    main()
