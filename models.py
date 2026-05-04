"""
Machine learning models for genre classification.
Includes: Naive Bayes, Logistic Regression, and SVM classifiers.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline
import joblib
import json


class GenreClassificationModels:
    """
    Collection of classifiers for genre prediction.
    """
    
    def __init__(self, max_features=5000, max_df=0.95, min_df=5):
        """
        Initialize models with TF-IDF vectorization.
        
        Args:
            max_features: Maximum number of features for TF-IDF
            max_df: Ignore terms that appear in more than max_df fraction
            min_df: Ignore terms that appear in fewer than min_df documents
        """
        self.max_features = max_features
        self.max_df = max_df
        self.min_df = min_df
        
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            max_df=max_df,
            min_df=min_df,
            stop_words='english',
            ngram_range=(1, 2)  # Include both unigrams and bigrams
        )
        
        # Initialize classifiers
        self.models = {
            'Naive Bayes': MultinomialNB(alpha=1.0),
            'Logistic Regression': LogisticRegression(
                max_iter=1000, 
                random_state=42,
                multi_class='multinomial'
            ),
            'SVM': LinearSVC(max_iter=2000, random_state=42, dual='auto')
        }
        
        self.trained_models = {}
        self.results = {}
    
    def train(self, X_train, y_train):
        """
        Train all models.
        
        Args:
            X_train: Training descriptions
            y_train: Training genres
        """
        print("\n" + "="*60)
        print("TRAINING MODELS")
        print("="*60)
        
        # Fit vectorizer on training data
        print("\nVectorizing training data...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        print(f"TF-IDF matrix shape: {X_train_tfidf.shape}")
        print(f"Feature names (sample): {self.vectorizer.get_feature_names_out()[:10]}")
        
        # Train each model
        for model_name, model in self.models.items():
            print(f"\nTraining {model_name}...")
            model.fit(X_train_tfidf, y_train)
            self.trained_models[model_name] = model
            print(f"✓ {model_name} trained successfully")
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate all models on test set.
        
        Args:
            X_test: Test descriptions
            y_test: Test genres
        """
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Vectorize test data
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        for model_name, model in self.trained_models.items():
            print(f"\n{model_name}:")
            print("-" * 40)
            
            # Predictions
            y_pred = model.predict(X_test_tfidf)
            
            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            self.results[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'y_pred': y_pred
            }
            
            print(f"Accuracy:  {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall:    {recall:.4f}")
            print(f"F1-Score:  {f1:.4f}")
    
    def detailed_report(self, X_test, y_test):
        """
        Print detailed classification report.
        """
        print("\n" + "="*60)
        print("DETAILED CLASSIFICATION REPORT")
        print("="*60)
        
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        for model_name, model in self.trained_models.items():
            print(f"\n{model_name}:")
            print("-" * 40)
            y_pred = model.predict(X_test_tfidf)
            print(classification_report(y_test, y_pred, zero_division=0))
    
    def save_models(self, directory='saved_models'):
        """
        Save trained models and vectorizer to disk.
        """
        import os
        os.makedirs(directory, exist_ok=True)
        
        # Save vectorizer
        vectorizer_path = os.path.join(directory, 'tfidf_vectorizer.pkl')
        joblib.dump(self.vectorizer, vectorizer_path)
        print(f"✓ Vectorizer saved to {vectorizer_path}")
        
        # Save each model
        for model_name, model in self.trained_models.items():
            model_path = os.path.join(directory, f'{model_name.replace(" ", "_")}.pkl')
            joblib.dump(model, model_path)
            print(f"✓ {model_name} saved to {model_path}")
        
        # Save results as JSON
        results_path = os.path.join(directory, 'results.json')
        results_to_save = {}
        for model_name, metrics in self.results.items():
            results_to_save[model_name] = {
                'accuracy': float(metrics['accuracy']),
                'precision': float(metrics['precision']),
                'recall': float(metrics['recall']),
                'f1': float(metrics['f1'])
            }
        
        with open(results_path, 'w') as f:
            json.dump(results_to_save, f, indent=2)
        print(f"✓ Results saved to {results_path}")
    
    def load_models(self, directory='saved_models'):
        """
        Load trained models and vectorizer from disk.
        """
        import os
        
        vectorizer_path = os.path.join(directory, 'tfidf_vectorizer.pkl')
        self.vectorizer = joblib.load(vectorizer_path)
        print(f"✓ Vectorizer loaded from {vectorizer_path}")
        
        for model_name in self.models.keys():
            model_path = os.path.join(directory, f'{model_name.replace(" ", "_")}.pkl')
            model = joblib.load(model_path)
            self.trained_models[model_name] = model
            print(f"✓ {model_name} loaded from {model_path}")
    
    def predict(self, descriptions, model_name='Logistic Regression'):
        """
        Predict genres for new descriptions using specified model.
        
        Args:
            descriptions: List or array of movie descriptions
            model_name: Name of the model to use for prediction
            
        Returns:
            Predicted genres
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not trained. Available: {list(self.trained_models.keys())}")
        
        # Vectorize
        X_tfidf = self.vectorizer.transform(descriptions)
        
        # Predict
        model = self.trained_models[model_name]
        predictions = model.predict(X_tfidf)
        
        return predictions

    def _get_class_scores(self, model, X_tfidf):
        """
        Return per-class confidence scores for each sample.

        Prefer calibrated probabilities when available. Otherwise, convert
        decision scores into a probability-like distribution.
        """
        if hasattr(model, 'predict_proba'):
            return model.predict_proba(X_tfidf)

        if hasattr(model, 'decision_function'):
            scores = model.decision_function(X_tfidf)

            if scores.ndim == 1:
                scores = np.column_stack([-scores, scores])

            scores = scores - scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            return exp_scores / exp_scores.sum(axis=1, keepdims=True)

        predictions = model.predict(X_tfidf)
        class_labels = model.classes_
        scores = np.zeros((len(predictions), len(class_labels)), dtype=float)

        for row_index, label in enumerate(predictions):
            label_index = np.where(class_labels == label)[0][0]
            scores[row_index, label_index] = 1.0

        return scores

    def predict_top_genres(self, descriptions, model_name='Logistic Regression', top_k=3, threshold=0.0):
        """
        Predict the most likely genres with confidence scores.

        Returns a list of dictionaries, one per input description.
        Each dictionary contains the primary genre and ranked genres.
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not trained. Available: {list(self.trained_models.keys())}")

        X_tfidf = self.vectorizer.transform(descriptions)
        model = self.trained_models[model_name]
        class_scores = self._get_class_scores(model, X_tfidf)
        class_labels = model.classes_

        results = []
        for row_scores in class_scores:
            ranked_indices = np.argsort(row_scores)[::-1]
            ranked_pairs = [
                (class_labels[index], float(row_scores[index]))
                for index in ranked_indices
                if row_scores[index] >= threshold
            ][:top_k]

            if not ranked_pairs:
                best_index = int(np.argmax(row_scores))
                ranked_pairs = [(class_labels[best_index], float(row_scores[best_index]))]

            results.append({
                'primary_genre': ranked_pairs[0][0],
                'primary_confidence': ranked_pairs[0][1],
                'ranked_genres': ranked_pairs,
                'all_scores': {
                    class_labels[index]: float(row_scores[index])
                    for index in range(len(class_labels))
                },
            })

        return results
    
    def predict_with_confidence(self, descriptions, model_name='Logistic Regression'):
        """
        Predict genres with confidence scores.
        
        Args:
            descriptions: List or array of movie descriptions
            model_name: Name of the model to use for prediction
            
        Returns:
            Predicted genres and confidence scores
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not trained. Available: {list(self.trained_models.keys())}")
        
        X_tfidf = self.vectorizer.transform(descriptions)
        model = self.trained_models[model_name]
        class_scores = self._get_class_scores(model, X_tfidf)
        predictions = model.predict(X_tfidf)
        confidence = class_scores.max(axis=1)

        return predictions, confidence
