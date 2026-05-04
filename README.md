# Movie Genre Classification Model

A machine learning project for predicting movie genres based on plot summaries using multiple classifiers and TF-IDF feature extraction.

## Overview

This project implements a complete ML pipeline for movie genre classification that includes:

- **Multiple Classifiers**: Naive Bayes, Logistic Regression, and Support Vector Machines (SVM)
- **Feature Extraction**: TF-IDF (Term Frequency-Inverse Document Frequency) with n-grams
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, and F1-Score metrics
- **Visualization**: Model comparison charts and confusion matrices
- **Interactive Prediction**: Web-like interface for predicting genres on new descriptions

## Project Structure

```
task1/
├── data_loader.py          # Data loading and preprocessing module
├── models.py               # ML model definitions and training logic
├── train.py                # Main training script
├── predict.py              # Interactive prediction interface
├── visualization.py        # Plotting and visualization utilities
├── requirements.txt        # Python package dependencies
├── README.md               # This file
└── saved_models/           # Directory for storing trained models (created after training)
    ├── tfidf_vectorizer.pkl
    ├── Naive_Bayes.pkl
    ├── Logistic_Regression.pkl
    ├── SVM.pkl
    └── results.json
```

## Installation

### Prerequisites
- Python 3.7 or higher
- pip (Python package installer)

### Setup

1. **Clone/Download the project**
   ```bash
   cd task1
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Training the Model

Run the training script with your dataset:

```bash
python train.py "path/to/Genre Classification Dataset"
```

Or use default path (if dataset is in the expected location):
```bash
python train.py
```

**What happens during training:**
- Loads and preprocesses movie plot descriptions
- Splits data into training (80%) and test (20%) sets
- Vectorizes text using TF-IDF
- Trains three different classifiers
- Evaluates models on test set
- Generates visualizations
- Saves trained models for future use

**Output:**
- Console report with metrics for each model
- `model_comparison.png` - Bar charts comparing model performance
- `confusion_matrices.png` - Confusion matrices for each classifier
- `saved_models/` directory with trained models and results

### 2. Making Predictions

#### Interactive Mode
```bash
python predict.py
```

Features:
- Enter movie plot descriptions to predict genres
- Switch between different trained models
- Real-time confidence scores
- Type 'quit' to exit, 'model' to change classifier

#### Batch Prediction
```bash
python predict.py batch descriptions.txt
```

Where `descriptions.txt` contains one description per line.

## Models and Techniques

### Feature Extraction: TF-IDF
- **Max Features**: 5,000 most important terms
- **N-grams**: Both unigrams (1-word) and bigrams (2-word phrases)
- **Filtering**: Removes common English stop words
- **Document Frequency**: Filters out extremely common or rare terms

### Classifiers

#### 1. Naive Bayes (Multinomial)
- **Pros**: Fast, good baseline, works well with sparse data
- **Algorithm**: Uses Bayes' theorem with independence assumption
- **Best for**: Quick predictions, interpretable results
- **Alpha (smoothing)**: 1.0

#### 2. Logistic Regression
- **Pros**: Excellent balance of accuracy and speed, produces confidence scores
- **Algorithm**: Probabilistic linear classifier
- **Best for**: Production systems, explainability
- **Max Iterations**: 1,000

#### 3. Support Vector Machine (SVM)
- **Pros**: Often achieves highest accuracy, handles high-dimensional data well
- **Algorithm**: Linear SVC (Support Vector Classifier)
- **Best for**: Maximum accuracy when speed isn't critical
- **Max Iterations**: 2,000

## Evaluation Metrics

The models are evaluated using:

- **Accuracy**: Percentage of correct predictions overall
- **Precision**: Of predicted positives, how many are actually positive
- **Recall**: Of actual positives, how many did we catch
- **F1-Score**: Harmonic mean of precision and recall

Example output:
```
Logistic Regression:
Accuracy:  0.7234
Precision: 0.7156
Recall:    0.7234
F1-Score:  0.7165
```

## Dataset Format

### Training Data (`train_data.txt`)
```
ID ::: TITLE ::: GENRE ::: DESCRIPTION
1 ::: Movie Title ::: drama ::: Plot summary text here...
2 ::: Another Movie ::: thriller ::: Another plot summary...
```

### Test Data (`test_data.txt`)
```
ID ::: TITLE ::: DESCRIPTION
1 ::: Movie Title ::: Plot summary text here...
```

## Advanced Usage

### Custom Training Parameters

Modify `models.py` to adjust:
```python
classifier = GenreClassificationModels(
    max_features=5000,    # Maximum TF-IDF features
    max_df=0.95,         # Ignore terms in >95% of documents
    min_df=5             # Ignore terms in <5 documents
)
```

### Loading Pre-trained Models

```python
from models import GenreClassificationModels

classifier = GenreClassificationModels()
classifier.load_models('saved_models')

# Predict
predictions = classifier.predict(['Your movie description here'])
```

### Detailed Classification Report

After training, get per-class metrics:
```python
classifier.detailed_report(X_test, y_test)
```

## Performance Optimization

### For Better Accuracy:
1. Increase dataset size
2. Tune SVM parameters in `models.py`
3. Experiment with different n-gram ranges
4. Use more features in TF-IDF
5. Implement hyperparameter tuning with GridSearchCV

### For Faster Predictions:
1. Use Naive Bayes for production
2. Reduce max_features in TF-IDF
3. Use batch predictions instead of single predictions

## Troubleshooting

**Issue**: `ModuleNotFoundError: No module named 'sklearn'`
- **Solution**: Run `pip install -r requirements.txt`

**Issue**: `FileNotFoundError: train_data.txt`
- **Solution**: Provide correct path to dataset or place dataset in expected location

**Issue**: Memory error with large datasets
- **Solution**: Reduce `max_features` in TF-IDF vectorizer

**Issue**: Very low accuracy
- **Solution**: 
  - Check if descriptions are being properly preprocessed
  - Verify dataset quality
  - Increase min_df to remove noise
  - Try different models

## Example Code

```python
# Load trained model
from models import GenreClassificationModels
from data_loader import preprocess_text

classifier = GenreClassificationModels()
classifier.load_models('saved_models')

# Predict genre
description = "A detective investigates a mysterious murder in a small town..."
predictions = classifier.predict([description], model_name='Logistic Regression')
print(f"Predicted Genre: {predictions[0]}")

# Get confidence
predictions, confidence = classifier.predict_with_confidence(
    [description], 
    model_name='Logistic Regression'
)
print(f"Confidence: {confidence[0]:.1%}")
```

## Technical Details

### Text Preprocessing Pipeline:
1. Convert to lowercase
2. Remove URLs and special characters
3. Remove extra whitespace
4. (Stop words removed by TF-IDF)

### Train-Test Split:
- 80% training data
- 20% test data
- Stratified split (preserves class distribution)

### Feature Space:
- Sparse TF-IDF matrix
- Up to 5,000 features
- Both unigrams and bigrams

## Future Improvements

- [ ] Deep learning models (LSTM, BERT)
- [ ] Word embeddings (Word2Vec, FastText)
- [ ] Ensemble methods (voting, stacking)
- [ ] Hyperparameter optimization
- [ ] Cross-validation for better evaluation
- [ ] API endpoint for predictions
- [ ] Web interface

## Performance Benchmarks

Expected performance on typical movie dataset:
- **Naive Bayes**: ~70% accuracy (fast)
- **Logistic Regression**: ~73% accuracy (balanced)
- **SVM**: ~75% accuracy (slow but accurate)

Actual results depend on dataset quality and size.

## Author

Created as a comprehensive machine learning project for movie genre classification.

## License

MIT License - Feel free to use and modify for your projects.

## References

- Scikit-learn Documentation: https://scikit-learn.org/
- TF-IDF Concept: https://en.wikipedia.org/wiki/Tf%E2%80%93idf
- Text Classification: https://en.wikipedia.org/wiki/Text_classification

## Support

For questions or issues:
1. Check the Troubleshooting section
2. Review example code in this README
3. Inspect error messages in console output
4. Verify dataset format matches specifications
