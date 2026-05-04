# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Prepare Your Dataset
Ensure your dataset has the following structure:

**train_data.txt:**
```
ID ::: TITLE ::: GENRE ::: DESCRIPTION
1 ::: Movie Title ::: drama ::: Plot summary text...
```

**test_data.txt:**
```
ID ::: TITLE ::: DESCRIPTION
1 ::: Movie Title ::: Plot summary text...
```

### Step 3: Train the Model
```bash
python train.py "path/to/your/dataset"
```

This will:
- Load and preprocess the data
- Train three different classifiers
- Evaluate models on test set
- Save trained models
- Generate visualization plots

### Step 4: Make Predictions

**Interactive Mode:**
```bash
python predict.py
```

Then enter movie descriptions to predict their genres!

**Batch Mode:**
```bash
python predict.py batch my_descriptions.txt
```

## 📊 What You'll See

### During Training:
```
============================================================
MOVIE GENRE CLASSIFICATION MODEL
============================================================

STEP 1: LOADING AND PREPARING DATA
============================================================

Genre Distribution in Training Data:
drama               450
thriller            380
...

STEP 2: INITIALIZING AND TRAINING MODELS
============================================================

Vectorizing training data...
TF-IDF matrix shape: (8000, 5000)
Training Naive Bayes...
✓ Naive Bayes trained successfully

STEP 3: EVALUATING MODELS ON TEST SET
============================================================

Logistic Regression:
- Accuracy:  0.7234
- Precision: 0.7156
- Recall:    0.7234
- F1-Score:  0.7165
```

### Output Files:
- `model_comparison.png` - Performance comparison chart
- `confusion_matrices.png` - Confusion matrices for each model
- `saved_models/` - Directory containing trained models

## 🎯 Model Comparison

| Model | Speed | Accuracy | Interpretability |
|-------|-------|----------|-----------------|
| Naive Bayes | ⚡ Very Fast | ⭐ ~70% | ⭐⭐⭐ Excellent |
| Logistic Regression | ⚡ Fast | ⭐⭐ ~73% | ⭐⭐⭐ Good |
| SVM | 🐢 Slow | ⭐⭐ ~75% | ⭐⭐ Fair |

## 💡 Use Cases

### Use Case 1: Bulk Categorization
If you have 1000s of movies to categorize:
```bash
python predict.py batch all_movies.txt > predictions.txt
```

### Use Case 2: Real-time Classification
For a streaming service or API:
```python
from models import GenreClassificationModels

classifier = GenreClassificationModels()
classifier.load_models()

# Make instant predictions
genre = classifier.predict([description])[0]
```

### Use Case 3: Genre Distribution Analysis
```python
from train import prepare_dataset
from visualization import plot_genre_distribution

df_train = prepare_dataset('train_data.txt')
plot_genre_distribution(df_train)
```

## 🔧 Customization

### Adjust Model Parameters

Edit `models.py`:
```python
classifier = GenreClassificationModels(
    max_features=3000,    # Use fewer features for speed
    max_df=0.9,          # More aggressive filtering
    min_df=10            # Require words in at least 10 docs
)
```

### Change Models Used

Edit `models.py` dictionary:
```python
self.models = {
    'RandomForest': RandomForestClassifier(),  # Add new
    'Naive Bayes': MultinomialNB(alpha=0.5),   # Adjust
    # Remove 'SVM' to skip training it
}
```

### Adjust Text Preprocessing

Edit `data_loader.py`:
```python
def preprocess_text(text):
    # Add your custom preprocessing steps
    text = text.lower()
    # ... more steps
    return text
```

## 📈 Performance Tips

### For Better Accuracy:
1. **More Data**: Larger datasets improve model performance
2. **Better Features**: TF-IDF is good, but consider using word embeddings
3. **Hyperparameter Tuning**: Experiment with different settings
4. **Ensemble Methods**: Combine multiple models

### For Faster Predictions:
1. **Use Naive Bayes**: Fastest inference
2. **Reduce Features**: Lower `max_features` in TF-IDF
3. **Caching**: Cache vectorized representations
4. **Batch Processing**: Process multiple texts at once

## 🐛 Troubleshooting

**Q: "Module not found" error**
- A: Run `pip install -r requirements.txt`

**Q: Models not found when predicting**
- A: Run training first: `python train.py <dataset_path>`

**Q: Low accuracy**
- A: Check data quality, increase dataset size, try different parameters

**Q: Memory error**
- A: Reduce `max_features` or use batching for large datasets

## 📚 Learn More

- Read full documentation in `README.md`
- Check example code in `predict.py`
- Review analysis utilities in `analysis.py`
- Explore model configurations in `config.py`

## 🎓 Example Workflow

```python
# 1. Load trained model
from models import GenreClassificationModels
classifier = GenreClassificationModels()
classifier.load_models()

# 2. Prepare your data
from data_loader import preprocess_text
description = "A haunting tale of love and mystery..."
processed = preprocess_text(description)

# 3. Get prediction with confidence
predictions, confidence = classifier.predict_with_confidence(
    [processed], 
    model_name='Logistic Regression'
)

# 4. Use the results
genre = predictions[0]
confidence_score = confidence[0]
print(f"Genre: {genre}, Confidence: {confidence_score:.1%}")
```

## 🎉 Next Steps

1. ✅ Install requirements
2. ✅ Run training on your dataset
3. ✅ Test predictions
4. ✅ Explore visualization outputs
5. ✅ Integrate into your application!

---

**Need help?** Check the README.md file for more detailed documentation.
