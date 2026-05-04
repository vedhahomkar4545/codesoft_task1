# Movie Genre Classification - Project Index

## 📖 Start Here

New to this project? **Read in this order:**

1. **[QUICKSTART.md](QUICKSTART.md)** ⚡ - Get running in 5 minutes
2. **[README.md](README.md)** 📚 - Complete documentation
3. **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** 📋 - Technical overview

## 🚀 Quick Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Train models
python train.py "path/to/dataset"

# Make predictions
python predict.py

# Full workflow
python workflow.py --full "path/to/dataset"

# Run examples
python examples.py all

# Comprehensive evaluation
python evaluate.py "path/to/dataset"
```

## 📁 File Guide

### 🎓 Core ML Components
- **[data_loader.py](data_loader.py)** - Load and preprocess data
- **[models.py](models.py)** - Train and manage ML models
- **[train.py](train.py)** - Main training pipeline
- **[predict.py](predict.py)** - Interactive predictions

### 📊 Analysis & Visualization
- **[visualization.py](visualization.py)** - Generate plots and charts
- **[analysis.py](analysis.py)** - Feature importance and analysis
- **[evaluate.py](evaluate.py)** - Comprehensive model evaluation
- **[examples.py](examples.py)** - Example demonstrations

### ⚙️ Workflow & Configuration
- **[workflow.py](workflow.py)** - Orchestrated ML pipeline
- **[config.py](config.py)** - Configuration settings

### 📖 Documentation
- **[README.md](README.md)** - Full technical documentation
- **[QUICKSTART.md](QUICKSTART.md)** - Quick start guide
- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** - Project overview
- **[INDEX.md](INDEX.md)** - This file

### 📦 Dependencies
- **[requirements.txt](requirements.txt)** - Python packages

## 🎯 Use Case Guide

### I want to...

**Train a model**
```bash
python train.py "path/to/dataset"
```
→ See: [train.py](train.py), [data_loader.py](data_loader.py), [models.py](models.py)

**Make predictions**
```bash
python predict.py
```
→ See: [predict.py](predict.py), [QUICKSTART.md](QUICKSTART.md)

**Analyze model performance**
```bash
python evaluate.py "path/to/dataset"
```
→ See: [evaluate.py](evaluate.py), [analysis.py](analysis.py)

**Understand feature importance**
```bash
python examples.py features
```
→ See: [analysis.py](analysis.py), [examples.py](examples.py)

**Run the complete workflow**
```bash
python workflow.py --full "path/to/dataset"
```
→ See: [workflow.py](workflow.py)

**See example usage**
```bash
python examples.py all
```
→ See: [examples.py](examples.py)

## 📚 Learning Path

### Beginner
1. Read [QUICKSTART.md](QUICKSTART.md)
2. Run `python train.py "dataset_path"`
3. Run `python predict.py`
4. Try `python examples.py predictions`

### Intermediate
1. Read [README.md](README.md)
2. Explore [config.py](config.py) to understand parameters
3. Run `python examples.py features`
4. Modify parameters and retrain

### Advanced
1. Read [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)
2. Study [models.py](models.py) implementation
3. Run `python evaluate.py "dataset_path"`
4. Implement custom features in [data_loader.py](data_loader.py)

## 🔧 Configuration & Customization

**Adjust model parameters**: Edit [config.py](config.py)

**Change preprocessing**: Edit `preprocess_text()` in [data_loader.py](data_loader.py)

**Add new classifiers**: Edit `self.models` in [models.py](models.py)

**Create custom visualizations**: Add functions in [visualization.py](visualization.py)

## 📊 Models Available

| Model | Speed | Accuracy | Best For |
|-------|-------|----------|----------|
| **Naive Bayes** | ⚡ Fastest | ~70% | Quick baseline |
| **Logistic Regression** | ⚡ Fast | ~73% | Production (recommended) |
| **SVM** | 🐢 Slower | ~75% | Maximum accuracy |

## 🎓 Key Concepts

### TF-IDF (Term Frequency-Inverse Document Frequency)
- Converts text to numerical features
- Weights terms by importance
- Removes common words automatically
- More details: See [models.py](models.py) line ~30

### Machine Learning Pipeline
```
Raw Text → Preprocessing → TF-IDF Vectorization → ML Classifier → Predictions
```

### Model Evaluation
- **Accuracy**: Overall correctness
- **Precision**: How many predicted positives are correct
- **Recall**: How many actual positives are found
- **F1-Score**: Balance of precision and recall

## 💡 Tips & Tricks

### For Better Accuracy
1. Increase training data
2. Adjust TF-IDF parameters
3. Try different models
4. Use ensemble methods

### For Faster Performance
1. Use Naive Bayes
2. Reduce `max_features`
3. Batch process predictions

### For Production
1. Save models: `classifier.save_models()`
2. Load models: `classifier.load_models()`
3. Deploy with prediction API

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| "Module not found" | Run `pip install -r requirements.txt` |
| "File not found" | Check dataset path |
| Low accuracy | Check data quality, increase dataset |
| Memory error | Reduce `max_features` in [config.py](config.py) |
| Slow predictions | Use Naive Bayes or reduce features |

## 📈 Project Statistics

- **Total Python Files**: 10
- **Lines of Code**: ~2,500+
- **Models Implemented**: 3
- **Classifiers**: Naive Bayes, Logistic Regression, SVM
- **Feature Engineering**: TF-IDF with n-grams
- **Evaluation Metrics**: 8+ metrics
- **Documentation**: 3,000+ lines

## 🔗 Quick Links

**Main Scripts**:
- [train.py](train.py) - Training
- [predict.py](predict.py) - Predictions
- [workflow.py](workflow.py) - Full workflow

**Utilities**:
- [models.py](models.py) - ML models
- [visualization.py](visualization.py) - Charts
- [analysis.py](analysis.py) - Analysis

**Documentation**:
- [README.md](README.md) - Full docs
- [QUICKSTART.md](QUICKSTART.md) - Quick start
- [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - Overview

## 🎉 Next Steps

1. ✅ Install requirements: `pip install -r requirements.txt`
2. ✅ Read QUICKSTART.md
3. ✅ Train models: `python train.py "dataset_path"`
4. ✅ Make predictions: `python predict.py`
5. ✅ Explore results

---

**Questions?** Check [README.md](README.md) or run `python examples.py all`

**Enjoy your machine learning journey!** 🚀
