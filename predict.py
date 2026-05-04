"""
Interactive prediction script for genre classification.
"""

import os
import sys
from models import GenreClassificationModels
from data_loader import preprocess_text


def load_saved_model(model_dir='saved_models'):
    """Load trained model and vectorizer."""
    if not os.path.exists(model_dir):
        print(f"Error: Model directory '{model_dir}' not found.")
        print("Please run train.py first to train and save models.")
        return None
    
    classifier = GenreClassificationModels()
    try:
        classifier.load_models(model_dir)
        return classifier
    except Exception as e:
        print(f"Error loading models: {e}")
        return None


def predict_single(classifier, description, model_name='Logistic Regression'):
    """
    Predict ranked genres for a single description.
    """
    processed = preprocess_text(description)
    

    ranked_predictions = classifier.predict_top_genres(
        [processed],
        model_name=model_name,
        top_k=3,
        threshold=0.15,
    )

    return ranked_predictions[0]


def format_prediction_output(description, prediction_result):
    """
    Format the prediction in the requested demo-friendly layout.
    """
    lines = []
    lines.append("🎬 Movie Plot:")
    lines.append(f'"{description}"')
    lines.append("")
    lines.append("🔮 Predicted Genres:")

    for genre, _confidence in prediction_result['ranked_genres']:
        lines.append(f"✔ {genre}")

    lines.append("")
    lines.append("📊 Confidence:")
    for genre, confidence in prediction_result['ranked_genres']:
        lines.append(f"{genre} → {confidence:.0%}")

    return "\n".join(lines)


def interactive_mode(classifier):
    """
    Interactive prediction mode.
    """
    print("\n" + "="*60)
    print("INTERACTIVE GENRE PREDICTION")
    print("="*60)
    print("\nAvailable models:")
    for i, model_name in enumerate(classifier.trained_models.keys(), 1):
        print(f"  {i}. {model_name}")
    
    print("\nEnter movie plot descriptions to predict their genres.")
    print("Type 'quit' to exit, 'model' to change model.\n")
    
    current_model = 'Logistic Regression'
    
    while True:
        user_input = input("\n📝 Enter movie description (or command): ").strip()
        
        if user_input.lower() == 'quit':
            print("Goodbye!")
            break
        
        if user_input.lower() == 'model':
            print("\nAvailable models:")
            for i, model_name in enumerate(classifier.trained_models.keys(), 1):
                print(f"  {i}. {model_name}")
            
            choice = input("Select model (1-3): ").strip()
            models_list = list(classifier.trained_models.keys())
            
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(models_list):
                    current_model = models_list[idx]
                    print(f"✓ Switched to {current_model}")
                else:
                    print("Invalid choice")
            except ValueError:
                print("Please enter a valid number")
            continue
        
        if len(user_input) < 10:
            print("⚠️  Description too short. Please enter at least 10 characters.")
            continue
        
        print("\n🔍 Analyzing...")
        prediction_result = predict_single(classifier, user_input, model_name=current_model)

        print("\n" + format_prediction_output(user_input, prediction_result))
        print(f"\n🤖 Model Used: {current_model}")


def batch_prediction(classifier, descriptions, model_name='Logistic Regression'):
    """
    Predict genres for multiple descriptions.
    """
    processed_descriptions = [preprocess_text(desc) for desc in descriptions]
    ranked_predictions = classifier.predict_top_genres(
        processed_descriptions, model_name=model_name, top_k=3, threshold=0.15
    )
    
    results = []
    for desc, prediction_result in zip(descriptions, ranked_predictions):
        results.append({
            'description': desc[:100] + '...' if len(desc) > 100 else desc,
            'genre': prediction_result['primary_genre'],
            'genres': [genre for genre, _confidence in prediction_result['ranked_genres']],
            'confidence_pairs': prediction_result['ranked_genres'],
        })
    
    return results


def main():
    """Main interactive prediction interface."""
    
    print("╔════════════════════════════════════════════════════════════╗")
    print("║   MOVIE GENRE PREDICTION - INTERACTIVE INTERFACE          ║")
    print("╚════════════════════════════════════════════════════════════╝")
    
    # Load model
    print("\n🔄 Loading trained model...")
    classifier = load_saved_model()
    
    if classifier is None:
        return
    
    print("✓ Model loaded successfully!\n")
    
    # Check command line arguments
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
        
        if mode == 'batch' and len(sys.argv) > 2:
            # Batch prediction from file
            file_path = sys.argv[2]
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    descriptions = [line.strip() for line in f if line.strip()]
                
                print(f"\n📄 Predicting genres for {len(descriptions)} descriptions...\n")
                results = batch_prediction(classifier, descriptions)
                
                print("Results:")
                print("-" * 80)
                for i, result in enumerate(results, 1):
                    print(f"\n{i}. Genre: {result['genre']}")
                    if isinstance(result['confidence'], float):
                        print(f"   Confidence: {result['confidence']:.1%}")
                    print(f"   Description: {result['description']}")
            else:
                print(f"Error: File '{file_path}' not found")
        else:
            print("Usage: python predict.py [batch <file_path>]")
            print("Or run without arguments for interactive mode")
    
    # Interactive mode
    interactive_mode(classifier)


if __name__ == '__main__':
    main()
