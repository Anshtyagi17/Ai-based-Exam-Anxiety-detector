"""
=====================================================
  EXAM ANXIETY DETECTOR - Model Training Script
=====================================================
This script trains a Random Forest classifier to
detect student anxiety levels from questionnaire data.

Steps:
  1. Load dataset
  2. Preprocess features
  3. Split into train/test sets
  4. Train Random Forest model
  5. Evaluate performance
  6. Save model using joblib
"""

import numpy as np
import pandas as pd
import os
import sys
import joblib
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Paths
DATASET_PATH = os.path.join(os.path.dirname(__file__), 'anxiety_dataset.csv')
MODEL_DIR    = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
MODEL_PATH   = os.path.join(MODEL_DIR, 'anxiety_model.pkl')
SCALER_PATH  = os.path.join(MODEL_DIR, 'scaler.pkl')
METRICS_PATH = os.path.join(MODEL_DIR, 'metrics.json')

# Labels
LABEL_MAP = {0: 'Low', 1: 'Medium', 2: 'High'}


def load_data():
    """Load dataset from CSV file."""
    if not os.path.exists(DATASET_PATH):
        print("Dataset not found. Generating it now...")
        from generate_dataset import generate_anxiety_dataset
        df = generate_anxiety_dataset(1000)
        df.to_csv(DATASET_PATH, index=False)
    else:
        df = pd.read_csv(DATASET_PATH)

    print(f"Loaded {len(df)} samples")
    return df


def preprocess(df):
    """Split features and labels, scale features."""
    # Features: Q1 to Q10
    X = df[[f'Q{i}' for i in range(1, 11)]].values
    y = df['anxiety_level'].values

    # Split into train (80%) and test (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Normalize features (mean=0, std=1)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler


def train_model(X_train, y_train):
    """Train Random Forest classifier."""
    print("\nTraining Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=100,    # Number of trees
        max_depth=10,        # Limit tree depth to avoid overfitting
        min_samples_split=5,
        random_state=42,
        class_weight='balanced'  # Handle class imbalance
    )
    model.fit(X_train, y_train)
    print("Training complete!")
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model and print metrics."""
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    target_names = ['Low', 'Medium', 'High']
    report = classification_report(y_test, y_pred, target_names=target_names)
    print(report)

    # Cross-validation score
    cv_scores = cross_val_score(model, X_test, y_test, cv=5)
    print(f"Cross-Validation Accuracy: {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")

    return {
        'accuracy': round(accuracy * 100, 2),
        'cv_accuracy': round(cv_scores.mean() * 100, 2),
        'cv_std': round(cv_scores.std() * 100, 2)
    }


def save_model(model, scaler, metrics):
    """Save trained model and scaler to disk."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\nModel saved to:  {MODEL_PATH}")
    print(f"Scaler saved to: {SCALER_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    print("=" * 50)
    print("  ANXIETY DETECTOR - MODEL TRAINING")
    print("=" * 50)

    df             = load_data()
    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    model          = train_model(X_train, y_train)
    metrics        = evaluate_model(model, X_test, y_test)
    save_model(model, scaler, metrics)

    print("\n✅ Model training complete!")
