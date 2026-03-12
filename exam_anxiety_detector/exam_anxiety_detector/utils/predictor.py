"""
=====================================================
  EXAM ANXIETY DETECTOR - ML Predictor Module
=====================================================
Loads the pre-trained Random Forest model and provides
a prediction function used by the Flask API.

Usage:
    from utils.predictor import predict_anxiety
    result = predict_anxiety([2, 3, 4, 2, 3, 3, 4, 3, 2, 3])
"""

import numpy as np
import os
import joblib
import json

# Paths to saved model files
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE_DIR, 'models', 'anxiety_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'models', 'scaler.pkl')

# Anxiety level labels
LABEL_MAP = {0: 'Low', 1: 'Medium', 2: 'High'}

# Color codes for frontend display
LEVEL_COLORS = {
    'Low':    '#22c55e',   # Green
    'Medium': '#f59e0b',   # Amber
    'High':   '#ef4444',   # Red
}

# Load model and scaler once when module is imported
# This avoids reloading on every prediction request
_model  = None
_scaler = None


def _load_model():
    """Load model from disk if not already loaded."""
    global _model, _scaler

    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Please run: python dataset/train_model.py"
            )
        _model  = joblib.load(MODEL_PATH)
        _scaler = joblib.load(SCALER_PATH)
        print("✅ Anxiety model loaded successfully")

    return _model, _scaler


def predict_anxiety(answers: list) -> dict:
    """
    Predicts anxiety level from questionnaire answers.

    Args:
        answers: List of 10 integers (1-5 scale)

    Returns:
        dict with keys:
          - level: 'Low' | 'Medium' | 'High'
          - score: float (0-100)
          - confidence: float (0-100)
          - color: hex color for UI
          - probabilities: dict of class probabilities
    """
    model, scaler = _load_model()

    # Convert to numpy array and reshape for single prediction
    X = np.array(answers).reshape(1, -1)

    # Scale features using the saved scaler
    X_scaled = scaler.transform(X)

    # Get predicted class and probabilities
    prediction   = model.predict(X_scaled)[0]
    probabilities = model.predict_proba(X_scaled)[0]

    level      = LABEL_MAP[prediction]
    confidence = float(probabilities[prediction]) * 100

    # Calculate a 0-100 score: weighted sum of probabilities
    # High=2 gets most weight, Low=0 gets least
    score = float(probabilities[0] * 20 + probabilities[1] * 55 + probabilities[2] * 90)

    return {
        'level':         level,
        'score':         round(score, 1),
        'confidence':    round(confidence, 1),
        'color':         LEVEL_COLORS[level],
        'probabilities': {
            'Low':    round(float(probabilities[0]) * 100, 1),
            'Medium': round(float(probabilities[1]) * 100, 1),
            'High':   round(float(probabilities[2]) * 100, 1),
        }
    }


def get_recommendations(level: str) -> list:
    """
    Returns personalized relaxation tips based on anxiety level.

    Args:
        level: 'Low' | 'Medium' | 'High'

    Returns:
        List of recommendation strings
    """
    recommendations = {
        'Low': [
            "🧘 Practice 5-minute morning meditation to maintain calm",
            "📚 Keep up your consistent study schedule — you're doing great!",
            "🚶 Take short walks between study sessions to refresh your mind",
            "😴 Maintain a regular 7-8 hour sleep schedule before exams",
            "🎵 Listen to light instrumental music while studying",
            "💧 Stay hydrated — drink at least 8 glasses of water daily",
        ],
        'Medium': [
            "🌬️ Practice deep breathing: inhale for 4 counts, hold 4, exhale 6",
            "📝 Break your study material into smaller, manageable chunks",
            "⏰ Use the Pomodoro technique: 25 min study, 5 min break",
            "🏃 Exercise for 20-30 minutes daily to reduce cortisol levels",
            "📖 Avoid cramming — review material over multiple days",
            "🤝 Talk to a friend or family member about your exam worries",
            "🎯 Write down your top 3 fears and challenge each one logically",
            "🛁 Take a warm bath before bed to improve sleep quality",
        ],
        'High': [
            "🆘 Consider speaking with a school counselor or mental health professional",
            "🌟 Practice progressive muscle relaxation for 10 minutes daily",
            "📓 Keep a worry journal — write anxious thoughts to externalize them",
            "🧠 Challenge negative thoughts: 'I can prepare well' vs 'I will fail'",
            "📞 Reach out to your professor about exam support resources",
            "🏋️ Physical exercise is crucial — even a 15-min walk helps significantly",
            "🍎 Eat balanced meals — avoid excessive caffeine and sugar",
            "🌙 Establish a calming bedtime routine: no screens 1 hour before sleep",
            "🔄 Focus on process, not outcome — 'I will study X chapters today'",
            "💆 Consider guided meditation apps like Headspace or Calm",
        ]
    }

    return recommendations.get(level, recommendations['Medium'])
