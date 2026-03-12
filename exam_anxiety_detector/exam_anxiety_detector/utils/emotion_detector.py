"""
=====================================================
  EXAM ANXIETY DETECTOR - Emotion Detection Module
=====================================================
Uses OpenCV face detection to analyze facial expressions
from a base64-encoded image captured via webcam.

The detected emotion (fear, surprise, etc.) is mapped
to an anxiety contribution score.

Note: This module uses a rule-based approach for emotion
detection without requiring DeepFace in offline environments.
For production use, integrate DeepFace or similar libraries.
"""

import cv2
import numpy as np
import base64
import os
from io import BytesIO

# Map facial emotions to anxiety contribution scores (0-100)
# Fear and Disgust indicate higher anxiety
EMOTION_ANXIETY_MAP = {
    'angry':   55,
    'disgust': 50,
    'fear':    85,
    'happy':   10,
    'sad':     60,
    'surprise':45,
    'neutral': 30,
}

# Color codes for emotion display
EMOTION_COLORS = {
    'angry':   '#ef4444',
    'disgust': '#f97316',
    'fear':    '#dc2626',
    'happy':   '#22c55e',
    'sad':     '#3b82f6',
    'surprise':'#a855f7',
    'neutral': '#6b7280',
}


def decode_base64_image(base64_string: str) -> np.ndarray:
    """
    Converts a base64-encoded image string to an OpenCV numpy array.
    
    Args:
        base64_string: Base64 image from HTML canvas/video
    
    Returns:
        OpenCV image (BGR format)
    """
    # Remove data URL prefix if present (e.g., "data:image/jpeg;base64,")
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]

    # Decode base64 to bytes
    img_bytes = base64.b64decode(base64_string)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)

    # Decode bytes to OpenCV image
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return img


def detect_face(img: np.ndarray) -> bool:
    """
    Detects if a face is present in the image using Haar Cascade.
    
    Args:
        img: OpenCV image
    
    Returns:
        True if face detected, False otherwise
    """
    # Load OpenCV's built-in face detector
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    return len(faces) > 0


def analyze_facial_features(img: np.ndarray) -> dict:
    """
    Analyzes facial features to estimate anxiety-related emotion.
    
    This function uses image analysis heuristics to estimate emotion.
    In a production system, replace this with DeepFace or FER library.
    
    Args:
        img: OpenCV image
    
    Returns:
        dict with dominant_emotion, all emotion scores, and anxiety contribution
    """
    # Convert to grayscale for analysis
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- Heuristic-based emotion estimation ---
    # Analyze pixel intensity distribution (low values = darker = more stressed look)
    mean_intensity = np.mean(gray)
    std_intensity  = np.std(gray)

    # Analyze color channels for facial flush (anxiety -> redness)
    b, g, r = cv2.split(img)
    red_ratio   = np.mean(r) / (np.mean(img) + 1e-6)
    green_ratio = np.mean(g) / (np.mean(img) + 1e-6)

    # Simple heuristic scoring for demo purposes
    # (Replace with trained emotion model for production)
    if red_ratio > 1.15 and mean_intensity < 100:
        dominant_emotion = 'fear'
    elif red_ratio > 1.10 and std_intensity > 50:
        dominant_emotion = 'angry'
    elif mean_intensity > 140 and green_ratio > 1.0:
        dominant_emotion = 'happy'
    elif mean_intensity < 90:
        dominant_emotion = 'sad'
    else:
        dominant_emotion = 'neutral'

    # Generate pseudo-probabilities for all emotions
    # (In production, these would come from the emotion model)
    base_scores = {e: 5.0 for e in EMOTION_ANXIETY_MAP}
    base_scores[dominant_emotion] = 70.0

    # Normalize to sum to 100
    total = sum(base_scores.values())
    emotion_scores = {k: round(v / total * 100, 1) for k, v in base_scores.items()}

    anxiety_contribution = EMOTION_ANXIETY_MAP.get(dominant_emotion, 30)

    return {
        'dominant_emotion':     dominant_emotion,
        'emotion_scores':       emotion_scores,
        'anxiety_contribution': anxiety_contribution,
        'emotion_color':        EMOTION_COLORS.get(dominant_emotion, '#6b7280'),
        'fear_score':           emotion_scores.get('fear', 0.0),
    }


def analyze_image_from_base64(base64_string: str) -> dict:
    """
    Main entry point: decode image, detect face, analyze emotion.
    
    Args:
        base64_string: Base64 webcam capture from frontend
    
    Returns:
        dict with analysis results or error message
    """
    try:
        # Decode the base64 image
        img = decode_base64_image(base64_string)

        if img is None:
            return {'error': 'Could not decode image. Please try again.'}

        # Check if a face is visible
        face_found = detect_face(img)

        if not face_found:
            return {
                'error': 'No face detected. Please ensure good lighting and face the camera directly.',
                'face_detected': False
            }

        # Analyze facial features for emotion
        result = analyze_facial_features(img)
        result['face_detected'] = True
        result['status']        = 'success'

        return result

    except Exception as e:
        return {
            'error': f'Analysis failed: {str(e)}',
            'face_detected': False
        }
