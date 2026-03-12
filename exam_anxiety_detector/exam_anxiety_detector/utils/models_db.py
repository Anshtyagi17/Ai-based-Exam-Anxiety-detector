"""
=====================================================
  EXAM ANXIETY DETECTOR - Database Models
=====================================================
Defines SQLAlchemy ORM models (tables) for the app.

Tables:
  - User        : Student accounts
  - Assessment  : Questionnaire results
  - FaceResult  : Emotion detection results
  - Report      : Final combined anxiety reports
"""

from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

# Initialize SQLAlchemy (attached to Flask app in app.py)
db = SQLAlchemy()


class User(UserMixin, db.Model):
    """
    Stores student and admin account information.
    UserMixin provides Flask-Login helper methods.
    """
    __tablename__ = 'users'

    id            = db.Column(db.Integer, primary_key=True)
    name          = db.Column(db.String(100), nullable=False)
    email         = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    role          = db.Column(db.String(10), default='student')  # 'student' or 'admin'
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)

    # Relationship: one user can have many assessments and reports
    assessments = db.relationship('Assessment', backref='student', lazy=True)
    reports     = db.relationship('Report',     backref='student', lazy=True)

    def set_password(self, password):
        """Hash and store password securely."""
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        """Verify password against stored hash."""
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f'<User {self.email}>'


class Assessment(db.Model):
    """
    Stores results of the 10-question anxiety questionnaire.
    Each row = one completed questionnaire by a student.
    """
    __tablename__ = 'assessments'

    id             = db.Column(db.Integer, primary_key=True)
    user_id        = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)

    # Questionnaire answers (1-5 scale)
    q1  = db.Column(db.Integer)  # Heart pounding
    q2  = db.Column(db.Integer)  # Difficulty sleeping
    q3  = db.Column(db.Integer)  # Feeling nervous
    q4  = db.Column(db.Integer)  # Mind goes blank
    q5  = db.Column(db.Integer)  # Sweating/trembling
    q6  = db.Column(db.Integer)  # Difficulty concentrating
    q7  = db.Column(db.Integer)  # Negative thoughts
    q8  = db.Column(db.Integer)  # Feeling overwhelmed
    q9  = db.Column(db.Integer)  # Physical symptoms
    q10 = db.Column(db.Integer)  # Avoiding studying

    # ML prediction results
    anxiety_level  = db.Column(db.String(10))   # 'Low', 'Medium', 'High'
    anxiety_score  = db.Column(db.Float)         # Numeric score 0-100
    confidence     = db.Column(db.Float)         # Model confidence %

    created_at     = db.Column(db.DateTime, default=datetime.utcnow)

    def get_answers_list(self):
        """Return answers as list for ML prediction."""
        return [self.q1, self.q2, self.q3, self.q4, self.q5,
                self.q6, self.q7, self.q8, self.q9, self.q10]


class FaceResult(db.Model):
    """
    Stores results from facial emotion detection.
    The detected emotion is used as additional anxiety signal.
    """
    __tablename__ = 'face_results'

    id            = db.Column(db.Integer, primary_key=True)
    user_id       = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    dominant_emotion = db.Column(db.String(20))  # e.g. 'fear', 'neutral', 'happy'
    fear_score    = db.Column(db.Float, default=0.0)
    anxiety_contribution = db.Column(db.Float, default=0.0)  # 0-100
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)


class Report(db.Model):
    """
    Final anxiety report combining questionnaire + face detection.
    Stores the final anxiety level and personalized recommendations.
    """
    __tablename__ = 'reports'

    id              = db.Column(db.Integer, primary_key=True)
    user_id         = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    assessment_id   = db.Column(db.Integer, db.ForeignKey('assessments.id'), nullable=True)
    face_result_id  = db.Column(db.Integer, db.ForeignKey('face_results.id'), nullable=True)

    final_anxiety_level = db.Column(db.String(10))   # 'Low', 'Medium', 'High'
    final_score         = db.Column(db.Float)          # Combined score 0-100
    recommendations     = db.Column(db.Text)           # JSON list of tips
    created_at          = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f'<Report user={self.user_id} level={self.final_anxiety_level}>'
