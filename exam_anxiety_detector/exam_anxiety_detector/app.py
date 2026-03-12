"""
=====================================================
  EXAM ANXIETY DETECTOR - Main Flask Application
=====================================================
This is the main entry point for the web application.
It defines all API routes and connects the ML model,
database, and frontend together.

Routes:
  /              - Landing page
  /register      - Student registration
  /login         - Student login
  /dashboard     - Student dashboard
  /assessment    - Take anxiety questionnaire
  /face-scan     - Webcam emotion scan
  /report/<id>   - View detailed report
  /admin         - Admin analytics dashboard
  /api/*         - JSON API endpoints
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from datetime import datetime
import json
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.models_db import db, User, Assessment, FaceResult, Report
from utils.predictor import predict_anxiety, get_recommendations
from utils.emotion_detector import analyze_image_from_base64

# ─── App Configuration ──────────────────────────────────────────────────────

app = Flask(__name__)
app.config['SECRET_KEY']          = 'exam-anxiety-secret-key-2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///anxiety_detector.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize extensions
db.init_app(app)

login_manager = LoginManager(app)
login_manager.login_view     = 'login'
login_manager.login_message  = 'Please login to access this page.'
login_manager.login_message_category = 'info'


@login_manager.user_loader
def load_user(user_id):
    """Flask-Login callback: load user from DB by ID."""
    return User.query.get(int(user_id))


# ─── Auth Routes ────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Landing page."""
    return render_template('index.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    """Student registration page."""
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        name     = request.form.get('name', '').strip()
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        # Validation
        if not name or not email or not password:
            flash('All fields are required.', 'error')
            return render_template('register.html')

        if len(password) < 6:
            flash('Password must be at least 6 characters.', 'error')
            return render_template('register.html')

        # Check if email already exists
        existing = User.query.filter_by(email=email).first()
        if existing:
            flash('Email already registered. Please login.', 'error')
            return render_template('register.html')

        # Create new user
        user = User(name=name, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    """Student login page."""
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        user = User.query.filter_by(email=email).first()

        if user and user.check_password(password):
            login_user(user)
            next_page = request.args.get('next')

            # Redirect admin to admin dashboard
            if user.role == 'admin':
                return redirect(url_for('admin_dashboard'))
            return redirect(next_page or url_for('dashboard'))
        else:
            flash('Invalid email or password.', 'error')

    return render_template('login.html')


@app.route('/logout')
@login_required
def logout():
    """Log out current user."""
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))


# ─── Student Routes ─────────────────────────────────────────────────────────

@app.route('/dashboard')
@login_required
def dashboard():
    """Student dashboard showing history and stats."""
    # Get last 5 reports
    reports = Report.query.filter_by(user_id=current_user.id)\
                          .order_by(Report.created_at.desc())\
                          .limit(5).all()

    # Compute stats
    all_reports   = Report.query.filter_by(user_id=current_user.id).all()
    total_tests   = len(all_reports)
    avg_score     = round(sum(r.final_score for r in all_reports) / total_tests, 1) if total_tests else 0
    latest_level  = reports[0].final_anxiety_level if reports else None

    return render_template('dashboard.html',
                           reports=reports,
                           total_tests=total_tests,
                           avg_score=avg_score,
                           latest_level=latest_level)


@app.route('/assessment')
@login_required
def assessment():
    """Anxiety questionnaire page."""
    return render_template('assessment.html')


@app.route('/face-scan')
@login_required
def face_scan():
    """Webcam facial emotion detection page."""
    return render_template('face_scan.html')


@app.route('/report/<int:report_id>')
@login_required
def view_report(report_id):
    """Detailed report page for a specific assessment."""
    report = Report.query.get_or_404(report_id)

    # Ensure student can only see their own reports
    if report.user_id != current_user.id and current_user.role != 'admin':
        flash('Access denied.', 'error')
        return redirect(url_for('dashboard'))

    # Load associated assessment
    assessment = Assessment.query.get(report.assessment_id) if report.assessment_id else None
    recommendations = json.loads(report.recommendations) if report.recommendations else []

    return render_template('report.html',
                           report=report,
                           assessment=assessment,
                           recommendations=recommendations)


# ─── API Routes ─────────────────────────────────────────────────────────────

@app.route('/api/submit-assessment', methods=['POST'])
@login_required
def submit_assessment():
    """
    API: Receives questionnaire answers, runs ML prediction,
    saves results, and returns anxiety level + recommendations.
    """
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data received'}), 400

    # Extract answers Q1-Q10
    answers = []
    for i in range(1, 11):
        val = data.get(f'q{i}')
        if val is None:
            return jsonify({'error': f'Missing answer for Q{i}'}), 400
        answers.append(int(val))

    # Validate answers are in range 1-5
    if any(a < 1 or a > 5 for a in answers):
        return jsonify({'error': 'All answers must be between 1 and 5'}), 400

    # Run ML prediction
    prediction = predict_anxiety(answers)

    # Save assessment to database
    assessment = Assessment(
        user_id       = current_user.id,
        q1=answers[0], q2=answers[1], q3=answers[2],
        q4=answers[3], q5=answers[4], q6=answers[5],
        q7=answers[6], q8=answers[7], q9=answers[8],
        q10=answers[9],
        anxiety_level = prediction['level'],
        anxiety_score = prediction['score'],
        confidence    = prediction['confidence']
    )
    db.session.add(assessment)
    db.session.flush()  # Get assessment.id before commit

    # Get recommendations for this level
    recs = get_recommendations(prediction['level'])

    # Create report
    report = Report(
        user_id             = current_user.id,
        assessment_id       = assessment.id,
        final_anxiety_level = prediction['level'],
        final_score         = prediction['score'],
        recommendations     = json.dumps(recs)
    )
    db.session.add(report)
    db.session.commit()

    return jsonify({
        'success':         True,
        'report_id':       report.id,
        'anxiety_level':   prediction['level'],
        'anxiety_score':   prediction['score'],
        'confidence':      prediction['confidence'],
        'color':           prediction['color'],
        'probabilities':   prediction['probabilities'],
        'recommendations': recs
    })


@app.route('/api/analyze-face', methods=['POST'])
@login_required
def analyze_face():
    """
    API: Receives base64 webcam image, performs emotion detection,
    saves result, and returns emotion + anxiety contribution.
    """
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'No image data received'}), 400

    # Run emotion detection
    result = analyze_image_from_base64(data['image'])

    if 'error' in result:
        return jsonify(result), 400

    # Save face result to database
    face_result = FaceResult(
        user_id              = current_user.id,
        dominant_emotion     = result['dominant_emotion'],
        fear_score           = result['fear_score'],
        anxiety_contribution = result['anxiety_contribution']
    )
    db.session.add(face_result)
    db.session.commit()

    result['face_result_id'] = face_result.id
    return jsonify(result)


@app.route('/api/get-history')
@login_required
def get_history():
    """API: Returns chart data for student's anxiety history."""
    reports = Report.query.filter_by(user_id=current_user.id)\
                          .order_by(Report.created_at.asc())\
                          .limit(10).all()

    return jsonify({
        'labels': [r.created_at.strftime('%b %d') for r in reports],
        'scores': [r.final_score for r in reports],
        'levels': [r.final_anxiety_level for r in reports]
    })


# ─── Admin Routes ────────────────────────────────────────────────────────────

@app.route('/admin')
@login_required
def admin_dashboard():
    """Admin analytics dashboard."""
    if current_user.role != 'admin':
        flash('Admin access only.', 'error')
        return redirect(url_for('dashboard'))

    # Aggregate statistics
    total_students = User.query.filter_by(role='student').count()
    total_reports  = Report.query.count()
    total_tests    = Assessment.query.count()

    # Count by anxiety level
    low_count    = Report.query.filter_by(final_anxiety_level='Low').count()
    medium_count = Report.query.filter_by(final_anxiety_level='Medium').count()
    high_count   = Report.query.filter_by(final_anxiety_level='High').count()

    # Recent reports with student name
    recent_reports = db.session.query(Report, User)\
                               .join(User, Report.user_id == User.id)\
                               .order_by(Report.created_at.desc())\
                               .limit(10).all()

    return render_template('admin.html',
                           total_students=total_students,
                           total_reports=total_reports,
                           total_tests=total_tests,
                           low_count=low_count,
                           medium_count=medium_count,
                           high_count=high_count,
                           recent_reports=recent_reports)


@app.route('/api/admin/stats')
@login_required
def admin_stats():
    """API: Returns JSON analytics data for admin charts."""
    if current_user.role != 'admin':
        return jsonify({'error': 'Unauthorized'}), 403

    low    = Report.query.filter_by(final_anxiety_level='Low').count()
    medium = Report.query.filter_by(final_anxiety_level='Medium').count()
    high   = Report.query.filter_by(final_anxiety_level='High').count()

    return jsonify({'Low': low, 'Medium': medium, 'High': high})


# ─── App Initialization ──────────────────────────────────────────────────────

def create_admin():
    """Create default admin account if it doesn't exist."""
    admin = User.query.filter_by(email='admin@anxietydetector.com').first()
    if not admin:
        admin = User(name='Administrator', email='admin@anxietydetector.com', role='admin')
        admin.set_password('admin123')
        db.session.add(admin)
        db.session.commit()
        print("✅ Admin account created: admin@anxietydetector.com / admin123")


if __name__ == '__main__':
    with app.app_context():
        db.create_all()   # Create all DB tables
        create_admin()    # Ensure admin exists
        print("✅ Database initialized")

    print("\n🚀 Starting Exam Anxiety Detector...")
    print("   URL: http://localhost:5000")
    print("   Admin: admin@anxietydetector.com / admin123\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
