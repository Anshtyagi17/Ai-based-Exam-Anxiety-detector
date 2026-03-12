# 🧠 AI-Based Exam Anxiety Detector

> A complete college project using Python, Flask, Machine Learning, and Computer Vision to detect and analyze student anxiety levels before exams.

---

## 📋 Project Overview

The **Exam Anxiety Detector** is a full-stack web application that uses:
- **Random Forest ML model** to classify anxiety from questionnaire responses
- **OpenCV** for facial emotion detection via webcam
- **Flask** RESTful backend with SQLite database
- **HTML/CSS/JS** frontend with Chart.js visualizations

---

## 🗂️ Folder Structure

```
exam_anxiety_detector/
│
├── app.py                      # Main Flask application (routes & APIs)
├── setup.py                    # One-time setup script
├── requirements.txt            # Python dependencies
│
├── dataset/
│   ├── generate_dataset.py     # Synthetic dataset generator
│   ├── train_model.py          # Model training script
│   └── anxiety_dataset.csv     # Generated training data (1000 rows)
│
├── models/
│   ├── anxiety_model.pkl       # Trained Random Forest model
│   ├── scaler.pkl              # StandardScaler for normalization
│   └── metrics.json            # Training accuracy metrics
│
├── utils/
│   ├── models_db.py            # SQLAlchemy DB models (User, Assessment, Report)
│   ├── predictor.py            # ML prediction + recommendation engine
│   └── emotion_detector.py     # OpenCV facial emotion analysis
│
├── templates/
│   ├── base.html               # Base layout with navigation
│   ├── index.html              # Landing page
│   ├── login.html              # Student login
│   ├── register.html           # Student registration
│   ├── dashboard.html          # Student dashboard + history
│   ├── assessment.html         # 10-question anxiety test
│   ├── face_scan.html          # Webcam emotion detection
│   ├── report.html             # Detailed anxiety report
│   └── admin.html              # Admin analytics dashboard
│
├── static/
│   ├── css/                    # Custom stylesheets
│   ├── js/                     # Custom JavaScript
│   └── images/                 # Project images
│
└── instance/
    └── anxiety_detector.db     # SQLite database (auto-created)
```

---

## 🗄️ Database Schema

### `users` table
| Column        | Type    | Description                    |
|---------------|---------|--------------------------------|
| id            | INTEGER | Primary key                    |
| name          | TEXT    | Student's full name            |
| email         | TEXT    | Unique login email             |
| password_hash | TEXT    | Bcrypt hashed password         |
| role          | TEXT    | 'student' or 'admin'           |
| created_at    | DATETIME| Registration timestamp         |

### `assessments` table
| Column        | Type    | Description                    |
|---------------|---------|--------------------------------|
| id            | INTEGER | Primary key                    |
| user_id       | INTEGER | Foreign key → users.id         |
| q1 - q10      | INTEGER | Questionnaire answers (1-5)    |
| anxiety_level | TEXT    | ML prediction: Low/Medium/High |
| anxiety_score | FLOAT   | Score 0-100                    |
| confidence    | FLOAT   | Model confidence %             |
| created_at    | DATETIME| Submission timestamp           |

### `face_results` table
| Column              | Type    | Description              |
|---------------------|---------|--------------------------|
| id                  | INTEGER | Primary key              |
| user_id             | INTEGER | Foreign key → users.id   |
| dominant_emotion    | TEXT    | e.g. 'fear', 'neutral'   |
| fear_score          | FLOAT   | Fear emotion score %     |
| anxiety_contribution| FLOAT   | Anxiety level 0-100      |
| created_at          | DATETIME| Capture timestamp        |

### `reports` table
| Column             | Type    | Description              |
|--------------------|---------|--------------------------|
| id                 | INTEGER | Primary key              |
| user_id            | INTEGER | Foreign key → users.id   |
| assessment_id      | INTEGER | FK → assessments.id      |
| face_result_id     | INTEGER | FK → face_results.id     |
| final_anxiety_level| TEXT    | Low / Medium / High      |
| final_score        | FLOAT   | Combined score 0-100     |
| recommendations    | TEXT    | JSON array of tips       |
| created_at         | DATETIME| Report timestamp         |

---

## 🤖 Machine Learning Model

### Algorithm: Random Forest Classifier
- **Why Random Forest?** Handles non-linear relationships, resistant to overfitting, provides feature importance scores
- **Training data:** 1000 synthetic samples (generated from realistic anxiety patterns)
- **Features:** 10 questionnaire answers (scale 1-5)
- **Labels:** 0=Low, 1=Medium, 2=High anxiety
- **Test Accuracy:** ~89%
- **Cross-validation:** ~87%

### Feature Importance
The model learns which questions are most predictive of anxiety:
- Q3 (Nervous/worried feelings) - highest weight
- Q7 (Negative thoughts) - second highest
- Q8 (Overwhelmed feeling) - third highest

---

## 🌐 Flask API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/` | Landing page |
| GET/POST | `/register` | Student registration |
| GET/POST | `/login` | Student login |
| GET | `/logout` | Logout |
| GET | `/dashboard` | Student dashboard |
| GET | `/assessment` | Questionnaire page |
| GET | `/face-scan` | Webcam emotion scan |
| GET | `/report/<id>` | Detailed report |
| GET | `/admin` | Admin dashboard |
| POST | `/api/submit-assessment` | Submit questionnaire (JSON) |
| POST | `/api/analyze-face` | Analyze webcam image (base64) |
| GET | `/api/get-history` | Chart data for student history |
| GET | `/api/admin/stats` | Admin analytics data |

---

## 🚀 Installation & Deployment

### Prerequisites
- Python 3.9+
- pip
- Webcam (for face detection feature)

### Quick Start

```bash
# 1. Clone or download the project
cd exam_anxiety_detector

# 2. (Optional) Create virtual environment
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows

# 3. Run setup (installs packages, trains model, creates DB)
python setup.py

# 4. Start the application
python app.py
```

### Open in browser
```
http://localhost:5000
```

### Admin Login
```
Email:    admin@anxietydetector.com
Password: admin123
```

---

## 📦 Key Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| Flask | 2.3.3 | Web framework |
| Flask-Login | 0.6.3 | Session management |
| Flask-SQLAlchemy | 3.1.1 | Database ORM |
| scikit-learn | 1.3.2 | Random Forest ML model |
| numpy | 1.24.4 | Numerical computations |
| pandas | 2.0.3 | Data manipulation |
| joblib | 1.3.2 | Model serialization |
| opencv-python | 4.8.1 | Face detection |
| Werkzeug | 2.3.7 | Password hashing |
| Chart.js | CDN | Frontend charts |

---

## 🎯 Future Improvements

- [ ] Integrate DeepFace library for more accurate emotion detection
- [ ] Add voice/speech anxiety analysis
- [ ] Export reports as PDF
- [ ] Email notifications for high-anxiety students
- [ ] Integration with calendar (detect proximity to exam date)
- [ ] Multi-language support
- [ ] Mobile app using React Native

---

## 📚 References

- Spielberger, C.D. (1972). Test Anxiety Inventory (TAI)
- Scikit-learn Random Forest documentation
- Flask official documentation
- OpenCV Python tutorials

---

*Built for college project submission — Python + ML + Web Technologies*
