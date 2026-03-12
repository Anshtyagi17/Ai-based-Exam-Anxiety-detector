#!/usr/bin/env python3
"""
=====================================================
  EXAM ANXIETY DETECTOR - Setup & Run Script
=====================================================
Run this script once to initialize the project:
  python setup.py

Then start the app with:
  python app.py
"""

import os
import sys
import subprocess

def run(cmd, desc):
    print(f"\n🔧 {desc}...")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"⚠️  Warning: {desc} may have had issues")
    else:
        print(f"✅ Done")

def main():
    print("=" * 55)
    print("  EXAM ANXIETY DETECTOR - PROJECT SETUP")
    print("=" * 55)

    # 1. Install dependencies
    run("pip install -r requirements.txt", "Installing Python packages")

    # 2. Generate dataset
    run("python dataset/generate_dataset.py", "Generating anxiety dataset")

    # 3. Train model
    run("python dataset/train_model.py", "Training Random Forest model")

    # 4. Initialize database by importing app
    print("\n🔧 Initializing database...")
    try:
        from app import app, db, create_admin
        with app.app_context():
            db.create_all()
            create_admin()
        print("✅ Database ready")
    except Exception as e:
        print(f"⚠️  DB setup note: {e}")

    print("\n" + "=" * 55)
    print("  ✅ SETUP COMPLETE!")
    print("=" * 55)
    print("\nTo start the application, run:")
    print("  python app.py")
    print("\nThen open: http://localhost:5000")
    print("\nAdmin credentials:")
    print("  Email:    admin@anxietydetector.com")
    print("  Password: admin123")
    print("\nStudent: Register at http://localhost:5000/register")
    print("=" * 55)

if __name__ == "__main__":
    main()
