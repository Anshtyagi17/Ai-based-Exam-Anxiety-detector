"""
=====================================================
  EXAM ANXIETY DETECTOR - Dataset Generation Script
=====================================================
This script generates a synthetic dataset for training
the anxiety detection model. In a real project, you
would collect this from surveys/questionnaires.

Features (Questions asked to students):
  Q1  - Heart pounding/racing before exams (1-5)
  Q2  - Difficulty sleeping before exams (1-5)
  Q3  - Feeling nervous/worried about exams (1-5)
  Q4  - Mind goes blank during exams (1-5)
  Q5  - Sweating/trembling before exams (1-5)
  Q6  - Difficulty concentrating while studying (1-5)
  Q7  - Negative thoughts about failing (1-5)
  Q8  - Feeling overwhelmed by exam pressure (1-5)
  Q9  - Physical symptoms (headache, nausea) (1-5)
  Q10 - Avoiding studying due to anxiety (1-5)

Label: anxiety_level (0=Low, 1=Medium, 2=High)
"""

import numpy as np
import pandas as pd
import os

# Set random seed for reproducibility
np.random.seed(42)

def generate_anxiety_dataset(n_samples=1000):
    """
    Generates synthetic questionnaire data with realistic
    correlation between answers and anxiety level.
    """
    data = []

    for _ in range(n_samples):
        # Randomly assign an anxiety level
        anxiety_level = np.random.choice([0, 1, 2], p=[0.35, 0.40, 0.25])

        # Generate answers based on anxiety level
        # Low anxiety (0): answers mostly 1-2
        # Medium anxiety (1): answers mostly 2-4
        # High anxiety (2): answers mostly 4-5

        if anxiety_level == 0:
            answers = np.random.randint(1, 4, size=10)  # Low: 1-3
            answers = np.clip(answers - np.random.randint(0, 2, size=10), 1, 5)
        elif anxiety_level == 1:
            answers = np.random.randint(2, 5, size=10)  # Medium: 2-4
        else:
            answers = np.random.randint(3, 6, size=10)  # High: 4-5
            answers = np.clip(answers, 1, 5)

        # Add some noise to make it realistic
        noise = np.random.randint(-1, 2, size=10)
        answers = np.clip(answers + noise, 1, 5)

        row = list(answers) + [anxiety_level]
        data.append(row)

    columns = [f'Q{i}' for i in range(1, 11)] + ['anxiety_level']
    df = pd.DataFrame(data, columns=columns)
    return df


if __name__ == "__main__":
    print("Generating anxiety dataset...")
    df = generate_anxiety_dataset(1000)

    # Save to CSV
    output_path = os.path.join(os.path.dirname(__file__), 'anxiety_dataset.csv')
    df.to_csv(output_path, index=False)

    print(f"Dataset saved to: {output_path}")
    print(f"Shape: {df.shape}")
    print("\nClass distribution:")
    labels = {0: 'Low', 1: 'Medium', 2: 'High'}
    counts = df['anxiety_level'].value_counts().sort_index()
    for idx, count in counts.items():
        print(f"  {labels[idx]}: {count} samples ({count/len(df)*100:.1f}%)")
    print("\nSample data:")
    print(df.head())
