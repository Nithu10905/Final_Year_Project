"""
Example: Training Gait Classifier
This shows how to train the classifier when you have labeled data
"""

import numpy as np
import sys
sys.path.append("src")

from classification import GaitClassifier
from feature_fusion import GaitFeatureDatabase

# Example: Load features from database
# In practice, you would extract features from your videos first

# Simulated example data (replace with your actual features)
# X should be shape (n_samples, 8232) - your hybrid features
# y should be shape (n_samples,) - subject IDs

# Example with dummy data:
n_subjects = 5
samples_per_subject = 20
n_features = 8232

X = np.random.randn(n_subjects * samples_per_subject, n_features)
y = np.repeat(range(n_subjects), samples_per_subject)

# Train SVM classifier
print("Training SVM classifier...")
classifier = GaitClassifier(model_type="svm")
results = classifier.train(X, y, test_size=0.2)

# Save the trained model
classifier.save_model("gait_classifier_svm.pkl")

# Print results
print("\n" + "="*70)
print("CLASSIFICATION RESULTS")
print("="*70)
print(f"Training Accuracy: {results['train_accuracy']:.4f}")
print(f"Test Accuracy: {results['test_accuracy']:.4f}")
print(f"CV Mean: {results['cv_mean']:.4f} (+/- {results['cv_std']:.4f})")
print("\nClassification Report:")
print(results["classification_report"])

# Save report to file
with open("results/classification_results.txt", "w") as f:
    f.write("GAIT CLASSIFICATION RESULTS\n")
    f.write("="*70 + "\n\n")
    f.write(f"Training Accuracy: {results['train_accuracy']:.4f}\n")
    f.write(f"Test Accuracy: {results['test_accuracy']:.4f}\n")
    f.write(f"CV Mean: {results['cv_mean']:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(results["classification_report"])

print("\n✅ Results saved to results/classification_results.txt")
