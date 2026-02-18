"""
Classification and Detection Module
Performs biometric identification and anomaly detection using gait features
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os


class GaitClassifier:
    """Classify individuals based on gait features"""
    
    def __init__(self, model_type='svm', output_dir="models"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.model_type = model_type
        self.model = None
        self.is_trained = False
        
        # Initialize model
        if model_type == 'svm':
            self.model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """
        Train the classifier
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)
            test_size: Proportion of test set
            random_state: Random seed
            
        Returns:
            results: Dictionary with training results
        """
        print(f"Training {self.model_type} classifier...")
        print(f"Dataset: {len(X)} samples, {X.shape[1]} features")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        # Train model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        train_pred = self.model.predict(X_train)
        test_pred = self.model.predict(X_test)
        
        train_acc = accuracy_score(y_train, train_pred)
        test_acc = accuracy_score(y_test, test_pred)
        
        print(f"\nTraining accuracy: {train_acc:.4f}")
        print(f"Test accuracy: {test_acc:.4f}")
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5)
        print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        results = {
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'test_predictions': test_pred,
            'test_labels': y_test,
            'classification_report': classification_report(y_test, test_pred)
        }
        
        print("\nClassification Report:")
        print(results['classification_report'])
        
        return results
    
    def predict(self, X):
        """
        Predict labels for new samples
        
        Args:
            X: Feature matrix
            
        Returns:
            predictions: Predicted labels
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet. Call train() first.")
        
        predictions = self.model.predict(X)
        return predictions
    
    def predict_proba(self, X):
        """
        Predict class probabilities
        
        Args:
            X: Feature matrix
            
        Returns:
            probabilities: Class probabilities
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet. Call train() first.")
        
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X)
            return probabilities
        else:
            raise ValueError("Model does not support probability prediction")
    
    def save_model(self, filename=None):
        """Save trained model"""
        if not self.is_trained:
            raise ValueError("Model not trained yet. Nothing to save.")
        
        if filename is None:
            filename = f"gait_classifier_{self.model_type}.pkl"
        
        output_path = os.path.join(self.output_dir, filename)
        with open(output_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        print(f"Saved model to: {output_path}")
        return output_path
    
    def load_model(self, filename=None):
        """Load trained model"""
        if filename is None:
            filename = f"gait_classifier_{self.model_type}.pkl"
        
        input_path = os.path.join(self.output_dir, filename)
        
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Model file not found: {input_path}")
        
        with open(input_path, 'rb') as f:
            self.model = pickle.load(f)
        
        self.is_trained = True
        print(f"Loaded model from: {input_path}")


class AnomalyDetector:
    """Detect gait abnormalities using statistical methods"""
    
    def __init__(self):
        self.baseline_stats = {}
        self.is_fitted = False
    
    def fit(self, normal_features):
        """
        Fit detector on normal gait patterns
        
        Args:
            normal_features: Feature matrix of normal gait samples
        """
        print("Fitting anomaly detector on normal gait patterns...")
        
        # Compute baseline statistics
        self.baseline_stats = {
            'mean': np.mean(normal_features, axis=0),
            'std': np.std(normal_features, axis=0),
            'min': np.min(normal_features, axis=0),
            'max': np.max(normal_features, axis=0)
        }
        
        self.is_fitted = True
        print(f"Fitted on {len(normal_features)} normal samples")
    
    def detect_anomaly(self, features, threshold=2.0):
        """
        Detect if gait pattern is anomalous
        
        Args:
            features: Feature vector to test
            threshold: Number of standard deviations for anomaly
            
        Returns:
            is_anomaly: Boolean indicating if anomalous
            anomaly_score: Anomaly score (higher = more anomalous)
        """
        if not self.is_fitted:
            raise ValueError("Detector not fitted. Call fit() first.")
        
        # Compute z-scores
        z_scores = np.abs((features - self.baseline_stats['mean']) / 
                         (self.baseline_stats['std'] + 1e-8))
        
        # Anomaly score is max z-score
        anomaly_score = np.max(z_scores)
        
        # Detect anomaly if any feature exceeds threshold
        is_anomaly = anomaly_score > threshold
        
        return is_anomaly, anomaly_score
    
    def get_anomalous_features(self, features, threshold=2.0):
        """
        Identify which features are anomalous
        
        Returns:
            anomalous_indices: Indices of anomalous features
            z_scores: Z-scores for all features
        """
        if not self.is_fitted:
            raise ValueError("Detector not fitted. Call fit() first.")
        
        z_scores = np.abs((features - self.baseline_stats['mean']) / 
                         (self.baseline_stats['std'] + 1e-8))
        
        anomalous_indices = np.where(z_scores > threshold)[0]
        
        return anomalous_indices, z_scores


class GaitRecognitionSystem:
    """Complete gait recognition system combining classification and anomaly detection"""
    
    def __init__(self, model_type='svm'):
        self.classifier = GaitClassifier(model_type=model_type)
        self.anomaly_detector = AnomalyDetector()
        self.subject_database = {}
    
    def enroll_subject(self, subject_id, features):
        """Enroll a new subject in the system"""
        self.subject_database[subject_id] = features
        print(f"Enrolled subject: {subject_id}")
    
    def identify(self, features, return_confidence=True):
        """
        Identify subject from gait features
        
        Args:
            features: Feature vector
            return_confidence: Whether to return confidence scores
            
        Returns:
            subject_id: Predicted subject ID
            confidence: Confidence score (if return_confidence=True)
        """
        if not self.classifier.is_trained:
            raise ValueError("System not trained. Train classifier first.")
        
        features_reshaped = features.reshape(1, -1)
        prediction = self.classifier.predict(features_reshaped)[0]
        
        if return_confidence:
            probabilities = self.classifier.predict_proba(features_reshaped)[0]
            confidence = np.max(probabilities)
            return prediction, confidence
        
        return prediction
    
    def verify(self, claimed_id, features, threshold=0.7):
        """
        Verify if features match claimed identity
        
        Args:
            claimed_id: Claimed subject ID
            features: Feature vector
            threshold: Confidence threshold for verification
            
        Returns:
            is_verified: Boolean indicating if verified
            confidence: Confidence score
        """
        predicted_id, confidence = self.identify(features, return_confidence=True)
        
        is_verified = (predicted_id == claimed_id) and (confidence >= threshold)
        
        return is_verified, confidence


if __name__ == "__main__":
    # Test the module
    print("Classification and Detection Module")
    print("Use this module for gait-based biometric identification")

