"""
Feature Fusion Module
Combines pose-based and GEI-based features for hybrid gait analysis
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle
import os


class FeatureFusion:
    """Fuse pose and GEI features for comprehensive gait representation"""
    
    def __init__(self, output_dir="models"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.scaler = StandardScaler()
    
    def extract_pose_features(self, joint_data_df):
        """
        Extract feature vector from pose/joint data
        
        Args:
            joint_data_df: DataFrame with joint coordinates
            
        Returns:
            pose_features: Normalized feature vector
        """
        # Select relevant columns
        feature_cols = [
            'left_ankle_x', 'left_ankle_y', 'right_ankle_x', 'right_ankle_y',
            'left_knee_x', 'left_knee_y', 'right_knee_x', 'right_knee_y',
            'left_hip_x', 'left_hip_y', 'right_hip_x', 'right_hip_y'
        ]
        
        # Extract statistical features
        pose_features = []
        
        for col in feature_cols:
            if col in joint_data_df.columns:
                pose_features.extend([
                    joint_data_df[col].mean(),
                    joint_data_df[col].std(),
                    joint_data_df[col].min(),
                    joint_data_df[col].max()
                ])
        
        # Add gait parameter features if available
        if 'step_length' in joint_data_df.columns:
            pose_features.extend([
                joint_data_df['step_length'].mean(),
                joint_data_df['step_length'].std(),
                joint_data_df['symmetry'].mean(),
                joint_data_df['symmetry'].std()
            ])
        
        return np.array(pose_features)
    
    def extract_gei_features(self, gei_image, target_size=(64, 128)):
        """
        Extract feature vector from GEI
        
        Args:
            gei_image: Gait Energy Image (grayscale)
            target_size: Size to resize GEI before flattening
            
        Returns:
            gei_features: Flattened and normalized feature vector
        """
        import cv2
        
        # Resize to standard size
        gei_resized = cv2.resize(gei_image, target_size)
        
        # Flatten
        gei_features = gei_resized.flatten().astype(np.float32)
        
        return gei_features
    
    def fuse_features(self, pose_features, gei_features, method='concatenate'):
        """
        Fuse pose and GEI features
        
        Args:
            pose_features: Feature vector from pose data
            gei_features: Feature vector from GEI
            method: Fusion method ('concatenate', 'weighted', 'pca')
            
        Returns:
            hybrid_features: Fused feature vector
        """
        # Normalize both feature sets
        pose_norm = (pose_features - pose_features.mean()) / (pose_features.std() + 1e-8)
        gei_norm = (gei_features - gei_features.mean()) / (gei_features.std() + 1e-8)
        
        if method == 'concatenate':
            # Simple concatenation
            hybrid_features = np.concatenate([pose_norm, gei_norm])
        
        elif method == 'weighted':
            # Weighted fusion (give more weight to pose features for clinical analysis)
            pose_weight = 0.6
            gei_weight = 0.4
            
            # Ensure same length by padding or truncating
            min_len = min(len(pose_norm), len(gei_norm))
            pose_norm = pose_norm[:min_len]
            gei_norm = gei_norm[:min_len]
            
            hybrid_features = pose_weight * pose_norm + gei_weight * gei_norm
        
        else:  # concatenate as default
            hybrid_features = np.concatenate([pose_norm, gei_norm])
        
        return hybrid_features
    
    def fit_scaler(self, feature_list):
        """
        Fit scaler on multiple feature vectors
        
        Args:
            feature_list: List of feature vectors
        """
        features_array = np.array(feature_list)
        self.scaler.fit(features_array)
        print(f"Scaler fitted on {len(feature_list)} samples")
    
    def transform_features(self, features):
        """Transform features using fitted scaler"""
        features_reshaped = features.reshape(1, -1)
        return self.scaler.transform(features_reshaped).flatten()
    
    def save_scaler(self, filename="feature_scaler.pkl"):
        """Save fitted scaler"""
        output_path = os.path.join(self.output_dir, filename)
        with open(output_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"Saved scaler to: {output_path}")
    
    def load_scaler(self, filename="feature_scaler.pkl"):
        """Load fitted scaler"""
        input_path = os.path.join(self.output_dir, filename)
        with open(input_path, 'rb') as f:
            self.scaler = pickle.load(f)
        print(f"Loaded scaler from: {input_path}")
    
    def compute_feature_similarity(self, features1, features2):
        """
        Compute similarity between two feature vectors
        
        Returns:
            similarity: Cosine similarity (0-1)
        """
        # Normalize
        f1_norm = features1 / (np.linalg.norm(features1) + 1e-8)
        f2_norm = features2 / (np.linalg.norm(features2) + 1e-8)
        
        # Cosine similarity
        similarity = np.dot(f1_norm, f2_norm)
        
        # Convert to 0-1 range
        similarity = (similarity + 1) / 2
        
        return similarity
    
    def reduce_dimensions(self, features, n_components=50):
        """
        Reduce feature dimensions using PCA
        
        Args:
            features: High-dimensional feature vector
            n_components: Number of components to keep
            
        Returns:
            reduced_features: Lower-dimensional features
        """
        from sklearn.decomposition import PCA
        
        if not hasattr(self, 'pca'):
            self.pca = PCA(n_components=n_components)
            features_reshaped = features.reshape(1, -1)
            self.pca.fit(features_reshaped)
        
        features_reshaped = features.reshape(1, -1)
        reduced = self.pca.transform(features_reshaped)
        
        return reduced.flatten()


class GaitFeatureDatabase:
    """Store and retrieve gait features for multiple subjects"""
    
    def __init__(self, db_path="models/gait_features.pkl"):
        self.db_path = db_path
        self.database = {}
        self.load_database()
    
    def add_subject(self, subject_id, features, metadata=None):
        """Add subject features to database"""
        self.database[subject_id] = {
            'features': features,
            'metadata': metadata or {}
        }
        print(f"Added subject {subject_id} to database")
    
    def get_subject(self, subject_id):
        """Retrieve subject features"""
        return self.database.get(subject_id, None)
    
    def save_database(self):
        """Save database to disk"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with open(self.db_path, 'wb') as f:
            pickle.dump(self.database, f)
        print(f"Saved database with {len(self.database)} subjects")
    
    def load_database(self):
        """Load database from disk"""
        if os.path.exists(self.db_path):
            with open(self.db_path, 'rb') as f:
                self.database = pickle.load(f)
            print(f"Loaded database with {len(self.database)} subjects")
        else:
            self.database = {}
            print("Initialized new database")
    
    def list_subjects(self):
        """List all subject IDs"""
        return list(self.database.keys())


if __name__ == "__main__":
    # Test the module
    print("Feature Fusion Module")
    print("Use this module to combine pose and GEI features")

