"""
Biometric Gait Matching System
Compares two gait videos and provides similarity score
"""

import numpy as np
from scipy.spatial.distance import cosine, euclidean
from scipy.stats import pearsonr
import cv2

class GaitBiometricMatcher:
    """
    Compare two gait videos and compute similarity metrics
    """
    
    def __init__(self):
        self.similarity_metrics = {}
        
    def compare_videos(self, video1_features, video2_features):
        """
        Compare two videos using multiple similarity metrics
        
        Args:
            video1_features: Dictionary with features from video 1
            video2_features: Dictionary with features from video 2
            
        Returns:
            results: Dictionary with similarity scores and match percentage
        """
        results = {
            'overall_match': 0.0,
            'gei_similarity': 0.0,
            'parameter_similarity': 0.0,
            'feature_similarity': 0.0,
            'confidence': 'Low',
            'match_decision': 'No Match',
            'detailed_metrics': {}
        }
        
        # 1. Compare GEI images
        if 'gei' in video1_features and 'gei' in video2_features:
            gei_sim = self._compare_gei(video1_features['gei'], video2_features['gei'])
            results['gei_similarity'] = gei_sim
            results['detailed_metrics']['gei'] = gei_sim
        
        # 2. Compare gait parameters
        if 'parameters' in video1_features and 'parameters' in video2_features:
            param_sim = self._compare_parameters(
                video1_features['parameters'], 
                video2_features['parameters']
            )
            results['parameter_similarity'] = param_sim
            results['detailed_metrics']['parameters'] = param_sim
        
        # 3. Compare hybrid features
        if 'hybrid_features' in video1_features and 'hybrid_features' in video2_features:
            feat_sim = self._compare_features(
                video1_features['hybrid_features'],
                video2_features['hybrid_features']
            )
            results['feature_similarity'] = feat_sim
            results['detailed_metrics']['features'] = feat_sim
        
        # Calculate overall match percentage (weighted average)
        weights = {
            'gei': 0.4,
            'parameters': 0.3,
            'features': 0.3
        }
        
        overall = 0.0
        total_weight = 0.0
        
        if results['gei_similarity'] > 0:
            overall += results['gei_similarity'] * weights['gei']
            total_weight += weights['gei']
        
        if results['parameter_similarity'] > 0:
            overall += results['parameter_similarity'] * weights['parameters']
            total_weight += weights['parameters']
        
        if results['feature_similarity'] > 0:
            overall += results['feature_similarity'] * weights['features']
            total_weight += weights['features']
        
        if total_weight > 0:
            results['overall_match'] = (overall / total_weight) * 100
        
        # Determine confidence and decision
        if results['overall_match'] >= 80:
            results['confidence'] = 'Very High'
            results['match_decision'] = 'Strong Match'
        elif results['overall_match'] >= 70:
            results['confidence'] = 'High'
            results['match_decision'] = 'Likely Match'
        elif results['overall_match'] >= 60:
            results['confidence'] = 'Medium'
            results['match_decision'] = 'Possible Match'
        elif results['overall_match'] >= 50:
            results['confidence'] = 'Low'
            results['match_decision'] = 'Weak Match'
        else:
            results['confidence'] = 'Very Low'
            results['match_decision'] = 'No Match'
        
        return results
    
    def _compare_gei(self, gei1, gei2):
        """
        Compare two GEI images using multiple metrics
        
        Returns:
            similarity: Similarity score (0-1)
        """
        # Resize to same size if needed
        if gei1.shape != gei2.shape:
            h, w = min(gei1.shape[0], gei2.shape[0]), min(gei1.shape[1], gei2.shape[1])
            gei1 = cv2.resize(gei1, (w, h))
            gei2 = cv2.resize(gei2, (w, h))
        
        # Normalize
        gei1_norm = gei1.flatten().astype(float) / 255.0
        gei2_norm = gei2.flatten().astype(float) / 255.0
        
        # Multiple similarity metrics
        # 1. Cosine similarity
        cosine_sim = 1 - cosine(gei1_norm, gei2_norm)
        
        # 2. Correlation
        correlation, _ = pearsonr(gei1_norm, gei2_norm)
        
        # 3. Structural Similarity (simplified)
        mse = np.mean((gei1_norm - gei2_norm) ** 2)
        ssim = 1 / (1 + mse)
        
        # Average of metrics
        similarity = (cosine_sim + correlation + ssim) / 3
        
        return max(0, min(1, similarity))
    
    def _compare_parameters(self, params1, params2):
        """
        Compare gait parameters between two videos
        
        Returns:
            similarity: Similarity score (0-1)
        """
        # Key parameters to compare
        key_params = ['step_length', 'cadence', 'symmetry', 'walking_speed']
        
        similarities = []
        
        for param in key_params:
            if param in params1 and param in params2:
                # Get mean values
                val1 = np.mean(params1[param])
                val2 = np.mean(params2[param])
                
                # Compute relative difference
                if val1 == 0 and val2 == 0:
                    sim = 1.0
                elif val1 == 0 or val2 == 0:
                    sim = 0.0
                else:
                    diff = abs(val1 - val2) / max(abs(val1), abs(val2))
                    sim = 1 - diff
                
                similarities.append(max(0, min(1, sim)))
        
        if similarities:
            return np.mean(similarities)
        return 0.0
    
    def _compare_features(self, feat1, feat2):
        """
        Compare hybrid feature vectors
        
        Returns:
            similarity: Similarity score (0-1)
        """
        # Ensure same dimensions
        min_len = min(len(feat1), len(feat2))
        feat1 = feat1[:min_len]
        feat2 = feat2[:min_len]
        
        # Normalize
        feat1_norm = feat1 / (np.linalg.norm(feat1) + 1e-8)
        feat2_norm = feat2 / (np.linalg.norm(feat2) + 1e-8)
        
        # Cosine similarity
        similarity = 1 - cosine(feat1_norm, feat2_norm)
        
        return max(0, min(1, similarity))
    
    def generate_match_report(self, results, video1_name, video2_name):
        """
        Generate detailed matching report
        
        Args:
            results: Matching results dictionary
            video1_name: Name of first video
            video2_name: Name of second video
            
        Returns:
            report: Formatted report string
        """
        report = []
        report.append("=" * 60)
        report.append("BIOMETRIC GAIT MATCHING REPORT")
        report.append("=" * 60)
        report.append(f"\nVideo 1: {video1_name}")
        report.append(f"Video 2: {video2_name}")
        report.append("\n" + "-" * 60)
        report.append("SIMILARITY ANALYSIS")
        report.append("-" * 60)
        
        # Overall match
        report.append(f"\nOVERALL MATCH: {results['overall_match']:.1f}%")
        report.append(f"DECISION: {results['match_decision']}")
        report.append(f"CONFIDENCE: {results['confidence']}")
        
        # Detailed metrics
        report.append("\n" + "-" * 60)
        report.append("DETAILED METRICS")
        report.append("-" * 60)
        
        if results['gei_similarity'] > 0:
            report.append(f"\n1. GEI Similarity: {results['gei_similarity']*100:.1f}%")
            report.append("   (Appearance-based gait signature)")
        
        if results['parameter_similarity'] > 0:
            report.append(f"\n2. Parameter Similarity: {results['parameter_similarity']*100:.1f}%")
            report.append("   (Clinical gait metrics)")
        
        if results['feature_similarity'] > 0:
            report.append(f"\n3. Feature Similarity: {results['feature_similarity']*100:.1f}%")
            report.append("   (Hybrid feature vector)")
        
        # Interpretation
        report.append("\n" + "-" * 60)
        report.append("INTERPRETATION")
        report.append("-" * 60)
        
        if results['overall_match'] >= 80:
            report.append("\nSTRONG MATCH: Very high probability same person")
            report.append("  Recommendation: Accept as biometric match")
        elif results['overall_match'] >= 70:
            report.append("\nLIKELY MATCH: High probability same person")
            report.append("  Recommendation: Accept with additional verification")
        elif results['overall_match'] >= 60:
            report.append("\nPOSSIBLE MATCH: Moderate similarity")
            report.append("  Recommendation: Require additional verification")
        elif results['overall_match'] >= 50:
            report.append("\nWEAK MATCH: Low similarity")
            report.append("  Recommendation: Likely different persons")
        else:
            report.append("\n✗ NO MATCH: Very low similarity")
            report.append("  Recommendation: Different persons")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)


if __name__ == "__main__":
    print("Biometric Gait Matching Module")
    print("Use this module to compare two gait videos")

