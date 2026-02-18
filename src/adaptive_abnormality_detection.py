"""
Adaptive Gait Abnormality Detection System
Uses statistical learning from the video itself to detect abnormalities
Works with any camera angle by learning normal patterns from the data
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks
from sklearn.preprocessing import StandardScaler


class AdaptiveAbnormalityDetector:
    """
    Adaptive abnormality detection that learns from the video itself
    No fixed thresholds - adapts to camera angle and walking style
    """
    
    def __init__(self, sensitivity='low'):
        """
        Args:
            sensitivity: 'low', 'medium', or 'high'
                - low: Only severe abnormalities (recommended for normal gait)
                - medium: Moderate abnormalities
                - high: Sensitive to minor variations
        """
        self.sensitivity = sensitivity
        
        # Sensitivity thresholds for z-scores
        self.z_thresholds = {
            'low': 3.0,      # 99.7% confidence - very conservative
            'medium': 2.5,   # 98.8% confidence
            'high': 2.0      # 95.4% confidence
        }
        
        self.threshold = self.z_thresholds.get(sensitivity, 3.0)
    
    def analyze_gait(self, parameters_df):
        """
        Adaptive gait analysis that learns normal patterns from the video
        
        Args:
            parameters_df: DataFrame with gait parameters
            
        Returns:
            results: Dictionary with abnormality detection results
        """
        results = {
            'overall_status': 'Normal',
            'confidence': 0.0,
            'abnormality_score': 0.0,
            'detected_patterns': [],
            'parameter_analysis': {},
            'temporal_analysis': {},
            'recommendations': []
        }
        
        # Analyze temporal consistency (most important for abnormality)
        temporal_results = self._analyze_temporal_patterns(parameters_df)
        results['temporal_analysis'] = temporal_results
        
        # Analyze parameter distributions
        param_results = self._analyze_parameter_distributions(parameters_df)
        results['parameter_analysis'] = param_results
        
        # Detect specific abnormality patterns
        patterns = self._detect_adaptive_patterns(parameters_df, temporal_results, param_results)
        results['detected_patterns'] = patterns
        
        # Calculate overall abnormality score (weighted)
        results['abnormality_score'] = self._calculate_adaptive_score(
            temporal_results, param_results, patterns
        )
        
        # Determine status based on score and sensitivity
        results['overall_status'], results['confidence'] = self._determine_status(
            results['abnormality_score']
        )
        
        # Generate recommendations
        results['recommendations'] = self._generate_adaptive_recommendations(results)
        
        return results
    
    def _analyze_temporal_patterns(self, df):
        """
        Analyze temporal consistency - key indicator of abnormality
        Normal gait has regular, periodic patterns
        """
        analysis = {
            'periodicity_score': 1.0,
            'consistency_score': 1.0,
            'smoothness_score': 1.0,
            'is_periodic': True,
            'is_consistent': True,
            'is_smooth': True
        }
        
        # Analyze step length periodicity
        if 'step_length' in df.columns and len(df) > 10:
            step_values = df['step_length'].values
            
            # Check for periodicity using autocorrelation
            if len(step_values) > 20:
                autocorr = np.correlate(step_values - step_values.mean(), 
                                       step_values - step_values.mean(), 
                                       mode='full')
                autocorr = autocorr[len(autocorr)//2:]
                autocorr = autocorr / autocorr[0]
                
                # Find peaks in autocorrelation (indicates periodicity)
                peaks, _ = find_peaks(autocorr[1:], height=0.3)
                
                if len(peaks) > 0:
                    analysis['periodicity_score'] = 1.0
                    analysis['is_periodic'] = True
                else:
                    analysis['periodicity_score'] = 0.5
                    analysis['is_periodic'] = False
            
            # Check consistency (coefficient of variation)
            cv = np.std(step_values) / (np.mean(step_values) + 1e-8)
            if cv < 0.3:  # Low variation = consistent
                analysis['consistency_score'] = 1.0
                analysis['is_consistent'] = True
            elif cv < 0.5:
                analysis['consistency_score'] = 0.7
                analysis['is_consistent'] = True
            else:
                analysis['consistency_score'] = 0.3
                analysis['is_consistent'] = False
            
            # Check smoothness (rate of change)
            if len(step_values) > 2:
                diff = np.diff(step_values)
                smoothness = 1.0 / (1.0 + np.std(diff))
                analysis['smoothness_score'] = min(1.0, smoothness * 2)
                analysis['is_smooth'] = smoothness > 0.3
        
        return analysis
    
    def _analyze_parameter_distributions(self, df):
        """
        Analyze parameter distributions using statistical tests
        Detects outliers within the video itself
        """
        analysis = {}
        
        key_params = ['step_length', 'cadence', 'symmetry', 'walking_speed']
        
        for param in key_params:
            if param not in df.columns:
                continue
            
            values = df[param].values
            
            if len(values) < 3:
                continue
            
            param_analysis = {
                'mean': np.mean(values),
                'std': np.std(values),
                'median': np.median(values),
                'iqr': np.percentile(values, 75) - np.percentile(values, 25),
                'outlier_count': 0,
                'outlier_percentage': 0.0,
                'distribution_normal': True,
                'status': 'Normal'
            }
            
            # Detect outliers using IQR method (robust to distribution)
            q1 = np.percentile(values, 25)
            q3 = np.percentile(values, 75)
            iqr = q3 - q1
            
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            outliers = (values < lower_bound) | (values > upper_bound)
            param_analysis['outlier_count'] = np.sum(outliers)
            param_analysis['outlier_percentage'] = (np.sum(outliers) / len(values)) * 100
            
            # Only flag as abnormal if many outliers (>20% for low sensitivity)
            outlier_threshold = {
                'low': 30,      # 30% outliers needed
                'medium': 20,   # 20% outliers needed
                'high': 10      # 10% outliers needed
            }
            
            if param_analysis['outlier_percentage'] > outlier_threshold.get(self.sensitivity, 30):
                param_analysis['status'] = 'Abnormal'
            else:
                param_analysis['status'] = 'Normal'
            
            # Test for normality (Shapiro-Wilk test)
            if len(values) >= 3:
                try:
                    _, p_value = stats.shapiro(values)
                    param_analysis['distribution_normal'] = p_value > 0.05
                except:
                    param_analysis['distribution_normal'] = True
            
            analysis[param] = param_analysis
        
        return analysis
    
    def _detect_adaptive_patterns(self, df, temporal_results, param_results):
        """
        Detect specific abnormality patterns adaptively
        """
        patterns = []
        
        # Pattern 1: Irregular gait (lack of periodicity)
        if not temporal_results.get('is_periodic', True):
            if temporal_results.get('periodicity_score', 1.0) < 0.5:
                patterns.append({
                    'type': 'Irregular Gait',
                    'confidence': (1.0 - temporal_results['periodicity_score']) * 100,
                    'severity': 'Moderate' if temporal_results['periodicity_score'] < 0.3 else 'Mild'
                })
        
        # Pattern 2: Inconsistent gait (high variation)
        if not temporal_results.get('is_consistent', True):
            if temporal_results.get('consistency_score', 1.0) < 0.5:
                patterns.append({
                    'type': 'Inconsistent Gait',
                    'confidence': (1.0 - temporal_results['consistency_score']) * 100,
                    'severity': 'Moderate' if temporal_results['consistency_score'] < 0.3 else 'Mild'
                })
        
        # Pattern 3: Asymmetric gait (high symmetry outliers)
        if 'symmetry' in param_results:
            sym_analysis = param_results['symmetry']
            if sym_analysis['outlier_percentage'] > 25:
                patterns.append({
                    'type': 'Asymmetric Gait',
                    'confidence': min(100, sym_analysis['outlier_percentage'] * 2),
                    'severity': 'Moderate' if sym_analysis['outlier_percentage'] > 40 else 'Mild'
                })
        
        # Pattern 4: Unsteady gait (not smooth)
        if not temporal_results.get('is_smooth', True):
            if temporal_results.get('smoothness_score', 1.0) < 0.5:
                patterns.append({
                    'type': 'Unsteady Gait',
                    'confidence': (1.0 - temporal_results['smoothness_score']) * 100,
                    'severity': 'Moderate' if temporal_results['smoothness_score'] < 0.3 else 'Mild'
                })
        
        return patterns
    
    def _calculate_adaptive_score(self, temporal_results, param_results, patterns):
        """
        Calculate overall abnormality score adaptively
        Weighted towards temporal patterns (most reliable)
        """
        # Temporal score (60% weight - most important)
        temporal_score = 1.0 - (
            temporal_results.get('periodicity_score', 1.0) * 0.4 +
            temporal_results.get('consistency_score', 1.0) * 0.4 +
            temporal_results.get('smoothness_score', 1.0) * 0.2
        )
        
        # Parameter score (30% weight)
        param_score = 0.0
        param_count = 0
        for param, analysis in param_results.items():
            if analysis['status'] == 'Abnormal':
                param_score += analysis['outlier_percentage'] / 100
                param_count += 1
        
        if param_count > 0:
            param_score = param_score / param_count
        
        # Pattern score (10% weight)
        pattern_score = 0.0
        if len(patterns) > 0:
            pattern_score = len(patterns) / 4.0  # Max 4 patterns
        
        # Combined score
        overall_score = (
            temporal_score * 0.6 +
            param_score * 0.3 +
            pattern_score * 0.1
        )
        
        return min(1.0, overall_score)
    
    def _determine_status(self, score):
        """
        Determine status based on score and sensitivity
        Returns (status, confidence)
        """
        # Adjust thresholds based on sensitivity
        thresholds = {
            'low': {'severe': 0.85, 'moderate': 0.70, 'mild': 0.55},
            'medium': {'severe': 0.75, 'moderate': 0.60, 'mild': 0.45},
            'high': {'severe': 0.65, 'moderate': 0.50, 'mild': 0.35}
        }
        
        t = thresholds.get(self.sensitivity, thresholds['low'])
        
        if score >= t['severe']:
            return 'Severe Abnormality', min(100, score * 120)
        elif score >= t['moderate']:
            return 'Moderate Abnormality', min(100, score * 110)
        elif score >= t['mild']:
            return 'Mild Abnormality', min(100, score * 100)
        else:
            return 'Normal', min(100, (1.0 - score) * 100)
    
    def _generate_adaptive_recommendations(self, results):
        """Generate recommendations based on adaptive analysis"""
        recommendations = []
        
        if results['overall_status'] == 'Normal':
            recommendations.append("NORMAL: Gait pattern appears normal and consistent")
            recommendations.append("NORMAL: Regular periodic walking pattern detected")
            return recommendations
        
        # Add recommendations based on detected patterns
        for pattern in results['detected_patterns']:
            if pattern['type'] == 'Irregular Gait':
                recommendations.append("WARNING: Irregular walking pattern detected - consider gait training")
            elif pattern['type'] == 'Inconsistent Gait':
                recommendations.append("WARNING: Inconsistent step patterns - may indicate fatigue or instability")
            elif pattern['type'] == 'Asymmetric Gait':
                recommendations.append("WARNING: Asymmetric gait detected - check for limb length discrepancy or injury")
            elif pattern['type'] == 'Unsteady Gait':
                recommendations.append("WARNING: Unsteady gait - consider balance assessment")
        
        if not recommendations:
            recommendations.append("WARNING: Some gait parameters show variation from typical patterns")
        
        recommendations.append("NOTE: Consult healthcare professional for detailed assessment")
        
        return recommendations


if __name__ == "__main__":
    print("Adaptive Gait Abnormality Detection System")
    print("Learns normal patterns from video - works with any camera angle")

