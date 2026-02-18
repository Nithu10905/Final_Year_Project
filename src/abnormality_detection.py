"""
Gait Abnormality Detection System
Detects anomalies in gait patterns using multiple clinical metrics
"""

import numpy as np
import pandas as pd
from scipy import stats

class GaitAbnormalityDetector:
    """
    Detect gait abnormalities using clinical metrics and statistical analysis
    """
    
    def __init__(self):
        # Normal ranges for gait parameters (based on literature)
        # Made more lenient to reduce false positives
        self.normal_ranges = {
            'step_length': {'min': 0.3, 'max': 1.2, 'mean': 0.75, 'std': 0.25},
            'cadence': {'min': 70, 'max': 150, 'mean': 110, 'std': 25},
            'walking_speed': {'min': 0.5, 'max': 2.0, 'mean': 1.25, 'std': 0.4},
            'symmetry': {'min': 0.0, 'max': 0.2, 'mean': 0.05, 'std': 0.06},
            'knee_angle_max': {'min': 30, 'max': 90, 'mean': 55, 'std': 15},
            'stride_length': {'min': 0.6, 'max': 2.5, 'mean': 1.5, 'std': 0.5}
        }
        
        # Abnormality types and their indicators
        self.abnormality_types = {
            'limping': ['symmetry', 'step_length'],
            'shuffling': ['step_length', 'cadence'],
            'stiff_gait': ['knee_angle_max', 'step_length'],
            'ataxic_gait': ['symmetry', 'step_length', 'walking_speed'],
            'parkinsonian': ['step_length', 'cadence', 'walking_speed'],
            'hemiplegic': ['symmetry', 'step_length']
        }
    
    def analyze_gait(self, parameters_df):
        """
        Comprehensive gait abnormality analysis
        
        Args:
            parameters_df: DataFrame with gait parameters
            
        Returns:
            results: Dictionary with abnormality detection results
        """
        results = {
            'overall_status': 'Normal',
            'abnormality_score': 0.0,
            'detected_abnormalities': [],
            'parameter_analysis': {},
            'clinical_metrics': {},
            'recommendations': []
        }
        
        # Analyze each parameter
        for param, ranges in self.normal_ranges.items():
            if param in parameters_df.columns:
                analysis = self._analyze_parameter(
                    parameters_df[param].values,
                    param,
                    ranges
                )
                results['parameter_analysis'][param] = analysis
        
        # Detect specific abnormality patterns
        abnormalities = self._detect_abnormality_patterns(results['parameter_analysis'])
        results['detected_abnormalities'] = abnormalities
        
        # Calculate overall abnormality score
        results['abnormality_score'] = self._calculate_abnormality_score(
            results['parameter_analysis']
        )
        
        # Determine overall status (more lenient thresholds)
        if results['abnormality_score'] >= 0.8:
            results['overall_status'] = 'Severe Abnormality'
        elif results['abnormality_score'] >= 0.6:
            results['overall_status'] = 'Moderate Abnormality'
        elif results['abnormality_score'] >= 0.45:
            results['overall_status'] = 'Mild Abnormality'
        else:
            results['overall_status'] = 'Normal'
        
        # Calculate clinical metrics
        results['clinical_metrics'] = self._calculate_clinical_metrics(parameters_df)
        
        # Generate recommendations
        results['recommendations'] = self._generate_recommendations(results)
        
        return results
    
    def _analyze_parameter(self, values, param_name, ranges):
        """
        Analyze a single gait parameter
        
        Returns:
            analysis: Dictionary with parameter analysis
        """
        analysis = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'z_score': 0.0,
            'status': 'Normal',
            'deviation': 0.0,
            'abnormal_frames': 0
        }
        
        # Calculate z-score (how many standard deviations from normal mean)
        analysis['z_score'] = (analysis['mean'] - ranges['mean']) / ranges['std']
        
        # Calculate deviation from normal range
        if analysis['mean'] < ranges['min']:
            analysis['deviation'] = (ranges['min'] - analysis['mean']) / ranges['min']
            analysis['status'] = 'Below Normal'
        elif analysis['mean'] > ranges['max']:
            analysis['deviation'] = (analysis['mean'] - ranges['max']) / ranges['max']
            analysis['status'] = 'Above Normal'
        else:
            analysis['status'] = 'Normal'
            analysis['deviation'] = 0.0
        
        # Count abnormal frames
        abnormal_count = np.sum((values < ranges['min']) | (values > ranges['max']))
        analysis['abnormal_frames'] = int(abnormal_count)
        analysis['abnormal_percentage'] = (abnormal_count / len(values)) * 100
        
        return analysis
    
    def _detect_abnormality_patterns(self, parameter_analysis):
        """
        Detect specific abnormality patterns
        
        Returns:
            abnormalities: List of detected abnormality types
        """
        detected = []
        
        for abnormality_type, indicators in self.abnormality_types.items():
            # Check if indicators show abnormality
            abnormal_count = 0
            for indicator in indicators:
                if indicator in parameter_analysis:
                    if parameter_analysis[indicator]['status'] != 'Normal':
                        abnormal_count += 1
            
            # Require more indicators to be abnormal (stricter pattern detection)
            if abnormal_count >= (len(indicators) * 0.7):  # 70% of indicators must be abnormal
                confidence = (abnormal_count / len(indicators)) * 100
                detected.append({
                    'type': abnormality_type,
                    'confidence': confidence,
                    'indicators': indicators
                })
        
        # Sort by confidence
        detected.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detected
    
    def _calculate_abnormality_score(self, parameter_analysis):
        """
        Calculate overall abnormality score (0-1)
        
        Returns:
            score: Abnormality score
        """
        scores = []
        
        for param, analysis in parameter_analysis.items():
            # Score based on z-score magnitude
            z_score_penalty = min(abs(analysis['z_score']) / 3.0, 1.0)
            
            # Score based on abnormal frame percentage
            frame_penalty = analysis['abnormal_percentage'] / 100.0
            
            # Combined score
            param_score = (z_score_penalty + frame_penalty) / 2
            scores.append(param_score)
        
        if scores:
            return np.mean(scores)
        return 0.0
    
    def _calculate_clinical_metrics(self, parameters_df):
        """
        Calculate additional clinical metrics
        
        Returns:
            metrics: Dictionary of clinical metrics
        """
        metrics = {}
        
        # Gait variability (coefficient of variation)
        if 'step_length' in parameters_df.columns:
            step_lengths = parameters_df['step_length'].values
            metrics['step_length_cv'] = (np.std(step_lengths) / np.mean(step_lengths)) * 100
            metrics['step_length_variability'] = 'High' if metrics['step_length_cv'] > 10 else 'Normal'
        
        # Gait stability (symmetry consistency)
        if 'symmetry' in parameters_df.columns:
            symmetry = parameters_df['symmetry'].values
            metrics['symmetry_mean'] = np.mean(symmetry)
            metrics['symmetry_std'] = np.std(symmetry)
            metrics['gait_stability'] = 'Unstable' if metrics['symmetry_std'] > 0.05 else 'Stable'
        
        # Walking efficiency
        if 'walking_speed' in parameters_df.columns and 'cadence' in parameters_df.columns:
            speed = np.mean(parameters_df['walking_speed'].values)
            cadence = np.mean(parameters_df['cadence'].values)
            metrics['walking_efficiency'] = speed / (cadence / 60)  # meters per step
        
        # Knee function
        if 'left_knee_angle' in parameters_df.columns and 'right_knee_angle' in parameters_df.columns:
            left_knee = parameters_df['left_knee_angle'].values
            right_knee = parameters_df['right_knee_angle'].values
            metrics['knee_asymmetry'] = abs(np.mean(left_knee) - np.mean(right_knee))
            metrics['knee_function'] = 'Asymmetric' if metrics['knee_asymmetry'] > 10 else 'Symmetric'
        
        return metrics
    
    def _generate_recommendations(self, results):
        """
        Generate clinical recommendations based on findings
        
        Returns:
            recommendations: List of recommendation strings
        """
        recommendations = []
        
        # Based on overall status
        if results['overall_status'] == 'Severe Abnormality':
            recommendations.append("URGENT: Significant gait abnormalities detected")
            recommendations.append("Recommend immediate clinical evaluation")
        elif results['overall_status'] == 'Moderate Abnormality':
            recommendations.append("WARNING: Moderate gait abnormalities detected")
            recommendations.append("Recommend clinical consultation")
        elif results['overall_status'] == 'Mild Abnormality':
            recommendations.append("INFO: Mild gait abnormalities detected")
            recommendations.append("Consider monitoring and follow-up")
        else:
            recommendations.append("NORMAL: Gait parameters within normal ranges")
        
        # Specific abnormality recommendations
        for abnormality in results['detected_abnormalities']:
            if abnormality['confidence'] > 70:
                if abnormality['type'] == 'limping':
                    recommendations.append("• Limping pattern detected - Check for injury or pain")
                elif abnormality['type'] == 'shuffling':
                    recommendations.append("• Shuffling gait - May indicate neurological issues")
                elif abnormality['type'] == 'stiff_gait':
                    recommendations.append("• Stiff gait - Check for arthritis or joint issues")
                elif abnormality['type'] == 'parkinsonian':
                    recommendations.append("• Parkinsonian features - Consider neurological evaluation")
        
        # Parameter-specific recommendations
        for param, analysis in results['parameter_analysis'].items():
            if analysis['status'] != 'Normal':
                if param == 'step_length' and analysis['status'] == 'Below Normal':
                    recommendations.append("• Short step length - May indicate fear of falling or weakness")
                elif param == 'symmetry' and analysis['status'] == 'Above Normal':
                    recommendations.append("• Poor gait symmetry - Check for leg length discrepancy or injury")
                elif param == 'cadence' and analysis['status'] == 'Below Normal':
                    recommendations.append("• Slow cadence - May indicate fatigue or mobility issues")
        
        return recommendations
    
    def generate_abnormality_report(self, results, video_name):
        """
        Generate detailed abnormality detection report
        
        Args:
            results: Abnormality detection results
            video_name: Name of analyzed video
            
        Returns:
            report: Formatted report string
        """
        report = []
        report.append("=" * 70)
        report.append("GAIT ABNORMALITY DETECTION REPORT")
        report.append("=" * 70)
        report.append(f"\nVideo: {video_name}")
        report.append(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Overall Assessment
        report.append("\n" + "-" * 70)
        report.append("OVERALL ASSESSMENT")
        report.append("-" * 70)
        report.append(f"\nStatus: {results['overall_status']}")
        report.append(f"Abnormality Score: {results['abnormality_score']:.2f} (0=Normal, 1=Severe)")
        
        # Detected Abnormalities
        if results['detected_abnormalities']:
            report.append("\n" + "-" * 70)
            report.append("DETECTED ABNORMALITY PATTERNS")
            report.append("-" * 70)
            for i, abn in enumerate(results['detected_abnormalities'], 1):
                report.append(f"\n{i}. {abn['type'].upper().replace('_', ' ')}")
                report.append(f"   Confidence: {abn['confidence']:.1f}%")
                report.append(f"   Indicators: {', '.join(abn['indicators'])}")
        
        # Parameter Analysis
        report.append("\n" + "-" * 70)
        report.append("PARAMETER ANALYSIS")
        report.append("-" * 70)
        for param, analysis in results['parameter_analysis'].items():
            report.append(f"\n{param.upper().replace('_', ' ')}:")
            report.append(f"  Mean: {analysis['mean']:.2f}")
            report.append(f"  Status: {analysis['status']}")
            report.append(f"  Z-Score: {analysis['z_score']:.2f}")
            report.append(f"  Abnormal Frames: {analysis['abnormal_frames']} ({analysis['abnormal_percentage']:.1f}%)")
        
        # Clinical Metrics
        if results['clinical_metrics']:
            report.append("\n" + "-" * 70)
            report.append("CLINICAL METRICS")
            report.append("-" * 70)
            for metric, value in results['clinical_metrics'].items():
                if isinstance(value, (int, float)):
                    report.append(f"  {metric.replace('_', ' ').title()}: {value:.2f}")
                else:
                    report.append(f"  {metric.replace('_', ' ').title()}: {value}")
        
        # Recommendations
        report.append("\n" + "-" * 70)
        report.append("RECOMMENDATIONS")
        report.append("-" * 70)
        for rec in results['recommendations']:
            report.append(f"\n{rec}")
        
        report.append("\n" + "=" * 70)
        report.append("Note: This is an automated analysis. Clinical decisions should")
        report.append("be made by qualified healthcare professionals.")
        report.append("=" * 70)
        
        return "\n".join(report)


if __name__ == "__main__":
    print("Gait Abnormality Detection Module")
    print("Detects anomalies using clinical metrics")

