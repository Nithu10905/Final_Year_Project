"""
Gait Parameter Computation Module
Computes clinical gait parameters from joint data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


class GaitParameterAnalyzer:
    """Analyze and compute gait parameters from joint data"""
    
    def __init__(self, output_dir="outputs/plots"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def compute_parameters(self, joint_data, fps=30):
        """
        Compute gait parameters from joint data
        
        Args:
            joint_data: List of dictionaries containing joint coordinates
            fps: Frames per second of the video
            
        Returns:
            df: DataFrame with computed parameters
        """
        if len(joint_data) == 0:
            raise ValueError("No joint data provided")
        
        print(f"Computing gait parameters from {len(joint_data)} frames...")
        
        # Convert to DataFrame
        df = pd.DataFrame(joint_data)
        
        # Check for required columns and add defaults if missing
        required_cols = ['left_ankle_x', 'right_ankle_x', 'left_ankle_y', 'right_ankle_y',
                        'left_hip_x', 'left_hip_y', 'right_hip_x', 'right_hip_y',
                        'left_knee_x', 'left_knee_y', 'right_knee_x', 'right_knee_y']
        
        for col in required_cols:
            if col not in df.columns:
                print(f"Warning: Missing column '{col}', adding with NaN values")
                df[col] = np.nan
        
        # Fill NaN values with forward fill, then backward fill, then 0
        df[required_cols] = df[required_cols].fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # Pixel to meter conversion factor (approximate, adjust based on camera setup)
        # Assuming average person height ~1.7m and typical video resolution
        PIXEL_TO_METER = 0.002  # Adjust this based on your camera setup
        
        # Compute step length (horizontal distance between ankles in meters)
        df['step_length'] = np.abs(df['left_ankle_x'] - df['right_ankle_x']) * PIXEL_TO_METER
        
        # Compute stride length (distance covered in one complete gait cycle)
        df['stride_length'] = df['step_length'] * 2
        
        # Compute symmetry (vertical difference between ankles)
        df['symmetry'] = np.abs(df['left_ankle_y'] - df['right_ankle_y'])
        
        # Compute cadence (steps per minute) using ankle velocity peaks
        left_ankle_vel = np.sqrt(
            np.diff(df['left_ankle_x'], prepend=df['left_ankle_x'].iloc[0])**2 +
            np.diff(df['left_ankle_y'], prepend=df['left_ankle_y'].iloc[0])**2
        )
        right_ankle_vel = np.sqrt(
            np.diff(df['right_ankle_x'], prepend=df['right_ankle_x'].iloc[0])**2 +
            np.diff(df['right_ankle_y'], prepend=df['right_ankle_y'].iloc[0])**2
        )
        
        # Count steps as velocity peaks (heel strikes)
        from scipy.signal import find_peaks
        left_peaks, _ = find_peaks(left_ankle_vel, height=np.mean(left_ankle_vel))
        right_peaks, _ = find_peaks(right_ankle_vel, height=np.mean(right_ankle_vel))
        total_steps = len(left_peaks) + len(right_peaks)
        
        duration_minutes = len(df) / (fps * 60)
        cadence = total_steps / duration_minutes if duration_minutes > 0 else 0
        df['cadence'] = cadence
        
        # Compute walking speed (meters per second)
        # Use hip movement as it's more stable than ankle
        hip_center_x = (df['left_hip_x'] + df['right_hip_x']) / 2
        hip_displacement = np.abs(hip_center_x.iloc[-1] - hip_center_x.iloc[0]) * PIXEL_TO_METER
        duration = len(df) / fps
        walking_speed = hip_displacement / duration if duration > 0 else 0
        df['walking_speed'] = walking_speed
        
        # Compute ankle velocity (change in position)
        df['left_ankle_velocity'] = np.sqrt(
            np.diff(df['left_ankle_x'], prepend=df['left_ankle_x'].iloc[0])**2 +
            np.diff(df['left_ankle_y'], prepend=df['left_ankle_y'].iloc[0])**2
        ) * fps
        
        df['right_ankle_velocity'] = np.sqrt(
            np.diff(df['right_ankle_x'], prepend=df['right_ankle_x'].iloc[0])**2 +
            np.diff(df['right_ankle_y'], prepend=df['right_ankle_y'].iloc[0])**2
        ) * fps
        
        # Compute knee flexion angle (simplified)
        df['left_knee_angle'] = self._compute_angle(
            df[['left_hip_x', 'left_hip_y']].values,
            df[['left_knee_x', 'left_knee_y']].values,
            df[['left_ankle_x', 'left_ankle_y']].values
        )
        
        df['right_knee_angle'] = self._compute_angle(
            df[['right_hip_x', 'right_hip_y']].values,
            df[['right_knee_x', 'right_knee_y']].values,
            df[['right_ankle_x', 'right_ankle_y']].values
        )
        
        print(f"Computed parameters:")
        print(f"  - Average step length: {df['step_length'].mean():.4f}")
        print(f"  - Cadence: {cadence:.2f} steps/min")
        print(f"  - Walking speed: {walking_speed:.4f} units/sec")
        print(f"  - Average symmetry: {df['symmetry'].mean():.4f}")
        
        return df
    
    def _compute_angle(self, p1, p2, p3):
        """
        Compute angle at p2 formed by p1-p2-p3
        
        Args:
            p1, p2, p3: Arrays of (x, y) coordinates
            
        Returns:
            angles: Array of angles in degrees
        """
        angles = []
        for i in range(len(p1)):
            v1 = p1[i] - p2[i]
            v2 = p3[i] - p2[i]
            
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
            angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            angles.append(np.degrees(angle))
        
        return np.array(angles)
    
    def save_parameters(self, df, filename="gait_parameters.csv"):
        """Save parameters to CSV"""
        output_path = os.path.join("results", filename)
        os.makedirs("results", exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Saved parameters to: {output_path}")
        return output_path
    
    def plot_step_length(self, df, save=True):
        """Plot step length variation"""
        plt.figure(figsize=(10, 5))
        plt.plot(df['frame'], df['step_length'], linewidth=2)
        plt.title('Step Length Variation', fontsize=14, fontweight='bold')
        plt.xlabel('Frame Number', fontsize=12)
        plt.ylabel('Step Length (normalized)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save:
            output_path = os.path.join(self.output_dir, 'step_length.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Saved plot to: {output_path}")
        
        plt.close()
    
    def plot_symmetry(self, df, save=True):
        """Plot gait symmetry"""
        plt.figure(figsize=(10, 5))
        plt.plot(df['frame'], df['symmetry'], color='green', linewidth=2)
        plt.title('Gait Symmetry Variation', fontsize=14, fontweight='bold')
        plt.xlabel('Frame Number', fontsize=12)
        plt.ylabel('Symmetry (normalized)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save:
            output_path = os.path.join(self.output_dir, 'symmetry.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Saved plot to: {output_path}")
        
        plt.close()
    
    def plot_ankle_trajectories(self, df, save=True):
        """Plot ankle Y trajectories"""
        plt.figure(figsize=(10, 5))
        plt.plot(df['frame'], df['left_ankle_y'], label='Left Ankle', linewidth=2)
        plt.plot(df['frame'], df['right_ankle_y'], label='Right Ankle', linewidth=2)
        plt.title('Ankle Y Trajectories', fontsize=14, fontweight='bold')
        plt.xlabel('Frame Number', fontsize=12)
        plt.ylabel('Normalized Y Position', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save:
            output_path = os.path.join(self.output_dir, 'ankle_trajectories.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Saved plot to: {output_path}")
        
        plt.close()
    
    def plot_knee_angles(self, df, save=True):
        """Plot knee flexion angles"""
        plt.figure(figsize=(10, 5))
        plt.plot(df['frame'], df['left_knee_angle'], label='Left Knee', linewidth=2)
        plt.plot(df['frame'], df['right_knee_angle'], label='Right Knee', linewidth=2)
        plt.title('Knee Flexion Angles', fontsize=14, fontweight='bold')
        plt.xlabel('Frame Number', fontsize=12)
        plt.ylabel('Angle (degrees)', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save:
            output_path = os.path.join(self.output_dir, 'knee_angles.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Saved plot to: {output_path}")
        
        plt.close()
    
    def plot_all_parameters(self, df):
        """Generate all parameter plots"""
        print("Generating all parameter plots...")
        self.plot_step_length(df)
        self.plot_symmetry(df)
        self.plot_ankle_trajectories(df)
        self.plot_knee_angles(df)
        print("All plots generated successfully")
    
    def get_summary_statistics(self, df):
        """Get summary statistics of gait parameters"""
        summary = {
            'mean_step_length': df['step_length'].mean(),
            'std_step_length': df['step_length'].std(),
            'mean_symmetry': df['symmetry'].mean(),
            'std_symmetry': df['symmetry'].std(),
            'cadence': df['cadence'].iloc[0],
            'walking_speed': df['walking_speed'].iloc[0],
            'mean_left_knee_angle': df['left_knee_angle'].mean(),
            'mean_right_knee_angle': df['right_knee_angle'].mean(),
        }
        
        return summary


if __name__ == "__main__":
    # Test the module
    print("Gait Parameter Computation Module")
    print("Use this module to compute clinical gait parameters")

