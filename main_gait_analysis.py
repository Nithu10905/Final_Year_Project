"""
Main Gait Analysis Pipeline
Complete hybrid gait analysis system integrating all modules
"""

import os
import sys
import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add src to path
sys.path.append('src')

from frame_extraction import FrameExtractor
from pose_estimation import PoseEstimator
from silhouette_extraction import SilhouetteExtractor
from gei_generation import GEIGenerator
from gait_parameters import GaitParameterAnalyzer
from feature_fusion import FeatureFusion, GaitFeatureDatabase
from classification import GaitClassifier, AnomalyDetector


class HybridGaitAnalysisSystem:
    """Complete hybrid gait analysis system"""
    
    def __init__(self, video_path=None):
        """Initialize all modules"""
        print("="*60)
        print("HYBRID GAIT ANALYSIS SYSTEM")
        print("="*60)
        
        self.video_path = video_path
        
        # Initialize modules
        self.frame_extractor = FrameExtractor()
        self.pose_estimator = PoseEstimator()
        self.silhouette_extractor = SilhouetteExtractor()
        self.gei_generator = GEIGenerator()
        self.parameter_analyzer = GaitParameterAnalyzer()
        self.feature_fusion = FeatureFusion()
        
        # Data storage
        self.frames = []
        self.fps = 30
        self.pose_frames = []
        self.joint_data = []
        self.silhouette_frames = []
        self.gei = None
        self.gait_params_df = None
        self.hybrid_features = None
    
    def load_video(self, video_path=None):
        """Load and extract frames from video"""
        if video_path:
            self.video_path = video_path
        
        if not self.video_path:
            raise ValueError("No video path provided")
        
        print(f"\n[1/7] Loading video: {self.video_path}")
        self.frames, self.fps = self.frame_extractor.extract_frames(self.video_path)
        self.frame_extractor.save_sample_frames(self.frames, num_samples=6)
        
        print(f"✓ Loaded {len(self.frames)} frames at {self.fps} FPS")
    
    def estimate_pose(self):
        """Perform pose estimation"""
        print(f"\n[2/7] Performing pose estimation...")
        self.pose_frames, self.joint_data = self.pose_estimator.process_frames(self.frames)
        
        # Save pose video
        self.pose_estimator.save_video(self.pose_frames, self.fps)
        self.pose_estimator.save_sample_frames(self.pose_frames, num_samples=6)
        
        print(f"✓ Detected poses in {len(self.joint_data)} frames")
    
    def extract_silhouettes(self, method='threshold'):
        """Extract silhouettes"""
        print(f"\n[3/7] Extracting silhouettes using {method} method...")
        
        if method == 'threshold':
            self.silhouette_frames = self.silhouette_extractor.extract_silhouettes(
                self.frames, threshold=120
            )
        else:
            self.silhouette_frames = self.silhouette_extractor.extract_with_background_subtraction(
                self.frames
            )
        
        # Save silhouette video
        self.silhouette_extractor.save_video(self.silhouette_frames, self.fps)
        self.silhouette_extractor.save_sample_frames(self.silhouette_frames, num_samples=6)
        
        print(f"✓ Extracted {len(self.silhouette_frames)} silhouettes")
    
    def generate_gei(self):
        """Generate Gait Energy Image"""
        print(f"\n[4/7] Generating Gait Energy Image...")
        
        self.gei = self.gei_generator.generate_gei(self.silhouette_frames)
        gei_path = self.gei_generator.save_gei(self.gei)
        
        # Also save colored version
        gei_colored = self.gei_generator.visualize_gei(self.gei)
        cv2.imwrite("outputs/gei_images/gait_energy_image_colored.jpg", gei_colored)
        
        print(f"✓ Generated GEI with shape: {self.gei.shape}")
    
    def compute_gait_parameters(self):
        """Compute gait parameters"""
        print(f"\n[5/7] Computing gait parameters...")
        
        if len(self.joint_data) == 0:
            print("⚠ No joint data available. Skipping parameter computation.")
            return
        
        self.gait_params_df = self.parameter_analyzer.compute_parameters(
            self.joint_data, fps=self.fps
        )
        
        # Save parameters
        self.parameter_analyzer.save_parameters(self.gait_params_df)
        
        # Generate plots
        self.parameter_analyzer.plot_all_parameters(self.gait_params_df)
        
        # Print summary
        summary = self.parameter_analyzer.get_summary_statistics(self.gait_params_df)
        print("\n📊 Gait Parameter Summary:")
        for key, value in summary.items():
            print(f"   {key}: {value:.4f}")
        
        print(f"✓ Computed gait parameters")
    
    def fuse_features(self):
        """Fuse pose and GEI features"""
        print(f"\n[6/7] Fusing pose and GEI features...")
        
        # Extract pose features
        if self.gait_params_df is not None and len(self.gait_params_df) > 0:
            pose_features = self.feature_fusion.extract_pose_features(self.gait_params_df)
            print(f"   Pose features: {len(pose_features)} dimensions")
        else:
            print("⚠ No pose features available")
            pose_features = np.zeros(48)  # Default size
        
        # Extract GEI features
        if self.gei is not None:
            gei_features = self.feature_fusion.extract_gei_features(self.gei)
            print(f"   GEI features: {len(gei_features)} dimensions")
        else:
            print("⚠ No GEI available")
            gei_features = np.zeros(8192)  # Default size
        
        # Fuse features
        self.hybrid_features = self.feature_fusion.fuse_features(
            pose_features, gei_features, method='concatenate'
        )
        
        print(f"✓ Generated hybrid features: {len(self.hybrid_features)} dimensions")
    
    def generate_report(self):
        """Generate analysis report"""
        print(f"\n[7/7] Generating analysis report...")
        
        report_path = "results/gait_analysis_report.txt"
        os.makedirs("results", exist_ok=True)
        
        with open(report_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("GAIT ANALYSIS REPORT\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"Video: {self.video_path}\n")
            f.write(f"Total Frames: {len(self.frames)}\n")
            f.write(f"FPS: {self.fps}\n")
            f.write(f"Duration: {len(self.frames)/self.fps:.2f} seconds\n\n")
            
            f.write("-"*60 + "\n")
            f.write("POSE ESTIMATION RESULTS\n")
            f.write("-"*60 + "\n")
            f.write(f"Frames with detected pose: {len(self.joint_data)}\n")
            f.write(f"Detection rate: {len(self.joint_data)/len(self.frames)*100:.2f}%\n\n")
            
            if self.gait_params_df is not None:
                f.write("-"*60 + "\n")
                f.write("GAIT PARAMETERS\n")
                f.write("-"*60 + "\n")
                summary = self.parameter_analyzer.get_summary_statistics(self.gait_params_df)
                for key, value in summary.items():
                    f.write(f"{key}: {value:.4f}\n")
                f.write("\n")
            
            f.write("-"*60 + "\n")
            f.write("FEATURE EXTRACTION\n")
            f.write("-"*60 + "\n")
            f.write(f"GEI shape: {self.gei.shape if self.gei is not None else 'N/A'}\n")
            f.write(f"Hybrid feature dimensions: {len(self.hybrid_features) if self.hybrid_features is not None else 'N/A'}\n\n")
            
            f.write("-"*60 + "\n")
            f.write("OUTPUT FILES\n")
            f.write("-"*60 + "\n")
            f.write("✓ Pose video: outputs/pose_videos/pose_output.mp4\n")
            f.write("✓ Silhouette video: outputs/silhouettes/silhouette_output.mp4\n")
            f.write("✓ GEI image: outputs/gei_images/gait_energy_image.jpg\n")
            f.write("✓ Parameter plots: outputs/plots/\n")
            f.write("✓ Parameter data: results/gait_parameters.csv\n")
        
        print(f"✓ Report saved to: {report_path}")
    
    def run_complete_analysis(self, video_path=None):
        """Run complete gait analysis pipeline"""
        try:
            self.load_video(video_path)
            self.estimate_pose()
            self.extract_silhouettes()
            self.generate_gei()
            self.compute_gait_parameters()
            self.fuse_features()
            self.generate_report()
            
            print("\n" + "="*60)
            print("✓ ANALYSIS COMPLETE!")
            print("="*60)
            print("\n📁 Check the following directories for outputs:")
            print("   - outputs/pose_videos/")
            print("   - outputs/silhouettes/")
            print("   - outputs/gei_images/")
            print("   - outputs/plots/")
            print("   - results/")
            
            return True
            
        except Exception as e:
            print(f"\n❌ Error during analysis: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


def download_sample_video():
    """Download a sample gait video for testing"""
    print("\n📥 Downloading sample gait video...")
    
    # Create sample video directory
    os.makedirs("data/sample_videos", exist_ok=True)
    
    # For demonstration, we'll create instructions for the user
    print("\n" + "="*60)
    print("SAMPLE VIDEO INSTRUCTIONS")
    print("="*60)
    print("\nTo test the system, you can:")
    print("\n1. Download CASIA-B dataset:")
    print("   http://www.cbsr.ia.ac.cn/english/Gait%20Databases.asp")
    print("\n2. Use sample videos from:")
    print("   https://www.youtube.com/results?search_query=person+walking+side+view")
    print("   (Download using youtube-dl or similar tool)")
    print("\n3. Record your own video:")
    print("   - Use smartphone or webcam")
    print("   - Record person walking from side view")
    print("   - 5-10 seconds duration")
    print("   - Save as MP4 format")
    print("\n4. Place video in: data/sample_videos/")
    print("="*60)


def main():
    """Main entry point"""
    print("\n" + "="*60)
    print("HYBRID GAIT ANALYSIS SYSTEM - MAIN PIPELINE")
    print("="*60)
    
    # Check for video files
    video_files = glob.glob("data/sample_videos/*.mp4") + glob.glob("data/raw_videos/*.mp4")
    
    if len(video_files) == 0:
        print("\n⚠ No video files found!")
        download_sample_video()
        print("\nPlease add a video file and run again.")
        return
    
    print(f"\n📹 Found {len(video_files)} video file(s):")
    for i, video in enumerate(video_files):
        print(f"   {i+1}. {video}")
    
    # Use first video
    video_path = video_files[0]
    print(f"\n▶ Processing: {video_path}")
    
    # Initialize and run system
    system = HybridGaitAnalysisSystem()
    success = system.run_complete_analysis(video_path)
    
    if success:
        print("\n✅ System test completed successfully!")
    else:
        print("\n❌ System test failed. Check error messages above.")


if __name__ == "__main__":
    main()

