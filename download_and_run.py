#!/usr/bin/env python3
"""
Download Kaggle gait dataset and run complete analysis pipeline
"""

import os
import sys
import subprocess

def install_dependencies():
    """Install required packages"""
    print("=" * 60)
    print("Step 1: Installing dependencies...")
    print("=" * 60)
    
    packages = [
        'kagglehub',
        'opencv-python',
        'mediapipe',
        'numpy',
        'pandas',
        'matplotlib',
        'scikit-learn',
        'tensorflow'
    ]
    
    for package in packages:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', package])
    
    print("✅ All dependencies installed!\n")

def download_dataset():
    """Download gait video dataset from Kaggle"""
    print("=" * 60)
    print("Step 2: Downloading dataset from Kaggle...")
    print("=" * 60)
    
    try:
        import kagglehub
        
        # Download the dataset
        print("Downloading 'salmon1/demo-gait-video' dataset...")
        path = kagglehub.dataset_download("salmon1/demo-gait-video")
        
        print(f"✅ Dataset downloaded to: {path}\n")
        return path
    
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        print("\nAlternative: You can manually download from:")
        print("https://www.kaggle.com/datasets/salmon1/demo-gait-video")
        return None

def organize_videos(dataset_path):
    """Copy videos to project data directory"""
    print("=" * 60)
    print("Step 3: Organizing video files...")
    print("=" * 60)
    
    if not dataset_path or not os.path.exists(dataset_path):
        print("❌ Dataset path not found")
        return False
    
    # Create data directories
    os.makedirs('data/raw_videos', exist_ok=True)
    os.makedirs('data/sample_videos', exist_ok=True)
    
    # Find all video files in dataset
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    video_files = []
    
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if any(file.lower().endswith(ext) for ext in video_extensions):
                video_files.append(os.path.join(root, file))
    
    if not video_files:
        print("❌ No video files found in dataset")
        return False
    
    # Copy videos to data directory
    import shutil
    for i, video_path in enumerate(video_files[:10], 1):  # Limit to first 10 videos
        dest_path = os.path.join('data/sample_videos', f'video_{i:02d}.mp4')
        print(f"Copying video {i}: {os.path.basename(video_path)}")
        shutil.copy2(video_path, dest_path)
    
    print(f"✅ Copied {len(video_files[:10])} videos to data/sample_videos/\n")
    return True

def run_analysis():
    """Run the gait analysis pipeline"""
    print("=" * 60)
    print("Step 4: Running gait analysis pipeline...")
    print("=" * 60)
    
    # Check if main script exists
    if not os.path.exists('main_gait_analysis.py'):
        print("❌ main_gait_analysis.py not found")
        return False
    
    # Run the analysis
    try:
        print("\nProcessing videos...\n")
        subprocess.check_call([sys.executable, 'main_gait_analysis.py'])
        print("\n✅ Analysis complete!\n")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running analysis: {e}")
        return False

def display_results():
    """Display information about generated outputs"""
    print("=" * 60)
    print("Step 5: Results Summary")
    print("=" * 60)
    
    output_dirs = {
        'Pose Videos': 'outputs/pose_videos',
        'Silhouette Videos': 'outputs/silhouettes',
        'GEI Images': 'outputs/gei_images',
        'Parameter Plots': 'outputs/plots',
        'Results Data': 'results'
    }
    
    print("\n📊 Generated Outputs:\n")
    
    for name, path in output_dirs.items():
        if os.path.exists(path):
            files = os.listdir(path)
            if files:
                print(f"✅ {name}: {len(files)} file(s)")
                for file in files[:3]:  # Show first 3 files
                    print(f"   - {file}")
                if len(files) > 3:
                    print(f"   ... and {len(files) - 3} more")
            else:
                print(f"⚠️  {name}: Empty")
        else:
            print(f"❌ {name}: Directory not found")
    
    print("\n" + "=" * 60)
    print("🎉 Complete! Check the outputs/ and results/ directories")
    print("=" * 60)

def main():
    """Main execution function"""
    print("\n" + "=" * 60)
    print("HYBRID GAIT ANALYSIS SYSTEM - AUTOMATED SETUP & RUN")
    print("=" * 60 + "\n")
    
    # Step 1: Install dependencies
    try:
        install_dependencies()
    except Exception as e:
        print(f"❌ Error installing dependencies: {e}")
        return
    
    # Step 2: Download dataset
    dataset_path = download_dataset()
    
    # Step 3: Organize videos
    if dataset_path:
        if not organize_videos(dataset_path):
            print("\n⚠️  Could not organize videos. Please add videos manually to data/sample_videos/")
            return
    else:
        print("\n⚠️  Dataset download failed. Please add videos manually to data/sample_videos/")
        print("You can download from: https://www.kaggle.com/datasets/salmon1/demo-gait-video")
        return
    
    # Step 4: Run analysis
    if not run_analysis():
        print("\n❌ Analysis failed. Check error messages above.")
        return
    
    # Step 5: Display results
    display_results()
    
    print("\n📝 Next Steps:")
    print("1. Review outputs in outputs/ directory")
    print("2. Check results/gait_analysis_report.txt for summary")
    print("3. View parameter plots in outputs/plots/")
    print("4. Watch pose and silhouette videos")
    print("5. Update your final report with these results")
    print("\n✨ Happy analyzing! ✨\n")

if __name__ == "__main__":
    main()

