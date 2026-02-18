# Hybrid Gait Analysis System - Implementation Guide

This guide provides a detailed, step-by-step process to implement and test the complete gait analysis system.

## 📋 Table of Contents
1. [Environment Setup](#1-environment-setup)
2. [Project Structure Creation](#2-project-structure-creation)
3. [Dataset Acquisition](#3-dataset-acquisition)
4. [Module Implementation](#4-module-implementation)
5. [Testing & Validation](#5-testing--validation)
6. [Results Analysis](#6-results-analysis)
7. [Documentation & Presentation](#7-documentation--presentation)

---

## 1. Environment Setup

### Step 1.1: Install Python
Ensure Python 3.8+ is installed:
```bash
python --version  # Should show 3.8 or higher
```

### Step 1.2: Create Virtual Environment
```bash
# Navigate to project directory
cd /Users/sainitheesh/Desktop/untitled\ folder

# Create virtual environment
python -m venv gait_env

# Activate it
source gait_env/bin/activate  # macOS/Linux
# OR
gait_env\Scripts\activate  # Windows
```

### Step 1.3: Install Dependencies
```bash
pip install -r requirements.txt
```

**Expected output**: All packages installed successfully

### Step 1.4: Verify Installation
```bash
python -c "import cv2, mediapipe, numpy, pandas, matplotlib, sklearn; print('All packages imported successfully!')"
```

**Status**: ✅ Complete when all imports work without errors

---

## 2. Project Structure Creation

### Step 2.1: Create Directory Structure
```bash
# Create all required directories
mkdir -p data/raw_videos data/sample_videos
mkdir -p outputs/frames outputs/pose_videos outputs/silhouettes outputs/gei_images outputs/plots
mkdir -p results models
mkdir -p src

# Verify structure
ls -R
```

**Expected structure**:
```
.
├── data/
│   ├── raw_videos/
│   └── sample_videos/
├── outputs/
│   ├── frames/
│   ├── pose_videos/
│   ├── silhouettes/
│   ├── gei_images/
│   └── plots/
├── results/
├── models/
├── src/
├── requirements.txt
├── main_gait_analysis.py
└── README.md
```

**Status**: ✅ Complete when all directories exist

---

## 3. Dataset Acquisition

### Option A: CASIA-B Dataset (Recommended)

#### Step 3.1: Download CASIA-B
1. Visit: http://www.cbsr.ia.ac.cn/english/Gait%20Databases.asp
2. Register and request access
3. Download sample videos (at least 5-10 subjects)
4. Extract to `data/raw_videos/`

**Dataset details**:
- 124 subjects
- Multiple views (0°, 18°, 36°, 54°, 72°, 90°, 108°, 126°, 144°, 162°, 180°)
- Different conditions (normal, bag, coat)
- Resolution: 320x240
- Format: AVI

#### Step 3.2: Organize CASIA-B Files
```bash
# Example structure
data/raw_videos/
├── subject001_nm-01_090.avi
├── subject001_nm-02_090.avi
├── subject002_nm-01_090.avi
└── ...
```

### Option B: Record Custom Videos

#### Step 3.1: Recording Setup
**Equipment needed**:
- Smartphone or webcam
- Tripod or stable surface
- Well-lit area with plain background

**Recording guidelines**:
1. **Camera position**: Side view (90° angle to walking direction)
2. **Distance**: 3-5 meters from subject
3. **Height**: Camera at waist level
4. **Duration**: 5-10 seconds per video
5. **Walking**: Natural pace, straight line
6. **Lighting**: Bright, even lighting
7. **Background**: Plain, contrasting with clothing

#### Step 3.2: Record Multiple Subjects
```bash
# Record at least 3-5 different people
# Save as: subject01_walk1.mp4, subject01_walk2.mp4, etc.
```

#### Step 3.3: Transfer Videos
```bash
# Copy videos to project
cp /path/to/videos/*.mp4 data/sample_videos/
```

### Option C: Download from YouTube

#### Step 3.1: Install youtube-dl
```bash
pip install yt-dlp
```

#### Step 3.2: Download Videos
```bash
# Search YouTube for "person walking side view"
# Download using:
yt-dlp -f 'bestvideo[height<=720]' -o 'data/sample_videos/%(title)s.%(ext)s' [VIDEO_URL]
```

**Status**: ✅ Complete when you have at least 3-5 video files in `data/` directories

---

## 4. Module Implementation

All modules are already implemented! Let's verify each one:

### Step 4.1: Test Frame Extraction
```bash
python -c "
from src.frame_extraction import FrameExtractor
import os

# Find first video file
video_dir = 'data/sample_videos'
if not os.path.exists(video_dir):
    video_dir = 'data/raw_videos'

videos = [f for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi'))]
if videos:
    video_path = os.path.join(video_dir, videos[0])
    extractor = FrameExtractor()
    frames, fps = extractor.extract_frames(video_path)
    print(f'✅ Extracted {len(frames)} frames at {fps} FPS')
else:
    print('❌ No video files found. Please add videos to data/ directory.')
"
```

**Expected output**: `✅ Extracted X frames at Y FPS`

### Step 4.2: Test Pose Estimation
```bash
python -c "
from src.frame_extraction import FrameExtractor
from src.pose_estimation import PoseEstimator
import os

video_dir = 'data/sample_videos'
if not os.path.exists(video_dir):
    video_dir = 'data/raw_videos'

videos = [f for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi'))]
if videos:
    video_path = os.path.join(video_dir, videos[0])
    extractor = FrameExtractor()
    frames, fps = extractor.extract_frames(video_path)
    
    estimator = PoseEstimator()
    pose_frames, joint_data = estimator.process_frames(frames)
    print(f'✅ Processed {len(pose_frames)} frames with pose detection')
    print(f'✅ Extracted {len(joint_data)} joint data points')
else:
    print('❌ No video files found')
"
```

**Expected output**: 
```
✅ Processed X frames with pose detection
✅ Extracted Y joint data points
```

### Step 4.3: Test Silhouette Extraction
```bash
python -c "
from src.frame_extraction import FrameExtractor
from src.silhouette_extraction import SilhouetteExtractor
import os

video_dir = 'data/sample_videos'
if not os.path.exists(video_dir):
    video_dir = 'data/raw_videos'

videos = [f for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi'))]
if videos:
    video_path = os.path.join(video_dir, videos[0])
    extractor = FrameExtractor()
    frames, fps = extractor.extract_frames(video_path)
    
    sil_extractor = SilhouetteExtractor()
    silhouettes = sil_extractor.extract_silhouettes(frames, method='threshold')
    print(f'✅ Extracted {len(silhouettes)} silhouettes')
else:
    print('❌ No video files found')
"
```

**Expected output**: `✅ Extracted X silhouettes`

### Step 4.4: Test GEI Generation
```bash
python -c "
from src.frame_extraction import FrameExtractor
from src.silhouette_extraction import SilhouetteExtractor
from src.gei_generation import GEIGenerator
import os

video_dir = 'data/sample_videos'
if not os.path.exists(video_dir):
    video_dir = 'data/raw_videos'

videos = [f for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi'))]
if videos:
    video_path = os.path.join(video_dir, videos[0])
    extractor = FrameExtractor()
    frames, fps = extractor.extract_frames(video_path)
    
    sil_extractor = SilhouetteExtractor()
    silhouettes = sil_extractor.extract_silhouettes(frames)
    
    gei_gen = GEIGenerator()
    gei = gei_gen.generate_gei(silhouettes)
    print(f'✅ Generated GEI with shape: {gei.shape}')
else:
    print('❌ No video files found')
"
```

**Expected output**: `✅ Generated GEI with shape: (128, 64)`

### Step 4.5: Test Gait Parameters
```bash
python -c "
from src.frame_extraction import FrameExtractor
from src.pose_estimation import PoseEstimator
from src.gait_parameters import GaitParameterAnalyzer
import os

video_dir = 'data/sample_videos'
if not os.path.exists(video_dir):
    video_dir = 'data/raw_videos'

videos = [f for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi'))]
if videos:
    video_path = os.path.join(video_dir, videos[0])
    extractor = FrameExtractor()
    frames, fps = extractor.extract_frames(video_path)
    
    estimator = PoseEstimator()
    pose_frames, joint_data = estimator.process_frames(frames)
    
    analyzer = GaitParameterAnalyzer()
    params_df = analyzer.compute_parameters(joint_data, fps)
    print(f'✅ Computed {len(params_df)} parameter measurements')
    print(f'✅ Parameters: {list(params_df.columns)}')
else:
    print('❌ No video files found')
"
```

**Expected output**: 
```
✅ Computed X parameter measurements
✅ Parameters: ['frame', 'step_length', 'cadence', 'symmetry', ...]
```

**Status**: ✅ Complete when all module tests pass

---

## 5. Testing & Validation

### Step 5.1: Run Complete Pipeline
```bash
python main_gait_analysis.py
```

**What happens**:
1. Searches for video files in `data/` directories
2. Processes first video found
3. Runs all 7 analysis steps
4. Generates outputs in `outputs/` and `results/`
5. Creates comprehensive report

**Expected duration**: 30 seconds - 2 minutes (depending on video length)

### Step 5.2: Verify Outputs

#### Check Video Outputs
```bash
# Pose video with skeleton overlay
open outputs/pose_videos/pose_output.mp4

# Silhouette video
open outputs/silhouettes/silhouette_output.mp4
```

**What to look for**:
- ✅ Skeleton accurately tracks body joints
- ✅ Silhouettes are clean and clear
- ✅ No major tracking failures

#### Check Image Outputs
```bash
# GEI images
open outputs/gei_images/gait_energy_image.jpg
open outputs/gei_images/gait_energy_image_colored.jpg
```

**What to look for**:
- ✅ Clear body outline visible
- ✅ Legs show walking motion
- ✅ No excessive noise

#### Check Plots
```bash
# Parameter plots
open outputs/plots/step_length.png
open outputs/plots/symmetry.png
open outputs/plots/ankle_trajectories.png
open outputs/plots/knee_angles.png
```

**What to look for**:
- ✅ Smooth curves (not erratic)
- ✅ Periodic patterns (walking is cyclic)
- ✅ Reasonable values

#### Check Data Files
```bash
# View CSV data
cat results/gait_parameters.csv

# View analysis report
cat results/gait_analysis_report.txt
```

### Step 5.3: Test Multiple Videos
```bash
# Process all videos in directory
for video in data/sample_videos/*.mp4; do
    echo "Processing: $video"
    python main_gait_analysis.py
done
```

### Step 5.4: Validate Results

Create a validation checklist:

| Check | Expected | Status |
|-------|----------|--------|
| Pose detection rate | >80% of frames | ⬜ |
| GEI clarity | Clear body outline | ⬜ |
| Step length | 0.5-1.0 meters | ⬜ |
| Cadence | 90-130 steps/min | ⬜ |
| Symmetry | <0.1 (balanced) | ⬜ |
| Knee angles | 0-70 degrees | ⬜ |
| No crashes | All videos process | ⬜ |

**Status**: ✅ Complete when all checks pass

---

## 6. Results Analysis

### Step 6.1: Analyze Parameter Trends
```python
import pandas as pd
import matplotlib.pyplot as plt

# Load results
df = pd.read_csv('results/gait_parameters.csv')

# Statistical summary
print(df.describe())

# Identify anomalies
mean_step = df['step_length'].mean()
std_step = df['step_length'].std()
anomalies = df[abs(df['step_length'] - mean_step) > 2*std_step]
print(f"Detected {len(anomalies)} anomalous frames")
```

### Step 6.2: Compare Multiple Subjects
```python
# If you have multiple subjects
subjects = ['subject01', 'subject02', 'subject03']
results = {}

for subject in subjects:
    df = pd.read_csv(f'results/{subject}_gait_parameters.csv')
    results[subject] = {
        'avg_step_length': df['step_length'].mean(),
        'avg_cadence': df['cadence'].mean(),
        'avg_symmetry': df['symmetry'].mean()
    }

# Compare
import pandas as pd
comparison = pd.DataFrame(results).T
print(comparison)
```

### Step 6.3: Classification Performance
```python
from src.classification import GaitClassifier
import numpy as np

# Load features for multiple subjects
X = []  # Feature vectors
y = []  # Subject labels

# Train classifier
classifier = GaitClassifier(model_type='svm')
results = classifier.train(X, y)

print(f"Accuracy: {results['accuracy']:.2%}")
print(f"Precision: {results['precision']:.2%}")
print(f"Recall: {results['recall']:.2%}")
```

**Status**: ✅ Complete when results are documented

---

## 7. Documentation & Presentation

### Step 7.1: Update Final Report
Add these sections to your report:

1. **Implementation Details**
   - Technologies used
   - Module descriptions
   - Code structure

2. **Experimental Setup**
   - Dataset description
   - Hardware specifications
   - Software versions

3. **Results**
   - Sample outputs (images, plots)
   - Performance metrics
   - Comparison tables

4. **Discussion**
   - Strengths and limitations
   - Challenges faced
   - Future improvements

### Step 7.2: Create Demonstration Video
```bash
# Combine outputs into demo video
ffmpeg -i outputs/pose_videos/pose_output.mp4 \
       -i outputs/silhouettes/silhouette_output.mp4 \
       -filter_complex hstack \
       demo_video.mp4
```

### Step 7.3: Prepare Presentation Slides
Include:
1. Title slide
2. Problem statement
3. System architecture
4. Implementation details
5. Results (with visuals)
6. Demo video
7. Conclusions
8. Future work

### Step 7.4: Create Project Poster
Key elements:
- System diagram
- Sample GEI images
- Parameter plots
- Performance metrics
- QR code to GitHub repo

**Status**: ✅ Complete when all documentation is ready

---

## 🎯 Success Criteria

Your implementation is complete when:

- ✅ All dependencies installed without errors
- ✅ All 7 modules implemented and tested
- ✅ Pipeline processes videos successfully
- ✅ Outputs generated (videos, images, plots, CSV)
- ✅ Results validated and documented
- ✅ README and guides created
- ✅ Presentation materials prepared

---

## 🐛 Common Issues & Solutions

### Issue 1: MediaPipe not detecting pose
**Symptoms**: Empty joint_data or all None values
**Solutions**:
- Ensure side view of person
- Check lighting (should be bright)
- Verify full body is visible
- Try different video

### Issue 2: Poor silhouette quality
**Symptoms**: Noisy or incomplete silhouettes
**Solutions**:
- Adjust threshold in `silhouette_extraction.py` (line 30)
- Try MOG2 method instead of threshold
- Use plain background
- Improve lighting

### Issue 3: Erratic parameter values
**Symptoms**: Unrealistic step lengths or cadence
**Solutions**:
- Check FPS value (should match video)
- Verify pose detection quality
- Smooth data using moving average
- Filter outliers

### Issue 4: Low classification accuracy
**Symptoms**: <70% accuracy
**Solutions**:
- Collect more training data
- Ensure consistent recording conditions
- Try different classifier (SVM vs Random Forest)
- Tune hyperparameters

---

## 📞 Getting Help

If you encounter issues:

1. Check error messages carefully
2. Review this guide's troubleshooting section
3. Verify all dependencies are installed
4. Test individual modules separately
5. Check video quality and format

---

## 🎓 Learning Resources

- **MediaPipe Documentation**: https://google.github.io/mediapipe/
- **OpenCV Tutorials**: https://docs.opencv.org/master/d9/df8/tutorial_root.html
- **Gait Analysis Papers**: Search "gait recognition" on Google Scholar
- **CASIA-B Dataset**: http://www.cbsr.ia.ac.cn/english/Gait%20Databases.asp

---

**Good luck with your implementation! 🚀**