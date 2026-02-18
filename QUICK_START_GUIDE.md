# Quick Start Guide - Run Your Gait Analysis Now!

## 🚀 Fastest Way to Get Started

### Option 1: Automated Script (Recommended)
```bash
# This will install everything and download the dataset
python3 download_and_run.py
```

**What it does:**
1. ✅ Installs all dependencies
2. ✅ Downloads Kaggle gait video dataset
3. ✅ Organizes videos into data/ directory
4. ✅ Runs complete analysis pipeline
5. ✅ Generates all outputs

---

### Option 2: Manual Setup (If automated script has issues)

#### Step 1: Fix NumPy Version Conflict
```bash
# Uninstall conflicting numpy
pip3 uninstall numpy -y

# Install compatible version
pip3 install numpy==1.24.3
```

#### Step 2: Install Dependencies
```bash
pip3 install -r requirements.txt
```

#### Step 3: Download Dataset Manually
```bash
# Install kagglehub
pip3 install kagglehub

# Download dataset
python3 -c "import kagglehub; path = kagglehub.dataset_download('salmon1/demo-gait-video'); print(f'Downloaded to: {path}')"
```

#### Step 4: Copy Videos
```bash
# Find where dataset was downloaded (from previous command output)
# Then copy videos to project
cp /path/to/downloaded/dataset/*.mp4 data/sample_videos/
```

#### Step 5: Run Analysis
```bash
python3 main_gait_analysis.py
```

---

### Option 3: Use Your Own Videos

#### Record Videos
1. Use smartphone or webcam
2. Record person walking from **side view** (90° angle)
3. Duration: 5-10 seconds
4. Save as MP4 format

#### Place Videos
```bash
# Copy your videos to data directory
cp /path/to/your/videos/*.mp4 data/sample_videos/
```

#### Run Analysis
```bash
python3 main_gait_analysis.py
```

---

## 📊 Expected Outputs

After running, check these directories:

### Videos
```bash
# Pose video with skeleton overlay
open outputs/pose_videos/pose_output.mp4

# Silhouette video
open outputs/silhouettes/silhouette_output.mp4
```

### Images
```bash
# Gait Energy Images
open outputs/gei_images/gait_energy_image.jpg
open outputs/gei_images/gait_energy_image_colored.jpg
```

### Plots
```bash
# Parameter visualizations
open outputs/plots/step_length.png
open outputs/plots/symmetry.png
open outputs/plots/ankle_trajectories.png
open outputs/plots/knee_angles.png
```

### Data
```bash
# View CSV data
cat results/gait_parameters.csv

# View analysis report
cat results/gait_analysis_report.txt
```

---

## 🐛 Troubleshooting

### Issue: NumPy Version Conflict
```bash
pip3 uninstall numpy -y
pip3 install numpy==1.24.3
pip3 install tensorflow==2.13.0
```

### Issue: MediaPipe Not Detecting Pose
**Solution**: Ensure video has:
- ✅ Side view of person
- ✅ Good lighting
- ✅ Full body visible
- ✅ Plain background

### Issue: No Videos Found
```bash
# Check if videos exist
ls -la data/sample_videos/
ls -la data/raw_videos/

# If empty, add videos manually
```

### Issue: Import Errors
```bash
# Reinstall all dependencies
pip3 install --force-reinstall -r requirements.txt
```

### Issue: Kaggle Authentication
If kagglehub asks for authentication:
1. Go to https://www.kaggle.com/
2. Sign in or create account
3. Go to Account → API → Create New Token
4. Download kaggle.json
5. Place in ~/.kaggle/kaggle.json

---

## ⚡ Quick Commands Reference

```bash
# Install everything
pip3 install -r requirements.txt

# Download dataset and run
python3 download_and_run.py

# Run analysis only
python3 main_gait_analysis.py

# Test individual modules
python3 -c "from src.frame_extraction import FrameExtractor; print('✅ OK')"
python3 -c "from src.pose_estimation import PoseEstimator; print('✅ OK')"
python3 -c "from src.silhouette_extraction import SilhouetteExtractor; print('✅ OK')"

# Check outputs
ls -R outputs/
ls -R results/

# View results
cat results/gait_analysis_report.txt
```

---

## 📝 What to Do After Running

1. **Review Outputs**
   - Watch pose and silhouette videos
   - Examine GEI images
   - Study parameter plots

2. **Analyze Results**
   - Check if parameters are in normal ranges
   - Compare across different subjects
   - Identify any anomalies

3. **Document Findings**
   - Take screenshots of best outputs
   - Note interesting patterns
   - Record performance metrics

4. **Update Report**
   - Add implementation details
   - Include sample outputs
   - Present results and analysis

5. **Prepare Presentation**
   - Create slides with visuals
   - Embed demo video
   - Highlight key findings

---

## 🎯 Success Checklist

- [ ] Dependencies installed without errors
- [ ] Videos downloaded or recorded
- [ ] Pipeline runs successfully
- [ ] Pose video shows accurate tracking
- [ ] Silhouettes are clean
- [ ] GEI shows clear body outline
- [ ] Parameter plots look reasonable
- [ ] CSV data generated
- [ ] Analysis report created

---

## 💡 Tips for Best Results

### Video Quality
- ✅ Use 720p or higher resolution
- ✅ 30 FPS or higher
- ✅ Good, even lighting
- ✅ Contrasting background
- ✅ Stable camera (tripod)

### Recording Setup
- ✅ Camera at waist height
- ✅ 3-5 meters from subject
- ✅ Side view (90° angle)
- ✅ Subject walks naturally
- ✅ Multiple takes for consistency

### Processing
- ✅ Process multiple videos
- ✅ Compare results
- ✅ Validate parameters
- ✅ Document everything

---

## 🚀 Ready to Start?

Choose your path:

**Path A: Automated** (Easiest)
```bash
python3 download_and_run.py
```

**Path B: Manual** (More control)
```bash
pip3 install -r requirements.txt
# Add videos to data/sample_videos/
python3 main_gait_analysis.py
```

**Path C: Custom Videos** (Your own data)
```bash
# Record videos → Place in data/sample_videos/
python3 main_gait_analysis.py
```

---

**Good luck! 🎉**

For detailed information, see:
- `README.md` - Complete documentation
- `IMPLEMENTATION_GUIDE.md` - Step-by-step guide
- `SYSTEM_ARCHITECTURE.md` - Technical details