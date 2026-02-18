# Troubleshooting Guide

## Common Issues and Solutions

### 1. "Failed to create annotated videos"

**Problem:** The dashboard shows "Failed to create annotated videos" error.

**Possible Causes & Solutions:**

#### A. Missing YOLOv8 Detection Model
```bash
# Check if yolov8n.pt exists in project root
ls -la yolov8n.pt

# If missing, download it:
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

#### B. Video Format Issues
- **Solution:** Ensure videos are in MP4 format
- Convert if needed:
```bash
ffmpeg -i input_video.avi -c:v libx264 -c:a aac output_video.mp4
```

#### C. FFmpeg Not Installed
- **Check:** `ffmpeg -version`
- **Install on macOS:** `brew install ffmpeg`
- **Install on Ubuntu:** `sudo apt-get install ffmpeg`
- **Install on Windows:** Download from https://ffmpeg.org/download.html

#### D. Insufficient Disk Space
```bash
# Check available space
df -h

# Clean up old outputs
rm -rf outputs/annotated_videos/*
```

#### E. Temporary File Cleanup Issue
- The system now keeps temporary files until annotation is complete
- If you see permission errors, check folder permissions:
```bash
chmod -R 755 outputs/
```

---

### 2. "Import Error: No module named 'streamlit'"

**Problem:** Dashboard won't start due to missing dependencies.

**Solution:**
```bash
# Install all dependencies
pip install -r requirements.txt

# Or install individually
pip install streamlit opencv-python numpy pandas matplotlib plotly ultralytics
```

---

### 3. Low Detection Rate / No Persons Detected

**Problem:** YOLOv8 not detecting people in video.

**Possible Causes & Solutions:**

#### A. Video Quality Too Low
- **Minimum resolution:** 320x240
- **Recommended:** 640x480 or higher
- **Solution:** Use higher quality video source

#### B. Poor Lighting
- **Solution:** Adjust confidence threshold in code:
```python
# In src/video_annotator.py, line 109
results = self.model(frame, verbose=False, conf=0.2)  # Lower from 0.3 to 0.2
```

#### C. Unusual Camera Angle
- **Solution:** System works best with side views (90° angle)
- Overhead views may have lower detection rates

---

### 4. "KeyError: 'left_ankle_x'" or Similar Joint Errors

**Problem:** Missing joint data causing parameter computation to fail.

**Solution:** This should be automatically handled, but if it persists:

```python
# The system has robust error handling with default values
# If you still see this error, check:

# 1. Ensure you're using the latest code
# 2. Check that gait_parameters.py has proper error handling
# 3. Verify joint_data DataFrame has required columns
```

---

### 5. Dashboard Crashes or Freezes

**Problem:** Streamlit dashboard becomes unresponsive.

**Solutions:**

#### A. Large Video Files
```bash
# Reduce video size before uploading
ffmpeg -i large_video.mp4 -vf scale=640:480 -r 15 smaller_video.mp4
```

#### B. Memory Issues
- **Close other applications**
- **Restart dashboard:**
```bash
# Kill existing process
pkill -f streamlit

# Restart
streamlit run dashboard.py
```

#### C. Browser Cache
- Clear browser cache
- Try incognito/private mode
- Use Chrome or Firefox (recommended)

---

### 6. "Model Download Failed" or Slow Model Loading

**Problem:** YOLOv8 models not downloading or taking too long.

**Solutions:**

#### A. Manual Download
```bash
# Download models manually
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n-pose.pt
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n-seg.pt
```

#### B. Network Issues
- Check internet connection
- Try using a VPN if downloads are blocked
- Download from alternative source

---

### 7. Video Annotation Takes Too Long

**Problem:** Annotation process is very slow.

**Solutions:**

#### A. Reduce Video Length
```bash
# Trim video to first 10 seconds
ffmpeg -i input.mp4 -t 10 -c copy output.mp4
```

#### B. Lower Frame Rate
```bash
# Reduce to 15 FPS
ffmpeg -i input.mp4 -r 15 output.mp4
```

#### C. Use GPU Acceleration
```python
# If you have NVIDIA GPU, ensure CUDA is installed
# YOLOv8 will automatically use GPU if available
```

---

### 8. "Permission Denied" Errors

**Problem:** Cannot write to output directories.

**Solution:**
```bash
# Fix permissions
chmod -R 755 outputs/
chmod -R 755 results/

# Or run with sudo (not recommended)
sudo streamlit run dashboard.py
```

---

### 9. Abnormality Detection Always Shows "Normal"

**Problem:** System not detecting any abnormalities.

**Possible Causes:**

#### A. Sensitivity Too Low
```python
# In dashboard.py or your script, change sensitivity:
detector = AdaptiveAbnormalityDetector(sensitivity='high')  # Instead of 'low'
```

#### B. Video Too Short
- **Minimum:** 3-5 seconds of walking
- **Recommended:** 10+ seconds
- **Solution:** Use longer video clips

#### C. Normal Gait Pattern
- The person may actually have normal gait
- System is working correctly

---

### 10. Comparison Video Not Created

**Problem:** Side-by-side comparison video fails.

**Solution:**

#### A. Check Video Dimensions
- Both videos should have similar dimensions
- System will resize automatically, but extreme differences may cause issues

#### B. Check create_comparison_video Method
```python
# Ensure method exists in video_annotator.py
# If missing, only individual annotated videos will be created
```

---

## Performance Optimization Tips

### 1. For Faster Processing
```python
# Use smaller YOLOv8 model (already using nano)
# Process fewer frames
frame_skip = 2  # Process every 2nd frame

# Lower resolution
# Resize video before processing
```

### 2. For Better Accuracy
```python
# Use larger YOLOv8 model
model = YOLO('yolov8s-pose.pt')  # Small instead of nano

# Higher confidence threshold
conf = 0.5  # Instead of 0.3

# Higher resolution video
# Use 720p or 1080p source
```

### 3. For CCTV Footage
```python
# Lower confidence threshold
conf = 0.2  # For low-quality CCTV

# Adaptive sensitivity
sensitivity = 'low'  # Reduce false positives

# Frame skip for low FPS
# CCTV often 10-15 FPS, process every frame
```

---

## System Requirements Check

### Minimum Requirements
```bash
# Check Python version (need 3.8+)
python --version

# Check pip
pip --version

# Check disk space (need 5GB+)
df -h

# Check RAM (need 8GB+)
free -h  # Linux
vm_stat  # macOS
```

### Verify Installation
```bash
# Test imports
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "from ultralytics import YOLO; print('Ultralytics: OK')"
python -c "import streamlit; print('Streamlit:', streamlit.__version__)"
```

---

## Getting Help

### 1. Check Logs
```bash
# Dashboard logs
streamlit run dashboard.py --logger.level=debug

# Python script logs
python main_gait_analysis.py --video test.mp4 2>&1 | tee log.txt
```

### 2. Enable Verbose Mode
```python
# In your script, enable verbose output
results = model(frame, verbose=True)  # Instead of verbose=False
```

### 3. Test Individual Components
```bash
# Test pose estimation only
python -c "from src.pose_estimation_yolo import YOLOPoseEstimator; print('Pose: OK')"

# Test silhouette extraction
python -c "from src.advanced_silhouette_extraction import AdvancedSilhouetteExtractor; print('Silhouette: OK')"

# Test video annotator
python -c "from src.video_annotator import GaitVideoAnnotator; print('Annotator: OK')"
```

### 4. Run Robustness Test
```bash
# Automated testing
python test_robustness.py data/sample_videos/video_01.mp4
```

---

## Quick Fixes Checklist

Before reporting an issue, try these quick fixes:

- [ ] Restart the dashboard
- [ ] Clear browser cache
- [ ] Check all model files exist (yolov8n.pt, yolov8n-pose.pt, yolov8n-seg.pt)
- [ ] Verify FFmpeg is installed
- [ ] Check disk space (need 5GB+)
- [ ] Ensure video is MP4 format
- [ ] Try with a different video
- [ ] Update dependencies: `pip install --upgrade -r requirements.txt`
- [ ] Check Python version (need 3.8+)
- [ ] Verify all folders exist: `mkdir -p outputs/annotated_videos`

---

## Error Messages Reference

### "RuntimeError: CUDA out of memory"
- **Solution:** Reduce batch size or use CPU
```python
# Force CPU usage
import torch
torch.cuda.is_available = lambda: False
```

### "FileNotFoundError: yolov8n.pt"
- **Solution:** Download model
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

### "cv2.error: OpenCV(4.x.x) error"
- **Solution:** Reinstall OpenCV
```bash
pip uninstall opencv-python opencv-python-headless
pip install opencv-python
```

### "ModuleNotFoundError: No module named 'ultralytics'"
- **Solution:** Install ultralytics
```bash
pip install ultralytics
```

---

## Contact & Support

If issues persist after trying these solutions:

1. Check documentation in other `.md` files
2. Review code comments in source files
3. Run automated tests: `python test_robustness.py`
4. Check system requirements in `README.md`

---

**Last Updated:** 2026-02-17  
**Version:** 1.0  
**Status:** Production Ready