#!/bin/bash

# Hybrid Gait Analysis System - Quick Start Script
# This script sets up the environment and runs a test

echo "=========================================="
echo "Hybrid Gait Analysis System - Quick Start"
echo "=========================================="
echo ""

# Check Python version
echo "Step 1: Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Found Python $python_version"
echo ""

# Create virtual environment
echo "Step 2: Creating virtual environment..."
if [ ! -d "gait_env" ]; then
    python3 -m venv gait_env
    echo "✅ Virtual environment created"
else
    echo "✅ Virtual environment already exists"
fi
echo ""

# Activate virtual environment
echo "Step 3: Activating virtual environment..."
source gait_env/bin/activate
echo "✅ Virtual environment activated"
echo ""

# Install dependencies
echo "Step 4: Installing dependencies..."
echo "This may take a few minutes..."
pip install --upgrade pip > /dev/null 2>&1
pip install -r requirements.txt
if [ $? -eq 0 ]; then
    echo "✅ All dependencies installed successfully"
else
    echo "❌ Error installing dependencies"
    exit 1
fi
echo ""

# Create directory structure
echo "Step 5: Creating directory structure..."
mkdir -p data/raw_videos data/sample_videos
mkdir -p outputs/frames outputs/pose_videos outputs/silhouettes outputs/gei_images outputs/plots
mkdir -p results models
echo "✅ Directory structure created"
echo ""

# Check for video files
echo "Step 6: Checking for video files..."
video_count=$(find data -name "*.mp4" -o -name "*.avi" | wc -l)
if [ $video_count -gt 0 ]; then
    echo "✅ Found $video_count video file(s)"
    echo ""
    echo "=========================================="
    echo "Setup Complete! Ready to run analysis."
    echo "=========================================="
    echo ""
    echo "To run the analysis:"
    echo "  python main_gait_analysis.py"
    echo ""
    echo "To deactivate virtual environment:"
    echo "  deactivate"
    echo ""
else
    echo "⚠️  No video files found in data/ directory"
    echo ""
    echo "=========================================="
    echo "Setup Complete! Next steps:"
    echo "=========================================="
    echo ""
    echo "1. Add video files to data/sample_videos/ or data/raw_videos/"
    echo ""
    echo "   Option A: Download CASIA-B dataset"
    echo "   http://www.cbsr.ia.ac.cn/english/Gait%20Databases.asp"
    echo ""
    echo "   Option B: Record your own videos"
    echo "   - Use smartphone or webcam"
    echo "   - Side view of person walking"
    echo "   - 5-10 seconds duration"
    echo "   - Save as MP4 format"
    echo ""
    echo "   Option C: Download from YouTube"
    echo "   pip install yt-dlp"
    echo "   yt-dlp -f 'bestvideo[height<=720]' [VIDEO_URL]"
    echo ""
    echo "2. Run the analysis:"
    echo "   python main_gait_analysis.py"
    echo ""
    echo "3. Check outputs in:"
    echo "   - outputs/pose_videos/"
    echo "   - outputs/gei_images/"
    echo "   - outputs/plots/"
    echo "   - results/"
    echo ""
fi

echo "For detailed instructions, see IMPLEMENTATION_GUIDE.md"
echo ""

# Made with Bob
