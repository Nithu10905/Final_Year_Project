"""
Frame Extraction Module
Extracts frames from video files for gait analysis
"""

import cv2
import os
import numpy as np
from pathlib import Path


class FrameExtractor:
    """Extract frames from video files"""
    
    def __init__(self, output_dir="outputs/frames"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def extract_frames(self, video_path, resize=(640, 480), max_frames=None):
        """
        Extract frames from video
        
        Args:
            video_path: Path to video file
            resize: Tuple (width, height) to resize frames
            max_frames: Maximum number of frames to extract (None = all)
            
        Returns:
            List of frames, fps of video
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        if fps <= 0:
            fps = 30  # Default FPS
            print(f"Warning: Could not detect FPS, using default: {fps}")
        
        frames = []
        frame_count = 0
        
        print(f"Extracting frames from: {video_path}")
        print(f"Video FPS: {fps}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize frame
            if resize:
                frame = cv2.resize(frame, resize)
            
            frames.append(frame)
            frame_count += 1
            
            # Stop if max_frames reached
            if max_frames and frame_count >= max_frames:
                break
        
        cap.release()
        print(f"Extracted {len(frames)} frames")
        
        return frames, fps
    
    def save_sample_frames(self, frames, num_samples=6, prefix="frame"):
        """Save sample frames to disk"""
        step = max(1, len(frames) // num_samples)
        
        for i, idx in enumerate(range(0, len(frames), step)[:num_samples]):
            frame_path = os.path.join(self.output_dir, f"{prefix}_{i:03d}.jpg")
            cv2.imwrite(frame_path, frames[idx])
        
        print(f"Saved {num_samples} sample frames to {self.output_dir}")
    
    def get_video_info(self, video_path):
        """Get video metadata"""
        cap = cv2.VideoCapture(video_path)
        
        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        }
        
        cap.release()
        return info


if __name__ == "__main__":
    # Test the module
    extractor = FrameExtractor()
    
    # Example usage
    video_path = "data/sample_videos/test_video.mp4"
    if os.path.exists(video_path):
        frames, fps = extractor.extract_frames(video_path)
        extractor.save_sample_frames(frames)
        print(f"Processed {len(frames)} frames at {fps} FPS")

