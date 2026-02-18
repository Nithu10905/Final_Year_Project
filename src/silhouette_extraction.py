"""
Silhouette Extraction Module
Extracts binary silhouettes from video frames using background subtraction
"""

import cv2
import numpy as np
import os


class SilhouetteExtractor:
    """Extract silhouettes from video frames"""
    
    def __init__(self, output_dir="outputs/silhouettes"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def extract_silhouettes(self, frames, threshold=120, use_adaptive=False):
        """
        Extract silhouettes from frames
        
        Args:
            frames: List of video frames
            threshold: Threshold value for binary conversion (0-255)
            use_adaptive: Use adaptive thresholding instead of fixed
            
        Returns:
            silhouette_frames: List of binary silhouette frames
        """
        silhouette_frames = []
        
        print(f"Extracting silhouettes from {len(frames)} frames...")
        
        for idx, frame in enumerate(frames):
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if use_adaptive:
                # Adaptive thresholding
                binary = cv2.adaptiveThreshold(
                    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY_INV, 11, 2
                )
            else:
                # Fixed thresholding
                _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
            
            # Apply morphological operations to clean up
            kernel = np.ones((3, 3), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            
            # Convert back to BGR for consistency
            silhouette = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
            silhouette_frames.append(silhouette)
            
            if (idx + 1) % 50 == 0:
                print(f"Processed {idx + 1}/{len(frames)} frames")
        
        print(f"Silhouette extraction complete")
        return silhouette_frames
    
    def extract_with_background_subtraction(self, frames):
        """
        Extract silhouettes using background subtraction (MOG2)
        Better for videos with static background
        """
        silhouette_frames = []
        
        # Create background subtractor
        bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=False
        )
        
        print(f"Extracting silhouettes using background subtraction...")
        
        for idx, frame in enumerate(frames):
            # Apply background subtraction
            fg_mask = bg_subtractor.apply(frame)
            
            # Clean up the mask
            kernel = np.ones((5, 5), np.uint8)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
            
            # Convert to BGR
            silhouette = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
            silhouette_frames.append(silhouette)
            
            if (idx + 1) % 50 == 0:
                print(f"Processed {idx + 1}/{len(frames)} frames")
        
        print(f"Background subtraction complete")
        return silhouette_frames
    
    def save_video(self, frames, fps, output_name="silhouette_output.mp4"):
        """Save silhouette frames as video"""
        if len(frames) == 0:
            print("No frames to save")
            return
        
        output_path = os.path.join(self.output_dir, output_name)
        height, width = frames[0].shape[:2]
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame in frames:
            out.write(frame)
        
        out.release()
        print(f"Saved silhouette video to: {output_path}")
    
    def save_sample_frames(self, frames, num_samples=6):
        """Save sample silhouette frames"""
        step = max(1, len(frames) // num_samples)
        
        for i, idx in enumerate(range(0, len(frames), step)[:num_samples]):
            frame_path = os.path.join(self.output_dir, f"silhouette_frame_{i:03d}.jpg")
            cv2.imwrite(frame_path, frames[idx])
        
        print(f"Saved {num_samples} silhouette frames to {self.output_dir}")
    
    def get_binary_frames(self, silhouette_frames):
        """Convert silhouette frames to grayscale binary for GEI"""
        binary_frames = []
        
        for frame in silhouette_frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            binary_frames.append(gray)
        
        return binary_frames


if __name__ == "__main__":
    # Test the module
    print("Silhouette Extraction Module")
    print("Use this module to extract binary silhouettes from gait videos")

