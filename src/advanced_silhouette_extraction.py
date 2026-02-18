"""
Advanced Silhouette Extraction Module
Uses YOLOv8 segmentation to extract ONLY human silhouettes
Removes background noise for clean GEI generation
"""

import cv2
import numpy as np
import os
from ultralytics import YOLO


class AdvancedSilhouetteExtractor:
    """Extract clean human silhouettes using YOLOv8 segmentation"""
    
    def __init__(self, output_dir="outputs/silhouettes"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Load YOLOv8 segmentation model
        print("Loading YOLOv8 segmentation model...")
        try:
            self.model = YOLO('yolov8n-seg.pt')  # Nano segmentation model
            print("SUCCESS: YOLOv8 segmentation model loaded")
        except Exception as e:
            print(f"Warning: Could not load YOLOv8-seg: {e}")
            self.model = None
    
    def extract_human_silhouettes(self, frames, confidence_threshold=0.25):
        """
        Extract ONLY human silhouettes using YOLOv8 segmentation
        
        Args:
            frames: List of video frames
            confidence_threshold: Minimum confidence for person detection
            
        Returns:
            silhouette_frames: List of clean binary silhouette frames
            detection_info: Information about detections per frame
        """
        if self.model is None:
            print("YOLOv8 model not available, falling back to basic method")
            return self._fallback_extraction(frames)
        
        silhouette_frames = []
        detection_info = []
        
        print(f"Extracting human silhouettes from {len(frames)} frames...")
        
        for idx, frame in enumerate(frames):
            # Run YOLOv8 segmentation
            results = self.model(frame, verbose=False, conf=confidence_threshold)
            
            # Create blank mask
            height, width = frame.shape[:2]
            mask = np.zeros((height, width), dtype=np.uint8)
            
            # Extract person masks (class 0 is 'person' in COCO)
            person_detected = False
            for result in results:
                if result.masks is not None:
                    boxes = result.boxes
                    masks = result.masks.data.cpu().numpy()
                    classes = boxes.cls.cpu().numpy()
                    
                    for i, cls in enumerate(classes):
                        if int(cls) == 0:  # Person class
                            person_detected = True
                            # Get mask and resize to frame size
                            person_mask = masks[i]
                            person_mask = cv2.resize(person_mask, (width, height))
                            person_mask = (person_mask > 0.5).astype(np.uint8) * 255
                            
                            # Add to combined mask
                            mask = cv2.bitwise_or(mask, person_mask)
            
            # Apply morphological operations for cleaner silhouette
            if person_detected:
                kernel = np.ones((5, 5), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                
                # Fill holes
                mask = self._fill_holes(mask)
            
            # Convert to BGR for consistency
            silhouette = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            silhouette_frames.append(silhouette)
            
            detection_info.append({
                'frame': idx,
                'person_detected': person_detected,
                'mask_coverage': np.sum(mask > 0) / (height * width)
            })
            
            if (idx + 1) % 50 == 0:
                detected_count = sum(1 for d in detection_info if d['person_detected'])
                print(f"Processed {idx + 1}/{len(frames)} frames ({detected_count} with person)")
        
        detected_count = sum(1 for d in detection_info if d['person_detected'])
        print(f"SUCCESS: Silhouette extraction complete: {detected_count}/{len(frames)} frames with person detected")
        
        return silhouette_frames, detection_info
    
    def _fill_holes(self, mask):
        """Fill holes in binary mask"""
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Fill contours
        filled = mask.copy()
        cv2.drawContours(filled, contours, -1, 255, -1)
        
        return filled
    
    def _fallback_extraction(self, frames):
        """Fallback method using background subtraction"""
        silhouette_frames = []
        detection_info = []
        
        # Create background subtractor
        bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=False
        )
        
        print(f"Using fallback background subtraction method...")
        
        for idx, frame in enumerate(frames):
            # Apply background subtraction
            fg_mask = bg_subtractor.apply(frame)
            
            # Clean up the mask
            kernel = np.ones((5, 5), np.uint8)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
            
            # Find largest contour (assume it's the person)
            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Get largest contour
                largest_contour = max(contours, key=cv2.contourArea)
                
                # Create mask with only largest contour
                clean_mask = np.zeros_like(fg_mask)
                cv2.drawContours(clean_mask, [largest_contour], -1, 255, -1)
                fg_mask = clean_mask
            
            # Convert to BGR
            silhouette = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
            silhouette_frames.append(silhouette)
            
            detection_info.append({
                'frame': idx,
                'person_detected': len(contours) > 0,
                'mask_coverage': np.sum(fg_mask > 0) / fg_mask.size
            })
            
            if (idx + 1) % 50 == 0:
                print(f"Processed {idx + 1}/{len(frames)} frames")
        
        return silhouette_frames, detection_info
    
    def refine_silhouettes(self, silhouette_frames, min_area_ratio=0.01):
        """
        Refine silhouettes by removing small noise and keeping only main person
        
        Args:
            silhouette_frames: List of silhouette frames
            min_area_ratio: Minimum area ratio to keep (relative to frame size)
            
        Returns:
            refined_frames: Cleaned silhouette frames
        """
        refined_frames = []
        
        print(f"Refining {len(silhouette_frames)} silhouettes...")
        
        for frame in silhouette_frames:
            # Convert to grayscale
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            
            # Find contours
            contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Create clean mask
            height, width = gray.shape
            min_area = height * width * min_area_ratio
            clean_mask = np.zeros_like(gray)
            
            # Keep only large contours (filter noise)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area >= min_area:
                    cv2.drawContours(clean_mask, [contour], -1, 255, -1)
            
            # Convert back to BGR
            refined = cv2.cvtColor(clean_mask, cv2.COLOR_GRAY2BGR)
            refined_frames.append(refined)
        
        print(f"SUCCESS: Silhouette refinement complete")
        return refined_frames
    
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
        return output_path
    
    def save_sample_frames(self, frames, num_samples=6):
        """Save sample silhouette frames"""
        if len(frames) == 0:
            return
        
        step = max(1, len(frames) // num_samples)
        
        for i, idx in enumerate(range(0, len(frames), step)[:num_samples]):
            frame_path = os.path.join(self.output_dir, f"silhouette_frame_{i:03d}.jpg")
            cv2.imwrite(frame_path, frames[idx])
        
        print(f"Saved {num_samples} silhouette frames to {self.output_dir}")
    
    def get_binary_frames(self, silhouette_frames):
        """Convert silhouette frames to grayscale binary for GEI"""
        binary_frames = []
        
        for frame in silhouette_frames:
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            binary_frames.append(gray)
        
        return binary_frames
    
    def get_detection_statistics(self, detection_info):
        """Get statistics about person detection"""
        total_frames = len(detection_info)
        detected_frames = sum(1 for d in detection_info if d['person_detected'])
        avg_coverage = np.mean([d['mask_coverage'] for d in detection_info])
        
        stats = {
            'total_frames': total_frames,
            'detected_frames': detected_frames,
            'detection_rate': detected_frames / total_frames if total_frames > 0 else 0,
            'average_coverage': avg_coverage
        }
        
        return stats


if __name__ == "__main__":
    print("Advanced Silhouette Extraction Module")
    print("Uses YOLOv8 segmentation for clean human-only silhouettes")

