"""
Video Annotation Module
Draws bounding boxes and status labels on detected persons
Green = Normal, Red = Abnormal
"""

import cv2
import numpy as np
from ultralytics import YOLO


class GaitVideoAnnotator:
    """
    Annotates video with person detection boxes and gait status
    """
    
    def __init__(self):
        """Initialize video annotator with YOLOv8 detection model"""
        print("Loading YOLOv8 detection model for annotation...")
        try:
            self.model = YOLO('yolov8n.pt')  # Detection model (not pose)
            print("SUCCESS: YOLOv8 detection model loaded")
        except Exception as e:
            print(f"Warning: Could not load YOLOv8: {e}")
            self.model = None
        
        # Color definitions (BGR format for OpenCV)
        self.colors = {
            'normal': (0, 255, 0),      # Green
            'abnormal': (0, 0, 255),    # Red
            'mild': (0, 165, 255),      # Orange
            'moderate': (0, 100, 255),  # Dark Orange
            'severe': (0, 0, 255)       # Red
        }
        
        # Font settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.8
        self.font_thickness = 2
        self.box_thickness = 3
    
    def annotate_video(self, video_path, output_path, gait_status='Normal', 
                       confidence=0.0, show_confidence=True):
        """
        Annotate video with bounding boxes and status labels
        
        Args:
            video_path: Path to input video
            output_path: Path to save annotated video
            gait_status: Overall gait status ('Normal', 'Mild Abnormality', etc.)
            confidence: Confidence score (0-100)
            show_confidence: Whether to show confidence percentage
            
        Returns:
            success: Boolean indicating if annotation was successful
        """
        if self.model is None:
            print("YOLOv8 model not available")
            return False
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return False
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"Annotating video: {total_frames} frames at {fps} FPS...")
        
        # Determine color based on status
        status_lower = gait_status.lower()
        if 'normal' in status_lower:
            box_color = self.colors['normal']
            label_text = "NORMAL"
        elif 'severe' in status_lower:
            box_color = self.colors['severe']
            label_text = "SEVERE ABNORMALITY"
        elif 'moderate' in status_lower:
            box_color = self.colors['moderate']
            label_text = "MODERATE ABNORMALITY"
        elif 'mild' in status_lower:
            box_color = self.colors['mild']
            label_text = "MILD ABNORMALITY"
        else:
            box_color = self.colors['abnormal']
            label_text = "ABNORMAL"
        
        # Add confidence to label if requested
        if show_confidence and confidence > 0:
            label_text += f" ({confidence:.1f}%)"
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect persons in frame
            results = self.model(frame, verbose=False, conf=0.3)
            
            # Draw bounding boxes for each detected person
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Only process 'person' class (class 0 in COCO)
                    if int(box.cls) == 0:
                        # Get box coordinates
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        
                        # Draw bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), 
                                    box_color, self.box_thickness)
                        
                        # Prepare label background
                        label_size, _ = cv2.getTextSize(
                            label_text, self.font, self.font_scale, self.font_thickness
                        )
                        label_w, label_h = label_size
                        
                        # Draw label background (filled rectangle)
                        label_y = max(y1 - label_h - 10, 0)
                        cv2.rectangle(frame, 
                                    (x1, label_y), 
                                    (x1 + label_w + 10, label_y + label_h + 10),
                                    box_color, -1)
                        
                        # Draw label text
                        cv2.putText(frame, label_text,
                                  (x1 + 5, label_y + label_h + 5),
                                  self.font, self.font_scale,
                                  (255, 255, 255),  # White text
                                  self.font_thickness)
                        
                        # Draw detection confidence (small text below box)
                        det_conf_text = f"Det: {conf*100:.0f}%"
                        cv2.putText(frame, det_conf_text,
                                  (x1, y2 + 20),
                                  self.font, 0.5,
                                  box_color, 1)
            
            # Write annotated frame
            out.write(frame)
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"Processed {frame_count}/{total_frames} frames...")
        
        # Release resources
        cap.release()
        out.release()
        
        print(f"SUCCESS: Annotated video saved to: {output_path}")
        return True
    
    def annotate_frame(self, frame, gait_status='Normal', confidence=0.0):
        """
        Annotate a single frame with bounding boxes and status
        
        Args:
            frame: Input frame (numpy array)
            gait_status: Gait status string
            confidence: Confidence score
            
        Returns:
            annotated_frame: Frame with annotations
        """
        if self.model is None:
            return frame
        
        # Detect persons
        results = self.model(frame, verbose=False, conf=0.3)
        
        # Determine color and label
        status_lower = gait_status.lower()
        if 'normal' in status_lower:
            box_color = self.colors['normal']
            label_text = "NORMAL"
        elif 'severe' in status_lower:
            box_color = self.colors['severe']
            label_text = "SEVERE"
        elif 'moderate' in status_lower:
            box_color = self.colors['moderate']
            label_text = "MODERATE"
        elif 'mild' in status_lower:
            box_color = self.colors['mild']
            label_text = "MILD"
        else:
            box_color = self.colors['abnormal']
            label_text = "ABNORMAL"
        
        if confidence > 0:
            label_text += f" ({confidence:.0f}%)"
        
        # Draw boxes
        annotated = frame.copy()
        for result in results:
            boxes = result.boxes
            for box in boxes:
                if int(box.cls) == 0:  # Person class
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    # Draw box
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), 
                                box_color, self.box_thickness)
                    
                    # Draw label
                    label_size, _ = cv2.getTextSize(
                        label_text, self.font, self.font_scale, self.font_thickness
                    )
                    label_w, label_h = label_size
                    label_y = max(y1 - label_h - 10, 0)
                    
                    cv2.rectangle(annotated, 
                                (x1, label_y), 
                                (x1 + label_w + 10, label_y + label_h + 10),
                                box_color, -1)
                    
                    cv2.putText(annotated, label_text,
                              (x1 + 5, label_y + label_h + 5),
                              self.font, self.font_scale,
                              (255, 255, 255), self.font_thickness)
        
        return annotated
    
    def create_comparison_video(self, video1_path, video2_path, output_path,
                               status1='Normal', status2='Normal',
                               conf1=0.0, conf2=0.0):
        """
        Create side-by-side comparison video with annotations
        
        Args:
            video1_path: Path to first video
            video2_path: Path to second video
            output_path: Path to save comparison video
            status1: Status for video 1
            status2: Status for video 2
            conf1: Confidence for video 1
            conf2: Confidence for video 2
            
        Returns:
            success: Boolean
        """
        cap1 = cv2.VideoCapture(video1_path)
        cap2 = cv2.VideoCapture(video2_path)
        
        if not cap1.isOpened() or not cap2.isOpened():
            print("Error: Could not open videos")
            return False
        
        # Get properties
        fps = int(cap1.get(cv2.CAP_PROP_FPS))
        width = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create writer for side-by-side video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width * 2, height))
        
        print("Creating comparison video...")
        
        frame_count = 0
        while True:
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()
            
            if not ret1 or not ret2:
                break
            
            # Annotate both frames
            annotated1 = self.annotate_frame(frame1, status1, conf1)
            annotated2 = self.annotate_frame(frame2, status2, conf2)
            
            # Combine side by side
            combined = np.hstack([annotated1, annotated2])
            
            # Add labels at top
            cv2.putText(combined, "Video 1", (20, 40),
                       self.font, 1.0, (255, 255, 255), 2)
            cv2.putText(combined, "Video 2", (width + 20, 40),
                       self.font, 1.0, (255, 255, 255), 2)
            
            out.write(combined)
            frame_count += 1
            
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames...")
        
        cap1.release()
        cap2.release()
        out.release()
        
        print(f"SUCCESS: Comparison video saved to: {output_path}")
        return True


if __name__ == "__main__":
    print("Gait Video Annotator Module")
    print("Draws bounding boxes with color-coded status labels")

