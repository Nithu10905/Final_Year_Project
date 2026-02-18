"""
Pose Estimation using YOLOv8-Pose
Alternative to MediaPipe for better detection in challenging videos
"""

import cv2
import numpy as np
from ultralytics import YOLO
import os

class YOLOPoseEstimator:
    """
    Pose estimation using YOLOv8-Pose model
    More robust than MediaPipe for various video conditions
    """
    
    def __init__(self, model_name='yolov8n-pose.pt', confidence=0.3):
        """
        Initialize YOLOv8 pose estimator
        
        Args:
            model_name: YOLOv8 model variant (yolov8n-pose, yolov8s-pose, yolov8m-pose)
            confidence: Minimum confidence threshold (0-1)
        """
        print(f"Loading YOLOv8 pose model: {model_name}")
        self.model = YOLO(model_name)
        self.confidence = confidence
        
        # YOLO pose keypoint indices (17 keypoints in COCO format)
        self.keypoint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
        
        # Map to our gait analysis joints
        self.joint_mapping = {
            'left_ankle': 15,
            'right_ankle': 16,
            'left_knee': 13,
            'right_knee': 14,
            'left_hip': 11,
            'right_hip': 12,
            'left_shoulder': 5,
            'right_shoulder': 6,
            'left_elbow': 7,
            'right_elbow': 8,
            'left_wrist': 9,
            'right_wrist': 10,
            'nose': 0
        }
        
        print(f"SUCCESS: YOLOv8 pose model loaded successfully")
    
    def process_frames(self, frames):
        """
        Process frames and detect poses using YOLOv8
        
        Args:
            frames: List of frames (numpy arrays)
            
        Returns:
            pose_frames: Frames with skeleton overlay
            joint_data: List of dictionaries with joint coordinates
        """
        pose_frames = []
        joint_data = []
        
        total_frames = len(frames)
        detected_count = 0
        
        print(f"Processing {total_frames} frames with YOLOv8...")
        
        for i, frame in enumerate(frames):
            if (i + 1) % 50 == 0:
                print(f"Processed {i + 1}/{total_frames} frames")
            
            # Run YOLOv8 pose detection
            results = self.model(frame, conf=self.confidence, verbose=False)
            
            # Draw skeleton on frame
            annotated_frame = frame.copy()
            frame_joints = {'frame': i}
            
            if len(results) > 0 and results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
                # Get keypoints for first detected person
                keypoints = results[0].keypoints.xy[0].cpu().numpy()  # Shape: (17, 2)
                confidences = results[0].keypoints.conf[0].cpu().numpy()  # Shape: (17,)
                
                # Check if person detected with good confidence
                if np.mean(confidences) > self.confidence:
                    detected_count += 1
                    
                    # Extract joint coordinates with separate x, y columns
                    for joint_name, idx in self.joint_mapping.items():
                        if idx < len(keypoints) and confidences[idx] > self.confidence:
                            x, y = keypoints[idx]
                            # Store as separate x and y columns for gait parameter computation
                            frame_joints[f'{joint_name}_x'] = float(x)
                            frame_joints[f'{joint_name}_y'] = float(y)
                            frame_joints[f'{joint_name}_conf'] = float(confidences[idx])
                        else:
                            # Use None for missing joints
                            frame_joints[f'{joint_name}_x'] = None
                            frame_joints[f'{joint_name}_y'] = None
                            frame_joints[f'{joint_name}_conf'] = 0.0
                    
                    # Draw skeleton
                    annotated_frame = self._draw_skeleton(annotated_frame, keypoints, confidences)
            
            pose_frames.append(annotated_frame)
            joint_data.append(frame_joints)
        
        detection_rate = (detected_count / total_frames) * 100
        print(f"YOLOv8 pose detection complete. Detected poses in {detected_count} frames ({detection_rate:.1f}%)")
        
        return pose_frames, joint_data
    
    def _draw_skeleton(self, frame, keypoints, confidences):
        """
        Draw skeleton on frame
        
        Args:
            frame: Input frame
            keypoints: Array of keypoint coordinates (17, 2)
            confidences: Array of confidence scores (17,)
            
        Returns:
            frame: Frame with skeleton drawn
        """
        # Define skeleton connections (COCO format)
        skeleton = [
            (0, 1), (0, 2),  # nose to eyes
            (1, 3), (2, 4),  # eyes to ears
            (0, 5), (0, 6),  # nose to shoulders
            (5, 7), (7, 9),  # left arm
            (6, 8), (8, 10), # right arm
            (5, 11), (6, 12), # shoulders to hips
            (11, 12),        # hips
            (11, 13), (13, 15), # left leg
            (12, 14), (14, 16)  # right leg
        ]
        
        # Draw connections
        for start_idx, end_idx in skeleton:
            if (confidences[start_idx] > self.confidence and 
                confidences[end_idx] > self.confidence):
                start_point = tuple(keypoints[start_idx].astype(int))
                end_point = tuple(keypoints[end_idx].astype(int))
                cv2.line(frame, start_point, end_point, (0, 255, 0), 2)
        
        # Draw keypoints
        for i, (x, y) in enumerate(keypoints):
            if confidences[i] > self.confidence:
                cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)
        
        return frame
    
    def save_video(self, frames, fps, output_path='outputs/pose_videos/pose_output_yolo.mp4'):
        """
        Save pose frames as video
        
        Args:
            frames: List of frames with pose overlay
            fps: Frames per second
            output_path: Output video path
        """
        if not frames:
            print("No frames to save")
            return
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame in frames:
            out.write(frame)
        
        out.release()
        print(f"Saved pose video to: {output_path}")
    
    def save_sample_frames(self, frames, output_dir='outputs/pose_videos', num_samples=6):
        """
        Save sample pose frames as images
        
        Args:
            frames: List of frames
            output_dir: Output directory
            num_samples: Number of sample frames to save
        """
        os.makedirs(output_dir, exist_ok=True)
        
        if not frames:
            return
        
        step = max(1, len(frames) // num_samples)
        for i in range(0, min(num_samples * step, len(frames)), step):
            output_path = os.path.join(output_dir, f'pose_frame_yolo_{i:03d}.jpg')
            cv2.imwrite(output_path, frames[i])
        
        print(f"Saved {num_samples} pose frames to {output_dir}")


def compare_pose_estimators(frames):
    """
    Compare MediaPipe and YOLOv8 pose estimation
    
    Args:
        frames: List of frames to process
        
    Returns:
        comparison: Dictionary with results from both methods
    """
    print("\n" + "="*60)
    print("COMPARING POSE ESTIMATION METHODS")
    print("="*60)
    
    comparison = {}
    
    # Try MediaPipe
    try:
        from pose_estimation import PoseEstimator
        print("\n1. Testing MediaPipe...")
        mp_estimator = PoseEstimator()
        mp_frames, mp_joints = mp_estimator.process_frames(frames)
        mp_detected = sum(1 for j in mp_joints if any(v is not None for k, v in j.items() if k != 'frame'))
        comparison['mediapipe'] = {
            'detected': mp_detected,
            'rate': (mp_detected / len(frames)) * 100,
            'frames': mp_frames,
            'joints': mp_joints
        }
        print(f"MediaPipe: {mp_detected}/{len(frames)} frames ({comparison['mediapipe']['rate']:.1f}%)")
    except Exception as e:
        print(f"MediaPipe failed: {e}")
        comparison['mediapipe'] = None
    
    # Try YOLOv8
    try:
        print("\n2. Testing YOLOv8...")
        yolo_estimator = YOLOPoseEstimator()
        yolo_frames, yolo_joints = yolo_estimator.process_frames(frames)
        yolo_detected = sum(1 for j in yolo_joints if any(v is not None for k, v in j.items() if k != 'frame'))
        comparison['yolov8'] = {
            'detected': yolo_detected,
            'rate': (yolo_detected / len(frames)) * 100,
            'frames': yolo_frames,
            'joints': yolo_joints
        }
        print(f"YOLOv8: {yolo_detected}/{len(frames)} frames ({comparison['yolov8']['rate']:.1f}%)")
    except Exception as e:
        print(f"YOLOv8 failed: {e}")
        comparison['yolov8'] = None
    
    # Determine winner
    print("\n" + "="*60)
    if comparison['mediapipe'] and comparison['yolov8']:
        if comparison['yolov8']['rate'] > comparison['mediapipe']['rate']:
            print("SUCCESS: YOLOv8 performed better!")
            comparison['winner'] = 'yolov8'
        else:
            print("SUCCESS: MediaPipe performed better!")
            comparison['winner'] = 'mediapipe'
    elif comparison['yolov8']:
        print("SUCCESS: Only YOLOv8 succeeded")
        comparison['winner'] = 'yolov8'
    elif comparison['mediapipe']:
        print("SUCCESS: Only MediaPipe succeeded")
        comparison['winner'] = 'mediapipe'
    else:
        print("✗ Both methods failed")
        comparison['winner'] = None
    
    print("="*60 + "\n")
    
    return comparison


if __name__ == "__main__":
    # Test YOLOv8 pose estimation
    from frame_extraction import FrameExtractor
    
    print("Testing YOLOv8 Pose Estimation")
    print("="*60)
    
    # Extract frames from test video
    extractor = FrameExtractor()
    video_path = "data/sample_videos/video_01.mp4"
    
    if os.path.exists(video_path):
        frames, fps = extractor.extract_frames(video_path)
        
        # Run YOLOv8 pose estimation
        estimator = YOLOPoseEstimator()
        pose_frames, joint_data = estimator.process_frames(frames)
        
        # Save results
        estimator.save_video(pose_frames, fps)
        estimator.save_sample_frames(pose_frames)
        
        print("\nSUCCESS: YOLOv8 pose estimation test complete!")
    else:
        print(f"Video not found: {video_path}")

