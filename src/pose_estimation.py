"""
Pose Estimation Module
Uses MediaPipe to detect skeletal joints and track body landmarks
"""

import cv2
import numpy as np
import mediapipe as mp
import os


class PoseEstimator:
    """Estimate human pose using MediaPipe"""
    
    def __init__(self, output_dir="outputs/pose_videos"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    
    def process_frames(self, frames):
        """
        Process frames and extract pose landmarks
        
        Args:
            frames: List of video frames
            
        Returns:
            pose_frames: Frames with skeleton overlay
            joint_data: List of dictionaries containing joint coordinates
        """
        pose_frames = []
        joint_data = []
        
        print(f"Processing {len(frames)} frames for pose estimation...")
        
        for idx, frame in enumerate(frames):
            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process the frame
            result = self.pose.process(img_rgb)
            
            # Draw skeleton if landmarks detected
            if result.pose_landmarks:
                # Draw landmarks on frame
                self.mp_drawing.draw_landmarks(
                    frame,
                    result.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                )
                
                # Extract key joint coordinates
                lm = result.pose_landmarks.landmark
                
                joint_dict = {
                    'frame': idx,
                    'left_ankle_x': lm[self.mp_pose.PoseLandmark.LEFT_ANKLE].x,
                    'left_ankle_y': lm[self.mp_pose.PoseLandmark.LEFT_ANKLE].y,
                    'left_ankle_z': lm[self.mp_pose.PoseLandmark.LEFT_ANKLE].z,
                    'right_ankle_x': lm[self.mp_pose.PoseLandmark.RIGHT_ANKLE].x,
                    'right_ankle_y': lm[self.mp_pose.PoseLandmark.RIGHT_ANKLE].y,
                    'right_ankle_z': lm[self.mp_pose.PoseLandmark.RIGHT_ANKLE].z,
                    'left_knee_x': lm[self.mp_pose.PoseLandmark.LEFT_KNEE].x,
                    'left_knee_y': lm[self.mp_pose.PoseLandmark.LEFT_KNEE].y,
                    'right_knee_x': lm[self.mp_pose.PoseLandmark.RIGHT_KNEE].x,
                    'right_knee_y': lm[self.mp_pose.PoseLandmark.RIGHT_KNEE].y,
                    'left_hip_x': lm[self.mp_pose.PoseLandmark.LEFT_HIP].x,
                    'left_hip_y': lm[self.mp_pose.PoseLandmark.LEFT_HIP].y,
                    'right_hip_x': lm[self.mp_pose.PoseLandmark.RIGHT_HIP].x,
                    'right_hip_y': lm[self.mp_pose.PoseLandmark.RIGHT_HIP].y,
                }
                
                joint_data.append(joint_dict)
            
            pose_frames.append(frame)
            
            if (idx + 1) % 50 == 0:
                print(f"Processed {idx + 1}/{len(frames)} frames")
        
        print(f"Pose estimation complete. Detected poses in {len(joint_data)} frames")
        return pose_frames, joint_data
    
    def save_video(self, frames, fps, output_name="pose_output.mp4"):
        """Save frames as video"""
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
        print(f"Saved pose video to: {output_path}")
    
    def save_sample_frames(self, frames, num_samples=6):
        """Save sample frames with pose overlay"""
        step = max(1, len(frames) // num_samples)
        
        for i, idx in enumerate(range(0, len(frames), step)[:num_samples]):
            frame_path = os.path.join(self.output_dir, f"pose_frame_{i:03d}.jpg")
            cv2.imwrite(frame_path, frames[idx])
        
        print(f"Saved {num_samples} pose frames to {self.output_dir}")
    
    def __del__(self):
        """Cleanup"""
        if hasattr(self, 'pose'):
            self.pose.close()


if __name__ == "__main__":
    # Test the module
    print("Pose Estimation Module")
    print("Use this module to detect skeletal joints in gait videos")

