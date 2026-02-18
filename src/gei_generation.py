"""
Gait Energy Image (GEI) Generation Module
Creates GEI by averaging silhouettes over a gait cycle
"""

import cv2
import numpy as np
import os


class GEIGenerator:
    """Generate Gait Energy Images from silhouettes"""
    
    def __init__(self, output_dir="outputs/gei_images"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def generate_gei(self, silhouette_frames, normalize=True):
        """
        Generate GEI by averaging silhouettes
        
        Args:
            silhouette_frames: List of binary silhouette frames (BGR or grayscale)
            normalize: Whether to normalize the GEI to 0-255 range
            
        Returns:
            gei: Gait Energy Image (grayscale)
        """
        if len(silhouette_frames) == 0:
            raise ValueError("No silhouette frames provided")
        
        print(f"Generating GEI from {len(silhouette_frames)} frames...")
        
        # Convert to grayscale if needed
        gray_frames = []
        for frame in silhouette_frames:
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            gray_frames.append(gray)
        
        # Stack frames and compute mean
        silhouette_stack = np.stack(gray_frames, axis=0)
        gei = np.mean(silhouette_stack, axis=0)
        
        # Normalize to 0-255 range
        if normalize:
            gei = ((gei - gei.min()) / (gei.max() - gei.min() + 1e-8) * 255)
        
        gei = gei.astype(np.uint8)
        
        print(f"GEI generated with shape: {gei.shape}")
        return gei
    
    def generate_gei_from_cycle(self, silhouette_frames, cycle_start, cycle_end):
        """
        Generate GEI from a specific gait cycle
        
        Args:
            silhouette_frames: List of silhouette frames
            cycle_start: Start frame index of gait cycle
            cycle_end: End frame index of gait cycle
            
        Returns:
            gei: Gait Energy Image for the cycle
        """
        cycle_frames = silhouette_frames[cycle_start:cycle_end]
        return self.generate_gei(cycle_frames)
    
    def generate_multi_gei(self, silhouette_frames, num_cycles=3):
        """
        Generate multiple GEIs from different parts of the video
        
        Args:
            silhouette_frames: List of silhouette frames
            num_cycles: Number of GEIs to generate
            
        Returns:
            geis: List of GEI images
        """
        geis = []
        frames_per_cycle = len(silhouette_frames) // num_cycles
        
        for i in range(num_cycles):
            start = i * frames_per_cycle
            end = start + frames_per_cycle
            
            if end > len(silhouette_frames):
                end = len(silhouette_frames)
            
            cycle_frames = silhouette_frames[start:end]
            gei = self.generate_gei(cycle_frames)
            geis.append(gei)
            
            print(f"Generated GEI {i+1}/{num_cycles}")
        
        return geis
    
    def save_gei(self, gei, filename="gait_energy_image.jpg"):
        """Save GEI to disk"""
        output_path = os.path.join(self.output_dir, filename)
        cv2.imwrite(output_path, gei)
        print(f"Saved GEI to: {output_path}")
        return output_path
    
    def save_multi_gei(self, geis, prefix="gei"):
        """Save multiple GEIs"""
        paths = []
        for i, gei in enumerate(geis):
            filename = f"{prefix}_{i+1:02d}.jpg"
            path = self.save_gei(gei, filename)
            paths.append(path)
        return paths
    
    def visualize_gei(self, gei, title="Gait Energy Image"):
        """
        Create a visualization of the GEI
        Returns the image with colormap applied
        """
        # Apply colormap for better visualization
        gei_colored = cv2.applyColorMap(gei, cv2.COLORMAP_JET)
        return gei_colored
    
    def compare_geis(self, gei1, gei2):
        """
        Compare two GEIs and compute similarity
        
        Returns:
            similarity: Normalized correlation coefficient (0-1)
        """
        # Flatten GEIs
        gei1_flat = gei1.flatten().astype(np.float32)
        gei2_flat = gei2.flatten().astype(np.float32)
        
        # Compute correlation
        correlation = np.corrcoef(gei1_flat, gei2_flat)[0, 1]
        
        # Normalize to 0-1 range
        similarity = (correlation + 1) / 2
        
        return similarity
    
    def extract_gei_features(self, gei):
        """
        Extract feature vector from GEI for classification
        
        Returns:
            features: Flattened and normalized feature vector
        """
        # Resize to standard size
        gei_resized = cv2.resize(gei, (64, 128))
        
        # Flatten and normalize
        features = gei_resized.flatten().astype(np.float32)
        features = (features - features.mean()) / (features.std() + 1e-8)
        
        return features


if __name__ == "__main__":
    # Test the module
    print("GEI Generation Module")
    print("Use this module to generate Gait Energy Images from silhouettes")

