#!/usr/bin/env python3
"""
test stroke enhancement for yolo detection
creates side-by-side comparison of original vs enhanced image
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

# add the project root to the path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)

from app.modules.preprocessing import enhance_weak_strokes_for_yolo

def test_enhancement(image_path: str, output_dir: str = "htr_debug_output"):
    """test stroke enhancement and save comparison images"""
    
    output_dir = Path(project_root) / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"loading image: {image_path}")
    
    # load original image as rgb
    image = cv2.imread(image_path)
    if image is None:
        print(f"error: could not load image {image_path}")
        return
    
    # convert bgr to rgb
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    print("applying stroke enhancement...")
    
    # apply enhancement
    enhanced = enhance_weak_strokes_for_yolo(image_rgb)
    
    # convert back to bgr for saving
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)
    
    # save comparison images
    original_path = output_dir / "original.jpg"
    enhanced_path = output_dir / "enhanced_for_yolo.jpg"
    
    cv2.imwrite(str(original_path), image_bgr)
    cv2.imwrite(str(enhanced_path), enhanced_bgr)
    
    print(f"saved original: {original_path}")
    print(f"saved enhanced: {enhanced_path}")
    
    # create side-by-side comparison
    h, w = image_bgr.shape[:2]
    
    # resize if too large for display
    max_width = 2000
    if w > max_width:
        scale = max_width / w
        new_w = int(w * scale)
        new_h = int(h * scale)
        image_bgr = cv2.resize(image_bgr, (new_w, new_h))
        enhanced_bgr = cv2.resize(enhanced_bgr, (new_w, new_h))
    
    # create side-by-side comparison
    comparison = np.hstack([image_bgr, enhanced_bgr])
    
    # add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(comparison, "ORIGINAL", (50, 50), font, 2, (0, 0, 255), 3)
    cv2.putText(comparison, "ENHANCED", (image_bgr.shape[1] + 50, 50), font, 2, (0, 255, 0), 3)
    
    comparison_path = output_dir / "comparison.jpg"
    cv2.imwrite(str(comparison_path), comparison)
    
    print(f"saved comparison: {comparison_path}")
    print("\nenhancement complete!")
    print("the enhanced image should have:")
    print("  - stronger, more visible strokes")
    print("  - reduced paper texture noise")
    print("  - better contrast for yolo detection")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python test_stroke_enhancement.py <image_path>")
        print("\nexample:")
        print("  python scripts/test_stroke_enhancement.py htr_debug_output/PAGE1.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    test_enhancement(image_path)
