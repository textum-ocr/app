#!/usr/bin/env python3
"""
unified HTR debugging script
tests yolo segmentation + trocr pipeline on a single image with detailed logging
"""

import os
import sys
import logging
import cv2
import numpy as np
from pathlib import Path

# add the project root to the path so app imports work
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)

from app.modules.trocr import run_trocr_single_image
from app.modules.yolo_segmentation import segment_lines_from_path_yolo
from app.modules.preprocessing import enhance_weak_strokes_for_yolo

# setup detailed logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("HTRDebug")

def visualize_detections(image_path: str, lines: list, output_path: str):
    """visualize detected regions and lines on the image"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"could not load image for visualization: {image_path}")
            return
        
        # define colors for different regions (BGR format)
        region_colors = [
            (0, 255, 0),    # green for region 0
            (255, 0, 0),    # blue for region 1
            (0, 165, 255),  # orange for region 2
            (255, 0, 255),  # magenta for region 3
            (255, 255, 0),  # cyan for region 4
        ]
        
        # draw bounding boxes for each line
        for i, line in enumerate(lines):
            bbox = line.get('bbox')
            if bbox is None:
                continue
            
            # bbox format is now consistently (x1, y1, x2, y2)
            if len(bbox) == 4:
                x1, y1, x2, y2 = bbox
            else:
                logger.warning(f"unexpected bbox format for line {i}: {bbox}")
                continue
            
            # color by region
            region_id = line.get('region_id', 0)
            color = region_colors[region_id % len(region_colors)]
            
            # draw rectangle
            thickness = 2
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
            
            # add line number label with region info
            label = f"R{region_id}L{i+1}"
            label_pos = (int(x1), int(y1) - 5)
            cv2.putText(image, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # save visualization
        cv2.imwrite(output_path, image)
        logger.info(f"saved visualization to: {output_path}")
        
    except Exception as e:
        logger.error(f"failed to create visualization: {e}")

def visualize_detections_on_array(image: np.ndarray, lines: list, output_path: str):
    """visualize detections on a given image array"""
    try:
        if image is None:
            logger.error("no image provided for visualization")
            return
        # copy to avoid modifying original
        vis_image = image.copy()
        # colors bgr
        region_colors = [
            (0, 255, 0),
            (255, 0, 0),
            (0, 165, 255),
            (255, 0, 255),
            (255, 255, 0),
        ]
        for i, line in enumerate(lines):
            bbox = line.get('bbox')
            if bbox is None or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = bbox
            region_id = line.get('region_id', 0)
            color = region_colors[region_id % len(region_colors)]
            cv2.rectangle(vis_image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label = f"R{region_id}L{i+1}"
            cv2.putText(vis_image, label, (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.imwrite(output_path, vis_image)
        logger.info(f"saved visualization to: {output_path}")
    except Exception as e:
        logger.error(f"failed to create array visualization: {e}")

def save_line_images(lines: list, output_dir: str):
    """save individual line images to disk for debugging"""
    try:
        lines_dir = os.path.join(output_dir, "lines")
        os.makedirs(lines_dir, exist_ok=True)
        
        for i, line in enumerate(lines):
            line_image = line.get('line_image')
            if line_image is not None:
                if isinstance(line_image, np.ndarray):
                    # convert numpy array to PIL Image and save
                    from PIL import Image as PIL_Image
                    if len(line_image.shape) == 3:
                        pil_image = PIL_Image.fromarray(line_image)
                    else:
                        pil_image = PIL_Image.fromarray(line_image, mode='L').convert('RGB')
                    
                    line_path = os.path.join(lines_dir, f"line_{i+1:03d}.jpg")
                    pil_image.save(line_path)
                    logger.info(f"saved line {i+1} image: {line_path}")
                else:
                    logger.warning(f"line {i+1} image is not a numpy array: {type(line_image)}")
            else:
                logger.warning(f"line {i+1} has no line_image data")
                
    except Exception as e:
        logger.error(f"failed to save line images: {e}")

def save_enhanced_line_images(lines: list, output_dir: str):
    """save stroke-enhanced line images to disk for debugging (if present)"""
    try:
        lines_dir = os.path.join(output_dir, "lines_stroke_enhanced")
        os.makedirs(lines_dir, exist_ok=True)

        for i, line in enumerate(lines):
            enhanced_img = line.get('enhanced_line_image')
            if enhanced_img is not None:
                if isinstance(enhanced_img, np.ndarray):
                    from PIL import Image as PIL_Image
                    if len(enhanced_img.shape) == 3:
                        pil_image = PIL_Image.fromarray(enhanced_img)
                    else:
                        pil_image = PIL_Image.fromarray(enhanced_img, mode='L').convert('RGB')

                    line_path = os.path.join(lines_dir, f"line_{i+1:03d}.jpg")
                    pil_image.save(line_path)
                    logger.info(f"saved enhanced line {i+1} image: {line_path}")
                else:
                    logger.warning(f"enhanced line {i+1} image is not a numpy array: {type(enhanced_img)}")
            else:
                logger.debug(f"line {i+1} has no enhanced image data")

    except Exception as e:
        logger.error(f"failed to save enhanced line images: {e}")

def save_region_images(lines: list, image_path: str, output_dir: str):
    """save individual region images to disk for debugging"""
    try:
        regions_dir = os.path.join(output_dir, "regions")
        os.makedirs(regions_dir, exist_ok=True)
        
        # load the original image
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"could not load image for region extraction: {image_path}")
            return
        
        # group lines by region
        regions = {}
        for line in lines:
            region_id = line.get('region_id', 0)
            if region_id not in regions:
                regions[region_id] = []
            regions[region_id].append(line)
        
        # extract and save each region
        for region_id, region_lines in regions.items():
            if not region_lines:
                continue
                
            # find bounding box that encompasses all lines in this region
            min_x = min(line.get('bbox', [0, 0, 0, 0])[0] for line in region_lines)
            min_y = min(line.get('bbox', [0, 0, 0, 0])[1] for line in region_lines)
            max_x = max(line.get('bbox', [0, 0, 0, 0])[2] for line in region_lines)
            max_y = max(line.get('bbox', [0, 0, 0, 0])[3] for line in region_lines)
            
            # add some padding
            padding = 10
            min_x = max(0, min_x - padding)
            min_y = max(0, min_y - padding)
            max_x = min(image.shape[1], max_x + padding)
            max_y = min(image.shape[0], max_y + padding)
            
            # extract region
            region_image = image[min_y:max_y, min_x:max_x]
            
            # save region image
            region_path = os.path.join(regions_dir, f"region_{region_id:03d}.jpg")
            cv2.imwrite(region_path, region_image)
            logger.info(f"saved region {region_id} image: {region_path} (lines: {len(region_lines)})")
            
    except Exception as e:
        logger.error(f"failed to save region images: {e}")

def debug_segmentation(image_path: str, output_dir: str, region_conf: float = 0.3, line_conf: float = 0.3, apply_stroke_enhancement: bool = True, save_stroke_enhanced_lines: bool = False, save_stroke_enhanced_full: bool = False):
    """debug yolo segmentation step by step"""
    logger.info("=" * 80)
    logger.info("STEP 1: YOLO SEGMENTATION")
    logger.info("=" * 80)
    
    logger.info(f"image: {image_path}")
    logger.info(f"region confidence threshold: {region_conf}")
    logger.info(f"line confidence threshold: {line_conf}")
    logger.info(f"apply stroke enhancement before yolo: {apply_stroke_enhancement}")
    logger.info(f"save stroke enhanced lines: {save_stroke_enhanced_lines}")
    logger.info(f"save stroke enhanced full image: {save_stroke_enhanced_full}")
    
    # check if image exists
    if not os.path.exists(image_path):
        logger.error(f"image file not found: {image_path}")
        return None
    
    # load image to check dimensions
    image = cv2.imread(image_path)
    if image is None:
        logger.error(f"could not load image: {image_path}")
        return None
    
    logger.info(f"image loaded: shape={image.shape}, dtype={image.dtype}")
    
    # segment lines
    logger.info("running yolo segmentation...")
    lines = segment_lines_from_path_yolo(
        image_path,
        region_confidence=region_conf,
        line_confidence=line_conf,
        apply_stroke_enhancement=apply_stroke_enhancement,
        include_enhanced_crops=save_stroke_enhanced_lines and apply_stroke_enhancement
    )
    
    logger.info(f"segmentation complete: detected {len(lines)} lines")
    
    if lines:
        # analyze regions
        region_ids = set(line.get('region_id', 0) for line in lines)
        num_regions = len(region_ids)
        logger.info(f"\ndetected {num_regions} region(s)")
        
        # group lines by region
        lines_by_region = {}
        for line in lines:
            region_id = line.get('region_id', 0)
            if region_id not in lines_by_region:
                lines_by_region[region_id] = []
            lines_by_region[region_id].append(line)
        
        # print region summary
        for region_id in sorted(lines_by_region.keys()):
            region_lines = lines_by_region[region_id]
            logger.info(f"\nregion {region_id}: {len(region_lines)} lines")
            
            # print first and last line of each region for overview
            if region_lines:
                first_line = region_lines[0]
                last_line = region_lines[-1]
                logger.info(f"  first line bbox: {first_line.get('bbox')}")
                logger.info(f"  last line bbox: {last_line.get('bbox')}")
        
        # print detailed info for each line
        logger.info("\ndetailed line information:")
        for i, line in enumerate(lines):
            logger.info(f"  line {i+1}:")
            logger.info(f"    bbox: {line.get('bbox')}")
            logger.info(f"    confidence: {line.get('confidence', 'N/A'):.3f}")
            logger.info(f"    region_id: {line.get('region_id', 'N/A')}")
            logger.info(f"    y_start: {line.get('y_start', 'N/A')}")
            logger.info(f"    y_end: {line.get('y_end', 'N/A')}")
            
            if 'line_image' in line:
                line_img = line['line_image']
                if isinstance(line_img, np.ndarray):
                    logger.info(f"    line_image shape: {line_img.shape}")
        
        # save individual line images
        save_line_images(lines, output_dir)
        
        # save individual region images
        save_region_images(lines, image_path, output_dir)
        
        # create visualization with regions highlighted (original image)
        vis_path = os.path.join(output_dir, "segmentation_visualization.jpg")
        visualize_detections(image_path, lines, vis_path)

        # optionally save stroke-enhanced line crops
        if save_stroke_enhanced_lines and apply_stroke_enhancement:
            save_enhanced_line_images(lines, output_dir)

        # optionally save full stroke-enhanced image and its visualization
        if save_stroke_enhanced_full and apply_stroke_enhancement:
            try:
                from PIL import Image as PIL_Image
                pil_img = PIL_Image.open(image_path).convert("RGB")
                original_rgb = np.array(pil_img)
                enhanced_rgb = enhance_weak_strokes_for_yolo(original_rgb)
                enhanced_save_path = os.path.join(output_dir, "stroke_enhanced_full.jpg")
                # convert rgb->bgr for cv2.imwrite
                cv2.imwrite(enhanced_save_path, cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR))
                logger.info(f"saved stroke enhanced full image: {enhanced_save_path}")
                # viz on enhanced
                enhanced_vis_path = os.path.join(output_dir, "segmentation_visualization_stroke_enhanced.jpg")
                # draw on bgr to keep colors consistent
                enhanced_bgr = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR)
                visualize_detections_on_array(enhanced_bgr, lines, enhanced_vis_path)
            except Exception as e:
                logger.error(f"failed to save stroke enhanced full image or viz: {e}")
    else:
        logger.warning("no lines detected!")
    
    return lines


def debug_full_pipeline(image_path: str, output_dir: str, region_conf: float = 0.3, line_conf: float = 0.3, language: str = "English", enhance_contrast: str = "auto", save_line_images: bool = False, apply_stroke_enhancement: bool = True, save_stroke_enhanced_lines: bool = False, save_stroke_enhanced_full: bool = False):
    """run full HTR pipeline with debugging"""
    logger.info("\n" + "=" * 80)
    logger.info("FULL HTR PIPELINE DEBUG")
    logger.info("=" * 80)
    logger.info(f"image: {image_path}")
    logger.info(f"output directory: {output_dir}")
    logger.info(f"language: {language}")
    logger.info(f"contrast enhancement: {enhance_contrast}")
    logger.info(f"save line images: {save_line_images}")
    logger.info(f"apply stroke enhancement before yolo: {apply_stroke_enhancement}")
    logger.info(f"save stroke enhanced lines: {save_stroke_enhanced_lines}")
    logger.info(f"save stroke enhanced full image: {save_stroke_enhanced_full}")
    
    # clear and create output directory
    import shutil
    if os.path.exists(output_dir):
        logger.info(f"clearing existing output directory: {output_dir}")
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # use the main HTR pipeline that includes contrast enhancement for the entire page
    logger.info("running full HTR pipeline with contrast enhancement...")
    results = run_trocr_single_image(
        image_path=image_path,
        output_dir=output_dir,
        page_num=1,
        language=language,
        double_pages=False,
        selected_rotation=0,
        enhance_contrast=enhance_contrast,
        save_line_images=save_line_images
    )
    
    # extract results for debugging output
    if results and len(results) > 0:
        result = results[0]  # get first (and only) page result
        text_lines = result.get('text', [])
        
        # final summary
        logger.info("\n" + "=" * 80)
        logger.info("FINAL SUMMARY")
        logger.info("=" * 80)
        logger.info(f"text lines recognized: {len(text_lines)}")
        
        # print full text
        if text_lines:
            logger.info("\nfull recognized text:")
            logger.info("-" * 40)
            for line in text_lines:
                print(line)
            logger.info("-" * 40)
        
        # also run separate segmentation for debugging visualization
        logger.info("\n" + "=" * 80)
        logger.info("SEGMENTATION DEBUG (for visualization)")
        logger.info("=" * 80)
        lines = debug_segmentation(image_path, output_dir, region_conf, line_conf, apply_stroke_enhancement, save_stroke_enhanced_lines, save_stroke_enhanced_full)
        
        return result
    else:
        logger.error("HTR pipeline failed")
        return None

def main():
    """main debugging entry point"""
    # configuration
    #image_path = "/home/nils/TEST_HTR/0005_CLICFOTO p 13.jpg"
    image_path = "/home/nils/BA_APP/easyATR/resources/TEST_HTR/0007_Seite 6_FIRST.jpg"
    #image_path = "/home/nils/BA_APP/easyATR/resources/TEST_HTR/SNG_116_09.TIF.jpg"
    output_dir = "htr_debug_output"
    region_confidence = 0.5
    line_confidence = 0.15  # lowered to catch more weak/faint lines
    language = "Unset"
    enhance_contrast = "auto"  # "auto", "clahe", "autocontrast", or "none"
    save_line_images = True  # set to True to save processed line images before OCR
    apply_stroke_enhancement = True  # set False to run without stroke enhancement before yolo
    save_stroke_enhanced_lines = True  # save stroke-enhanced line crops to lines_stroke_enhanced
    save_stroke_enhanced_full = True  # save full stroke-enhanced image and its viz
    
    logger.info("starting HTR pipeline debugging...")
    
    # check if image exists
    if not os.path.exists(image_path):
        logger.error(f"test image not found: {image_path}")
        logger.info("available images in TEST_HTR directory:")
        test_dir = Path("resources/TEST_HTR")
        if test_dir.exists():
            for img in sorted(test_dir.glob("*.jpg")):
                logger.info(f"  - {img.name}")
        return
    
    # run full pipeline
    result = debug_full_pipeline(
        image_path,
        output_dir,
        region_conf=region_confidence,
        line_conf=line_confidence,
        language=language,
        enhance_contrast=enhance_contrast,
        save_line_images=save_line_images,
        apply_stroke_enhancement=apply_stroke_enhancement,
        save_stroke_enhanced_lines=save_stroke_enhanced_lines,
        save_stroke_enhanced_full=save_stroke_enhanced_full
    )
    
    if result:
        logger.info("\ndebugging completed successfully!")
    else:
        logger.error("\ndebugging failed!")

if __name__ == "__main__":
    main()

