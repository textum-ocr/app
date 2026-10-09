import cv2
import numpy as np
import os
import shutil
from pathlib import Path
from typing import Tuple, List
from PIL import Image as PIL_Image
from fitz import open as fitz_open # pymupdf
from fitz import csRGB as fitz_csRGB
from fitz import Matrix as fitz_Matrix
import math
import logging

logger = logging.getLogger("Preprocessing")

def crop_black_borders(img: np.ndarray, threshold: int = 50) -> np.ndarray:
    """crop black borders from scanned images.
    
    Args:
        img: input image (grayscale or RGB)
        threshold: pixel value threshold to consider as "black"
        
    Returns:
        cropped image with black borders removed
    """
    # convert to grayscale if needed for border detection
    if len(img.shape) == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif len(img.shape) == 2:
        gray = img.copy()
    else:
        # unexpected format, try to handle it
        logger.warning(f"unexpected image shape in crop_black_borders: {img.shape}")
        if len(img.shape) == 3:
            # take first channel if multi-channel but not RGB
            gray = img[:, :, 0]
        else:
            gray = img.copy()
    
    # find non-black pixels
    non_black = gray > threshold
    
    # find bounding box of non-black content
    coords = np.column_stack(np.where(non_black))
    
    if len(coords) == 0:
        # if entire image is black, return original
        return img
    
    # get bounding rectangle
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    
    # add small padding to avoid cutting content
    padding = 10
    y_min = max(0, y_min - padding)
    x_min = max(0, x_min - padding)
    y_max = min(img.shape[0], y_max + padding)
    x_max = min(img.shape[1], x_max + padding)
    
    # crop the image
    if len(img.shape) == 3:
        cropped = img[y_min:y_max, x_min:x_max, :]
    else:
        cropped = img[y_min:y_max, x_min:x_max]
    
    logger.debug(f"cropped black borders: {img.shape} -> {cropped.shape}")
    return cropped

def correct_orientation_and_skew(img: np.ndarray, selected_rotation: int = 0) -> np.ndarray:
    """apply user-specified rotation only (no automatic detection).
    
    Args:
        img: input image (grayscale or RGB)
        selected_rotation: user-specified rotation (0, 90, 180, 270 degrees)
        
    Returns:
        rotated image (same format as input)
    """
    # apply user-specified rotation if requested
    if selected_rotation > 0:
        if selected_rotation == 90:
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif selected_rotation == 180:
            img = cv2.rotate(img, cv2.ROTATE_180)
        elif selected_rotation == 270:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    
    return img


def _find_split_column(img_gray: np.ndarray) -> Tuple[int, float]:
    """
    ALGORITHM: three-stage hybrid gutter/binding detection for double-page book scans
    
    finds the vertical split column where the book binding/gutter is located by
    combining illumination normalization, ink density analysis, edge detection, and
    brightness profiling with strong center biasing to avoid false positives from
    pre-printed vertical lines (margins, ruling, etc.)
    
    STAGES:
    1. coarse detection: robust valley detection using illumination normalization + ink density
    2. fine refinement: precise edge-based valley detection with subpixel accuracy
    3. seam correction: darkness-based binding seam localization
    
    RETURNS:
        split_col: x-coordinate of the detected split column (0-indexed)
        confidence: detection confidence score in [0.0, 1.0]
    
    ALGORITHM DETAILS:
    - stage 1 searches within center ±25% of width to avoid page edges
    - uses gaussian center prior (stronger than linear) to bias toward geometric center
    - combines 70% ink density + 30% edge strength (weighted by center prior)
    - stage 2 only activates if coarse confidence > 0.15
    - stage 3 looks for dark shadow typically present in binding crevice
    """

    # =============================================================================
    # SETUP: calculate image dimensions and initial search bounds
    # =============================================================================
    
    h, w = img_gray.shape  # height, width in pixels
    center = w // 2  # geometric center (expected location of binding)
    
    # define initial search region: center ±25% to exclude page edges
    # book bindings are almost always in the center 50% of the scan
    left_bound = max(0, int(center - w * 0.25))
    right_bound = min(w, int(center + w * 0.25))
    
    logger.debug(f"split detection: image size {w}x{h}, center={center}, search bounds=[{left_bound}, {right_bound}]")

    # =============================================================================
    # STAGE 1: COARSE DETECTION via illumination-normalized ink density
    # =============================================================================
    # goal: find approximate split location that is robust to:
    #   - uneven lighting (shadows, page curl, scanner artifacts)
    #   - varying ink darkness (fountain pen vs ballpoint, age, bleed-through)
    #   - pre-printed lines (margins, ruling) that could cause false positives
    
    # step 1.1: illumination normalization
    # divide image by blurred version to remove lighting gradients
    # this makes dark ink equally detectable in bright/shadowed regions
    blur = cv2.GaussianBlur(img_gray, (0, 0), sigmaX=w * 0.01)  # blur proportional to width
    blur_safe = np.maximum(blur.astype(np.float32), 10.0)  # avoid division by zero
    gray_f = img_gray.astype(np.float32)
    norm = gray_f / blur_safe * np.mean(blur_safe)  # normalize: divide by local illumination, restore mean
    norm = np.clip(norm, 0, 255)  # clamp to valid range
    norm = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)  # stretch contrast

    # step 1.2: foreground extraction via otsu thresholding
    # otsu automatically finds optimal threshold between background (paper) and foreground (ink)
    _, th = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = (255 - th) // 255  # invert and convert to binary (1=ink, 0=paper)

    # step 1.3: ink density profile calculation
    # compute vertical column-wise ink density using horizontal smoothing
    # this reduces noise from individual ink strokes
    win = max(15, int(w * 0.04))  # window size: 4% of width (min 15px)
    kernel = np.ones(win, dtype=np.float32)
    ink = np.convolve(np.sum(fg, axis=0), kernel / win, mode="same")  # moving average of ink per column
    # ink[x] = average amount of ink in columns around x (higher = more text)

    # step 1.4: edge strength profile calculation
    # sobel edge detection in horizontal direction to find vertical edges
    # binding seams often have subtle vertical edges due to shadow/gap
    edges = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)  # horizontal gradient (vertical edges)
    edges = np.abs(edges)
    edge_col = np.mean(edges, axis=0)  # average edge strength per column
    edge_col = cv2.GaussianBlur(edge_col.reshape(1, -1), (max(3, w // 200) | 1, 1), 0).flatten()  # smooth
    # edge_col[x] = average vertical edge strength in column x

    # step 1.5: normalize both signals to [0, 1] for combining
    ink_norm = (ink - ink.min()) / (np.ptp(ink) + 1e-6)  # ptp = peak-to-peak (max - min)
    edge_norm = (edge_col - edge_col.min()) / (np.ptp(edge_col) + 1e-6)
    
    # step 1.6: apply strong gaussian center prior to bias toward geometric center
    # this is crucial to avoid false positives from pre-printed vertical lines
    # (margin lines, ruled paper) which are typically left/right of center
    center_distances = np.abs(np.arange(w) - center)  # distance of each column from center
    center_prior = np.exp(-0.5 * (center_distances / (w * 0.10)) ** 2)  # gaussian with σ=10% of width
    center_prior = np.maximum(center_prior, 0.05)  # minimum weight 0.05 for far columns
    # center_prior[x] = gaussian weight favoring columns near center
    #   at center: weight ≈ 1.0
    #   at ±10% from center: weight ≈ 0.60
    #   at ±20% from center: weight ≈ 0.14
    #   at ±30% from center: weight ≈ 0.05 (minimum)

    # step 1.7: combine ink and edge signals with center prior
    score = 0.7 * ink_norm + 0.3 * edge_norm  # weighted combination (ink more important)
    score /= center_prior  # divide by prior: higher score away from center, lower at center
    # we want LOW score at the binding (valley), so center prior helps by lowering center scores
    subscore = score[left_bound:right_bound]  # extract search region only

    # step 1.8: find coarse split location (minimum score = valley)
    coarse_col = int(np.argmin(subscore) + left_bound)  # column with minimum combined score
    
    # step 1.9: calculate confidence based on valley depth
    # deeper valley (larger difference between valley and mean) = higher confidence
    local_min, local_mean = np.min(subscore), np.mean(subscore)
    coarse_conf = float(np.clip((local_mean - local_min) / (local_mean + 1e-6), 0, 1))
    # confidence ≈ 1.0 means strong valley (clear binding)
    # confidence ≈ 0.0 means flat profile (ambiguous, no clear binding)
    
    logger.debug(f"coarse detection: column={coarse_col} ({coarse_col/w*100:.1f}%), confidence={coarse_conf:.3f}")

    # =============================================================================
    # STAGE 2: FINE REFINEMENT via canny edge valley detection + subpixel accuracy
    # =============================================================================
    # goal: improve coarse detection with precise edge-based localization
    # only runs if coarse confidence is sufficient (>0.15)
    
    fine_col = coarse_col  # default: use coarse result
    fine_conf = coarse_conf
    
    if coarse_conf > 0.15:  # only refine if coarse detection was reasonably confident
        # step 2.1: define dual search region
        # search both near the geometric center AND near the coarse result
        # this handles cases where binding is slightly off-center
        search_half = int(w * 0.08)  # ±8% of width for center search
        center_left = max(0, center - search_half)
        center_right = min(w, center + search_half)
        
        coarse_left = max(0, coarse_col - int(w * 0.03))  # ±3% around coarse result
        coarse_right = min(w, coarse_col + int(w * 0.03))
        
        # combine both regions into single search area
        search_left = min(center_left, coarse_left)
        search_right = max(center_right, coarse_right)
        
        logger.debug(f"fine search: center=[{center_left}, {center_right}], coarse=[{coarse_left}, {coarse_right}], combined=[{search_left}, {search_right}]")

        # step 2.2: high-precision edge detection using canny
        # canny is superior to sobel for finding thin edges (like binding seams)
        edge_map = cv2.Canny(norm, 60, 180)  # binary edge map (1=edge, 0=no edge)
        vert_profile = edge_map.sum(axis=0)[search_left:search_right]  # total edge pixels per column
        # vert_profile[x] = number of edge pixels in column x

        # step 2.3: find valley in vertical edge profile
        if np.max(vert_profile) > 0:  # ensure edges exist
            # binding seam has FEWER edges (valley) than surrounding text areas (peaks)
            # this is counterintuitive but correct: the gutter is empty/dark space
            valley_idx = np.argmin(vert_profile)  # find minimum edge density
            best_local = int(valley_idx + search_left)  # convert back to image coordinates
            
            logger.debug(f"valley detection: valley_idx={valley_idx}, best_local={best_local} ({best_local/w*100:.1f}%)")
            
            # step 2.4: subpixel refinement via weighted centroid
            # improves accuracy from integer pixel to fractional pixel
            window_start = max(0, valley_idx - 2)  # ±2 pixel window
            window_end = min(vert_profile.size, valley_idx + 3)
            window = vert_profile[window_start:window_end]  # 5-pixel window centered on valley
            
            if window.size:
                # compute weighted offset using negative weights (finding valley, not peak)
                # offset = weighted average of positions, where weights are inverted edge counts
                offset = (np.arange(window.size) - (window.size-1)/2) @ (-window) / (np.sum(-window)+1e-6)
                fine_col = int(best_local + offset)  # apply subpixel correction
                logger.debug(f"subpixel refinement: offset={offset:.2f}, fine_col={fine_col} ({fine_col/w*100:.1f}%)")
            else:
                fine_col = best_local
            
            # step 2.5: confidence boosting based on proximity to center
            # results very close to center are likely correct bindings
            center_distance = abs(fine_col - center) / w
            if center_distance < 0.1:  # within 10% of center
                fine_conf = min(1.0, coarse_conf + 0.3)  # large confidence boost
                logger.debug(f"center boost: distance={center_distance:.3f} (<0.1), confidence boosted to {fine_conf:.3f}")
            else:
                fine_conf = min(1.0, coarse_conf + 0.1)  # small confidence boost
                logger.debug(f"minor boost: distance={center_distance:.3f} (>=0.1), confidence to {fine_conf:.3f}")
        else:
            logger.debug("no edges found in search area, using coarse result")

    # =============================================================================
    # STAGE 3: SEAM CORRECTION via local darkness analysis
    # =============================================================================
    # goal: find the actual darkest column near the detected position
    # binding seams typically create a dark shadow/crevice due to:
    #   - physical gap between pages
    #   - shadow cast by page curl
    #   - scanner light not reaching the seam fully
    # only applies if we're reasonably close to center (within 15%)
    
    center_distance = abs(fine_col - center) / w
    
    if center_distance < 0.15:  # only search for seam if we're near center
        # step 3.1: define narrow search region around current detection
        search_radius = int(w * 0.05)  # ±5% of width
        search_left = max(0, fine_col - search_radius)
        search_right = min(w, fine_col + search_radius)
        
        # step 3.2: compute brightness profile (average grayscale value per column)
        search_region = img_gray[:, search_left:search_right]
        brightness_profile = np.mean(search_region, axis=0)  # lower values = darker
        
        # step 3.3: find darkest column in the search region
        if len(brightness_profile) > 0:
            darkest_idx = np.argmin(brightness_profile)  # index of darkest column
            darkest_col = search_left + darkest_idx  # convert to image coordinates
            darkest_brightness = brightness_profile[darkest_idx]
            
            # step 3.4: only use darkest column if significantly darker than current detection
            # threshold: at least 5% darker to avoid chasing noise
            detected_brightness = np.mean(img_gray[:, fine_col])
            if darkest_brightness < detected_brightness * 0.95:  # at least 5% darker
                logger.debug(f"found darker seam: {darkest_col} (brightness={darkest_brightness:.1f}) vs detected {fine_col} (brightness={detected_brightness:.1f})")
                fine_col = darkest_col  # update to darkest position
            else:
                logger.debug(f"detected position is already darkest: brightness={detected_brightness:.1f}")
        
        logger.debug(f"final seam search: within {center_distance:.3f} of center, using column {fine_col}")
    
    # return
    logger.debug(f"final result: split_col={fine_col} ({fine_col/w*100:.1f}%), confidence={fine_conf:.3f}, offset_from_center={abs(fine_col-center)}px")
    return fine_col, fine_conf


def _split_double_page_in_memory(img_rgb: np.ndarray, save_dir: Path, base_name: str) -> Tuple[List[str], bool]:
    """split a double-page RGB image in memory at the binding seam, or fallback to single page
    
    Args:
        img_rgb: RGB image as numpy array (assumed to be in RGB format)
        save_dir: directory to save output images
        base_name: base filename for output
    
    Returns:
        tuple of (list of output paths, was_split_successful)
    """
    # convert to grayscale for split detection
    if len(img_rgb.shape) == 3 and img_rgb.shape[2] == 3:
        gray_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    elif len(img_rgb.shape) == 3:
        # multi-channel but not RGB, take first channel
        gray_img = img_rgb[:, :, 0]
    else:
        gray_img = img_rgb
    
    split_col, confidence = _find_split_column(gray_img)
    _, w = gray_img.shape

    # use more flexible position range based on confidence level
    if confidence > 0.4:
        # high confidence: allow wider range (20-80%)
        split_reasonable = (w * 0.2 <= split_col <= w * 0.8)
    elif confidence > 0.25:
        # medium confidence: standard range (25-75%)
        split_reasonable = (w * 0.25 <= split_col <= w * 0.75)
    else:
        # low confidence: strict range (30-70%)
        split_reasonable = (w * 0.3 <= split_col <= w * 0.7)

    # TODO why so low confidence?
    if not split_reasonable or confidence < 0.15:
        # fallback to single page
        logger.warning(f"split detection failed for in-memory image - confidence too low ({confidence:.2f}) or bad position ({split_col}/{w}), treating as single page")
        save_dir.mkdir(parents=True, exist_ok=True)
        single_path = save_dir / f"{base_name}.jpg"
        # convert RGB to BGR for cv2.imwrite
        cv2.imwrite(str(single_path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        return [str(single_path)], False
    
    # split pages at detected column
    left_page = img_rgb[:, :split_col]
    right_page = img_rgb[:, split_col:]
    
    # save split pages
    save_dir.mkdir(parents=True, exist_ok=True)
    left_path = save_dir / f"{base_name}.1.jpg"
    right_path = save_dir / f"{base_name}.2.jpg"
    
    # convert RGB to BGR for cv2.imwrite
    cv2.imwrite(str(left_path), cv2.cvtColor(left_page, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(right_path), cv2.cvtColor(right_page, cv2.COLOR_RGB2BGR))
    
    logger.info(f"successfully split double page in memory -> {left_path}, {right_path} (confidence: {confidence:.2f})")
    
    return [str(left_path), str(right_path)], True


def split_double_page(image_path: Path, save_dir: Path, base_name: str, selected_rotation: int = 0) -> Tuple[List[str], bool]:
    """split a double-page image at the binding seam, or fallback to single page
    
    Args:
        image_path: path to input image file
        save_dir: directory to save output images
        base_name: base filename for output
        selected_rotation: rotation angle to apply before splitting (0, 90, 180, 270)
    
    Returns:
        tuple of (list of output paths, was_split_successful)
    """
    # load as BGR then convert to RGB
    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"failed to read image: {image_path}")
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # apply user rotation before splitting  
    img_rgb = correct_orientation_and_skew(img_rgb, selected_rotation=selected_rotation)
    
    # delegate to in-memory function
    return _split_double_page_in_memory(img_rgb, save_dir, base_name)


def _convert_to_jpg(src_path: str, dst_path: str, quality: int = 99, correct_orientation: bool = True, selected_rotation: int = 0) -> str:
    """convert any image format to jpg with specified quality and optional orientation correction"""
    # check if we can skip re-encoding (no rotation, already jpg/jpeg)
    src_ext = os.path.splitext(src_path.lower())[1]
    needs_rotation = selected_rotation != 0
    is_already_jpg = src_ext in ['.jpg', '.jpeg']
    
    if not needs_rotation and is_already_jpg:
        # skip re-encoding to preserve original quality, just copy
        logger.info(f"image already jpg with no rotation needed, copying without re-encoding to preserve quality")
        Path(str(os.path.dirname(dst_path))).mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)
        return dst_path
    
    # otherwise, load and process the image
    img = PIL_Image.open(src_path)
    if getattr(img, "is_animated", False):
        try:
            img.seek(0)
        except Exception:
            pass
    img = img.convert("RGB")
    
    # apply orientation and skew correction if requested
    if correct_orientation:
        # convert PIL to opencv format for correction
        img_array = np.array(img)
        corrected_array = correct_orientation_and_skew(img_array, selected_rotation=selected_rotation)
        
        # convert back to PIL format
        img = PIL_Image.fromarray(corrected_array)
    
    Path(str(os.path.dirname(dst_path))).mkdir(parents=True, exist_ok=True)
    img.save(dst_path, format="JPEG", quality=quality, optimize=True)
    return dst_path


def _list_image_files(folder_path: str) -> List[str]:
    """list all supported image files in a folder."""
    supported_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    files = []
    for name in sorted(os.listdir(folder_path)):
        p = os.path.join(folder_path, name)
        if os.path.isfile(p) and os.path.splitext(name.lower())[1] in supported_exts:
            files.append(p)
    return files


def preprocess_single_image(image_path: str, output_dir: str, page_num: int = 1, double_pages: bool = False, selected_rotation: int = 0) -> List[str]:
    """preprocess a single image file, optionally splitting double pages"""
    return preprocess_images([image_path], output_dir, double_pages, start_page=page_num, selected_rotation=selected_rotation)


def preprocess_images(input_paths: List[str], output_dir: str, double_pages: bool = False, start_page: int = 1, selected_rotation: int = 0) -> List[str]:
    """preprocess images, optionally splitting double pages"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    processed_paths = []
    
    for i, input_path in enumerate(input_paths):
        page_num = start_page + i
        input_path = Path(input_path)
        
        if double_pages:
            # split the double page
            base_name = f"PAGE{page_num}"
            split_paths, _ = split_double_page(input_path, output_dir, base_name, selected_rotation)
            processed_paths.extend(split_paths)
        else:
            # convert to standard jpg format
            output_path = output_dir / f"PAGE{page_num}.jpg"
            _convert_to_jpg(str(input_path), str(output_path), selected_rotation=selected_rotation)
            processed_paths.append(str(output_path))
            
    logger.info(f"preprocessed {len(input_paths)} input images -> {len(processed_paths)} output images")
    return processed_paths


def preprocess_image_folder(folder_path: str, output_dir: str, double_pages: bool = False, selected_rotation: int = 0) -> List[str]:
    """preprocess all images in a folder, optionally splitting double pages"""
    files = _list_image_files(folder_path)
    return preprocess_images(files, output_dir, double_pages, selected_rotation=selected_rotation)

def _pdf_render_budget():
    value = os.environ.get("TEXTUM_PDF_RENDER_MAX_PIXELS", "80000000")
    try:
        budget = int(value)
    except (ValueError, TypeError) as error:
        raise ValueError("TEXTUM_PDF_RENDER_MAX_PIXELS must be a positive integer") from error
    if budget <= 0:
        raise ValueError("TEXTUM_PDF_RENDER_MAX_PIXELS must be a positive integer")
    return budget


def _pdf_render_matrix(rect, dpi, budget):
    """Keep requested DPI or find a bounded uniform MuPDF raster transform.

    Use MuPDF's integer bounding box, not rounded continuous area. There is no
    72-DPI floor and no exception path that falls back to an unbounded render.
    """
    if not all(math.isfinite(value) for value in (*rect, rect.width, rect.height)) or rect.width <= 0 or rect.height <= 0:
        raise ValueError("PDF page has invalid or empty geometry")
    if any(abs(value) >= 2_147_483_647 for value in rect):
        raise ValueError("PDF page geometry exceeds the renderer coordinate range")

    def pixels(scale):
        mapped = rect * fitz_Matrix(scale, scale)
        if not all(math.isfinite(value) and abs(value) < 2_147_483_647 for value in mapped):
            return math.inf
        bounds = mapped.irect
        return bounds.width * bounds.height if bounds.width > 0 and bounds.height > 0 else 0

    requested = dpi / 72.0
    count = pixels(requested)
    if 0 < count <= budget:
        return None  # Preserve the existing get_pixmap(dpi=...) call exactly.
    # Logs avoid overflow in the area of extreme page metadata.
    candidate = math.exp(min(math.log(requested), (math.log(budget) - math.log(rect.width) - math.log(rect.height)) / 2))
    count = pixels(candidate)
    if count > budget:
        low, high = 0.0, candidate
        for _ in range(80):
            middle = (low + high) / 2
            if pixels(middle) <= budget:
                low = middle
            else:
                high = middle
        candidate = low
        count = pixels(candidate)
    if not 0 < count <= budget:
        raise ValueError("PDF geometry cannot produce a nonempty raster within the pixel budget")
    return fitz_Matrix(candidate, candidate)


def preprocess_pdf_file(pdf_path: str, output_dir: str, double_pages: bool = False, dpi: int = 500, selected_rotation: int = 0) -> List[str]:
    """preprocess a PDF file by extracting pages and optionally splitting double pages"""
    if isinstance(dpi, bool) or not isinstance(dpi, int) or not 0 < dpi <= 2_147_483_647:
        raise ValueError("PDF DPI must be a positive 32-bit integer")
    budget = _pdf_render_budget()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # extract pdf pages as numpy arrays
    pdf_pages = []
    with fitz_open(pdf_path) as doc:
        for index, page in enumerate(doc, start=1):
            try:
                matrix = _pdf_render_matrix(page.rect, dpi, budget)
                if matrix is None:
                    pix = page.get_pixmap(dpi=dpi, colorspace=fitz_csRGB, alpha=False)
                else:
                    logger.warning("PDF page %s: reducing requested DPI %s to scale %.8g for pixel budget %s", index, dpi, matrix.a, budget)
                    pix = page.get_pixmap(matrix=matrix, colorspace=fitz_csRGB, alpha=False)
                if pix.width <= 0 or pix.height <= 0 or pix.width * pix.height > budget:
                    raise ValueError("Rendered PDF raster violates pixel budget or is empty")
                with PIL_Image.frombytes("RGB", (pix.width, pix.height), pix.samples) as image:
                    pdf_pages.append(np.array(image))
                del pix
            except Exception as error:
                raise RuntimeError(f"PDF page {index} path={pdf_path} rendering failed: {error}") from error
    
    return preprocess_pdf_pages(pdf_pages, output_dir, double_pages, selected_rotation=selected_rotation)


def preprocess_pdf_pages(pdf_pages: List[np.ndarray], output_dir: str, double_pages: bool = False, selected_rotation: int = 0) -> List[str]:
    """preprocess pdf pages as numpy arrays, optionally splitting double pages"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    processed_paths = []
    
    for i, page_img in enumerate(pdf_pages, start=1):
        if double_pages:
            # apply orientation correction to original RGB image
            corrected_img = correct_orientation_and_skew(page_img, selected_rotation=selected_rotation)
            
            # split the double page directly in memory (rotation already applied)
            base_name = f"PAGE{i}"
            split_paths, _ = _split_double_page_in_memory(corrected_img, output_dir, base_name)
            processed_paths.extend(split_paths)
        else:
            # apply orientation correction and save page directly
            corrected_img = correct_orientation_and_skew(page_img, selected_rotation=selected_rotation)
            output_path = output_dir / f"PAGE{i}.jpg"
            cv2.imwrite(str(output_path), cv2.cvtColor(corrected_img, cv2.COLOR_RGB2BGR))
            processed_paths.append(str(output_path))
            
    logger.info(f"preprocessed {len(pdf_pages)} pdf pages -> {len(processed_paths)} output images")
    return processed_paths


def _screen_preprocessed_pages_for_text(page_info, should_stop_check=None):
    """Opt-in caller hook: only printed OCR calls this after preprocessing."""
    enabled = os.environ.get("TEXTUM_PRINTED_TEXT_SCREENING", "1").strip() in {"1", "true", "yes", "on"}
    if not enabled:
        return [{**page, "should_skip": False, "skip_details": {}} for page in page_info]
    try:
        from .yolo_segmentation import detect_text_regions_from_path_yolo
    except ImportError as error:
        logger.warning("Printed detector import failed; allowing OCR: %s", error)
        return [{**page, "should_skip": False, "skip_details": {
            "should_skip": False, "reason_code": "screening_failed", "message": str(error)}} for page in page_info]
    screened = []
    for page in page_info:
        if should_stop_check and should_stop_check():
            return None
        try:
            details = detect_text_regions_from_path_yolo(page["image_path"], force_cpu=True)
        except Exception as error:
            logger.warning("Printed screening failed for %s; allowing OCR: %s", page["page_id"], error)
            details = {"should_skip": False, "reason_code": "screening_failed", "message": str(error) or type(error).__name__}
        screened.append({**page, "should_skip": details.get("should_skip") is True, "skip_details": details})
    if should_stop_check and should_stop_check():
        return None
    return screened


def add_page_identifiers(processed_paths: List[str], double_pages: bool = False) -> List[dict]:
    """add page identifiers to processed image paths for consistent JSON output"""
    page_info = []
    
    for processed_path in processed_paths:
        # determine page identifier based on file naming
        filename = os.path.basename(processed_path)
        
        name_parts = filename.split('.')
        if len(name_parts) >= 3 and name_parts[0].startswith('PAGE') and name_parts[1] in ['1', '2']:
            # this is a split page (PAGE1.1.jpg or PAGE1.2.jpg)
            base_name = name_parts[0]  # PAGE1
            sub_page = name_parts[1]   # 1 or 2
            page_num = base_name.replace('PAGE', '')
            page_id = f"{page_num}.{sub_page}"
        else:
            # single page (PAGE1.jpg) - could be from single page mode or failed split
            base_name = name_parts[0]  # PAGE1
            page_num = base_name.replace('PAGE', '')
            page_id = page_num
        
        page_info.append({
            "page_id": page_id,
            "image_path": processed_path
        })
    
    return page_info


def enhance_weak_strokes_for_yolo(image: np.ndarray) -> np.ndarray:
    """
    enhance weak/smudged handwritten strokes to improve yolo detection
    
    focuses on noise reduction first, then gentle enhancement to avoid
    creating grainy backgrounds while strengthening text strokes.
    
    Args:
        image: input image (RGB numpy array)
        
    Returns:
        enhanced image (RGB numpy array) with stronger, clearer strokes
    """
    # convert to grayscale for processing
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # step 1: aggressive denoising to reduce paper texture/grain
    # use non-local means denoising  for texture removal
    denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
    
    # step 2: gentle bilateral filter for additional smoothing
    denoised = cv2.bilateralFilter(denoised, d=5, sigmaColor=30, sigmaSpace=30)
    
    # step 3: moderate clahe for contrast - not too aggressive
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    # step 4: gentle unsharp masking to enhance edges without amplifying noise
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    enhanced = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
    
    # step 5: clean up any remaining noise with morphological opening
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_OPEN, kernel_open)
    
    # step 6: very mild morphological closing to connect broken strokes
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel_close)
    
    # convert back to rgb (yolo expects rgb)
    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    
    logger.debug("applied stroke enhancement for yolo detection")
    return enhanced_rgb


def _choose_enhancement_method(img_gray: PIL_Image.Image) -> str:
    """
    analyze image statistics to choose best enhancement method
    
    Args:
        img_gray: grayscale PIL Image
        
    Returns:
        enhancement method: "clahe", "autocontrast", or "none"
    """
    img_np = np.array(img_gray)
    
    # calculate statistics
    std_dev = np.std(img_np)
    mean_val = np.mean(img_np)
    
    # check for bimodal distribution (often correlates with printed or well-separated ink/paper distributions, good for autocontrast)
    hist, _ = np.histogram(img_np, bins=256, range=(0, 256))
    hist_norm = hist / np.sum(hist)
    
    # find peaks in histogram
    peaks = []
    for i in range(1, 255):
        if hist_norm[i] > hist_norm[i-1] and hist_norm[i] > hist_norm[i+1]:
            if hist_norm[i] > 0.01:  # significant peak
                peaks.append(i)
    
    # decision logic
    if std_dev < 60:
        # low contrast - use CLAHE for local enhancement
        return "clahe"
    elif len(peaks) >= 2 and (mean_val < 100 or mean_val > 155):
        # bimodal with skewed mean - autocontrast works well
        return "autocontrast"
    elif std_dev > 80:
        # already good contrast - minimal or no enhancement
        return "none"
    else:
        # medium contrast - CLAHE is safer
        return "clahe"


def enhance_contrast_for_ocr(image: PIL_Image.Image, method: str = "auto") -> PIL_Image.Image:
    """
    enhance image contrast adaptively for OCR tasks
    
    this function converts images to grayscale, applies appropriate contrast
    enhancement based on image statistics, and converts back to RGB for OCR models.
    
    Args:
        image: PIL Image (any mode)
        method: enhancement method - "auto", "clahe", "autocontrast", or "none"
               "auto" analyzes the image and picks the best method
               
    Returns:
        PIL Image in RGB format with enhanced contrast
    """
    from PIL import ImageOps
    
    # convert to grayscale for processing
    if image.mode != "L":
        img_gray = image.convert("L")
    else:
        img_gray = image
    
    # decide enhancement method
    if method == "auto":
        # analyze image to choose best method
        method = _choose_enhancement_method(img_gray)
        logger.debug(f"auto-selected enhancement method: {method}")
    
    # apply enhancement
    if method == "clahe":
        # convert to numpy for CLAHE
        img_np = np.array(img_gray)
        
        # adaptive CLAHE based on image statistics (milder defaults)
        std_dev = np.std(img_np)
        if std_dev < 40:  # very low contrast
            clip_limit = 1.6
        elif std_dev < 70:  # low/medium contrast
            clip_limit = 1.3
        else:  # good contrast
            clip_limit = 1.1

        logger.debug(f"applying CLAHE (milder) with clip_limit={clip_limit} (std_dev={std_dev:.1f})")
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        enhanced_np = clahe.apply(img_np)
        img_enhanced = PIL_Image.fromarray(enhanced_np)
        
    elif method == "autocontrast":
        # PIL's autocontrast (simpler, faster)
        logger.debug("applying autocontrast")
        img_enhanced = ImageOps.autocontrast(img_gray, cutoff=0.5)
        
    else:  # "none"
        logger.debug("no contrast enhancement applied")
        img_enhanced = img_gray
    
    # convert back to RGB for OCR models
    # ensure true RGB by properly converting grayscale to RGB
    if img_enhanced.mode == "L":
        # convert grayscale to RGB - this creates true 3-channel image
        img_rgb = img_enhanced.convert("RGB")
        # verify it's actually RGB
        if img_rgb.mode != "RGB":
            logger.error(f"failed to convert image to RGB, mode is {img_rgb.mode}")
            # fallback: create RGB from numpy array
            img_np = np.array(img_enhanced)
            img_rgb = PIL_Image.fromarray(np.stack([img_np, img_np, img_np], axis=-1))
    else:
        img_rgb = img_enhanced.convert("RGB")
    
    # final verification
    if img_rgb.mode != "RGB":
        logger.warning(f"image mode is {img_rgb.mode}, forcing RGB conversion")
        img_rgb = img_rgb.convert("RGB")
    
    return img_rgb


def enhance_contrast_for_ocr_array(image: np.ndarray, method: str = "auto") -> PIL_Image.Image:
    """
    enhance contrast for numpy array image (convenience function)
    
    Args:
        image: numpy array (BGR, RGB, or grayscale)
        method: enhancement method - "auto", "clahe", "autocontrast", or "none"
        
    Returns:
        PIL Image in RGB format with enhanced contrast
    """
    # convert numpy array to PIL
    if len(image.shape) == 3:
        # assume BGR from cv2 or RGB from other sources
        # try to detect if it's BGR (most common from cv2)
        # for safety, just convert to PIL and let PIL handle it
        img = PIL_Image.fromarray(image)
    else:
        img = PIL_Image.fromarray(image, mode='L')
    
    # apply enhancement
    return enhance_contrast_for_ocr(img, method=method)
