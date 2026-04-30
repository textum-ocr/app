import os
import re
import pickle
import logging
from typing import List, Dict, Any, Set

logger = logging.getLogger("Postprocessing")

# cache for loaded language corpora to avoid reloading
_corpus_cache: Dict[str, Set[str]] = {}


def _calculate_y_iou(box1, box2) -> float:
    """
    calculate y-axis intersection over union for two bboxes.
    given boxes as [x0, y0, x1, y1] or (x0, y0, x1, y1),
    returns a 0–1 score of how much their y-ranges overlap.
    """
    y0_1, y1_1 = box1[1], box1[3]
    y0_2, y1_2 = box2[1], box2[3]
    inter = max(0, min(y1_1, y1_2) - max(y0_1, y0_2))
    union = (y1_1 - y0_1) + (y1_2 - y0_2) - inter
    return inter / union if union > 0 else 0


def post_process_kosmos(y: str, scale_height: float, scale_width: float, y_tolerance: int = 3, overlap_threshold: float = 0.6) -> Dict[str, Any]:
    """
    handles bbox parsing and line grouping
    """
    pattern = r"<bbox><x_\d+><y_\d+><x_\d+><y_\d+></bbox>"
    bboxs_raw = re.findall(pattern, y)
    texts_with_bbox = re.split(pattern, y)[1:]

    if not bboxs_raw:
        return {"with_regions": [], "text": [y]} if y else {"with_regions": [], "text": []}

    bboxs = [[int(j) for j in re.findall(r"\d+", i)] for i in bboxs_raw]

    # scale bbox coords to input image size
    scaled_bboxs = []
    for box in bboxs:
        x0, y0, x1, y1 = box
        if not (x0 >= x1 or y0 >= y1):
            scaled_bboxs.append((int(x0 * scale_width), int(y0 * scale_height), 
                                 int(x1 * scale_width), int(y1 * scale_height)))
        else:
            scaled_bboxs.append(None)

    lines = []
    line_indices = [-1] * len(texts_with_bbox)
    current_line_index = 0

    """
    Group bboxes into lines
    This is needed because kosmos sometimes detects the same line as two bboxes.
    This checks if they have enough overlap (within a tolerance) to be considered the same line.
    And then reassigns the bbox to the line.
    
    """
    # iterate bboxes and greedily assign each to a line
    for i in range(len(texts_with_bbox)):
        # skip invalid boxes
        if scaled_bboxs[i] is None:
            continue

        assigned = False
        y0_i, y1_i = scaled_bboxs[i][1], scaled_bboxs[i][3]

        # try to match this box to an existing line
        for j in range(current_line_index):
            first_box_index = next(idx for idx, val in enumerate(line_indices) if val == j)
            if scaled_bboxs[first_box_index] is not None:
                y0_line, y1_line = scaled_bboxs[first_box_index][1], scaled_bboxs[first_box_index][3]
                iou = _calculate_y_iou(scaled_bboxs[i], scaled_bboxs[first_box_index])
                # consider same line if tops/bottoms are close or vertical overlap is high
                if abs(y0_i - y0_line) <= y_tolerance or abs(y1_i - y1_line) <= y_tolerance or iou >= overlap_threshold:
                    line_indices[i] = j
                    assigned = True
                    break

        # no match: start a new line
        if not assigned:
            line_indices[i] = current_line_index
            current_line_index += 1

    num_lines = current_line_index
    lines = [[] for _ in range(num_lines)]
    for i in range(len(texts_with_bbox)):
        if line_indices[i] != -1:
            lines[line_indices[i]].append((scaled_bboxs[i], texts_with_bbox[i]))

    for i in range(len(lines)):
        lines[i].sort(key=lambda item: item[0][0])

    lines_text = ["".join([text.replace("\n", "") for _, text in line_items]) for line_items in lines]

    # build per-line bbox entries
    line_entries = []
    for line_items, line_text in zip(lines, lines_text):
        if not line_items:
            continue
        xs0 = [item[0][0] for item in line_items if item[0] is not None]
        ys0 = [item[0][1] for item in line_items if item[0] is not None]
        xs1 = [item[0][2] for item in line_items if item[0] is not None]
        ys1 = [item[0][3] for item in line_items if item[0] is not None]
        if not xs0 or not ys0 or not xs1 or not ys1:
            continue
        x0, y0, x1, y1 = min(xs0), min(ys0), max(xs1), max(ys1)
        line_entries.append({
            "text": line_text,
            "bbox": [int(x0), int(y0), int(x1), int(y1)]
        })

    return {"with_regions": line_entries, "text": lines_text}


def filter_vertical_boxes(lines: List[Dict[str, Any]], height_to_width_ratio: float = 3.0) -> List[Dict[str, Any]]:
    """
    filter out vertical/tall-thin bounding boxes from yolo that are likely false positives.
    removes boxes where height > (height_to_width_ratio * width).
    
    Args:
        lines: list of line dictionaries with bbox coordinates
        height_to_width_ratio: minimum ratio of height to width to consider box as vertical
        
    Returns:
        list of lines with vertical boxes removed
    """
    if not lines:
        return lines
    
    filtered_lines = []
    for line in lines:
        bbox = line.get("bbox")
        if not bbox:
            continue
        
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        
        # skip boxes that are too thin/vertical (likely false positives)
        if width > 0 and height > (height_to_width_ratio * width):
            logger.debug(f"filtering out vertical box: {bbox} (height={height}, width={width}, ratio={height/width:.2f})")
            continue
        
        filtered_lines.append(line)
    
    removed_count = len(lines) - len(filtered_lines)
    if removed_count > 0:
        logger.info(f"filtered out {removed_count} vertical/tall-thin boxes")
    
    return filtered_lines


def fix_yolo_line_bboxes(lines: List[Dict[str, Any]], y_tolerance: int = 5, overlap_threshold: float = 0.7) -> List[Dict[str, Any]]:
    """
    fix line bounding boxes by removing subsets and merging horizontally-aligned separated bboxes.
    similar to kosmos bbox fixing but only looks at horizontal relationships.
    
    Args:
        lines: list of line dictionaries with bbox coordinates
        y_tolerance: maximum y-center difference to consider bboxes on same line
        overlap_threshold: minimum y-axis IoU to consider bboxes on same line
        
    Returns:
        list of fixed line dictionaries
    """
    if len(lines) <= 1:
        return lines
    
    def y_center(box: tuple) -> float:
        """get y-center of bbox"""
        return (box[1] + box[3]) / 2
    
    def is_subset(box1: tuple, box2: tuple) -> bool:
        """check if box1 is a subset of box2"""
        return box1[0] >= box2[0] and box1[1] >= box2[1] and box1[2] <= box2[2] and box1[3] <= box2[3]
    
    def are_horizontally_aligned(box1: tuple, box2: tuple) -> bool:
        """check if two bboxes are on the same horizontal line"""
        y_center_diff = abs(y_center(box1) - y_center(box2))
        iou = _calculate_y_iou(box1, box2)
        return y_center_diff <= y_tolerance or iou >= overlap_threshold
    
    def merge_bboxes(box1: tuple, box2: tuple) -> tuple:
        """merge two bboxes by taking min/max coordinates"""
        return (min(box1[0], box2[0]), min(box1[1], box2[1]), 
                max(box1[2], box2[2]), max(box1[3], box2[3]))
    
    # step 1: remove subset bboxes
    filtered_lines = []
    for i, line in enumerate(lines):
        is_redundant = False
        bbox_i = line["bbox"]
        
        for j, other_line in enumerate(lines):
            if i == j:
                continue
            bbox_j = other_line["bbox"]
            
            # if line i is a subset of line j, mark it as redundant
            if is_subset(bbox_i, bbox_j):
                logger.debug(f"removing subset bbox {bbox_i} (contained in {bbox_j})")
                is_redundant = True
                break
        
        if not is_redundant:
            filtered_lines.append(line)
    
    logger.info(f"removed {len(lines) - len(filtered_lines)} subset bboxes")
    
    # step 2: merge horizontally-aligned separated bboxes
    merged_lines = []
    used_indices = set()
    
    for i, line in enumerate(filtered_lines):
        if i in used_indices:
            continue
        
        bbox_i = line["bbox"]
        merge_group = [i]
        
        # find all bboxes that should be merged with this one
        for j in range(i + 1, len(filtered_lines)):
            if j in used_indices:
                continue
            
            bbox_j = filtered_lines[j]["bbox"]
            
            # check if they're horizontally aligned
            if are_horizontally_aligned(bbox_i, bbox_j):
                merge_group.append(j)
                logger.debug(f"merging horizontally-aligned bboxes: {bbox_i} and {bbox_j}")
        
        # merge all bboxes in the group
        if len(merge_group) == 1:
            # no merging needed
            merged_lines.append(line)
            used_indices.add(i)
        else:
            # merge all bboxes
            merged_bbox = bbox_i
            max_confidence = line["confidence"]
            
            for idx in merge_group[1:]:
                merged_bbox = merge_bboxes(merged_bbox, filtered_lines[idx]["bbox"])
                max_confidence = max(max_confidence, filtered_lines[idx]["confidence"])
                used_indices.add(idx)
            
            # create merged line entry
            merged_line = {
                "bbox": merged_bbox,
                "confidence": max_confidence,
                "label": line["label"],
                "x1": merged_bbox[0],
                "y1": merged_bbox[1],
                "x2": merged_bbox[2],
                "y2": merged_bbox[3],
                "region_id": line["region_id"],
                "line_number": line["line_number"],
                "y_start": merged_bbox[1],
                "y_end": merged_bbox[3]
            }
            merged_lines.append(merged_line)
            used_indices.add(i)
    
    logger.info(f"merged {len(filtered_lines) - len(merged_lines)} horizontally-aligned bboxes")
    
    # re-sort by y-coordinate and update line numbers
    merged_lines.sort(key=lambda x: x['y_start'])
    for i, line in enumerate(merged_lines):
        line['line_number'] = i + 1
    
    return merged_lines


def load_language_corpus(language: str) -> Set[str]:
    """Load word corpus from pickle file based on language"""
    if language == "Unset":
        return set()
    
    # check cache first
    if language in _corpus_cache:
        return _corpus_cache[language]
    
    # Map language names to file names
    lang_mapping = {
        "German": "ws_DE.pkl",
        "English": "ws_EN.pkl", 
        "Dutch": "ws_NL.pkl"
    }
    
    if language not in lang_mapping:
        logger.error(f"Unknown language '{language}', expected one of {list(lang_mapping.keys())}")
        return set()
    
    pickle_file = lang_mapping[language]
    pickle_path = os.path.join("resources", "words", pickle_file)
    
    try:
        with open(pickle_path, 'rb') as f:
            corpus = pickle.load(f)
        
        if not isinstance(corpus, set):
            logger.error(f"Corpus file {pickle_path} does not contain a set")
            # cache empty set to avoid repeated attempts
            _corpus_cache[language] = set()
            return set()
            
        if len(corpus) == 0:
            logger.error(f"Corpus file {pickle_path} is empty")
            # cache empty set to avoid repeated attempts
            _corpus_cache[language] = set()
            return set()
            
        logger.info(f"Loaded {len(corpus)} words from {pickle_path}")
        # cache the loaded corpus
        _corpus_cache[language] = corpus
        return corpus
        
    except FileNotFoundError:
        logger.error(f"Missing corpus file {pickle_path}")
        # cache empty set to avoid repeated file access attempts
        _corpus_cache[language] = set()
        return set()
    except (pickle.PickleError, EOFError) as e:
        logger.error(f"Corrupted corpus file {pickle_path}: {e}")
        # cache empty set to avoid repeated attempts
        _corpus_cache[language] = set()
        return set()
    except Exception as e:
        logger.error(f"Failed to load corpus file {pickle_path}: {e}")
        # cache empty set to avoid repeated attempts
        _corpus_cache[language] = set()
        return set()


def extract_words_from_text(text: str) -> List[str]:
    """Extract words from text, handling punctuation and special cases"""
    # Split on whitespace and punctuation, but keep contractions together
    # Keep original case - we'll lowercase for corpus checking later
    words = re.findall(r"\b\w+(?:'\w+)?\b", text)
    return words


def mark_unknown_words(lines_text: List[str], language: str) -> List[str]:
    """Mark unknown words in text lines with == markers"""
    if language == "Unset":
        return lines_text
        
    corpus = load_language_corpus(language)
    if not corpus:
        return lines_text
    
    marked_lines = []
    
    # Track previous line state for hyphenation handling
    prev_line: str = ""
    prev_words: List[str] = []
    prev_line_ended_with_hyphen: bool = False

    for line in lines_text:
        words = extract_words_from_text(line)
        marked_line = line
        
        # If the previous line ended with a hyphen, try to reconstruct a split word
        hyphenation_candidate_valid = False
        if prev_line_ended_with_hyphen and prev_words and words:
            candidate = (prev_words[-1] + words[0]).lower()
            if candidate in corpus:
                hyphenation_candidate_valid = True

        # Process words in reverse order to avoid position shifts
        for word in reversed(words):
            # Skip marking the first word if hyphenation formed a valid candidate
            if hyphenation_candidate_valid and word == words[0]:
                continue
            if word.lower() not in corpus:
                # Find and replace the word in the original text (preserving case)
                # Use word boundaries to avoid partial matches
                pattern = r'\b' + re.escape(word) + r'\b'
                marked_line = re.sub(pattern, f"=={word}==", marked_line, flags=re.IGNORECASE)
        
        marked_lines.append(marked_line)

        # Update previous line state for the next iteration
        prev_line = line
        prev_line_ended_with_hyphen = prev_line.rstrip().endswith('-')
        if prev_line_ended_with_hyphen:
            cleaned_prev_line = prev_line.rstrip().rstrip('-')
            prev_words = extract_words_from_text(cleaned_prev_line)
        else:
            prev_words = extract_words_from_text(prev_line)

    return marked_lines


def apply_language_processing(ocr_result: Dict[str, Any], language: str) -> Dict[str, Any]:
    if language == "Unset":
        return ocr_result
    
    # Process the main text lines
    if "text" in ocr_result and isinstance(ocr_result["text"], list):
        ocr_result["text"] = mark_unknown_words(ocr_result["text"], language)
    
    # Process text in regions if present
    if "with_regions" in ocr_result and isinstance(ocr_result["with_regions"], list):
        for region in ocr_result["with_regions"]:
            if isinstance(region, dict) and "text" in region:
                # For single text strings in regions
                if isinstance(region["text"], str):
                    marked_lines = mark_unknown_words([region["text"]], language)
                    region["text"] = marked_lines[0]
                # For lists of text lines in regions  
                elif isinstance(region["text"], list):
                    region["text"] = mark_unknown_words(region["text"], language)
    
    return ocr_result
