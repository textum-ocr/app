"""Churro full-page handwritten OCR adapted to refactored schema v2.

Each page owns its recognition model after segmentation, with one full-page CPU
retry after CUDA failure. No runtime downloads, remote code or stream redirection.
"""
import gc
from contextlib import ExitStack
import logging
from os import environ
import re
from pathlib import Path
from threading import Lock

from PIL import Image
from torch import bfloat16, no_grad
from torch.cuda import empty_cache as cuda_empty_cache, is_available as cuda_is_available
from transformers import AutoModelForImageTextToText

from app.utils.gpu_resource_manager import (
    select_model_device, ensure_device_usable, report_cuda_fault, safe_cuda_cleanup,
    cuda_fault_reason, is_cuda_error,
)
from app.utils.log_context import set_page_id, reset_page_id
from app.models.model_registry import get_model_dir
from app.utils.generation_cancel import build_stopping_criteria, current_stop_check
from app.utils.model_lock import acquire_model_lock_with_cancellation
from .postprocessing import apply_language_processing
from .preprocessing import (
    preprocess_single_image, preprocess_image_folder, preprocess_pdf_file,
    add_page_identifiers,
)
from .yolo_segmentation import segment_lines_from_path_yolo

logger = logging.getLogger("Churro3B")
_model_load_lock = Lock()
_MAX_NEW_TOKENS = 1024


class _CPUAttemptError(RuntimeError):
    """A CUDA-classified error on an already-CPU attempt must not be retried."""

SYSTEM_PROMPT = (
    "You are an expert in diplomatic transcription of historical documents from various "
    "languages. Your task is to extract the full text from a given page. Only output the "
    "transcribed text between <output> and </output> tags."
)

USER_PROMPT = (
    "Follow these instructions:\n\n"
    "1. You will be provided with a scanned document page.\n\n"
    "2. Perform transcription on the entirety of the page, converting all visible text into "
    "the following format. Include handwritten and print text, if any. Include tables, "
    "captions, headers, main text and all other visible text.\n\n"
    "3. If you encounter any non-text elements, simply skip them without attempting to "
    "describe them.\n\n"
    "4. Do not modernize or standardize the text. For example, if the transcription is using "
    '"ſ" instead of "s" or "а" instead of "a", keep it that way.\n\n'
    "5. When you come across text in languages other than English, transcribe it as "
    "accurately as possible without translation.\n\n"
    "6. Output the OCR result in the following format:\n\n"
    "<output>\n"
    "extracted text here\n"
    "</output>\n\n"
    "Remember, your goal is to accurately transcribe the text from the scanned page as much "
    "as possible. Process the entire page, even if it contains a large amount of text, and "
    "provide clear, well-formatted output. Pay attention to the appropriate reading order "
    "and layout of the text."
)


def _load_churro3b_processor(
    repo: str,
    *,
    local_files_only: bool = True,
    trust_remote_code: bool = False,
    max_pixels: int = 2048 * 28 * 28,
):
    """Load Qwen2.5-VL processor directly with pure PIL image handling (no torchvision or AutoTokenizer scan)."""
    import transformers
    from transformers.models.qwen2 import Qwen2Tokenizer
    from transformers.models.qwen2_5_vl import Qwen2_5_VLProcessor
    from transformers.models.qwen2_vl import Qwen2VLImageProcessorPil
    from transformers.video_processing_utils import BaseVideoProcessor

    # When torchvision is excluded (e.g. Nuitka standalone builds), transformers exposes
    # a DummyObject for transformers.BaseVideoProcessor, which causes ProcessorMixin's
    # isinstance check to reject the real BaseVideoProcessor class.
    if getattr(transformers, "BaseVideoProcessor", None) is not BaseVideoProcessor:
        setattr(transformers, "BaseVideoProcessor", BaseVideoProcessor)

    processor_dict, instantiation_kwargs = Qwen2_5_VLProcessor.get_processor_dict(
        repo,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
        max_pixels=max_pixels,
    )
    image_processor = Qwen2VLImageProcessorPil.from_pretrained(
        repo,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
        max_pixels=max_pixels,
    )
    # Explicitly enforce max_pixels on image_processor.size after from_pretrained so
    # standalone Nuitka builds cannot silently fall back to processor_config.json's
    # 4,014,080-pixel default (5,120 image tokens -> >3.6 GB CPU attention matrices).
    if max_pixels is not None:
        size = getattr(image_processor, "size", None)
        if isinstance(size, dict):
            size["longest_edge"] = max_pixels
            if "shortest_edge" in size and size["shortest_edge"] > max_pixels:
                size["shortest_edge"] = max_pixels
        if hasattr(image_processor, "max_pixels"):
            image_processor.max_pixels = max_pixels
    tokenizer = Qwen2Tokenizer.from_pretrained(
        repo,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
    )
    return Qwen2_5_VLProcessor.from_args_and_dict(
        [image_processor, tokenizer, BaseVideoProcessor()],
        processor_dict,
        **instantiation_kwargs,
    )


def _load_churro3b_model_and_processor(should_stop_check=None, *, force_cpu=False):
    """Local, cancellable load; retain source bfloat16 on CPU and CUDA."""
    if should_stop_check and should_stop_check():
        return None
    environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    repo = str(get_model_dir("churro3b"))
    if not acquire_model_lock_with_cancellation(_model_load_lock, should_stop_check):
        return None
    model = processor = device = None
    transferred = False
    try:
        if not Path(repo).is_dir():
            raise FileNotFoundError(
                f"Churro3B model directory is missing: {repo}. "
                "Please download Churro3B in the Model Hub, or select another handwritten model on Home."
            )
        device, _ = select_model_device("churro3b", force_cpu=force_cpu)
        ensure_device_usable(device)
        model = AutoModelForImageTextToText.from_pretrained(
            repo, dtype=bfloat16, device_map=device, local_files_only=True,
            trust_remote_code=False,
        )
        if should_stop_check and should_stop_check():
            return None
        processor = _load_churro3b_processor(
            repo, local_files_only=True, trust_remote_code=False,
            max_pixels=2048 * 28 * 28,
        )
        processor.tokenizer.padding_side = "right"
        if should_stop_check and should_stop_check():
            return None
        ensure_device_usable(device)
        model.eval()
        transferred = True
        return model, processor, device, bfloat16
    except Exception as error:
        report_cuda_fault(error)
        if device == "cpu" and is_cuda_error(error):
            raise _CPUAttemptError(str(error)) from error
        raise
    finally:
        # Returned objects remain owned by the caller; release partial loads.
        model = processor = None
        gc.collect()
        if not transferred and device == "cuda":
            safe_cuda_cleanup(cuda_empty_cache, cuda_is_available)
        _model_load_lock.release()


def build_prompt(processor):
    """Preserve Wilhelm's exact system/user prompts and image placeholder."""
    return processor.apply_chat_template([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": USER_PROMPT},
        ]},
    ], tokenize=False, add_generation_prompt=True)


def extract_lines_from_churro_output(prediction: str) -> str:
    """parse churro3b output"""
    text = prediction

    #HTML-Entities ersetzen
    text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")

    # Strikter Fall zuerst versuchen
    m = re.match(
        r"^\s*<output>\s*(.*?)\s*</output>\s*$",
        text,
        flags=re.DOTALL,
    )
    if m:
        text = m.group(1)
    else:
        # Aggressive Fallbacks nur wenn der strikte Match fehlschlägt
        text = re.sub(
            r"^\s*[<(\[&$=/]+\s*output\s*[>)\]\d]*\s*\n?",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\s*[<(\[&/]+\s*/?\s*output\s*[>)\]]*\s*$",
            "",
            text,
            flags=re.IGNORECASE,
        )
    text = re.sub(r"</?output\b[^>]*>", "", text, flags=re.IGNORECASE)

    # Linetags entfernen
    text = re.sub(r'</Line>[ \t]*(?=<Line\b)', '</Line>\n', text, flags=re.IGNORECASE)
    text = re.sub(r'</?Line\b[^>]*>', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<div>(.*?)</div>', r'\1', text)
    text = re.sub(r'<figure>(.*?)</figure>', r'\1', text)

    # Initial: <Initial type="simple">P</Initial> → P
    text = re.sub(r'<Initial[^>]*>(.*?)</Initial>', r'\1', text)

    # Emphasis: <Emphasis type="underline">n</Emphasis> → n
    text = re.sub(r'<Emphasis[^>]*>(.*?)</Emphasis>', r'\1', text)

    # Deletion weglassen: <Deletion>n</Deletion> → ""
    text = re.sub(r'<Deletion>(.*?)</Deletion>', '', text)

    # Addition behalten: <Addition>s</Addition> → s
    text = re.sub(r'<Addition[^>]*>(.*?)</Addition>', r'\1', text)

    # Illegible: <Illegible .../> → leer lassen
    text = re.sub(r'<Illegible[^/]*/>', '', text)

    # Gap: <Gap .../> → leer lassen
    text = re.sub(r'<Gap[^/]*/>', '', text)

    # Descibtion entfernen
    text = re.sub(r'<description>(.*?)</description>', '', text, flags=re.DOTALL)
    text = re.sub(r'<explanation>(.*?)</explanation>', '', text, flags=re.DOTALL)

    # restliche Tags entfernen
    text = re.sub(r'<[^>]+>', '', text)

    # Whitespace normalisieren
    text = '\n'.join(' '.join(line.split()) for line in text.split('\n'))

    return text


def _run_churro3b_on_image(image_path, model, processor, prompt, device, dtype,
                          should_stop_check=None):
    """Recognize a whole page and return raw unmarked lines, never error text."""
    effective_stop_check = should_stop_check or current_stop_check()
    if effective_stop_check and effective_stop_check():
        return None
    try:
        ensure_device_usable(device)
        with ExitStack() as owned:
            original = owned.enter_context(Image.open(image_path))
            owned.callback(original.close)
            image = original.convert("RGB")
            owned.callback(image.close)
            with no_grad():
                inputs = processor(text=prompt, images=image, return_tensors="pt")
                if effective_stop_check and effective_stop_check():
                    return None
                try:
                    input_ids_tensor = inputs["input_ids"]
                    if hasattr(input_ids_tensor, "shape"):
                        logger.info(
                            "Churro3B prepared inputs on %s: seq_len=%s",
                            device,
                            input_ids_tensor.shape[-1],
                        )
                except Exception:
                    pass
                ensure_device_usable(device)
                inputs = inputs.to(device)
                ensure_device_usable(device)
                eos_token_id = processor.tokenizer.eos_token_id
                generate_kwargs = {
                    "max_new_tokens": _MAX_NEW_TOKENS,
                    "do_sample": False,
                    "num_beams": 2,
                    "repetition_penalty": 1.05,
                    "no_repeat_ngram_size": 16,
                    "eos_token_id": eos_token_id,
                    "pad_token_id": processor.tokenizer.pad_token_id,
                }
                stopping_criteria = build_stopping_criteria(effective_stop_check)
                if stopping_criteria is not None:
                    generate_kwargs["stopping_criteria"] = stopping_criteria
                generated = model.generate(**inputs, **generate_kwargs)
                if effective_stop_check and effective_stop_check():
                    return None
                new_tokens = generated[:, inputs["input_ids"].shape[1]:]
                if (new_tokens.shape[1] >= _MAX_NEW_TOKENS
                        and new_tokens[0, -1].item() != eos_token_id):
                    raise ValueError(
                        f"Churro reached its {_MAX_NEW_TOKENS}-token output limit before ending. "
                        "Split the page into smaller sections and retry."
                    )
                prediction = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        lines = extract_lines_from_churro_output(prediction).splitlines()
        if not any(lines):
            # The requested format allows an explicitly blank page.
            if re.fullmatch(r"\s*<output>\s*</output>\s*", prediction, flags=re.IGNORECASE):
                return []
            raise ValueError("Churro returned no readable transcription or explicit blank-page output.")
        return lines
    except Exception as error:
        report_cuda_fault(error)
        raise
    finally:
        # Do not keep page tensors or model arguments in this traceback frame.
        inputs = generated = new_tokens = None
        model = processor = None


def _run_churro_page(info, language, should_stop_check=None, *, force_cpu=False):
    """Own segmentation and a fresh recognition model for exactly one page."""
    model = processor = segmented = None
    device = None
    try:
        if should_stop_check and should_stop_check():
            return None
        # Segmentation owns/releases its detectors before Churro is loaded.
        segmented = segment_lines_from_path_yolo(
            image_path=info["image_path"], region_confidence=0.5,
            line_confidence=0.15, force_cpu=force_cpu or cuda_fault_reason() is not None,
        )
        if should_stop_check and should_stop_check():
            return None
        if not segmented:
            with Image.open(info["image_path"]) as image:
                segmented = [{"bbox": [0, 0, image.width, image.height]}]
        # Only boxes are needed for whole-page recognition, not detector crops.
        boxes = [line.get("bbox") for line in segmented]
        segmented = None
        loaded = _load_churro3b_model_and_processor(should_stop_check, force_cpu=force_cpu)
        if loaded is None:
            return None
        model, processor, device, dtype = loaded
        del loaded
        if should_stop_check and should_stop_check():
            return None
        prompt = build_prompt(processor)
        raw_lines = _run_churro3b_on_image(
            info["image_path"], model, processor, prompt, device, dtype,
            should_stop_check,
        )
        if raw_lines is None or (should_stop_check and should_stop_check()):
            return None
        originals = []
        line_map = []
        for idx, text in enumerate(raw_lines):
            bbox = boxes[idx] if idx < len(boxes) else None
            valid_box = bbox is not None and len(bbox) == 4
            originals.append({"line_id": idx, "text": text,
                              "bbox": list(bbox) if valid_box else []})
            line_map.append(idx if valid_box else None)
        result = {
            "page_id": info["page_id"], "image_path": info["image_path"],
            "lines": list(raw_lines), "original_annotated": originals,
            "line_map": line_map, "error": None,
            "ocr_diagnostics": {"engine": "churro3b", "status": "processed",
                                "output_kind": "full_transcription"},
        }
        result = apply_language_processing(result, language)
        if should_stop_check and should_stop_check():
            return None
        return result
    except Exception as error:
        report_cuda_fault(error)
        if device == "cpu" and is_cuda_error(error):
            raise _CPUAttemptError(str(error)) from error
        raise
    finally:
        model = processor = segmented = None
        gc.collect()
        if device == "cuda":
            safe_cuda_cleanup(cuda_empty_cache, cuda_is_available)


def _process_page_info(page_info, language, should_stop_check=None):
    results = []
    force_cpu = cuda_fault_reason() is not None
    for index, info in enumerate(page_info, start=1):
        if should_stop_check and should_stop_check():
            return None
        token = set_page_id(str(info["page_id"]))
        try:
            retry_reason = None
            try:
                result = _run_churro_page(info, language, should_stop_check, force_cpu=force_cpu)
            except Exception as error:
                report_cuda_fault(error)
                if force_cpu or isinstance(error, _CPUAttemptError) or not is_cuda_error(error):
                    raise
                retry_reason = str(error) or type(error).__name__
                force_cpu = True
                logger.warning("Churro page failed on CUDA; retrying full page on CPU: %s", retry_reason)
            # Retry outside the handler, releasing failed traceback ownership first.
            if retry_reason is not None:
                gc.collect()
                if should_stop_check and should_stop_check():
                    return None
                try:
                    result = _run_churro_page(info, language, should_stop_check, force_cpu=True)
                except Exception as error:
                    raise RuntimeError(
                        f"CPU retry failed after CUDA failure ({retry_reason}): {error}"
                    ) from error
                if should_stop_check and should_stop_check():
                    return None
            if result is None:
                return None
            if retry_reason is not None:
                result["ocr_diagnostics"]["recovery_events"] = [{
                    "kind": "cpu_retry", "reason": retry_reason, "device": "cpu", "succeeded": True,
                }]
            results.append(result)
        except Exception as error:
            report_cuda_fault(error)
            raise RuntimeError(
                f"Churro page {index}/{len(page_info)} page_id={info['page_id']} "
                f"path={info['image_path']} failed: {error}"
            ) from error
        finally:
            reset_page_id(token)
    return results


def run_churro3b_processed_page(image_path, page_id, language="Unset", should_stop_check=None):
    """Recognize an already-processed page without preprocessing it again."""
    results = _process_page_info([{"image_path": image_path, "page_id": page_id}],
                                 language, should_stop_check)
    return results[0] if results else None


def _run_preprocessed(processed_paths, double_pages, language, should_stop_check):
    if should_stop_check and should_stop_check():
        return None
    page_info = add_page_identifiers(processed_paths, double_pages)
    return _process_page_info(page_info, language, should_stop_check)


def run_churro3b_single_image(image_path, output_dir, page_num=1, language="Unset",
                             double_pages=False, selected_rotation=0, should_stop_check=None):
    if should_stop_check and should_stop_check():
        return None
    paths = preprocess_single_image(image_path, output_dir, page_num, double_pages, selected_rotation)
    return _run_preprocessed(paths, double_pages, language, should_stop_check)


def run_churro3b_image_folder(folder_path, output_dir, language="Unset",
                             double_pages=False, selected_rotation=0, should_stop_check=None):
    if should_stop_check and should_stop_check():
        return None
    paths = preprocess_image_folder(folder_path, output_dir, double_pages, selected_rotation)
    return _run_preprocessed(paths, double_pages, language, should_stop_check)


def run_churro3b_pdf(pdf_path, output_dir, language="Unset",
                    double_pages=False, selected_rotation=0, should_stop_check=None):
    if should_stop_check and should_stop_check():
        return None
    paths = preprocess_pdf_file(pdf_path, output_dir, double_pages=double_pages,
                               selected_rotation=selected_rotation)
    return _run_preprocessed(paths, double_pages, language, should_stop_check)
