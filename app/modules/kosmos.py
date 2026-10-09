from os import environ, getpid
from typing import List, Dict, Any, Optional
from torch.cuda import is_available as cuda_is_available, empty_cache as cuda_empty_cache
from torch import float16, float32, no_grad, bool as torch_bool
from PIL import Image as PIL_Image
import logging
from threading import Lock
from numbers import Integral
from app.utils.resource_path import get_resource_path
from app.utils.model_lock import acquire_model_lock_with_cancellation
from app.utils.gpu_resource_manager import (
    select_model_device, report_cuda_fault, ensure_device_usable, safe_cuda_cleanup,
    is_cuda_error,
)
from app.utils.log_context import set_page_id, reset_page_id

logger = logging.getLogger("Kosmos")


class _SuppressGenerationMixinWarning(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return "has generative capabilities, as `prepare_inputs_for_generation` is explicitly defined" not in message


# Transformers emits this future deprecation warning from its own logger during Kosmos
# model class inspection. patch out the noise from stdout until it's fixed upstream
logging.getLogger("transformers.modeling_utils").addFilter(_SuppressGenerationMixinWarning())

# global lock to prevent concurrent model loading (prevents meta tensor race condition)
_model_load_lock = Lock()

# disable pytorch jit to prevent source code introspection issues in nuitka builds
environ.setdefault('PYTORCH_JIT', '0')
# suppress tokenizers fork warning: kosmos runs in a QThread (fork of the main process)
# and the tokenizers rust library warns when parallelism was enabled before the fork
environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

## BEGIN patches
# patch for nuitka compiled binary - transformers tries to access source code which isn't available
import inspect
_original_getsource = inspect.getsource
_original_getsourcelines = inspect.getsourcelines
_original_findsource = inspect.findsource

def _patched_getsource(obj):
    try:
        return _original_getsource(obj)
    except OSError:
        # return minimal valid function source when source code isn't available (e.g., in compiled binaries)
        # this needs to be a proper function definition to avoid IndexError in transformers doc.py
        if hasattr(obj, '__name__'):
            return f'def {obj.__name__}():\n    """Compiled function - source not available"""\n    pass'
        else:
            return 'def unknown_function():\n    """Compiled function - source not available"""\n    pass'

def _patched_getsourcelines(obj):
    try:
        return _original_getsourcelines(obj)
    except OSError:
        # return minimal valid function source lines when source code isn't available
        if hasattr(obj, '__name__'):
            lines = [
                f'def {obj.__name__}():\n',
                '    """Compiled function - source not available"""\n',
                '    pass\n'
            ]
        else:
            lines = [
                'def unknown_function():\n',
                '    """Compiled function - source not available"""\n', 
                '    pass\n'
            ]
        return (lines, 1)

def _patched_findsource(obj):
    try:
        return _original_findsource(obj)
    except OSError:
        # return minimal valid function source lines when source code isn't available
        if hasattr(obj, '__name__'):
            lines = [
                f'def {obj.__name__}():\n',
                '    """Compiled function - source not available"""\n',
                '    pass\n'
            ]
        else:
            lines = [
                'def unknown_function():\n',
                '    """Compiled function - source not available"""\n', 
                '    pass\n'
            ]
        return (lines, 1)

# apply patches
inspect.getsource = _patched_getsource
inspect.getsourcelines = _patched_getsourcelines
inspect.findsource = _patched_findsource

# patch torch._sources to prevent jit source parsing issues
try:
    import torch._sources
    _original_parse_def = torch._sources.parse_def
    
    def _patched_parse_def(src):
        try:
            return _original_parse_def(src)
        except (RuntimeError, OSError, SyntaxError) as e:
            # return a minimal ast that won't break jit - just return None to skip
            logger.debug(f"torch._sources.parse_def failed (expected in nuitka build): {e}")
            return None
    
    torch._sources.parse_def = _patched_parse_def
except Exception as e:
    logger.debug(f"could not patch torch._sources: {e}")

## END patches

from transformers import AutoProcessor, Kosmos2_5ForConditionalGeneration
from .postprocessing import post_process_kosmos, apply_language_processing
from .preprocessing import preprocess_single_image, preprocess_image_folder, preprocess_pdf_file, add_page_identifiers

def _load_kosmos_model_and_processor(should_stop_check=None, *, fallback_callback=None, force_cpu=False):
    """load kosmos model fresh for each job"""
    # reduce noisy progress bars during local shard loading
    environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    repo = get_resource_path("resources/models/kosmos-2.5/")

    logger.info("acquiring model load lock...")
    acquired = acquire_model_lock_with_cancellation(_model_load_lock, should_stop_check)
    if not acquired:
        return None  # cancelled while waiting for lock

    try:
        device, _ = select_model_device("kosmos-2.5", fallback_callback, force_cpu=force_cpu)
        dtype = float16 if device == "cuda" else float32
        ensure_device_usable(device)
        logger.info(f"using device: {device} with dtype: {dtype}")
        model = Kosmos2_5ForConditionalGeneration.from_pretrained(
            repo, device_map=device, dtype=dtype, local_files_only=True
        )
        model.eval()  # set to evaluation mode to prevent training-related memory accumulation
        processor = AutoProcessor.from_pretrained(repo, local_files_only=True, use_fast=False)
        logger.info("kosmos model loaded successfully")
        return model, processor, device, dtype
    except Exception as e:
        report_cuda_fault(e)
        raise
    finally:
        _model_load_lock.release()


def _run_ocr_on_image_path(image_path: str, model, processor, device: str, dtype, language: str = "Unset") -> Dict[str, Any]:
    image = None
    try:
        with PIL_Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
        result = _run_ocr_on_pil_image(image, model, processor, device, dtype, language)
        return result
    except Exception as e:
        report_cuda_fault(e)
        logger.error(f"Failed to process image {image_path}: {e}")
        raise
    finally:
        # cleanup pil image to prevent memory leak
        if image is not None:
            image.close()
            del image
            logger.debug("_run_ocr_on_image_path: closed and deleted PIL image")


def _config_value(config, key):
    return config.get(key) if isinstance(config, dict) else getattr(config, key, None)


def _kosmos_generation_budget(model, input_ids):
    shape = input_ids.shape
    if len(shape) != 2 or shape[0] != 1 or shape[1] <= 0:
        raise ValueError("Kosmos input_ids must contain one nonempty token sequence")
    if (hasattr(input_ids, "is_floating_point") and input_ids.is_floating_point()
        or hasattr(input_ids, "is_complex") and input_ids.is_complex()
        or getattr(input_ids, "dtype", None) == torch_bool):
        raise ValueError("Kosmos input_ids must use integer tokens")
    input_len = int(shape[1])
    config = getattr(model, "config", None)
    limit = _config_value(_config_value(config, "text_config"), "max_position_embeddings")
    if limit is None:
        limit = _config_value(config, "max_position_embeddings")
    if limit is None:
        limit = 4096  # Richard's fallback when no context limit is supplied.
    if isinstance(limit, bool) or not isinstance(limit, Integral) or limit <= 0:
        raise ValueError("Kosmos max_position_embeddings must be a positive integer")
    max_positions = int(limit)
    max_new_tokens = max_positions - input_len - 1  # One-token headroom.
    if max_new_tokens <= 1:  # Preserve Richard's effectively-exhausted guard too.
        raise RuntimeError(
            f"Input sequence too long for Kosmos context window: input_len={input_len}, "
            f"max_positions={max_positions}, headroom=1"
        )
    return input_len, max_positions, max_new_tokens


def _get_eos_token_ids(model):
    config = getattr(model, "config", None)
    # generate() uses generation_config first; accepting an overridden model
    # EOS here could incorrectly declare a cap-exhausted sequence complete.
    for owner in (getattr(model, "generation_config", None),
                  _config_value(config, "text_config"), config):
        value = _config_value(owner, "eos_token_id")
        if value is not None:
            values = value if isinstance(value, (list, tuple, set)) else [value]
            return {int(token) for token in values
                    if isinstance(token, Integral) and not isinstance(token, bool) and token >= 0}
    return set()


def _is_likely_truncated(generated_ids, input_len, max_new_tokens, eos_token_ids):
    shape = generated_ids.shape
    if len(shape) != 2 or shape[0] != 1 or shape[1] < input_len:
        raise ValueError("Kosmos generated tokens must contain one sequence including the input prefix")
    if generated_ids.is_floating_point() or generated_ids.is_complex() or generated_ids.dtype == torch_bool:
        raise ValueError("Kosmos generated tokens must use integer token IDs")
    if int(shape[1]) - input_len < max_new_tokens:
        return False
    return int(generated_ids[0, -1].item()) not in eos_token_ids


def _run_ocr_on_pil_image(image: PIL_Image.Image, model, processor, device: str, dtype, language: str = "Unset") -> Dict[str, Any]:
    inputs = None
    generated_ids = None
    generated_text = None
    try:
        ensure_device_usable(device)
        image = image.convert("RGB")
        prompt = "<ocr>"
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        height, width = inputs.pop("height"), inputs.pop("width")
        raw_width, raw_height = image.size
        scale_height = raw_height / height
        scale_width = raw_width / width
        input_len, max_positions, max_new_tokens = _kosmos_generation_budget(model, inputs["input_ids"])
        logger.debug("Kosmos generation budget: input_len=%s, max_positions=%s, max_new_tokens=%s", input_len, max_positions, max_new_tokens)
        ensure_device_usable(device)
        inputs = {k: v.to(device) if v is not None else None for k, v in inputs.items()}
        for key, value in inputs.items():
            if value is not None and hasattr(value, "is_floating_point") and value.is_floating_point():
                inputs[key] = value.to(dtype)

        # Workaround for a bug in transformers' Kosmos2_5TextSinusoidalPositionalEmbedding:
        # the resize guard in forward() computes max_pos using past_key_values_length=0 (hardcoded
        # by the caller), so it never triggers during cached decoding. The actual position IDs are
        # absolute indices into the full sequence and grow past the initial table size of 4098 after
        # ~2044 generated tokens, causing an "index out of range in self" IndexError.
        # Fix: pre-expand the table here to cover prompt length + max_new_tokens before generation.
        _max_seq = input_len + max_new_tokens
        # modify embed positions in place
        _embed_pos = model.text_model.model.embed_positions
        _required_size = _max_seq + _embed_pos.padding_idx + 1
        if _required_size > _embed_pos.weights.size(0):
            ensure_device_usable(device)
            _embed_pos.make_weights(
                _required_size + _embed_pos.offset,
                _embed_pos.embedding_dim,
                _embed_pos.padding_idx,
            )
            logger.debug(f"expanded position embedding table to {_required_size + _embed_pos.offset} entries")

        # disable gradient computation to prevent memory accumulation
        with no_grad():
            ensure_device_usable(device)
            generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        # Support Hugging Face's optional structured generation return too.
        if hasattr(generated_ids, "sequences"):
            generated_ids = generated_ids.sequences
        ensure_device_usable(device)
        eos_ids = _get_eos_token_ids(model)
        if _is_likely_truncated(generated_ids, input_len, max_new_tokens, eos_ids):
            raise RuntimeError(
                "Kosmos generation likely truncated before completion: "
                f"generated_new_tokens={int(generated_ids.shape[1]) - input_len}, "
                f"max_new_tokens={max_new_tokens}, input_len={input_len}, "
                f"max_positions={max_positions}, eos_ids={sorted(eos_ids) if eos_ids else 'unknown'}"
            )
        
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)
        output = post_process_kosmos(generated_text[0], scale_height, scale_width)
        # Apply language-specific processing (unknown word marking)
        output = apply_language_processing(output, language)
        return output
    except Exception as e:
        report_cuda_fault(e)
        logger.error(f"Failed to run OCR on image: {e}")
        raise
    finally:
        # aggressive cleanup of all tensors and intermediate variables
        if inputs is not None:
            for k, v in list(inputs.items()):
                if v is not None:
                    if hasattr(v, 'cpu'):
                        del v
                    inputs[k] = None
            del inputs
        
        if generated_ids is not None:
            del generated_ids
        
        if generated_text is not None:
            del generated_text
        
        # force garbage collection to free memory immediately
        import gc
        gc.collect()
        logger.debug("_run_ocr_on_pil_image: performed garbage collection")
        
        # clear cuda cache if available
        if device == "cuda" and safe_cuda_cleanup(cuda_empty_cache, cuda_is_available):
            logger.debug("_run_ocr_on_pil_image: cleared cuda cache")


def _run_kosmos_page(info, model, processor, device, dtype, language, page_index, total_pages):
    """Keep unrecovered errors out of successful page results; retain causes."""
    page_token = set_page_id(str(info["page_id"]))
    try:
        logger.info(f"page OCR started: {info['image_path']}")
        result = _run_ocr_on_image_path(info["image_path"], model, processor, device, dtype, language)
        if result.get("error"):
            raise RuntimeError(str(result["error"]))
        result["page_id"] = info["page_id"]
        result["image_path"] = info["image_path"]
        logger.info(f"page OCR finished ({len(result.get('lines') or [])} line(s))")
        return result
    except Exception as error:
        report_cuda_fault(error)
        raise RuntimeError(
            f"Kosmos page {page_index}/{total_pages} page_id={info['page_id']} "
            f"path={info['image_path']} failed: {error}"
        ) from error
    finally:
        reset_page_id(page_token)


class _KosmosJobModel:
    """Single owner so failed GPU references cannot survive in caller aliases."""

    def __init__(self, should_stop_check):
        self.should_stop_check = should_stop_check
        self.model = self.processor = None
        self.device = None
        self.dtype = None

    def load(self, *, force_cpu=False):
        loaded = _load_kosmos_model_and_processor(self.should_stop_check, force_cpu=force_cpu)
        if loaded is None:
            return False
        self.model, self.processor, self.device, self.dtype = loaded
        return True

    def stopped(self):
        return bool(self.should_stop_check and self.should_stop_check())

    def page(self, info, language, page_index, total_pages):
        try:
            result = _run_kosmos_page(info, self.model, self.processor, self.device,
                                      self.dtype, language, page_index, total_pages)
        except Exception as error:
            report_cuda_fault(error)
            if self.device != "cuda" or not is_cuda_error(error):
                raise
            reason = str(error) or type(error).__name__
            logger.warning("Retrying Kosmos page on CPU: %s", reason)
        else:
            return result

        # Outside the handler: release exception frames and failed GPU allocations
        # before loading the replacement. Never transfer/reuse a faulted model.
        self.model = self.processor = None
        import gc
        gc.collect()
        safe_cuda_cleanup(cuda_empty_cache, cuda_is_available)
        if self.stopped():
            return None
        try:
            if not self.load(force_cpu=True) or self.stopped():
                return None
            result = _run_kosmos_page(info, self.model, self.processor, self.device,
                                      self.dtype, language, page_index, total_pages)
        except Exception as error:
            report_cuda_fault(error)
            if self.stopped():
                return None
            raise RuntimeError(f"{reason}; CPU retry failed: {error}") from error
        if self.stopped():
            return None
        result["ocr_diagnostics"] = {
            "engine": "kosmos-2.5", "status": "processed",
            "output_kind": "full_transcription",
            "recovery_events": [{"kind": "cpu_retry", "reason": reason,
                                 "device": "cpu", "succeeded": True}],
        }
        return result

    def empty_cuda_cache(self):
        if self.device == "cuda":
            safe_cuda_cleanup(cuda_empty_cache, cuda_is_available)

    def close(self):
        try:
            cleanup_kosmos_model(self.model, self.processor, device=self.device)
        finally:
            self.model = self.processor = None
            import gc
            gc.collect()


def run_kosmos_single_image(image_path: str, output_dir: str, page_num: int = 1, language: str = "Unset", double_pages: bool = False, selected_rotation: int = 0, should_stop_check=None) -> Optional[List[Dict[str, Any]]]:
    owner = _KosmosJobModel(should_stop_check)
    if not owner.load():
        return None  # cancelled while waiting for lock
    
    try:
        # preprocess the image (split if double pages)
        processed_paths = preprocess_single_image(image_path, output_dir, page_num, double_pages, selected_rotation)
        
        # add page identifiers
        page_info = add_page_identifiers(processed_paths, double_pages)
        
        # run ocr on all processed images (1-2 images if double_pages)
        results = []
        for i, info in enumerate(page_info, start=1):
            if should_stop_check and should_stop_check():
                logger.info("kosmos page processing cancelled")
                break
            result = owner.page(info, language, i, len(page_info))
            if result is None:
                return None
            results.append(result)
        
        return results
    finally:
        # always cleanup model
        owner.close()


def run_kosmos_image_folder(folder_path: str, output_dir: str, language: str = "Unset", double_pages: bool = False, selected_rotation: int = 0, should_stop_check=None) -> Optional[List[Dict[str, Any]]]:
    owner = _KosmosJobModel(should_stop_check)
    if not owner.load():
        return None  # cancelled while waiting for lock
    
    try:
        # preprocess all images (split if double pages)
        processed_paths = preprocess_image_folder(folder_path, output_dir, double_pages, selected_rotation)
        
        # add page identifiers
        page_info = add_page_identifiers(processed_paths, double_pages)
        
        # run ocr on all processed images
        results = []
        import gc
        import psutil
        process = psutil.Process(getpid())
        
        # track object counts to detect leaks
        initial_obj_count = len(gc.get_objects())
        logger.debug(f"run_kosmos_image_folder: starting with {initial_obj_count} python objects")
        
        for i, info in enumerate(page_info, start=1):
            if should_stop_check and should_stop_check():
                logger.info("kosmos page processing cancelled")
                break

            mem_before = process.memory_info().rss / 1024 / 1024  # MB
            logger.debug(f"run_kosmos_image_folder: running ocr on image {i}/{len(page_info)}: {info['image_path']} (RAM: {mem_before:.1f}MB)")
            result = owner.page(info, language, i, len(page_info))
            if result is None:
                return None
            results.append(result)
            
            mem_after = process.memory_info().rss / 1024 / 1024  # MB
            logger.debug(f"run_kosmos_image_folder: completed image {i}, RAM: {mem_after:.1f}MB (delta: +{mem_after-mem_before:.1f}MB)")
            
            # light cleanup after every image
            gc.collect()
            
            # aggressive cleanup every 5 images to prevent memory buildup
            if i % 5 == 0:
                mem_before_cleanup = process.memory_info().rss / 1024 / 1024
                obj_count = len(gc.get_objects())
                logger.debug(f"run_kosmos_image_folder: cleaning up memory after processing {i} images (RAM: {mem_before_cleanup:.1f}MB, objects: {obj_count})")
                
                # clear model caches if they exist
                if hasattr(owner.model, 'clear_cache'):
                    safe_cuda_cleanup(owner.model.clear_cache, lambda: True)
                
                # force model to release any cached computations
                owner.empty_cuda_cache()
                
                gc.collect()
                
                owner.empty_cuda_cache()
                
                mem_after_cleanup = process.memory_info().rss / 1024 / 1024
                obj_count_after = len(gc.get_objects())
                logger.debug(f"run_kosmos_image_folder: cleanup freed {mem_before_cleanup - mem_after_cleanup:.1f}MB, now at {mem_after_cleanup:.1f}MB, objects: {obj_count_after} (+{obj_count_after - initial_obj_count})")
        
        final_obj_count = len(gc.get_objects())
        final_mem = process.memory_info().rss / 1024 / 1024
        logger.debug(f"run_kosmos_image_folder: finished, RAM: {final_mem:.1f}MB, objects: {final_obj_count} (+{final_obj_count - initial_obj_count} from start)")
        
        return results
    finally:
        # always cleanup model
        owner.close()


def run_kosmos_pdf(pdf_path: str, output_dir: str, language: str = "Unset", double_pages: bool = False, selected_rotation: int = 0, should_stop_check=None) -> Optional[List[Dict[str, Any]]]:
    owner = _KosmosJobModel(should_stop_check)
    if not owner.load():
        return None  # cancelled while waiting for lock
    
    try:
        # preprocess pdf file (extract and split if double pages)
        processed_paths = preprocess_pdf_file(
            pdf_path,
            output_dir,
            double_pages=double_pages,
            selected_rotation=selected_rotation,
        )
        
        # add page identifiers
        page_info = add_page_identifiers(processed_paths, double_pages)
        
        # run ocr on all processed images
        results = []
        import gc
        import psutil
        import os
        process = psutil.Process(getpid())
        
        # track object counts to detect leaks
        initial_obj_count = len(gc.get_objects())
        logger.debug(f"run_kosmos_pdf: starting with {initial_obj_count} python objects")
        
        for i, info in enumerate(page_info, start=1):
            if should_stop_check and should_stop_check():
                logger.info("kosmos page processing cancelled")
                break

            mem_before = process.memory_info().rss / 1024 / 1024  # MB
            logger.debug(f"run_kosmos_pdf: running ocr on image {i}/{len(page_info)}: {info['image_path']} (RAM: {mem_before:.1f}MB)")
            result = owner.page(info, language, i, len(page_info))
            if result is None:
                return None
            results.append(result)
        
            mem_after = process.memory_info().rss / 1024 / 1024  # MB
            logger.debug(f"run_kosmos_pdf: completed image {i}, RAM: {mem_after:.1f}MB (delta: +{mem_after-mem_before:.1f}MB)")
            
            # light cleanup after every image - clear model internal state
            if hasattr(owner.model, 'clear_cache'):
                safe_cuda_cleanup(owner.model.clear_cache, lambda: True)
            # clear past_key_values cache if model keeps them
            if hasattr(owner.model, 'past_key_values'):
                owner.model.past_key_values = None
            
            gc.collect()
            
            # aggressive cleanup every 5 images to prevent memory buildup
            if i % 5 == 0:
                mem_before_cleanup = process.memory_info().rss / 1024 / 1024
                obj_count = len(gc.get_objects())
                logger.debug(f"run_kosmos_pdf: cleaning up memory after processing {i} images (RAM: {mem_before_cleanup:.1f}MB, objects: {obj_count})")
                
                # force model to release any cached computations
                owner.empty_cuda_cache()
                
                gc.collect()
                
                owner.empty_cuda_cache()
                
                mem_after_cleanup = process.memory_info().rss / 1024 / 1024
                obj_count_after = len(gc.get_objects())
                logger.debug(f"run_kosmos_pdf: cleanup freed {mem_before_cleanup - mem_after_cleanup:.1f}MB, now at {mem_after_cleanup:.1f}MB, objects: {obj_count_after} (+{obj_count_after - initial_obj_count})")
        
        final_obj_count = len(gc.get_objects())
        final_mem = process.memory_info().rss / 1024 / 1024
        logger.debug(f"run_kosmos_pdf: finished, RAM: {final_mem:.1f}MB, objects: {final_obj_count} (+{final_obj_count - initial_obj_count} from start)")
        
        return results
    finally:
        # always cleanup model
        owner.close()

def cleanup_kosmos_model(model, processor, *, device=None) -> None:
    """completely cleanup model and processor from memory"""
    logger.info("cleaning up kosmos model...")
    
    # aggressively delete model
    if model is not None:
        try:
            # clear model internal state first
            if hasattr(model, 'past_key_values'):
                model.past_key_values = None
            if hasattr(model, '_past'):
                model._past = None
            
            # move to CPU only if on CUDA to free GPU memory
            if device != "cpu":
                safe_cuda_cleanup(lambda: model.to('cpu'), cuda_is_available)
            
            del model
        except Exception as e:
            report_cuda_fault(e)
            logger.warning(f"error during model cleanup: {e}")
    
    # delete processor
    if processor is not None:
        try:
            del processor
        except Exception as e:
            logger.warning(f"error during processor cleanup: {e}")
    
    # aggressive garbage collection
    import gc
    gc.collect()
    
    # clear cuda cache if available
    if device != "cpu":
        safe_cuda_cleanup(cuda_empty_cache, cuda_is_available)
        
    logger.info("kosmos model cleaned up successfully")
