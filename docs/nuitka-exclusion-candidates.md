# Nuitka Exclusion Candidates

Baseline measured from Windows CI run `46739711190` (`nuitka-report.xml`, Nuitka `4.4`, `4,972` compiled Python modules total).

Every candidate below **must be tested** before adding it to `packaging/nuitka-exclusions.txt`. Third-party libraries often import optional submodules eagerly at startup or inside lazy registries, so excluding a child module without testing can break app launch or OCR inference.

## How to Test a Candidate

1. Create a temporary copy of `packaging/nuitka-exclusions.txt` and append the candidate module(s) under test.
2. Run the app through the import blocker so blocked modules raise `ImportError` immediately:
   ```bash
   python scripts/block-imports.py --blocklist /tmp/test-exclusions.txt textum.py
   ```
3. Run the automated test suite with the same blocklist or verify:
   - App launch, Home view, Model Hub view, Job Control view, Settings view, Review view, and Export dialogs
   - PDF preview and PDF preprocessing
   - Actual inference for all supported engines: YOLO + TrOCR, Kosmos-2.5, and Churro3B
4. Only add verified entries to `packaging/nuitka-exclusions.txt` in small batches.

---

## Tier 1: Low Risk, High Payoff (Test First)

| Candidate module(s) | Compiled modules saved | Pulled in by | Notes and what to verify |
| :--- | ---: | :--- | :--- |
| `pygments` | 325 (`263` lexers, `49` styles) | `rich.syntax`, `rich.traceback` | `app/` never imports `pygments`. `rich` is already demoted to bytecode by Nuitka, and `rich` only imports `pygments` for syntax highlighting or rich tracebacks. Test `ultralytics`, `transformers`, and `huggingface_hub` startup and error logging. |
| `polars` | 178 | `ultralytics.engine`, `ultralytics.utils` | Optional dataframe export dependency in `ultralytics`. `app/` never uses `polars`. Test YOLO model load and line/region segmentation inference. |
| `sqlalchemy.dialects.mysql`, `sqlalchemy.dialects.postgresql`, `sqlalchemy.dialects.mssql`, `sqlalchemy.dialects.oracle` | 49 | `sqlalchemy.engine` | Textum only uses SQLite (`sqlalchemy.dialects.sqlite`). Keep `sqlalchemy.dialects.sqlite` and `sqlalchemy.dialects._typing`. Test `JobDB` creation, migration, read, write, and delete. |
| `ultralytics.solutions`, `ultralytics.hub`, `ultralytics.trackers` | 33 | `ultralytics` | Textum only runs YOLO detection/segmentation inference. Verify `from ultralytics import YOLO` and segmentation predictions do not import these submodules. |

**Potential Tier 1 savings:** ~585 compiled C modules (~12% of total).

---

## Tier 2: Medium Risk (Requires Full Model and UI Testing)

| Candidate module(s) | Compiled modules saved | Pulled in by | Notes and what to verify |
| :--- | ---: | :--- | :--- |
| `fontTools` | 204 | `pymupdf.utils` only | Only pulled in by `pymupdf.utils` (used for PDF font subsetting/embedding, which Textum never does). Automatically disappears if PyMuPDF is replaced by `pypdfium2`. If keeping PyMuPDF, verify PDF open, page count, and `get_pixmap()` still work. |
| `transformers.integrations`, `transformers.quantizers`, `transformers.loss`, `transformers.distributed` | 81 | `transformers` | Textum runs inference without quantization backends or distributed training. Verify `AutoProcessor`, `AutoModelForImageTextToText`, `VisionEncoderDecoderModel`, `TrOCRProcessor`, and `Qwen2_5_VLForConditionalGeneration` load cleanly. |
| `scipy.stats`, `scipy.integrate`, `scipy.optimize`, `scipy.interpolate`, `scipy.io`, `scipy.fft`, `scipy.sparse` | ~300 | `qfluentwidgets`, `ultralytics`, `networkx`, `sympy` | `qfluentwidgets.common.image_utils` imports `scipy.ndimage.filters.gaussian_filter`, so **keep `scipy.ndimage` and `scipy._lib`**. `scipy.integrate._lebedev` alone was the #2 slowest module in Python optimization (`27.9s`). Test GUI startup (icons/blur effects), YOLO, and all OCR engines. |
| `sympy.plotting`, `sympy.physics`, `sympy.combinatorics`, `sympy.solvers`, `sympy.tensor`, `sympy.sets` | ~130 | `torch` (`torch.fx` / `symbolic_shapes`) | `torch` imports `sympy.core` and parts of `sympy.polys`/`sympy.functions` internally, so do **not** exclude all of `sympy`. Subpackages like `sympy.plotting` and `sympy.physics` are strong candidates if `import torch` passes. |

**Potential Tier 2 savings:** ~700+ compiled C modules.

---

## Tier 3: High Risk (Often Breaks Startup — Test Isolated)

| Candidate module(s) | Compiled modules saved | Pulled in by | Why it is risky |
| :--- | ---: | :--- | :--- |
| `torch.distributed` | 252 | `torch`, `accelerate`, `huggingface_hub` | `accelerate` and `torch` probe `torch.distributed` availability at import time. Blocking it often raises `ImportError` unless guarded by `try/except ImportError` upstream. |
| `torch._inductor`, `torch._dynamo`, `torch.ao`, `torch._functorch`, `torch._export` | 446 | `torch` internals | `torch/__init__.py` and `torch.nn` reference attributes from `_dynamo`, `_export`, and `ao`. Even with `torch-disable-jit=yes`, blocking these frequently breaks `import torch`. |
| `matplotlib` | 99 | `ultralytics`, `networkx`, `scipy` | `ultralytics` imports `matplotlib.pyplot` in plotting utilities and `packaging/nuitka-common-args.txt` explicitly bundles `matplotlib` distribution metadata. |

---

## Resolved: `pymupdf.mupdf` (and `fontTools`)

PyMuPDF was replaced by `pypdfium2`, which eliminates `module.pymupdf.mupdf.c` (~1.8 million lines of generated C that caused Windows `cc1.exe` OOM crashes) and removes the `204` transitive `fontTools` modules automatically.

## Resolved: `ultralytics`, `polars`, and `matplotlib`

YOLO segmentation was migrated from `ultralytics` to `onnxruntime`, removing `ultralytics`, `ultralytics-thop`, `polars`, `polars-runtime-32`, `matplotlib`, `fonttools`, `contourpy`, `cycler`, `kiwisolver`, and `pyparsing` (over 300 compiled modules across Tier 1 and Tier 3) as well as `--include-distribution-metadata=matplotlib`.
