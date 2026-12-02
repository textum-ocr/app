# Nuitka Exclusion Candidates

Baseline measured from Windows CI run `46739711190` (`nuitka-report.xml`, Nuitka `4.4`, `4,972` compiled Python modules total).

Every candidate below was tested in isolated subprocesses using a `sys.meta_path` filter that mirrors Nuitka `--nofollow-import-to` semantics (`importlib.util.find_spec` returns `None` and `import` raises `ModuleNotFoundError`), exercising UI startup (`PySide6` + `qfluentwidgets`), SQLite `JobDB`, PDF/image preprocessing (`pypdfium2`, `cv2`, `PIL`), ONNX YOLO inference, `torch`/`transformers`/`accelerate` imports, and the full 611-test unit suite.

---

## Applied to `packaging/nuitka-exclusions.txt` (Verified Safe)

| Excluded module(s) | Tier | Estimated compiled modules saved | Verification result |
| :--- | :--- | ---: | :--- |
| `pygments` | Tier 1 | 325 | Passed isolated probe + full 611-test suite |
| `sqlalchemy.dialects.mssql`, `sqlalchemy.dialects.mysql`, `sqlalchemy.dialects.oracle`, `sqlalchemy.dialects.postgresql` | Tier 1 | 49 | Passed isolated probe + SQLite `JobDB` + full 611-test suite |
| `scipy.integrate` | Tier 2 | ~55 | Passed isolated probe + full 611-test suite (removes `scipy.integrate._lebedev`, previously 27.9s in Nuitka optimization) |
| `scipy.interpolate` | Tier 2 | ~45 | Passed isolated probe + full 611-test suite |
| `scipy.io` | Tier 2 | ~40 | Passed isolated probe + full 611-test suite |
| `scipy.stats` | Tier 2 | ~120 | Passed isolated probe + full 611-test suite |
| `sympy.combinatorics` | Tier 2 | ~25 | Passed isolated probe + full 611-test suite |
| `sympy.physics` | Tier 2 | ~70 | Passed isolated probe + full 611-test suite |

**Total newly excluded:** ~730 compiled modules on top of the ~500+ modules already eliminated by removing `pymupdf` (`fontTools`) and `ultralytics` (`polars`, `matplotlib`).

---

## Rejected (Do Not Exclude — Verified to Break Imports)

| Candidate module(s) | Tier | Observed failure when blocked |
| :--- | :--- | :--- |
| `transformers.integrations`, `transformers.quantizers`, `transformers.loss`, `transformers.distributed` | Tier 2 | Breaks `transformers.AutoProcessor` lazy import resolution |
| `scipy.optimize`, `scipy.fft`, `scipy.sparse` | Tier 2 | Breaks `transformers` / `scipy.ndimage` transitive imports |
| `sympy.plotting`, `sympy.solvers`, `sympy.tensor`, `sympy.sets` | Tier 2 | Breaks `torch` (`symbolic_shapes`) / `transformers` transitive imports |
| `torch.distributed` | Tier 3 | `torch.utils.data.dataloader` imports `torch.distributed` unconditionally |
| `torch._inductor`, `torch._dynamo` | Tier 3 | Breaks `transformers.AutoProcessor` / `torch` internal imports |
| `torch.ao` | Tier 3 | `torch/__init__.py` imports `from torch import ao` unconditionally |
| `torch._functorch` | Tier 3 | `torch.autograd.function` imports `torch._functorch` unconditionally |
| `torch._export` | Tier 3 | `torch.export.decomp_utils` imports `torch._export.utils` unconditionally |

---

## Resolved via Dependency Replacement

- **`pymupdf.mupdf` and `fontTools`:** PyMuPDF was replaced by `pypdfium2`, eliminating `module.pymupdf.mupdf.c` (~1.8 million lines of generated C that caused Windows `cc1.exe` OOM crashes) and removing the `204` transitive `fontTools` modules automatically.
- **`ultralytics`, `polars`, and `matplotlib`:** YOLO segmentation was migrated from `ultralytics` to `onnxruntime`, removing `ultralytics`, `ultralytics-thop`, `polars`, `polars-runtime-32`, `matplotlib`, `fonttools`, `contourpy`, `cycler`, `kiwisolver`, and `pyparsing` (over 300 compiled modules) as well as `--include-distribution-metadata=matplotlib`.
