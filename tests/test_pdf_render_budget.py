"""Real, generated PDFs and bounded geometry probes without model or fixture downloads."""

import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from app.modules import preprocessing as pdf


class PDFRenderBudgetTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="textum-pdf-budget-")))
        self.output = self.root / "output"
        self.enterContext(patch.dict(os.environ, {"TEXTUM_PDF_RENDER_MAX_PIXELS": "10000"}))

    def document(self, sizes, rotation=0):
        path = self.root / "generated.pdf"
        doc = pdfium.PdfDocument.new()
        try:
            for width, height in sizes:
                page = doc.new_page(width, height)
                try:
                    rect = pdfium_c.FPDFPageObj_CreateNewRect(0, 0, float(width), float(height))
                    pdfium_c.FPDFPageObj_SetFillColor(rect, 255, 0, 0, 255)
                    pdfium_c.FPDFPath_SetDrawMode(rect, pdfium_c.FPDF_FILLMODE_WINDING, 0)
                    pdfium_c.FPDFPage_InsertObject(page, rect)
                    pdfium_c.FPDFPage_GenerateContent(page)
                    if rotation:
                        page.set_rotation(rotation)
                finally:
                    page.close()
            doc.save(str(path))
        finally:
            doc.close()
        return str(path)

    def capture(self, path, **kwargs):
        with patch.object(pdf, "preprocess_pdf_pages", side_effect=lambda pages, *args, **kw: pages):
            return pdf.preprocess_pdf_file(path, str(self.output), **kwargs)

    def test_default_and_positive_override(self):
        with patch.dict(os.environ):
            os.environ.pop("TEXTUM_PDF_RENDER_MAX_PIXELS", None)
            self.assertEqual(pdf._pdf_render_budget(), 80_000_000)
        self.assertEqual(pdf._pdf_render_budget(), 10000)

    def test_bad_budget_fails_before_open_or_output_creation(self):
        for value in ("", "garbage", "0", "-1", "1.5", "nan", "inf"):
            with patch.dict(os.environ, {"TEXTUM_PDF_RENDER_MAX_PIXELS": value}), \
                 patch.object(pdf.pdfium, "PdfDocument") as open_pdf:
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    pdf.preprocess_pdf_file("not-read.pdf", str(self.output))
                open_pdf.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_invalid_dpi_fails_before_open(self):
        for dpi in (0, -1, True, 72.5, "500", math.inf, 2**31):
            with patch.object(pdf.pdfium, "PdfDocument") as open_pdf, self.assertRaisesRegex(ValueError, "DPI"):
                pdf.preprocess_pdf_file("not-read.pdf", str(self.output), dpi=dpi)
            open_pdf.assert_not_called()

    def test_normal_page_retains_requested_dpi_rgb_no_alpha(self):
        path = self.document([(36, 36)])
        original = pdfium.PdfPage.render
        calls = []
        def render(page, **kwargs):
            calls.append(kwargs)
            return original(page, **kwargs)
        with patch.object(pdfium.PdfPage, "render", new=render):
            pages = self.capture(path, dpi=144)
        self.assertEqual(pages[0].shape, (72, 72, 3))
        self.assertEqual(calls, [{"scale": 144 / 72.0, "rev_byteorder": True}])
        self.assertGreater(pages[0][36, 36, 0], 200)
        self.assertLess(pages[0][36, 36, 2], 20)

    def test_extreme_page_renders_below_72_dpi_with_actual_hard_bound(self):
        path = self.document([(10000, 10000)])
        pages = self.capture(path, dpi=500)
        self.assertLessEqual(pages[0].shape[0] * pages[0].shape[1], 10000)
        scale = pdf._pdf_render_scale(10000, 10000, 500, 10000)
        self.assertLess(scale * 72, 72)
        default_scale = pdf._pdf_render_scale(10000, 10000, 500, 80_000_000)
        self.assertLessEqual(math.ceil(10000 * default_scale) * math.ceil(10000 * default_scale), 80_000_000)
        self.assertLess(default_scale * 72, 72)

    def test_fractional_geometry_rounding_does_not_exceed_budget(self):
        for size, budget in (((72.01, 72.01), 100), ((100.3, 100.7), 9999), ((13.1, 81.3), 1000)):
            path = self.document([size])
            with patch.dict(os.environ, {"TEXTUM_PDF_RENDER_MAX_PIXELS": str(budget)}):
                page = self.capture(path, dpi=500)[0]
            self.assertGreater(page.size, 0)
            self.assertLessEqual(page.shape[0] * page.shape[1], budget)

    def test_one_pixel_budget_is_supported_when_geometry_allows_it(self):
        path = self.document([(72, 72)])
        with patch.dict(os.environ, {"TEXTUM_PDF_RENDER_MAX_PIXELS": "1"}):
            self.assertEqual(self.capture(path)[0].shape, (1, 1, 3))

    def test_extreme_aspect_ratio_has_bounded_result_or_explicit_error(self):
        for width, height in ((1e9, 1), (1, 1e9)):
            try:
                scale = pdf._pdf_render_scale(width, height, 500, 100)
            except ValueError as err:
                self.assertRegex(str(err), "nonempty raster")
            else:
                px_w = math.ceil(width * scale)
                px_h = math.ceil(height * scale)
                self.assertTrue(0 < px_w * px_h <= 100)

    def test_nonfinite_empty_or_inverted_geometry_never_requests_a_render(self):
        for width, height in ((0, 10), (-1, 10), (math.inf, 10), (math.nan, 10)):
            with self.assertRaisesRegex(ValueError, "invalid or empty"):
                pdf._pdf_render_scale(width, height, 500, 10000)

    def test_huge_finite_metadata_does_not_overflow_area_math(self):
        with self.assertRaisesRegex(ValueError, "coordinate range"):
            pdf._pdf_render_scale(1e30, 1e30, 500, 10000)
        scale = pdf._pdf_render_scale(1e9, 1e9, 500, 10000)
        self.assertTrue(0 < math.ceil(1e9 * scale) * math.ceil(1e9 * scale) <= 10000)
        self.assertEqual(pdf._pdf_render_scale(72, 72, 72, 10**400), 1.0)

    def test_fractional_sizes_and_metadata_rotation_keep_enclosing_bound(self):
        for width, height in ((100.05, 100.2), (82.8, 13.9)):
            scale = pdf._pdf_render_scale(width, height, 500, 1000)
            self.assertTrue(0 < math.ceil(width * scale) * math.ceil(height * scale) <= 1000)
        path = self.document([(180, 72)], rotation=90)
        self.assertLessEqual(np.prod(self.capture(path)[0].shape[:2]), 10000)

    def test_actual_raster_postcondition_rejects_mismatch_before_sample_copy(self):
        bitmap = Mock(width=101, height=101)
        page = Mock()
        page.get_size.return_value = (72.0, 72.0)
        page.render.return_value = bitmap
        doc = Mock()
        doc.__len__ = Mock(return_value=1)
        doc.__getitem__ = Mock(return_value=page)
        with patch.object(pdf.pdfium, "PdfDocument") as open_pdf:
            open_pdf.return_value.__enter__.return_value = doc
            with self.assertRaisesRegex(RuntimeError, "page 1.*violates pixel budget"):
                self.capture("fake.pdf", dpi=72)
            bitmap.to_numpy.assert_not_called()
            bitmap.close.assert_called_once()
            page.close.assert_called_once()

    def test_renderer_errors_keep_page_context_and_original_cause(self):
        path = self.document([(72, 72)])
        error = OSError("renderer failed")
        with patch.object(pdfium.PdfPage, "render", side_effect=error), self.assertRaisesRegex(RuntimeError, "PDF page 1.*renderer failed") as caught:
            self.capture(path)
        self.assertIs(caught.exception.__cause__, error)
        self.assertIn(path, str(caught.exception))

    def test_multiple_pages_keep_order_and_budget_per_page(self):
        path = self.document([(36, 72), (10000, 10000), (72, 36)])
        pages = self.capture(path, dpi=72)
        self.assertEqual(pages[0].shape, (72, 36, 3))
        self.assertEqual(pages[-1].shape, (36, 72, 3))
        self.assertTrue(all(np.prod(page.shape[:2]) <= 10000 for page in pages))

    def test_saved_jpeg_keeps_rgb_colors_and_rotation_options(self):
        path = self.document([(36, 72)])
        def rotate(image, selected_rotation=0):
            self.assertEqual(selected_rotation, 90)
            return np.rot90(image)
        with patch.object(pdf, "correct_orientation_and_skew", side_effect=rotate):
            paths = pdf.preprocess_pdf_file(path, str(self.output), dpi=72, selected_rotation=90)
        self.assertEqual(Path(paths[0]).name, "PAGE1.jpg")
        image = cv2.imread(paths[0])
        self.assertEqual(image.shape, (36, 72, 3))
        self.assertGreater(image[18, 36, 2], 200)  # OpenCV reads BGR.
        self.assertLess(image[18, 36, 0], 20)

    def test_double_page_split_and_page_identifiers_are_retained(self):
        path = self.document([(144, 72)])
        with patch.object(pdf, "correct_orientation_and_skew", side_effect=lambda image, **kw: image), \
             patch.object(pdf, "_split_double_page_in_memory", wraps=pdf._split_double_page_in_memory):
            paths = pdf.preprocess_pdf_file(path, str(self.output), double_pages=True, dpi=72)
        self.assertTrue(all(Path(path).exists() for path in paths))
        info = pdf.add_page_identifiers(paths, double_pages=True)
        self.assertEqual([entry["page_id"] for entry in info], ["1.1", "1.2"])


if __name__ == "__main__":
    unittest.main()
