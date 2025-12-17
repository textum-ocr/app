import json
import os
import re
from typing import Any, List
from PySide6.QtGui import QTextDocument
from PySide6.QtPrintSupport import QPrinter


def load_and_parse_json_export_data(json_path: str) -> list[list[str]] | None:
    """
    returns list of pages where each page is a list of text lines
    returns None if file doesn't exist or parsing fails
    """
    if not json_path or not os.path.exists(json_path):
        return None
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return _convert_data_to_pages_lines(data)
    except Exception:
        return None


def _convert_data_to_pages_lines(data: Any) -> list[list[str]]:
    """convert various json data formats to standardized pages_lines format"""
    pages_lines = []
    
    if isinstance(data, list):
        # multi-page format - each item is a page
        for item in data:
            lines = item.get('text', []) if isinstance(item, dict) else []
            if isinstance(lines, list):
                pages_lines.append([str(x) for x in lines])
            else:
                pages_lines.append([str(lines)])
    elif isinstance(data, dict):
        # single page format
        lines = data.get('text', [])
        if isinstance(lines, list):
            pages_lines = [[str(x) for x in lines]]
        else:
            pages_lines = [[str(lines)]]
    else:
        # fallback - treat as single line
        pages_lines = [[str(data)]]
    
    return pages_lines


def convert_review_pages_to_export_data(pages: list[dict], current_editor_lines: list[str], current_page_index: int) -> list[list[str]]:
    """
    convert review window pages data to export format
    handles mixing current editor content with saved page data
    """
    pages_lines = []
    for idx, page in enumerate(pages):
        if idx == current_page_index:
            # use current editor content for the active page
            pages_lines.append(list(current_editor_lines))
        else:
            # use saved page data for other pages
            lines = page.get("text", [])
            pages_lines.append(list(lines) if isinstance(lines, list) else [str(lines)])
    return pages_lines


def export_pages_data(pages_lines: list[list[str]], path: str, fmt: str, include_markers: bool = False) -> tuple[bool, str]:
    """
    export pages data to file
    returns (success: bool, message: str)
    """
    try:
        # process marker removal if requested
        processed_pages = pages_lines
        if not include_markers:
            processed_pages = [[_remove_unknown_markers(line) for line in page] for page in pages_lines]
        
        export_all_pages(processed_pages, path, fmt)
        return True, f"exported to: {path}"
    except Exception as e:
        return False, str(e)


def export_single_page_data(lines: list[str], path: str, fmt: str, include_markers: bool = False) -> tuple[bool, str]:
    """
    export single page data to file  
    returns (success: bool, message: str)
    """
    try:
        # process marker removal if requested
        processed_lines = lines
        if not include_markers:
            processed_lines = [_remove_unknown_markers(line) for line in lines]
        
        export_single_page(processed_lines, path, fmt)
        return True, f"exported current page to:\n{path}"
    except Exception as e:
        return False, f"could not export current page:\n{e}"


def _remove_unknown_markers(text: str) -> str:
    """
    remove unknown word markers (==word==) from text
    this reverses the postprocessing.py marker addition
    """
    # remove ==word== markers, keeping just the word
    return re.sub(r'==([^=]+)==', r'\1', text)


# === Core Export Functions ===

def _ensure_extension(path: str, desired_ext: str) -> str:
    """ensure file path has the correct extension"""
    root, ext = os.path.splitext(path)
    if ext.lower() != f".{desired_ext.lower()}":
        return f"{path}.{desired_ext}" if not ext else f"{root}.{desired_ext}"
    return path


def _write_txt(lines: List[str], output_path: str):
    """write lines to text file"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _write_docx_single(lines: List[str], output_path: str):
    try:
        from docx import Document  # python-docx
    except Exception as e:
        raise RuntimeError("python-docx is required for Word export, it could not be found.") from e
    doc = Document()
    for line in lines:
        doc.add_paragraph(line)
    doc.save(output_path)


def _write_docx_all(pages_lines: List[List[str]], output_path: str):
    try:
        from docx import Document  # python-docx
    except Exception as e:
        raise RuntimeError("python-docx is required for Word export, it could not be found.") from e
    doc = Document()
    for idx, lines in enumerate(pages_lines, start=1):
        if idx > 1:
            doc.add_page_break()
        doc.add_heading(f"Page {idx}", level=1)
        for line in lines:
            doc.add_paragraph(line)
    doc.save(output_path)


def _write_pdf_from_text(text: str, output_path: str):
    """write text to pdf file using qt printer"""
    printer = QPrinter(QPrinter.HighResolution)
    printer.setOutputFormat(QPrinter.PdfFormat)
    printer.setOutputFileName(output_path)
    doc = QTextDocument()
    # set plain text to keep it utf-8 and simple
    doc.setPlainText(text)
    # PySide uses print_ for methods named 'print'
    doc.print_(printer)


def _lines_to_text(lines: List[str]) -> str:
    return "\n".join(lines)


def export_single_page(lines: List[str], output_path: str, fmt: str):
    fmt = (fmt or "").lower().strip().lstrip(".")
    if fmt not in {"txt", "docx", "pdf"}:
        # infer from extension
        _, ext = os.path.splitext(output_path)
        fmt = ext.lower().lstrip(".")
    if fmt == "txt":
        output_path = _ensure_extension(output_path, "txt")
        _write_txt(lines, output_path)
    elif fmt == "docx":
        output_path = _ensure_extension(output_path, "docx")
        _write_docx_single(lines, output_path)
    elif fmt == "pdf":
        output_path = _ensure_extension(output_path, "pdf")
        text = _lines_to_text(lines)
        _write_pdf_from_text(text, output_path)
    else:
        raise ValueError(f"unsupported export format: {fmt}")


def export_all_pages(pages_lines: List[List[str]], output_path: str, fmt: str):
    fmt = (fmt or "").lower().strip().lstrip(".")
    if fmt not in {"txt", "docx", "pdf"}:
        _, ext = os.path.splitext(output_path)
        fmt = ext.lower().lstrip(".")
    if fmt == "txt":
        output_path = _ensure_extension(output_path, "txt")
        combined: List[str] = []
        for idx, lines in enumerate(pages_lines, start=1):
            if idx > 1:
                combined.append("")
            combined.append(f"===== Page {idx} =====")
            combined.extend(lines)
        _write_txt(combined, output_path)
    elif fmt == "docx":
        output_path = _ensure_extension(output_path, "docx")
        _write_docx_all(pages_lines, output_path)
    elif fmt == "pdf":
        output_path = _ensure_extension(output_path, "pdf")
        combined: List[str] = []
        for idx, lines in enumerate(pages_lines, start=1):
            if idx > 1:
                combined.append("")
            combined.append(f"===== Page {idx} =====\n")
            combined.extend(lines)
        text = "\n".join(combined)
        _write_pdf_from_text(text, output_path)
    else:
        raise ValueError(f"unsupported export format: {fmt}")
