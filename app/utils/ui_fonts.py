"""Load bundled Inter UI fonts and configure QFluentWidgets font stacks.

Bundles static Inter TTF weights (Regular, Medium, SemiBold, Bold) under
``resources/fonts/`` and registers them via ``QFontDatabase.addApplicationFontFromData``
so typography is consistent across Windows, Linux, and macOS without relying on
proprietary Windows fonts (``Segoe UI``) or falling back to ``PingFang SC``.

Native platform UI fonts remain in the fallback list after ``Inter`` so
non-Latin scripts (e.g. Cyrillic, Greek, Arabic, CJK) continue to render via
OS font fallback.
"""

import logging
from pathlib import Path
import platform
import re
import sys

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

from app.utils.resource_path import get_resource_path

logger = logging.getLogger("UIFonts")

_CONFIGURED = False
_BUNDLED_FONT_FILES = (
    "Inter-Regular.ttf",
    "Inter-Medium.ttf",
    "Inter-SemiBold.ttf",
    "Inter-Bold.ttf",
)
_QSS_FONT_LIST_RE = re.compile(
    r"""(['"])Segoe UI\1(?:\s*,\s*(['"])Microsoft YaHei\2)?(?:\s*,\s*(['"])PingFang SC\3)?""",
    re.IGNORECASE,
)


def _load_bundled_inter_families() -> list[str]:
    """Register bundled static Inter TTFs in Qt's font database and return loaded family names."""
    fonts_dir = Path(get_resource_path("resources/fonts"))
    if not fonts_dir.is_dir():
        return []

    loaded_families: list[str] = []
    for filename in _BUNDLED_FONT_FILES:
        font_path = fonts_dir / filename
        if not font_path.is_file():
            continue
        try:
            font_id = QFontDatabase.addApplicationFontFromData(font_path.read_bytes())
        except OSError as exc:
            logger.warning("Failed reading bundled font %s: %s", font_path, exc)
            continue
        if font_id < 0:
            logger.warning("Qt failed to register bundled font %s", font_path)
            continue
        for family in QFontDatabase.applicationFontFamilies(font_id):
            if family and family not in loaded_families:
                loaded_families.append(family)
    return loaded_families


def get_platform_font_families(
    app: QApplication | None = None,
    *,
    bundled_families: list[str] | None = None,
) -> list[str]:
    """Return ordered UI font families (bundled Inter first, then native OS fallbacks)."""
    candidates: list[str] = []
    if bundled_families:
        candidates.extend(bundled_families)

    system = platform.system()
    if system == "Windows":
        candidates.extend(["Segoe UI", "Microsoft YaHei"])
    elif system == "Darwin":
        candidates.extend([".AppleSystemUIFont", "Helvetica Neue", "Arial"])
    else:
        qt_app = app or QApplication.instance()
        if qt_app is not None:
            app_family = qt_app.font().family()
            if app_family and app_family not in ("Segoe UI", "Microsoft YaHei", "PingFang SC"):
                candidates.append(app_family)
        candidates.extend(["Noto Sans", "DejaVu Sans", "Liberation Sans", "Ubuntu", "Sans Serif"])

    deduped: list[str] = []
    for name in candidates:
        if name and name not in deduped:
            deduped.append(name)
    return deduped


def _rewrite_qss_fonts(qss: str, qss_font_stack: str) -> str:
    if "Segoe UI" not in qss and "segoe ui" not in qss.lower():
        return qss
    return _QSS_FONT_LIST_RE.sub(qss_font_stack, qss)


def configure_platform_fonts(app: QApplication | None = None) -> None:
    """Register bundled Inter fonts and patch QFluentWidgets font helpers and QSS loader."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    qt_app = app or QApplication.instance()
    bundled_families = _load_bundled_inter_families()
    families = get_platform_font_families(qt_app, bundled_families=bundled_families)

    # On Windows without bundled Inter, default QFluentWidgets Segoe UI is already native.
    if platform.system() == "Windows" and not bundled_families:
        _CONFIGURED = True
        return

    if qt_app is not None and bundled_families:
        base_font = QFont(qt_app.font())
        base_font.setFamilies(families)
        qt_app.setFont(base_font)

    from qfluentwidgets.common import font as qfont
    from qfluentwidgets.common import style_sheet as qss_mod

    qss_font_stack = ", ".join(f"'{name}'" for name in families)

    original_get_font = qfont.getFont

    def _platform_get_font(fontSize=14, weight=QFont.Normal):
        font = QFont()
        font.setFamilies(families)
        font.setPixelSize(fontSize)
        font.setWeight(weight)
        return font

    qfont.getFont = _platform_get_font
    for name, module in list(sys.modules.items()):
        if name.startswith(("qfluentwidgets", "app.")) and getattr(module, "getFont", None) is original_get_font:
            setattr(module, "getFont", _platform_get_font)

    original_get_qss = qss_mod.getStyleSheetFromFile

    def _platform_get_qss(file):
        return _rewrite_qss_fonts(original_get_qss(file), qss_font_stack)

    qss_mod.getStyleSheetFromFile = _platform_get_qss
    for name, module in list(sys.modules.items()):
        if name.startswith("qfluentwidgets") and getattr(module, "getStyleSheetFromFile", None) is original_get_qss:
            setattr(module, "getStyleSheetFromFile", _platform_get_qss)

    # Patch hardcoded inline QSS font strings outside .qss resource files BEFORE
    # Qt ever sees 'Segoe UI' (avoiding the 65ms missing-font alias lookup).
    try:
        from PySide6.QtWidgets import QLabel
        from qframelesswindow.titlebar import StandardTitleBar

        original_titlebar_init = StandardTitleBar.__init__
        original_qlabel_set_ss = QLabel.setStyleSheet

        def _platform_titlebar_init(self, parent):
            def _intercepted_set_ss(lbl_self, qss_text):
                return original_qlabel_set_ss(lbl_self, _rewrite_qss_fonts(qss_text, qss_font_stack))

            QLabel.setStyleSheet = _intercepted_set_ss
            try:
                original_titlebar_init(self, parent)
            finally:
                QLabel.setStyleSheet = original_qlabel_set_ss

        StandardTitleBar.__init__ = _platform_titlebar_init
    except Exception:
        pass

    try:
        from qfluentwidgets.components.widgets.menu import MenuActionListWidget

        original_menu_list_init = MenuActionListWidget.__init__

        def _platform_menu_list_init(self, parent=None):
            orig_set_ss = self.setStyleSheet

            def _intercepted_menu_ss(qss_text):
                return orig_set_ss(_rewrite_qss_fonts(qss_text, qss_font_stack))

            self.setStyleSheet = _intercepted_menu_ss
            try:
                original_menu_list_init(self, parent)
            finally:
                self.setStyleSheet = orig_set_ss

        MenuActionListWidget.__init__ = _platform_menu_list_init
    except Exception:
        pass

    logger.info("Configured UI fonts: %s", families)
    _CONFIGURED = True
