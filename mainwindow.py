# This Python file uses the following encoding: utf-8
from __future__ import annotations

import os
import platform
import sys
import time
from pathlib import Path
from typing import Optional, Callable

import PySide6
from PySide6.QtCore import Qt, Slot, QThread, QEvent, QSettings
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QFont,
    QGuiApplication,
    QIcon,
    QKeySequence,
    QMouseEvent,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFontDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from workers.batch_worker import BatchWorker
from widgets.dictionary_widget import DictionaryWidget
from opencc_purepy import DictSlot, OpenCC
from opencc_purepy.utils import CustomDictSpec
from openxml_module.epub_helper import (
    is_epub,
    extract_epub_all_text,
)
from openxml_module.openxml_helper import (
    is_docx,
    is_odt,
    extract_docx_all_text,
    extract_odt_all_text,
)
from pdf_module.pdf_extract_worker import PdfExtractWorker
from pdf_module.pdf_helper import build_progress_bar, extract_pdf_text_core
from pdf_module.reflow_helper import reflow_cjk_paragraphs_core
from helpers.plain_text_encoding import decode_plain_text
from helpers.theme import initialize as initialize_theme, normalize_mode

# Important:
# You need to run the following command to generate the ui_form.py file
#     pyside6-uic form.ui -o ui_form.py, or
#     pyside2-uic form.ui -o ui_form.py
from ui_form import Ui_MainWindow
from helpers.find_replace_dialog import FindReplaceDialog
from helpers.go_to_line import GoToLine


def read_version_file() -> str:
    """
    Read VERSION file from project root or bundled runtime.

    Rules:
    - Ignore empty lines
    - Ignore lines starting with '#'
    - First valid line (after strip) is the version
    - Fallback to "0.0.0" if anything fails
    """
    try:
        # PyInstaller support
        base_path = getattr(sys, "_MEIPASS", None)
        root = (
            Path(base_path)
            if isinstance(base_path, str)
            else Path(__file__).resolve().parent
        )
        version_file = root / "VERSION"

        if not version_file.is_file():
            return "0.0.0"

        with version_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    return line

    except (OSError, UnicodeError):
        pass

    return "0.0.0"


class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.version = QApplication.applicationVersion()
        self._batch_worker = None
        self._batch_thread = None
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self._next_action = QAction('Find Next', self)
        self._next_action.setShortcut(QKeySequence('F3'))
        self._next_action.triggered.connect(lambda: self.navigate_find(False))
        self._previous_action = QAction('Find Previous', self)
        self._previous_action.setShortcut(QKeySequence('Shift+F3'))
        self._previous_action.triggered.connect(lambda: self.navigate_find(True))
        self.addActions([self._next_action, self._previous_action])
        self._find_replace_dialog: FindReplaceDialog | None = None

        self.resize(1000, 700)

        self._current_text_encoding = "utf-8-sig"

        settings = QSettings()

        self._theme = initialize_theme()
        self._theme_group = QActionGroup(self)
        self._theme_group.setExclusive(True)
        for label, theme_mode in (("Follow System", 0), ("Light", 1), ("Dark", 2)):
            action = self.ui.menuTheme.addAction(self.tr(label))
            action.setCheckable(True)
            action.setData(theme_mode)
            self._theme_group.addAction(action)
            action.setChecked(
                theme_mode == normalize_mode(settings.value("theme/themeMode", 0)),
            )
            action.triggered.connect(
                lambda checked=False, t_mode=theme_mode: self._set_theme(t_mode),
            )

        # Startup conversion direction is independent of the active mode.
        startup_mode = settings.value("startupConversionMode", "s2t", type=str)
        if startup_mode not in ("s2t", "t2s"):
            startup_mode = "s2t"
        self._startup_mode_group = QActionGroup(self)
        self._startup_mode_group.setExclusive(True)
        for label, mode in (
                ("Simplified（简） → Traditional（繁）", "s2t"),
                ("Traditional（繁） → Simplified（简）", "t2s"),
        ):
            action = self.ui.menuStartupConversionMode.addAction(self.tr(label))
            action.setCheckable(True)
            action.setData(mode)
            self._startup_mode_group.addAction(action)
            action.setChecked(mode == startup_mode)
            action.triggered.connect(
                lambda checked=False, c_mode=mode: QSettings().setValue(
                    "startupConversionMode", c_mode,
                ),
            )
        if startup_mode == "t2s":
            self.ui.rbT2s.setChecked(True)

        # Editor font
        font_string = settings.value("editor/font", "", type=str)
        if isinstance(font_string, str) and font_string:
            font = QFont()
            if font.fromString(font_string):
                self.ui.tbSource.setFont(font)
                self.ui.tbDestination.setFont(font)

        # Restore and synchronize the gutter on both editors.
        show_line_numbers = bool(
            settings.value("editor/showLineNumbers", False, type=bool),
        )
        self.ui.actionShowLineNumbers.setChecked(show_line_numbers)

        def set_line_numbers_visible(visible):
            self.ui.tbSource.setLineNumbersVisible(visible)
            self.ui.tbDestination.setLineNumbersVisible(visible)
            QSettings().setValue("editor/showLineNumbers", visible)

        self.ui.tbSource.setLineNumbersVisible(show_line_numbers)
        self.ui.tbDestination.setLineNumbersVisible(show_line_numbers)
        self.ui.actionShowLineNumbers.toggled.connect(set_line_numbers_visible)

        # General settings
        self.ui.actionConvertFilename.setChecked(
            bool(settings.value("convertFilename", False, type=bool)),
        )
        self.ui.actionAutoDetectCjkEncoding.setChecked(
            bool(settings.value("autoDetectCjkEncoding", False, type=bool)),
        )

        # PDF settings
        self.ui.actionAddPdfPageHeader.setChecked(
            bool(settings.value("pdf/addPageHeader", False, type=bool)),
        )
        self.ui.actionCompactPdfText.setChecked(
            bool(settings.value("pdf/compactExtractedText", False, type=bool)),
        )
        self.ui.actionAutoReflow.setChecked(
            bool(settings.value("pdf/autoReflowText", True, type=bool)),
        )
        self.ui.actionUsePdfTextExtractWorker.setChecked(
            bool(settings.value("pdf/useTextExtractWorker", True, type=bool)),
        )

        self.ui.lblFilename.installEventFilter(self)
        self.ui.lblFilename.setToolTip(
            "Click to reload the opened text file with another encoding",
        )

        # state
        # self._pdf_thread: QThread | None = None
        self._pdf_thread: Optional[QThread] = None
        self._pdf_worker: Optional[PdfExtractWorker] = None
        self._cancel_button: Optional[QPushButton] = None
        self._cancel_pdf_extraction = None
        self._pdf_sequential_active = False

        # shared Cancel button (hidden by default)
        self._cancel_button = QPushButton("Cancel", self)
        self._cancel_button.setAutoDefault(False)  # type: ignore
        self._cancel_button.setDefault(False)  # type: ignore
        self._cancel_button.setFlat(True)  # type: ignore
        self._cancel_button.setStyleSheet(  # type: ignore
            "QPushButton { padding: 2px 8px; margin: 0px; }",
        )
        self._cancel_button.hide()  # type: ignore
        self._cancel_click_handler = None  # type: Optional[object]
        # self._cancel_pdf_button.clicked.connect(self.on_pdf_cancel_clicked)  #
        # type: ignore
        self.statusBar().addPermanentWidget(self._cancel_button)  # type: ignore

        self.ui.actionConvertFilename.toggled.connect(
            lambda checked: QSettings().setValue(
                "convertFilename", checked,
            ),
        )
        self.ui.actionAutoDetectCjkEncoding.toggled.connect(
            lambda checked: QSettings().setValue(
                "autoDetectCjkEncoding", checked,
            ),
        )
        self.ui.actionAddPdfPageHeader.toggled.connect(
            lambda checked: QSettings().setValue(
                "pdf/addPageHeader", checked,
            ),
        )
        self.ui.actionCompactPdfText.toggled.connect(
            lambda checked: QSettings().setValue(
                "pdf/compactExtractedText", checked,
            ),
        )
        self.ui.actionAutoReflow.toggled.connect(
            lambda checked: QSettings().setValue(
                "pdf/autoReflowText", checked,
            ),
        )
        self.ui.actionUsePdfTextExtractWorker.toggled.connect(
            lambda checked: QSettings().setValue(
                "pdf/useTextExtractWorker", checked,
            ),
        )

        self.ui.tabWidget.setCurrentIndex(0)
        self.ui.btnCopy.clicked.connect(self.btn_copy_click)
        self.ui.btnPaste.clicked.connect(self.btn_paste_click)
        self.ui.btnOpenFile.clicked.connect(self.btn_openfile_click)
        self.ui.btnSaveAs.clicked.connect(self.btn_savefile_click)
        self.ui.btnProcess.clicked.connect(self.btn_process_click)
        self.ui.btnExit.clicked.connect(btn_exit_click)
        self.ui.btnReflow.clicked.connect(self.reflow_cjk_paragraphs)
        self.ui.btnNormCompat.clicked.connect(self.btn_normCompat_clicked)
        self.ui.btnDeTofu.clicked.connect(self.btn_deTofu_clicked)
        self.ui.btnClearTbSource.clicked.connect(self.btn_clear_tb_source_clicked)
        self.ui.btnClearTbDestination.clicked.connect(
            self.btn_clear_tb_destination_clicked,
        )
        self.ui.tbSource.textChanged.connect(self.update_char_count)
        self.ui.rbStd.clicked.connect(self.std_select)
        self.ui.rbHK.clicked.connect(self.zhtw_hk_select)
        self.ui.rbZhTw.clicked.connect(self.zhtw_hk_select)
        # self.ui.tabWidget.currentChanged[int].connect(self.tab_bar_changed)
        self.ui.tabWidget.currentChanged.connect(self.tab_bar_changed)
        # self.ui.cbZhTw.clicked[bool].connect(self.cbzhtw_clicked)
        self.ui.cbZhTw.clicked.connect(self.cbzhtw_clicked)
        self.ui.btnAdd.clicked.connect(self.btn_add_clicked)
        self.ui.btnRemove.clicked.connect(self.btn_remove_clicked)
        self.ui.btnClear.clicked.connect(self.btn_clear_clicked)
        self.ui.btnPreview.clicked.connect(self.btn_preview_clicked)
        self.ui.btnPreviewClear.clicked.connect(self.btn_preview_clear_clicked)
        self.ui.btnOutDir.clicked.connect(self.btn_out_directory_clicked)
        self.ui.cbManual.activated.connect(self.cb_manual_activated)
        self.ui.actionAbout.triggered.connect(self.action_about_triggered)
        self.ui.actionSelectEditorFont.triggered.connect(
            self.action_select_editor_font_triggered,
        )
        self.ui.actionExit.triggered.connect(btn_exit_click)
        self.ui.tbSource.fileDropped.connect(self._on_tb_source_file_dropped)
        self.ui.tbSource.pdfDropped.connect(self._on_tb_source_pdf_dropped)
        self.ui.tbSource.openXmlDropped.connect(self._on_tb_source_non_pdf_dropped)
        self.ui.actionFind.triggered.connect(
            lambda: self.show_find_replace(False),
        )
        self.ui.actionReplace.triggered.connect(
            lambda: self.show_find_replace(True),
        )
        self.ui.actionGoToLine.triggered.connect(self.show_go_to_line)

        self.converter = OpenCC()
        self.dictionary_tab = QWidget(self.ui.tabWidget)
        self.dictionary_tab.setObjectName("tabDictionary")
        dictionary_font = self.ui.tabWidget.font()
        dictionary_font.setPointSize(10)
        self.dictionary_tab.setFont(dictionary_font)
        dictionary_layout = QVBoxLayout(self.dictionary_tab)
        dictionary_layout.setObjectName("dictionaryLayout")
        self.dictionary_widget = DictionaryWidget(
            OpenCC.available_slots(),
            self.dictionary_tab,
        )
        dictionary_layout.addWidget(self.dictionary_widget)
        self.ui.tabWidget.addTab(
            self.dictionary_tab,
            QIcon(":/images/resource/icons8-book-50.png"),
            "Dictionary（字典）",
        )
        self.dictionary_widget.apply_requested.connect(self.apply_custom_dictionaries)

    def apply_custom_dictionaries(self, rows: list) -> None:
        if self._batch_thread is not None:
            self.ui.statusbar.showMessage(
                "Wait until batch conversion has finished before applying "
                "dictionaries.",
            )
            return
        try:
            specs: list[CustomDictSpec] = []
            slots = OpenCC.available_slots()
            for index, row in enumerate(rows, start=1):
                path = row["path"].strip()
                if not path:
                    continue
                if row["slot"] not in slots or row["mode"] not in (
                        "append",
                        "override",
                ):
                    raise ValueError(f"Row {index}: invalid dictionary slot or mode")
                specs.append(
                    CustomDictSpec(
                        slot=DictSlot.parse(row["slot"]),
                        mode=row["mode"],
                        path=path,
                    ),
                )
            candidate = OpenCC.from_dict_files(self.get_current_config(), specs)
        except Exception as error:
            self.ui.statusbar.showMessage(f"Dictionary application failed: {error}")
            QMessageBox.warning(self, "Custom Dictionary", str(error))
            return
        self.converter = candidate
        self.dictionary_widget.set_active_count(len(specs))
        self.ui.statusbar.showMessage(
            f"Custom dictionaries applied ({len(specs)} files)." if specs else
            "Default dictionary restored.",
        )

    def show_cancel_button(self, handler) -> None:
        """Show Cancel button and connect to the given handler (no warnings)."""
        if self._cancel_button is None:
            return

        # Disconnect previous handler if we had one
        if getattr(self, "_cancel_click_handler", None) is not None:
            try:
                self._cancel_button.clicked.disconnect(
                    self._cancel_click_handler,
                )  # type: ignore
            except (TypeError, RuntimeError):
                pass

        self._cancel_click_handler = handler
        self._cancel_button.clicked.connect(handler)  # type: ignore
        self._cancel_button.show()

    def hide_cancel_button(self) -> None:
        """Hide Cancel button and remove current handler (no warnings)."""
        if self._cancel_button is None:
            return

        if getattr(self, "_cancel_click_handler", None) is not None:
            try:
                self._cancel_button.clicked.disconnect(
                    self._cancel_click_handler,
                )  # type: ignore
            except (TypeError, RuntimeError):
                pass
            self._cancel_click_handler = None

        self._cancel_button.hide()

    def disable_process_ui(self):
        """Disable processing controls to prevent re-entry."""
        self.ui.btnProcess.setEnabled(False)
        self.ui.btnReflow.setEnabled(False)  # optional
        # self.ui.tabWidget.setEnabled(False)  # optional — prevents switching tabs
        # mid-process

    def enable_process_ui(self):
        """Re-enable processing controls after batch or PDF task is finished."""
        self.ui.btnProcess.setEnabled(True)
        self.ui.btnReflow.setEnabled(True)
        # self.ui.tabWidget.setEnabled(True)

    # ====== Main Worker ======

    def start_pdf_extraction(self, filename: str) -> None:
        """
        Interactive single-PDF extraction entry point.
        Uses the core wiring and adds UI behavior.
        """
        # Guard: only one PDF extraction at a time in interactive mode
        if self._pdf_thread is not None:
            self.statusBar().showMessage("PDF extraction already in progress.")
            return

        add_header = self.ui.actionAddPdfPageHeader.isChecked()

        # UI-specific bits
        self.ui.btnReflow.setEnabled(False)
        # self._cancel_pdf_button.show()
        self.show_cancel_button(self._on_pdf_cancel_clicked)
        self.disable_process_ui()
        self.statusBar().showMessage("Loading PDF...")

        # Reuse the core
        self.start_pdf_extraction_core(
            filename=filename,
            add_header=add_header,
            on_progress=self._on_pdf_progress,
            on_finished=self._on_pdf_finished,
            on_error=self._on_pdf_error,
        )

    def start_pdf_extraction_core(
        self,
        filename: str,
        add_header: bool,
        on_progress: Callable[[int, int], None],
        on_finished: Callable[[str, str, bool], None],
        on_error: Callable[[str], None],
    ) -> None:
        """
        Core wiring for PDF extraction in a background QThread.

        - No direct UI logic (no statusBar, no buttons).
        - Caller decides which slots to connect.
        - Reusable for both single-file UI and batch processing.
        """
        # Create worker + thread
        self._pdf_thread = QThread(self)
        self._pdf_worker = PdfExtractWorker(filename, add_header)
        self._pdf_worker.moveToThread(self._pdf_thread)  # type: ignore

        # Thread start → worker.run
        self._pdf_thread.started.connect(self._pdf_worker.run)  # type: ignore

        # Connect worker signals → caller-provided handlers
        if on_progress is not None:
            self._pdf_worker.progress.connect(on_progress)  # type: ignore
        if on_finished is not None:
            self._pdf_worker.finished.connect(on_finished)  # type: ignore
        if on_error is not None:
            self._pdf_worker.error.connect(on_error)  # type: ignore

        # Cleanup
        self._pdf_worker.finished.connect(self._pdf_thread.quit)  # type: ignore
        self._pdf_worker.error.connect(self._pdf_thread.quit)  # type: ignore
        self._pdf_thread.finished.connect(self._pdf_worker.deleteLater)  # type: ignore
        self._pdf_thread.finished.connect(self._on_pdf_thread_finished)  # type: ignore

        # Start background thread
        self._pdf_thread.start()  # type: ignore

    @Slot(int, int)
    def _on_pdf_progress(self, current: int, total: int) -> None:
        """
        Called from worker thread via signal: update status bar.
        """
        percent = int(current / total * 100)
        bar = build_progress_bar(current, total, width=10)
        self.statusBar().showMessage(f"Loading PDF {bar}  {percent}%")

    @Slot(str, str, bool)
    def _on_pdf_finished(self, text: str, filename: str, cancelled: bool) -> None:
        """
        Extraction finished (success or canceled). Runs in GUI thread.
        """
        # Hide cancel button if present
        # self._cancel_pdf_button.hide()
        self.enable_process_ui()
        self.hide_cancel_button()
        # Re-enable Reflow button
        self.ui.btnReflow.setEnabled(True)
        if self.ui.actionAutoReflow.isChecked():
            add_page_header = self.ui.actionAddPdfPageHeader.isChecked()
            compact = self.ui.actionCompactPdfText.isChecked()
            text = reflow_cjk_paragraphs_core(
                text,
                add_pdf_page_header=add_page_header,
                compact=compact,
            )
        # Put extracted text into tbSource (even if partially canceled)
        if text:
            self.ui.tbSource.setPlainText(text)

        # stash the original filename (even for PDF)
        self.ui.tbSource.content_filename = filename
        self.detect_source_text_info()

        if cancelled:
            self.statusBar().showMessage("❌ PDF loading cancelled: " + filename)
        else:
            self.statusBar().showMessage(
                f"✅ PDF loaded"
                f"{(' (Auto-Reflowed)' if self.ui.actionAutoReflow.isChecked() else '')}: " + filename,
            )

    @Slot(str)
    def _on_pdf_error(self, message: str) -> None:
        """
        Extraction encountered an error.
        """
        # self._cancel_pdf_button.hide()
        self.enable_process_ui()
        self.hide_cancel_button()
        self.ui.btnReflow.setEnabled(True)
        self.statusBar().showMessage(f"Error loading PDF: {message}")
        # Optional: QMessageBox.critical(self, "PDF Error", message)

    @Slot()
    def _on_pdf_thread_finished(self) -> None:
        """
        Thread finished; clear references so another extraction can be started.
        """
        self._pdf_thread.deleteLater()  # type: ignore
        self._pdf_thread = None
        self._pdf_worker = None

    @Slot(bool)
    def _on_pdf_cancel_clicked(self, _checked: bool = False) -> None:
        """
        Called when the Cancel button in the status bar is clicked.
        Routes the cancel request to either:
        - the PDF worker (async mode), or
        - the sequential extractor (sync mode).
        """
        if self._pdf_worker is not None:
            # Worker mode: queue cancel into worker thread
            self._pdf_worker.request_cancel()
            self.statusBar().showMessage("Cancelling PDF loading (worker)...")

        elif getattr(self, "_pdf_sequential_active", False):
            # Sequential mode: flip the flag checked by extract_pdf_text()
            self._cancel_pdf_extraction = True
            self.statusBar().showMessage("Cancelling PDF loading (sequential)...")

    # ====== Main Worker End ======

    # ====== Batch Processing ======

    def on_batch_progress(self, current: int, total: int) -> None:
        self.ui.statusbar.showMessage(f"Processing {current}/{total}...")

    def on_batch_error(self, msg: str) -> None:
        self.ui.tbPreview.appendPlainText(f"[Error] {msg}")
        self.ui.statusbar.showMessage(msg)
        self.hide_cancel_button()
        self.enable_process_ui()

    def on_batch_finished(self, cancelled: bool) -> None:
        if cancelled:
            self.ui.tbPreview.appendPlainText("❌ Batch cancelled.")
            self.ui.statusbar.showMessage("❌ Batch cancelled.")
        else:
            self.ui.tbPreview.appendPlainText("✅ Batch conversion completed.")
            self.ui.statusbar.showMessage("Batch completed.")
        self.hide_cancel_button()
        self.enable_process_ui()

    def _on_batch_thread_finished(self) -> None:
        self._batch_thread = None
        self._batch_worker = None

    def on_batch_cancel_clicked(self):
        if self._batch_worker is not None:
            self._batch_worker.request_cancel()
            self.ui.statusbar.showMessage("Cancelling batch...")

    # ====== Batch Processing End ======

    def _on_tb_source_file_dropped(self, path: str) -> None:
        if not path:
            self.detect_source_text_info()
            self.statusBar().showMessage("Text contents dropped")
            return

        self._load_file_to_editor(path)

    def _on_tb_source_non_pdf_dropped(self, filename: str) -> None:
        self._load_file_to_editor(filename)

    def _on_tb_source_pdf_dropped(self, filename: str):
        try:
            if self.ui.actionUsePdfTextExtractWorker.isChecked():
                self.start_pdf_extraction(filename)
            else:
                contents = self.extract_pdf_text(filename)
                # Only update the editor + metadata here, but DO NOT override the
                # status bar
                self.ui.tbSource.setPlainText(contents)
                self.ui.tbSource.content_filename = filename
                self.detect_source_text_info()
        except Exception as e:
            QMessageBox.critical(self, "Open Error", f"Failed to open/parse file:\n{e}")

    def action_select_editor_font_triggered(self) -> None:
        ok, font = QFontDialog.getFont(
            self.ui.tbSource.font(),
            self,
            self.tr("Select Editor Font"),
        )

        if not ok:
            return

        self.ui.tbSource.setFont(font)
        self.ui.tbDestination.setFont(font)

        settings = QSettings()
        settings.setValue("editor/font", font.toString())

    def action_about_triggered(self):
        # QMessageBox.about(self, "About", "OpenccPurepyGui version 1.0.0 (c) 2025
        # Laisuk")
        self.show_about()

    def show_about(self) -> None:
        # Import before Qt callbacks run: lazy loading this class from the About action
        # crashes the Nuitka 4.3/Python 3.13 build in OpenccPyo3Gui.
        from about_dialog import AboutDialog, AboutInfo

        details = "\n".join([
            f"Python: {platform.python_version()}",
            f"Qt: {PySide6.__version__}",
            f"Config: {self.get_current_config()}",
            f"PDF Engine: Pdfium (native)",
        ])

        dlg = AboutDialog(
            AboutInfo(
                app_name="OpenccPurepyGui",
                version=self.version,
                author="Laisuk",
                year="2026",
                description="Open Chinese Simplified / Traditional Converter\nPowered "
                            "by OpenCC Pure Python + Pdfium",
                website_url="https://github.com/laisuk/OpenccPurepyGui",
                license_url="https://opensource.org/licenses/MIT",
                details=details,
            ),
            parent=self,
        )
        dlg.exec()

    def tab_bar_changed(self, index: int) -> None:
        self.ui.btnProcess.setEnabled(
            True,
        ) if index < 2 else self.ui.btnProcess.setEnabled(False)
        if index == 0:
            self.ui.btnOpenFile.setEnabled(True)
            self.ui.lblFilename.setVisible(True)
            self.ui.lblFilename.setEnabled(True)
            self.ui.btnSaveAs.setEnabled(True)
            self.ui.cbSaveTarget.setEnabled(True)
        else:
            self.ui.btnOpenFile.setEnabled(False)
            self.ui.lblFilename.setVisible(False)
            self.ui.btnSaveAs.setEnabled(False)
            self.ui.cbSaveTarget.setEnabled(False)

    def update_char_count(self):
        self.ui.lblCharCount.setText(
            f"[ {len(self.ui.tbSource.document().toPlainText()):,} chars ]",
        )

    def detect_source_text_info(self):
        text = self.ui.tbSource.toPlainText()
        if not text:
            return

        text_code = self.converter.zho_check(text)
        if text_code == 1:
            self.ui.lblSourceCode.setText("zh-Hant (繁体)")
            self.ui.rbT2s.setChecked(True)
        elif text_code == 2:
            self.ui.lblSourceCode.setText("zh-Hans (简体)")
            self.ui.rbS2t.setChecked(True)
        else:
            self.ui.lblSourceCode.setText("Non-zh (其它)")

        filename = getattr(self.ui.tbSource, "content_filename", None)
        if isinstance(filename, str):
            base = os.path.basename(filename)
            self.ui.lblFilename.setText(base)
            # self.statusBar().showMessage(f"File: {filename}")

    def extract_pdf_text(self, filename: str) -> str:
        """
        Extracts text from a PDF using the core PDF services.

        - Shows a text-based progress bar in the status bar.
        - Adds a temporary [Cancel] button on the right side.
        - If Cancel is clicked, stops early and returns the pages extracted so far.
        """
        self._pdf_sequential_active = True
        self._cancel_pdf_extraction = False
        self._cancel_button.show()  # type: ignore
        self.ui.btnReflow.setEnabled(False)

        # Track last progress for nicer "canceled at page X/Y" message
        last_page: int = 0
        total_pages: int = 0

        def on_progress(current: int, total: int) -> None:
            nonlocal last_page, total_pages
            last_page, total_pages = current, total
            percent = int(current / total * 100)
            bar = build_progress_bar(current, total, width=20)
            self.statusBar().showMessage(f"Loading PDF {bar}  {percent}%")
            QApplication.processEvents()

        def is_cancelled() -> bool:
            return bool(self._cancel_pdf_extraction)

        try:
            text = extract_pdf_text_core(
                filename,
                add_pdf_page_header=self.ui.actionAddPdfPageHeader.isChecked(),
                on_progress=on_progress,
                is_cancelled=is_cancelled,
            )
            # Decide final status message
            if self._cancel_pdf_extraction:
                if last_page and total_pages:
                    # Normal: canceled after reading some pages
                    self.statusBar().showMessage(
                        f"❌ PDF loading cancelled at page {last_page}/{total_pages} - "
                        f"{filename}.",
                    )
                elif text:
                    # Rare case: partial text but no progress callback fired
                    self.statusBar().showMessage(
                        f"❌ PDF loading cancelled (partial text extracted). ("
                        f"{filename})",
                    )
                else:
                    # Canceled immediately before loading page 1
                    self.statusBar().showMessage(
                        f"❌ PDF loading cancelled - {filename}.",
                    )
            else:
                # Not canceled
                if not text:
                    self.statusBar().showMessage("❌ PDF has no pages.")
                else:
                    self.statusBar().showMessage("✅ PDF loaded successfully.")

            return text
        finally:
            self._pdf_sequential_active = False
            self._cancel_pdf_extraction = False
            self._cancel_button.hide()  # type: ignore
            self.ui.btnReflow.setEnabled(True)

    def reflow_cjk_paragraphs(self) -> None:
        """
        Reflows CJK text extracted from PDFs by merging artificial line breaks
        while preserving intentional paragraph / heading boundaries.

        Behavior
        --------
        - If there is a selection in tbSource, only the selected text is reflowed.
        - If there is no selection, the entire document is reflowed.
        - The change is wrapped in a single edit block, so one Undo restores the
          pre-reflow state.

        Parameters
        ----------
        self.add_pdf_page_header : bool
            If False, try to skip page-break-like blank lines that are not
            preceded by CJK punctuation (i.e., layout gaps between pages).
            If True, keep those gaps.
        self.compact : bool
            If True, join paragraphs with a single newline ("p1\\np2\\np3").
            If False (default), join with blank lines ("p1\\n\\np2\\n\\np3").
        """
        edit = self.ui.tbSource
        cursor = edit.textCursor()
        has_selection = cursor.hasSelection()

        if has_selection:
            src = cursor.selection().toPlainText()
        else:
            src = edit.toPlainText()

        if not src.strip():
            self.statusBar().showMessage("Source text is empty. Nothing to reflow.")
            return

        compact = self.ui.actionCompactPdfText.isChecked()
        add_pdf_page_header = self.ui.actionAddPdfPageHeader.isChecked()

        result = reflow_cjk_paragraphs_core(
            src,
            add_pdf_page_header=add_pdf_page_header,
            compact=compact,
        )

        if has_selection:
            # Save selection info BEFORE replacement
            sel_start = cursor.selectionStart()
            # sel_end = cursor.selectionEnd()

            cursor.beginEditBlock()
            # Replace selected text
            cursor.insertText(result)
            # Re-select the newly inserted text
            cursor.setPosition(sel_start, QTextCursor.MoveMode.MoveAnchor)
            cursor.setPosition(sel_start + len(result), QTextCursor.MoveMode.KeepAnchor)
            cursor.endEditBlock()

            edit.setTextCursor(cursor)
            edit.ensureCursorVisible()
        else:
            # Replace the entire document, also as one undoable step
            doc_cursor = QTextCursor(edit.document())
            doc_cursor.beginEditBlock()
            doc_cursor.select(QTextCursor.SelectionType.Document)
            doc_cursor.insertText(result)
            doc_cursor.endEditBlock()

        self.statusBar().showMessage("Reflow complete (CJK-aware)")

    def btn_normCompat_clicked(self) -> None:
        edit = self.ui.tbSource
        src = edit.toPlainText()

        if not src.strip():
            self.statusBar().showMessage(
                "Source text is empty. Nothing to normalize.",
            )
            return

        result = self.converter.normalize_compat_extended(src)

        if result == src:
            self.statusBar().showMessage(
                "Normalization completed. No changes were needed.",
            )
            return

        cursor = QTextCursor(edit.document())
        cursor.beginEditBlock()
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.insertText(result)
        cursor.endEditBlock()

        self.statusBar().showMessage("Normalization completed.")

    def btn_deTofu_clicked(self) -> None:
        edit = self.ui.tbDestination
        src = edit.toPlainText()

        if not src.strip():
            self.statusBar().showMessage(
                "Destination text is empty. Nothing to fallback.",
            )
            return

        result = self.converter.detofu(src)

        if result == src:
            self.statusBar().showMessage(
                "DeTofu fallback completed. No changes were needed.",
            )
            return

        cursor = QTextCursor(edit.document())
        cursor.beginEditBlock()
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.insertText(result)
        cursor.endEditBlock()

        self.statusBar().showMessage("DeTofu fallback completed.")

    def std_select(self):
        # self.ui.cbZhTw.setCheckState(Qt.CheckState.Unchecked)
        self.ui.cbZhTw.setEnabled(False)

    def zhtw_hk_select(self):
        # self.ui.cbZhTw.setCheckState(Qt.CheckState.Checked)
        self.ui.cbZhTw.setEnabled(True)

    def cbzhtw_clicked(self, status: bool) -> None:
        if status and self.ui.rbStd.isChecked():
            self.ui.rbZhTw.setChecked(True)

    def btn_paste_click(self):
        if not QGuiApplication.clipboard().text():
            self.ui.statusbar.showMessage("Clipboard empty")
            return
        self.ui.tbSource.clear()
        self.ui.tbSource.paste()
        self.ui.tbSource.content_filename = ""
        self.ui.lblFilename.setText("")
        self.detect_source_text_info()
        self.ui.statusbar.showMessage("Clipboard contents pasted to source box")

    def btn_copy_click(self):
        text = self.ui.tbDestination.toPlainText()
        if not text:
            return
        QGuiApplication.clipboard().setText(text)
        self.ui.statusbar.showMessage("Contents copied to clipboard")

    def btn_openfile_click(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Open File",
            "",
            (
                "Text Files (*.txt *.md);;"
                "Word Documents (*.docx);;"
                "OpenDocument Text (*.odt);;"
                "EPUB Books (*.epub);;"
                "PDF Files (*.pdf);;"
                "All Files (*.*)"
            ),
        )

        if not filename:
            return
        self._load_file_to_editor(filename)

    def _load_file_to_editor(self, filename: str) -> None:
        try:
            # =========================================================
            # PDF
            # =========================================================
            if filename.lower().endswith(".pdf"):
                if self.ui.actionUsePdfTextExtractWorker.isChecked():
                    self.start_pdf_extraction(filename)
                else:
                    contents = self.extract_pdf_text(filename)
                    self.ui.tbSource.setPlainText(contents)
                    self.ui.tbSource.content_filename = filename
                    self.detect_source_text_info()
                return

            # =========================================================
            # DOCX (real detection, not only extension)
            # =========================================================
            if is_docx(filename):
                contents = extract_docx_all_text(
                    filename,
                    include_part_headings=False,
                    include_numbering=True,  # switchable
                )
                self._load_text_to_editor(filename, contents)
                return

            # =========================================================
            # ODT (real detection)
            # =========================================================
            if is_odt(filename):
                contents = extract_odt_all_text(filename)
                self._load_text_to_editor(filename, contents)
                return

            # =========================================================
            # EPUB (real detection)
            # =========================================================
            if is_epub(filename):
                contents = extract_epub_all_text(
                    filename,
                    include_part_headings=False,
                    skip_nav_documents=True,
                )
                self._load_text_to_editor(filename, contents)
                return

            # =========================================================
            # TXT fallback
            # =========================================================
            with open(filename, "rb") as f:
                data = f.read()

            contents, encoding = decode_plain_text(data, auto_detect=True)
            self._current_text_encoding = encoding
            self._load_text_to_editor(filename, contents)

        except (OSError, UnicodeError, ValueError) as e:
            QMessageBox.critical(self, "Open Error", f"Failed to open/parse file:\n{e}")

    def _load_text_to_editor(self, filename: str, contents: str) -> None:
        self.ui.tbSource.setPlainText(contents)
        self.ui.tbSource.content_filename = filename
        self.detect_source_text_info()
        self.statusBar().showMessage(f"File: {filename}")

    def get_current_config(self):
        if self.ui.rbManual.isChecked():
            return self.ui.cbManual.currentText().split(' ')[0]

        if self.ui.rbS2t.isChecked():
            if self.ui.rbHK.isChecked():
                return "s2hkp" if self.ui.cbZhTw.isChecked() else "s2hk"

            if self.ui.rbStd.isChecked():
                return "s2t"

            return "s2twp" if self.ui.cbZhTw.isChecked() else "s2tw"

        if self.ui.rbT2s.isChecked():
            if self.ui.rbHK.isChecked():
                return "hk2sp" if self.ui.cbZhTw.isChecked() else "hk2s"

            if self.ui.rbStd.isChecked():
                return "t2s"

            return "tw2sp" if self.ui.cbZhTw.isChecked() else "tw2s"

        return "s2tw"

    def btn_process_click(self) -> None:
        """
        Shell / entry point for the Process button.
        Decides which processing mode to run based on the selected tab.
        """
        config = self.get_current_config()
        is_punctuation = self.ui.cbPunct.isChecked()
        self.converter.set_config(config)

        current_tab = self.ui.tabWidget.currentIndex()
        if current_tab == 0:
            self.main_process(config, is_punctuation)
        elif current_tab == 1:
            self.batch_process(config, is_punctuation)
        else:
            # Just in case more tabs are added in future
            self.ui.statusbar.showMessage("Unsupported tab for processing.")

    def main_process(self, config: str, is_punctuation: bool) -> None:
        """
        Single-text conversion (Tab 0).
        Converts the content of tbSource into tbDestination.
        """
        tbDest = self.ui.tbDestination
        docDest = tbDest.document()

        # destination is display-only: no undo, no history
        if hasattr(tbDest, "setUndoRedoEnabled"):
            tbDest.setUndoRedoEnabled(False)
        docDest.setUndoRedoEnabled(False)

        cursor = self.ui.tbSource.textCursor()
        has_selection = cursor.hasSelection()

        input_text = (
            cursor.selectedText() if has_selection else self.ui.tbSource.document()
            .toPlainText()
        )
        if not input_text:
            self.ui.statusbar.showMessage("Nothing to convert: Empty content.")
            return

        start_time = time.perf_counter()
        converted_text = self.converter.convert(input_text, is_punctuation)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0  # ms

        self.ui.tbDestination.document().setPlainText(converted_text)

        # Update destination language label
        if self.ui.rbManual.isChecked():
            self.ui.lblDestinationCode.setText(self.ui.cbManual.currentText())
        else:
            if "Non" not in self.ui.lblSourceCode.text():
                self.ui.lblDestinationCode.setText(
                    "zh-Hant (繁体)" if self.ui.rbS2t.isChecked() else "zh-Hans (简体)",
                )
            else:
                self.ui.lblDestinationCode.setText(self.ui.lblSourceCode.text())

        self.ui.statusbar.showMessage(
            f"Process completed in {elapsed_ms:.1f} ms ( {config} )",
        )

    def batch_process(self, config: str, is_punctuation: bool) -> None:
        """
        Batch file conversion (Tab 1).
        Starts a BatchWorker in a QThread to process all files in listSource.
        """
        if self.ui.listSource.count() == 0:
            self.ui.statusbar.showMessage("Nothing to convert: Empty file list.")
            return

        out_dir = self.ui.lineEditDir.text()
        if not os.path.exists(out_dir):
            msg = QMessageBox(
                QMessageBox.Icon.Information,
                "Attention",
                "Invalid output directory.",
            )
            msg.setInformativeText(
                "Output directory:\n" + out_dir + "\nnot found.",
            )
            msg.exec()
            self.ui.lineEditDir.setFocus()
            self.ui.statusbar.showMessage("Invalid output directory.")
            return

        out_path = Path(out_dir)

        # Collect file list from ListBox
        files = [
            self.ui.listSource.item(i).text()
            for i in range(self.ui.listSource.count())
        ]

        # Snapshot PDF-related and filename options
        add_header = self.ui.actionAddPdfPageHeader.isChecked()
        auto_reflow = self.ui.actionAutoReflow.isChecked()
        compact = self.ui.actionCompactPdfText.isChecked()
        convert_filename = self.ui.actionConvertFilename.isChecked()

        self.ui.tbPreview.clear()
        self.ui.statusbar.showMessage("Starting batch conversion...")

        self.disable_process_ui()
        self.show_cancel_button(self.on_batch_cancel_clicked)

        # Create thread + worker
        self._batch_thread = QThread(self)
        self._batch_worker = BatchWorker(
            files=files,
            out_dir=out_path,
            converter=self.converter,
            config=config,
            is_punctuation=is_punctuation,
            add_pdf_page_header=add_header,
            auto_reflow_pdf=auto_reflow,
            compact_pdf=compact,
            convert_filename=convert_filename,
            auto_detect_cjk_encoding=self.ui.actionAutoDetectCjkEncoding.isChecked(),
            parent=None,  # worker is thread-owned; no need to parent to MainWindow
        )
        self._batch_worker.moveToThread(self._batch_thread)

        # Connections
        self._batch_thread.started.connect(self._batch_worker.run)  # type: ignore
        self._batch_worker.log.connect(self.ui.tbPreview.appendPlainText)
        self._batch_worker.progress.connect(self.on_batch_progress)
        self._batch_worker.error.connect(self.on_batch_error)
        self._batch_worker.finished.connect(self.on_batch_finished)

        # Cleanup
        self._batch_worker.finished.connect(self._batch_thread.quit)
        self._batch_thread.finished.connect(
            self._batch_worker.deleteLater,
        )  # type: ignore
        self._batch_thread.finished.connect(
            self._on_batch_thread_finished,
        )  # type: ignore

        self._batch_thread.start()

    def btn_savefile_click(self):
        target = self.ui.cbSaveTarget.currentText()
        filename = QFileDialog.getSaveFileName(
            self,
            "Save Text File",
            f"{target}.txt",
            "Text File (*.txt);;All Files (*.*)",
        )

        if not filename[0]:
            return

        with open(filename[0], "w", encoding="utf-8") as f:
            if self.ui.cbSaveTarget.currentIndex() == 0:
                f.write(self.ui.tbSource.toPlainText())
            else:
                f.write(self.ui.tbDestination.toPlainText())
        self.ui.statusbar.showMessage(f"{target} contents saved to {filename[0]}")

    def btn_add_clicked(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Files",
            "",
            "Text Files (*.txt *.md);;"
            "Office Files (*.docx *.xlsx *.pptx *.odt *.ods *.odp *.epub);;"
            "PDF Files (*.pdf);;"
            "All Files (*.*)",
        )
        if files:
            self.display_file_list(files)
            self.ui.statusbar.showMessage("File(s) added.")

    def display_file_list(self, files):
        # 1) Collect existing items
        all_paths = []
        existing = set()

        for i in range(self.ui.listSource.count()):
            path = self.ui.listSource.item(i).text()
            all_paths.append(path)
            existing.add(path)

        # 2) Add new files (deduplicated)
        for file in files:
            if file not in existing:
                all_paths.append(file)
                existing.add(file)

        # 3) Re-group: non-PDF first, PDFs at bottom
        def is_pdf(pth: str) -> bool:
            return pth.lower().endswith(".pdf")

        non_pdfs = [p for p in all_paths if not is_pdf(p)]
        pdfs = [p for p in all_paths if is_pdf(p)]

        # 4) Rebuild the list widget
        self.ui.listSource.clear()
        for path in non_pdfs + pdfs:
            self.ui.listSource.addItem(path)

    def btn_remove_clicked(self):
        selected_items = self.ui.listSource.selectedItems()
        if selected_items:
            for selected_item in selected_items:
                self.ui.listSource.takeItem(self.ui.listSource.row(selected_item))
            self.ui.statusbar.showMessage("File(s) removed.")

    def btn_clear_clicked(self):
        self.ui.listSource.clear()
        self.ui.statusbar.showMessage("File list cleared.")

    def btn_preview_clicked(self):
        selected_items = self.ui.listSource.selectedItems()
        # Initialize contents to a default value
        contents = ""
        if selected_items:
            selected_item = selected_items[0]
            file_path = selected_item.text()
            encoding = None
            try:
                if is_docx(file_path):
                    contents = extract_docx_all_text(file_path)
                elif is_odt(file_path):
                    contents = extract_odt_all_text(file_path)
                elif is_epub(file_path):
                    contents = extract_epub_all_text(file_path)
                else:
                    contents, encoding = decode_plain_text(
                        Path(file_path).read_bytes(),
                        self.ui.actionAutoDetectCjkEncoding.isChecked(),
                    )
                label = (
                    f"File preview ({encoding})"
                    if encoding and self.ui.actionAutoDetectCjkEncoding.isChecked()
                    else "File preview"
                )
                self.ui.statusbar.showMessage(f"{label}: {file_path}")
            except UnicodeError:
                contents = "❌ Not a valid text file"  # Already initialized, but good
                # to explicitly handle for clarity
                self.ui.statusbar.showMessage(f"{file_path}: Not a valid text file.")
            except FileNotFoundError:  # Add this to handle non-existent files
                contents = "❌ File not found"
                self.ui.statusbar.showMessage(f"{file_path}: File not found.")
            except Exception as e:  # Catch other potential errors
                contents = "❌ Error opening file"
                self.ui.statusbar.showMessage(f"Error opening {file_path}: {e}")

        self.ui.tbPreview.setPlainText(contents)

    def btn_out_directory_clicked(self):
        directory = QFileDialog.getExistingDirectory(self, "Select output directory")
        if directory:
            self.ui.lineEditDir.setText(directory)
            self.ui.statusbar.showMessage(f"Output directory set: {directory}")

    def btn_preview_clear_clicked(self):
        self.ui.tbPreview.clear()
        self.ui.statusbar.showMessage("File preview cleared.")

    def btn_clear_tb_source_clicked(self):
        tb = self.ui.tbSource
        tb.clear()
        doc = tb.document()
        doc.clearUndoRedoStacks()  # clear undo history
        doc.setModified(False)  # reset modified flag
        self.ui.lblSourceCode.setText("")
        tb.content_filename = ""
        self.ui.lblFilename.setText("")
        self.ui.statusbar.showMessage("Source contents cleared.")

    def btn_clear_tb_destination_clicked(self):
        tb = self.ui.tbDestination
        tb.clear()
        doc = tb.document()
        doc.clearUndoRedoStacks()
        doc.setModified(False)
        self.ui.lblDestinationCode.setText("")
        self.ui.statusbar.showMessage("Destination contents cleared.")

    def cb_manual_activated(self):
        self.ui.rbManual.setChecked(True)

    # Reload TbSource Text with Encoding

    def eventFilter(self, watched, event):
        if watched is self.ui.lblFilename:
            if (
                    event.type() == QEvent.Type.MouseButtonPress
                    and isinstance(event, QMouseEvent)
                    and event.button() == Qt.MouseButton.LeftButton
            ):
                label = self.ui.lblFilename
                text = label.text()

                if text:
                    rect = label.contentsRect()
                    text_width = label.fontMetrics().horizontalAdvance(text)
                    alignment = label.alignment()

                    if alignment & Qt.AlignmentFlag.AlignRight:
                        text_x = rect.right() - text_width + 1
                    elif alignment & Qt.AlignmentFlag.AlignHCenter:
                        text_x = rect.left() + (rect.width() - text_width) // 2
                    else:
                        text_x = rect.left()

                    if text_x <= event.position().x() < text_x + text_width:
                        self._show_encoding_menu()
                        return True

        return super().eventFilter(watched, event)

    def _show_encoding_menu(self) -> None:
        filename = self.ui.tbSource.content_filename
        if not filename:
            return

        if (
                filename.lower().endswith(".pdf")
                or is_docx(filename)
                or is_odt(filename)
                or is_epub(filename)
        ):
            self.statusBar().showMessage(
                "Encoding selection is only available for plain text files.",
            )
            return

        menu = QMenu(self)

        # Auto-detect is an action, not an encoding state.
        auto_action = menu.addAction("Auto Detect")
        # assert auto_action is not None
        auto_action.triggered.connect(self._auto_detect_current_text_file)

        menu.addSeparator()

        encodings = (
            ("UTF-8", "utf-8-sig"),
            ("GB18030 / GBK", "gb18030"),
            ("Big5 / CP950", "cp950"),
            ("Big5-HKSCS", "big5hkscs"),
            ("Shift-JIS / CP932", "cp932"),
            ("UTF-16 LE", "utf-16le"),
            ("UTF-16 BE", "utf-16be"),
            ("UTF-32 LE", "utf-32le"),
            ("UTF-32 BE", "utf-32be"),
        )

        group = QActionGroup(menu)
        group.setExclusive(True)

        for label, encoding in encodings:
            action = menu.addAction(label)
            assert action is not None

            action.setCheckable(True)
            action.setChecked(encoding == self._current_text_encoding)

            group.addAction(action)

            action.triggered.connect(
                lambda _checked=False, enc=encoding: self._reload_current_text_file(
                    enc,
                ),
            )

        self._encoding_menu = menu

        pos = self.ui.lblFilename.mapToGlobal(
            self.ui.lblFilename.rect().bottomLeft(),
        )
        menu.popup(pos)

    def _auto_detect_current_text_file(self) -> None:
        if self._batch_thread is not None or self._pdf_thread is not None:
            return

        filename = self.ui.tbSource.content_filename
        if not filename:
            return

        try:
            with open(filename, "rb") as f:
                data = f.read()

            contents, encoding = decode_plain_text(data, auto_detect=True)
            self._current_text_encoding = encoding
            self._load_text_to_editor(filename, contents)
            self.statusBar().showMessage(f"Detected text encoding: {encoding}")

        except (OSError, UnicodeError) as ex:
            self.statusBar().showMessage(
                f"Failed to reload file: {ex}",
            )

    def _reload_current_text_file(self, encoding: str) -> None:
        if self._batch_thread is not None or self._pdf_thread is not None:
            return

        filename = self.ui.tbSource.content_filename

        if not filename:
            return

        try:
            with open(filename, "r", encoding=encoding) as f:
                contents = f.read()
            if encoding in ("utf-32le", "utf-32be") and contents.startswith("\ufeff"):
                contents = contents[1:]

            self._current_text_encoding = encoding
            self._load_text_to_editor(filename, contents)

            self.statusBar().showMessage(
                f"Reloaded as {encoding}: {filename}",
            )

        except (OSError, UnicodeError, LookupError) as ex:
            QMessageBox.critical(
                self,
                "Encoding Error",
                f"Failed to reload file using {encoding}:\n{ex}",
            )

    def _set_theme(self, mode: int) -> None:
        QSettings().setValue("theme/themeMode", mode)
        self._theme.apply(mode)

    def show_find_replace(self, replace_mode: bool = False) -> None:
        """Open Find / Replace for the focused editor, defaulting to Source."""
        source = self.ui.tbSource
        destination = self.ui.tbDestination

        if replace_mode:
            editor = source
        elif destination.hasFocus():
            editor = destination
        else:
            editor = source

        if self._find_replace_dialog is None:
            self._find_replace_dialog = FindReplaceDialog(editor, self)
        else:
            self._find_replace_dialog.set_editor(editor)

        self.ui.tabWidget.setCurrentWidget(self.ui.tabMain)
        editor.setFocus()
        self._find_replace_dialog.open_find(replace_mode)

    def navigate_find(self, backward: bool = False) -> None:
        if self._find_replace_dialog is None:
            self.show_find_replace()
        else:
            self._find_replace_dialog.navigate(backward)

    def show_go_to_line(self) -> None:
        """Go to a line in the focused editor, defaulting to Source."""
        editor = (
            self.ui.tbDestination
            if self.ui.tbDestination.hasFocus()
            else self.ui.tbSource
        )

        GoToLine.show(editor, self)


def btn_exit_click():
    QApplication.quit()


if __name__ == "__main__":
    app = QApplication()
    app.setOrganizationName("Laisuk")
    app.setApplicationName("OpenccPurepyGui")
    app.setApplicationVersion(read_version_file())
    initialize_theme()
    widget = MainWindow()
    widget.show()
    sys.exit(app.exec())
