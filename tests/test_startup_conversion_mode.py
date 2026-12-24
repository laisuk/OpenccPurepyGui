"""Offscreen checks for the startup conversion direction preference."""
import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from mainwindow import MainWindow


class StartupConversionModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.settings_dir = tempfile.TemporaryDirectory()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(
            QSettings.Format.IniFormat, QSettings.Scope.UserScope,
            cls.settings_dir.name,
        )
        cls.app.setOrganizationName("StartupConversionModeTests")
        cls.app.setApplicationName("StartupConversionModeTests")

    @classmethod
    def tearDownClass(cls):
        cls.settings_dir.cleanup()

    def setUp(self):
        QSettings().clear()

    def make_window(self):
        window = MainWindow()
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        return window

    def test_default_direction(self):
        window = self.make_window()
        actions = window.ui.menuStartupConversionMode.actions()
        self.assertEqual(
            [action.text() for action in actions],
            ["Simplified（简） → Traditional（繁）", "Traditional（繁） → Simplified（简）"],
        )
        self.assertEqual([action.isChecked() for action in actions], [True, False])
        self.assertEqual(window.get_current_config(), "s2t")
        self.assertFalse(QSettings().contains("startupConversionMode"))

    def test_save_and_restore_both_directions(self):
        window = self.make_window()
        actions = window.ui.menuStartupConversionMode.actions()
        for index, mode in ((1, "t2s"), (0, "s2t")):
            with self.subTest(mode=mode):
                actions[index].trigger()
                self.assertEqual(QSettings().value("startupConversionMode"), mode)
                restored = self.make_window()
                self.assertEqual(restored.get_current_config(), mode)
                restored_actions = restored.ui.menuStartupConversionMode.actions()
                self.assertEqual(
                    [a.isChecked() for a in restored_actions],
                    [index == 0, index == 1],
                )

    def test_active_mode_changes_do_not_change_startup_preference(self):
        window = self.make_window()
        actions = window.ui.menuStartupConversionMode.actions()
        actions[1].trigger()
        self.assertEqual(window.get_current_config(), "s2t")
        restored = self.make_window()
        restored.ui.rbS2t.click()
        self.assertEqual(restored.get_current_config(), "s2t")
        restored.ui.rbManual.click()
        self.assertTrue(restored.ui.rbManual.isChecked())
        self.assertEqual(QSettings().value("startupConversionMode"), "t2s")
        self.assertTrue(restored.ui.menuStartupConversionMode.actions()[1].isChecked())
        self.assertEqual(self.make_window().get_current_config(), "t2s")

    def test_invalid_preference_falls_back_to_default(self):
        QSettings().setValue("startupConversionMode", "invalid")
        window = self.make_window()
        self.assertEqual(window.get_current_config(), "s2t")
        self.assertTrue(window.ui.menuStartupConversionMode.actions()[0].isChecked())
