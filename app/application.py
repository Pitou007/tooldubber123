"""PySide6 application wrapper with startup bootstrap and graceful shutdown."""

from __future__ import annotations

import logging
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from app.bootstrap import BootstrapReport, bootstrap_application
from app.version import APP_INTERNAL_NAME, APP_NAME, APP_ORGANIZATION, APP_VERSION
from config.logging_config import shutdown_logging
from config.settings import get_resource_path
from infrastructure.cuda_runtime import register_cuda_dll_directories
from infrastructure.dependencies import verify_application_dependencies
from ui.main_window import MainWindow
from ui.theme import DARK_STYLESHEET


def run_app(argv: list[str] | None = None) -> int:
    """Initialize Hakz Tool foundation, launch MainWindow, and handle clean shutdown."""
    args = list(argv if argv is not None else sys.argv)
    if "--check-deps" in args:
        report = verify_application_dependencies()
        summary_text = report.to_summary_text()
        if "--report-out" in args:
            idx = args.index("--report-out")
            if idx + 1 < len(args):
                out_p = __import__("pathlib").Path(args[idx + 1])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(summary_text, encoding="utf-8")
        try:
            print(summary_text)
        except OSError:
            pass
        return 0 if report.all_core_ready else 2

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication.instance() or QApplication(args)
    app.setApplicationName(APP_INTERNAL_NAME)
    app.setApplicationDisplayName(f"{APP_NAME} v{APP_VERSION}")
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName(APP_ORGANIZATION)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)

    # Discover and register CUDA/cuDNN DLL dirs early so handles stay alive for app lifetime
    register_cuda_dll_directories()

    icon_path = get_resource_path("assets/hakz_tool.ico")
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))

    report: BootstrapReport = bootstrap_application()
    logger = logging.getLogger("hakz_tool.app")

    window = MainWindow(
        check_ffmpeg_on_start=True,
        config_path=report.config.settings_path,
        db_path=report.config.db_path,
        workspaces_root=report.storage_dirs["projects"],
    )

    for warning_msg in report.warnings:
        window.log_panel.append_log("WARN", warning_msg)

    def _on_about_to_quit() -> None:
        logger.info("Hakz Tool shutting down cleanly.")
        shutdown_logging()

    app.aboutToQuit.connect(_on_about_to_quit)
    window.show()
    if "--smoke-exit" in args:
        from PySide6.QtCore import QTimer

        QTimer.singleShot(1200, app.quit)
    return app.exec()
