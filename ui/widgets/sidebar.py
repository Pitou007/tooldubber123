"""Left navigation sidebar with active-page highlighting."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

NAV_ITEMS: list[tuple[str, str]] = [
    ("dashboard", "Dashboard"),
    ("new_project", "New Project"),
    ("video_translator", "Video Translator"),
    ("transcript_editor", "Transcript Editor"),
    ("khmer_voice", "Khmer AI Voice"),
    ("subtitle_editor", "Subtitle Editor"),
    ("video_editor", "Video Editor"),
    ("web_story", "Website Story Translator"),
    ("media_library", "Media Library"),
    ("history", "History"),
    ("settings", "Settings"),
    ("about", "About"),
]


class NavigationSidebar(QFrame):
    """Persistent left navigation sidebar showing all Hakz Tool sections."""

    page_requested = Signal(str)  # page_key

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SidebarFrame")
        self.setFixedWidth(210)
        self._buttons: dict[str, QPushButton] = {}
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 14, 10, 14)
        root.setSpacing(10)

        brand = QLabel("HAKZ TOOL")
        brand.setObjectName("SectionTitle")
        brand.setContentsMargins(6, 0, 6, 4)
        root.addWidget(brand)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        nav_container = QWidget()
        nav_layout = QVBoxLayout(nav_container)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        nav_layout.setSpacing(4)

        for key, label in NAV_ITEMS:
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, k=key: self.page_requested.emit(k))
            self._group.addButton(btn)
            self._buttons[key] = btn
            nav_layout.addWidget(btn)

        nav_layout.addStretch(1)
        scroll.setWidget(nav_container)
        root.addWidget(scroll, 1)

        footer = QLabel("Chinese → Khmer Studio")
        footer.setObjectName("MutedLabel")
        footer.setContentsMargins(6, 4, 6, 0)
        root.addWidget(footer)

        self.set_active_page("dashboard")

    def set_active_page(self, page_key: str) -> None:
        """Highlight the button matching `page_key`."""
        btn = self._buttons.get(page_key)
        if btn is not None:
            btn.setChecked(True)

    def button_for(self, page_key: str) -> QPushButton | None:
        """Return the navigation button for a given page key."""
        return self._buttons.get(page_key)
