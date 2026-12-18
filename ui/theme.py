"""Dark navy modern dashboard theme with blue & cyan accents for Hakz Tool."""

from __future__ import annotations

DARK_STYLESHEET = """
* {
    font-family: "Segoe UI", "Leelawadee UI", "Khmer OS Siemreap", "Noto Sans Khmer", sans-serif;
    font-size: 13px;
    color: #E2E8F0;
}

QMainWindow, QWidget#CentralRoot {
    background-color: #080E1A;
}

QFrame#HeaderBar {
    background-color: #0C1425;
    border-bottom: 1px solid #1E293B;
}

QLabel#AppTitle {
    font-size: 16px;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: 0.3px;
}

QLabel#PageTitle {
    font-size: 20px;
    font-weight: 700;
    color: #F8FAFC;
}

QLabel#PhaseBadge {
    background-color: #0F233F;
    color: #38BDF8;
    border: 1px solid #1D4ED8;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#FfmpegBadgeOk {
    background-color: #0C2A24;
    color: #34D399;
    border: 1px solid #059669;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#FfmpegBadgeWarn {
    background-color: #2E2212;
    color: #FBBF24;
    border: 1px solid #B45309;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}

QFrame#SidebarFrame {
    background-color: #0B1222;
    border-right: 1px solid #1E293B;
}

QPushButton#NavButton {
    background-color: transparent;
    color: #94A3B8;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 9px 12px;
    text-align: left;
    font-weight: 600;
    font-size: 13px;
}

QPushButton#NavButton:hover {
    background-color: #131E35;
    color: #E2E8F0;
    border-color: #1E3A5F;
}

QPushButton#NavButton:checked {
    background-color: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #172E56,
        stop: 1 #0F2942
    );
    color: #38BDF8;
    border: 1px solid #0284C7;
}

QFrame#PanelCard {
    background-color: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 10px;
}

QFrame#SubCard {
    background-color: #131E35;
    border: 1px solid #24324D;
    border-radius: 8px;
}

QFrame#ErrorBanner {
    background-color: #2A1215;
    border: 1px solid #DC2626;
    border-radius: 8px;
}

QLabel#ErrorBannerText {
    color: #FCA5A5;
    font-size: 12px;
    font-weight: 600;
}

QLabel#PanelTitle {
    font-size: 14px;
    font-weight: 700;
    color: #F8FAFC;
}

QLabel#SectionTitle {
    font-size: 11px;
    font-weight: 700;
    color: #38BDF8;
    text-transform: uppercase;
    letter-spacing: 0.7px;
}

QLabel#MutedLabel {
    color: #94A3B8;
    font-size: 12px;
}

QLabel#ValueLabel {
    color: #F1F5F9;
    font-size: 12px;
    font-weight: 600;
}

QLabel#StatValue {
    color: #38BDF8;
    font-size: 19px;
    font-weight: 700;
}

QPushButton {
    background-color: #17233B;
    color: #E2E8F0;
    border: 1px solid #2A3B5B;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #1E2F4F;
    border-color: #38BDF8;
}

QPushButton:pressed {
    background-color: #121C30;
}

QPushButton:disabled {
    background-color: #101829;
    color: #475569;
    border-color: #1E293B;
}

QPushButton#PrimaryButton {
    background-color: #2563EB;
    color: #FFFFFF;
    border: 1px solid #3B82F6;
}

QPushButton#PrimaryButton:hover {
    background-color: #3B82F6;
}

QPushButton#PrimaryButton:pressed {
    background-color: #1D4ED8;
}

QPushButton#PrimaryButton:disabled {
    background-color: #162B52;
    color: #64748B;
    border-color: #1E3A8A;
}

QPushButton#TranscribeButton {
    background-color: #0369A1;
    color: #FFFFFF;
    border: 1px solid #0EA5E9;
}

QPushButton#TranscribeButton:hover {
    background-color: #0284C7;
}

QPushButton#TranscribeButton:disabled {
    background-color: #0E2538;
    color: #64748B;
    border-color: #163B59;
}

QPushButton#TranslateButton {
    background-color: #1D4ED8;
    color: #FFFFFF;
    border: 1px solid #60A5FA;
}

QPushButton#TranslateButton:hover {
    background-color: #2563EB;
}

QPushButton#TranslateButton:disabled {
    background-color: #152447;
    color: #64748B;
    border-color: #1E3363;
}

QPushButton#TtsButton {
    background-color: #0E7490;
    color: #FFFFFF;
    border: 1px solid #22D3EE;
}

QPushButton#TtsButton:hover {
    background-color: #0891B2;
}

QPushButton#TtsButton:disabled {
    background-color: #0D2933;
    color: #64748B;
    border-color: #15404F;
}

QPushButton#ExportButton {
    background-color: #0284C7;
    color: #FFFFFF;
    border: 1px solid #38BDF8;
}

QPushButton#ExportButton:hover {
    background-color: #0EA5E9;
}

QPushButton#ExportButton:disabled {
    background-color: #0E283B;
    color: #64748B;
    border-color: #16405E;
}

QPushButton#RowPreviewButton {
    padding: 2px 8px;
    font-size: 11px;
    min-width: 44px;
    min-height: 22px;
}

QPushButton#InlineButton {
    padding: 5px 10px;
    font-size: 12px;
    min-width: 52px;
}

QComboBox, QLineEdit, QPlainTextEdit, QDoubleSpinBox {
    background-color: #090F1D;
    color: #E2E8F0;
    border: 1px solid #263552;
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 20px;
}

QComboBox:hover, QLineEdit:hover, QPlainTextEdit:hover {
    border-color: #38BDF8;
}

QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus {
    border-color: #0EA5E9;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox QAbstractItemView {
    background-color: #0F172A;
    color: #E2E8F0;
    border: 1px solid #2A3B5B;
    selection-background-color: #1D4ED8;
    outline: 0;
}

QCheckBox {
    spacing: 8px;
    color: #CBD5E1;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #334155;
    background-color: #090F1D;
}

QCheckBox::indicator:checked {
    background-color: #0EA5E9;
    border-color: #38BDF8;
}

QSlider::groove:horizontal {
    height: 6px;
    background-color: #1E293B;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background-color: #0EA5E9;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background-color: #F8FAFC;
    border: 2px solid #0EA5E9;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}

QTableWidget {
    background-color: #0B1222;
    alternate-background-color: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 8px;
    gridline-color: #1A253B;
    selection-background-color: #173566;
    selection-color: #FFFFFF;
    outline: 0;
}

QTableWidget::item {
    padding: 6px 8px;
    border: none;
}

QHeaderView::section {
    background-color: #131E35;
    color: #94A3B8;
    font-weight: 700;
    font-size: 12px;
    padding: 8px 8px;
    border: none;
    border-bottom: 1px solid #24324D;
    border-right: 1px solid #1A253B;
}

QHeaderView::section:last {
    border-right: none;
}

QProgressBar {
    background-color: #090F1D;
    border: 1px solid #24324D;
    border-radius: 6px;
    height: 16px;
    text-align: center;
    color: #F8FAFC;
    font-size: 11px;
    font-weight: 700;
}

QProgressBar::chunk {
    background-color: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #2563EB,
        stop: 1 #06B6D4
    );
    border-radius: 5px;
}

QPlainTextEdit#LogConsole {
    background-color: #060A14;
    color: #CBD5E1;
    border: 1px solid #1E293B;
    border-radius: 8px;
    font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
    font-size: 12px;
    padding: 8px;
}

QSplitter::handle {
    background-color: #162036;
}

QSplitter::handle:horizontal {
    width: 4px;
    margin: 4px 2px;
    border-radius: 2px;
}

QSplitter::handle:vertical {
    height: 4px;
    margin: 2px 4px;
    border-radius: 2px;
}

QSplitter::handle:hover {
    background-color: #0EA5E9;
}

QScrollArea {
    border: none;
    background-color: transparent;
}

QScrollBar:vertical {
    background: #0B1222;
    width: 10px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background: #24324D;
    min-height: 24px;
    border-radius: 5px;
}

QScrollBar::handle:vertical:hover {
    background: #38BDF8;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QScrollBar:horizontal {
    background: #0B1222;
    height: 10px;
    margin: 0;
}

QScrollBar::handle:horizontal {
    background: #24324D;
    min-width: 24px;
    border-radius: 5px;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}
"""
