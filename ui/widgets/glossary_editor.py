"""Glossary Editor widget and dialog for consistent character/location/title/family/term translation."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from database.repository import ProjectRepository
from services.translation.glossary import (
    GLOSSARY_CATEGORIES,
    GlossaryEntry,
    category_label,
    export_glossary_json,
    import_glossary_json,
)


class GlossaryEditorWidget(QWidget):
    """Editable table + form managing Character Names, Locations, Titles, Family & Terms."""

    glossary_changed = Signal()
    log_message = Signal(str, str)

    def __init__(
        self,
        repo: ProjectRepository | None = None,
        project_id: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._repo = repo
        self._project_id = project_id
        self._entries: list[GlossaryEntry] = []
        self._visible_entries: list[GlossaryEntry] = []
        self._build_ui()
        if self._repo is not None:
            self.reload_from_repo()

    def set_context(self, repo: ProjectRepository, project_id: int | None) -> None:
        self._repo = repo
        self._project_id = project_id
        self.reload_from_repo()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # Filter + import/export bar
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        self.filter_category_combo = QComboBox()
        self.filter_category_combo.addItem("All Categories", "")
        for key, label in GLOSSARY_CATEGORIES:
            self.filter_category_combo.addItem(label, key)
        self.filter_category_combo.currentIndexChanged.connect(self._refresh_table)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search Chinese term, Khmer translation, or notes...")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._refresh_table)

        self.import_btn = QPushButton("Import JSON")
        self.import_btn.clicked.connect(self.open_import_dialog)
        self.export_btn = QPushButton("Export JSON")
        self.export_btn.clicked.connect(self.open_export_dialog)

        top_bar.addWidget(self.filter_category_combo)
        top_bar.addWidget(self.search_input, 1)
        top_bar.addWidget(self.import_btn)
        top_bar.addWidget(self.export_btn)
        root.addLayout(top_bar)

        # Add / Edit entry card
        form_card = QFrame()
        form_card.setObjectName("SubCard")
        form_layout = QHBoxLayout(form_card)
        form_layout.setContentsMargins(10, 10, 10, 10)
        form_layout.setSpacing(8)

        self.category_combo = QComboBox()
        for key, label in GLOSSARY_CATEGORIES:
            self.category_combo.addItem(label, key)

        self.source_input = QLineEdit()
        self.source_input.setPlaceholderText("Chinese term (e.g. 林风 / 师兄)")

        self.target_input = QLineEdit()
        self.target_input.setPlaceholderText("Consistent Khmer (e.g. លីន ហ្វឹង / សិស្សច្បង)")

        self.notes_input = QLineEdit()
        self.notes_input.setPlaceholderText("Optional tone/context note")

        self.add_btn = QPushButton("Add / Save Term")
        self.add_btn.setObjectName("PrimaryButton")
        self.add_btn.clicked.connect(self.add_or_update_from_inputs)

        self.delete_btn = QPushButton("Delete Selected")
        self.delete_btn.setEnabled(False)
        self.delete_btn.clicked.connect(self.delete_selected)

        form_layout.addWidget(self.category_combo)
        form_layout.addWidget(self.source_input, 1)
        form_layout.addWidget(self.target_input, 1)
        form_layout.addWidget(self.notes_input, 1)
        form_layout.addWidget(self.add_btn)
        form_layout.addWidget(self.delete_btn)
        root.addWidget(form_card)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Category", "Source Term (Chinese)", "Khmer Translation", "Notes"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        th = self.table.horizontalHeader()
        th.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        th.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        th.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        root.addWidget(self.table, 1)

        self.status_label = QLabel("0 glossary term(s)")
        self.status_label.setObjectName("MutedLabel")
        root.addWidget(self.status_label)

    def entries(self) -> list[GlossaryEntry]:
        return list(self._entries)

    def reload_from_repo(self) -> None:
        if self._repo is None:
            return
        self._entries = self._repo.list_glossary_entries(
            project_id=self._project_id,
            include_global=True,
        )
        self._refresh_table()

    def _refresh_table(self) -> None:
        cat_filter = str(self.filter_category_combo.currentData() or "")
        q = self.search_input.text().strip().lower()

        filtered: list[GlossaryEntry] = []
        for e in self._entries:
            if cat_filter and e.category != cat_filter:
                continue
            if q and (
                q not in e.source_term.lower()
                and q not in e.target_term.lower()
                and q not in e.notes.lower()
            ):
                continue
            filtered.append(e)

        self._visible_entries = filtered
        self.table.setRowCount(len(filtered))
        for row, entry in enumerate(filtered):
            self.table.setItem(row, 0, QTableWidgetItem(category_label(entry.category)))
            self.table.setItem(row, 1, QTableWidgetItem(entry.source_term))
            self.table.setItem(row, 2, QTableWidgetItem(entry.target_term))
            self.table.setItem(row, 3, QTableWidgetItem(entry.notes))
        self.table.resizeRowsToContents()
        self.status_label.setText(f"{len(filtered)} / {len(self._entries)} glossary term(s)")
        self._on_selection_changed()

    def _on_selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        has_sel = len(rows) > 0
        self.delete_btn.setEnabled(has_sel)
        if has_sel:
            idx = rows[0].row()
            if 0 <= idx < len(self._visible_entries):
                entry = self._visible_entries[idx]
                cat_idx = self.category_combo.findData(entry.category)
                if cat_idx >= 0:
                    self.category_combo.setCurrentIndex(cat_idx)
                self.source_input.setText(entry.source_term)
                self.target_input.setText(entry.target_term)
                self.notes_input.setText(entry.notes)

    def add_or_update_from_inputs(self) -> GlossaryEntry | None:
        src = self.source_input.text().strip()
        tgt = self.target_input.text().strip()
        if not src or not tgt:
            QMessageBox.information(
                self,
                "Glossary Entry",
                "Enter both a Chinese/source term and its Khmer translation.",
            )
            return None

        cat = str(self.category_combo.currentData() or "terminology")
        notes = self.notes_input.text().strip()

        existing_id: int | None = None
        for item in self._entries:
            if item.source_term == src and item.category == cat:
                existing_id = item.id
                break

        entry = GlossaryEntry(
            id=existing_id,
            project_id=self._project_id,
            category=cat,
            source_term=src,
            target_term=tgt,
            notes=notes,
        )
        if self._repo is not None:
            saved = self._repo.upsert_glossary_entry(entry)
            self.reload_from_repo()
        else:
            if existing_id is not None:
                self._entries = [e for e in self._entries if not (e.source_term == src and e.category == cat)]
            self._entries.append(entry)
            saved = entry
            self._refresh_table()

        self.source_input.clear()
        self.target_input.clear()
        self.notes_input.clear()
        self.glossary_changed.emit()
        self.log_message.emit(
            "INFO",
            f"Saved glossary term [{category_label(saved.category)}]: '{saved.source_term}' -> '{saved.target_term}'.",
        )
        return saved

    def delete_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        if idx < 0 or idx >= len(self._visible_entries):
            return
        target = self._visible_entries[idx]
        if self._repo is not None and target.id is not None:
            self._repo.delete_glossary_entry(target.id)
            self.reload_from_repo()
        else:
            self._entries.remove(target)
            self._refresh_table()
        self.glossary_changed.emit()

    def open_import_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Glossary JSON",
            "",
            "JSON Files (*.json);;All Files (*.*)",
        )
        if not path:
            return
        try:
            imported = import_glossary_json(path, project_id=self._project_id)
            for item in imported:
                if self._repo is not None:
                    self._repo.upsert_glossary_entry(item)
                else:
                    self._entries.append(item)
            if self._repo is not None:
                self.reload_from_repo()
            else:
                self._refresh_table()
            self.glossary_changed.emit()
            self.log_message.emit("INFO", f"Imported {len(imported)} glossary term(s) from '{path}'.")
        except Exception as exc:
            QMessageBox.warning(self, "Import Glossary Failed", str(exc))

    def open_export_dialog(self) -> None:
        if not self._entries:
            QMessageBox.information(self, "Export Glossary", "No glossary terms to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Glossary JSON",
            "glossary.json",
            "JSON Files (*.json);;All Files (*.*)",
        )
        if not path:
            return
        try:
            export_glossary_json(self._entries, path)
            self.log_message.emit("INFO", f"Exported {len(self._entries)} glossary term(s) to '{path}'.")
        except Exception as exc:
            QMessageBox.warning(self, "Export Glossary Failed", str(exc))


class GlossaryEditorDialog(QDialog):
    """Modal/resizable Glossary Editor dialog accessible from Settings or Subtitle/Translation view."""

    def __init__(
        self,
        repo: ProjectRepository | None = None,
        project_id: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Khmer Translation Glossary Editor")
        self.resize(820, 520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        intro = QLabel(
            "Define consistent Khmer translations for Character Names, Locations, Titles, "
            "Family Relationships, and Special Terminology."
        )
        intro.setObjectName("MutedLabel")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.editor = GlossaryEditorWidget(repo=repo, project_id=project_id, parent=self)
        layout.addWidget(self.editor, 1)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("Done")
        close_btn.setObjectName("PrimaryButton")
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        layout.addLayout(close_row)
