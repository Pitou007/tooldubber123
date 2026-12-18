"""Document importer for TXT, DOCX, PDF, and EPUB story/script files."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from bs4 import BeautifulSoup

from core.models import Segment, SegmentStatus

SUPPORTED_DOCUMENT_EXTENSIONS = {".txt", ".docx", ".pdf", ".epub"}
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?\.；;])\s*|\n+")


@dataclass(slots=True)
class DocumentImportResult:
    """Extracted text and segmented lines from an imported document."""

    file_path: str
    file_name: str
    file_type: str
    title: str
    raw_text: str
    segments: list[Segment]


def _read_txt_with_encoding_fallback(path: Path) -> str:
    raw_bytes = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "big5", "utf-16"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _read_docx(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    parts: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)
    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(row_cells))
    return "\n".join(parts)


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise PermissionError(
            f"PDF '{path.name}' is encrypted/password-protected. Only unlocked PDFs are supported."
        )
    pages_text: list[str] = []
    for page in reader.pages:
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages_text.append(extracted)
    return "\n\n".join(pages_text)


def _read_epub(path: Path) -> tuple[str, str]:
    """Parse EPUB chapters in OPF spine order using stdlib zipfile/XML + BeautifulSoup."""
    with zipfile.ZipFile(path, "r") as zf:
        if "META-INF/container.xml" not in zf.namelist():
            raise ValueError(f"Invalid EPUB archive (missing container.xml): {path.name}")

        container_xml = ET.fromstring(zf.read("META-INF/container.xml"))
        rootfile_el = container_xml.find(".//{*}rootfile")
        if rootfile_el is None or not rootfile_el.attrib.get("full-path"):
            raise ValueError(f"Invalid EPUB container.xml (missing OPF rootfile): {path.name}")

        opf_rel = rootfile_el.attrib["full-path"]
        opf_dir = PurePosixPath(opf_rel).parent
        opf_root = ET.fromstring(zf.read(opf_rel))

        title_el = opf_root.find(".//{*}metadata/{*}title")
        title = title_el.text.strip() if title_el is not None and title_el.text else path.stem

        manifest: dict[str, str] = {}
        for item in opf_root.findall(".//{*}manifest/{*}item"):
            item_id = item.attrib.get("id", "")
            href = item.attrib.get("href", "")
            if item_id and href:
                manifest[item_id] = href

        spine_ids = [
            ref.attrib.get("idref", "")
            for ref in opf_root.findall(".//{*}spine/{*}itemref")
            if ref.attrib.get("idref")
        ]

        chapters: list[str] = []
        for idref in spine_ids:
            href = manifest.get(idref)
            if not href:
                continue
            member_path = str((opf_dir / href).as_posix()) if str(opf_dir) != "." else href
            if member_path not in zf.namelist():
                continue
            html_bytes = zf.read(member_path)
            soup = BeautifulSoup(html_bytes, "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            text = "\n".join(
                line.strip() for line in soup.get_text("\n").splitlines() if line.strip()
            )
            if text:
                chapters.append(text)

    return title, "\n\n".join(chapters)


def split_story_to_segments(text: str, max_chars_per_segment: int = 120) -> list[Segment]:
    """Split story/script text into timed segments for translation and Khmer narration."""
    cleaned = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    raw_chunks = [c.strip() for c in _SENTENCE_SPLIT_RE.split(cleaned) if c.strip()]
    lines: list[str] = []
    for chunk in raw_chunks:
        if len(chunk) <= max_chars_per_segment:
            lines.append(chunk)
        else:
            for start in range(0, len(chunk), max_chars_per_segment):
                part = chunk[start : start + max_chars_per_segment].strip()
                if part:
                    lines.append(part)

    segments: list[Segment] = []
    cursor = 0.0
    for idx, line in enumerate(lines, start=1):
        # Estimate reading/speaking duration: ~6 CJK chars/sec or ~14 Latin chars/sec, clamped 1.8s..8.0s
        cjk_count = sum(1 for ch in line if "\u4e00" <= ch <= "\u9fff")
        rate = 5.5 if cjk_count > len(line) * 0.3 else 13.0
        duration = round(min(8.0, max(1.8, len(line) / rate)), 2)
        start_sec = round(cursor, 3)
        end_sec = round(cursor + duration, 3)
        cursor = end_sec + 0.15
        segments.append(
            Segment(
                index=idx,
                start_seconds=start_sec,
                end_seconds=end_sec,
                original_text=line,
                khmer_text="",
                status=SegmentStatus.TRANSCRIBED,
            )
        )
    return segments


def import_document(file_path: str) -> DocumentImportResult:
    """Import TXT, DOCX, PDF, or EPUB content and return segmented text."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document file not found: {file_path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise ValueError(
            f"Unsupported document type '{ext}'. Supported: TXT, DOCX, PDF, EPUB."
        )

    title = path.stem
    if ext == ".txt":
        raw_text = _read_txt_with_encoding_fallback(path)
    elif ext == ".docx":
        raw_text = _read_docx(path)
    elif ext == ".pdf":
        raw_text = _read_pdf(path)
    else:
        title, raw_text = _read_epub(path)

    raw_text = raw_text.strip()
    if not raw_text:
        raise ValueError(f"No readable text was found in '{path.name}'.")

    segments = split_story_to_segments(raw_text)
    return DocumentImportResult(
        file_path=str(path),
        file_name=path.name,
        file_type=ext.lstrip(".").upper(),
        title=title,
        raw_text=raw_text,
        segments=segments,
    )
