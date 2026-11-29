"""Append finished transcript text to the configured output file.

The output-file feature started as plain text only. Word documents need no new
runtime dependency: a .docx is an OPC zip whose main part is WordprocessingML,
so appending a paragraph means reading word/document.xml, inserting a <w:p>
before the closing body tag, and atomically replacing the archive. Anything the
writer cannot parse is reported as DocxError (an OSError) so callers can keep
file output best-effort.
"""

from __future__ import annotations

import threading
import zipfile
from html import escape
from pathlib import Path

#: One lock for every transcript target: push-to-talk, continuous dictation and
#: file transcription may append from different threads, and a .docx append is
#: a read-modify-write of the whole archive.
_WRITE_LOCK = threading.Lock()

_DOCX_SUFFIX = ".docx"
_DOCUMENT_PART = "word/document.xml"
_TEMP_SUFFIX = ".tmp"

_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels"
ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml"
ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1"
Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
Target="word/document.xml"/>
</Relationships>"""

_DOCUMENT_HEAD = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:body>"""

_DOCUMENT_TAIL = """</w:body>
</w:document>"""


class DocxError(OSError):
    """Raised when a .docx cannot be read or safely extended."""

    def __init__(self, *, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def append_text(path: str | Path, text: str) -> None:
    """Append *text* as one line (.txt) or paragraph (.docx).

    Other suffixes keep the original plain-text behaviour. The call is
    serialised across threads and raises OSError when the target cannot be
    written; callers treat file output as best effort.
    """
    target = Path(path)
    with _WRITE_LOCK:
        if target.suffix.lower() != _DOCX_SUFFIX:
            with target.open("a", encoding="utf-8") as handle:
                handle.write(text + "\n")
            return
        try:
            _append_docx(target, text)
        except OSError:
            raise
        except Exception as exc:
            reason = f"无法写入 Word 文档：{target.name}"
            raise DocxError(reason=reason) from exc


def _append_docx(path: Path, text: str) -> None:
    """Append one paragraph, creating the package when the file is new/empty."""
    if not path.exists() or path.stat().st_size == 0:
        _write_new_docx(path, text)
    else:
        _rewrite_docx(path, text)


def _write_new_docx(path: Path, text: str) -> None:
    """Create a minimal package containing the first paragraph."""
    document = _DOCUMENT_HEAD + _paragraph_xml(text) + _DOCUMENT_TAIL
    temp = _temporary_path(path)
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", _CONTENT_TYPES)
            archive.writestr("_rels/.rels", _RELS)
            archive.writestr(_DOCUMENT_PART, document)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _rewrite_docx(path: Path, text: str) -> None:
    """Insert one paragraph into the existing document part, then replace it."""
    try:
        with zipfile.ZipFile(path) as archive:
            entries = [(info, archive.read(info)) for info in archive.infolist()]
    except zipfile.BadZipFile as exc:
        reason = f"不是可识别的 Word 文档：{path.name}"
        raise DocxError(reason=reason) from exc
    index = next(
        (i for i, (info, _) in enumerate(entries) if info.filename == _DOCUMENT_PART),
        None,
    )
    if index is None:
        reason = f"Word 文档缺少正文：{path.name}"
        raise DocxError(reason=reason)
    info, payload = entries[index]
    document = _decode_document(payload, path)
    paragraph = _insert_paragraph(document, text, path)
    entries[index] = (info, paragraph.encode())
    temp = _temporary_path(path)
    try:
        with zipfile.ZipFile(temp, "w") as archive:
            for entry, blob in entries:
                archive.writestr(entry, blob)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _decode_document(payload: bytes, path: Path) -> str:
    """Decode the main part and refuse a package without WordprocessingML."""
    try:
        document = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        reason = f"Word 文档编码不受支持：{path.name}"
        raise DocxError(reason=reason) from exc
    if "xmlns:w=" not in document:
        reason = f"Word 文档缺少 WordprocessingML 命名空间：{path.name}"
        raise DocxError(reason=reason)
    return document


def _insert_paragraph(document: str, text: str, path: Path) -> str:
    """Return *document* with one paragraph inserted before the body close."""
    body_end = document.rfind("</w:body>")
    if body_end < 0:
        reason = f"Word 文档缺少正文结束标记：{path.name}"
        raise DocxError(reason=reason)
    insert_at = body_end
    section = document.rfind("<w:sectPr", 0, body_end)
    if section >= 0:
        # Section properties must stay the last body child. A paragraph-level
        # sectPr (inside pPr) is followed by </w:pPr></w:p>, so it falls through
        # and the new paragraph is appended at the body end instead.
        tail = document[section:body_end].strip()
        if tail.endswith(("</w:sectPr>", "/>")):
            insert_at = section
    return document[:insert_at] + _paragraph_xml(text) + document[insert_at:]


def _paragraph_xml(text: str) -> str:
    """Return one WordprocessingML paragraph, with line breaks inside one run."""
    runs = "<w:br/>".join(
        f'<w:t xml:space="preserve">{escape(line, quote=False)}</w:t>'
        for line in text.split("\n")
    )
    return f"<w:p><w:r>{runs}</w:r></w:p>"


def _temporary_path(path: Path) -> Path:
    return path.with_name(f".{path.name}{_TEMP_SUFFIX}")
