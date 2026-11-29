"""Output file: plain text appends, Word documents stay valid OPC packages."""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from app.file_output import DocxError, append_text

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _paragraph_texts(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))  # noqa: S314
    return ["".join(paragraph.itertext()) for paragraph in root.iter(f"{_W}p")]


def _make_docx(path: Path, body: str) -> None:
    document = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:body>{body}</w:body></w:document>"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", document)


def test_txt_appends_one_line_per_sentence(tmp_path: Path) -> None:
    path = tmp_path / "transcript.txt"
    append_text(path, "第一句")
    append_text(path, "第二句")
    assert path.read_text(encoding="utf-8") == "第一句\n第二句\n"


def test_docx_is_a_readable_package_with_escaped_text(tmp_path: Path) -> None:
    path = tmp_path / "transcript.docx"
    append_text(path, "你好 & <world>")
    with zipfile.ZipFile(path) as archive:
        assert set(archive.namelist()) == {
            "[Content_Types].xml",
            "_rels/.rels",
            "word/document.xml",
        }
    assert _paragraph_texts(path) == ["你好 & <world>"]


def test_appending_keeps_the_earlier_paragraph(tmp_path: Path) -> None:
    path = tmp_path / "transcript.docx"
    append_text(path, "第一句")
    append_text(path, "第二句")
    assert _paragraph_texts(path) == ["第一句", "第二句"]


def test_newlines_become_word_line_breaks(tmp_path: Path) -> None:
    path = tmp_path / "transcript.docx"
    append_text(path, "第一行\n第二行")
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))  # noqa: S314
    assert len(root.findall(f".//{_W}br")) == 1
    assert _paragraph_texts(path) == ["第一行第二行"]


def test_existing_section_properties_stay_last(tmp_path: Path) -> None:
    path = tmp_path / "word.docx"
    _make_docx(
        path,
        """<w:p><w:r><w:t>旧文</w:t></w:r></w:p>
<w:sectPr><w:pgSz w:w="12240" w:h="15840"/></w:sectPr>""",
    )
    append_text(path, "新文")
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))  # noqa: S314
    body = root.find(f"{_W}body")
    assert body is not None
    assert [child.tag for child in body][-1] == f"{_W}sectPr"
    assert _paragraph_texts(path) == ["旧文", "新文"]


def test_paragraph_section_break_is_not_split(tmp_path: Path) -> None:
    path = tmp_path / "word.docx"
    _make_docx(
        path,
        """<w:p><w:pPr><w:sectPr><w:pgSz w:w="12240"/></w:sectPr></w:pPr></w:p>""",
    )
    append_text(path, "新文")
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))  # noqa: S314
    body = root.find(f"{_W}body")
    assert body is not None
    assert [child.tag for child in body] == [f"{_W}p", f"{_W}p"]
    assert _paragraph_texts(path) == ["", "新文"]


def test_non_zip_docx_raises_and_is_left_untouched(tmp_path: Path) -> None:
    path = tmp_path / "broken.docx"
    path.write_bytes(b"not a zip")
    with pytest.raises(DocxError):
        append_text(path, "x")
    assert path.read_bytes() == b"not a zip"


def test_empty_existing_docx_is_initialised(tmp_path: Path) -> None:
    path = tmp_path / "empty.docx"
    path.write_bytes(b"")
    append_text(path, "hi")
    assert _paragraph_texts(path) == ["hi"]


def test_rewrite_preserves_other_package_parts(tmp_path: Path) -> None:
    path = tmp_path / "word.docx"
    _make_docx(path, "")
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("word/styles.xml", "<styles/>")
    append_text(path, "hi")
    with zipfile.ZipFile(path) as archive:
        assert archive.read("word/styles.xml") == b"<styles/>"
