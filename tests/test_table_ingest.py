import os

import pytest

from src.ingest import load_and_split_pdf
from src.table_ingest import citation_label, split_table_rows


def _esc(s):
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _text(x, y, s, size=10):
    return f"BT /F1 {size} Tf {x} {y} Td ({_esc(s)}) Tj ET\n"


def _line(x0, y0, x1, y1):
    return f"0.5 w {x0} {y0} m {x1} {y1} l S\n"


def _grid(x, y_top, col_w, row_h, rows):
    ncol, nrow = len(rows[0]), len(rows)
    w, h = col_w * ncol, row_h * nrow
    out = ""
    for r in range(nrow + 1):
        out += _line(x, y_top - r * row_h, x + w, y_top - r * row_h)
    for c in range(ncol + 1):
        out += _line(x + c * col_w, y_top, x + c * col_w, y_top - h)
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            out += _text(x + c * col_w + 4, y_top - (r + 1) * row_h + 6, cell)
    return out


def _write_pdf(path, pages):
    body = {}
    page_ids = []
    next_id = 4
    for content in pages:
        pid, cid = next_id, next_id + 1
        next_id += 2
        page_ids.append(pid)
        stream = content.encode("latin-1")
        body[pid] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>"
        ).encode()
        body[cid] = b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
    body[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    body[2] = ("<< /Type /Pages /Kids [" + " ".join(f"{p} 0 R" for p in page_ids) + f"] /Count {len(pages)} >>").encode()
    body[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for i in sorted(body):
        offsets[i] = len(out)
        out += f"{i} 0 obj\n".encode() + body[i] + b"\nendobj\n"
    xref = len(out)
    n = max(body) + 1
    out += f"xref\n0 {n}\n0000000000 65535 f \n".encode()
    for i in range(1, n):
        out += f"{offsets[i]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return str(path)


INVENTORY = [
    ["Item", "Location", "Quantity"],
    ["Oscilloscope", "Bench A", "4"],
    ["Soldering station", "Bench B", "7"],
    ["Thermal camera", "Storage C", "2"],
    ["Power supply", "Bench A", "9"],
]

CALIBRATION = [
    ["Instrument", "Interval", "Last checked"],
    ["Oscilloscope", "12 months", "March"],
    ["Thermal camera", "6 months", "May"],
    ["Power supply", "24 months", "January"],
]


@pytest.fixture
def table_pdf(tmp_path):
    page1 = _text(72, 740, "Quarterly lab equipment report", 14)
    page1 += _text(72, 715, "This page describes the equipment inventory used by the testing laboratory during the year.")
    page1 += _text(72, 660, "Table 1. Equipment inventory")
    page1 += _grid(72, 645, 140, 20, INVENTORY)
    page1 += _text(72, 500, "Counts were checked twice by the lab manager before the report was published.")

    page2 = _text(72, 740, "Calibration schedule for the same instruments, listed with the month of the last check.")
    page2 += _text(72, 700, "Table 2. Calibration schedule")
    page2 += _grid(72, 685, 140, 20, CALIBRATION)
    page2 += _text(72, 560, "The next calibration round is planned for the following spring.")
    return _write_pdf(tmp_path / "lab_report.pdf", [page1, page2])


@pytest.fixture
def prose_pdf(tmp_path):
    page = _text(72, 740, "Lab safety notes", 14)
    for i in range(12):
        page += _text(72, 710 - 16 * i, f"Paragraph line {i + 1} explains a safety rule for the testing laboratory staff.")
    return _write_pdf(tmp_path / "notes.pdf", [page])


def _tables(chunks):
    return [c for c in chunks if c.metadata.get("chunk_type") == "table"]


def test_detects_tables_on_each_page(table_pdf):
    chunks = load_and_split_pdf(table_pdf, table_aware=True)
    tables = _tables(chunks)

    assert [(c.metadata["page"], c.metadata["table_index"]) for c in tables] == [(1, 1), (2, 1)]
    assert "Oscilloscope | Bench A | 4" in tables[0].page_content
    assert "Thermal camera | 6 months | May" in tables[1].page_content


def test_table_chunk_metadata(table_pdf):
    tables = _tables(load_and_split_pdf(table_pdf, table_aware=True))
    meta = tables[0].metadata

    assert meta["source"] == table_pdf
    assert meta["page"] == 1
    assert meta["table_index"] == 1
    assert meta["row_start"] == 1
    assert meta["row_end"] == 5
    assert meta["chunk_type"] == "table"


def test_table_caption_is_kept_with_table(table_pdf):
    tables = _tables(load_and_split_pdf(table_pdf, table_aware=True))
    assert tables[0].page_content.startswith("Table 1. Equipment inventory")


def test_text_outside_tables_is_kept_and_rows_are_not_repeated_as_text(table_pdf):
    chunks = load_and_split_pdf(table_pdf, table_aware=True)
    text = "\n".join(c.page_content for c in chunks if c.metadata.get("chunk_type") == "text")

    assert "Counts were checked twice" in text
    assert "next calibration round" in text
    assert "Soldering station" not in text


def test_default_path_has_no_table_metadata(table_pdf, monkeypatch):
    monkeypatch.delenv("TABLE_AWARE", raising=False)
    chunks = load_and_split_pdf(table_pdf)

    assert chunks
    assert all("chunk_type" not in c.metadata for c in chunks)
    assert all("table_index" not in c.metadata for c in chunks)


def test_env_flag_turns_table_aware_on(table_pdf, monkeypatch):
    monkeypatch.setenv("TABLE_AWARE", "true")
    assert _tables(load_and_split_pdf(table_pdf))

    monkeypatch.setenv("TABLE_AWARE", "false")
    assert not _tables(load_and_split_pdf(table_pdf))


def test_pdf_without_tables_still_chunks_text(prose_pdf):
    chunks = load_and_split_pdf(prose_pdf, table_aware=True)

    assert chunks
    assert not _tables(chunks)
    assert all(c.metadata["page"] == 1 for c in chunks)
    assert "safety rule" in " ".join(c.page_content for c in chunks)


def test_long_table_splits_between_rows_and_repeats_header():
    rows = [(1, ["Item", "Location", "Quantity"])]
    for i in range(2, 32):
        rows.append((i, [f"Instrument number {i}", "Bench A", str(i)]))

    parts = split_table_rows(rows, max_chars=300)

    assert len(parts) > 1
    covered = []
    for text, start, end, repeated in parts:
        lines = text.split("\n")
        body = lines[1:] if repeated else lines
        assert all(len(line) < 300 for line in lines)
        covered.extend(range(start, end + 1))
        if repeated:
            assert lines[0] == "Item | Location | Quantity"
    assert covered == list(range(1, 32))
    assert parts[0][3] is False
    assert all(p[3] for p in parts[1:])


def test_citation_label_includes_table_and_rows():
    meta = {
        "source": "/tmp/uploads/report.pdf",
        "page": 12,
        "chunk_type": "table",
        "table_index": 2,
        "row_start": 4,
        "row_end": 7,
    }
    assert citation_label(meta) == "report.pdf, page 12, table 2, rows 4-7"
    assert citation_label({**meta, "row_end": 4}) == "report.pdf, page 12, table 2, row 4"
    assert citation_label({"source": "report.pdf", "page": 3}) == "report.pdf, page 3"


def test_uploaded_file_table_aware_uses_upload_name(table_pdf):
    class Upload:
        name = "lab_report.pdf"

        def __init__(self, path):
            self._path = path

        def read(self):
            with open(self._path, "rb") as f:
                return f.read()

    chunks = load_and_split_pdf(Upload(table_pdf), table_aware=True)
    assert {c.metadata["source"] for c in chunks} == {"lab_report.pdf"}
    assert os.path.exists(table_pdf)
