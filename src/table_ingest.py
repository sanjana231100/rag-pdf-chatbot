"""
Table-aware PDF ingestion.

Used only when table-aware ingestion is turned on (TABLE_AWARE=true or
table_aware=True). pdfplumber finds tables on each page. Text outside the
tables is split with the same 500/50 splitter as the default path. Each table
becomes its own chunk, written as one line per row with cells joined by " | ",
so rows are not cut in the middle. A table that is too long for one chunk is
split between rows, and the header row is repeated at the top of each part.

Table chunks carry source, page, table_index (1-based, per page, top to
bottom), row_start and row_end. Row numbers count the table's non-empty rows
from 1, including the header row. Text chunks carry source and page, plus
chunk_type "text".
"""

import os
import re

import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

TABLE_CHUNK_CHARS = 800
MIN_TABLE_ROWS = 2
MIN_TABLE_COLS = 2
MIN_FILLED_CELLS = 4

_WS = re.compile(r"\s+")


def table_aware_enabled():
    return os.getenv("TABLE_AWARE", "false").strip().lower() in ("1", "true", "yes", "on")


def _clean(cell):
    if cell is None:
        return ""
    return _WS.sub(" ", cell).strip()


def _inside(inner, outer, tol=2):
    return (
        inner[0] >= outer[0] - tol
        and inner[1] >= outer[1] - tol
        and inner[2] <= outer[2] + tol
        and inner[3] <= outer[3] + tol
    )


def _clean_rows(raw_rows):
    """Drop empty columns and empty rows. Return (row_number, cells) pairs, 1-based."""
    rows = [[_clean(c) for c in row] for row in raw_rows]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    keep_cols = [c for c in range(width) if any(r[c] for r in rows)]
    out = []
    number = 0
    for r in rows:
        cells = [r[c] for c in keep_cols]
        if not any(cells):
            continue
        number += 1
        out.append((number, cells))
    return out


def detect_tables(page):
    """
    Return tables on a pdfplumber page as dicts with bbox and cleaned rows.
    Tables nested inside another detected table are dropped. Detections with
    fewer than 2 rows, fewer than 2 columns, or fewer than 4 filled cells are
    treated as false positives (rules, boxes, figure frames).
    """
    found = []
    for t in page.find_tables():
        found.append((tuple(t.bbox), t.extract()))

    kept = []
    for i, (bbox, raw) in enumerate(found):
        nested = any(
            j != i and _inside(bbox, other) and (other[2] - other[0]) * (other[3] - other[1]) > (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            for j, (other, _) in enumerate(found)
        )
        if nested:
            continue
        rows = _clean_rows(raw)
        if len(rows) < MIN_TABLE_ROWS:
            continue
        ncols = max(len(cells) for _, cells in rows)
        filled = sum(1 for _, cells in rows for c in cells if c)
        if ncols < MIN_TABLE_COLS or filled < MIN_FILLED_CELLS:
            continue
        kept.append({"bbox": bbox, "rows": rows})

    kept.sort(key=lambda t: (round(t["bbox"][1]), t["bbox"][0]))
    return kept


def format_row(cells):
    return " | ".join(c for c in cells if c)


def _looks_like_header(cells):
    filled = [c for c in cells if c]
    if len(filled) < 2:
        return False
    return all(len(c) <= 60 for c in filled)


def split_table_rows(rows, max_chars=TABLE_CHUNK_CHARS):
    """
    Split cleaned rows into groups that fit in max_chars. Returns a list of
    (text, row_start, row_end, header_repeated). The header is the first row
    when it looks like column labels, and it is repeated on later parts.
    """
    lines = [(n, format_row(cells)) for n, cells in rows]
    full = "\n".join(line for _, line in lines)
    if len(full) <= max_chars:
        return [(full, rows[0][0], rows[-1][0], False)]

    header = None
    if len(rows) > 2 and _looks_like_header(rows[0][1]):
        header = lines[0]

    parts = []
    current = []
    current_len = 0
    body = lines[1:] if header else lines

    def flush():
        if not current:
            return
        out = list(current)
        repeated = False
        if header and current[0][0] != header[0]:
            out = [header] + out
            repeated = True
        parts.append(("\n".join(line for _, line in out), current[0][0], current[-1][0], repeated))

    if header:
        current.append(header)
        current_len = len(header[1])

    for n, line in body:
        add = len(line) + 1
        if current and current_len + add > max_chars and not (header and len(current) == 1):
            flush()
            current = []
            current_len = 0
        current.append((n, line))
        current_len += add
    flush()
    return parts


def _text_lines_outside(page, bboxes):
    def outside(obj):
        if obj.get("object_type") != "char":
            return True
        cx = (obj["x0"] + obj["x1"]) / 2
        cy = (obj["top"] + obj["bottom"]) / 2
        for x0, top, x1, bottom in bboxes:
            if x0 <= cx <= x1 and top <= cy <= bottom:
                return False
        return True

    filtered = page.filter(outside)
    lines = []
    for ln in filtered.extract_text_lines():
        txt = ln["text"].strip()
        if txt:
            lines.append((ln["top"], ln["bottom"], txt))
    lines.sort(key=lambda item: (round(item[0]), item[2]))
    return lines


def _split_text(text, metadata, splitter):
    if not text.strip():
        return []
    docs = splitter.split_documents([Document(page_content=text, metadata=dict(metadata))])
    return docs


def extract_table_aware_chunks(path, source_name=None):
    """
    Parse a PDF path or file object and return table-aware chunks in reading order.
    """
    source_name = source_name or path
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    with pdfplumber.open(path) as pdf:
        total_pages = len(pdf.pages)
        for page_index, page in enumerate(pdf.pages):
            page_no = page_index + 1
            base = {"source": source_name, "total_pages": total_pages, "page": page_no}
            tables = detect_tables(page)
            lines = _text_lines_outside(page, [t["bbox"] for t in tables])

            # Walk down the page, emitting text above each table, then the table.
            cursor = 0
            for table_no, table in enumerate(tables, 1):
                top = table["bbox"][1]
                above = []
                while cursor < len(lines) and lines[cursor][0] < top:
                    above.append(lines[cursor][2])
                    cursor += 1
                for doc in _split_text("\n".join(above), {**base, "chunk_type": "text"}, splitter):
                    chunks.append(doc)

                caption = ""
                for txt in reversed(above[-3:]):
                    if re.match(r"^table\b", txt.strip(), re.IGNORECASE):
                        caption = txt.strip()
                        break

                for text, row_start, row_end, repeated in split_table_rows(table["rows"]):
                    content = f"{caption}\n{text}" if caption else text
                    chunks.append(
                        Document(
                            page_content=content,
                            metadata={
                                **base,
                                "chunk_type": "table",
                                "table_index": table_no,
                                "row_start": row_start,
                                "row_end": row_end,
                                "header_repeated": repeated,
                            },
                        )
                    )

            rest = [txt for _, _, txt in lines[cursor:]]
            for doc in _split_text("\n".join(rest), {**base, "chunk_type": "text"}, splitter):
                chunks.append(doc)
            page.close()
    return chunks


def citation_label(metadata):
    """Label for a source chunk, with table number and rows for table chunks."""
    source = os.path.basename(str(metadata.get("source", "unknown")))
    label = f"{source}, page {metadata.get('page', '?')}"
    if metadata.get("chunk_type") == "table" and metadata.get("table_index") is not None:
        label += f", table {metadata['table_index']}"
        start = metadata.get("row_start")
        end = metadata.get("row_end")
        if start is not None and end is not None:
            label += f", row {start}" if start == end else f", rows {start}-{end}"
    return label
