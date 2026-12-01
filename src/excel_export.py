"""
Lightweight, zero-dependency Excel (.xlsx) workbook generator using Python stdlib.

Builds standards-compliant OpenXML packages (`zipfile` + `xml.sax.saxutils`)
with explicit column widths so dates (`YYYY-MM-DD`), times (`HH:MM:SS`), and
leading-zero Roll Nos never truncate to `######` or lose formatting in Excel.
"""

from pathlib import Path
import re
from typing import Iterable, Sequence
from xml.sax.saxutils import escape
import zipfile

DEFAULT_COLUMN_WIDTHS = {
    "Roll No": 16,
    "Name": 24,
    "Branch": 10,
    "Date": 15,
    "Time": 13,
    "Status": 12,
    "Original Status": 16,
    "Reason": 28,
    "Method": 11,
}

_CENTERED_HEADERS = {"Branch", "Date", "Time", "Status", "Method"}
_ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

_CONTENT_TYPES_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/xl/workbook.xml" '
    'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
    '<Override PartName="/xl/worksheets/sheet1.xml" '
    'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
    '<Override PartName="/xl/styles.xml" '
    'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
    "</Types>"
)

_ROOT_RELS_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" '
    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
    'Target="xl/workbook.xml"/>'
    "</Relationships>"
)

_WORKBOOK_RELS_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" '
    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
    'Target="worksheets/sheet1.xml"/>'
    '<Relationship Id="rId2" '
    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
    'Target="styles.xml"/>'
    "</Relationships>"
)

_STYLES_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
    '<fonts count="2">'
    '<font><sz val="11"/><color rgb="FF111827"/><name val="Calibri"/></font>'
    '<font><b/><sz val="11"/><color rgb="FFF8FAFC"/><name val="Calibri"/></font>'
    "</fonts>"
    '<fills count="3">'
    '<fill><patternFill patternType="none"/></fill>'
    '<fill><patternFill patternType="gray125"/></fill>'
    '<fill><patternFill patternType="solid"><fgColor rgb="FF1E293B"/></patternFill></fill>'
    "</fills>"
    '<borders count="2">'
    "<border><left/><right/><top/><bottom/><diagonal/></border>"
    '<border><left/><right/><top/><bottom style="thin"><color rgb="FFCBD5E1"/></bottom><diagonal/></border>'
    "</borders>"
    '<cellStyleXfs count="1">'
    '<xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>'
    "</cellStyleXfs>"
    '<cellXfs count="3">'
    '<xf numFmtId="49" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1">'
    '<alignment horizontal="left" vertical="center"/>'
    "</xf>"
    '<xf numFmtId="49" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1">'
    '<alignment horizontal="center" vertical="center"/>'
    "</xf>"
    '<xf numFmtId="49" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1">'
    '<alignment horizontal="center" vertical="center"/>'
    "</xf>"
    "</cellXfs>"
    '<cellStyles count="1">'
    '<cellStyle name="Normal" xfId="0" builtinId="0"/>'
    "</cellStyles>"
    "</styleSheet>"
)


def _col_letter(zero_based_idx: int) -> str:
    n = zero_based_idx + 1
    out = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(65 + rem))
    return "".join(reversed(out))


def _clean_text(val) -> str:
    raw = "" if val is None else str(val)
    return escape(_ILLEGAL_XML_RE.sub("", raw))


def _inline_cell(ref: str, value, style_idx: int) -> str:
    safe = _clean_text(value)
    return (
        f'<c r="{ref}" t="inlineStr" s="{style_idx}">'
        f'<is><t xml:space="preserve">{safe}</t></is>'
        f"</c>"
    )


def write_attendance_xlsx(
    output_path: Path,
    headers: Sequence[str],
    rows: Iterable[Sequence],
    sheet_name: str = "TrueMark Attendance",
    column_widths: dict[str, int] | None = None,
) -> int:
    """
    Write `headers` + `rows` as a native `.xlsx` file at `output_path`.
    Returns total data rows written.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    widths = column_widths or DEFAULT_COLUMN_WIDTHS

    row_list = [list(r) for r in rows]
    num_cols = max(1, len(headers))
    last_col = _col_letter(num_cols - 1)
    total_rows = 1 + len(row_list)
    dim_ref = f"A1:{last_col}{total_rows}"

    cols_xml_parts = ['<cols>']
    for idx, hdr in enumerate(headers, start=1):
        w = float(widths.get(hdr, 16))
        cols_xml_parts.append(
            f'<col min="{idx}" max="{idx}" width="{w:.2f}" customWidth="1"/>'
        )
    cols_xml_parts.append("</cols>")
    cols_xml = "".join(cols_xml_parts)

    sheet_rows_xml = []
    hdr_cells = "".join(
        _inline_cell(f"{_col_letter(c)}{1}", h, 1)
        for c, h in enumerate(headers)
    )
    sheet_rows_xml.append(f'<row r="1" ht="24" customHeight="1">{hdr_cells}</row>')

    for r_idx, row_vals in enumerate(row_list, start=2):
        cells = []
        for c_idx in range(len(headers)):
            val = row_vals[c_idx] if c_idx < len(row_vals) else ""
            hdr_name = headers[c_idx]
            style = 2 if hdr_name in _CENTERED_HEADERS else 0
            cells.append(_inline_cell(f"{_col_letter(c_idx)}{r_idx}", val, style))
        sheet_rows_xml.append(
            f'<row r="{r_idx}" ht="20" customHeight="1">{"".join(cells)}</row>'
        )

    safe_sheet = _clean_text(sheet_name[:31] or "Attendance")
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<sheets>"
        f'<sheet name="{safe_sheet}" sheetId="1" r:id="rId1"/>'
        "</sheets>"
        "</workbook>"
    )

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<dimension ref="{dim_ref}"/>'
        "<sheetViews>"
        '<sheetView workbookViewId="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        "</sheetView>"
        "</sheetViews>"
        '<sheetFormatPr defaultRowHeight="20"/>'
        f"{cols_xml}"
        "<sheetData>"
        f"{''.join(sheet_rows_xml)}"
        "</sheetData>"
        "</worksheet>"
    )

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML)
        zf.writestr("_rels/.rels", _ROOT_RELS_XML)
        zf.writestr("xl/_rels/workbook.xml.rels", _WORKBOOK_RELS_XML)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/styles.xml", _STYLES_XML)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)

    return len(row_list)
