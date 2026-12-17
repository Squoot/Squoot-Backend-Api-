"""A minimal, read-only ``.xlsx`` reader on the standard library alone.

The golden-set importer reads the owner's workbook once, offline, and writes versioned JSON and
CSV into the repo. Pulling in ``openpyxl`` for that would add a dependency (and a lockfile change)
for one developer command, so this reads the parts of the Office Open XML package the importer
needs: the workbook's sheet list, the shared-string table, and each sheet's cell values. Formulas
are read as their cached values; styles, merged cells and dates are ignored (the golden set holds
none that matter).

Values come back as text exactly as stored (numbers as their stored text, e.g. ``"1"``), so the
import is byte-stable: the same workbook always yields the same rows.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

_NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}
_CELL_REF = re.compile(r"([A-Z]+)(\d+)")


def _column_index(letters: str) -> int:
    index = 0
    for char in letters:
        index = index * 26 + (ord(char) - ord("A") + 1)
    return index - 1


def _text_of(node: ElementTree.Element) -> str:
    """Every ``<t>`` under ``node`` joined: a plain string or a rich-text run sequence."""
    return "".join(t.text or "" for t in node.iter(f"{{{_NS['m']}}}t"))


def read_workbook(path: Path) -> dict[str, list[list[str]]]:
    """Every sheet in ``path`` as rows of cell text, keyed by sheet name, in workbook order.

    Empty cells are ``""``; each row is padded to the widest row of its sheet; trailing empty rows
    are dropped.
    """
    with zipfile.ZipFile(path) as package:
        names = set(package.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ElementTree.fromstring(package.read("xl/sharedStrings.xml"))
            shared = [_text_of(si) for si in root.findall("m:si", _NS)]
        rels = ElementTree.fromstring(package.read("xl/_rels/workbook.xml.rels"))
        targets = {
            rel.get("Id", ""): rel.get("Target", "")
            for rel in rels.findall("rel:Relationship", _NS)
        }
        workbook = ElementTree.fromstring(package.read("xl/workbook.xml"))
        sheets: dict[str, list[list[str]]] = {}
        for sheet in workbook.findall("m:sheets/m:sheet", _NS):
            name = sheet.get("name", "")
            target = targets[sheet.get(f"{{{_NS['r']}}}id", "")]
            member = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            sheets[name] = _read_sheet(package.read(member), shared)
        return sheets


def _read_sheet(data: bytes, shared: list[str]) -> list[list[str]]:
    root = ElementTree.fromstring(data)
    cells: dict[int, dict[int, str]] = {}
    for row in root.findall("m:sheetData/m:row", _NS):
        for cell in row.findall("m:c", _NS):
            match = _CELL_REF.fullmatch(cell.get("r", ""))
            if match is None:
                continue
            col, line = _column_index(match.group(1)), int(match.group(2)) - 1
            kind = cell.get("t", "n")
            value_node = cell.find("m:v", _NS)
            if kind == "inlineStr":
                inline = cell.find("m:is", _NS)
                value = _text_of(inline) if inline is not None else ""
            elif value_node is None or value_node.text is None:
                value = ""
            elif kind == "s":
                value = shared[int(value_node.text)]
            else:
                value = value_node.text
            if value != "":
                cells.setdefault(line, {})[col] = value
    if not cells:
        return []
    width = max(max(row) for row in cells.values()) + 1
    last = max(cells)
    return [[cells.get(r, {}).get(c, "") for c in range(width)] for r in range(last + 1)]
