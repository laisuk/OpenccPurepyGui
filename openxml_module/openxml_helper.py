from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zipfile import ZipFile

import re
from openxml_module._xml_stream import TextOutput, read_xml


# =============================================================================
# Public: format detection
# =============================================================================

def is_docx(path: str) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    if p.suffix.lower() != ".docx":
        return False

    try:
        with ZipFile(p, "r") as zf:
            return (
                    _zip_has(zf, "word/document.xml")
                    and _zip_has(zf, "[Content_Types].xml")
            )
    except OSError:
        return False


def is_odt(path: str) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    if p.suffix.lower() != ".odt":
        return False

    try:
        with ZipFile(p, "r") as zf:
            if not _zip_has(zf, "content.xml"):
                return False

            # Optional mimetype verification ( the best effort)
            if not _zip_has(zf, "mimetype"):
                return True

            mt = zf.read("mimetype").decode("ascii", errors="ignore").strip()
            return mt == "application/vnd.oasis.opendocument.text"
    except OSError:
        return False


def _zip_has(zf: ZipFile, name: str) -> bool:
    try:
        zf.getinfo(name)
        return True
    except KeyError:
        return False


# =============================================================================
# Public: DOCX extraction
# =============================================================================

def extract_docx_all_text(
    docx_path: str,
    *,
    include_part_headings: bool = False,
    normalize_newlines: bool = True,
    include_numbering: bool = True,
) -> str:
    """
    C#-equivalent of OpenXmlHelper.ExtractDocxAllText().

    Notes:
    - Extracts: document, footnotes, endnotes, comments, headers*, footers*
    - Resets numbering counters per part
    - Numbering: minimal/common only (bullet + %1..%9 expansion) and switchable
    """
    with ZipFile(docx_path, "r") as zf:
        ctx = NumberingContext.load(zf) if include_numbering else None

        parts: List[str] = []
        parts.extend([
            "word/document.xml",
            "word/footnotes.xml",
            "word/endnotes.xml",
            "word/comments.xml",
        ])

        names = zf.namelist()

        headers = sorted(
            (n for n in names if
            n.lower().startswith("word/header") and n.lower().endswith(".xml")),
            key=lambda s: s.lower(),
        )

        footers = sorted(
            (n for n in names if
            n.lower().startswith("word/footer") and n.lower().endswith(".xml")),
            key=lambda s: s.lower(),
        )

        parts.extend(headers)
        parts.extend(footers)

        # distinct (case-insensitive)
        seen = set()
        uniq_parts: List[str] = []
        for n in parts:
            k = n.lower()
            if k in seen:
                continue
            seen.add(k)
            uniq_parts.append(n)

        output = TextOutput(normalize_newlines)
        for part_name in uniq_parts:
            try:
                entry = zf.open(part_name)
            except KeyError:
                continue

            with entry:
                if include_part_headings:
                    output.write(f"=== {part_name} ===\n")
                if ctx is not None:
                    ctx.reset_counters_for_part()
                _extract_wordprocessingml_text(entry, ctx, output)

            if output.last and output.last not in "\r\n":
                output.write("\n")

        return output.getvalue()


# =============================================================================
# DOCX: WordprocessingML streaming extraction (C#-equivalent behavior)
# =============================================================================

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_W_TAG = f"{_W_NS}}}"


def _extract_wordprocessingml_text(stream, ctx, output):
    """Stream WordprocessingML text, applying numbering once per paragraph."""
    tables = _TableText(output)
    paragraph = None
    in_text = False
    skip_note = False

    def emit(value):
        if skip_note:
            return
        if paragraph is not None and ctx is not None and not paragraph[3] and (
                paragraph[0] is not None or paragraph[2] is not None
        ):
            num_id, level = ctx.resolve_num(*paragraph[:3])
            if num_id is not None and level is not None:
                prefix = ctx.next_prefix(num_id, level)
                if prefix:
                    tables.write(prefix)
                    paragraph[3] = True
        tables.write(value)

    def start(tag, attrs):
        nonlocal paragraph, in_text, skip_note
        if not tag.startswith(_W_TAG):
            return
        name = tag[len(_W_TAG):]
        if name in ("footnote", "endnote"):
            note_type = _w_attr(attrs, "type") or ""
            note_id = _as_int(_w_attr(attrs, "id"))
            skip_note = note_type.lower() in ("separator", "continuationseparator") or (
                    note_id is not None and note_id <= 0
            )
        elif skip_note:
            return
        elif name == "p":
            paragraph = [None, None, None, False]
        elif name == "t":
            in_text = True
        elif name == "tab":
            emit("\t")
        elif name in ("br", "cr"):
            emit("\n")
        elif name == "tbl":
            tables.start_table()
        elif name == "tr":
            tables.start_row()
        elif name == "tc":
            tables.start_cell()
        elif paragraph is not None:
            if name == "pStyle":
                paragraph[2] = _w_attr(attrs, "val") or paragraph[2]
            elif name in ("numId", "ilvl"):
                value = _as_int(_w_attr(attrs, "val"))
                if value is not None:
                    paragraph[0 if name == "numId" else 1] = value

    def end(tag):
        nonlocal paragraph, in_text, skip_note
        if not tag.startswith(_W_TAG):
            return
        name = tag[len(_W_TAG):]
        if name in ("footnote", "endnote"):
            skip_note = False
        elif skip_note:
            return
        elif name == "t":
            in_text = False
        elif name == "p":
            tables.write("\n")
            paragraph = None
        elif name == "tc":
            tables.end_cell()
        elif name == "tr":
            tables.end_row()
        elif name == "tbl":
            tables.end_table()

    def text(value):
        if in_text:
            emit(value)

    read_xml(stream, start, end, text, buffer_text=True)


def _w_attr(attrs, local):
    return attrs.get(_W_TAG + local) or attrs.get(local)


def _as_int(value):
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


# =============================================================================
# Public: ODT extraction (C#-equivalent behavior)
# =============================================================================

_TEXT_NS = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
_TABLE_NS = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
_TEXT_TAG = f"{_TEXT_NS}}}"
_TABLE_TAG = f"{_TABLE_NS}}}"


def extract_odt_all_text(odt_path: str, *, normalize_newlines: bool = True) -> str:
    """Extract ODT paragraphs, lists and table text in document order."""
    output = TextOutput(normalize_newlines)
    with ZipFile(odt_path, "r") as zf:
        try:
            entry = zf.open("content.xml")
        except KeyError as error:
            raise ValueError("content.xml not found. Not a valid .odt?") from error

        with entry:
            _extract_odf_content_xml(entry, output)
    return output.getvalue()


def _extract_odf_content_xml(stream, output):
    tables = _TableText(output)
    list_level = 0
    paragraph_depth = 0

    def start(tag, attrs):
        nonlocal list_level, paragraph_depth
        if tag.startswith(_TEXT_TAG):
            name = tag[len(_TEXT_TAG):]
            if name == "list":
                list_level += 1
            elif name in ("p", "h"):
                paragraph_depth += 1
                if list_level > 0:
                    tables.write("  " * (list_level - 1) + "- ")
            elif name == "tab":
                tables.write("\t")
            elif name == "line-break":
                tables.write("\n")
            elif name == "s":
                count = _as_int(attrs.get(_TEXT_TAG + "c") or attrs.get("c"))
                tables.write(" " * max(1, count or 1))
        elif tag.startswith(_TABLE_TAG):
            name = tag[len(_TABLE_TAG):]
            if name == "table":
                tables.start_table()
            elif name == "table-row":
                tables.start_row()
            elif name == "table-cell":
                tables.start_cell()

    def end(tag):
        nonlocal list_level, paragraph_depth
        if tag.startswith(_TEXT_TAG):
            name = tag[len(_TEXT_TAG):]
            if name == "list":
                list_level -= 1
            elif name in ("p", "h"):
                tables.write("\n")
                paragraph_depth -= 1
        elif tag.startswith(_TABLE_TAG):
            name = tag[len(_TABLE_TAG):]
            if name == "table-cell":
                tables.end_cell()
            elif name == "table-row":
                tables.end_row()
            elif name == "table":
                tables.end_table()

    def text(value):
        # Table structure can be pretty-printed between cells and paragraphs.
        # Only paragraph content belongs in a recognized table's output rows.
        if paragraph_depth > 0 or not tables.frames:
            tables.write(value)

    read_xml(stream, start, end, text)


class _TableText:
    """Flatten rows directly into the output, deferring cell-ending newlines."""

    def __init__(self, output):
        self.output = output
        self.frames = []

    def write(self, value):
        if self.frames:
            self._write_at(len(self.frames) - 1, value)
        else:
            self.output.write(value)

    def _write_at(self, index, value):
        # Only active cells strip trailing line breaks. Route nested rows
        # through their enclosing cells so their content stays in order.
        while index >= 0:
            frame = self.frames[index]
            index -= 1
            if not frame.in_cell:
                continue
            content = value.rstrip("\r\n")
            tail = value[len(content):]
            if content:
                for pending in frame.pending:
                    self._write_at(index, pending)
                frame.pending.clear()
            if tail:
                frame.pending.append(tail)
            value = content
            if not value:
                return
        self.output.write(value)

    def start_table(self):
        self.frames.append(_TableFrame())

    def start_row(self):
        if self.frames:
            self.frames[-1].cell_count = 0

    def start_cell(self):
        if self.frames:
            frame = self.frames[-1]
            if frame.cell_count:
                self.write("\t")
            frame.cell_count += 1
            frame.in_cell = True

    def end_cell(self):
        if self.frames:
            frame = self.frames[-1]
            frame.pending.clear()
            frame.in_cell = False

    def end_row(self):
        if self.frames:
            self.write("\n")

    def end_table(self):
        if self.frames:
            self.frames.pop()


@dataclass
class _TableFrame:
    cell_count: int = 0
    in_cell: bool = False
    pending: List[str] = field(default_factory=list)


# =============================================================================
# DOCX numbering support (minimal/common only, switchable)
# =============================================================================

@dataclass
class _LevelDef:
    num_fmt: str = ""
    lvl_text: str = ""
    font_hint: Optional[
        str
    ] = None  # Symbol / Wingdings / Wingdings 2 / Wingdings 3 / Courier New


class NumberingContext:
    """
    Closer-to-C# numbering context:

    - numId -> abstractNumId
    - abstractNumId -> ilvl -> LevelDef(numFmt, lvlText, fontHint)
    - styleId -> (numId, ilvl)
    - counters per numId (9 levels)

    Behavior aligned with C#:
    - direct numId alone resolves to (numId, 0)
    - %n replacement uses the referenced level's numFmt
    - bullet glyph tries to resolve via lvlText + fontHint
    """

    _re_pct = re.compile(r"%([1-9])")

    def __init__(self) -> None:
        self._num_to_abstract: Dict[int, int] = {}
        self._abstract_levels: Dict[int, Dict[int, _LevelDef]] = {}
        self._style_num: Dict[str, Tuple[int, int]] = {}
        self._counters: Dict[int, List[int]] = {}

    # -------------------------------------------------------------------------
    # lifecycle
    # -------------------------------------------------------------------------

    def reset_counters_for_part(self) -> None:
        self._counters.clear()

    @classmethod
    def load(cls, zf: ZipFile) -> "NumberingContext":
        ctx = cls()
        ctx._load_numbering(zf)
        ctx._load_styles(zf)
        return ctx

    # -------------------------------------------------------------------------
    # resolve + next prefix
    # -------------------------------------------------------------------------

    def resolve_num(
        self,
        direct_num_id: Optional[int],
        direct_ilvl: Optional[int],
        style_id: Optional[str],
    ) -> Tuple[Optional[int], Optional[int]]:
        # Match C#:
        # if directNumId.HasValue => (directNumId, directIlvl ?? 0)
        if direct_num_id is not None:
            return direct_num_id, (0 if direct_ilvl is None else direct_ilvl)

        if style_id:
            v = self._style_num.get(style_id)
            if v is not None:
                return v[0], v[1]

        return None, None

    def next_prefix(self, num_id: int, ilvl: int) -> str:
        if ilvl < 0:
            ilvl = 0
        elif ilvl > 8:
            ilvl = 8

        abs_id = self._num_to_abstract.get(num_id)
        if abs_id is None:
            return ""

        lvls = self._abstract_levels.get(abs_id)
        if not lvls:
            return ""

        lvls_dict = lvls  # now treated as non-optional

        defn = lvls.get(ilvl)
        if defn is None:
            return ""

        counters = self._counters.get(num_id)
        if counters is None:
            counters = [0] * 9
            self._counters[num_id] = counters

        counters_list = counters  # non-optional

        counters[ilvl] += 1
        for d in range(ilvl + 1, len(counters)):
            counters[d] = 0

        if defn.num_fmt.strip().lower() == "bullet":
            bullet = self._resolve_bullet_glyph(defn.lvl_text, defn.font_hint)
            return bullet + " "

        lvl_text = defn.lvl_text or "%1."

        def repl(m: re.Match[str]) -> str:
            k = ord(m.group(1)) - ord("1")

            if k < 0 or k >= len(counters_list):
                return ""

            v = counters_list[k]
            ref_def = lvls_dict.get(k)
            ref_fmt = ref_def.num_fmt if ref_def is not None else "decimal"
            return self._format_counter(v, ref_fmt)

        prefix = self._re_pct.sub(repl, lvl_text)
        prefix = prefix.replace("\t", " ").replace("\u00A0", " ")

        if prefix and not prefix[-1].isspace():
            prefix += " "

        return prefix

    # -------------------------------------------------------------------------
    # load numbering.xml
    # -------------------------------------------------------------------------

    def _load_numbering(self, zf: ZipFile) -> None:
        try:
            entry = zf.open("word/numbering.xml")
        except KeyError:
            return

        current_abs: Optional[int] = None
        current_lvl: Optional[int] = None
        current_num_id: Optional[int] = None

        def start(tag, attrs):
            nonlocal current_abs, current_lvl, current_num_id
            if not tag.startswith(_W_TAG):
                return
            name = tag[len(_W_TAG):]
            if name == "num":
                s = _w_attr(attrs, "numId")
                try:
                    current_num_id = int(s) if s is not None else None
                except ValueError:
                    current_num_id = None

            elif name == "abstractNumId" and current_num_id is not None:
                v = _w_attr(attrs, "val")
                try:
                    abs_id = int(v) if v is not None else None
                except ValueError:
                    abs_id = None
                if abs_id is not None:
                    self._num_to_abstract[current_num_id] = abs_id

            elif name == "abstractNum":
                s = _w_attr(attrs, "abstractNumId")
                try:
                    abs_id = int(s) if s is not None else None
                except ValueError:
                    abs_id = None
                if abs_id is not None:
                    current_abs = abs_id
                    self._abstract_levels.setdefault(abs_id, {})

            elif name == "lvl" and current_abs is not None:
                s = _w_attr(attrs, "ilvl")
                try:
                    ilvl = int(s) if s is not None else None
                except ValueError:
                    ilvl = None
                if ilvl is not None:
                    current_lvl = ilvl
                    self._abstract_levels[current_abs].setdefault(ilvl, _LevelDef())

            elif name == "numFmt":
                if current_abs is not None and current_lvl is not None:
                    v = _w_attr(attrs, "val") or ""
                    self._abstract_levels[current_abs][current_lvl].num_fmt = v

            elif name == "lvlText":
                if current_abs is not None and current_lvl is not None:
                    v = _w_attr(attrs, "val") or ""
                    self._abstract_levels[current_abs][current_lvl].lvl_text = v

            elif name == "rFonts":
                if current_abs is not None and current_lvl is not None:
                    ascii_font = _w_attr(attrs, "ascii")
                    hansi_font = _w_attr(attrs, "hAnsi")
                    hint = ascii_font or hansi_font
                    if hint:
                        self._abstract_levels[current_abs][current_lvl].font_hint = hint

        def end(tag):
            nonlocal current_abs, current_lvl, current_num_id
            if not tag.startswith(_W_TAG):
                return
            name = tag[len(_W_TAG):]
            if name == "num":
                current_num_id = None
            elif name == "abstractNum":
                current_abs = None
                current_lvl = None
            elif name == "lvl":
                current_lvl = None

        with entry:
            read_xml(entry, start, end)

    # -------------------------------------------------------------------------
    # load styles.xml
    # -------------------------------------------------------------------------

    def _load_styles(self, zf: ZipFile) -> None:
        try:
            entry = zf.open("word/styles.xml")
        except KeyError:
            return

        current_style_id: Optional[str] = None
        style_num_id: Optional[int] = None
        style_ilvl: Optional[int] = None

        def start(tag, attrs):
            nonlocal current_style_id, style_num_id, style_ilvl
            if not tag.startswith(_W_TAG):
                return
            name = tag[len(_W_TAG):]
            if name == "style":
                current_style_id = _w_attr(attrs, "styleId")
                style_num_id = None
                style_ilvl = None

            elif name == "numId" and current_style_id is not None:
                v = _w_attr(attrs, "val")
                if v is not None:
                    try:
                        style_num_id = int(v)
                    except ValueError:
                        pass

            elif name == "ilvl" and current_style_id is not None:
                v = _w_attr(attrs, "val")
                if v is not None:
                    try:
                        style_ilvl = int(v)
                    except ValueError:
                        pass

        def end(tag):
            nonlocal current_style_id, style_num_id, style_ilvl
            if not tag.startswith(_W_TAG):
                return
            name = tag[len(_W_TAG):]
            if name == "style":
                if (
                        current_style_id
                        and style_num_id is not None
                        and style_ilvl is not None
                ):
                    self._style_num[current_style_id] = (style_num_id, style_ilvl)

                current_style_id = None
                style_num_id = None
                style_ilvl = None

        with entry:
            read_xml(entry, start, end)

    # -------------------------------------------------------------------------
    # helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _format_counter(v: int, num_fmt: Optional[str]) -> str:
        if v <= 0:
            v = 1

        fmt = (num_fmt or "").strip()

        if fmt == "lowerLetter":
            return NumberingContext._to_letters(v, upper=False)
        if fmt == "upperLetter":
            return NumberingContext._to_letters(v, upper=True)
        if fmt == "lowerRoman":
            return NumberingContext._to_roman(v).lower()
        if fmt == "upperRoman":
            return NumberingContext._to_roman(v)
        if fmt == "decimalZero":
            return f"0{v}" if v < 10 else str(v)

        return str(v)

    @staticmethod
    def _to_letters(v: int, upper: bool) -> str:
        # 1 -> a, 26 -> z, 27 -> aa
        if v <= 0:
            v = 1

        chars: List[str] = []
        while v > 0:
            v -= 1
            chars.append(chr(ord("a") + (v % 26)))
            v //= 26

        s = "".join(reversed(chars))
        return s.upper() if upper else s

    @staticmethod
    def _to_roman(v: int) -> str:
        if v <= 0:
            return "I"

        mapping = (
            (1000, "M"),
            (900, "CM"),
            (500, "D"),
            (400, "CD"),
            (100, "C"),
            (90, "XC"),
            (50, "L"),
            (40, "XL"),
            (10, "X"),
            (9, "IX"),
            (5, "V"),
            (4, "IV"),
            (1, "I"),
        )

        out: List[str] = []
        for n, s in mapping:
            while v >= n:
                out.append(s)
                v -= n

        return "".join(out)

    @staticmethod
    def _resolve_bullet_glyph(lvl_text: Optional[str], font_hint: Optional[str]) -> str:
        t = (lvl_text or "").replace("\t", "").replace("\u00A0", " ").strip()
        if not t:
            return "•"

        ch = t[0]
        font = (font_hint or "").strip()

        if NumberingContext._is_good_unicode_glyph(ch):
            return ch

        if font.lower() == "symbol":
            if ch == "":
                return "•"
            return "•"

        if font.lower().startswith("wingdings"):
            return {
                "": "✓",
                "": "➤",
                "": "▪",
                "n": "■",
                "u": "◆",
                "v": "◇",
            }.get(ch, "•")

        if font.lower() == "courier new":
            return "○" if ch == "o" else "•"

        return "•"

    @staticmethod
    def _is_good_unicode_glyph(c: str) -> bool:
        return c in {
            "•", "●", "○", "■", "▪", "◆", "◇",
            "✓", "✔", "➤", "➔", "➢",
        }
