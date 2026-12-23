from __future__ import annotations

import re
import xml.etree.ElementTree as eT
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zipfile import BadZipFile, LargeZipFile, ZipFile

from openxml_module._xhtml_stream import xhtml_chunks
from openxml_module._xml_stream import TextBuffer, read_xml


# =============================================================================
# Public: format detection
# =============================================================================

def is_epub(path: str) -> bool:
    """
    C# EpubHelper.IsEpub equivalent:

    - must exist
    - must end with .epub
    - must contain META-INF/container.xml
    """
    p = Path(path)
    if not p.is_file():
        return False
    if p.suffix.lower() != ".epub":
        return False

    try:
        with ZipFile(p, "r") as zf:
            return _zip_has(zf, "META-INF/container.xml")
    except (BadZipFile, LargeZipFile, OSError):
        return False


def _zip_has(zf: ZipFile, name: str) -> bool:
    try:
        zf.getinfo(name)
        return True
    except KeyError:
        return False


# =============================================================================
# Public: EPUB extraction
# =============================================================================

def extract_epub_all_text(
    epub_path: str,
    *,
    include_part_headings: bool = False,
    normalize_newlines: bool = True,
    skip_nav_documents: bool = True,
) -> str:
    """
    C# EpubHelper.ExtractEpubAllText equivalent.

    - Reads META-INF/container.xml -> OPF
    - Parses OPF manifest + spine
    - Extracts plaintext from XHTML/HTML items in spine
    - Optional: skip nav documents
    - Normalizes newlines + clamps excessive blank lines
    """
    with ZipFile(epub_path, "r") as zf:
        opf_path = _find_opf_path(zf)
        if opf_path is None:
            raise ValueError("container.xml has no OPF rootfile. Not a valid .epub?")

        opf_dir = _get_dir(opf_path)
        manifest, spine = _load_opf(zf, opf_path)

        output = _EpubText()
        for idref in spine:
            item = manifest.get(idref)
            if item is None or not _looks_like_html(item.media_type, item.href):
                continue
            if skip_nav_documents and item.is_nav:
                continue

            full_name = _combine_zip_path(opf_dir, item.href)
            try:
                entry = zf.open(full_name)
            except KeyError:
                continue

            with entry:
                if include_part_headings:
                    output.heading(full_name, normalize_newlines)
                output.chapter_started = False
                _extract_xhtml_text(entry, output)

            output.flush_space()
            output.newlines(
                2 - output.trailing_newlines if output.chapter_started else 1,
            )

    # XML line endings and XHTML whitespace are normalized during parsing.
    return output.buffer.getvalue()


# =============================================================================
# container.xml -> OPF path
# =============================================================================

_CONTAINER_XML = "META-INF/container.xml"


def _find_opf_path(zf: ZipFile) -> Optional[str]:
    """
    Mirrors C# FindOpfPath:
    scan container.xml for <rootfile full-path=""...">
    """
    try:
        xml_bytes = zf.read(_CONTAINER_XML)
    except KeyError:
        return None

    # container.xml is usually small; a simple parse is fine.
    # It may contain namespaces; we do not hard-require them.
    try:
        root = eT.fromstring(xml_bytes)
    except eT.ParseError:
        # Try decoding and stripping potential BOM/oddities
        s = xml_bytes.decode("utf-8", errors="replace")
        root = eT.fromstring(s.encode("utf-8"))

    for elem in root.iter():
        if _local_name(elem.tag) != "rootfile":
            continue
        full_path = elem.get("full-path") or elem.get("fullpath")
        if full_path and full_path.strip():
            return full_path.strip()

    return None


# =============================================================================
# OPF parsing (manifest + spine)
# =============================================================================

@dataclass(frozen=True)
class _ManifestItem:
    href: str
    media_type: str
    is_nav: bool


def _load_opf(zf: ZipFile, opf_path: str) -> Tuple[Dict[str, _ManifestItem], List[str]]:
    """
    Mirrors C# LoadOpf:
    - manifest: id -> { href, media-type, isNav(properties contains 'nav') }
    - spine: ordered list of idref
    """
    try:
        opf_bytes = zf.read(opf_path)
    except KeyError as e:
        raise ValueError(f"OPF not found: {opf_path}") from e

    # OPF may include DOCTYPE; sanitize similarly
    opf_bytes = _sanitize_xml_like_bytes(opf_bytes)

    try:
        root = eT.fromstring(opf_bytes)
    except eT.ParseError:
        # As a fallback, decode/encode again
        s = opf_bytes.decode("utf-8", errors="replace")
        root = eT.fromstring(s.encode("utf-8"))

    manifest: Dict[str, _ManifestItem] = {}
    spine: List[str] = []

    for elem in root.iter():
        name = _local_name(elem.tag)

        if name == "item":
            id_ = elem.get("id")
            href = elem.get("href")
            mt = elem.get("media-type") or ""

            if id_ and href:
                props = elem.get("properties") or ""
                is_nav = any(p.lower() == "nav" for p in props.split())
                manifest[id_] = _ManifestItem(href=href, media_type=mt, is_nav=is_nav)

        elif name == "itemref":
            idref = elem.get("idref")
            if idref:
                spine.append(idref)

    return manifest, spine


def _looks_like_html(media_type: str, href: str) -> bool:
    """
    Mirrors C# LooksLikeHtml:
    tolerant checks by media-type or extension.
    """
    mt = (media_type or "").strip()
    if not mt:
        return _has_html_ext(href)

    mt_low = mt.lower()
    if mt_low == "application/xhtml+xml":
        return True
    if mt_low == "text/html":
        return True
    if "html" in mt_low:
        return True
    return _has_html_ext(href)


def _has_html_ext(href: str) -> bool:
    h = (href or "").lower()
    return h.endswith(".xhtml") or h.endswith(".html") or h.endswith(".htm")


# =============================================================================
# XHTML -> plain text (XmlReader-like behavior)
# =============================================================================

_SKIP_ELEMENTS = {"script", "style", "head", "svg", "math", "noscript"}

_BLOCK_ELEMENTS = {
    "p", "div", "section", "article", "blockquote", "li",
    "h1", "h2", "h3", "h4", "h5", "h6",
    "hr",
}

_DOCTYPE_RE = re.compile(r"<!DOCTYPE[^>]*>", re.IGNORECASE | re.DOTALL)
_WHITESPACE = re.compile(r"\s+")


class _EpubText:
    """Keep pending whitespace across callbacks and cap structural newlines."""

    def __init__(self):
        self.buffer = TextBuffer()
        self.trailing_newlines = 0
        self.pending_space = False
        self.chapter_started = False

    def heading(self, path, normalize_newlines):
        if normalize_newlines:
            path = path.replace("\r\n", "\n").replace("\r", "\n")
        for chunk in re.split(r"(\n+)", f"=== {path} ==="):
            if chunk.startswith("\n"):
                self.newlines(len(chunk))
            elif chunk:
                self.write(chunk)
        self.newlines(1)

    def write(self, text):
        self.buffer.write(text)
        self.trailing_newlines = 0
        self.chapter_started = True

    def newlines(self, count):
        count = min(count, 2 - self.trailing_newlines)
        if count:
            self.buffer.write("\n" * count)
            self.trailing_newlines += count
        self.chapter_started = True

    def flush_space(self):
        if self.pending_space:
            self.write(" ")
            self.pending_space = False

    def paragraph_break(self):
        self.pending_space = False
        if self.chapter_started:
            self.newlines(2 - self.trailing_newlines)

    def text(self, text):
        text = _WHITESPACE.sub(" ", text.replace("\u00ad", ""))
        if not text:
            return
        if text.startswith(" "):
            if self.chapter_started and not self.trailing_newlines:
                self.pending_space = True
            text = text[1:]
        if not text:
            return
        self.flush_space()
        self.pending_space = text.endswith(" ")
        if self.pending_space:
            text = text[:-1]
        self.write(text)


def _extract_xhtml_text(stream, output):
    """Emit mixed content in reading order, excluding entire skipped subtrees."""
    skip_depth = 0

    def start(tag, _attrs):
        nonlocal skip_depth
        if skip_depth > 0:
            skip_depth += 1
            return
        name = tag.rsplit("}", 1)[-1].lower()
        if name in _SKIP_ELEMENTS:
            skip_depth = 1
        elif name in _BLOCK_ELEMENTS:
            output.paragraph_break()
        elif name == "br":
            output.flush_space()
            output.newlines(1)

    def end(tag):
        nonlocal skip_depth
        if skip_depth > 0:
            skip_depth -= 1
        elif tag.rsplit("}", 1)[-1].lower() in _BLOCK_ELEMENTS:
            output.paragraph_break()

    def text(value):
        if skip_depth == 0:
            output.text(value)

    read_xml(stream, start, end, text, chunks=xhtml_chunks(stream))


def _sanitize_xml_like_bytes(b: bytes) -> bytes:
    """
    For OPF/container: remove DOCTYPE if present.
    """
    s = b.decode("utf-8", errors="replace")
    s = _DOCTYPE_RE.sub("", s)
    return s.encode("utf-8")


# =============================================================================
# Zip path helpers (same semantics as C#)
# =============================================================================

def _get_dir(path: str) -> str:
    idx = path.rfind("/")
    return "" if idx < 0 else path[: idx + 1]


def _combine_zip_path(dir_: Optional[str], href: Optional[str]) -> str:
    raw = (dir_ or "") + (href or "")
    raw = raw.replace("\\", "/")

    parts = [p for p in raw.split("/") if p]
    stack: List[str] = []

    for p in parts:
        if p == ".":
            continue
        if p == "..":
            if stack:
                stack.pop()
            continue
        stack.append(p)

    return "/".join(stack)


def _local_name(tag: str) -> str:
    # "{ns}p" -> "p"
    if tag.startswith("{"):
        return tag.split("}", 1)[1]
    return tag
