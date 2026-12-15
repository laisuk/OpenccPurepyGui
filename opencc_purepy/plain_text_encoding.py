"""Decode plain-text batch inputs and previews with optional CJK detection."""

from __future__ import annotations

import codecs

from .cjk_encoding_detector import detect_bom, detect_cjk_encoding


def decode_plain_text(
    data: bytes,
    auto_detect: bool,
    *,
    preview: bool = False,
    encoding: str = "utf-8",
    normalize_newlines: bool = True,
) -> tuple[str, str]:
    """Decode text and return the codec used."""
    encoding = encoding.strip()
    aliases = {
        "utf16le": "utf-16le",
        "utf16be": "utf-16be",
        "utf32le": "utf-32le",
        "utf32be": "utf-32be",
    }
    encoding = codecs.lookup(aliases.get(encoding.lower(), encoding)).name

    detected = detect_cjk_encoding(data) if auto_detect and data else detect_bom(data)
    payload = data
    if detected is not None:
        if detected.encoding is None:
            if not preview:
                raise UnicodeError(
                    "Could not determine the input encoding. Specify it with --in-enc "
                    "<encoding>.",
                )
        else:
            encoding = {"big5": "cp950", "shift_jis": "cp932"}.get(
                detected.encoding, detected.encoding,
            )
            # The utf-8-sig codec consumes the BOM itself.
            if encoding != "utf-8-sig":
                payload = data[detected.bom_size:]

    try:
        contents = payload.decode(encoding)
    except UnicodeError:
        if not preview:
            raise
        contents = payload.decode("utf-8", errors="replace")
    if normalize_newlines:
        contents = contents.replace("\r\n", "\n").replace("\r", "\n")
    return contents, encoding
