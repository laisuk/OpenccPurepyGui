"""Decode plain-text files with optional CJK detection."""

from __future__ import annotations

from helpers.cjk_encoding_detector import detect_cjk_encoding

_DETECTED_CODECS = {
    "big5": "cp950",
    "shift_jis": "cp932",
}


def decode_plain_text(data: bytes, auto_detect: bool) -> tuple[str, str]:
    encoding = "utf-8"
    if auto_detect and data:
        detected = detect_cjk_encoding(data)
        if detected.encoding is None:
            raise UnicodeError("Could not determine the text encoding.")
        encoding = _DETECTED_CODECS.get(detected.encoding, detected.encoding)
        if detected.bom_size == 4:
            encoding = "utf-32"
        elif detected.bom_size == 2:
            encoding = "utf-16"

    contents = data.decode(encoding)
    # Preserve the newline behavior of Python text-mode input.
    return contents.replace("\r\n", "\n").replace("\r", "\n"), encoding
