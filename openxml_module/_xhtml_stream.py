"""Incrementally prepare XHTML for Expat while leaving literal XML sections alone."""

import codecs
import re
from html.entities import html5
from xml.etree.ElementTree import ParseError

import openxml_module._xml_stream as _xml_stream

_MARKUP_END = {"<!--": "-->", "<![CDATA[": "]]>", "<?": "?>"}
_MARKUP = re.compile(r"<!--|<!\[CDATA\[|<\?|<!(?i:DOCTYPE)")
_DTD_TOKEN = re.compile(r"""<!--|<\?|['"\[\]>]|<!-?$|<$""")
_ENTITY = re.compile(r"&([A-Za-z][A-Za-z0-9]*);|&(?:[A-Za-z][A-Za-z0-9]*)?\Z")
_ENTITY_CONTINUATION = re.compile(r"[A-Za-z0-9]*")
_MAX_ENTITY_NAME = max(map(len, html5))
_XML_ENTITIES = {"amp", "apos", "lt", "gt", "quot"}


def _replace_entity(match):
    name = match[1]
    if name in _XML_ENTITIES:
        return match[0]
    decoded = html5.get(name + ";")
    if decoded is None:
        return "&amp;" + match[0][1:]
    return "".join(f"&#{ord(char)};" for char in decoded)


def xhtml_chunks(stream):
    """Decode UTF-8 with replacement, ignore DTDs and translate HTML entities.

    Carry only a possible opener, terminator or named reference between reads.
    Character references with arbitrarily long names can be streamed literally
    once they exceed the longest known HTML name.
    """
    decoder = codecs.getincrementaldecoder("utf-8-sig")("replace")
    pending = ""
    closer = None
    dtd = False
    brackets = 0
    long_entity = False
    carry_entity = False

    def translate(match):
        nonlocal pending, long_entity
        if match[1] is not None:
            return _replace_entity(match)
        if not carry_entity:
            return match[0]
        if len(match[0]) <= _MAX_ENTITY_NAME + 1:
            pending = match[0]
            return ""
        long_entity = True
        return "&amp;" + match[0][1:]

    while True:
        raw = stream.read(_xml_stream.XML_BUFFER_SIZE)
        data = pending + decoder.decode(raw, final=not raw)
        pending = ""
        pos = 0
        if long_entity:
            continuation = _ENTITY_CONTINUATION.match(data)
            # The pattern also matches an empty continuation.
            assert continuation is not None
            pos = continuation.end()
            if pos < len(data):
                if data[pos] != ";":
                    raise ParseError("unterminated XHTML character reference")
                long_entity = False
                pos += 1
            if pos:
                yield data[:pos]

        while pos < len(data):
            if closer is not None:
                end = data.find(closer, pos)
                if end == -1:
                    # Keep a possible split closing delimiter for the next read.
                    stop = max(pos, len(data) - len(closer) + 1) if raw else len(data)
                    if not dtd:
                        yield data[pos:stop]
                    pending = data[stop:]
                    break
                end += len(closer)
                if not dtd:
                    yield data[pos:end]
                closer = None
                pos = end
                continue

            if dtd:
                token = _DTD_TOKEN.search(data, pos)
                if token is None:
                    break
                marker = token[0]
                pos = token.end()
                if marker in ("<!--", "<?"):
                    closer = _MARKUP_END[marker]
                elif marker in ('"', "'"):
                    closer = marker
                elif marker == "[":
                    brackets += 1
                elif marker == "]":
                    brackets -= 1
                elif marker == ">" and not brackets:
                    dtd = False
                elif marker in ("<", "<!", "<!-") and raw:
                    pending = marker
                    break
                continue

            markup = _MARKUP.search(data, pos)
            stop = markup.start() if markup else len(data)
            if markup is None and raw:
                start = data.rfind("<", max(pos, stop - len("<!DOCTYPE") + 1))
                if start != -1:
                    suffix = data[start:]
                    if any(opener.startswith(suffix) for opener in _MARKUP_END) or (
                            "<!DOCTYPE".startswith(suffix.upper())
                    ):
                        pending = suffix
                        stop = start

            carry_entity = markup is None and bool(raw) and not pending
            if stop > pos:
                yield _ENTITY.sub(translate, data[pos:stop])
            if markup is None:
                break
            opener = markup[0]
            dtd = opener.upper() == "<!DOCTYPE"
            if not dtd:
                yield opener
                closer = _MARKUP_END[opener]
            pos = markup.end()
        if not raw:
            if long_entity:
                raise ParseError("unterminated XHTML character reference")
            if dtd:
                # Let the XML parser report an unfinished declaration.
                yield "<!DOCTYPE"
            return
