"""Feed ZIP entry streams to Expat without retaining an XML tree."""

from xml.etree.ElementTree import ParseError
from xml.parsers import expat


XML_BUFFER_SIZE = 64 * 1024


def read_xml(stream, start, end, text=None, *, chunks=None, buffer_text=False):
    """Dispatch document-order events and preserve the public ParseError type."""
    parser = expat.ParserCreate(namespace_separator="}")
    parser.buffer_text = buffer_text
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = text
    parser.ExternalEntityRefHandler = lambda *args: 0
    if chunks is None:
        chunks = iter(lambda: stream.read(XML_BUFFER_SIZE), b"")
    try:
        for chunk in chunks:
            parser.Parse(chunk, False)
        parser.Parse(b"", True)
    except expat.ExpatError as error:
        exc = ParseError(str(error))
        exc.code = error.code
        exc.position = (error.lineno, error.offset)
        raise exc from error
    finally:
        # Callbacks can retain output buffers through their closures.
        parser.StartElementHandler = None
        parser.EndElementHandler = None
        parser.CharacterDataHandler = None


class TextBuffer:
    """Coalesce small writes into blocks before assembling the return string."""

    def __init__(self):
        self.blocks = []
        self.chunks = []
        self.length = 0

    def write(self, text):
        self.chunks.append(text)
        self.length += len(text)
        if self.length >= 64 * 1024:
            self.blocks.append("".join(self.chunks))
            self.chunks.clear()
            self.length = 0

    def getvalue(self):
        if self.chunks:
            self.blocks.append("".join(self.chunks))
            self.chunks.clear()
            self.length = 0
        return "".join(self.blocks)


class TextOutput:
    """Accumulate text and normalize CR/CRLF across writes when requested."""

    def __init__(self, normalize_newlines):
        self.buffer = TextBuffer()
        self.normalize_newlines = normalize_newlines
        self.last = ""
        self.after_cr = False

    def write(self, text):
        if not text:
            return
        if self.normalize_newlines:
            if self.after_cr and text.startswith("\n"):
                text = text[1:]
            self.after_cr = text.endswith("\r")
            if "\r" in text:
                text = text.replace("\r\n", "\n").replace("\r", "\n")
        if text:
            self.buffer.write(text)
            self.last = text[-1]

    def getvalue(self):
        return self.buffer.getvalue()
