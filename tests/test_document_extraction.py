"""Document-order extraction and ZIP streaming regressions."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree.ElementTree import ParseError
from zipfile import ZipExtFile, ZipFile

from openxml_module import _xml_stream
from openxml_module.epub_helper import extract_epub_all_text
from openxml_module.openxml_helper import extract_docx_all_text, extract_odt_all_text


WORD = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
TEXT = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
TABLE = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
BUFFER_SIZES = (1, 2, 3, 7, 16, 33, 127, 65536)


def word(root, content):
    return f'<w:{root} xmlns:w="{WORD}">{content}</w:{root}>'


def word_paragraph(content, properties=""):
    return f"<w:p>{properties}<w:r>{content}</w:r></w:p>"


class DocumentExtractionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def archive(self, suffix, entries):
        path = self.directory / ("fixture." + suffix)
        with ZipFile(path, "w") as archive:
            for entry, data in entries.items():
                archive.writestr(entry, data)
        return path

    def epub(self, xhtml):
        return self.archive("epub", {
            "META-INF/container.xml": '<container><rootfile full-path="OPS/book.opf"/></container>',
            "OPS/book.opf": (
                '<package><manifest><item id="first" href="../first.xhtml"/>'
                '<item id="second" href="./second.xhtml"/><item id="nav" href="nav.xhtml" properties="nav"/>'
                '<item id="missing" href="missing.xhtml"/></manifest>'
                '<spine><itemref idref="second"/><itemref idref="nav"/>'
                '<itemref idref="missing"/><itemref idref="first"/></spine></package>'
            ),
            "first.xhtml": "<html><p>last</p></html>",
            "OPS/second.xhtml": xhtml,
            "OPS/nav.xhtml": "<html><p>navigation</p></html>",
        })

    def assert_at_all_buffer_sizes(self, extractor, path, expected, **options):
        for size in BUFFER_SIZES:
            with self.subTest(buffer_size=size), patch.object(_xml_stream, "XML_BUFFER_SIZE", size):
                self.assertEqual(extractor(path, **options), expected)

    def test_epub_inline_order_space_skip_and_entities(self):
        xhtml = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html SYSTEM 'file:///never-read.dtd' [
  <!-- ]> does not end the declaration -->
  <?example ]> ignored?>
  <!ENTITY unknown "expanded > value">
]>
<html><head><title>excluded</title></head><body>
<p><span>Hello </span><span>world</span></p>
<p><span>Hello</span><span> world</span></p>
<p><span>Hello</span> <span>world</span></p>
<p><span>你好</span><span>世界</span></p>
<p><span>OpenCC </span><span>中文轉換</span></p>
<p>這是<strong>非常<i>重</i>要</strong>的事情。</p>
<p>甲<svg><style>excluded</style></svg>乙<script/>丙<math></math>𠀀<em/>。</p>
<p>a<!-- &copy; -->b<?test &unknown;?>c<![CDATA[&copy; <>]]>  d<br/><br/><br/>e</p>
<p>co&shy;operate&nbsp;&copy; &#x20000; &#169; &unknown; &a; &notarealname; &amp;</p>
<p>&thisNameIsFarLongerThanAnyKnownHtmlEntityName123456789;</p>
</body></html>"""
        expected = "\n\n".join([
            "Hello world", "Hello world", "Hello world", "你好世界", "OpenCC 中文轉換",
            "這是非常重要的事情。", "甲乙丙𠀀。", "abc&copy; <> d\n\ne",
            "cooperate © 𠀀 © &unknown; &a; &notarealname; &",
            "&thisNameIsFarLongerThanAnyKnownHtmlEntityName123456789;", "last", "",
        ])
        self.assert_at_all_buffer_sizes(extract_epub_all_text, self.epub(xhtml), expected)

    def test_epub_headings_navigation_and_utf8_replacement(self):
        path = self.epub(b'\xef\xbb\xbf<?xml version="1.0" encoding="UTF-8"?><html><p>\xff</p></html>')
        self.assert_at_all_buffer_sizes(
            extract_epub_all_text, path,
            "=== OPS/second.xhtml ===\n�\n\n=== OPS/nav.xhtml ===\nnavigation\n\n=== first.xhtml ===\nlast\n\n",
            include_part_headings=True, skip_nav_documents=False, normalize_newlines=False,
        )

    def test_docx_numbering_parts_and_tables(self):
        glyphs = [("Symbol", "\uf0b7"), ("Wingdings", "\uf0fc"), ("Wingdings 3", "\uf0d8")]
        levels = [
            '<w:lvl w:ilvl="0"><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/></w:lvl>',
            '<w:lvl w:ilvl="1"><w:numFmt w:val="lowerLetter"/><w:lvlText w:val="%1.%2)"/></w:lvl>',
        ]
        levels.extend(
            f'<w:lvl w:ilvl="{i}"><w:numFmt w:val="bullet"/><w:lvlText w:val="{glyph}"/>'
            f'<w:rPr><w:rFonts w:ascii="{font}"/></w:rPr></w:lvl>'
            for i, (font, glyph) in enumerate(glyphs, 2)
        )
        numbering = (
            '<w:abstractNum w:abstractNumId="7">' + "".join(levels) + '</w:abstractNum>'
            '<w:num w:numId="1"><w:abstractNumId w:val="7"/></w:num>'
        )

        def numbered(level, text):
            return word_paragraph(
                f"<w:t>{text}</w:t>",
                f'<w:pPr><w:numPr><w:ilvl w:val="{level}"/><w:numId w:val="1"/></w:numPr></w:pPr>',
            )

        styled = word_paragraph('<w:t>章𠀀。</w:t>', '<w:pPr><w:pStyle w:val="List"/></w:pPr>')
        body = styled + numbered(1, "child") + "".join(numbered(i, "list") for i in range(2, 5))
        body += word_paragraph('<w:t/><w:t xml:space="preserve">  Chinese 中文 </w:t><w:tab/><w:t>終 </w:t><w:br/>')
        body += (
            "<w:tbl><w:tr><w:tc>" + word_paragraph("<w:t>甲&#13;&#10;乙</w:t><w:br/>")
            + "</w:tc><w:tc/><w:tc>" + word_paragraph("<w:t>丙</w:t>") + "</w:tc></w:tr></w:tbl>"
        )
        path = self.archive("docx", {
            "word/document.xml": word("document", body),
            "word/numbering.xml": word("numbering", numbering),
            "word/styles.xml": word("styles", '<w:style w:styleId="List"><w:pPr><w:numPr>'
                                    '<w:numId w:val="1"/><w:ilvl w:val="0"/></w:numPr></w:pPr></w:style>'),
            "word/footnotes.xml": word("footnotes", '<w:footnote w:id="0">' + styled + '</w:footnote>'
                                       '<w:footnote w:id="1">' + styled + '</w:footnote>'),
            "word/endnotes.xml": word("endnotes", '<w:endnote w:type="continuationSeparator">' + styled
                                      + '</w:endnote><w:endnote w:id="2">' + styled + '</w:endnote>'),
            "word/comments.xml": word("comments", styled),
            "word/header2.xml": word("hdr", styled),
            "word/header1.xml": word("hdr", styled),
            "word/footer1.xml": word("ftr", styled),
        })
        rest = "".join(f"=== word/{part}.xml ===\n1. 章𠀀。\n"
                       for part in ("footnotes", "endnotes", "comments", "header1", "header2", "footer1"))
        self.assert_at_all_buffer_sizes(
            extract_docx_all_text, path,
            "=== word/document.xml ===\n1. 章𠀀。\n1.a) child\n• list\n✓ list\n➤ list\n"
            "  Chinese 中文 \t終 \n\n甲\n乙\t\t丙\n" + rest,
            include_part_headings=True,
        )
        self.assert_at_all_buffer_sizes(
            extract_docx_all_text, path,
            "章𠀀。\nchild\nlist\nlist\nlist\n  Chinese 中文 \t終 \n\n甲\r\n乙\t\t丙\n"
            + "章𠀀。\n" * 6,
            include_numbering=False, normalize_newlines=False,
        )

    def test_odt_mixed_content_lists_and_table(self):
        content = f"""<root xmlns:text="{TEXT}" xmlns:table="{TABLE}">
 <text:h>𠀀標題</text:h>
 <text:p> 開頭<text:span>Hello <text:span>世界</text:span>！</text:span>尾
 <text:s text:c="3"/>後<text:tab/>TAB<text:line-break/>新行<text:span/>。</text:p>
 <text:p/>
 <text:list><text:list-item><text:p>一</text:p><text:list><text:list-item>
 <text:p>二</text:p></text:list-item></text:list></text:list-item></text:list>
 <table:table><table:table-row><table:table-cell><text:p>A&#13;&#10;A2</text:p>
 <text:p>B<text:line-break/></text:p></table:table-cell><table:table-cell/>
 <table:table-cell><text:p>C</text:p></table:table-cell></table:table-row></table:table>
</root>"""
        path = self.archive("odt", {"content.xml": content})
        expected = (
            "\n 𠀀標題\n\n  開頭Hello 世界！尾\n    後\tTAB\n新行。\n\n "
            "\n\n - 一\n\n   - 二\n\n A\nA2\nB\t\tC\n\n"
        )
        self.assert_at_all_buffer_sizes(extract_odt_all_text, path, expected)
        self.assert_at_all_buffer_sizes(extract_odt_all_text, path, expected.replace("A\nA2", "A\r\nA2"),
                                        normalize_newlines=False)

    def test_docx_nested_tables_keep_outer_cell_order(self):
        inner = (
            "<w:tbl><w:tr><w:tc>" + word_paragraph("<w:t>inner A</w:t>")
            + "</w:tc><w:tc>" + word_paragraph("<w:t>inner B</w:t>") + "</w:tc></w:tr></w:tbl>"
        )
        outer = (
            "<w:tbl><w:tr><w:tc>" + word_paragraph("<w:t>before</w:t>") + inner
            + word_paragraph("<w:t>after</w:t>") + "</w:tc><w:tc>"
            + word_paragraph("<w:t>next</w:t>") + "</w:tc></w:tr></w:tbl>"
        )
        path = self.archive("docx", {"word/document.xml": word("document", outer)})
        self.assert_at_all_buffer_sizes(
            extract_docx_all_text, path, "before\ninner A\tinner B\nafter\tnext\n"
        )

    def test_odt_preserves_text_in_unrecognized_namespaces(self):
        path = self.archive("odt", {
            "content.xml": '<root xmlns:text="urn:text"><text:p>漢𠀀<text:span> span</text:span>'
                           '終 &amp; <![CDATA[raw]]></text:p></root>',
        })
        self.assert_at_all_buffer_sizes(extract_odt_all_text, path, "漢𠀀 span終 & raw")

    def test_malformed_long_epub_reference(self):
        path = self.epub("<p>&" + "unknown" * 20 + " invalid</p>")
        for size in BUFFER_SIZES:
            with self.subTest(buffer_size=size), patch.object(_xml_stream, "XML_BUFFER_SIZE", size):
                with self.assertRaises(ParseError):
                    extract_epub_all_text(path)

    def test_no_full_content_entry_reads(self):
        docx = self.archive("docx", {"word/document.xml": word("document", word_paragraph("<w:t>A</w:t>")),
                                     "word/styles.xml": word("styles", ""), "word/numbering.xml": word("numbering", "")})
        odt = self.archive("odt", {"content.xml": f'<text:p xmlns:text="{TEXT}">B</text:p>'})
        epub = self.epub("<html><p>C</p></html>")
        original_read = ZipFile.read
        original_entry_read = ZipExtFile.read
        metadata = ("META-INF/container.xml", "OPS/book.opf")

        def metadata_only(archive, name, *args, **kwargs):
            self.assertIn(name, metadata)
            return original_read(archive, name, *args, **kwargs)

        def bounded_read(entry, size=-1):
            if entry.name not in metadata:
                self.assertGreater(size, 0)
                self.assertLessEqual(size, _xml_stream.XML_BUFFER_SIZE)
            return original_entry_read(entry, size)

        with patch.object(ZipFile, "read", metadata_only), patch.object(ZipExtFile, "read", bounded_read):
            self.assertEqual(extract_docx_all_text(docx), "A\n")
            self.assertEqual(extract_odt_all_text(odt), "B\n")
            self.assertEqual(extract_epub_all_text(epub), "C\n\nlast\n\n")

    def test_missing_and_empty_documents(self):
        self.assertEqual(extract_docx_all_text(self.archive("docx", {})), "")
        self.assertEqual(extract_odt_all_text(self.archive("odt", {"content.xml": "<root/>"})), "")
        with self.assertRaisesRegex(ValueError, "content.xml"):
            extract_odt_all_text(self.archive("odt", {}))
        with self.assertRaisesRegex(ValueError, "container.xml"):
            extract_epub_all_text(self.archive("epub", {}))
        self.assertEqual(extract_epub_all_text(self.epub("<html/>")), "\nlast\n\n")

    def test_parse_error_closes_archive_and_entries(self):
        malformed = [
            (extract_docx_all_text, self.archive("docx", {"word/numbering.xml": "<bad>"})),
            (extract_odt_all_text, self.archive("odt", {"content.xml": "<bad>"})),
            (extract_epub_all_text, self.epub("<html><!-- unclosed")),
        ]
        original_open = ZipFile.open
        opened = []

        def record_open(archive, *args, **kwargs):
            entry = original_open(archive, *args, **kwargs)
            opened.append((archive, entry))
            return entry

        with patch.object(ZipFile, "open", record_open), patch.object(_xml_stream, "XML_BUFFER_SIZE", 1):
            for extractor, path in malformed:
                with self.subTest(path=path), self.assertRaises(ParseError):
                    extractor(path)
        self.assertTrue(opened)
        for archive, entry in opened:
            self.assertIsNone(archive.fp)
            self.assertTrue(entry.closed)


if __name__ == "__main__":
    unittest.main()
