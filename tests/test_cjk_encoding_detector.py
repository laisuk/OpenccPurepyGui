import unittest
from unittest.mock import patch

from helpers.cjk_encoding_detector import (
    MAX_HEURISTIC_SAMPLE_SIZE,
    _DistributionAnalysis,
    _classify_utf8,
    _is_assigned_cp932_extension,
    _probe_shift_jis,
    detect_cjk_encoding,
)


class TestCjkEncodingDetector(unittest.TestCase):
    FOUR = bytes.fromhex("90308130")
    GB_PAIRS = "这是一个中文文件，文字内容包括常见的中国文字和标点符号。".encode("gb2312")

    def test_gb18030_resumes_after_four_byte_signatures(self):
        signatures = self.FOUR * 2
        self.assertIsNone(detect_cjk_encoding(signatures).encoding)
        mixed = signatures + self.GB_PAIRS
        result = detect_cjk_encoding(mixed)
        self.assertEqual("gb18030", result.encoding)
        self.assertEqual(
            detect_cjk_encoding(self.GB_PAIRS).confidence,
            result.confidence,
        )
        for suffix in ("ff", "81308030", "8431a530", "fe39fe39"):
            with self.subTest(suffix=suffix):
                self.assertIsNone(
                    detect_cjk_encoding(mixed + bytes.fromhex(suffix)).encoding,
                )

    def test_gb18030_distinguishes_clipped_sample_from_eof(self):
        limit = 128 * 1024
        mixed = self.GB_PAIRS + self.FOUR
        for prefix in range(1, len(self.FOUR)):
            with self.subTest(prefix=prefix):
                data = mixed.ljust(limit - prefix, b" ") + self.FOUR
                self.assertEqual("gb18030", detect_cjk_encoding(data).encoding)
                self.assertIsNone(detect_cjk_encoding(data[:limit]).encoding)
                malformed = data[:limit - 1] + b"\xff" + data[limit:]
                self.assertIsNone(detect_cjk_encoding(malformed).encoding)

    def test_existing_legacy_encodings(self):
        fixtures = (
                    (
                        "big5",
                        "這是一個中文文件，文字內容包括常見的中國文字和標點符號。".encode("big5"),
        ),
            ("gb18030", self.GB_PAIRS),
            (
                "shift_jis",
                "これはひらがなの文章です。日本語の文字コードを判定します。".encode(
                    "shift_jis",
                ),
            ),
        )
        for encoding, data in fixtures:
            with self.subTest(encoding=encoding):
                self.assertEqual(encoding, detect_cjk_encoding(data).encoding)

    JAPANESE = (
        "これはひらがなの文章です。日本語の文字コードを判定します。"
        "きょうはよい天気なので、みんなで公園へ出かけました。"
    ).encode("shift_jis")

    def test_cp932_extensions_preserve_shift_jis_score(self):
        score = _probe_shift_jis(self.JAPANESE, len(self.JAPANESE))
        self.assertGreater(score, 0.20)
        for pair in ("①", "Ⅰ", "髙", "﨑", "\ue000", "\ue757"):
            with self.subTest(pair=pair):
                extension = pair.encode("cp932")
                self.assertTrue(_is_assigned_cp932_extension(*extension))
                data = self.JAPANESE + extension
                self.assertEqual(score, _probe_shift_jis(data, len(data)))
                self.assertEqual("shift_jis", detect_cjk_encoding(data).encoding)

    def test_cp932_rejects_invalid_and_unassigned_pairs(self):
        for hex_pair in ("873f", "877f", "879d", "edff", "eeed", "fc4c", "fcfd"):
            with self.subTest(hex_pair=hex_pair):
                pair = bytes.fromhex(hex_pair)
                with self.assertRaises(UnicodeDecodeError):
                    pair.decode("cp932")
                self.assertFalse(_is_assigned_cp932_extension(*pair))
                data = self.JAPANESE + pair
                self.assertEqual(0.01, _probe_shift_jis(data, len(data)))

    def test_cp932_extension_interrupts_hiragana_context(self):
        data = "あ".encode("shift_jis") + "①".encode("cp932")
        repeated = data * 20
        with patch.object(_DistributionAnalysis, "get_confidence", return_value=0.01):
            self.assertEqual(0.01, _probe_shift_jis(repeated, len(repeated)))
            adjacent = "あ".encode("shift_jis") * 20
            self.assertGreater(_probe_shift_jis(adjacent, len(adjacent)), 0.01)

    def test_cp932_distinguishes_clipped_sample_from_eof(self):
        limit = MAX_HEURISTIC_SAMPLE_SIZE
        for lead in (0x82, 0x87, 0xED, 0xEE, 0xF0, 0xFC):
            with self.subTest(lead=lead):
                trail = 0xA0 if lead == 0x82 else 0x40
                data = self.JAPANESE.ljust(limit - 1, b" ") + bytes((lead, trail))
                self.assertEqual("shift_jis", detect_cjk_encoding(data).encoding)
                self.assertEqual(0.01, _probe_shift_jis(data[:limit], limit))
                self.assertGreater(_probe_shift_jis(data, limit), 0.20)
        invalid = self.JAPANESE.ljust(limit - 2, b" ") + b"\xfc\x4c "
        self.assertEqual(0.01, _probe_shift_jis(invalid, limit))

    def test_gb18030_pointer_ranges(self):
        for pointer, valid in (
                (0, True), (39419, True), (39420, False), (188999, False),
                (189000, True), (1237575, True), (1237576, False),
        ):
            with self.subTest(pointer=pointer):
                lead, remainder = divmod(pointer, 12600)
                digit, remainder = divmod(remainder, 1260)
                low_lead, low_digit = divmod(remainder, 10)
                pair = bytes((
                    lead + 0x81,
                    digit + 0x30,
                    low_lead + 0x81,
                    low_digit + 0x30,
                ))
                data = self.GB_PAIRS + pair + self.GB_PAIRS
                self.assertEqual(
                    "gb18030" if valid else None,
                    detect_cjk_encoding(data).encoding,
                )

    def test_unicode_detection_order(self):
        for encoding, bom in (
                ("utf-16le", b"\xff\xfe"), ("utf-16be", b"\xfe\xff"),
                ("utf-32le", b"\xff\xfe\x00\x00"), ("utf-32be", b"\x00\x00\xfe\xff"),
                ("utf-8-sig", b"\xef\xbb\xbf"),
        ):
            with self.subTest(encoding=encoding):
                codec = "utf-8" if encoding == "utf-8-sig" else encoding
                result = detect_cjk_encoding(bom + "Hello 世界".encode(codec))
                self.assertEqual(
                    (encoding, len(bom)),
                    (result.encoding, result.bom_size),
                )
        for encoding in ("ascii", "utf-16le", "utf-16be"):
            self.assertEqual(
                encoding,
                detect_cjk_encoding("Hello!".encode(encoding)).encoding,
            )
        self.assertEqual("utf-8", detect_cjk_encoding("こんにちは🌍".encode()).encoding)

    def test_strict_utf8_rejects_malformed_and_incomplete_sequences(self):
        for hex_data in (
                "80",
                "c080",
                "e08080",
                "eda080",
                "f0808080",
                "f4908080",
                "e381",
                "f09f8c",
        ):
            with self.subTest(hex_data=hex_data):
                self.assertIsNone(_classify_utf8(bytes.fromhex(hex_data)))
