import unittest

from helpers.cjk_encoding_detector import detect_cjk_encoding


class TestCjkEncodingDetector(unittest.TestCase):
    FOUR = bytes.fromhex("90308130")
    GB_PAIRS = "这是一个中文文件，文字内容包括常见的中国文字和标点符号。".encode("gb2312")

    def test_gb18030_resumes_after_four_byte_signatures(self):
        signatures = self.FOUR * 2
        self.assertIsNone(detect_cjk_encoding(signatures).encoding)
        mixed = signatures + self.GB_PAIRS
        result = detect_cjk_encoding(mixed)
        self.assertEqual("gb18030", result.encoding)
        self.assertEqual(detect_cjk_encoding(self.GB_PAIRS).confidence, result.confidence)
        for suffix in ("ff", "81308030", "8431a530", "fe39fe39"):
            with self.subTest(suffix=suffix):
                self.assertIsNone(detect_cjk_encoding(mixed + bytes.fromhex(suffix)).encoding)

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
            ("big5", "這是一個中文文件，文字內容包括常見的中國文字和標點符號。".encode("big5")),
            ("gb18030", self.GB_PAIRS),
            ("shift_jis", "これはひらがなの文章です。日本語の文字コードを判定します。".encode("shift_jis")),
        )
        for encoding, data in fixtures:
            with self.subTest(encoding=encoding):
                self.assertEqual(encoding, detect_cjk_encoding(data).encoding)
