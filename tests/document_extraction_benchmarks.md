# Streaming document extraction benchmarks

The baseline is commit `d8c1db5`. Both implementations ran on the same Windows machine with CPython 3.13.17 and
identical input archives. Each row uses three extraction runs in a fresh process. The process peak is the Windows peak
working set sampled after the timing runs and before starting `tracemalloc`. The separate Python-tracked peak comes from
a fourth, instrumented extraction. Memory figures are in bytes.

| Input                             | Largest ZIP entry | Median seconds, baseline → streaming | Peak Python-tracked bytes, baseline → streaming | Peak process bytes, baseline → streaming | Output characters, baseline → streaming | UTF-8 match |
|-----------------------------------|------------------:|-------------------------------------:|------------------------------------------------:|-----------------------------------------:|----------------------------------------:|-------------|
| `56-books.epub`                   |           334,696 |                      1.9353 → 0.9545 |                        536,185,092 → 31,478,243 |                 600,588,288 → 64,593,920 |                   7,476,433 → 7,476,976 | Changed     |
| Generated DOCX, 50,000 paragraphs |        14,550,113 |                      0.2343 → 0.2035 |                         85,767,084 → 67,622,642 |                 145,461,248 → 94,240,768 |                   8,450,000 → 8,450,000 | Yes         |
| Generated ODT, 50,000 paragraphs  |        13,750,073 |                      0.1327 → 0.1265 |                         84,957,242 → 67,612,915 |                 143,826,944 → 93,822,976 |                   8,450,000 → 8,450,000 | Yes         |
| Local `large.docx` fixture        |        13,000,113 |                      0.8593 → 0.7371 |                         45,692,884 → 16,816,026 |                  93,978,624 → 44,109,824 |                   2,100,000 → 2,100,000 | Yes         |
| Local `large.odt` fixture         |        12,800,123 |                      0.5251 → 0.4966 |                         41,542,335 → 14,405,927 |                  89,845,760 → 42,135,552 |                   1,800,000 → 1,800,000 | Changed     |
| `OneDay.docx`                     |             2,602 |                      0.0006 → 0.0005 |                                99,097 → 106,536 |                  25,448,448 → 24,924,160 |                               271 → 271 | Yes         |
| `TengWangGeXu.odt`                |             8,965 |                      0.0005 → 0.0004 |                                97,602 → 103,130 |                  25,673,728 → 25,260,032 |                               942 → 942 | Changed     |

The local large Office fixtures are from the `opencc-office-converter` extraction tests in the neighboring
`pdfium-helper` checkout. The generated large Office inputs use a single content entry. Sub-millisecond results for the
small documents are too short to infer a meaningful speed difference.

| Input              | Baseline seconds       | Streaming seconds      |
|--------------------|------------------------|------------------------|
| `56-books.epub`    | 1.9353, 2.5904, 1.8808 | 0.9545, 0.9561, 0.9494 |
| Generated DOCX     | 0.2343, 0.2367, 0.2337 | 0.2081, 0.2016, 0.2035 |
| Generated ODT      | 0.1327, 0.1373, 0.1314 | 0.1185, 0.1338, 0.1265 |
| Local `large.docx` | 0.8593, 0.8343, 0.8718 | 0.7775, 0.7371, 0.7325 |
| Local `large.odt`  | 0.5075, 0.5273, 0.5251 | 0.5012, 0.4966, 0.4924 |
| `OneDay.docx`      | 0.0008, 0.0006, 0.0006 | 0.0006, 0.0005, 0.0005 |
| `TengWangGeXu.odt` | 0.0007, 0.0005, 0.0004 | 0.0006, 0.0004, 0.0004 |

Matching outputs were also compared directly as UTF-8 bytes. The entire large ODT output matched an explicit
reading-order fixture. The real EPUB produced identical streaming output at 4 KiB, 32 KiB and 64 KiB read sizes.

## SHA-256 of UTF-8 output

| Input                        | Baseline                                                           | Streaming                                                          |
|------------------------------|--------------------------------------------------------------------|--------------------------------------------------------------------|
| `56-books.epub`              | `fc9ff990904c01ad5d26606b820f9008f4f0e95080a8902b00a1bcc636e8d1c5` | `f91b42db291e0efc364a01c192940c70ca834e6eae3b8461e3ce26a07cecf5cc` |
| Both generated Office inputs | `00ec0478752618bc6c2cd27990eb389969b73021e7b9e177a38d5bc54f79e087` | Same                                                               |
| Local `large.docx`           | `851397f86ccbd00bcb3c85ae79eec892d2f0e2c5019456e8f36422c79d2e9de0` | Same                                                               |
| Local `large.odt`            | `5900042f20eba3ab05031b031a2d8ca254a79ba540382d92cd63345546591790` | `531ab36481c948ba1d1d92434b20cd3a1004ac2dbdcda2282ae79e140cea10f5` |
| `OneDay.docx`                | `9544ebac000ee7445d966805b1f87801e81393a4012699c32b3d64949a49619c` | Same                                                               |
| `TengWangGeXu.odt`           | `6619ee89fd412d402a0fd88e9784e9ff28c835080475ba459b733e83ca09a809` | `672ef11512889d8df375e4e2487eb1cdc936f5c311c46779c939ded9c9934d91` |

## Correctness changes

- The old EPUB and ODT code emitted a parent's leading text at its end event, after nested inline content. ElementTree
  also does not guarantee complete text or tail data on a start event or complete tail data when an end event is
  delivered. Callback order now follows the source. In one real EPUB heading, `目录` now precedes `CONTENTS`. In the
  large ODT fixture, `漢𠀀` now precedes ` span`. The real ODT title's trailing inline space now stays after the title.
- EPUB skip depth now follows element events, including empty elements, and visible text after excluded subtrees is
  emitted. Whitespace state spans callbacks and inline tags. The sanitizer preserves the complete spelling of unknown
  names, including names with a known HTML prefix, and leaves comments and CDATA literal. It skips complete internal and
  external DOCTYPE declarations. Soft hyphens are removed before collapsing whitespace.
- Nested tables retain their enclosing cell. Recognized ODT table rows omit XML formatting whitespace between paragraphs
  and cells. Ordinary ODT character data outside tables, including text in nonstandard namespaces, is emitted in source
  order.

## Allocation and compatibility notes

- Content entries and DOCX numbering and styles stream from the ZIP in 64 KiB reads. Expat events eliminate retained XML
  element trees. EPUB sanitization carries partial tokens across reads. Output is coalesced into blocks and joined once.
  This removes whole-entry XHTML decoding and re-encoding, chapter strings, per-character output lists, and whole-output
  newline passes. Table cells defer trailing line breaks and write the rest directly to the output.
- Retaining ElementTree as the content parser would still require a separate way to emit text and tail data in order.
  The Expat implementation was selected for its ordered callbacks and the measured results. A trial with `StringIO` used
  about 84.5 MB of Python-tracked peak memory on both generated Office inputs. The chunk buffer reduced that to about
  67.6 MB. DOCX character-data coalescing reduced callback overhead on the entity-heavy large fixture.
- XHTML retains UTF-8 decoding with replacement and accepts a UTF-8 BOM. Embedded declarations do not switch the decoder
  to another charset. Parsing still requires XML-shaped XHTML, including balanced tags and well-formed references.
  Malformed input raises `ElementTree.ParseError`, and the streaming sanitizer can report a different error position or
  message. External entities are never fetched. EPUB ignores DTD-defined entities and preserves unknown named references
  literally.
- Small EPUB container and OPF metadata retain their existing parsers, including the OPF DOCTYPE handling. The final
  string and its output blocks coexist briefly at the final join. Extremely large XML tokens and explicit whitespace
  counts can still require substantial memory. The regression suite was exercised on Python 3.8 and 3.13. The packaged
  GUI executable was not rebuilt.

## Reproduce

From the repository root, run `python tests/benchmark_document_extraction.py epub PATH --baseline d8c1db5` and repeat
without `--baseline`. Use `docx` or `odt` for Office and omit the path to generate the large input. Each invocation
reports the individual timings, both memory measures on Windows, the character count, and the output digest.
