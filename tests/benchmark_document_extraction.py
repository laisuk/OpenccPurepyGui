"""Reproduce extraction benchmarks with the working-tree or baseline helpers.

Run from the repository root. Each invocation measures one format in a fresh
process. Supply an existing document path or omit it for generated DOCX/ODT.
"""

import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
import types
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def generated_document(path, kind):
    line = "繁體中文與 English punctuation。𠀀 " * 6
    if kind == "docx":
        ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        entry = "word/document.xml"
        start = f'<w:document xmlns:w="{ns}"><w:body>'
        paragraph = f"<w:p><w:r><w:t>{line}</w:t></w:r></w:p>"
        end = "</w:body></w:document>"
    else:
        ns = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
        entry = "content.xml"
        start = f'<root xmlns:text="{ns}">'
        paragraph = f"<text:p>{line}</text:p>"
        end = "</root>"
    with ZipFile(path, "w", ZIP_DEFLATED) as archive, archive.open(
            entry,
            "w",
    ) as stream:
        stream.write(start.encode())
        block = paragraph.encode() * 1000
        for _ in range(50):
            stream.write(block)
        stream.write(end.encode())


def extractor(kind, revision):
    name = "epub_helper" if kind == "epub" else "openxml_helper"
    if revision:
        module = types.ModuleType("baseline_" + name)
        sys.modules[module.__name__] = module
        source = subprocess.check_output(
            ["git", "show", f"{revision}:openxml_module/{name}.py"], cwd=str(ROOT),
        )
        exec(compile(source, module.__name__, "exec"), module.__dict__)
    else:
        from importlib import import_module

        module = import_module("openxml_module." + name)
    return getattr(module, f"extract_{kind}_all_text")


def peak_working_set():
    if os.name != "nt":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_ulong),
            ("faults", ctypes.c_ulong),
            ("peak_working_set", ctypes.c_size_t),
            ("remaining", ctypes.c_size_t * 7),
        ]

    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = ctypes.c_void_p
    get_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if get_info(get_process(), ctypes.byref(counters), counters.size):
        return counters.peak_working_set
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("epub", "docx", "odt"))
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--baseline", metavar="GIT_REVISION")
    args = parser.parse_args()
    if args.kind == "epub" and args.path is None:
        parser.error("epub requires a document path")

    extract = extractor(args.kind, args.baseline)
    with tempfile.TemporaryDirectory() as folder:
        path = args.path
        if path is None:
            path = Path(folder) / ("large." + args.kind)
            generated_document(path, args.kind)
        with ZipFile(path) as archive:
            print(
                "Largest ZIP entry (bytes):",
                max(entry.file_size for entry in archive.infolist()),
            )

        times = []
        for _ in range(3):
            started = time.perf_counter()
            result = extract(path)
            times.append(time.perf_counter() - started)
            del result
        print(
            "Seconds:",
            [round(value, 4) for value in times],
            "median:",
            round(statistics.median(times), 4),
        )
        print(
            "Peak process working set before tracemalloc (bytes):",
            peak_working_set(),
        )
        tracemalloc.start()
        result = extract(path)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print("Peak Python-tracked bytes:", peak)
        print("Unicode characters:", len(result))
        print("SHA-256 (UTF-8):", hashlib.sha256(result.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    main()
