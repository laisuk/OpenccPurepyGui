import gc
import sys
import time
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opencc_purepy.core import OpenCC
from opencc_purepy.union_cache import UnionKey

SAMPLE = "潦水尽而寒潭清，烟光凝而暮山紫。俨骖𬴂于上路，访风景于崇阿；临帝子之长洲，得天人之旧馆。层峦耸翠，上出重霄；飞阁流丹，下临无地。"
SIZES = [100, 300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000]


def build_text(size: int) -> str:
    return (SAMPLE * (size // len(SAMPLE) + 1))[:size]


def mean(values: Sequence[float]) -> float:
    return sum(values, 0.0) / len(values) if values else 0.0


def benchmark_one(size: int, rounds: int = 5):
    text = build_text(size)

    cc_segment = OpenCC("s2t")
    dictionaries = [
        cc_segment.dictionary.st_phrases,
        cc_segment.dictionary.st_characters,
    ]
    max_word_length = max(slot[1] for slot in dictionaries)

    cc_union = OpenCC("s2t")
    union = cc_union.union_cache.ensure_indexed(UnionKey.S2T)

    timings = {
        "convert_segment_ms": [],
        "convert_union_indexed_ms": [],
        "union_replace_ms": [],
    }

    for _ in range(rounds):
        gc.collect()

        start = time.perf_counter()
        _ = OpenCC.convert_segment(text, dictionaries, max_word_length)
        end = time.perf_counter()
        timings["convert_segment_ms"].append((end - start) * 1000)

        start = time.perf_counter()
        _ = OpenCC.convert_union_indexed(text, union)
        end = time.perf_counter()
        timings["convert_union_indexed_ms"].append((end - start) * 1000)

        start = time.perf_counter()
        _ = cc_union.union_replace(text, union)
        end = time.perf_counter()
        timings["union_replace_ms"].append((end - start) * 1000)

    return text, timings


def main():
    print("size,convert_segment_ms,convert_union_indexed_ms,union_replace_ms,fastest")
    for size in SIZES:
        text, timings = benchmark_one(size)
        averages = {name: mean(values) for name, values in timings.items()}
        fastest = min(averages, key=averages.get)
        print(
            f"{len(text)},{averages['convert_segment_ms']:.3f},"
            f"{averages['convert_union_indexed_ms']:.3f},"
            f"{averages['union_replace_ms']:.3f},"
            f"{fastest}",
        )


if __name__ == "__main__":
    main()
