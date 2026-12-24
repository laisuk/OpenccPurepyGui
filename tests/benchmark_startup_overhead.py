import gc
import sys
import time
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opencc_purepy.core import OpenCC
from opencc_purepy.dictionary_lib import DictionaryMaxlength
from opencc_purepy.union_cache import UnionCache, UnionKey

SAMPLE_TEXT = "汉字转换测试：意大利的罗马城不是一天里就能建成的。"


def _mean(values: Sequence[float]) -> float:
    return sum(values, 0.0) / len(values) if values else 0.0


def benchmark_startup_overhead(
    rounds: int = 30,
    config: str = "s2t",
    union_key: UnionKey = UnionKey.S2T,
    sample_text: str = SAMPLE_TEXT,
) -> None:
    timings = {
        "dictionary_load_ms": [],
        "union_cache_init_ms": [],
        "first_ensure_indexed_ms": [],
        "opencc_init_total_ms": [],
        "first_convert_ms": [],
        "warm_convert_ms": [],
    }

    for _ in range(rounds):
        gc.collect()

        start = time.perf_counter()
        dictionary = DictionaryMaxlength.new()
        end = time.perf_counter()
        timings["dictionary_load_ms"].append((end - start) * 1000)

        start = time.perf_counter()
        union_cache = UnionCache(dictionary)
        end = time.perf_counter()
        timings["union_cache_init_ms"].append((end - start) * 1000)

        start = time.perf_counter()
        _ = union_cache.ensure_indexed(union_key)
        end = time.perf_counter()
        timings["first_ensure_indexed_ms"].append((end - start) * 1000)

        start = time.perf_counter()
        opencc = OpenCC(config)
        end = time.perf_counter()
        timings["opencc_init_total_ms"].append((end - start) * 1000)

        start = time.perf_counter()
        _ = opencc.convert(sample_text)
        end = time.perf_counter()
        timings["first_convert_ms"].append((end - start) * 1000)

        start = time.perf_counter()
        _ = opencc.convert(sample_text)
        end = time.perf_counter()
        timings["warm_convert_ms"].append((end - start) * 1000)

    print(
        f"rounds={rounds} config={config} union_key={union_key.name} sample_len="
        f"{len(sample_text)}",
    )
    for name, values in timings.items():
        print(
            f"{name}: avg={_mean(values):8.3f} ms"
            f" min={min(values):8.3f} ms"
            f" max={max(values):8.3f} ms",
        )


if __name__ == "__main__":
    benchmark_startup_overhead()
