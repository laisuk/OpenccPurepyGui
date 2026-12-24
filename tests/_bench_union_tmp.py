from pathlib import Path
from time import perf_counter
from opencc_purepy import OpenCC
from opencc_purepy.union_cache import UnionKey
from opencc_purepy import core


def bench(name, fn):
    t0 = perf_counter()
    out = fn()
    t1 = perf_counter()
    print(f"{name}_ms={(t1 - t0) * 1000:.1f} len={len(out)}")


def main():
    text = Path(r"ChangFeng_Simp.txt").read_text(encoding="utf-8")
    cc = OpenCC("s2t")
    union = cc.union_cache.ensure_indexed(UnionKey.S2T)
    ranges = cc.get_split_ranges(text, inclusive=True)
    print(f"text_len={len(text)} ranges={len(ranges)}")
    bench("convert_union_direct", lambda: OpenCC.convert_union(text, union))
    bench("union_replace_current", lambda: cc.union_replace(text, union))
    orig_pool = core.Pool
    try:
        class DisabledPool:
            def __init__(self, *a, **k):
                raise AssertionError("pool should not be used")

        core.Pool = DisabledPool
        # emulate serial branch by forcing threshold miss
        orig_get_split_ranges = cc.get_split_ranges

        def same_ranges(t, inclusive=True):
            return ranges

        cc.get_split_ranges = same_ranges
        orig_cpu_count = core.cpu_count
        core.cpu_count = lambda: 1

        # patch branch condition by wrapping method logic locally
        def serial_union_replace():
            return "".join(OpenCC.convert_union(text[s:e], union) for (s, e) in ranges)

        bench("union_replace_serial", serial_union_replace)
    finally:
        core.Pool = orig_pool
        core.cpu_count = orig_cpu_count


if __name__ == "__main__":
    main()
