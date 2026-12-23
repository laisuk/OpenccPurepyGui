from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Dict, Iterable, Iterator, Mapping, Optional, Tuple, Union

DeTofuPairs = Union[Mapping[str, str], Iterable[Tuple[str, str]]]


class DeTofuLevel(IntEnum):
    """Minimum CJK Unified Ideographs extension to replace."""

    ExtB = 0
    ExtC = 1
    ExtD = 2
    ExtE = 3
    ExtF = 4
    ExtG = 5
    ExtH = 6
    ExtI = 7


@dataclass(frozen=True)
class DeTofuEntry:
    """A single unsupported-character fallback mapping."""

    tofu: str
    fallback: str
    extension: DeTofuLevel


_BUILTIN_ENTRIES: Optional[tuple[DeTofuEntry, ...]] = None


def parse_level(value: Optional[str]) -> DeTofuLevel:
    """Parse a DeTofu level name.

    Args:
        value: Level name such as ``all``, ``ext-b``, or ``ext-c``.

    Returns:
        The normalized minimum extension level.

    Raises:
        TypeError: If ``value`` is ``None``.
        ValueError: If the level name is unsupported.
    """
    if value is None:
        raise TypeError("value must not be None")

    value = value.strip().lower()

    if value in ("all", "ext-b", "extb", "b"):
        return DeTofuLevel.ExtB
    if value in ("ext-c", "extc", "c"):
        return DeTofuLevel.ExtC
    if value in ("ext-d", "extd", "d"):
        return DeTofuLevel.ExtD
    if value in ("ext-e", "exte", "e"):
        return DeTofuLevel.ExtE
    if value in ("ext-f", "extf", "f"):
        return DeTofuLevel.ExtF
    if value in ("ext-g", "extg", "g"):
        return DeTofuLevel.ExtG
    if value in ("ext-h", "exth", "h"):
        return DeTofuLevel.ExtH
    if value in ("ext-i", "exti", "i"):
        return DeTofuLevel.ExtI

    raise ValueError(
        "Supported DeTofu levels: all, ext-b, ext-c, ext-d, "
        "ext-e, ext-f, ext-g, ext-h, ext-i.",
    )


def _try_parse_level(value: Optional[str]) -> Optional[DeTofuLevel]:
    try:
        return parse_level(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _first_scalar(value: Optional[str]) -> Optional[str]:
    if not value:
        return None

    # Normal Python non-BMP char: already one scalar.
    first = value[0]

    # Defensive support for explicit UTF-16 surrogate-pair strings.
    if (
            0xD800 <= ord(first) <= 0xDBFF
            and len(value) >= 2
            and 0xDC00 <= ord(value[1]) <= 0xDFFF
    ):
        high = ord(first)
        low = ord(value[1])
        cp = 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)
        return chr(cp)

    return first


def _enumerate_scalars(text: str) -> Iterator[str]:
    i = 0
    while i < len(text):
        ch = text[i]

        if (
                0xD800 <= ord(ch) <= 0xDBFF
                and i + 1 < len(text)
                and 0xDC00 <= ord(text[i + 1]) <= 0xDFFF
        ):
            high = ord(ch)
            low = ord(text[i + 1])
            cp = 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)
            yield chr(cp)
            i += 2
        else:
            yield ch
            i += 1


def parse_entries(text: str) -> tuple[DeTofuEntry, ...]:
    """Parse tab-separated DeTofu mappings.

    Blank lines, comments, malformed rows, and rows with unknown extension
    levels are ignored. Only the first Unicode scalar from each mapping field
    is used.

    Args:
        text: Mapping text in ``tofu<TAB>fallback<TAB>level`` format.

    Returns:
        The valid parsed entries in input order.
    """
    entries = []

    if not text:
        return tuple(entries)

    for raw_line in text.splitlines():
        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        parts = line.split("\t")
        if len(parts) < 3:
            continue

        tofu = _first_scalar(parts[0].strip())
        fallback = _first_scalar(parts[1].strip())
        extension = _try_parse_level(parts[2])

        if tofu is None or fallback is None or extension is None:
            continue

        entries.append(DeTofuEntry(tofu, fallback, extension))

    return tuple(entries)


def _builtin_tofu_path() -> Path:
    return Path(__file__).parent / "dicts" / "CharactersTofu.txt"


def get_builtin_entries() -> tuple[DeTofuEntry, ...]:
    """Return the lazily loaded built-in DeTofu entries."""
    global _BUILTIN_ENTRIES

    if _BUILTIN_ENTRIES is None:
        path = _builtin_tofu_path()

        if not path.exists():
            _BUILTIN_ENTRIES = tuple()
        else:
            _BUILTIN_ENTRIES = parse_entries(path.read_text(encoding="utf-8"))

    return _BUILTIN_ENTRIES


class DeTofuMap:
    """A character fallback map filtered by CJK extension level."""

    def __init__(self, level: DeTofuLevel, mapping: Dict[str, str]) -> None:
        self._level = level
        self._map = mapping

    @classmethod
    def builtin(cls, level: DeTofuLevel) -> "DeTofuMap":
        """Create a map from the packaged DeTofu dictionary."""
        mapping: Dict[str, str] = {}

        for entry in get_builtin_entries():
            if entry.extension >= level:
                mapping[entry.tofu] = entry.fallback

        return cls(level, mapping)

    def with_custom_file(self, path: Union[str, Path]) -> "DeTofuMap":
        """Merge compatible DeTofu entries from a UTF-8 text file."""
        text = Path(path).read_text(encoding="utf-8")
        return self._with_custom_entries(parse_entries(text))

    def with_custom_pairs(
        self,
        pairs: Union[
            Mapping[str, str],
            Iterable[Tuple[str, str]],
        ],
    ) -> "DeTofuMap":
        """Merge custom character fallback pairs into this map.

        Only the first Unicode scalar of each key and value is used. Later
        pairs replace earlier mappings.
        """
        items = pairs.items() if isinstance(pairs, Mapping) else pairs

        for key, value in items:
            tofu = _first_scalar(str(key))
            fallback = _first_scalar(value)

            if tofu is not None and fallback is not None:
                self._map[tofu] = fallback

        return self

    def convert(self, text: Optional[str]) -> str:
        """Replace mapped characters while preserving all other text."""
        if not text or not self._map:
            return text or ""

        return "".join(self._map.get(ch, ch) for ch in _enumerate_scalars(text))

    def _with_custom_entries(self, entries: Iterable[DeTofuEntry]) -> "DeTofuMap":
        for entry in entries:
            if entry.extension >= self._level:
                self._map[entry.tofu] = entry.fallback

        return self


def detofu(
    text: Optional[str],
    level: Union[DeTofuLevel, str] = DeTofuLevel.ExtB,
) -> str:
    """Replace unsupported CJK extension characters with built-in fallbacks.

    Args:
        text: Text to process. ``None`` is treated as an empty string.
        level: Minimum extension level to replace, as an enum or level name.

    Returns:
        Text with applicable fallback characters substituted.

    Raises:
        ValueError: If a string level name is unsupported.
    """
    if isinstance(level, str):
        level = parse_level(level)

    return DeTofuMap.builtin(level).convert(text)
