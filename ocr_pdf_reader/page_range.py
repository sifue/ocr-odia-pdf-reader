from __future__ import annotations

from typing import List


def parse_page_ranges(pages: str) -> List[int]:
    """ページ範囲文字列を1始まりのページ番号配列に展開する。"""
    normalized = pages.strip()
    if not normalized:
        raise ValueError("ページ範囲が空です。例: 1-30 または 1,3,5-8")

    results = set()
    for chunk in normalized.split(","):
        part = chunk.strip()
        if not part:
            raise ValueError(f"不正なページ範囲です: {pages}")

        if "-" in part:
            bounds = [value.strip() for value in part.split("-", maxsplit=1)]
            if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                raise ValueError(f"不正なページ範囲です: {part}")

            start = int(bounds[0])
            end = int(bounds[1])
            if start <= 0 or end <= 0 or start > end:
                raise ValueError(f"不正なページ範囲です: {part}")

            for page in range(start, end + 1):
                results.add(page)
            continue

        if not part.isdigit():
            raise ValueError(f"不正なページ指定です: {part}")

        page = int(part)
        if page <= 0:
            raise ValueError(f"ページ番号は1以上で指定してください: {part}")
        results.add(page)

    return sorted(results)


def normalize_page_ranges(pages: str) -> str:
    """Azure API に渡せる pages 文字列として正規化する。"""
    page_numbers = parse_page_ranges(pages)
    if not page_numbers:
        raise ValueError("ページ範囲が空です。")

    ranges = []
    range_start = page_numbers[0]
    previous = page_numbers[0]

    for current in page_numbers[1:]:
        if current == previous + 1:
            previous = current
            continue

        ranges.append(_format_range(range_start, previous))
        range_start = current
        previous = current

    ranges.append(_format_range(range_start, previous))
    return ",".join(ranges)


def ensure_pages_within_limit(page_numbers: List[int], total_pages: int) -> None:
    """指定ページがPDFの総ページ数内に収まることを確認する。"""
    if not page_numbers:
        raise ValueError("ページ範囲が空です。")

    overflow_pages = [page for page in page_numbers if page > total_pages]
    if overflow_pages:
        raise ValueError(
            f"指定ページがPDFの総ページ数を超えています。総ページ数: {total_pages}, 不正ページ: {overflow_pages}"
        )


def _format_range(start: int, end: int) -> str:
    if start == end:
        return str(start)
    return f"{start}-{end}"
