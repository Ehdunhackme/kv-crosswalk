"""Build sparse, prefix-causal alignment rows from exact byte offsets."""

from bisect import bisect_right


def byte_spans(text, offsets):
    ends = [0]
    for char in text:
        ends.append(ends[-1] + len(char.encode("utf-8")))
    cursor = 0
    spans = []
    for start, end in offsets:
        if start != cursor or not start < end <= len(text):
            raise ValueError("Need an exact partition of the input. Ambiguous tokenizer offsets.")
        spans.append((ends[start], ends[end]))
        cursor = end
    if cursor != len(text):
        raise ValueError("Incomplete tokenizer offsets.")
    return spans


def align(source, target, method):
    if method not in {"last", "pool"}:
        raise ValueError(method)
    edges = [end for _, end in source]
    rows = []
    for start, end in target:
        last = bisect_right(edges, end) - 1
        if last < 0:
            rows.append([])
            continue
        if method == "last" or edges[last] <= start:
            rows.append([(last, 1.0)])
            continue
        first = bisect_right(edges, start)
        spans = [(i, edges[i] - max(start, source[i][0])) for i in range(first, last + 1)]
        total = sum(width for _, width in spans)
        rows.append([(i, width / total) for i, width in spans])
    return rows
