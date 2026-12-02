"""Monotonic one-to-one token alignment via minimum edit distance."""

from __future__ import annotations


def align_tokens(teacher_tokens: list[str], student_tokens: list[str]) -> list[tuple[int, int]]:
    n, m = len(teacher_tokens), len(student_tokens)
    if not n or not m:
        return []

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        row, prev = dp[i], dp[i - 1]
        a = teacher_tokens[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a == student_tokens[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)

    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        cost = 0 if teacher_tokens[i - 1] == student_tokens[j - 1] else 1
        if dp[i][j] == dp[i - 1][j - 1] + cost:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def select_top_m(pairs: list[tuple[int, int]], importance: list[float], m: int) -> list[tuple[int, int]]:
    if len(pairs) <= m:
        return pairs
    ranked = sorted(pairs, key=lambda pair: importance[pair[0]], reverse=True)[:m]
    return sorted(ranked)
