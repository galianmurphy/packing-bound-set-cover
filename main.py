#!/usr/bin/env python3
"""Exact minimum set cover, least CPU.

Input:  T, then per case "U M" and M lines "k e1 ... ek".
Output: minimum number of subsets covering {0..U-1}, or -1.

Method: dominated subsets are dropped, a greedy cover gives the
first upper bound, then branch-and-bound branches on the uncovered
element with the fewest covering subsets. Two lower bounds prune:
a packing bound (uncovered elements no single subset covers two of)
and the plain coverage bound. A memo of visited uncovered masks
cuts repeated states. Standard library only, no network.
"""
import sys
sys.setrecursionlimit(10000)


def solve_one(universe, subsets):
    full = (1 << universe) - 1
    masks = []
    seen = set()
    for s in subsets:
        m = 0
        for e in s:
            m |= 1 << e
        if m and m not in seen:
            seen.add(m)
            masks.append(m)
    covered = 0
    for m in masks:
        covered |= m
    if covered != full:
        return -1
    # Drop any subset contained in another: it can never help a
    # minimum cover, and removing it shrinks every branch.
    masks.sort(key=lambda m: -bin(m).count("1"))
    kept = []
    for m in masks:
        if not any(m | k == k for k in kept):
            kept.append(m)
    masks = kept
    # covering[e] = indices of subsets containing element e.
    covering = [[] for _ in range(universe)]
    for i, m in enumerate(masks):
        mm = m
        while mm:
            low = mm & -mm
            covering[low.bit_length() - 1].append(i)
            mm ^= low

    # Greedy upper bound: always take the subset covering the most
    # still-uncovered elements.
    uncovered = full
    greedy = 0
    while uncovered:
        best = max(masks, key=lambda m: bin(m & uncovered).count("1"))
        uncovered &= ~best
        greedy += 1
    best_answer = [greedy]
    memo = {}

    def packing_bound(uncovered):
        # Greedily collect uncovered elements pairwise impossible to
        # cover together; each needs its own subset.
        blocked = 0
        count = 0
        rest = uncovered
        while rest:
            low = rest & -rest
            e = low.bit_length() - 1
            if not (blocked >> e) & 1:
                count += 1
                for i in covering[e]:
                    blocked |= masks[i]
            rest ^= low
        return count

    def search(uncovered, depth):
        if not uncovered:
            if depth < best_answer[0]:
                best_answer[0] = depth
            return
        if depth + 1 >= best_answer[0]:
            return
        seen_at = memo.get(uncovered)
        if seen_at is not None and seen_at <= depth:
            return
        memo[uncovered] = depth
        if depth + packing_bound(uncovered) >= best_answer[0]:
            return
        # Coverage bound: even the largest subset, repeated, needs
        # this many more picks to cover what is left.
        largest = max(bin(m & uncovered).count("1") for m in masks)
        remaining = bin(uncovered).count("1")
        if depth + -(-remaining // largest) >= best_answer[0]:
            return
        # Branch on the uncovered element with fewest covering sets.
        choice = None
        rest = uncovered
        while rest:
            low = rest & -rest
            e = low.bit_length() - 1
            if choice is None or len(covering[e]) < len(covering[choice]):
                choice = e
                if len(covering[e]) == 1:
                    break
            rest ^= low
        # Try the subsets covering most new ground first, so good
        # complete covers are found early and prune harder.
        options = sorted(
            covering[choice],
            key=lambda i: -bin(masks[i] & uncovered).count("1"),
        )
        for i in options:
            search(uncovered & ~masks[i], depth + 1)

    search(full, 0)
    return best_answer[0]


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    pos = 0
    t = data[pos]
    pos += 1
    out = []
    for _ in range(t):
        universe, m = data[pos], data[pos + 1]
        pos += 2
        subsets = []
        for _ in range(m):
            k = data[pos]
            pos += 1
            subsets.append(data[pos:pos + k])
            pos += k
        out.append(str(solve_one(universe, subsets)))
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
