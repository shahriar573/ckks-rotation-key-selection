"""Mixed-radix view of the rotate-and-add reduction.

A reduction with radices r_1, ..., r_k sums window blocks stage by stage: stage j
adds r_j copies spaced s_j = r_1*...*r_(j-1) slots apart, using r_j - 1 rotations
by the single key s_j (Horner form). Cost = sum(r_j - 1), keys = {s_1=1, s_2, ...}.

1. Power-of-two radices: the exhaustive optimum of Algorithm 3.1 equals a balanced
   split of L into B parts (closed form below). Verified by enumeration for
   L = 3-6 (B <= 4), L = 7 (B <= 3) and L = 8 (B <= 3); not proven.
2. Arbitrary radices: allow any r_j >= 2 with prod(r_j) >= d, so d = 9 can use
   radices (3, 3) instead of padding to 16. Counting model only.
"""
from itertools import permutations


def balanced_split(L, B):
    """Parts a_1..a_B (sum L) as equal as possible; B is capped at L."""
    B = min(B, L)
    q, r = divmod(L, B)
    return [q + 1] * r + [q] * (B - r)


def strides(radices):
    """Stride of each stage: 1, r_1, r_1*r_2, ..."""
    out, s = [], 1
    for r in radices:
        out.append(s)
        s *= r
    return out


def radix_keys(radices):
    """Key set a radix reduction needs (sorted, distinct)."""
    return tuple(sorted(set(strides(radices))))


def radix_cost(radices):
    return sum(r - 1 for r in radices)


def closed_form_pow2(L, B):
    """(cost, sorted key sets) of the optimal power-of-two reduction with <= B keys."""
    parts = balanced_split(L, B)
    cost = sum(2 ** a - 1 for a in parts)
    keysets = {radix_keys([2 ** a for a in perm]) for perm in set(permutations(parts))}
    return cost, sorted(keysets)


def best_radix(d, B):
    """Cheapest ordered radices (each >= 2, at most B stages) with product >= d.

    Returns (cost, [radix tuples with that cost]); every vector uses at most B keys.
    """
    best, found = None, []

    def rec(prefix, prod, cost, left):
        nonlocal best, found
        if prod >= d:
            if best is None or cost < best:
                best, found = cost, [tuple(prefix)]
            elif cost == best:
                found.append(tuple(prefix))
            return
        if left == 0:
            return
        for r in range(2, d + 1):
            if best is not None and cost + r - 1 > best:
                break
            rec(prefix + [r], prod * r, cost + r - 1, left - 1)

    rec([], 1, 0, B)
    return best, found
