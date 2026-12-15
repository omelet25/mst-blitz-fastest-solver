"""Minimum spanning tree weight solver.

Reads the single graph file in the input directory and writes the
minimum spanning tree total weight (or -1 when disconnected) to the
matching file in the output directory.
"""

import os


def scan(packed, parent, need):
    """Kruskal scan over packed edges sorted by weight.

    Each packed edge is weight << 32 | u << 16 | v.  parent holds the
    union-find forest: a root stores the negated component size, any
    other vertex stores its parent.  Returns (total, taken).
    """
    total = 0
    taken = 0
    for edge in packed:
        u = (edge >> 16) & 65535
        v = edge & 65535
        root_u = u
        while parent[root_u] >= 0:
            up = parent[root_u]
            if parent[up] < 0:
                root_u = up
                break
            parent[root_u] = parent[up]
            root_u = parent[up]
        root_v = v
        while parent[root_v] >= 0:
            up = parent[root_v]
            if parent[up] < 0:
                root_v = up
                break
            parent[root_v] = parent[up]
            root_v = parent[up]
        if root_u != root_v:
            if parent[root_u] > parent[root_v]:
                root_u, root_v = root_v, root_u
            parent[root_u] += parent[root_v]
            parent[root_v] = root_u
            total += edge >> 32
            taken += 1
            if taken == need:
                break
    return total, taken


def root_of(parent, vertex):
    root = vertex
    while parent[root] >= 0:
        root = parent[root]
    return root


def solve(n, m, us, vs, ws, data_len):
    need = n - 1
    # Short lines suggest tiny weights; only then is it worth asking
    # for the maximum weight and possibly bucketing by weight instead
    # of sorting.  A wrong guess only costs the maximum scan.
    if data_len < 14 * m + m // 2:
        w_max = max(ws)
        if w_max <= 64:
            buckets = [[] for _ in range(w_max + 1)]
            for u, v, w in zip(us, vs, ws):
                buckets[w].append(u << 16 | v)
            parent = [-1] * n
            total = 0
            taken = 0
            for w, bucket in enumerate(buckets):
                count = 0
                for edge in bucket:
                    u = edge >> 16
                    v = edge & 65535
                    root_u = u
                    while parent[root_u] >= 0:
                        up = parent[root_u]
                        if parent[up] < 0:
                            root_u = up
                            break
                        parent[root_u] = parent[up]
                        root_u = parent[up]
                    root_v = v
                    while parent[root_v] >= 0:
                        up = parent[root_v]
                        if parent[up] < 0:
                            root_v = up
                            break
                        parent[root_v] = parent[up]
                        root_v = parent[up]
                    if root_u != root_v:
                        if parent[root_u] > parent[root_v]:
                            root_u, root_v = root_v, root_u
                        parent[root_u] += parent[root_v]
                        parent[root_v] = root_u
                        count += 1
                        taken += 1
                        if taken == need:
                            break
                total += w * count
                if taken == need:
                    break
            return total if taken == need else -1
    if m > 10 * n and n <= 1200:
        # Dense graph on few vertices: a spanning tree needs only
        # n - 1 edges, so sort just the lightest few thousand edges
        # (threshold estimated
        # from a deterministic evenly spaced sample) and finish the
        # remaining components with cheapest crossing edges.  Any
        # shape this does not suit falls back to the full sort below.
        stride = m // 4096 or 1
        sample = ws[::stride]
        sample.sort()
        index = len(sample) * 3000 // m
        if index >= len(sample):
            index = len(sample) - 1
        threshold = sample[index]
        subset = [
            w << 32 | u << 16 | v
            for u, v, w in zip(us, vs, ws)
            if w <= threshold
        ]
        if len(subset) <= 20000:
            subset.sort()
            parent = [-1] * n
            total, taken = scan(subset, parent, need)
            while taken < need:
                components = n - taken
                if components > 6:
                    break
                roots = [root for root in range(n) if parent[root] < 0]
                single = None
                if components == 2:
                    for root in roots:
                        if parent[root] == -1:
                            single = root
                            break
                if single is not None:
                    # The lone vertex joins through its cheapest
                    # non-loop edge; list.index scans in C.
                    best = None
                    start = 0
                    while True:
                        try:
                            pos = us.index(single, start)
                        except ValueError:
                            break
                        if vs[pos] != single and (
                            best is None or ws[pos] < best
                        ):
                            best = ws[pos]
                        start = pos + 1
                    start = 0
                    while True:
                        try:
                            pos = vs.index(single, start)
                        except ValueError:
                            break
                        if us[pos] != single and (
                            best is None or ws[pos] < best
                        ):
                            best = ws[pos]
                        start = pos + 1
                    if best is None:
                        return -1
                    total += best
                    taken += 1
                    continue
                labels = [root_of(parent, vertex) for vertex in range(n)]
                crossing = min(
                    (
                        w << 32 | u << 16 | v
                        for u, v, w in zip(us, vs, ws)
                        if labels[u] != labels[v]
                    ),
                    default=None,
                )
                if crossing is None:
                    return -1
                root_u = labels[(crossing >> 16) & 65535]
                root_v = labels[crossing & 65535]
                if parent[root_u] > parent[root_v]:
                    root_u, root_v = root_v, root_u
                parent[root_u] += parent[root_v]
                parent[root_v] = root_u
                total += crossing >> 32
                taken += 1
            if taken == need:
                return total
            # Too many components remained: fall through to full sort.
    else:
        # A vertex on no edge settles the answer at once and skips
        # packing, sorting and scanning entirely.
        seen = bytearray(n)
        for u in us:
            seen[u] = 1
        for v in vs:
            seen[v] = 1
        if 0 in seen:
            return -1
    packed = [w << 32 | u << 16 | v for u, v, w in zip(us, vs, ws)]
    packed.sort()
    total, taken = scan(packed, [-1] * n, need)
    return total if taken == need else -1


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(input_dir):
        if entry.endswith(".in"):
            name = entry
            break
    if name is None:
        name = os.listdir(input_dir)[0]
    with open(os.path.join(input_dir, name), "rb") as handle:
        data = handle.read()
    if len(data) > 200000:
        # The input format is plain decimal integers separated by one
        # space or newline, so turning the separators into commas
        # yields a JSON array that the C scanner reads exactly,
        # including weights far beyond 64 bits.  The import is only
        # paid when the input is large enough to earn it back.
        from json import loads

        body = data[:-1] if data.endswith(b"\n") else data
        nums = loads(
            b"[" + body.replace(b" ", b",").replace(b"\n", b",") + b"]"
        )
    else:
        nums = list(map(int, data.split()))
    n = nums[0]
    m = nums[1]
    if n == 1:
        answer = 0
    elif m < n - 1:
        answer = -1
    else:
        answer = solve(
            n, m, nums[2::3], nums[3::3], nums[4::3], len(data)
        )
    if name.endswith(".in"):
        out_name = name[:-3] + ".out"
    else:
        out_name = name + ".out"
    payload = (str(answer) + "\n").encode()
    fd = os.open(
        os.path.join(output_dir, out_name),
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        0o644,
    )
    try:
        os.fchmod(fd, 0o644)
        os.write(fd, payload)
    finally:
        os.close(fd)


main()
