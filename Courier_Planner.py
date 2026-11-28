import heapq
import random
import time
from dataclasses import dataclass

INF = float("inf")
DEPOT = 0


# ---------------------------------------------------------------- phase 1
# Problem design: data model and input generation

@dataclass
class Parcel:
    pid: int
    weight: int      # kg
    priority: int    # 1 (low) to 10 (high)
    deadline: int    # hours from dispatch
    node: int        # delivery point in the road graph

    @property
    def score(self):
        # value used by the knapsack: urgent and high priority parcels
        # are worth more. deadline is at most 24 so the term stays positive.
        return self.priority * 3 + (24 - self.deadline)


def make_parcels(n, num_nodes, seed=1):
    rng = random.Random(seed)
    return [
        Parcel(
            pid=i + 1,
            weight=rng.randint(1, 10),
            priority=rng.randint(1, 10),
            deadline=rng.randint(2, 24),
            node=rng.randint(1, num_nodes - 1),
        )
        for i in range(n)
    ]


def make_graph(num_nodes, seed=1):
    """Undirected weighted road graph stored as an adjacency list.
    Node 0 is the depot. A random chain through all nodes keeps the graph
    connected, then extra random roads are added."""
    rng = random.Random(seed)
    graph = {i: [] for i in range(num_nodes)}
    seen = set()

    def add(a, b):
        if a == b or (min(a, b), max(a, b)) in seen:
            return
        seen.add((min(a, b), max(a, b)))
        w = round(rng.uniform(1, 15), 1)
        graph[a].append((b, w))
        graph[b].append((a, w))

    order = list(range(num_nodes))
    rng.shuffle(order)
    for a, b in zip(order, order[1:]):
        add(a, b)
    for _ in range(num_nodes * 2):
        add(rng.randrange(num_nodes), rng.randrange(num_nodes))
    return graph


# ---------------------------------------------------------------- phase 2
# Sorting and knapsack

def merge_sort(items, key):
    if len(items) <= 1:
        return items[:]
    mid = len(items) // 2
    left = merge_sort(items[:mid], key)
    right = merge_sort(items[mid:], key)
    out = []
    i = j = 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out


def quick_sort(items, key):
    if len(items) <= 1:
        return items[:]
    pivot = key(items[len(items) // 2])
    less = [x for x in items if key(x) < pivot]
    same = [x for x in items if key(x) == pivot]
    more = [x for x in items if key(x) > pivot]
    return quick_sort(less, key) + same + quick_sort(more, key)


def insertion_sort(items, key):
    arr = items[:]
    for i in range(1, len(arr)):
        cur = arr[i]
        j = i - 1
        while j >= 0 and key(arr[j]) > key(cur):
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = cur
    return arr


def deadline_key(p):
    # earliest deadline first, higher priority wins a tie
    return (p.deadline, -p.priority)


def knapsack(parcels, capacity):
    """0/1 knapsack. Returns (best score, chosen parcels, dp table)."""
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w = parcels[i - 1].weight
        v = parcels[i - 1].score
        for c in range(capacity + 1):
            dp[i][c] = dp[i - 1][c]
            if w <= c and dp[i - 1][c - w] + v > dp[i][c]:
                dp[i][c] = dp[i - 1][c - w] + v

    chosen = []
    c = capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            chosen.append(parcels[i - 1])
            c -= parcels[i - 1].weight
    chosen.reverse()
    return dp[n][capacity], chosen, dp


# ---------------------------------------------------------------- phase 3
# Graph processing and route building

def dijkstra(graph, source):
    dist = {v: INF for v in graph}
    prev = {}
    dist[source] = 0
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, prev


def build_path(prev, source, target):
    path = [target]
    while path[-1] != source:
        path.append(prev[path[-1]])
    path.reverse()
    return path


def distance_matrix(graph, nodes):
    """Run Dijkstra from every node of interest. Returns dist and prev maps."""
    dist, prev = {}, {}
    for n in nodes:
        dist[n], prev[n] = dijkstra(graph, n)
    return dist, prev


def nearest_neighbor(dist, start, stops):
    """Greedy TSP approximation: always go to the closest unvisited stop,
    then return to the start."""
    remaining = set(stops)
    route = [start]
    cur = start
    total = 0
    while remaining:
        nxt = min(remaining, key=lambda s: dist[cur][s])
        total += dist[cur][nxt]
        route.append(nxt)
        remaining.remove(nxt)
        cur = nxt
    total += dist[cur][start]
    route.append(start)
    return route, total


def route_length(dist, route):
    return sum(dist[a][b] for a, b in zip(route, route[1:]))


def two_opt(dist, route):
    """Optional improvement step (used in phase 4 as the suggested
    optimisation). Reverses segments while that shortens the route."""
    best = route[:]
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                a, b = best[i - 1], best[i]
                c, d = best[j], best[j + 1]
                if dist[a][c] + dist[b][d] < dist[a][b] + dist[c][d] - 1e-9:
                    best[i:j + 1] = reversed(best[i:j + 1])
                    improved = True
    return best, route_length(dist, best)


def expand_route(prev, route):
    """Turn the stop order into the full list of road nodes visited."""
    full = [route[0]]
    for a, b in zip(route, route[1:]):
        full.extend(build_path(prev[a], a, b)[1:])
    return full


# ---------------------------------------------------------------- phase 4
# Performance testing

def timeit(fn, repeat=3):
    best = INF
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def run_benchmarks():
    results = {}

    sort_sizes = [100, 500, 1000, 2000]
    rows = []
    for n in sort_sizes:
        data = make_parcels(n, 50, seed=n)
        rows.append((
            n,
            timeit(lambda: merge_sort(data, deadline_key)),
            timeit(lambda: quick_sort(data, deadline_key)),
            timeit(lambda: insertion_sort(data, deadline_key)),
        ))
    results["sort"] = rows

    ks_sizes = [50, 100, 200, 400]
    rows = []
    for n in ks_sizes:
        data = make_parcels(n, 50, seed=n)
        rows.append((n, timeit(lambda: knapsack(data, 100), repeat=2)))
    results["knapsack"] = rows

    dj_sizes = [100, 500, 1000, 2000]
    rows = []
    for n in dj_sizes:
        g = make_graph(n, seed=n)
        rows.append((n, timeit(lambda: dijkstra(g, 0))))
    results["dijkstra"] = rows

    tsp_sizes = [20, 50, 100, 200]
    rows = []
    for k in tsp_sizes:
        g = make_graph(k + 1, seed=k)
        stops = list(range(1, k + 1))
        dist, _ = distance_matrix(g, [0] + stops)
        t_nn = timeit(lambda: nearest_neighbor(dist, 0, stops))
        route, nn_len = nearest_neighbor(dist, 0, stops)
        t_2opt = timeit(lambda: two_opt(dist, route), repeat=1)
        _, opt_len = two_opt(dist, route)
        rows.append((k, t_nn, t_2opt, nn_len, opt_len))
    results["tsp"] = rows
    return results


def print_benchmarks(res):
    print("\nSorting time (seconds), parcels sorted by deadline")
    print(f"{'n':>6} {'merge':>10} {'quick':>10} {'insertion':>10}")
    for n, m, q, i in res["sort"]:
        print(f"{n:>6} {m:>10.5f} {q:>10.5f} {i:>10.5f}")

    print("\nKnapsack DP time (seconds), capacity = 100 kg")
    print(f"{'n':>6} {'time':>10}")
    for n, t in res["knapsack"]:
        print(f"{n:>6} {t:>10.5f}")

    print("\nDijkstra time (seconds), single source, graph with n nodes")
    print(f"{'n':>6} {'time':>10}")
    for n, t in res["dijkstra"]:
        print(f"{n:>6} {t:>10.5f}")

    print("\nNearest-neighbour TSP vs 2-opt improvement")
    print(f"{'stops':>6} {'NN time':>10} {'2opt time':>10} {'NN len':>10} {'2opt len':>10} {'gain %':>8}")
    for k, tn, t2, ln, l2 in res["tsp"]:
        gain = (ln - l2) / ln * 100
        print(f"{k:>6} {tn:>10.5f} {t2:>10.5f} {ln:>10.1f} {l2:>10.1f} {gain:>8.1f}")


def save_chart(res, filename="runtime_chart.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed, skipping chart (pip install matplotlib)")
        return

    fig, ax = plt.subplots(2, 2, figsize=(10, 7))

    s = res["sort"]
    ax[0][0].plot([r[0] for r in s], [r[1] for r in s], marker="o", label="merge")
    ax[0][0].plot([r[0] for r in s], [r[2] for r in s], marker="o", label="quick")
    ax[0][0].plot([r[0] for r in s], [r[3] for r in s], marker="o", label="insertion")
    ax[0][0].set_yscale("log")
    ax[0][0].set_title("Sorting")
    ax[0][0].legend()

    k = res["knapsack"]
    ax[0][1].plot([r[0] for r in k], [r[1] for r in k], marker="o", color="tab:green")
    ax[0][1].set_title("Knapsack DP (capacity 100)")

    d = res["dijkstra"]
    ax[1][0].plot([r[0] for r in d], [r[1] for r in d], marker="o", color="tab:red")
    ax[1][0].set_title("Dijkstra (single source)")

    t = res["tsp"]
    ax[1][1].plot([r[0] for r in t], [r[1] for r in t], marker="o", label="nearest neighbour")
    ax[1][1].plot([r[0] for r in t], [r[2] for r in t], marker="o", label="2-opt")
    ax[1][1].set_title("TSP route building")
    ax[1][1].legend()

    for a in ax.flat:
        a.set_xlabel("input size")
        a.set_ylabel("seconds")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    print(f"\nRuntime chart saved to {filename}")


# ---------------------------------------------------------------- demo run

def demo(num_parcels=25, num_nodes=15, capacity=40, seed=7):
    graph = make_graph(num_nodes, seed)
    parcels = make_parcels(num_parcels, num_nodes, seed)

    print("=" * 60)
    print("PHASE 1: problem setup")
    print("=" * 60)
    print(f"Parcels: {num_parcels}, road nodes: {num_nodes} (node 0 is the depot)")
    print(f"Van capacity: {capacity} kg")
    print(f"{'ID':>3} {'kg':>3} {'prio':>4} {'due(h)':>6} {'node':>4} {'score':>5}")
    for p in parcels:
        print(f"{p.pid:>3} {p.weight:>3} {p.priority:>4} {p.deadline:>6} {p.node:>4} {p.score:>5}")

    print("\n" + "=" * 60)
    print("PHASE 2: prioritisation and box filling")
    print("=" * 60)
    ordered = merge_sort(parcels, deadline_key)
    print("Order after merge sort (deadline, then priority):")
    print("  " + ", ".join(f"P{p.pid}(d={p.deadline})" for p in ordered))

    best, chosen, dp = knapsack(ordered, capacity)
    total_w = sum(p.weight for p in chosen)
    print(f"\nKnapsack result: score {best}, weight {total_w}/{capacity} kg, "
          f"{len(chosen)} parcels")
    print(f"{'ID':>3} {'kg':>3} {'prio':>4} {'due(h)':>6} {'node':>4}")
    for p in chosen:
        print(f"{p.pid:>3} {p.weight:>3} {p.priority:>4} {p.deadline:>6} {p.node:>4}")
    left = [p.pid for p in ordered if p not in chosen]
    print(f"Left for the next trip: {left}")

    print("\nDP table, last row (best score for each capacity 0..%d):" % capacity)
    print("  " + " ".join(str(x) for x in dp[len(ordered)]))

    print("\n" + "=" * 60)
    print("PHASE 3: route maker and graph processing")
    print("=" * 60)
    stops = sorted({p.node for p in chosen})
    dist, prev = distance_matrix(graph, [DEPOT] + stops)

    print("Shortest distance from depot to each stop (Dijkstra):")
    for s in stops:
        path = build_path(prev[DEPOT], DEPOT, s)
        print(f"  node {s:>2}: {dist[DEPOT][s]:>5.1f} km via {path}")

    route, length = nearest_neighbor(dist, DEPOT, stops)
    print(f"\nNearest-neighbour stop order: {route}")
    print(f"Route length: {length:.1f} km")
    print(f"Full road path: {expand_route(prev, route)}")

    better, better_len = two_opt(dist, route)
    print(f"\nAfter 2-opt: {better}  ({better_len:.1f} km)")

    print("\nDelivery schedule (nearest-neighbour order):")
    elapsed = 0
    cur = DEPOT
    for s in route[1:-1]:
        elapsed += dist[cur][s]
        cur = s
        for p in chosen:
            if p.node == s:
                speed_note = "ok" if elapsed / 30 <= p.deadline else "LATE"
                print(f"  stop node {s:>2}: parcel P{p.pid:<3} "
                      f"km so far {elapsed:>5.1f}  due {p.deadline:>2}h  [{speed_note}]")
    print("(travel time assumes an average speed of 30 km/h)")

    print("\n" + "=" * 60)
    print("PHASE 4: performance testing")
    print("=" * 60)
    res = run_benchmarks()
    print_benchmarks(res)
    save_chart(res)

demo()