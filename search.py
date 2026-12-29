"""BFS, DFS, UCS and IDS over a k-nearest-neighbour similarity graph."""
import heapq
from collections import deque


def build_graph(rec, k=5):
    """node -> [(neighbour, cost)], cost = 1 - similarity, most similar first."""
    return {i: [(j, max(0.0, 1 - float(rec.similarity[i, j]))) for j in rec.top(i, k)]
            for i in range(len(rec.titles))}


def bfs(graph, start, n=10):
    seen, queue, found = {start}, deque([start]), []
    while queue and len(found) < n:
        for nxt, _ in graph[queue.popleft()]:
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
                found.append(nxt)
    return found[:n]


def dfs(graph, start, n=10, max_depth=3):
    seen, stack, found = set(), [(start, 0)], []
    while stack and len(found) < n:
        node, depth = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node != start:
            found.append(node)
        if depth < max_depth:
            stack.extend((nxt, depth + 1) for nxt, _ in reversed(graph[node]))
    return found


def ucs(graph, start, n=10):
    seen, frontier, found = set(), [(0.0, start)], []
    while frontier and len(found) < n:
        cost, node = heapq.heappop(frontier)
        if node in seen:
            continue
        seen.add(node)
        if node != start:
            found.append(node)
        for nxt, step in graph[node]:
            if nxt not in seen:
                heapq.heappush(frontier, (cost + step, nxt))
    return found


def ids(graph, start, n=10, max_depth=4):
    found = []
    for limit in range(1, max_depth + 1):
        best = {start: 0}  # shallowest depth each node was reached at

        def visit(node, depth):
            if depth == limit:
                return
            for nxt, _ in graph[node]:
                if depth + 1 < best.get(nxt, limit + 1):
                    best[nxt] = depth + 1
                    if nxt not in found:
                        found.append(nxt)
                    visit(nxt, depth + 1)

        visit(start, 0)
        if len(found) >= n:
            break
    return found[:n]


STRATEGIES = {"BFS": bfs, "DFS": dfs, "UCS": ucs, "IDS": ids}
