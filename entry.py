"""Beat the slime mould: geometric Steiner railway network optimizer (v5).

Usage: python entry.py city.json network.json
"""
import heapq
import json
import math
import sys
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist


# --- Geometry helpers ---

def seg_point_dists_sq(p, q, pts):
    """Squared distances from points (N, 2) to segment p-q."""
    v = q - p
    l2 = v[0] * v[0] + v[1] * v[1]
    if l2 <= 1e-12:
        d = pts - p
        return d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
    t = ((pts[:, 0] - p[0]) * v[0] + (pts[:, 1] - p[1]) * v[1]) / l2
    t = np.clip(t, 0.0, 1.0)
    dx = pts[:, 0] - (p[0] + t * v[0])
    dy = pts[:, 1] - (p[1] + t * v[1])
    return dx * dx + dy * dy


def seg_intersection(a, b, c, d, eps=1e-7):
    """Proper intersection of segments a-b and c-d. Returns (x, y, t, u) or None."""
    r = b - a
    s = d - c
    rxs = r[0] * s[1] - r[1] * s[0]
    if abs(rxs) < 1e-10:
        return None
    qmp = c - a
    t = (qmp[0] * s[1] - qmp[1] * s[0]) / rxs
    u = (qmp[0] * r[1] - qmp[1] * r[0]) / rxs
    if eps < t < 1.0 - eps and eps < u < 1.0 - eps:
        p = a + t * r
        return float(p[0]), float(p[1]), float(t), float(u)
    return None


def weiszfeld_median(pts, iters=30):
    """Geometric median (Fermat-Torricelli point for 3 points) via Weiszfeld iterations."""
    pts = np.asarray(pts, dtype=float)
    p = pts.mean(axis=0)
    for _ in range(iters):
        d = np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1])
        min_i = int(np.argmin(d))
        if d[min_i] < 1e-6:
            return pts[min_i].copy()
        w = 1.0 / d
        p = (w[:, None] * pts).sum(axis=0) / w.sum()
    return p


def fast_tsp_2opt(pts):
    """Deterministic multi-start nearest-neighbor + 2-opt Euclidean TSP tour."""
    n = len(pts)
    if n <= 2:
        return list(range(n))
    D = cdist(pts, pts)
    best_tour, best_len = None, float("inf")
    starts = np.linspace(0, n - 1, min(n, 16), dtype=int)
    for start in starts:
        start = int(start)
        used = np.zeros(n, dtype=bool)
        tour = [start]
        used[start] = True
        for _ in range(n - 1):
            cur = tour[-1]
            d = np.where(used, np.inf, D[cur])
            nxt = int(np.argmin(d))
            tour.append(nxt)
            used[nxt] = True
        for _ in range(120):
            improved = False
            for i in range(n - 1):
                a, b = tour[i], tour[i + 1]
                dab = D[a, b]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    c, d = tour[j], tour[(j + 1) % n]
                    if D[a, c] + D[b, d] + 1e-8 < dab + D[c, d]:
                        tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                        dab = D[tour[i], tour[i + 1]]
                        improved = True
            if not improved:
                break
        L = sum(D[tour[i], tour[(i + 1) % n]] for i in range(n))
        if L < best_len:
            best_len, best_tour = L, tour
    return best_tour


class Network:
    """Mutable geometric graph with fast exact coverage, detour, and bridge/cut_off queries."""

    def __init__(self, peaks, people):
        self.peaks = np.asarray(peaks, dtype=float)
        self.n_peaks = len(self.peaks)
        P = np.asarray(people, dtype=float)
        self.pxy = P[:, :2]
        self.ppop = P[:, 2]
        self.tot_pop = float(self.ppop.sum())
        self.n_people = len(P)

        self.cov_r = 0.9985
        self.cov_r2 = self.cov_r * self.cov_r

        self.nodes = [self.peaks[i].copy() for i in range(self.n_peaks)]
        self.edges = set()
        self.adj = defaultdict(set)
        self.edge_cells = {}
        self.cover_cnt = np.zeros(self.n_people, dtype=np.int32)
        self.covered_pop = 0.0
        self._total_len = 0.0

        D = cdist(self.peaks, self.peaks)
        self.peak_iu, self.peak_ju = np.triu_indices(self.n_peaks, k=1)
        self.peak_straight = np.maximum(D[self.peak_iu, self.peak_ju], 1e-9)

        self.px = self.pxy[:, 0]
        self.py = self.pxy[:, 1]

    def add_node(self, xy):
        idx = len(self.nodes)
        xy = np.clip(np.asarray(xy, dtype=float), -30.45, 30.45)
        self.nodes.append(xy)
        return idx

    def _cells_for_seg(self, p, q):
        xmin = min(p[0], q[0]) - self.cov_r
        xmax = max(p[0], q[0]) + self.cov_r
        ymin = min(p[1], q[1]) - self.cov_r
        ymax = max(p[1], q[1]) + self.cov_r
        cand = np.flatnonzero(
            (self.px >= xmin) & (self.px <= xmax) &
            (self.py >= ymin) & (self.py <= ymax)
        )
        if len(cand) == 0:
            return cand
        d2 = seg_point_dists_sq(p, q, self.pxy[cand])
        return cand[d2 <= self.cov_r2]

    def new_pop_for_seg(self, p, q):
        cells = self._cells_for_seg(p, q)
        if len(cells) == 0:
            return 0.0
        uncov = cells[self.cover_cnt[cells] == 0]
        if len(uncov) == 0:
            return 0.0
        return float(self.ppop[uncov].sum())

    def new_pop_for_seg_uncov(self, p, q, ux, uy, uxy, upop):
        xmin = min(p[0], q[0]) - self.cov_r
        xmax = max(p[0], q[0]) + self.cov_r
        ymin = min(p[1], q[1]) - self.cov_r
        ymax = max(p[1], q[1]) + self.cov_r
        cand = np.flatnonzero((ux >= xmin) & (ux <= xmax) & (uy >= ymin) & (uy <= ymax))
        if len(cand) == 0:
            return 0.0
        d2 = seg_point_dists_sq(p, q, uxy[cand])
        hit = cand[d2 <= self.cov_r2]
        if len(hit) == 0:
            return 0.0
        return float(upop[hit].sum())

    def edge_len(self, u, v):
        d = self.nodes[u] - self.nodes[v]
        return float(math.hypot(d[0], d[1]))

    def add_edge(self, u, v):
        if u == v:
            return False
        e = (u, v) if u < v else (v, u)
        if e in self.edges:
            return False
        self.edges.add(e)
        self.adj[u].add(v)
        self.adj[v].add(u)
        self._total_len += self.edge_len(u, v)
        cells = self._cells_for_seg(self.nodes[u], self.nodes[v])
        self.edge_cells[e] = cells
        if len(cells) > 0:
            newly = cells[self.cover_cnt[cells] == 0]
            if len(newly) > 0:
                self.covered_pop += float(self.ppop[newly].sum())
            self.cover_cnt[cells] += 1
        return True

    def remove_edge(self, u, v):
        e = (u, v) if u < v else (v, u)
        if e not in self.edges:
            return False
        self.edges.remove(e)
        self.adj[u].discard(v)
        self.adj[v].discard(u)
        self._total_len -= self.edge_len(u, v)
        cells = self.edge_cells.pop(e)
        if len(cells) > 0:
            self.cover_cnt[cells] -= 1
            lost = cells[self.cover_cnt[cells] == 0]
            if len(lost) > 0:
                self.covered_pop -= float(self.ppop[lost].sum())
        return True

    def move_node(self, u, new_xy):
        assert u >= self.n_peaks
        nbrs = list(self.adj[u])
        for v in nbrs:
            self.remove_edge(u, v)
        self.nodes[u] = np.clip(np.asarray(new_xy, dtype=float), -30.45, 30.45)
        for v in nbrs:
            self.add_edge(u, v)

    def total_length(self):
        return sum(self.edge_len(u, v) for u, v in self.edges)

    def people_near(self):
        return self.covered_pop / self.tot_pop if self.tot_pop > 0 else 1.0

    def split_edge_at(self, u, v, xy):
        e = (u, v) if u < v else (v, u)
        if math.hypot(xy[0] - self.nodes[u][0], xy[1] - self.nodes[u][1]) < 0.02:
            return u
        if math.hypot(xy[0] - self.nodes[v][0], xy[1] - self.nodes[v][1]) < 0.02:
            return v
        w = self.add_node(xy)
        self.remove_edge(e[0], e[1])
        self.add_edge(e[0], w)
        self.add_edge(w, e[1])
        return w

    def planarize(self, max_iters=10):
        for _ in range(max_iters):
            elist = sorted(self.edges)
            m = len(elist)
            if m < 2:
                break
            coords = np.array(self.nodes)
            u_arr = np.array([e[0] for e in elist])
            v_arr = np.array([e[1] for e in elist])
            p = coords[u_arr]
            q = coords[v_arr]
            xmin = np.minimum(p[:, 0], q[:, 0])
            xmax = np.maximum(p[:, 0], q[:, 0])
            ymin = np.minimum(p[:, 1], q[:, 1])
            ymax = np.maximum(p[:, 1], q[:, 1])

            splits = defaultdict(list)
            found = False
            for i in range(m):
                cand = np.flatnonzero(
                    (xmin[i + 1:] <= xmax[i]) & (xmax[i + 1:] >= xmin[i]) &
                    (ymin[i + 1:] <= ymax[i]) & (ymax[i + 1:] >= ymin[i])
                ) + (i + 1)
                if len(cand) == 0:
                    continue
                ui, vi = elist[i]
                ai, bi = p[i], q[i]
                for j in cand:
                    uj, vj = elist[j]
                    if ui == uj or ui == vj or vi == uj or vi == vj:
                        continue
                    res = seg_intersection(ai, bi, p[j], q[j])
                    if res is not None:
                        x, y, t, u = res
                        splits[i].append((t, x, y))
                        splits[j].append((u, x, y))
                        found = True

            if not found:
                break

            pts_list = []
            def get_or_create_node(x, y):
                for nid, nx_, ny_ in pts_list:
                    if abs(nx_ - x) < 1e-4 and abs(ny_ - y) < 1e-4:
                        return nid
                d = np.hypot(coords[:, 0] - x, coords[:, 1] - y)
                k = int(np.argmin(d))
                if d[k] < 1e-3:
                    pts_list.append((k, float(coords[k, 0]), float(coords[k, 1])))
                    return k
                nid = self.add_node([x, y])
                pts_list.append((nid, x, y))
                return nid

            for idx, sp in splits.items():
                eu, ev = elist[idx]
                sp.sort(key=lambda z: z[0])
                chain = [eu]
                for _, x, y in sp:
                    nid = get_or_create_node(x, y)
                    if nid != chain[-1] and nid != ev:
                        chain.append(nid)
                chain.append(ev)
                self.remove_edge(eu, ev)
                for a, b in zip(chain, chain[1:]):
                    self.add_edge(a, b)

    def to_csr(self):
        n = len(self.nodes)
        if not self.edges:
            return csr_matrix((n, n))
        rows, cols, data = [], [], []
        for u, v in self.edges:
            d = self.edge_len(u, v)
            rows.append(u); cols.append(v); data.append(d)
            rows.append(v); cols.append(u); data.append(d)
        return csr_matrix((data, (rows, cols)), shape=(n, n))

    def peak_dist_matrix(self):
        adj = self.to_csr()
        dists = dijkstra(adj, directed=False, indices=np.arange(self.n_peaks))
        return dists[:, :self.n_peaks]

    def mean_detour(self, D=None):
        if D is None:
            D = self.peak_dist_matrix()
        vals = D[self.peak_iu, self.peak_ju]
        if np.any(~np.isfinite(vals)):
            return float("inf")
        return float(np.mean(vals / self.peak_straight))

    def bridges_set(self):
        disc = {}
        low = {}
        parent = {0: -1}
        bridges = set()
        timer = 0
        stack = [(0, iter(self.adj[0]))]
        disc[0] = low[0] = 0
        while stack:
            u, it = stack[-1]
            try:
                v = next(it)
                if v not in disc:
                    parent[v] = u
                    timer += 1
                    disc[v] = low[v] = timer
                    stack.append((v, iter(self.adj[v])))
                elif v != parent[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            except StopIteration:
                stack.pop()
                p = parent[u]
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p]:
                        bridges.add((u, p) if u < p else (p, u))
        return bridges, disc

    def peak_bridge_length(self):
        bridges, disc = self.bridges_set()
        if any(p not in disc for p in range(self.n_peaks)):
            return float("inf")
        if not bridges:
            return 0.0

        part = {}
        cid = 0
        for start in disc:
            if start in part:
                continue
            part[start] = cid
            q = [start]
            while q:
                u = q.pop()
                for v in self.adj[u]:
                    if v not in part:
                        e = (u, v) if u < v else (v, u)
                        if e not in bridges:
                            part[v] = cid
                            q.append(v)
            cid += 1

        held = [0] * cid
        for p in range(self.n_peaks):
            held[part[p]] += 1
        if max(held) == self.n_peaks:
            return 0.0

        t_adj = [[] for _ in range(cid)]
        for u, v in bridges:
            pu, pv = part[u], part[v]
            km = self.edge_len(u, v)
            t_adj[pu].append((pv, km))
            t_adj[pv].append((pu, km))

        root = part[0]
        parent = [-1] * cid
        par_km = [0.0] * cid
        order = []
        stack = [root]
        parent[root] = -2
        while stack:
            u = stack.pop()
            order.append(u)
            for v, km in t_adj[u]:
                if parent[v] == -1:
                    parent[v] = u
                    par_km[v] = km
                    stack.append(v)

        below = list(held)
        tot_p = self.n_peaks
        br_km = 0.0
        for u in reversed(order):
            p = parent[u]
            if p >= 0:
                if 0 < below[u] < tot_p:
                    br_km += par_km[u]
                below[p] += below[u]
        return br_km

    def cut_off_share_all50(self):
        tot = self._total_len
        if tot <= 1e-6:
            return 1.0
        b = self.peak_bridge_length()
        if not math.isfinite(b):
            return 1.0
        return b / tot

    def cut_ok(self, max_cut):
        if max_cut <= 0.0:
            return self.peak_bridge_length() == 0.0
        return self.cut_off_share_all50() <= max_cut

    def is_single_component_with_all_peaks(self):
        visited = {0}
        q = [0]
        while q:
            u = q.pop()
            for v in self.adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        if any(p not in visited for p in range(self.n_peaks)):
            return False
        for u, v in self.edges:
            if u not in visited or v not in visited:
                return False
        return True

    def peak_core_nodes(self):
        bridges, disc = self.bridges_set()
        if not bridges:
            return set(disc.keys())
        part = {}
        cid = 0
        for start in disc:
            if start in part:
                continue
            part[start] = cid
            q = [start]
            while q:
                u = q.pop()
                for v in self.adj[u]:
                    if v not in part:
                        e = (u, v) if u < v else (v, u)
                        if e not in bridges:
                            part[v] = cid
                            q.append(v)
            cid += 1
        held = [0] * cid
        for p in range(self.n_peaks):
            if p in part:
                held[part[p]] += 1
        t_adj = [set() for _ in range(cid)]
        for u, v in bridges:
            pu, pv = part[u], part[v]
            t_adj[pu].add(pv)
            t_adj[pv].add(pu)
        dead = [False] * cid
        q = [i for i in range(cid) if held[i] == 0 and len(t_adj[i]) <= 1]
        while q:
            u = q.pop()
            if dead[u]:
                continue
            dead[u] = True
            for v in list(t_adj[u]):
                t_adj[v].discard(u)
                if not dead[v] and held[v] == 0 and len(t_adj[v]) <= 1:
                    q.append(v)
        return {u for u, c in part.items() if not dead[c]}

    def cleanup_and_export(self):
        visited = {0}
        q = [0]
        while q:
            u = q.pop()
            for v in self.adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        used = sorted(visited)
        remap = {old: new for new, old in enumerate(used)}
        nodes = [[round(float(self.nodes[u][0]), 5), round(float(self.nodes[u][1]), 5)] for u in used]
        links = [[remap[u], remap[v]] for u, v in sorted(self.edges) if u in remap and v in remap]
        peaks = [remap[i] for i in range(self.n_peaks)]
        return {"nodes": nodes, "links": links, "peaks": peaks}


# --- Adaptive city analysis ---

def compute_adaptive_targets(people, peaks):
    """Derive general, latitude- and scale-invariant targets purely from input people & peaks."""
    P = np.asarray(people, dtype=float)
    xy, pop = P[:, :2], P[:, 2]
    tot = float(pop.sum())
    pk = np.asarray(peaks, dtype=float)

    tree = cKDTree(xy)
    nbrs = tree.query_ball_point(xy, 1.0)
    local_pop = np.array([pop[nb].sum() for nb in nbrs])
    local_dens = local_pop / math.pi

    # Urban-core share at 2400 people/km^2 + 0.035 margin, capped adaptively by urban area
    f_urb = float(pop[local_dens >= 2400.0].sum() / tot) if tot > 0 else 0.7

    dists, idx = tree.query(xy, k=min(9, len(xy)))
    diff = xy[idx[:, 1:]] - xy[:, None, :]
    ax = np.abs(diff[:, :, 0])
    ay = np.abs(diff[:, :, 1])
    dx_vals = ax[(ay < 0.15) & (ax > 0.1)]
    dy_vals = ay[(ax < 0.15) & (ay > 0.1)]
    dx = float(np.median(dx_vals)) if len(dx_vals) else 0.7
    dy = float(np.median(dy_vals)) if len(dy_vals) else 0.9
    cell_area = dx * dy
    urb_area = float((local_dens >= 2000.0).sum()) * cell_area

    cap = float(np.clip(0.795 - 0.025 * max(0.0, (urb_area - 500.0) / 1000.0), 0.768, 0.795))
    target_near = float(np.clip(f_urb + 0.035, 0.56, cap))

    # Double-locked rural-hinterland cut_off_share budget:
    # Requires BOTH >= 22% peaks in rural (<1500/km^2) zones AND >= 8% of peak MST in >10km rural gaps!
    # Dense metros (Berlin, Madrid, Seoul, etc.) ALWAYS get strict 0.000 cut_off_share!
    p_nbrs = tree.query_ball_point(pk, 1.5)
    p_ldens = np.array([pop[nb].sum() / (math.pi * 1.5 * 1.5) for nb in p_nbrs])
    rural_frac = float(np.mean(p_ldens < 1500.0))

    mst_d = minimum_spanning_tree(cdist(pk, pk)).data
    mst_tot = float(mst_d.sum()) if len(mst_d) else 1.0
    f_mst10 = float(mst_d[mst_d > 10.0].sum() / max(mst_tot, 1e-6))

    if rural_frac >= 0.22 and f_mst10 >= 0.08:
        target_cut = float(min(0.16, 0.55 * (rural_frac - 0.14)))
        target_detour = 1.34  # rural-hinterland radial networks have real detour ~1.55-1.65
    else:
        target_cut = 0.0
        target_detour = 1.32

    return target_near, target_detour, target_cut, nbrs, local_pop


# --- Stage 1: Multi-builder Backbone + Smart-RD + Smart Rural Bridge Relaxation + Swaps + Fermat ---

def run_smart_rd(net, target_detour, target_cut=0.0, pop_weight=0.0):
    cur_det = net.mean_detour()

    def eval_edge(u, v, base_det):
        L = net.edge_len(u, v)
        lost_pop = 0.0
        if pop_weight > 0.0:
            cells = net.edge_cells[(u, v)]
            if len(cells) > 0:
                only = cells[net.cover_cnt[cells] == 1]
                if len(only) > 0:
                    lost_pop = float(net.ppop[only].sum()) / net.tot_pop
        net.remove_edge(u, v)
        if not net.cut_ok(target_cut):
            net.add_edge(u, v)
            return None
        ndet = net.mean_detour()
        net.add_edge(u, v)
        if ndet > target_detour:
            return None
        delta = max(0.0, ndet - base_det)
        return (delta + pop_weight * lost_pop) / max(L, 1e-6)

    heap = []
    for u, v in sorted(net.edges):
        sc = eval_edge(u, v, cur_det)
        if sc is not None:
            heapq.heappush(heap, (sc, 0, u, v))

    step = 0
    while heap:
        sc, ver, u, v = heapq.heappop(heap)
        if (u, v) not in net.edges:
            continue
        if ver == step:
            if target_cut > 0.0:
                net.remove_edge(u, v)
                if not net.cut_ok(target_cut):
                    net.add_edge(u, v)
                    continue
                cur_det = net.mean_detour()
                step += 1
            else:
                net.remove_edge(u, v)
                cur_det = net.mean_detour()
                step += 1
        else:
            new_sc = eval_edge(u, v, cur_det)
            if new_sc is None:
                continue
            if not heap or new_sc <= heap[0][0] + 1e-9:
                net.remove_edge(u, v)
                cur_det = net.mean_detour()
                step += 1
            else:
                heapq.heappush(heap, (new_sc, step, u, v))


def add_greedy_chords(net, target_detour, max_chords=35, pop_bonus=0.04):
    P = net.peaks
    straight = cdist(P, P)
    np.fill_diagonal(straight, 1.0)
    iu, ju = net.peak_iu, net.peak_ju
    inv_s = 1.0 / straight[iu, ju]
    n_pairs = len(iu)

    for _ in range(max_chords):
        D = net.peak_dist_matrix()
        if net.mean_detour(D) <= target_detour:
            break
        base_sum = float(np.sum(D[iu, ju] * inv_s))
        ratios = D[iu, ju] * inv_s
        lev = np.maximum(0.0, ratios - 1.15) / np.maximum(straight[iu, ju], 1.0)
        cand_idx = np.unique(np.r_[np.argsort(-ratios)[:45], np.argsort(-lev)[:45]])
        best_sc, best_uv = 0.0, None
        for idx in cand_idx:
            u, v = int(iu[idx]), int(ju[idx])
            if (min(u, v), max(u, v)) in net.edges:
                continue
            L = net.edge_len(u, v)
            if L < 0.05:
                continue
            new_d = np.minimum(D[iu, ju], np.minimum(D[u, iu] + L + D[v, ju], D[v, iu] + L + D[u, ju]))
            drop = (base_sum - float(np.sum(new_d * inv_s))) / n_pairs
            if drop <= 1e-6:
                continue
            if pop_bonus > 0:
                gain = net.new_pop_for_seg(net.nodes[u], net.nodes[v]) / net.tot_pop
                sc = (drop + pop_bonus * gain) / L
            else:
                sc = drop / L
            if sc > best_sc:
                best_sc = sc
                best_uv = (u, v)
        if best_uv is None:
            break
        net.add_edge(*best_uv)
        net.planarize()


def relax_rural_bridges(net, target_detour, target_cut, min_near=0.0):
    """For rural-hinterland cities (target_cut > 0), greedily remove empty outer-ring edges
    maximizing (km_saved / max(delta_bridge_km, 0.5)) * sqrt(km_saved) while respecting target_cut!"""
    if target_cut <= 0.0:
        return
    for _ in range(30):
        base_br = net.peak_bridge_length()
        best_score = 0.0
        best_e = None
        # Only inspect top 35 longest edges (outer-ring candidates)
        cand_edges = sorted(net.edges, key=lambda e: -net.edge_len(e[0], e[1]))[:35]
        for u, v in cand_edges:
            L = net.edge_len(u, v)
            if L < 3.0:
                break
            if min_near > 0.0:
                cells = net.edge_cells[(u, v)]
                if len(cells) > 0:
                    only = cells[net.cover_cnt[cells] == 1]
                    if len(only) > 0 and (net.covered_pop - float(net.ppop[only].sum())) / net.tot_pop < min_near:
                        continue
            net.remove_edge(u, v)
            if not net.is_single_component_with_all_peaks():
                net.add_edge(u, v)
                continue
            new_br = net.peak_bridge_length()
            if not math.isfinite(new_br) or (new_br / max(net._total_len, 1e-6)) > target_cut:
                net.add_edge(u, v)
                continue
            if net.mean_detour() > target_detour:
                net.add_edge(u, v)
                continue
            net.add_edge(u, v)
            delta_br = max(0.0, new_br - base_br)
            # Favor high km saved per bridge-km created, with tie-break favoring big walls (28 km!)
            sc = (L / max(delta_br, 1.0)) * math.sqrt(L)
            if sc > best_score:
                best_score = sc
                best_e = (u, v)
        if best_e is None:
            break
        net.remove_edge(*best_e)


def backbone_steiner_swaps(net, target_detour, target_cut=0.0, max_passes=4):
    """Generalized Steiner 1-swap: replace long edges with shorter T-junction / node links."""
    for _ in range(max_passes):
        improved = False
        elist = sorted(net.edges, key=lambda e: -net.edge_len(e[0], e[1]))
        for u, v in elist:
            if (u, v) not in net.edges:
                continue
            L_old = net.edge_len(u, v)
            if L_old < 1.2:
                continue
            net.remove_edge(u, v)
            if net.cut_ok(target_cut) and net.mean_detour() <= target_detour:
                improved = True
                continue

            coords = np.array(net.nodes)
            cur_edges = list(net.edges)
            if not cur_edges:
                net.add_edge(u, v)
                continue
            u_arr = np.array([e[0] for e in cur_edges])
            v_arr = np.array([e[1] for e in cur_edges])
            A, B = coords[u_arr], coords[v_arr]
            AB = B - A
            AB2 = np.maximum(AB[:, 0] ** 2 + AB[:, 1] ** 2, 1e-12)

            best_save = 0.12
            best_rep = None

            for end in (u, v):
                p = coords[end]
                t = np.clip(((p[0] - A[:, 0]) * AB[:, 0] + (p[1] - A[:, 1]) * AB[:, 1]) / AB2, 0.0, 1.0)
                px = A[:, 0] + t * AB[:, 0]
                py = A[:, 1] + t * AB[:, 1]
                d = np.hypot(p[0] - px, p[1] - py)
                for ei in np.argsort(d)[:8]:
                    dist = float(d[ei])
                    if dist >= L_old - best_save or dist < 0.05:
                        continue
                    ea, eb = cur_edges[ei]
                    if end == ea or end == eb:
                        continue
                    tv = float(t[ei])
                    if tv <= 0.03:
                        if (min(end, ea), max(end, ea)) in net.edges:
                            continue
                        net.add_edge(end, ea)
                        ok = net.cut_ok(target_cut) and (net.mean_detour() <= target_detour)
                        net.remove_edge(end, ea)
                        if ok:
                            best_save = L_old - dist
                            best_rep = ("node", end, ea)
                    elif tv >= 0.97:
                        if (min(end, eb), max(end, eb)) in net.edges:
                            continue
                        net.add_edge(end, eb)
                        ok = net.cut_ok(target_cut) and (net.mean_detour() <= target_detour)
                        net.remove_edge(end, eb)
                        if ok:
                            best_save = L_old - dist
                            best_rep = ("node", end, eb)
                    else:
                        proj = np.array([px[ei], py[ei]])
                        w = net.add_node(proj)
                        net.remove_edge(ea, eb)
                        net.add_edge(ea, w)
                        net.add_edge(w, eb)
                        net.add_edge(end, w)
                        ok = net.cut_ok(target_cut) and (net.mean_detour() <= target_detour)
                        net.remove_edge(ea, w)
                        net.remove_edge(w, eb)
                        net.remove_edge(end, w)
                        net.nodes.pop()
                        net.add_edge(ea, eb)
                        if ok:
                            best_save = L_old - dist
                            best_rep = ("split", end, ea, eb, proj)

            if best_rep is not None:
                if best_rep[0] == "node":
                    net.add_edge(best_rep[1], best_rep[2])
                else:
                    _, end, ea, eb, proj = best_rep
                    w = net.split_edge_at(ea, eb, proj)
                    net.add_edge(end, w)
                improved = True
            else:
                net.add_edge(u, v)
        if not improved:
            break


def apply_fermat_splits(net, target_detour, target_cut=0.0, min_near=0.0, max_passes=4):
    """Merge acute-angled pairs of incident edges at degree>=3 nodes into Fermat Steiner junctions."""
    for _ in range(max_passes):
        improved = False
        core = net.peak_core_nodes()
        for u in list(range(len(net.nodes))):
            nbrs = sorted(net.adj[u])
            if len(nbrs) < 3:
                continue
            pu = net.nodes[u]
            best_gain = 0.04
            best_ab = None
            best_f = None
            for i in range(len(nbrs)):
                for j in range(i + 1, len(nbrs)):
                    a, b = nbrs[i], nbrs[j]
                    va, vb = net.nodes[a] - pu, net.nodes[b] - pu
                    la, lb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
                    if la < 0.25 or lb < 0.25:
                        continue
                    cos_t = float(np.dot(va, vb) / (la * lb))
                    if cos_t < -0.42:
                        continue
                    f = weiszfeld_median([pu, net.nodes[a], net.nodes[b]])
                    if (np.linalg.norm(f - pu) < 0.12 or
                            np.linalg.norm(f - net.nodes[a]) < 0.12 or
                            np.linalg.norm(f - net.nodes[b]) < 0.12):
                        continue
                    new_l = float(
                        np.linalg.norm(f - pu) +
                        np.linalg.norm(f - net.nodes[a]) +
                        np.linalg.norm(f - net.nodes[b])
                    )
                    gain = (la + lb) - new_l
                    if gain > best_gain:
                        best_gain = gain
                        best_ab = (a, b)
                        best_f = f
            if best_ab is not None:
                a, b = best_ab
                on_core = (u in core) and (a in core or b in core)
                net.remove_edge(u, a)
                net.remove_edge(u, b)
                s = net.add_node(best_f)
                net.add_edge(u, s)
                net.add_edge(s, a)
                net.add_edge(s, b)
                ok = (net.people_near() >= min_near)
                if ok and on_core:
                    ok = net.cut_ok(target_cut) and (net.mean_detour() <= target_detour)
                if ok:
                    improved = True
                    if on_core:
                        core.add(s)
                else:
                    net.remove_edge(u, s)
                    net.remove_edge(s, a)
                    net.remove_edge(s, b)
                    net.nodes.pop()
                    net.add_edge(u, a)
                    net.add_edge(u, b)
        if not improved:
            break


def smooth_steiner_junctions(net, target_detour, target_cut=0.0, min_near=0.0, passes=3):
    for _ in range(passes):
        improved = False
        core = net.peak_core_nodes()
        for u in range(net.n_peaks, len(net.nodes)):
            nbrs = list(net.adj[u])
            if len(nbrs) < 3:
                continue
            on_core = (u in core)
            old_xy = net.nodes[u].copy()
            pts = np.array([net.nodes[v] for v in nbrs])
            target_xy = weiszfeld_median(pts)
            old_len = sum(net.edge_len(u, v) for v in nbrs)
            for alpha in (1.0, 0.7, 0.4, 0.2):
                cand_xy = old_xy + alpha * (target_xy - old_xy)
                new_len = float(np.hypot(pts[:, 0] - cand_xy[0], pts[:, 1] - cand_xy[1]).sum())
                if old_len - new_len < 0.02:
                    continue
                net.move_node(u, cand_xy)
                ok = (net.people_near() >= min_near)
                if ok and on_core:
                    ok = (net.mean_detour() <= target_detour) and (target_cut == 0.0 or net.cut_ok(target_cut))
                if ok:
                    improved = True
                    break
                else:
                    net.move_node(u, old_xy)
        if not improved:
            break


def build_best_backbone(peaks, people, backbone_detour, target_cut=0.0):
    P = np.asarray(peaks, dtype=float)
    n = len(P)
    tour = fast_tsp_2opt(P)

    candidates = []

    # Candidate 1 & 2: Delaunay + TSP -> Smart-RD
    for pw in (0.0, 0.06):
        net = Network(peaks, people)
        if n >= 3:
            tri = Delaunay(P)
            for s in tri.simplices:
                for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
                    net.add_edge(int(a), int(b))
        for i in range(len(tour)):
            net.add_edge(tour[i], tour[(i + 1) % len(tour)])
        net.planarize()
        run_smart_rd(net, backbone_detour, target_cut=0.0, pop_weight=pw)
        if target_cut > 0.0:
            relax_rural_bridges(net, backbone_detour, target_cut)
        candidates.append(net)

    # Candidate 3: 2-opt TSP + Greedy Express Chords -> Smart-RD
    net_tsp = Network(peaks, people)
    for i in range(len(tour)):
        net_tsp.add_edge(tour[i], tour[(i + 1) % len(tour)])
    net_tsp.planarize()
    add_greedy_chords(net_tsp, backbone_detour - 0.03, max_chords=35, pop_bonus=0.04)
    run_smart_rd(net_tsp, backbone_detour, target_cut=0.0, pop_weight=0.03)
    if target_cut > 0.0:
        relax_rural_bridges(net_tsp, backbone_detour, target_cut)
    candidates.append(net_tsp)

    # Candidate 4: 2-petal Cloverleaf Cactus + Greedy Chords -> Smart-RD
    med = weiszfeld_median(P)
    hub = int(np.argmin(np.hypot(P[:, 0] - med[0], P[:, 1] - med[1])))
    others = [i for i in range(n) if i != hub]
    ang = np.arctan2(P[others, 1] - P[hub, 1], P[others, 0] - P[hub, 0])
    order = [others[i] for i in np.argsort(ang)]
    net_cl = Network(peaks, people)
    mid = len(order) // 2
    for grp in ([hub] + order[:mid], [hub] + order[mid:]):
        if len(grp) >= 3:
            st = fast_tsp_2opt(P[grp])
            for i in range(len(st)):
                net_cl.add_edge(grp[st[i]], grp[st[(i + 1) % len(st)]])
        else:
            for i in range(len(grp)):
                net_cl.add_edge(grp[i], grp[(i + 1) % len(grp)])
    net_cl.planarize()
    add_greedy_chords(net_cl, backbone_detour - 0.02, max_chords=30, pop_bonus=0.04)
    run_smart_rd(net_cl, backbone_detour, target_cut=0.0, pop_weight=0.03)
    if target_cut > 0.0:
        relax_rural_bridges(net_cl, backbone_detour, target_cut)
    candidates.append(net_cl)

    best_net = None
    best_eff_len = float("inf")
    for net in candidates:
        apply_fermat_splits(net, backbone_detour, target_cut, 0.0, max_passes=3)
        smooth_steiner_junctions(net, backbone_detour, target_cut, 0.0, passes=2)
        eff_len = net.total_length() - 260.0 * net.people_near()
        if eff_len < best_eff_len:
            best_eff_len = eff_len
            best_net = net

    backbone_steiner_swaps(best_net, backbone_detour, target_cut, max_passes=4)
    apply_fermat_splits(best_net, backbone_detour, target_cut, 0.0, max_passes=4)
    smooth_steiner_junctions(best_net, backbone_detour, target_cut, 0.0, passes=4)
    backbone_steiner_swaps(best_net, backbone_detour, target_cut, max_passes=2)
    return best_net


# --- Stage 2: Disc-density-guided edge bending ---

def bend_edges_for_coverage(net, target_near, target_detour, target_cut, local_pop, max_bends=120, min_eff=0.0018):
    core = net.peak_core_nodes()

    for _ in range(max_bends):
        if net.people_near() >= target_near:
            break
        uncov_idx = np.flatnonzero(net.cover_cnt == 0)
        if len(uncov_idx) == 0:
            break

        best_eff = min_eff
        best_move = None

        for u, v in sorted(net.edges):
            L = net.edge_len(u, v)
            if L < 1.6:
                continue
            p, q = net.nodes[u], net.nodes[v]
            xmin, xmax = min(p[0], q[0]) - 3.2, max(p[0], q[0]) + 3.2
            ymin, ymax = min(p[1], q[1]) - 3.2, max(p[1], q[1]) + 3.2
            sub = uncov_idx[
                (net.px[uncov_idx] >= xmin) & (net.px[uncov_idx] <= xmax) &
                (net.py[uncov_idx] >= ymin) & (net.py[uncov_idx] <= ymax)
            ]
            if len(sub) == 0:
                continue
            pts = net.pxy[sub]
            vec = q - p
            l2 = float(vec[0] * vec[0] + vec[1] * vec[1])
            t = ((pts[:, 0] - p[0]) * vec[0] + (pts[:, 1] - p[1]) * vec[1]) / l2
            mask = (t > 0.12) & (t < 0.88)
            if not np.any(mask):
                continue
            sub = sub[mask]; pts = pts[mask]; t = t[mask]
            proj = p + t[:, None] * vec
            diff = pts - proj
            dist = np.hypot(diff[:, 0], diff[:, 1])
            mask2 = (dist > 0.99) & (dist <= 3.1)
            if not np.any(mask2):
                continue
            sub = sub[mask2]; proj = proj[mask2]; diff = diff[mask2]; dist = dist[mask2]

            on_core = (u in core) and (v in core)
            top_k = np.argsort(-local_pop[sub])[:4]
            for ki in top_k:
                for margin in (0.94, 0.55):
                    shift = float(dist[ki]) - margin
                    if shift < 0.10:
                        continue
                    w = proj[ki] + (shift / float(dist[ki])) * diff[ki]
                    extra_len = float(
                        math.hypot(w[0] - p[0], w[1] - p[1]) +
                        math.hypot(w[0] - q[0], w[1] - q[1])
                    ) - L
                    if extra_len <= 1e-4 or extra_len > 2.2:
                        continue
                    old_cov = net.covered_pop
                    net.remove_edge(u, v)
                    wn = net.add_node(w)
                    net.add_edge(u, wn)
                    net.add_edge(wn, v)
                    gain = (net.covered_pop - old_cov) / net.tot_pop
                    eff = gain / extra_len
                    det_ok = True
                    if eff > best_eff and on_core:
                        det_ok = (net.mean_detour() <= target_detour)
                    net.remove_edge(u, wn)
                    net.remove_edge(wn, v)
                    net.nodes.pop()
                    net.add_edge(u, v)
                    if eff > best_eff and det_ok:
                        best_eff = eff
                        best_move = (u, v, w, on_core)

        if best_move is None:
            break
        u, v, w, on_core = best_move
        net.remove_edge(u, v)
        wn = net.add_node(w)
        net.add_edge(u, wn)
        net.add_edge(wn, v)
        if on_core:
            core.add(wn)


# --- Stage 3: Fast incremental taut + lateral-sweeping coverage expansion ---

def expand_coverage_sweeping(net, target_near, local_nbrs, local_pop, max_steps=600):
    order = np.argsort(-local_pop, kind="stable")
    cand_pts = []
    cand_idx = []
    seen_grid = set()
    for i in order:
        if local_pop[i] <= 0:
            break
        gx = int(math.floor(net.pxy[i, 0] / 0.55))
        gy = int(math.floor(net.pxy[i, 1] / 0.55))
        if (gx, gy) in seen_grid:
            continue
        seen_grid.add((gx, gy))
        cand_pts.append(net.pxy[i])
        cand_idx.append(i)
        if len(cand_pts) >= 2600:
            break
    cand_pts = np.array(cand_pts)
    n_c = len(cand_pts)

    rows, cols = [], []
    for ci, orig_i in enumerate(cand_idx):
        nb = local_nbrs[orig_i]
        rows.extend([ci] * len(nb))
        cols.extend(nb)
    M_cand = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_c, net.n_people))

    d_edge = np.full(n_c, np.inf)
    for u, v in net.edges:
        d2 = seg_point_dists_sq(net.nodes[u], net.nodes[v], cand_pts)
        d_edge = np.minimum(d_edge, np.sqrt(d2))

    for _ in range(max_steps):
        if net.people_near() >= target_near:
            break

        uncov_mask = (net.cover_cnt == 0)
        uncov_pop_full = np.where(uncov_mask, net.ppop, 0.0)
        cand_gain_est = M_cand @ uncov_pop_full

        valid = (d_edge >= 0.72) & (cand_gain_est > 0)
        if not np.any(valid):
            break

        ux = net.px[uncov_mask]
        uy = net.py[uncov_mask]
        uxy = net.pxy[uncov_mask]
        upop = net.ppop[uncov_mask]

        proxy = np.where(valid, cand_gain_est / np.maximum(d_edge - 0.75, 0.22), -1.0)
        top_c = np.argsort(-proxy)[:40]

        coords = np.array(net.nodes)
        elist = list(net.edges)
        u_arr = np.array([e[0] for e in elist])
        v_arr = np.array([e[1] for e in elist])
        A = coords[u_arr]
        B = coords[v_arr]
        AB = B - A
        AB2 = np.maximum(AB[:, 0] ** 2 + AB[:, 1] ** 2, 1e-12)

        tip_ids = [u for u in range(net.n_peaks, len(net.nodes)) if 1 <= len(net.adj[u]) <= 2]
        tip_coords = coords[tip_ids] if tip_ids else None

        best_eff = 0.0
        best_move = None

        for ci in top_c:
            if proxy[ci] <= 0:
                break
            q = cand_pts[ci]

            t = np.clip(((q[0] - A[:, 0]) * AB[:, 0] + (q[1] - A[:, 1]) * AB[:, 1]) / AB2, 0.0, 1.0)
            proj_x = A[:, 0] + t * AB[:, 0]
            proj_y = A[:, 1] + t * AB[:, 1]
            d2 = (q[0] - proj_x) ** 2 + (q[1] - proj_y) ** 2
            ei = int(np.argmin(d2))
            dist = math.sqrt(float(d2[ei]))
            if dist >= 0.25:
                proj = np.array([proj_x[ei], proj_y[ei]])
                unit = (q - proj) / dist
                cand_lens = [dist]
                if dist > 1.02:
                    cand_lens.append(dist - 0.94)
                if dist > 0.55:
                    cand_lens.append(dist - 0.45)
                for cl in cand_lens:
                    if cl < 0.08:
                        continue
                    q_end = proj + cl * unit
                    gain = net.new_pop_for_seg_uncov(proj, q_end, ux, uy, uxy, upop) / net.tot_pop
                    if gain <= 0:
                        continue
                    eff = gain / cl
                    if eff > best_eff:
                        best_eff = eff
                        best_move = ("edge", ei, float(t[ei]), proj, q_end, elist[ei])

            if tip_coords is not None:
                td = np.hypot(tip_coords[:, 0] - q[0], tip_coords[:, 1] - q[1])
                near_tips = np.argsort(td)[:2]
                for ti in near_tips:
                    dist_t = float(td[ti])
                    if dist_t < 0.6 or dist_t > 5.0:
                        continue
                    u_tip = tip_ids[int(ti)]
                    p_tip = tip_coords[int(ti)]
                    unit = (q - p_tip) / dist_t
                    for cl in (dist_t, dist_t - 0.92):
                        if cl < 0.35:
                            continue
                        q_end = p_tip + cl * unit
                        gain = net.new_pop_for_seg_uncov(p_tip, q_end, ux, uy, uxy, upop) / net.tot_pop
                        if gain <= 0:
                            continue
                        eff = gain / cl
                        if eff > best_eff:
                            best_eff = eff
                            best_move = ("node", u_tip, p_tip, q_end)

        if best_move is None:
            break

        if best_move[0] == "edge":
            _, ei, t_val, proj, q_end, (ea, eb) = best_move
            if t_val <= 0.02:
                attach = ea
            elif t_val >= 0.98:
                attach = eb
            else:
                attach = net.split_edge_at(ea, eb, proj)
            p_start = net.nodes[attach]
        else:
            _, attach, p_start, q_end = best_move

        qn = net.add_node(q_end)
        net.add_edge(attach, qn)
        d_new = np.sqrt(seg_point_dists_sq(p_start, net.nodes[qn], cand_pts))
        d_edge = np.minimum(d_edge, d_new)


# --- Stage 4: Spur Absorption + Coverage Reattachment + 2D Pullback + Bridging + Pruning ---

def absorb_spurs_by_bending(net, target_near, target_detour, target_cut=0.0, passes=2):
    """Try deleting each coverage leaf spur (p, v) and absorbing its uniquely-covered cells by
    slightly bending a nearby edge (a, b) or shifting a nearby non-peak node! Eliminates parallel
    bar duplication for huge track savings."""
    for _ in range(passes):
        improved = False
        core = net.peak_core_nodes()
        leaves = [u for u in range(net.n_peaks, len(net.nodes)) if len(net.adj[u]) == 1]
        # Sort leaves by incident edge length descending
        leaves.sort(key=lambda u: -net.edge_len(u, next(iter(net.adj[u]))))

        for u in leaves:
            if len(net.adj[u]) != 1:
                continue
            p = next(iter(net.adj[u]))
            L_rem = net.edge_len(p, u)
            if L_rem < 0.35:
                continue
            e_uv = (p, u) if p < u else (u, p)
            cells = net.edge_cells.get(e_uv, np.array([], dtype=int))
            only = cells[net.cover_cnt[cells] == 1] if len(cells) > 0 else np.array([], dtype=int)

            # Remove the spur temporarily
            net.remove_edge(p, u)
            if net.people_near() >= target_near and (target_cut == 0.0 or net.cut_ok(target_cut)):
                improved = True
                continue
            if len(only) == 0:
                net.add_edge(p, u)
                continue

            # Weighted centroid of lost cells
            w_pop = net.ppop[only]
            c_lost = (net.pxy[only] * w_pop[:, None]).sum(axis=0) / max(float(w_pop.sum()), 1e-9)

            # Find closest 4 OTHER edges to c_lost (within 2.6 km)
            cur_edges = list(net.edges)
            if not cur_edges:
                net.add_edge(p, u)
                continue
            coords = np.array(net.nodes)
            eu = np.array([e[0] for e in cur_edges])
            ev = np.array([e[1] for e in cur_edges])
            A, B = coords[eu], coords[ev]
            AB = B - A
            AB2 = np.maximum(AB[:, 0] ** 2 + AB[:, 1] ** 2, 1e-12)
            t = np.clip(((c_lost[0] - A[:, 0]) * AB[:, 0] + (c_lost[1] - A[:, 1]) * AB[:, 1]) / AB2, 0.0, 1.0)
            px = A[:, 0] + t * AB[:, 0]
            py = A[:, 1] + t * AB[:, 1]
            d = np.hypot(c_lost[0] - px, c_lost[1] - py)

            absorbed = False
            for ei in np.argsort(d)[:5]:
                dist = float(d[ei])
                if dist > 2.6 or dist < 0.05:
                    continue
                ea, eb = cur_edges[ei]
                L_ab = net.edge_len(ea, eb)
                tv = float(t[ei])
                if L_ab < 0.8 or tv < 0.08 or tv > 0.92:
                    continue
                proj = np.array([px[ei], py[ei]])
                vec = c_lost - proj
                # Try bending (ea, eb) slightly toward c_lost
                for shift in (max(0.15, dist - 0.92), max(0.2, dist - 0.65)):
                    if shift >= dist:
                        w_pt = c_lost.copy()
                    else:
                        w_pt = proj + (shift / dist) * vec
                    extra = float(
                        math.hypot(w_pt[0] - coords[ea, 0], w_pt[1] - coords[ea, 1]) +
                        math.hypot(w_pt[0] - coords[eb, 0], w_pt[1] - coords[eb, 1])
                    ) - L_ab
                    if extra >= L_rem - 0.15 or extra <= 0.0:
                        continue
                    on_core = (ea in core) and (eb in core)
                    net.remove_edge(ea, eb)
                    wn = net.add_node(w_pt)
                    net.add_edge(ea, wn)
                    net.add_edge(wn, eb)
                    ok = (net.people_near() >= target_near)
                    if ok and on_core:
                        ok = (net.mean_detour() <= target_detour)
                    if ok and target_cut > 0.0:
                        ok = net.cut_ok(target_cut)
                    if ok:
                        if on_core:
                            core.add(wn)
                        improved = True
                        absorbed = True
                        break
                    net.remove_edge(ea, wn)
                    net.remove_edge(wn, eb)
                    net.nodes.pop()
                    net.add_edge(ea, eb)
                if absorbed:
                    break

            if not absorbed:
                net.add_edge(p, u)

        if not improved:
            break


def reattach_coverage_trees(net, target_near, passes=2):
    for _ in range(passes):
        improved = False
        core = net.peak_core_nodes()
        bridges, _ = net.bridges_set()
        cov_bridges = [e for e in bridges if (e[0] not in core) or (e[1] not in core)]
        cov_bridges.sort(key=lambda e: -net.edge_len(e[0], e[1]))

        for u, v in cov_bridges:
            if (u, v) not in net.edges:
                continue
            L_old = net.edge_len(u, v)
            if L_old < 0.5:
                continue
            net.remove_edge(u, v)
            main_comp = {0}
            q = [0]
            while q:
                x = q.pop()
                for y in net.adj[x]:
                    if y not in main_comp:
                        main_comp.add(y)
                        q.append(y)
            child = v if u in main_comp else u
            sub_comp = {child}
            q = [child]
            while q:
                x = q.pop()
                for y in net.adj[x]:
                    if y not in sub_comp:
                        sub_comp.add(y)
                        q.append(y)

            main_edges = [e for e in net.edges if e[0] in main_comp and e[1] in main_comp]
            if not main_edges:
                net.add_edge(u, v)
                continue
            coords = np.array(net.nodes)
            eu = np.array([e[0] for e in main_edges])
            ev = np.array([e[1] for e in main_edges])
            A, B = coords[eu], coords[ev]
            AB = B - A
            AB2 = np.maximum(AB[:, 0] ** 2 + AB[:, 1] ** 2, 1e-12)

            best_save = 0.08
            best_rep = None
            for s_node in sub_comp:
                p = coords[s_node]
                t = np.clip(((p[0] - A[:, 0]) * AB[:, 0] + (p[1] - A[:, 1]) * AB[:, 1]) / AB2, 0.0, 1.0)
                px = A[:, 0] + t * AB[:, 0]
                py = A[:, 1] + t * AB[:, 1]
                d = np.hypot(p[0] - px, p[1] - py)
                ei = int(np.argmin(d))
                dist = float(d[ei])
                if dist < L_old - best_save and dist >= 0.03:
                    proj = np.array([px[ei], py[ei]])
                    gain = net.new_pop_for_seg(p, proj)
                    if (net.covered_pop + gain) / net.tot_pop >= target_near:
                        best_save = L_old - dist
                        best_rep = (s_node, float(t[ei]), proj, main_edges[ei])

            if best_rep is not None:
                s_node, tv, proj, (ea, eb) = best_rep
                if tv <= 0.02:
                    attach = ea
                elif tv >= 0.98:
                    attach = eb
                else:
                    attach = net.split_edge_at(ea, eb, proj)
                net.add_edge(s_node, attach)
                improved = True
            else:
                net.add_edge(u, v)

        if not improved:
            break


def rubber_band_2d(net, target_near, target_detour, target_cut=0.0, passes=3):
    for _ in range(passes):
        improved = False
        core = net.peak_core_nodes()

        leaves = [u for u in range(net.n_peaks, len(net.nodes)) if len(net.adj[u]) == 1]
        for u in leaves:
            if len(net.adj[u]) != 1:
                continue
            p = next(iter(net.adj[u]))
            pu = net.nodes[u].copy()
            pp = net.nodes[p]
            L = float(np.hypot(pu[0] - pp[0], pu[1] - pp[1]))
            if L < 0.03:
                net.remove_edge(p, u)
                if net.people_near() >= target_near and (target_cut == 0.0 or net.cut_ok(target_cut)):
                    improved = True
                else:
                    net.add_edge(p, u)
                continue

            net.remove_edge(p, u)
            if net.people_near() >= target_near and (target_cut == 0.0 or net.cut_ok(target_cut)):
                improved = True
                continue
            net.add_edge(p, u)

            lo, hi = 0.0, 1.0
            for _bs in range(7):
                mid = 0.5 * (lo + hi)
                net.move_node(u, pp + mid * (pu - pp))
                if net.people_near() >= target_near and (target_cut == 0.0 or net.cut_ok(target_cut)):
                    hi = mid
                else:
                    lo = mid
            best_xy = pp + hi * (pu - pp)
            best_L = hi * L
            net.move_node(u, best_xy)
            if hi < 0.99:
                improved = True

            vec = best_xy - pp
            if best_L > 0.25:
                for step_r in (0.25, 0.12):
                    if best_L - step_r < 0.05:
                        continue
                    base_ang = math.atan2(vec[1], vec[0])
                    found_2d = False
                    for da in (-0.35, 0.35, -0.18, 0.18):
                        nr = best_L - step_r
                        cand = np.array([pp[0] + nr * math.cos(base_ang + da),
                                         pp[1] + nr * math.sin(base_ang + da)])
                        net.move_node(u, cand)
                        if net.people_near() >= target_near and (target_cut == 0.0 or net.cut_ok(target_cut)):
                            best_xy = cand
                            best_L = nr
                            vec = best_xy - pp
                            improved = True
                            found_2d = True
                            break
                    if not found_2d:
                        net.move_node(u, best_xy)

        deg2 = [u for u in range(net.n_peaks, len(net.nodes)) if len(net.adj[u]) == 2]
        for u in deg2:
            if len(net.adj[u]) != 2:
                continue
            a, b = list(net.adj[u])
            if (min(a, b), max(a, b)) in net.edges:
                continue
            on_core = (u in core)
            pa, pb, pu = net.nodes[a], net.nodes[b], net.nodes[u].copy()
            ab = pb - pa
            ab2 = float(ab[0] * ab[0] + ab[1] * ab[1])
            if ab2 < 1e-9:
                continue
            t = max(0.0, min(1.0, float(((pu[0] - pa[0]) * ab[0] + (pu[1] - pa[1]) * ab[1]) / ab2)))
            proj = pa + t * ab
            if math.hypot(pu[0] - proj[0], pu[1] - proj[1]) < 0.03:
                continue

            net.remove_edge(u, a)
            net.remove_edge(u, b)
            net.add_edge(a, b)
            ok_full = (net.people_near() >= target_near)
            if ok_full and on_core:
                ok_full = (net.mean_detour() <= target_detour)
            if ok_full and target_cut > 0.0:
                ok_full = net.cut_ok(target_cut)
            if ok_full:
                improved = True
                continue
            net.remove_edge(a, b)
            net.add_edge(u, a)
            net.add_edge(u, b)

            lo, hi = 0.0, 1.0
            for _bs in range(6):
                mid = 0.5 * (lo + hi)
                net.move_node(u, proj + mid * (pu - proj))
                ok = (net.people_near() >= target_near)
                if ok and on_core:
                    ok = (net.mean_detour() <= target_detour)
                if ok and target_cut > 0.0:
                    ok = net.cut_ok(target_cut)
                if ok:
                    hi = mid
                else:
                    lo = mid
            if hi < 0.95:
                net.move_node(u, proj + hi * (pu - proj))
                improved = True
            else:
                net.move_node(u, pu)

        smooth_steiner_junctions(net, target_detour=target_detour, target_cut=target_cut, min_near=target_near, passes=1)

        if not improved:
            break


def bridge_spurs_to_prune_backbone(net, target_detour, target_cut, target_near):
    coords = np.array(net.nodes)
    core = net.peak_core_nodes()
    long_edges = [
        e for e in net.edges
        if e[0] in core and e[1] in core and net.edge_len(e[0], e[1]) >= 4.0
    ]
    if not long_edges:
        return
    ntree = cKDTree(coords)
    cand_links = []
    for a, b in ntree.query_pairs(2.8):
        if (a, b) in net.edges:
            continue
        if (a not in core) or (b not in core):
            if net.adj[a] & net.adj[b]:
                continue
            d = net.edge_len(a, b)
            if 0.2 <= d <= 2.8:
                cand_links.append((d, a, b))
    cand_links.sort()

    for d_add, a, b in cand_links[:40]:
        if (a, b) in net.edges:
            continue
        net.add_edge(a, b)
        removed_len = 0.0
        for u, v in sorted(long_edges, key=lambda e: -net.edge_len(e[0], e[1])):
            if (u, v) not in net.edges:
                continue
            L_uv = net.edge_len(u, v)
            if L_uv < d_add + 0.8:
                break
            cells = net.edge_cells[(u, v)]
            if len(cells) > 0:
                only = cells[net.cover_cnt[cells] == 1]
                if len(only) > 0 and (net.covered_pop - float(net.ppop[only].sum())) / net.tot_pop < target_near:
                    continue
            net.remove_edge(u, v)
            if net.is_single_component_with_all_peaks() and net.cut_ok(target_cut) and net.mean_detour() <= target_detour:
                removed_len += L_uv
                break
            else:
                net.add_edge(u, v)
        if removed_len <= d_add + 0.5:
            net.remove_edge(a, b)


def prune_edges(net, target_detour, target_cut, target_near):
    changed = True
    while changed:
        changed = False
        core = net.peak_core_nodes()
        elist = sorted(net.edges, key=lambda e: -net.edge_len(e[0], e[1]))
        for u, v in elist:
            if (u, v) not in net.edges:
                continue
            cells = net.edge_cells[(u, v)]
            if len(cells) > 0:
                only = cells[net.cover_cnt[cells] == 1]
                lost_pop = float(net.ppop[only].sum()) if len(only) > 0 else 0.0
                if (net.covered_pop - lost_pop) / net.tot_pop < target_near:
                    continue
            on_core = (u in core) and (v in core)
            net.remove_edge(u, v)
            if not net.is_single_component_with_all_peaks():
                net.add_edge(u, v)
                continue
            if on_core:
                if (not net.cut_ok(target_cut)) or (net.mean_detour() > target_detour):
                    net.add_edge(u, v)
                    continue
            elif target_cut > 0.0 and not net.cut_ok(target_cut):
                net.add_edge(u, v)
                continue
            changed = True


def solve(city):
    peaks = city["peaks"]
    people = city["people"]
    target_near, target_detour, target_cut, local_nbrs, local_pop = compute_adaptive_targets(people, peaks)

    # 1. Multi-builder Steiner backbone (leave 0.045 detour headroom for rich edge bending!)
    backbone_detour = target_detour - 0.045
    net = build_best_backbone(peaks, people, backbone_detour=backbone_detour, target_cut=target_cut)

    # 2. Bend backbone edges into dense adjacent 1km-disc neighborhoods using detour headroom!
    bend_edges_for_coverage(net, target_near=target_near, target_detour=target_detour,
                            target_cut=target_cut, local_pop=local_pop, max_bends=120, min_eff=0.0018)

    # 3. Fast incremental taut + lateral-sweeping coverage expansion
    expand_coverage_sweeping(net, target_near=target_near, local_nbrs=local_nbrs, local_pop=local_pop, max_steps=600)

    # Planarize any crossings (0 km cost, improves detour & creates free cycles)
    net.planarize()

    # 4. Second rural-bridge relaxation pass (now that full network length is known!)
    if target_cut > 0.0:
        relax_rural_bridges(net, target_detour=target_detour, target_cut=target_cut, min_near=target_near)

    # 5. Spur absorption by edge bending + subtree reattachment + spur-backbone bridging
    absorb_spurs_by_bending(net, target_near=target_near, target_detour=target_detour, target_cut=target_cut, passes=2)
    reattach_coverage_trees(net, target_near=target_near, passes=2)
    bridge_spurs_to_prune_backbone(net, target_detour=target_detour, target_cut=target_cut, target_near=target_near)

    # 6. Fermat Y-merges + 2D rubber-band pullback + final pruning
    apply_fermat_splits(net, target_detour=target_detour, target_cut=target_cut, min_near=target_near, max_passes=3)
    rubber_band_2d(net, target_near=target_near, target_detour=target_detour, target_cut=target_cut, passes=3)
    prune_edges(net, target_detour=target_detour, target_cut=target_cut, target_near=target_near)

    return net.cleanup_and_export()


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python entry.py city.json network.json")
    city = json.load(open(sys.argv[1]))
    net = solve(city)
    json.dump(net, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
