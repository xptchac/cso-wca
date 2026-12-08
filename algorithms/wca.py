import time
from functools import cmp_to_key
import numpy as np


def _is_better_wca(cost_a, viol_a, cost_b, viol_b, eps):
    feas_a = viol_a <= eps
    feas_b = viol_b <= eps
    if feas_a and not feas_b:
        return True
    if not feas_a and feas_b:
        return False
    if feas_a and feas_b:
        return cost_a < cost_b
    return viol_a < viol_b


def _sort_population(costs, viols, eps):
    indices = list(range(len(costs)))

    def compare(i, j):
        if _is_better_wca(costs[i], viols[i], costs[j], viols[j], eps):
            return -1
        if _is_better_wca(costs[j], viols[j], costs[i], viols[i], eps):
            return 1
        return 0

    return sorted(indices, key=cmp_to_key(compare))


def run_wca(
    func,
    lb,
    ub,
    constraint=None,
    n_pop=25,
    n_sr=4,
    d_max=0.2,
    c_val=2.0,
    mu=0.1,
    max_iter=60,
    seed=42,
):
    start_time = time.perf_counter()
    rng = np.random.default_rng(seed)
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    dim = len(lb)
    if constraint is None:
        constraint = lambda _x: 0.0

    n_sr = max(2, min(n_sr, n_pop - 1))
    n_rivers = n_sr - 1
    n_streams = n_pop - n_sr

    pop = rng.uniform(lb, ub, size=(n_pop, dim))
    costs = np.array([func(p) for p in pop], dtype=float)
    viols = np.array([constraint(p) for p in pop], dtype=float)
    nfes = n_pop

    eps_start, eps_end = 0.01, 0.001
    order = _sort_population(costs, viols, eps_start)
    pop, costs, viols = pop[order], costs[order], viols[order]

    sea = pop[0].copy()
    sea_cost, sea_viol = float(costs[0]), float(viols[0])

    rivers = pop[1:n_sr].copy()
    rivers_cost, rivers_viol = costs[1:n_sr].copy(), viols[1:n_sr].copy()

    streams = pop[n_sr:].copy()
    streams_cost, streams_viol = costs[n_sr:].copy(), viols[n_sr:].copy()

    c_shifted = costs[:n_sr] - costs[n_sr]
    denom = np.sum(np.abs(c_shifted))
    if np.isclose(denom, 0.0):
        ns = np.full(n_sr, n_streams // n_sr, dtype=int)
    else:
        ns = np.round(np.abs(c_shifted) / denom * n_streams).astype(int)

    while int(np.sum(ns)) > n_streams:
        ns[int(np.argmax(ns))] -= 1
    while int(np.sum(ns)) < n_streams:
        ns[0] += 1

    stream_parent = np.zeros(n_streams, dtype=int)
    idx_cursor = 0
    for parent_id, count in enumerate(ns):
        stream_parent[idx_cursor : idx_cursor + count] = parent_id
        idx_cursor += count

    curr_dmax = float(d_max)
    history_cost = [sea_cost]
    snapshots = [{
        "iter": 0,
        "sea": sea.copy(),
        "rivers": rivers.copy(),
        "streams": streams.copy(),
        "stream_parent": stream_parent.copy(),
        "best_cost": sea_cost,
        "best_viol": sea_viol,
        "d_max": curr_dmax,
        "eps": eps_start,
        "nfes": nfes,
        "swaps": 0,
        "evap_events": 0,
        "rain_points": np.empty((0, dim)),
        "note": f"Khởi tạo {n_pop} giọt mưa → Phân cấp thành 1 Biển, {n_rivers} Sông và {n_streams} Suối.",
    }]

    for it in range(1, max_iter + 1):
        eps = eps_start - (eps_start - eps_end) * ((it - 1) / max(1, max_iter - 1))
        swaps = 0
        evap_global = 0
        evap_sea = 0
        rain_pts = []

        for s in range(n_streams):
            parent = stream_parent[s]
            target = sea if parent == 0 else rivers[parent - 1]
            streams[s] = np.clip(
                streams[s] + rng.random(dim) * c_val * (target - streams[s]), lb, ub
            )
            streams_cost[s] = func(streams[s])
            streams_viol[s] = constraint(streams[s])
            nfes += 1

        for r in range(n_rivers):
            rivers[r] = np.clip(
                rivers[r] + rng.random(dim) * c_val * (sea - rivers[r]), lb, ub
            )
            rivers_cost[r] = func(rivers[r])
            rivers_viol[r] = constraint(rivers[r])
            nfes += 1

        for s in range(n_streams):
            parent = stream_parent[s]
            if parent == 0:
                if _is_better_wca(streams_cost[s], streams_viol[s], sea_cost, sea_viol, eps):
                    sea, streams[s] = streams[s].copy(), sea.copy()
                    sea_cost, streams_cost[s] = float(streams_cost[s]), sea_cost
                    sea_viol, streams_viol[s] = float(streams_viol[s]), sea_viol
                    swaps += 1
            else:
                r = parent - 1
                if _is_better_wca(
                    streams_cost[s], streams_viol[s], rivers_cost[r], rivers_viol[r], eps
                ):
                    rivers[r], streams[s] = streams[s].copy(), rivers[r].copy()
                    rivers_cost[r], streams_cost[s] = streams_cost[s], rivers_cost[r]
                    rivers_viol[r], streams_viol[s] = streams_viol[s], rivers_viol[r]
                    swaps += 1

        for r in range(n_rivers):
            if _is_better_wca(rivers_cost[r], rivers_viol[r], sea_cost, sea_viol, eps):
                sea, rivers[r] = rivers[r].copy(), sea.copy()
                sea_cost, rivers_cost[r] = float(rivers_cost[r]), sea_cost
                sea_viol, rivers_viol[r] = float(rivers_viol[r]), sea_viol
                swaps += 1

        for r in range(n_rivers):
            if np.linalg.norm(sea - rivers[r]) < curr_dmax:
                evap_global += 1
                s_indices = np.where(stream_parent == (r + 1))[0]
                n_new = len(s_indices) + 1
                new_drops = rng.uniform(lb, ub, size=(n_new, dim))
                new_c = np.array([func(p) for p in new_drops], dtype=float)
                new_v = np.array([constraint(p) for p in new_drops], dtype=float)
                nfes += n_new
                rain_pts.extend(new_drops.copy())

                sub_order = _sort_population(new_c, new_v, eps)
                rivers[r] = new_drops[sub_order[0]]
                rivers_cost[r], rivers_viol[r] = new_c[sub_order[0]], new_v[sub_order[0]]
                for k_idx, s_idx in enumerate(s_indices):
                    streams[s_idx] = new_drops[sub_order[k_idx + 1]]
                    streams_cost[s_idx] = new_c[sub_order[k_idx + 1]]
                    streams_viol[s_idx] = new_v[sub_order[k_idx + 1]]

        sea_streams = np.where(stream_parent == 0)[0]
        for s_idx in sea_streams:
            if np.linalg.norm(sea - streams[s_idx]) < curr_dmax:
                evap_sea += 1
                streams[s_idx] = np.clip(
                    sea + np.sqrt(mu) * rng.standard_normal(dim), lb, ub
                )
                streams_cost[s_idx] = func(streams[s_idx])
                streams_viol[s_idx] = constraint(streams[s_idx])
                nfes += 1
                rain_pts.append(streams[s_idx].copy())

        curr_dmax = max(0.0, curr_dmax - curr_dmax / max_iter)

        notes = [f"Cập nhật dòng chảy (Suối → Sông → Biển)."]
        if swaps > 0:
            notes.append(f"Hoán đổi vị trí {swaps} lần do phát hiện nghiệm tốt hơn.")
        if evap_global > 0:
            notes.append(f"Kích hoạt Bay hơi & Mưa toàn cục cho {evap_global} nhánh Sông!")
        if evap_sea > 0:
            notes.append(f"Mưa quanh Biển (μ={mu}) cho {evap_sea} Suối trực tiếp.")

        history_cost.append(sea_cost)
        snapshots.append({
            "iter": it,
            "sea": sea.copy(),
            "rivers": rivers.copy(),
            "streams": streams.copy(),
            "stream_parent": stream_parent.copy(),
            "best_cost": sea_cost,
            "best_viol": sea_viol,
            "d_max": curr_dmax,
            "eps": eps,
            "nfes": nfes,
            "swaps": swaps,
            "evap_events": evap_global + evap_sea,
            "rain_points": np.array(rain_pts, dtype=float) if rain_pts else np.empty((0, dim)),
            "note": " ".join(notes),
        })

    return {
        "best_pos": sea,
        "best_cost": sea_cost,
        "best_viol": sea_viol,
        "nfes": nfes,
        "runtime": time.perf_counter() - start_time,
        "history_cost": history_cost,
        "snapshots": snapshots,
    }