import time
import numpy as np


def _is_better(cost_a, viol_a, cost_b, viol_b, eps=1e-6):
    feas_a = viol_a <= eps
    feas_b = viol_b <= eps
    if feas_a and not feas_b:
        return True
    if not feas_a and feas_b:
        return False
    if feas_a and feas_b:
        return cost_a < cost_b
    return viol_a < viol_b


def _seeking_mode(
    cat_pos, cat_cost, cat_viol, func, constraint, lb, ub, smp, srd, cdc, spc, rng
):
    dim = len(cat_pos)
    evals = 0

    if spc:
        j = max(1, smp - 1)
        candidates = [cat_pos.copy()]
        cand_costs = [cat_cost]
        cand_viols = [cat_viol]
    else:
        j = smp
        candidates = []
        cand_costs = []
        cand_viols = []

    if 0 < cdc <= 1.0:
        n_change = max(1, int(round(cdc * dim)))
    else:
        n_change = min(dim, max(1, int(cdc)))

    for _ in range(j):
        clone = cat_pos.copy()
        dims_to_change = rng.choice(dim, size=n_change, replace=False)
        for d in dims_to_change:
            sign = rng.choice([-1.0, 1.0])
            step = srd * abs(clone[d]) if abs(clone[d]) > 1e-6 else srd * 0.05 * (ub[d] - lb[d])
            clone[d] = np.clip(clone[d] + sign * step, lb[d], ub[d])
        candidates.append(clone)
        cand_costs.append(func(clone))
        cand_viols.append(constraint(clone))
        evals += 1

    fs = np.array(cand_costs, dtype=float) + 1e4 * np.array(cand_viols, dtype=float)
    fs_max, fs_min = np.max(fs), np.min(fs)

    if np.isclose(fs_max, fs_min):
        probs = np.ones(len(candidates), dtype=float) / len(candidates)
    else:
        p_raw = np.abs(fs - fs_max) / (fs_max - fs_min)
        p_sum = np.sum(p_raw)
        probs = p_raw / p_sum if p_sum > 0 else np.ones(len(candidates)) / len(candidates)

    chosen_idx = int(rng.choice(len(candidates), p=probs))
    return (
        candidates[chosen_idx],
        cand_costs[chosen_idx],
        cand_viols[chosen_idx],
        evals,
        np.array(candidates, dtype=float),
    )


def _tracing_mode(cat_pos, cat_vel, best_pos, func, constraint, lb, ub, c1, v_max, rng):
    r1 = rng.random(len(cat_pos))
    new_vel = cat_vel + r1 * c1 * (best_pos - cat_pos)
    new_vel = np.clip(new_vel, -v_max, v_max)
    new_pos = np.clip(cat_pos + new_vel, lb, ub)
    return new_pos, new_vel, func(new_pos), constraint(new_pos), 1


def run_cso(
    func,
    lb,
    ub,
    constraint=None,
    n_cats=25,
    max_iter=60,
    mr=0.2,
    smp=5,
    srd=0.2,
    cdc=0.8,
    spc=True,
    c1=2.0,
    v_max_ratio=0.2,
    seed=42,
):
    start_time = time.perf_counter()
    rng = np.random.default_rng(seed)
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    dim = len(lb)
    if constraint is None:
        constraint = lambda _x: 0.0

    v_max = v_max_ratio * (ub - lb)
    positions = rng.uniform(lb, ub, size=(n_cats, dim))
    velocities = rng.uniform(-v_max, v_max, size=(n_cats, dim))
    n_tracing = max(1, int(round(mr * n_cats)))

    def assign_flags():
        fl = np.zeros(n_cats, dtype=int)  # 0: Seeking, 1: Tracing
        fl[rng.choice(n_cats, size=n_tracing, replace=False)] = 1
        return fl

    flags = assign_flags()
    costs = np.array([func(p) for p in positions], dtype=float)
    viols = np.array([constraint(p) for p in positions], dtype=float)
    nfes = n_cats

    best_idx = 0
    for i in range(1, n_cats):
        if _is_better(costs[i], viols[i], costs[best_idx], viols[best_idx]):
            best_idx = i
    best_pos = positions[best_idx].copy()
    best_cost = float(costs[best_idx])
    best_viol = float(viols[best_idx])

    history_cost = [best_cost]
    snapshots = [{
        "iter": 0,
        "positions": positions.copy(),
        "flags": flags.copy(),
        "best_pos": best_pos.copy(),
        "best_cost": best_cost,
        "best_viol": best_viol,
        "nfes": nfes,
        "n_seeking": int(np.sum(flags == 0)),
        "n_tracing": int(np.sum(flags == 1)),
        "trace_arrows": [],
        "sample_seek_origin": None,
        "sample_seek_clones": np.empty((0, dim)),
        "sample_seek_chosen": None,
        "improved": False,
        "note": "Khởi tạo ngẫu nhiên đàn mèo và phân bổ cờ Seeking / Tracing theo MR.",
    }]

    for it in range(1, max_iter + 1):
        used_flags = flags.copy()
        trace_arrows = []
        sample_origin = None
        sample_clones = np.empty((0, dim))
        sample_chosen = None
        prev_best = best_cost

        for k in range(n_cats):
            old_p = positions[k].copy()
            if used_flags[k] == 0:
                new_p, new_c, new_v, ev, clones = _seeking_mode(
                    positions[k], costs[k], viols[k],
                    func, constraint, lb, ub, smp, srd, cdc, spc, rng
                )
                if sample_origin is None:
                    sample_origin = old_p
                    sample_clones = clones
                    sample_chosen = new_p.copy()
                positions[k], costs[k], viols[k] = new_p, new_c, new_v
                nfes += ev
            else:
                new_p, new_vel, new_c, new_v, ev = _tracing_mode(
                    positions[k], velocities[k], best_pos,
                    func, constraint, lb, ub, c1, v_max, rng
                )
                trace_arrows.append((old_p, new_p.copy()))
                positions[k], velocities[k] = new_p, new_vel
                costs[k], viols[k] = new_c, new_v
                nfes += ev

        for i in range(n_cats):
            if _is_better(costs[i], viols[i], best_cost, best_viol):
                best_pos = positions[i].copy()
                best_cost = float(costs[i])
                best_viol = float(viols[i])

        improved = best_cost < prev_best - 1e-12
        n_seek = int(np.sum(used_flags == 0))
        n_trace = int(np.sum(used_flags == 1))
        note = (
            f"{n_seek} mèo Seeking rà soát vùng lân cận ({smp} bản sao/mèo); "
            f"{n_trace} mèo Tracing lao về phía x_best."
        )
        if improved:
            note += " Đã tìm thấy vị trí x_best mới tốt hơn!"

        flags = assign_flags()

        history_cost.append(best_cost)
        snapshots.append({
            "iter": it,
            "positions": positions.copy(),
            "flags": used_flags,
            "best_pos": best_pos.copy(),
            "best_cost": best_cost,
            "best_viol": best_viol,
            "nfes": nfes,
            "n_seeking": n_seek,
            "n_tracing": n_trace,
            "trace_arrows": trace_arrows,
            "sample_seek_origin": sample_origin,
            "sample_seek_clones": sample_clones,
            "sample_seek_chosen": sample_chosen,
            "improved": improved,
            "note": note,
        })

    return {
        "best_pos": best_pos,
        "best_cost": best_cost,
        "best_viol": best_viol,
        "nfes": nfes,
        "runtime": time.perf_counter() - start_time,
        "history_cost": history_cost,
        "snapshots": snapshots,
    }