import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from benchmarks import BENCHMARKS
from algorithms import run_cso, run_wca


def main():
    os.makedirs("results", exist_ok=True)
    n_runs = 15
    n_pop = 30
    max_iter = 100

    rows = []

    for name, cfg in BENCHMARKS.items():
        cso_costs, wca_costs = [], []
        cso_nfes, wca_nfes = [], []
        cso_times, wca_times = [], []
        cso_curves, wca_curves = [], []

        for seed in range(n_runs):
            res_cso = run_cso(
                func=cfg["func"],
                constraint=cfg["constraint"],
                lb=cfg["lb"],
                ub=cfg["ub"],
                n_cats=n_pop,
                max_iter=max_iter,
                seed=seed,
                record_snapshots=False,
            )
            res_wca = run_wca(
                func=cfg["func"],
                constraint=cfg["constraint"],
                lb=cfg["lb"],
                ub=cfg["ub"],
                n_pop=n_pop,
                n_sr=4,
                d_max=1e-2,
                max_iter=max_iter,
                seed=seed,
                record_snapshots=False,
            )

            cso_costs.append(res_cso["best_cost"])
            cso_nfes.append(res_cso["nfes"])
            cso_times.append(res_cso["runtime"])
            cso_curves.append(res_cso["history_cost"])

            wca_costs.append(res_wca["best_cost"])
            wca_nfes.append(res_wca["nfes"])
            wca_times.append(res_wca["runtime"])
            wca_curves.append(res_wca["history_cost"])

        for algo, cs, nf, tm in [
            ("CSO", cso_costs, cso_nfes, cso_times),
            ("WCA", wca_costs, wca_nfes, wca_times),
        ]:
            rows.append({
                "Bài toán": name,
                "Thuật toán": algo,
                "Best": np.min(cs),
                "Mean": np.mean(cs),
                "Worst": np.max(cs),
                "SD": np.std(cs),
                "Mean NFEs": int(np.mean(nf)),
                "Mean Time (ms)": round(np.mean(tm) * 1000, 2),
            })

        fig, ax = plt.subplots(figsize=(7, 4.2))
        iters = np.arange(max_iter + 1)
        ax.plot(iters, np.mean(cso_curves, axis=0), label="CSO (Mean)", color="#F97316", linewidth=2.2)
        ax.plot(iters, np.mean(wca_curves, axis=0), label="WCA (Mean)", color="#1D6FA5", linewidth=2.2)
        ax.set_title(f"Đường cong hội tụ trung bình ({n_runs} lần chạy) — {name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Vòng lặp (Iteration)")
        ax.set_ylabel("Giá trị hàm mục tiêu tốt nhất")
        if not cfg["constrained"]:
            ax.set_yscale("log")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        plt.tight_layout()

        safe_name = name.split(" ")[0].lower()
        fig.savefig(f"results/convergence_{safe_name}.png", dpi=300)
        plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv("results/summary_results.csv", index=False, encoding="utf-8-sig")
    print("=== KẾT QUẢ THỰC NGHIỆM ===")
    print(df.to_string(index=False))
    print("\nĐã lưu bảng số liệu và đồ thị vào thư mục results/.")


if __name__ == "__main__":
    main()