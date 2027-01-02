"""Controlled temporal convergence on existing lc=0.025 mesh (nt = 1600, 3200, 6400)."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reference.fem3d import EVAL_TIMES, rel_l2_percent
from reference.fem3d_spatial_convergence import cache_path_for, run_single


def main() -> None:
    lc = 0.025
    nt_list = [1600, 3200, 6400]

    for nt in nt_list:
        run_single(lc=lc, nt=nt)

    loaded = {nt: dict(np.load(cache_path_for(lc, nt))) for nt in nt_list}
    n_nodes = len(loaded[3200]["points"])
    print(f"\n=== Temporal Convergence on lc={lc:.3f} (identical {n_nodes} mesh nodes) ===")
    print("  nt   | dt        | Time (s) | Peak Mem (MB) | Theta [min, max] (eval slices)")
    for nt in nt_list:
        d = loaded[nt]
        th = d["theta_eval"]
        print(
            f"  {nt:4d} | {1.0/nt:.7f} | {float(d['runtime_s']):8.2f} | "
            f"{float(d['peak_mem_mb']):13.1f} | [{th.min():+.6f}, {th.max():.6f}]"
        )

    print("\n=== Successive Temporal Relative L2 Differences (%) on lc=0.025 ===")
    print("  Comparison      | t=0.1    | t=0.3    | t=0.6    | t=1.0")
    for i in range(1, len(nt_list)):
        nt_p, nt_c = nt_list[i - 1], nt_list[i]
        vp, vc = loaded[nt_p]["theta_eval"], loaded[nt_c]["theta_eval"]
        diffs = [rel_l2_percent(vp[k], vc[k]) for k in range(len(EVAL_TIMES))]
        print(
            f"  nt {nt_p:4d} -> {nt_c:4d} | {diffs[0]:6.4f}% | {diffs[1]:6.4f}% | "
            f"{diffs[2]:6.4f}% | {diffs[3]:6.4f}%"
        )


if __name__ == "__main__":
    main()
