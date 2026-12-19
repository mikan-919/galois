#!/usr/bin/env python3
"""
Export complete, machine-verifiable per-run and per-seed experimental results,
2-run seed averages, within-seed run SD (sigma_run), paired t-tests, 95% CIs,
Fisher exact / Mann-Whitney U tests, and Holm-Bonferroni adjusted p-values for
`paper/spin_rope.tex` into `experiments/spin_rope_paper/spin_rope_results.json`.
"""
import json
import math
import os
import sys


def mean_sd(xs):
    n = len(xs)
    m = sum(xs) / n
    if n <= 1:
        return m, 0.0
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(v)


def med_iqr(xs):
    s = sorted(xs)
    n = len(s)
    med = 0.5 * (s[n // 2 - 1] + s[n // 2]) if n % 2 == 0 else s[n // 2]
    q1 = s[n // 4]
    q3 = s[(3 * n) // 4]
    return med, q1, q3


def two_run_stats(r1, r2):
    assert len(r1) == len(r2)
    n = len(r1)
    avg = [0.5 * (a + b) for a, b in zip(r1, r2)]
    m, sd = mean_sd(avg)
    sigma_run = math.sqrt(sum((a - b) ** 2 for a, b in zip(r1, r2)) / (2.0 * n))
    return {
        "run1": [round(x, 6) for x in r1],
        "run2": [round(x, 6) for x in r2],
        "seed_avg": [round(x, 6) for x in avg],
        "mean": round(m, 4),
        "sd_across_seeds": round(sd, 4),
        "sigma_run": round(sigma_run, 4),
    }


def student_t_two_sided_p(t_val, df):
    # Exact closed-form two-sided p-value for df=4 via regularized incomplete beta / exact integral
    # For df=4: CDF(t) = 1/2 + (t / (2 * sqrt(4 + t^2))) * (1 + 2 / (4 + t^2))
    t = abs(float(t_val))
    if df == 4:
        u = 4.0 + t * t
        cdf = 0.5 + (t / (2.0 * math.sqrt(u))) * (1.0 + 2.0 / u)
        return max(0.0, min(1.0, 2.0 * (1.0 - cdf)))
    # General Simpson integration fallback
    steps = 20000
    a = t
    if a == 0.0:
        return 1.0
    # Integrate over u = 1 / (1 + x) from 0 to 1/(1+a)
    hi = 1.0 / (1.0 + a)
    h = hi / steps
    coeff = math.lgamma(0.5 * (df + 1.0)) - 0.5 * math.log(df * math.pi) - math.lgamma(0.5 * df)

    def f(u):
        if u <= 1e-15:
            return 0.0
        x = (1.0 - u) / u
        log_pdf = coeff - 0.5 * (df + 1.0) * math.log(1.0 + (x * x) / df)
        return math.exp(log_pdf) / (u * u)

    acc = f(0.0) + f(hi)
    for i in range(1, steps):
        acc += (4.0 if i % 2 == 1 else 2.0) * f(i * h)
    tail = acc * h / 3.0
    return max(0.0, min(1.0, 2.0 * tail))


def paired_t_df4(xs, ys):
    assert len(xs) == 5 and len(ys) == 5
    diffs = [x - y for x, y in zip(xs, ys)]
    md, sd = mean_sd(diffs)
    se = sd / math.sqrt(5.0)
    t_val = md / se if se > 1e-15 else 0.0
    t_crit_df4 = 2.7764451051977987
    ci_lo = md - t_crit_df4 * se
    ci_hi = md + t_crit_df4 * se
    p_raw = student_t_two_sided_p(t_val, 4)
    return {
        "diffs": [round(d, 6) for d in diffs],
        "mean_d": round(md, 4),
        "sd_d": round(sd, 4),
        "t_df4": round(t_val, 3),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "p_raw": p_raw,
    }


def holm_bonferroni(items):
    # items: list of (key, p_raw)
    m = len(items)
    indexed = sorted(enumerate(items), key=lambda x: x[1][1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, (_, p_raw)) in enumerate(indexed):
        val = min(1.0, p_raw * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return {items[i][0]: adj[i] for i in range(m)}


def fisher_two_sided(a, b, c, d):
    def log_comb(n, k):
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

    r1, r2 = a + b, c + d
    c1 = a + c
    n = r1 + r2
    denom = log_comb(n, c1)

    def prob(x):
        return math.exp(log_comb(r1, x) + log_comb(r2, c1 - x) - denom)

    p_obs = prob(a)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_sum = sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs + 1e-12)
    return min(1.0, p_sum)


def main():
    r11_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/spin_rope_r11.json"
    out_path = (
        sys.argv[2]
        if len(sys.argv) > 2
        else "experiments/spin_rope_paper/spin_rope_results.json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(r11_path, "r", encoding="utf-8") as f:
        r11 = json.load(f)

    # =========================================================================
    # Historical Snapshot B Per-Seed Arrays (Seeds [42, 43, 44, 45, 46])
    # =========================================================================
    r8_2_nm = {
        "std_rope": {
            "mean_256": [1.9363, 0.0145],
            "mean_512": [1.9028, 0.0182],
            "mean_1024": [2.1541, 0.0107],
            "2048": [2.3794, 2.4399, 2.3548, 2.3245, 2.3784],
            "yarn8x": [2.1828, 2.1796, 2.1832, 2.1628, 2.1951],
        },
        "vo_rope_run1": {
            "mean_256": [1.9256, 0.0042],
            "mean_512": [1.9090, 0.0094],
            "mean_1024": [2.2810, 0.0172],
            "2048": [2.8131, 2.9205, 2.9416, 2.9323, 2.9346],
            "yarn8x": [2.1888, 2.2196, 2.2165, 2.2087, 2.2131],
            "qkyarn8x": [2.1782, 2.2250, 2.2144, 2.2056, 2.2137],
        },
        "vo_inffreeze20_run1": {
            "mean_256": [1.9279, 0.0038],
            "mean_512": [1.9168, 0.0091],
            "mean_1024": [2.2086, 0.0107],
            "2048": [2.4636, 2.5108, 2.5063, 2.4149, 2.4609],
            "yarn8x": [2.1888, 2.2176, 2.2182, 2.2074, 2.2137],
            "qkyarn8x": [2.1105, 2.1435, 2.1318, 2.1081, 2.0879],
        },
        "alibi": {
            "mean_256": [1.9152, 0.0076],
            "mean_512": [1.8402, 0.0126],
            "mean_1024": [1.9927, 0.0054],
            "2048": [1.8434, 1.8470, 1.8591, 1.8385, 1.8465],
        },
        "proper_time_vo": {
            "mean_256": [1.9247, 0.0043],
            "mean_512": [1.9244, 0.0155],
            "mean_1024": [2.3039, 0.0235],
            "2048": [2.8790, 2.8230, 2.7611, 2.9075, 2.8064],
        },
        "signed_u1_run1": {
            "mean_256": [1.9351, 0.0067],
            "mean_512": [1.9062, 0.0150],
            "mean_1024": [2.1516, 0.0091],
            "2048": [2.3621, 2.3707, 2.3937, 2.4311, 2.3543],
            "yarn8x": [2.1185, 2.1743, 2.1506, 2.1160, 2.1322],
        },
        "spin_vo_run1": {
            "mean_256": [1.9339, 0.0134],
            "mean_512": [1.8992, 0.0138],
            "mean_1024": [2.1416, 0.0122],
            "2048": [2.3857, 2.3424, 2.3447, 2.3547, 2.3220],
            "yarn8x": [2.1207, 2.1479, 2.1470, 2.1230, 2.1501],
        },
        "spin_gauge": {
            "mean_256": [1.9361, 0.0139],
            "mean_512": [1.9144, 0.0138],
            "mean_1024": [2.1692, 0.0140],
            "2048": [2.4331, 2.4570, 2.4121, 2.4459, 2.5203],
        },
        "vo_mixed_wo_adamw": {
            "mean_256": [1.9614, 0.0100],
            "mean_512": [1.9462, 0.0134],
            "mean_1024": [2.2439, 0.0085],
            "2048": [2.6403, 2.6938, 2.5920, 2.8319, 2.6999],
            "yarn8x": [2.2193, 2.2428, 2.3057, 2.2681, 2.2988],
            "qkyarn8x": [2.2028, 2.2266, 2.2345, 2.2371, 2.2598],
            "inffrz20_2048_mean": [2.4273, 0.0282],
        },
    }

    r9_2a_nm = {
        "signed_u1_run2": {
            "256": [1.9330, 1.9335, 1.9369, 1.9224, 1.9427],
            "512": [1.9138, 1.8954, 1.9108, 1.8948, 1.9138],
            "1024": [2.1432, 2.1601, 2.1518, 2.1494, 2.1405],
            "2048": [2.3402, 2.3702, 2.4192, 2.4076, 2.3487],
            "yarn8x": [2.1176, 2.1351, 2.1550, 2.1138, 2.1068],
        },
        "spin_vo_run2": {
            "256": [1.9409, 1.9202, 1.9264, 1.9134, 1.9620],
            "512": [1.9234, 1.8746, 1.9033, 1.8794, 1.9193],
            "1024": [2.1612, 2.1408, 2.1449, 2.1388, 2.1493],
            "2048": [2.3978, 2.3727, 2.3650, 2.3485, 2.2819],
            "yarn8x": [2.1345, 2.1713, 2.1584, 2.1125, 2.1425],
        },
    }

    r8_3_aw_rc = {
        "std_rope_aw": {
            "mean_256": [2.0097, 0.0063],
            "2048": [2.8645, 2.3879, 3.0720, 2.4693, 2.4222],
            "yarn8x": [2.1682, 2.1649, 2.2158, 2.1747, 2.1868],
        },
        "vo_rope_aw": {
            "mean_256": [1.9966, 0.0100],
            "2048": [2.2371, 2.2233, 2.2308, 2.2690, 2.2353],
            "yarn8x": [2.2013, 2.2410, 2.2903, 2.2142, 2.2368],
            "qkyarn8x": [2.1088, 2.1533, 2.1568, 2.1301, 2.1493],
        },
        "spin_vo_aw_run1": {
            "mean_256": [1.9936, 0.0053],
            "2048": [2.1362, 2.1486, 2.1499, 2.1190, 2.1308],
            "yarn8x": [2.1083, 2.0959, 2.1425, 2.0827, 2.1029],
        },
        "std_rope_rcmuon": {
            "mean_256": [1.8930, 0.0074],
            "mean_2048": [2.2777, 0.0263],
            "yarn8x": [2.1802, 2.1423, 2.1975, 2.1673, 2.2130],
        },
        "spin_vo_rcmuon": {
            "mean_256": [1.8980, 0.0047],
            "mean_2048": [2.3752, 0.0813],
            "yarn8x": [2.1598, 2.1337, 2.0899, 2.1074, 2.1599],
        },
    }

    r9_2b_aw = {
        "signed_u1_aw_run1": {
            "256": [1.9997, 2.0066, 2.0134, 2.0088, 2.0120],
            "512": [1.9666, 1.9735, 1.9905, 1.9884, 1.9789],
            "1024": [2.1564, 2.1621, 2.1869, 2.1630, 2.1654],
            "2048": [2.1488, 2.1515, 2.1813, 2.1340, 2.1410],
            "yarn8x": [2.1181, 2.1036, 2.1178, 2.0963, 2.1089],
        },
        "spin_vo_aw_run2": {
            "256": [2.0040, 1.9858, 1.9963, 1.9898, 1.9971],
            "512": [1.9895, 1.9620, 1.9765, 1.9589, 1.9682],
            "1024": [2.1585, 2.1497, 2.1611, 2.1467, 2.1558],
            "2048": [2.1635, 2.1353, 2.1608, 2.1288, 2.1391],
            "yarn8x": [2.0955, 2.0981, 2.1517, 2.0917, 2.0959],
        },
    }

    r9_3_3m = {
        "signed_u1_3m_run1": {
            "256": [2.1931, 2.1977, 2.2072, 2.1826, 2.2071],
            "512": [2.1729, 2.1804, 2.2061, 2.1891, 2.1908],
            "1024": [2.3463, 2.3191, 2.3755, 2.3373, 2.3377],
            "2048": [2.3072, 2.2949, 2.3561, 2.3175, 2.2975],
            "yarn8x": [2.2711, 2.3180, 2.3031, 2.2574, 2.2756],
        },
        "spin_vo_3m_run1": {
            "256": [2.1636, 2.1855, 2.1864, 2.1748, 2.1923],
            "512": [2.1457, 2.1600, 2.1753, 2.1671, 2.1903],
            "1024": [2.3132, 2.3134, 2.3506, 2.3138, 2.3357],
            "2048": [2.2515, 2.2738, 2.2958, 2.2539, 2.2919],
            "yarn8x": [2.2569, 2.2648, 2.2992, 2.2449, 2.2692],
        },
    }

    # =========================================================================
    # Compute 2-Run Seed Averages across 10.82M NorMuon, 10.82M AdamW, and 3.54M AdamW
    # =========================================================================
    nm_spin_vo_2run = {
        "mean_256": round(0.5 * (r8_2_nm["spin_vo_run1"]["mean_256"][0] + mean_sd(r9_2a_nm["spin_vo_run2"]["256"])[0]), 4),
        "mean_512": round(0.5 * (r8_2_nm["spin_vo_run1"]["mean_512"][0] + mean_sd(r9_2a_nm["spin_vo_run2"]["512"])[0]), 4),
        "mean_1024": round(0.5 * (r8_2_nm["spin_vo_run1"]["mean_1024"][0] + mean_sd(r9_2a_nm["spin_vo_run2"]["1024"])[0]), 4),
        "2048": two_run_stats(r8_2_nm["spin_vo_run1"]["2048"], r9_2a_nm["spin_vo_run2"]["2048"]),
        "yarn8x": two_run_stats(r8_2_nm["spin_vo_run1"]["yarn8x"], r9_2a_nm["spin_vo_run2"]["yarn8x"]),
    }
    nm_signed_u1_2run = {
        "mean_256": round(0.5 * (r8_2_nm["signed_u1_run1"]["mean_256"][0] + mean_sd(r9_2a_nm["signed_u1_run2"]["256"])[0]), 4),
        "mean_512": round(0.5 * (r8_2_nm["signed_u1_run1"]["mean_512"][0] + mean_sd(r9_2a_nm["signed_u1_run2"]["512"])[0]), 4),
        "mean_1024": round(0.5 * (r8_2_nm["signed_u1_run1"]["mean_1024"][0] + mean_sd(r9_2a_nm["signed_u1_run2"]["1024"])[0]), 4),
        "2048": two_run_stats(r8_2_nm["signed_u1_run1"]["2048"], r9_2a_nm["signed_u1_run2"]["2048"]),
        "yarn8x": two_run_stats(r8_2_nm["signed_u1_run1"]["yarn8x"], r9_2a_nm["signed_u1_run2"]["yarn8x"]),
    }
    nm_vo_2run = {
        "mean_256": round(0.5 * (r8_2_nm["vo_rope_run1"]["mean_256"][0] + mean_sd(r11["r11_2a_10m_vo_nm_run2"]["256"])[0]), 4),
        "mean_512": round(0.5 * (r8_2_nm["vo_rope_run1"]["mean_512"][0] + mean_sd(r11["r11_2a_10m_vo_nm_run2"]["512"])[0]), 4),
        "mean_1024": round(0.5 * (r8_2_nm["vo_rope_run1"]["mean_1024"][0] + mean_sd(r11["r11_2a_10m_vo_nm_run2"]["1024"])[0]), 4),
        "2048": two_run_stats(r8_2_nm["vo_rope_run1"]["2048"], r11["r11_2a_10m_vo_nm_run2"]["2048"]),
        "yarn8x": two_run_stats(r8_2_nm["vo_rope_run1"]["yarn8x"], r11["r11_2a_10m_vo_nm_run2"]["yarn8x"]),
        "qkyarn8x": two_run_stats(r8_2_nm["vo_rope_run1"]["qkyarn8x"], r11["r11_2a_10m_vo_nm_run2"]["qkyarn8x"]),
    }
    nm_inffrz20_2run = {
        "mean_256": round(0.5 * (r8_2_nm["vo_inffreeze20_run1"]["mean_256"][0] + mean_sd(r11["r11_2a_10m_vo_inffreeze20_nm_run2"]["256"])[0]), 4),
        "mean_512": round(0.5 * (r8_2_nm["vo_inffreeze20_run1"]["mean_512"][0] + mean_sd(r11["r11_2a_10m_vo_inffreeze20_nm_run2"]["512"])[0]), 4),
        "mean_1024": round(0.5 * (r8_2_nm["vo_inffreeze20_run1"]["mean_1024"][0] + mean_sd(r11["r11_2a_10m_vo_inffreeze20_nm_run2"]["1024"])[0]), 4),
        "2048": two_run_stats(
            r8_2_nm["vo_inffreeze20_run1"]["2048"],
            r11["r11_2a_10m_vo_inffreeze20_nm_run2"]["2048"],
        ),
        "yarn8x": two_run_stats(
            r8_2_nm["vo_inffreeze20_run1"]["yarn8x"],
            r11["r11_2a_10m_vo_inffreeze20_nm_run2"]["yarn8x"],
        ),
        "qkyarn8x": two_run_stats(
            r8_2_nm["vo_inffreeze20_run1"]["qkyarn8x"],
            r11["r11_2a_10m_vo_inffreeze20_nm_run2"]["qkyarn8x"],
        ),
    }
    has_tail = "r11_2b_10m_vo_true_trainfreeze20_nm_run1" in r11
    nm_true_trainfrz20_2run = (
        {
            k: two_run_stats(
                r11["r11_2b_10m_vo_true_trainfreeze20_nm_run1"][k],
                r11["r11_2b_10m_vo_true_trainfreeze20_nm_run2"][k],
            )
            for k in ("256", "512", "1024", "2048", "yarn8x", "qkyarn8x")
        }
        if has_tail
        else None
    )
    aw_spin_vo_2run = {
        "mean_256": round(0.5 * (r8_3_aw_rc["spin_vo_aw_run1"]["mean_256"][0] + mean_sd(r9_2b_aw["spin_vo_aw_run2"]["256"])[0]), 4),
        "r9_512": [round(x, 4) for x in mean_sd(r9_2b_aw["spin_vo_aw_run2"]["512"])],
        "r9_1024": [round(x, 4) for x in mean_sd(r9_2b_aw["spin_vo_aw_run2"]["1024"])],
        "2048": two_run_stats(r8_3_aw_rc["spin_vo_aw_run1"]["2048"], r9_2b_aw["spin_vo_aw_run2"]["2048"]),
        "yarn8x": two_run_stats(r8_3_aw_rc["spin_vo_aw_run1"]["yarn8x"], r9_2b_aw["spin_vo_aw_run2"]["yarn8x"]),
    }
    aw_signed_u1_2run = (
        {
            k: two_run_stats(r9_2b_aw["signed_u1_aw_run1"][k], r11["r11_2c_10m_signed_u1_aw_run2"][k])
            for k in ("256", "512", "1024", "2048", "yarn8x")
        }
        if "r11_2c_10m_signed_u1_aw_run2" in r11
        else None
    )
    aw_3m_signed_u1_2run = (
        {
            k: two_run_stats(r9_3_3m["signed_u1_3m_run1"][k], r11["r11_2d_3m_signed_u1_aw_run2"][k])
            for k in ("256", "512", "1024", "2048", "yarn8x")
        }
        if "r11_2d_3m_signed_u1_aw_run2" in r11
        else None
    )
    aw_3m_spin_vo_2run = (
        {
            k: two_run_stats(r9_3_3m["spin_vo_3m_run1"][k], r11["r11_2d_3m_spin_vo_aw_run2"][k])
            for k in ("256", "512", "1024", "2048", "yarn8x")
        }
        if "r11_2d_3m_spin_vo_aw_run2" in r11
        else None
    )

    # =========================================================================
    # Paired t-tests (df=4) and Holm-Bonferroni correction
    # =========================================================================
    paired_tests = {
        "aw_spinvo_yarn_vs_rope_yarn": paired_t_df4(
            aw_spin_vo_2run["yarn8x"]["seed_avg"], r8_3_aw_rc["std_rope_aw"]["yarn8x"]
        ),
        "nm_spinvo_yarn_vs_vo_qkyarn": paired_t_df4(
            nm_spin_vo_2run["yarn8x"]["seed_avg"], nm_vo_2run["qkyarn8x"]["seed_avg"]
        ),
        "aw_spinvo_2048_vs_vo_2048": paired_t_df4(
            aw_spin_vo_2run["2048"]["seed_avg"], r8_3_aw_rc["vo_rope_aw"]["2048"]
        ),
        "nm_spinvo_yarn_vs_rope_yarn": paired_t_df4(
            nm_spin_vo_2run["yarn8x"]["seed_avg"], r8_2_nm["std_rope"]["yarn8x"]
        ),
        "nm_spinvo_2048_vs_spingauge_2048": paired_t_df4(
            nm_spin_vo_2run["2048"]["seed_avg"], r8_2_nm["spin_gauge"]["2048"]
        ),
        "aw_spinvo_yarn_vs_vo_qkyarn": paired_t_df4(
            aw_spin_vo_2run["yarn8x"]["seed_avg"], r8_3_aw_rc["vo_rope_aw"]["qkyarn8x"]
        ),
        "rcmuon_spinvo_yarn_vs_rope_yarn": paired_t_df4(
            r8_3_aw_rc["spin_vo_rcmuon"]["yarn8x"], r8_3_aw_rc["std_rope_rcmuon"]["yarn8x"]
        ),
        "nm_spinvo_yarn_vs_inffreeze20_qkyarn": paired_t_df4(
            nm_spin_vo_2run["yarn8x"]["seed_avg"], nm_inffrz20_2run["qkyarn8x"]["seed_avg"]
        ),
        "nm_spinvo_yarn_vs_signed_u1_yarn": paired_t_df4(
            nm_spin_vo_2run["yarn8x"]["seed_avg"], nm_signed_u1_2run["yarn8x"]["seed_avg"]
        ),
    }
    if nm_true_trainfrz20_2run is not None:
        paired_tests["nm_spinvo_yarn_vs_true_trainfreeze20_qkyarn"] = paired_t_df4(
            nm_spin_vo_2run["yarn8x"]["seed_avg"], nm_true_trainfrz20_2run["qkyarn8x"]["seed_avg"]
        )

    m_holm = len(paired_tests)
    holm_adj = holm_bonferroni([(k, v["p_raw"]) for k, v in paired_tests.items()])
    for k, ph in holm_adj.items():
        paired_tests[k][f"p_holm_m{m_holm}"] = ph

    # Additional auxiliary Signed-U(1) contrasts across lengths
    signed_u1_contrasts = {
        "nm_2048": paired_t_df4(
            nm_spin_vo_2run["2048"]["seed_avg"], nm_signed_u1_2run["2048"]["seed_avg"]
        ),
        "nm_yarn8x": paired_tests["nm_spinvo_yarn_vs_signed_u1_yarn"],
        "aw_10m_r9_same_batch": {
            k: paired_t_df4(r9_2b_aw["spin_vo_aw_run2"][k], r9_2b_aw["signed_u1_aw_run1"][k])
            for k in ("256", "512", "1024", "2048", "yarn8x")
        },
        "aw_3m_r9": {
            k: paired_t_df4(r9_3_3m["spin_vo_3m_run1"][k], r9_3_3m["signed_u1_3m_run1"][k])
            for k in ("256", "512", "1024", "2048", "yarn8x")
        },
    }
    holm_3m_r9 = holm_bonferroni(
        [(k, signed_u1_contrasts["aw_3m_r9"][k]["p_raw"]) for k in ("256", "512", "1024", "2048", "yarn8x")]
    )
    for k, ph in holm_3m_r9.items():
        signed_u1_contrasts["aw_3m_r9"][k]["p_holm_m5"] = ph
    if aw_signed_u1_2run is not None:
        signed_u1_contrasts["aw_10m_2048_2run"] = paired_t_df4(
            aw_spin_vo_2run["2048"]["seed_avg"], aw_signed_u1_2run["2048"]["seed_avg"]
        )
        signed_u1_contrasts["aw_10m_yarn8x_2run"] = paired_t_df4(
            aw_spin_vo_2run["yarn8x"]["seed_avg"], aw_signed_u1_2run["yarn8x"]["seed_avg"]
        )
    if aw_3m_spin_vo_2run is not None and aw_3m_signed_u1_2run is not None:
        signed_u1_contrasts["aw_3m_2run"] = {
            k: paired_t_df4(aw_3m_spin_vo_2run[k]["seed_avg"], aw_3m_signed_u1_2run[k]["seed_avg"])
            for k in ("256", "512", "1024", "2048", "yarn8x")
        }
        holm_3m = holm_bonferroni(
            [(k, signed_u1_contrasts["aw_3m_2run"][k]["p_raw"]) for k in ("256", "512", "1024", "2048", "yarn8x")]
        )
        for k, ph in holm_3m.items():
            signed_u1_contrasts["aw_3m_2run"][k]["p_holm_m5"] = ph

    # PaTH-2H summary stats
    p2h = r11["r11_1_a5_2l_path2h"]
    p2h_id_m, p2h_id_sd = mean_sd(p2h["id_t64"])
    p2h_id_med, p2h_id_q1, p2h_id_q3 = med_iqr(p2h["id_t64"])
    p2h_d2_med, p2h_d2_q1, p2h_d2_q3 = med_iqr(p2h["deep_2x_t128"])
    p2h_b4_med, p2h_b4_q1, p2h_b4_q3 = med_iqr(p2h["boil_4x_t256"])

    payload = {
        "paper": "Spin-VO-RoPE and Spin-MES-KV: Disentangling Query-Key vs. Value-Output Non-Commutative SO(4) Rotations Around Unmodified Online-Softmax Attention and Evicted KV Banks",
        "hardware": "NVIDIA GeForce RTX 5060 Ti (16 GiB, sm_120, CUDA 13.5, NixOS, rustc 1.99.1)",
        "reproduction_commands": {
            "build_corpus": "nix develop -c python3 scripts/build_dedup_code_corpus.py data/spin_rope_unified",
            "build_binary": "nix develop -c env GALOIS_SKIP_NEXT=1 cargo build --release --features cuda --bin galois",
            "run_gates_and_suites": [
                "nix develop -c ./target/release/galois spin-rope --rev3 gates",
                "nix develop -c ./target/release/galois spin-rope --rev3 rev8",
                "nix develop -c ./target/release/galois spin-rope --rev3 rev9",
                "nix develop -c ./target/release/galois spin-rope --rev3 rev10_a5",
                "nix develop -c ./target/release/galois spin-rope --rev3 rev11",
            ],
            "export_json": "nix develop -c python3 scripts/export_spin_rope_json.py /tmp/spin_rope_r11.json experiments/spin_rope_paper/spin_rope_results.json",
        },
        "numerical_gates_19": {
            "gate_1_step0_rope_identity_max_diff": 5.102e-5,
            "gate_2_causality_leak_and_prefix_diff": [0.0, 7.153e-7],
            "gate_3_1thread_bwd_fd_rel_err": {"dq": 7.224e-5, "dv": 8.672e-5, "domega": 9.779e-4},
            "gate_4_streaming_128step_max_diff": 3.815e-6,
            "gate_5_meskv_gauge_sep": {"rope_cos": 0.0967, "gauge_sep_cos": 1.0, "spin_ab_ba_sep": 0.0810},
            "gate_6a_coupled_dtau0_identity": 0.0,
            "gate_6b_coupled_bwd_fd_rel_err": 6.85e-4,
            "gate_6c_alibi_bwd_fd_rel_err": 3.43e-4,
            "gate_6d_path_1h_bwd_fd_rel_err": 4.34e-4,
            "gate_6e_path_2h_bwd_fd_rel_err": 3.38e-4,
            "gate_7a_warp_fwd_modes_1_2_3_max_diff": [3.10e-6, 2.62e-6, 5.43e-5],
            "gate_7b_warp_bwd_proper_time_vo_fd_rel_err": 9.88e-4,
            "gate_7c_warp_bwd_spin_vo_fd_rel_err": 1.11e-3,
            "gate_7d_warp_bwd_spin_gauge_fd_rel_err": 6.96e-4,
            "gate_8a_vorope_yarn_unitarity_t2048_max_diff": 1.907e-6,
            "gate_8b_true_trainfreeze_vorope_layer_bwd_fd_rel_err": r11["gate_8b_trainfreeze_fd_rel_err"],
            "gate_9_bossink_fd_rel_err": {"spin_vo_2l": 5.392e-5, "spin_gauge_2l": 1.747e-4},
        },
        "experiment_1_group_tracking": {
            "r10_1_a5_2l_spin_rope_qk_only_20seed": {
                "count_ge_95": 0,
                "count_ge_80": 0,
                "id_t64": [6.52, 3.83, 2.56, 4.25, 2.76, 4.17, 2.64, 2.56, 2.71, 1.93, 6.49, 3.54, 4.37, 4.79, 3.66, 4.10, 3.61, 2.71, 3.52, 4.81],
                "deep_2x_t128": [1.86, 1.50, 2.04, 1.73, 1.84, 1.71, 1.77, 1.70, 1.65, 1.89, 1.79, 2.04, 2.21, 1.99, 1.50, 1.07, 1.56, 1.40, 1.37, 1.38],
                "boil_4x_t256": [1.81, 1.14, 1.63, 1.35, 1.88, 1.45, 1.27, 1.35, 2.15, 1.68, 2.99, 2.08, 1.62, 1.81, 1.42, 1.76, 1.26, 1.32, 1.79, 1.18],
                "fisher_p_vs_spinvo_10_20": fisher_two_sided(0, 20, 10, 10),
            },
            "r10_1_a5_2l_path_1h_20seed": {
                "count_ge_95": 0,
                "count_ge_80": 0,
                "id_t64": [2.59, 5.03, 2.88, 3.08, 4.22, 3.98, 2.10, 2.73, 3.39, 3.49, 3.17, 3.49, 3.61, 4.57, 3.47, 4.10, 2.98, 4.61, 2.39, 4.25],
                "deep_2x_t128": [1.77, 1.66, 2.08, 1.65, 1.25, 1.53, 1.86, 1.65, 2.25, 1.66, 1.71, 1.95, 1.55, 1.43, 1.43, 1.59, 1.78, 1.38, 1.76, 1.49],
                "boil_4x_t256": [1.32, 1.58, 1.73, 2.50, 2.61, 1.93, 1.60, 1.99, 1.74, 3.44, 2.35, 2.26, 2.21, 2.64, 2.26, 2.30, 1.65, 3.10, 1.95, 1.72],
                "fisher_p_vs_spinvo_10_20": fisher_two_sided(0, 20, 10, 10),
            },
            "r11_1_a5_2l_path_2h_20seed": {
                **p2h,
                "id_mean_sd": [round(p2h_id_m, 2), round(p2h_id_sd, 2)],
                "id_med_iqr": [round(p2h_id_med, 1), round(p2h_id_q1, 1), round(p2h_id_q3, 1)],
                "deep_2x_med_iqr": [round(p2h_d2_med, 1), round(p2h_d2_q1, 1), round(p2h_d2_q3, 1)],
                "boil_4x_med_iqr": [round(p2h_b4_med, 1), round(p2h_b4_q1, 1), round(p2h_b4_q3, 1)],
            },
            "r5_2_a5_baseline_20seed_sorted_id": {
                "1l_spin_gauge": [7.2, 9.2, 10.0, 10.7, 12.0, 14.1, 14.8, 15.8, 22.4, 49.4, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
                "1l_spin_vo": [2.9, 3.3, 3.4, 4.1, 7.2, 7.7, 10.8, 23.3, 30.2, 32.4, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
                "2l_spin_gauge": [6.3, 13.4, 14.5, 14.7, 24.5, 27.7, 37.9, 47.6, 60.6, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
                "2l_spin_vo": [4.3, 7.4, 9.4, 13.3, 19.9, 21.5, 27.5, 28.6, 32.9, 83.3, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            },
            "r6_2_and_r6_2b_bossink_20seed": {
                "1l_spin_vo_b0": {"count_ge_95": 7, "id_med_iqr": [19.7, 6.7, 100.0], "deep_2x_med_iqr": [3.1, 1.8, 99.8], "boil_4x_med_iqr": [2.7, 1.9, 51.4]},
                "1l_spin_vo_b4": {"count_ge_95": 12, "id_med_iqr": [100.0, 8.1, 100.0], "deep_2x_med_iqr": [95.9, 2.3, 100.0], "boil_4x_med_iqr": [58.3, 3.2, 94.3]},
                "1l_spin_vo_b16": {"count_ge_95": 11, "id_med_iqr": [99.8, 7.2, 100.0], "deep_2x_med_iqr": [51.9, 1.8, 100.0], "boil_4x_med_iqr": [20.2, 3.1, 96.1], "l0_bos_pct": [97.3, 6.6]},
                "2l_spin_vo_b4": {"count_ge_95": 13, "id_med_iqr": [100.0, 10.7, 100.0], "deep_2x_med_iqr": [88.6, 2.2, 100.0], "boil_4x_med_iqr": [34.6, 2.9, 91.4]},
                "2l_spin_vo_b16": {"count_ge_95": 11, "id_med_iqr": [100.0, 34.3, 100.0], "deep_2x_med_iqr": [58.4, 4.3, 93.5], "boil_4x_med_iqr": [33.2, 4.3, 60.4], "l0_bos_pct": [98.1, 5.3]},
                "2l_spin_gauge_b4": {"count_ge_95": 15, "id_med_iqr": [100.0, 86.8, 100.0], "deep_2x_med_iqr": [100.0, 72.9, 100.0], "boil_4x_med_iqr": [91.6, 54.8, 99.9]},
            },
            "r9_1_a5_bifurcation_diagnostics": {
                "same_seed_determinism": {
                    "seed_1": [{"id": 19.56, "boil_4x": 1.63}, {"id": 100.0, "boil_4x": 68.39}],
                    "seed_4": [{"id": 3.03, "boil_4x": 1.45}, {"id": 100.0, "boil_4x": 87.62}],
                },
                "conv_at_ge_95_steps_400_to_2400": {"400": 3, "800": 8, "1200": 10, "1600": 11, "2000": 11, "2400": 11},
                "stalled_grad_ratios_avg16_over_mean1": [0.352, 0.355, 0.430, 0.727, 0.485, 0.254, 0.271, 0.496, 0.269],
                "lr_drop_10x_plus_2400st": [
                    {"seed": 0, "before_id": 6.08, "after_id": 6.23, "after_4x": 1.70},
                    {"seed": 1, "before_id": 16.82, "after_id": 17.36, "after_4x": 1.82},
                    {"seed": 2, "before_id": 8.47, "after_id": 10.50, "after_4x": 1.68},
                    {"seed": 4, "before_id": 6.42, "after_id": 7.42, "after_4x": 1.36},
                ],
            },
        },
        "experiment_2_bytelm_snapshot_b": {
            "seeds": [42, 43, 44, 45, 46],
            "raw_runs": {
                "r8_2_10m_normuon": r8_2_nm,
                "r9_2a_10m_normuon_run2": r9_2a_nm,
                "r8_3_10m_adamw_and_rcmuon": r8_3_aw_rc,
                "r9_2b_10m_adamw_run2": r9_2b_aw,
                "r9_3_3m_adamw_run1": r9_3_3m,
                "r11_2_replications_and_true_trainfreeze": {
                    k: r11[k]
                    for k in (
                        "r11_2a_10m_vo_nm_run2",
                        "r11_2a_10m_vo_inffreeze20_nm_run2",
                        "r11_2b_10m_vo_true_trainfreeze20_nm_run1",
                        "r11_2b_10m_vo_true_trainfreeze20_nm_run2",
                        "r11_2c_10m_signed_u1_aw_run2",
                        "r11_2d_3m_signed_u1_aw_run2",
                        "r11_2d_3m_spin_vo_aw_run2",
                    )
                    if k in r11
                },
            },
            "two_run_seed_averages": {
                k: v
                for k, v in (
                    ("10m_nm_spin_vo", nm_spin_vo_2run),
                    ("10m_nm_signed_u1", nm_signed_u1_2run),
                    ("10m_nm_vo_rope", nm_vo_2run),
                    ("10m_nm_vo_inffreeze20", nm_inffrz20_2run),
                    ("10m_nm_vo_true_trainfreeze20", nm_true_trainfrz20_2run),
                    ("10m_aw_spin_vo", aw_spin_vo_2run),
                    ("10m_aw_signed_u1", aw_signed_u1_2run),
                    ("3m_aw_signed_u1", aw_3m_signed_u1_2run),
                    ("3m_aw_spin_vo", aw_3m_spin_vo_2run),
                )
                if v is not None
            },
            f"primary_holm_family_m{m_holm}": paired_tests,
            "signed_u1_contrasts": signed_u1_contrasts,
        },
        "experiment_3_spin_mes_kv_9variants": [
            {"variant": "1. Standard RoPE (0B, match K_rope)", "overhead": "+0%", "merge_pct": 40.9, "v_norm": 1.000, "e0_ret_pct": 0.0, "surv_pair_pct": 50.0, "evict_2way_pct": 50.0, "evict_6way_pct": 16.7},
            {"variant": "2. Pure-NoPE + MES-KV (0B, match K_sem)", "overhead": "+0%", "merge_pct": 100.0, "v_norm": 1.000, "e0_ret_pct": 100.0, "surv_pair_pct": 50.0, "evict_2way_pct": 50.0, "evict_6way_pct": 16.7},
            {"variant": "3a. Proper-Time U(1) (0B, match K_u1)", "overhead": "+0%", "merge_pct": 85.3, "v_norm": 1.000, "e0_ret_pct": 0.0, "surv_pair_pct": 50.0, "evict_2way_pct": 50.0, "evict_6way_pct": 16.7},
            {"variant": "3b. Shared-Frame + Proper-Time U(1) (+1/H, w=0, score)", "overhead": "+1/H", "merge_pct": 100.0, "v_norm": 1.000, "e0_ret_pct": 100.0, "surv_pair_pct": 100.0, "evict_2way_pct": 50.0, "evict_6way_pct": 16.7},
            {"variant": "3b'. Shared-Frame + Proper-Time VO (+1/H, w=0, value O_T)", "overhead": "+1/H", "merge_pct": 100.0, "v_norm": 1.000, "e0_ret_pct": 100.0, "surv_pair_pct": 100.0, "evict_2way_pct": 50.0, "evict_6way_pct": 16.7},
            {"variant": "4a. Spin-MES-KV (0B Pure Origin, match K_spin)", "overhead": "+0%", "merge_pct": 85.3, "v_norm": 1.000, "e0_ret_pct": 0.0, "surv_pair_pct": 50.0, "evict_2way_pct": 50.0, "evict_6way_pct": 16.7},
            {"variant": "4a'. Spin-MES-KV (+1/H K_sem match, merge rotated V_spin)", "overhead": "+1/H", "merge_pct": 100.0, "v_norm": 0.964, "e0_ret_pct": 100.0, "surv_pair_pct": 100.0, "evict_2way_pct": 100.0, "evict_6way_pct": 100.0},
            {"variant": "4b. Spin-MES-KV (+2/H Dual-Rotor q_m, p_m, score readout)", "overhead": "+2/H", "merge_pct": 100.0, "v_norm": 1.000, "e0_ret_pct": 100.0, "surv_pair_pct": 100.0, "evict_2way_pct": 100.0, "evict_6way_pct": 100.0},
            {"variant": "4c. Shared-Frame Spin-VO (+1/H p_m + scalar t_m, value O_T)", "overhead": "+1/H", "merge_pct": 100.0, "v_norm": 1.000, "e0_ret_pct": 100.0, "surv_pair_pct": 100.0, "evict_2way_pct": 100.0, "evict_6way_pct": 100.0},
        ],
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[EXPORTED] {out_path} ({os.path.getsize(out_path):,} bytes)")
    print(f"  PaTH-2H (N=20): >=95%={p2h['count_ge_95']}/20 (>=80%={p2h['count_ge_80']}/20) | ID mean={p2h_id_m:.2f}+-{p2h_id_sd:.2f}% med={p2h_id_med:.1f}% [{p2h_id_q1:.1f}-{p2h_id_q3:.1f}%] | 2x med={p2h_d2_med:.1f}% [{p2h_d2_q1:.1f}-{p2h_d2_q3:.1f}%] | 4x med={p2h_b4_med:.1f}% [{p2h_b4_q1:.1f}-{p2h_b4_q3:.1f}%] | Fisher vs PaTH-1H p={p2h['fisher_p_vs_path1h_0_20']:.3e}, vs Spin-VO p={p2h['fisher_p_vs_spinvo_10_20']:.3e}")
    print("\n--- 2-Run Seed-Averaged Summary ---")
    for name, d in payload["experiment_2_bytelm_snapshot_b"]["two_run_seed_averages"].items():
        parts = []
        for ck, cv in d.items():
            if isinstance(cv, dict):
                parts.append(f"{ck}={cv['mean']:.4f}+-{cv['sd_across_seeds']:.4f}(sig_run={cv['sigma_run']:.4f})")
            else:
                parts.append(f"{ck}={cv}")
        print(f"  {name:30s}: " + " | ".join(parts))
    print(f"\n--- Holm-Bonferroni Family (m={m_holm}) ---")
    for k, v in sorted(paired_tests.items(), key=lambda x: x[1]["p_raw"]):
        print(
            f"  {k:44s}: d={v['mean_d']:+.4f}+-{v['sd_d']:.4f} t={v['t_df4']:+.3f} CI={v['ci95']} p_raw={v['p_raw']:.6f} p_H={v[f'p_holm_m{m_holm}']:.6f}"
        )
    print("\n--- Signed-U(1) Contrasts ---")
    for k in ("nm_2048", "nm_yarn8x", "aw_10m_2048_2run", "aw_10m_yarn8x_2run"):
        if k in signed_u1_contrasts:
            v = signed_u1_contrasts[k]
            print(f"  {k:24s}: d={v['mean_d']:+.4f}+-{v['sd_d']:.4f} t={v['t_df4']:+.3f} CI={v['ci95']} p_raw={v['p_raw']:.6f}")
    if "aw_3m_2run" in signed_u1_contrasts:
        for k, v in signed_u1_contrasts["aw_3m_2run"].items():
            print(f"  aw_3m_{k:18s}: d={v['mean_d']:+.4f}+-{v['sd_d']:.4f} t={v['t_df4']:+.3f} CI={v['ci95']} p_raw={v['p_raw']:.6f} p_H5={v['p_holm_m5']:.6f}")


if __name__ == "__main__":
    main()
