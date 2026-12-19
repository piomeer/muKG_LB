#!/usr/bin/env python3
"""Generate publication-grade Chapter 4 figures (JA and EN, 300 DPI) from frozen JSON data."""
from pathlib import Path
import json
import math
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parents[1] / "overleaf" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RECOMP_PATH = REPO_ROOT / "output/results/confirmation_v1/analysis-01/recomputed_tasks.json"
SUMMARY_PATH = REPO_ROOT / "output/results/confirmation_v1/analysis-01/summary.json"
DL_BENCH_PATH = REPO_ROOT / "output/results/dataloader_bench_v1/summary.json"

JP_FONT_PATH = Path("/mnt/c/Windows/Fonts/YuGothM.ttc")
if not JP_FONT_PATH.exists():
    JP_FONT_PATH = Path("/mnt/c/Windows/Fonts/meiryo.ttc")
JP_BOLD_PATH = Path("/mnt/c/Windows/Fonts/YuGothB.ttc")
JP_PROP = fm.FontProperties(fname=str(JP_FONT_PATH)) if JP_FONT_PATH.exists() else None


def fp(lang: str, size: float = 10, weight: str = "normal"):
    if lang == "ja" and JP_PROP is not None:
        if weight == "bold" and JP_BOLD_PATH.exists():
            return fm.FontProperties(fname=str(JP_BOLD_PATH), size=size)
        return fm.FontProperties(fname=str(JP_FONT_PATH), size=size)
    return fm.FontProperties(family="DejaVu Sans", size=size, weight=weight)


def load_all_data():
    recomp = json.loads(RECOMP_PATH.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    dl_bench = json.loads(DL_BENCH_PATH.read_text(encoding="utf-8"))
    return recomp, summary, dl_bench


def make_fig4_1(lang: str, recomp: list, summary: dict):
    """Fig 4.1: 12-seed Test MRR (Overall / Head / Tail) & paired geometric mean ratios (95% CI)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.6), dpi=300,
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.44}
    )

    e_tasks = [x for x in recomp if x["task"]["kind"] == "E"]
    g_order = ["A", "M00", "M10-GPU", "M11-GPU"]
    colors = ["#475569", "#D97706", "#0D9488", "#2563EB"]

    if lang == "ja":
        g_labels = [
            "従来手法（CPU）",
            "提案手法①（GPU 版）",
            "提案手法②（GPU 版）",
            "提案手法③（GPU 版）",
        ]
        cats = ["全体", "頭側予測", "尾側予測"]
        ax1_title = "(a) テストデータに対する MRR（12 シード平均±SD）"
        ax1_ylabel = "テスト MRR"
        ax2_title = "(b) ペア幾何平均比と両側 95% 信頼区間"
        ax2_xlabel = "テスト MRR 比（12 ペア）"
        comp_defs = [
            ("提案手法②／従来手法", "M10-GPU/A", "#0D9488"),
            ("提案手法③／従来手法", "M11-GPU/A", "#2563EB"),
            ("提案手法③／提案手法②", "M11-GPU/M10-GPU", "#6366F1"),
            ("提案手法②／提案手法①", "M10-GPU/M00", "#0F766E"),
            ("提案手法①／従来手法", "M00/A", "#D97706"),
        ]
    else:
        g_labels = [
            "Conventional (CPU)",
            "Proposed 1 (GPU)",
            "Proposed 2 (GPU)",
            "Proposed 3 (GPU)",
        ]
        cats = ["Overall", "Head", "Tail"]
        ax1_title = "(a) Test MRR by Query Side (12-Seed Mean +/- SD)"
        ax1_ylabel = "Test MRR"
        ax2_title = "(b) Paired Geometric Mean Ratios (95% CI)"
        ax2_xlabel = "Test MRR Ratio (12 Pairs)"
        comp_defs = [
            ("Proposed 2 / Conv.", "M10-GPU/A", "#0D9488"),
            ("Proposed 3 / Conv.", "M11-GPU/A", "#2563EB"),
            ("Proposed 3 / Proposed 2", "M11-GPU/M10-GPU", "#6366F1"),
            ("Proposed 2 / Proposed 1", "M10-GPU/M00", "#0F766E"),
            ("Proposed 1 / Conv.", "M00/A", "#D97706"),
        ]

    cat_keys = ["overall", "head", "tail"]
    means = np.zeros((4, 3))
    stds = np.zeros((4, 3))
    for gi, g in enumerate(g_order):
        gt = [x for x in e_tasks if x["task"]["group"] == g]
        for ci, ck in enumerate(cat_keys):
            vals = [x["metrics"][ck]["mrr"] for x in gt]
            means[gi, ci] = statistics.mean(vals)
            stds[gi, ci] = statistics.stdev(vals)

    x = np.arange(3)
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for gi in range(4):
        bars = ax1.bar(
            x + offsets[gi], means[gi], width=w, yerr=stds[gi],
            capsize=2.2, error_kw={"elinewidth": 0.9, "ecolor": "#1E293B"},
            label=g_labels[gi], color=colors[gi], edgecolor="#1E293B", linewidth=0.5, zorder=3
        )
        for bi, b in enumerate(bars):
            h = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2, h + stds[gi, bi] + 0.005, f"{h:.3f}",
                ha="center", va="bottom", fontproperties=fp(lang, 7.0), color="#1E293B", rotation=90
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontproperties=fp(lang, 9.5))
    ax1.set_ylabel(ax1_ylabel, fontproperties=fp(lang, 9.5))
    ax1.set_ylim(0, 0.545)
    ax1.set_title(ax1_title, fontproperties=fp(lang, 9.8, "bold"), pad=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(prop=fp(lang, 8.0), loc="upper left", frameon=True, framealpha=0.92, ncol=2)

    # Compute M00/A paired CI cleanly from E tasks
    ea = {x["task"]["seed"]: x["metrics"]["overall"]["mrr"] for x in e_tasks if x["task"]["group"] == "A"}
    em0 = {x["task"]["seed"]: x["metrics"]["overall"]["mrr"] for x in e_tasks if x["task"]["group"] == "M00"}
    logs = [math.log(em0[s] / ea[s]) for s in sorted(ea)]
    t95 = 2.200985160082949
    se = statistics.stdev(logs) / math.sqrt(len(logs))
    m00_a = {
        "geometric_mean": math.exp(statistics.mean(logs)),
        "ci95": [math.exp(statistics.mean(logs) - t95 * se), math.exp(statistics.mean(logs) + t95 * se)],
    }

    y = np.arange(len(comp_defs))[::-1]
    ax2.axvline(1.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    for idx, (lbl, key, col) in enumerate(comp_defs):
        row = m00_a if key == "M00/A" else summary["quality"][key]
        gm = row["geometric_mean"]
        lo, hi = row["ci95"]
        yi = y[idx]
        ax2.errorbar(
            gm, yi, xerr=[[gm - lo], [hi - gm]], fmt="o", color=col,
            ecolor=col, elinewidth=2.0, capsize=4, markersize=6.0, zorder=4
        )
        txt_x = hi + 0.006 if gm < 1.04 else lo - 0.006
        ha = "left" if gm < 1.04 else "right"
        ax2.text(
            txt_x, yi, f"{gm:.4f}\n[{lo:.4f}, {hi:.4f}]",
            va="center", ha=ha, fontproperties=fp(lang, 7.6), color="#0F172A"
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels([c[0] for c in comp_defs], fontproperties=fp(lang, 8.6))
    ax2.set_xlim(0.895, 1.115)
    ax2.set_xlabel(ax2_xlabel, fontproperties=fp(lang, 9.5))
    ax2.set_title(ax2_title, fontproperties=fp(lang, 9.8, "bold"), pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.45, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out = OUT_DIR / f"fig4_1_test_mrr_head_tail_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig4_2(lang: str, recomp: list):
    """Fig 4.2: Validation MRR vs Epoch and vs Elapsed Wall-Clock Time (12-seed mean +/- SD)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.4), dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.28}
    )

    q_tasks = [x for x in recomp if x["task"]["kind"] == "Q"]
    specs = [
        ("A", "#475569", "-", "従来手法（CPU）", "Conventional (CPU)"),
        ("M00", "#D97706", "--", "提案手法①（GPU 版）", "Proposed 1 (GPU)"),
        ("M10-GPU", "#0D9488", "-", "提案手法②（GPU 版）", "Proposed 2 (GPU)"),
        ("M11-GPU", "#2563EB", "-.", "提案手法③（GPU 版）", "Proposed 3 (GPU)"),
    ]

    for g, col, ls, lbl_ja, lbl_en in specs:
        lbl = lbl_ja if lang == "ja" else lbl_en
        gt = [x for x in q_tasks if x["task"]["group"] == g]
        epochs = np.array([int(pt["epoch"]) for pt in gt[0]["history"]])
        mrr_mat = np.array([[float(pt["mrr"]) for pt in t["history"]] for t in gt])
        wall_mat = np.array([[float(pt["wall_seconds"]) / 3600.0 for pt in t["history"]] for t in gt])

        mrr_mean = mrr_mat.mean(axis=0)
        mrr_std = mrr_mat.std(axis=0, ddof=1)
        wall_mean = wall_mat.mean(axis=0)

        lw = 1.9 if g in ("M10-GPU", "M00") else 1.5
        ax1.plot(epochs, mrr_mean, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4 if g == "M10-GPU" else 3)
        ax1.fill_between(epochs, mrr_mean - mrr_std, mrr_mean + mrr_std, color=col, alpha=0.12, zorder=2)

        ax2.plot(wall_mean, mrr_mean, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4 if g == "M10-GPU" else 3)
        ax2.fill_between(wall_mean, mrr_mean - mrr_std, mrr_mean + mrr_std, color=col, alpha=0.12, zorder=2)

    if lang == "ja":
        ax1.set_title("(a) 検証 MRR のエポック推移（12 シード平均±SD）", fontproperties=fp(lang, 9.6, "bold"), pad=8)
        ax1.set_xlabel("エポック数", fontproperties=fp(lang, 9.5))
        ax1.set_ylabel("検証 MRR（訓練＋検証フィルタ）", fontproperties=fp(lang, 9.5))
        ax2.set_title("(b) 検証 MRR の経過時間推移（定期検証を含む）", fontproperties=fp(lang, 9.6, "bold"), pad=8)
        ax2.set_xlabel("学習開始からの経過時間 [時間]", fontproperties=fp(lang, 9.5))
        ax2.set_ylabel("検証 MRR", fontproperties=fp(lang, 9.5))
        ann_prop = "提案手法②完了\n1.66 時間（4.86 倍）"
        ann_conv = "従来手法完了\n8.07 時間"
    else:
        ax1.set_title("(a) Validation MRR vs. Epoch (12-Seed Mean +/- SD)", fontproperties=fp(lang, 9.6, "bold"), pad=8)
        ax1.set_xlabel("Epoch", fontproperties=fp(lang, 9.5))
        ax1.set_ylabel("Validation MRR (Train+Valid Filtered)", fontproperties=fp(lang, 9.5))
        ax2.set_title("(b) Validation MRR vs. Wall-Clock Time (Incl. Validation)", fontproperties=fp(lang, 9.6, "bold"), pad=8)
        ax2.set_xlabel("Elapsed Wall-Clock Time [hours]", fontproperties=fp(lang, 9.5))
        ax2.set_ylabel("Validation MRR", fontproperties=fp(lang, 9.5))
        ann_prop = "Proposed 2 Done\n1.66 h (4.86x)"
        ann_conv = "Conventional Done\n8.07 h"

    for ax in (ax1, ax2):
        ax.set_ylim(0.245, 0.300)
        ax.grid(True, linestyle="--", alpha=0.4, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.set_xlim(0, 1020)
    ax2.set_xlim(0, 8.4)
    ax1.legend(prop=fp(lang, 8.2), loc="lower right", frameon=True, framealpha=0.92)
    ax2.legend(prop=fp(lang, 8.2), loc="lower right", frameon=True, framealpha=0.92)

    ax2.annotate(
        ann_prop, xy=(1.66, 0.287), xytext=(2.55, 0.278),
        arrowprops={"arrowstyle": "->", "color": "#0D9488", "lw": 1.1},
        fontproperties=fp(lang, 8.2, "bold"), color="#0F766E"
    )
    ax2.annotate(
        ann_conv, xy=(8.07, 0.287), xytext=(5.95, 0.273),
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.1},
        fontproperties=fp(lang, 8.2), color="#334155"
    )

    plt.tight_layout()
    out = OUT_DIR / f"fig4_2_val_learning_curves_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig4_3(lang: str, recomp: list):
    """Fig 4.3: Stage-level full-batch step time breakdown (6-seed mean, all 6 + GPU zoom)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.5), dpi=300,
        gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.30}
    )

    t_tasks = [x for x in recomp if x["task"]["kind"] == "T"]
    g_all = ["A", "M11-CPU", "M10-CPU", "M11-GPU", "M00", "M10-GPU"]
    g_gpu = ["M11-GPU", "M00", "M10-GPU"]

    # Extract 6-seed mean per stage (full batch, values in seconds -> ms)
    stage_data = {}
    for g in g_all:
        gt = [x for x in t_tasks if x["task"]["group"] == g]
        def avg(key):
            return statistics.mean([x["stages"]["full"][key] * 1000.0 for x in gt])
        stage_data[g] = {
            "neg": avg("sampling_ns"),
            "h2d": avg("negative_transfer_ns") + avg("positive_transfer_ns"),
            "fwd": avg("forward_loss_ns"),
            "bwd": avg("backward_ns"),
            "opt": avg("optimizer_ns") + avg("zero_grad_ns"),
            "tot": avg("total_step_ns"),
        }

    if lang == "ja":
        lbl_map = {
            "A": "従来手法\n（CPU）",
            "M11-CPU": "提案手法③\n（CPU 版）",
            "M10-CPU": "提案手法②\n（CPU 版）",
            "M11-GPU": "提案手法③\n（GPU 版）",
            "M00": "提案手法①\n（GPU 版）",
            "M10-GPU": "提案手法②\n（GPU 版）",
        }
        st_labels = [
            ("neg", "負例生成", "#DC2626"),
            ("h2d", "H2D 転送", "#F59E0B"),
            ("fwd", "順伝播・損失", "#2563EB"),
            ("bwd", "逆伝播", "#0D9488"),
            ("opt", "パラメータ更新", "#64748B"),
        ]
        ax1_title = "(a) 全 6 系統のフルバッチ 1 ステップ内訳（6 シード平均）"
        ax2_title = "(b) GPU 手法 3 系統の拡大比較"
        ylabel = "フルバッチ 1 ステップ実行時間 [ms]"
    else:
        lbl_map = {
            "A": "Conv.\n(CPU)",
            "M11-CPU": "Proposed 3\n(CPU)",
            "M10-CPU": "Proposed 2\n(CPU)",
            "M11-GPU": "Proposed 3\n(GPU)",
            "M00": "Proposed 1\n(GPU)",
            "M10-GPU": "Proposed 2\n(GPU)",
        }
        st_labels = [
            ("neg", "Negative Sampling", "#DC2626"),
            ("h2d", "H2D Transfer", "#F59E0B"),
            ("fwd", "Forward & Loss", "#2563EB"),
            ("bwd", "Backward Pass", "#0D9488"),
            ("opt", "Optimizer & Zero-Grad", "#64748B"),
        ]
        ax1_title = "(a) Full-Batch Step Breakdown Across All 6 Methods"
        ax2_title = "(b) Zoomed Comparison of the 3 GPU Methods"
        ylabel = "Full-Batch Step Time [ms]"

    def draw_stacked(ax, groups, ylim, show_neg_label=False):
        x = np.arange(len(groups))
        bottom = np.zeros(len(groups))
        for skey, slbl, scol in st_labels:
            vals = np.array([stage_data[g][skey] for g in groups])
            ax.bar(x, vals, width=0.56, bottom=bottom, label=slbl, color=scol, edgecolor="#1E293B", linewidth=0.45, zorder=3)
            if show_neg_label and skey == "neg":
                for xi, v in enumerate(vals):
                    ax.text(xi, v / 2.0, f"{v:.2f}", ha="center", va="center",
                            fontproperties=fp(lang, 8.0, "bold"), color="white", zorder=5)
            bottom += vals
        for xi, g in enumerate(groups):
            tot = stage_data[g]["tot"]
            ax.text(xi, tot + ylim * 0.018, f"{tot:.1f}", ha="center", va="bottom",
                    fontproperties=fp(lang, 8.2, "bold"), color="#0F172A")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl_map[g] for g in groups], fontproperties=fp(lang, 8.3))
        ax.set_ylim(0, ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    draw_stacked(ax1, g_all, 520, show_neg_label=False)
    draw_stacked(ax2, g_gpu, 82, show_neg_label=True)

    ax1.set_title(ax1_title, fontproperties=fp(lang, 9.5, "bold"), pad=8)
    ax1.set_ylabel(ylabel, fontproperties=fp(lang, 9.5))
    ax2.set_title(ax2_title, fontproperties=fp(lang, 9.5, "bold"), pad=8)
    ax2.set_ylabel(ylabel, fontproperties=fp(lang, 9.5))
    ax1.legend(prop=fp(lang, 8.0), loc="upper right", frameon=True, framealpha=0.92)

    plt.tight_layout()
    out = OUT_DIR / f"fig4_3_stage_breakdown_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig4_4(lang: str, dl_bench: dict):
    """Fig 4.4: Multi-process DataLoader scaling vs Proposed GPU & GPU compute floor (Amdahl)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.4), dpi=300,
        gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.28}
    )

    clean = dl_bench["dataloader_clean_set"]
    raw = dl_bench["dataloader_raw_collate"]
    prop_mean = dl_bench["proposed_gpu"]["epoch_total_mean_s"]
    gpu_floor = statistics.mean([r["host_submit_step_mean_s"] for r in clean if r["num_workers"] > 0])

    cw = [r["num_workers"] for r in clean]
    ct = [r["epoch_total_mean_s"] for r in clean]
    rw = [r["num_workers"] for r in raw]
    rt = [r["epoch_total_mean_s"] for r in raw]

    if lang == "ja":
        l_clean = "DataLoader（事前構築集合版）"
        l_raw = "DataLoader（元の μKG 構成）"
        l_prop = f"提案手法② GPU 版（ワーカー 0：{prop_mean:.2f} 秒）"
        l_floor = f"GPU モデル計算下限（約 {gpu_floor:.2f} 秒）"
        ax1_title = "(a) ワーカー数に対する 1 エポック時間の推移"
        ax1_xlabel = "DataLoader ワーカー数（Core i9-10900K，10 物理コア）"
        ax1_ylabel = "1 エポック実行時間 [秒]"
        ax2_title = "(b) 計算下限と露出サンプリング待機の内訳"
        ax2_ylabel = "1 エポック実行時間 [秒]"
        bar_labels = ["同期\n(w=0)", "事前構築\n(w=4)", "事前構築\n(w=8)", "事前構築\n(w=10)", "元構成\n(w=10)", "提案② GPU\n(w=0)"]
        lbl_gpu_step = "GPU モデル計算（順伝播・逆伝播・更新）"
        lbl_wait = "露出データ待機／サンプリング残余"
        ann_sat = "10 コア飽和\n（提案②比 1.39〜1.52 倍遅い）"
    else:
        l_clean = "DataLoader (Pre-built Set)"
        l_raw = r"DataLoader (Upstream $\mu$KG)"
        l_prop = f"Proposed 2 GPU (w=0: {prop_mean:.2f} s)"
        l_floor = f"GPU Compute Floor (~{gpu_floor:.2f} s)"
        ax1_title = "(a) Epoch Time Scaling Across DataLoader Workers"
        ax1_xlabel = "DataLoader Workers (Core i9-10900K, 10 Physical Cores)"
        ax1_ylabel = "Epoch Runtime [s]"
        ax2_title = "(b) GPU Compute Floor vs. Exposed Sampling Overhead"
        ax2_ylabel = "Epoch Runtime [s]"
        bar_labels = ["Sync\n(w=0)", "Pre-built\n(w=4)", "Pre-built\n(w=8)", "Pre-built\n(w=10)", "Upstream\n(w=10)", "Proposed 2\nGPU (w=0)"]
        lbl_gpu_step = "GPU Model Compute (Fwd + Bwd + Adam)"
        lbl_wait = "Exposed Data-Wait / Sampling Overhead"
        ann_sat = "10-Core Saturation\n(1.39x-1.52x slower)"

    ax1.plot(cw, ct, "o-", color="#2563EB", linewidth=2.0, markersize=6, label=l_clean, zorder=4)
    ax1.plot(rw, rt, "s--", color="#D97706", linewidth=1.8, markersize=6, label=l_raw, zorder=4)
    ax1.axhline(prop_mean, color="#0D9488", linestyle="-", linewidth=2.0, label=l_prop, zorder=3)
    ax1.axhline(gpu_floor, color="#64748B", linestyle=":", linewidth=1.6, label=l_floor, zorder=2)

    # Non-overlapping labels for blue (clean_set) and orange (raw_collate)
    blue_offsets = {
        0: (0.45, 24.3, "left"),
        2: (1.55, 11.4, "right"),
        4: (3.55, 5.2, "right"),
        8: (7.75, 5.3, "right"),
        10: (9.95, 5.35, "center"),
    }
    for wv, tv in zip(cw, ct):
        tx, ty, ha = blue_offsets[wv]
        ax1.text(tx, ty, f"{tv:.2f}", ha=ha, va="center", fontproperties=fp(lang, 7.8), color="#1E3A8A")

    ax1.text(0.42, 27.9, f"{rt[0]:.2f}", ha="left", va="center", fontproperties=fp(lang, 7.8), color="#92400E")
    ax1.text(4.35, 8.65, f"{rt[1]:.2f}", ha="left", va="center", fontproperties=fp(lang, 7.8), color="#92400E")
    ax1.text(9.95, 7.15, f"{rt[2]:.2f}", ha="center", va="center", fontproperties=fp(lang, 7.8), color="#92400E")

    ax1.annotate(
        ann_sat, xy=(8.6, 4.45), xytext=(4.8, 13.8),
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.15},
        fontproperties=fp(lang, 8.0, "bold"), color="#B91C1C"
    )
    ax1.set_xticks([0, 2, 4, 6, 8, 10])
    ax1.set_xlim(-0.6, 10.9)
    ax1.set_ylim(0, 30.8)
    ax1.set_xlabel(ax1_xlabel, fontproperties=fp(lang, 9.2))
    ax1.set_ylabel(ax1_ylabel, fontproperties=fp(lang, 9.5))
    ax1.set_title(ax1_title, fontproperties=fp(lang, 9.5, "bold"), pad=8)
    ax1.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(prop=fp(lang, 7.7), loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Zoomed stacked comparison on key configurations (excluding w=0? No, cap or show w=4,8,10,raw10,prop? Wait: w=0 is 25.9s so it would crush 2.99s!)
    # Better: show w=2, w=4, w=8, w=10 (clean), w=10 (upstream), Proposed GPU (w=0) on 0..14s scale!
    if lang == "ja":
        bar_labels = ["事前構築\n(w=2)", "事前構築\n(w=4)", "事前構築\n(w=8)", "事前構築\n(w=10)", "元構成\n(w=10)", "提案② GPU\n(w=0)"]
    else:
        bar_labels = ["Pre-built\n(w=2)", "Pre-built\n(w=4)", "Pre-built\n(w=8)", "Pre-built\n(w=10)", "Upstream\n(w=10)", "Proposed 2\nGPU (w=0)"]

    c_map = {r["num_workers"]: r for r in clean}
    r_map = {r["num_workers"]: r for r in raw}
    rows = [
        (c_map[2]["host_submit_step_mean_s"], c_map[2]["epoch_total_mean_s"] - c_map[2]["host_submit_step_mean_s"]),
        (c_map[4]["host_submit_step_mean_s"], c_map[4]["epoch_total_mean_s"] - c_map[4]["host_submit_step_mean_s"]),
        (c_map[8]["host_submit_step_mean_s"], c_map[8]["epoch_total_mean_s"] - c_map[8]["host_submit_step_mean_s"]),
        (c_map[10]["host_submit_step_mean_s"], c_map[10]["epoch_total_mean_s"] - c_map[10]["host_submit_step_mean_s"]),
        (r_map[10]["host_submit_step_mean_s"], r_map[10]["epoch_total_mean_s"] - r_map[10]["host_submit_step_mean_s"]),
        (gpu_floor, prop_mean - gpu_floor),
    ]
    xb = np.arange(len(rows))
    comp_vals = np.array([v[0] for v in rows])
    wait_vals = np.array([v[1] for v in rows])
    ax2.bar(xb, comp_vals, width=0.56, label=lbl_gpu_step, color="#3B82F6", edgecolor="#1E293B", linewidth=0.5, zorder=3)
    ax2.bar(xb, wait_vals, width=0.56, bottom=comp_vals, label=lbl_wait, color="#F97316", edgecolor="#1E293B", linewidth=0.5, zorder=3)

    for xi, (cv, wv) in enumerate(rows):
        tot = cv + wv
        ax2.text(xi, tot + 0.28, f"{tot:.2f} s\n({wv:.2f})", ha="center", va="bottom",
                 fontproperties=fp(lang, 7.6, "bold" if xi == 5 else "normal"), color="#0F172A")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(bar_labels, fontproperties=fp(lang, 8.1))
    ax2.set_ylim(0, 14.2)
    ax2.set_ylabel(ax2_ylabel, fontproperties=fp(lang, 9.5))
    ax2.set_title(ax2_title, fontproperties=fp(lang, 9.5, "bold"), pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(prop=fp(lang, 7.7), loc="upper right", frameon=True, framealpha=0.92)

    plt.tight_layout()
    out = OUT_DIR / f"fig4_4_dataloader_strong_baseline_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def main():
    recomp, summary, dl_bench = load_all_data()
    for lang in ("ja", "en"):
        make_fig4_1(lang, recomp, summary)
        make_fig4_2(lang, recomp)
        make_fig4_3(lang, recomp)
        make_fig4_4(lang, dl_bench)


if __name__ == "__main__":
    main()
