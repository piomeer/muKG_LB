#!/usr/bin/env python3
"""Generate publication-grade Chapter 3 figures (JA and EN, 300 DPI) for the Master's thesis."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager as fm
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "overleaf" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

JP_FONT_PATH = Path("/mnt/c/Windows/Fonts/YuGothM.ttc")
if not JP_FONT_PATH.exists():
    JP_FONT_PATH = Path("/mnt/c/Windows/Fonts/meiryo.ttc")
JP_BOLD_PATH = Path("/mnt/c/Windows/Fonts/YuGothB.ttc")
JP_PROP = fm.FontProperties(fname=str(JP_FONT_PATH)) if JP_FONT_PATH.exists() else None


def fp(lang, size=10, weight="normal"):
    if lang == "ja" and JP_PROP is not None:
        if weight == "bold" and JP_BOLD_PATH.exists():
            return fm.FontProperties(fname=str(JP_BOLD_PATH), size=size)
        return fm.FontProperties(fname=str(JP_FONT_PATH), size=size)
    return fm.FontProperties(family="DejaVu Sans", size=size, weight=weight)


def make_fig3_1(lang: str):
    """Fig 3.1: Preliminary experiment test MRR by direction & paired geometric mean ratios."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.4), dpi=300,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.42}
    )

    if lang == "ja":
        groups = ["従来手法（CPU）", "混在規則（CPU）", "混在規則（GPU）"]
        categories = ["全体", "頭側予測", "尾側予測"]
        ax1_title = "(a) テストデータに対する MRR（3 シード平均）"
        ax1_ylabel = "テスト MRR"
        ax2_title = "(b) ペア幾何平均比と両側 95% 信頼区間"
        ax2_xlabel = "テスト MRR 比"
        comp_labels = [
            "混在規則（GPU）\n／従来手法（CPU）",
            "混在規則（CPU）\n／従来手法（CPU）",
            "混在規則（GPU）\n／混在規則（CPU）",
        ]
        ref_095 = "参照水準 0.95"
    else:
        groups = ["Conventional (CPU)", "Mixed-Rule (CPU)", "Mixed-Rule (GPU)"]
        categories = ["Overall", "Head", "Tail"]
        ax1_title = "(a) Test MRR by Query Side (3-Seed Mean)"
        ax1_ylabel = "Test MRR"
        ax2_title = "(b) Paired Geometric Mean Ratios (95% CI)"
        ax2_xlabel = "Test MRR Ratio"
        comp_labels = [
            "Mixed-Rule (GPU)\n/ Conventional (CPU)",
            "Mixed-Rule (CPU)\n/ Conventional (CPU)",
            "Mixed-Rule (GPU)\n/ Mixed-Rule (CPU)",
        ]
        ref_095 = "0.95 reference"

    vals = np.array([
        [0.319112, 0.226376, 0.411848],
        [0.293446, 0.214451, 0.372442],
        [0.294422, 0.215505, 0.373339],
    ])
    colors = ["#475569", "#D97706", "#0D9488"]

    x = np.arange(len(categories))
    w = 0.25
    for i, (grp, col) in enumerate(zip(groups, colors)):
        bars = ax1.bar(x + (i - 1) * w, vals[i], width=w, label=grp, color=col, edgecolor="#1E293B", linewidth=0.5, zorder=3)
        for b in bars:
            h = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2, h + 0.006, f"{h:.3f}",
                ha="center", va="bottom", fontproperties=fp(lang, 7.6), color="#1E293B"
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontproperties=fp(lang, 9.5))
    ax1.set_ylabel(ax1_ylabel, fontproperties=fp(lang, 9.5))
    ax1.set_ylim(0, 0.475)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="y", labelsize=8.5)
    ax1.legend(prop=fp(lang, 8.2), frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left")
    ax1.set_title(ax1_title, fontproperties=fp(lang, 10, "bold"), pad=10, color="#0F172A")

    # Right panel: forest plot
    ratios = [0.922624, 0.919569, 1.003322]
    ci_lo = [0.909673, 0.904741, 0.994345]
    ci_hi = [0.935760, 0.934641, 1.012381]
    pt_colors = ["#0D9488", "#D97706", "#2563EB"]
    y_pos = np.array([2, 1, 0])

    ax2.axvline(1.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax2.axvline(0.95, color="#DC2626", linestyle=":", linewidth=1.2, zorder=1)
    ax2.text(0.9515, 2.42, ref_095, fontproperties=fp(lang, 7.8), color="#DC2626", va="center")

    for yp, r, lo, hi, col in zip(y_pos, ratios, ci_lo, ci_hi, pt_colors):
        ax2.errorbar(
            r, yp, xerr=[[r - lo], [hi - r]],
            fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4.5, markersize=6.5, zorder=4
        )
        ax2.text(
            r, yp + 0.19, f"{r:.4f} [{lo:.4f}, {hi:.4f}]",
            ha="center", va="bottom", fontproperties=fp(lang, 8.0), color="#0F172A"
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(comp_labels, fontproperties=fp(lang, 8.5))
    ax2.set_xlabel(ax2_xlabel, fontproperties=fp(lang, 9.5))
    ax2.set_xlim(0.888, 1.045)
    ax2.set_ylim(-0.55, 2.60)
    ax2.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="x", labelsize=8.5)
    ax2.set_title(ax2_title, fontproperties=fp(lang, 10, "bold"), pad=10, color="#0F172A")

    fig.savefig(OUT_DIR / f"fig3_1_preliminary_mrr_{lang}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_2(lang: str):
    """Fig 3.2: 2x2 factorial ablation validation MRR & main/interaction effects."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.5), dpi=300,
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.44}
    )

    if lang == "ja":
        groups = [
            "混在・重複許容",
            "混在・重複排除",
            "単方向・重複許容（提案）",
            "単方向・重複排除（比較）",
        ]
        categories = ["全体", "頭側予測", "尾側予測"]
        ax1_title = "(a) 2×2 要因分析における最良検証 MRR（3 シード平均）"
        ax1_ylabel = "最良検証 MRR"
        ax2_title = "(b) 対数比尺度での主効果・交互作用（95% 信頼区間）"
        ax2_xlabel = "効果比（幾何平均比）"
        eff_labels = [
            "置換方針の主効果\n（単方向／混在）",
            "重複排除の主効果\n（排除／許容）",
            "両要因の交互作用",
        ]
    else:
        groups = [
            "Mixed-Dup",
            "Mixed-Uniq",
            "Single-Dup (Proposed)",
            "Single-Uniq (Deduplicated)",
        ]
        categories = ["Overall", "Head", "Tail"]
        ax1_title = "(a) Best Validation MRR in 2x2 Ablation (3-Seed Mean)"
        ax1_ylabel = "Best Validation MRR"
        ax2_title = "(b) Log-Ratio Main Effects and Interaction (95% CI)"
        ax2_xlabel = "Effect Ratio (Geometric Mean)"
        eff_labels = [
            "Replacement Policy\n(Single / Mixed)",
            "Deduplication\n(Unique / Dup-Allowed)",
            "Interaction",
        ]

    vals = np.array([
        [0.265991, 0.178872, 0.353111],
        [0.266499, 0.179058, 0.353939],
        [0.290606, 0.191874, 0.389339],
        [0.290712, 0.191938, 0.389485],
    ])
    colors = ["#94A3B8", "#64748B", "#2563EB", "#0D9488"]

    x = np.arange(len(categories))
    w = 0.19
    offsets = [-1.5, -0.5, 0.5, 1.5]
    for i, (grp, col, off) in enumerate(zip(groups, colors, offsets)):
        bars = ax1.bar(x + off * w, vals[i], width=w, label=grp, color=col, edgecolor="#1E293B", linewidth=0.45, zorder=3)
        for b in bars:
            h = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.3f}",
                ha="center", va="bottom", fontproperties=fp(lang, 6.4), color="#1E293B"
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontproperties=fp(lang, 9.5))
    ax1.set_ylabel(ax1_ylabel, fontproperties=fp(lang, 9.5))
    ax1.set_ylim(0, 0.465)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="y", labelsize=8.5)
    ax1.legend(prop=fp(lang, 7.9), frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", ncol=1)
    ax1.set_title(ax1_title, fontproperties=fp(lang, 10, "bold"), pad=10, color="#0F172A")

    # Right panel: effects forest plot
    ratios = [1.091699, 1.001132, 0.998458]
    ci_lo = [1.084705, 0.996887, 0.986133]
    ci_hi = [1.098738, 1.005395, 1.010938]
    pt_colors = ["#2563EB", "#0D9488", "#64748B"]
    y_pos = np.array([2, 1, 0])

    ax2.axvline(1.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    for yp, r, lo, hi, col in zip(y_pos, ratios, ci_lo, ci_hi, pt_colors):
        ax2.errorbar(
            r, yp, xerr=[[r - lo], [hi - r]],
            fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4.5, markersize=6.5, zorder=4
        )
        ax2.text(
            r, yp + 0.19, f"{r:.4f} [{lo:.4f}, {hi:.4f}]",
            ha="center", va="bottom", fontproperties=fp(lang, 8.0), color="#0F172A"
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(eff_labels, fontproperties=fp(lang, 8.6))
    ax2.set_xlabel(ax2_xlabel, fontproperties=fp(lang, 9.5))
    ax2.set_xlim(0.962, 1.132)
    ax2.set_ylim(-0.55, 2.55)
    ax2.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="x", labelsize=8.5)
    ax2.set_title(ax2_title, fontproperties=fp(lang, 10, "bold"), pad=10, color="#0F172A")

    fig.savefig(OUT_DIR / f"fig3_2_factorial_ablation_{lang}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_3(lang: str):
    """Fig 3.3: Architecture and masked retry dataflow of the proposed GPU-parallel sampler."""
    fig, ax = plt.subplots(figsize=(11.4, 5.2), dpi=300)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 6.0)
    ax.axis("off")

    if lang == "ja":
        title = "提案手法における GPU 並列負例サンプリングの処理フロー"
        gpu_banner = "GPU デバイスメモリ上のテンソル演算（正例バッチ B 件を一括処理）"
        in_lbl = "正例ミニバッチ\n[B, 3]"
        ktrain_lbl = "GPU 常駐ソート済み\n配列 K_train\n(int64 鍵，約 2.18 MB)"
        s1_t = "1. 単方向マスク決定"
        s1_b = "各正例 i に頭/尾を確率 0.5 で\n1 つ選び [B, K] に拡張\n（全再試行ラウンドで固定）"
        s2_t = "2. 並列候補生成・マスク更新"
        s2_b = "一様乱数 [B, K] を生成し\npending マスクが真の槽のみ\n候補で上書き（torch.where）"
        s3_t = "3. 二分探索による厳密判定"
        s3_b = "int64 鍵 (h|R|+r)|E|+t を計算\nK_train を並列二分探索し\n衝突および原正例一致を検出"
        s4_t = "4. 終了判定（単一スカラー）"
        s4_b = "未確定槽が\n残存？"
        retry_lbl = "あり（round < 64）：マスク更新し再試行"
        done_lbl = "なし（全槽確定）：\n負例テンソル [B, K, 3] 出力"
        err_lbl = "上限 64 回到達時：\n明示的エラー\n（無検証出力なし）"
        ext_lbl = "重複排除版（比較手法）の追加処理：事前容量検証 ＋ 各ラウンドでの 2 段階安定ソートによる重複検出"
    else:
        title = "Processing Flow of the Proposed GPU-Parallel Negative Sampling Method"
        gpu_banner = "GPU Tensor Operations (Bulk Parallel Execution across Batch Size B)"
        in_lbl = "Positive Batch\n[B, 3]"
        ktrain_lbl = "GPU-Resident Sorted\nArray K_train\n(int64, ~2.18 MB)"
        s1_t = "1. Single-Side Selection"
        s1_b = "Pick head or tail (p = 0.5)\nper positive, expand to [B, K]\n(locked across all retries)"
        s2_t = "2. Candidate & Mask Fill"
        s2_b = "Draw uniform IDs [B, K];\noverwrite only pending=True\nslots via torch.where"
        s3_t = "3. Parallel Binary Search"
        s3_b = "Encode int64 keys (h|R|+r)|E|+t;\nbinary-search K_train and\nflag collisions & original triples"
        s4_t = "4. Scalar Exit Check"
        s4_b = "Any pending\nslots left?"
        retry_lbl = "Yes (round < 64): update pending mask & retry"
        done_lbl = "No (all valid):\nOutput [B, K, 3] on GPU"
        err_lbl = "Exhausted (64 rounds):\nRaise explicit error"
        ext_lbl = "Deduplicated Variant Extension: Pre-sampling capacity check + two-stage stable sort per round to flag duplicates"

    ax.text(6.3, 5.72, title, ha="center", va="center", fontproperties=fp(lang, 11.5, "bold"), color="#0F172A")

    # Outer GPU container
    gpu_box = FancyBboxPatch((2.15, 1.05), 10.25, 4.30, boxstyle="round,pad=0.10", facecolor="#F8FAFC", edgecolor="#2563EB", linewidth=1.5)
    ax.add_patch(gpu_box)
    ax.text(7.27, 5.14, gpu_banner, ha="center", va="center", fontproperties=fp(lang, 9.2, "bold"), color="#1D4ED8")

    def draw_box(x, y, w, h, fc, ec, title_txt=None, body_txt="", t_sz=8.3, b_sz=7.5, tc="#0F172A"):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=3)
        ax.add_patch(box)
        if title_txt:
            ax.text(x + w / 2, y + h * 0.77, title_txt, ha="center", va="center", fontproperties=fp(lang, t_sz, "bold"), color=tc, zorder=4)
            ax.text(x + w / 2, y + h * 0.35, body_txt, ha="center", va="center", fontproperties=fp(lang, b_sz), color="#334155", zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, body_txt, ha="center", va="center", fontproperties=fp(lang, b_sz, "bold"), color=tc, zorder=4)

    def arrow(p1, p2, col="#334155", ls="-", rad=0.0):
        arr = FancyArrowPatch(
            p1, p2,
            arrowstyle="-|>,head_length=6,head_width=3.8",
            linewidth=1.5, linestyle=ls, color=col,
            connectionstyle=f"arc3,rad={rad}", zorder=5
        )
        ax.add_patch(arr)

    # Top row: Input -> Step 1 -> Step 2 -> Step 3 <- K_train
    draw_box(0.15, 3.30, 1.75, 1.15, "#EFF6FF", "#2563EB", body_txt=in_lbl, b_sz=8.4)
    draw_box(2.35, 3.18, 2.30, 1.38, "#DBEAFE", "#2563EB", s1_t, s1_b)
    draw_box(5.00, 3.18, 2.40, 1.38, "#DCFCE7", "#16A34A", s2_t, s2_b)
    draw_box(7.75, 3.18, 2.45, 1.38, "#FEF3C7", "#D97706", s3_t, s3_b)
    draw_box(10.50, 3.30, 1.72, 1.15, "#F1F5F9", "#64748B", body_txt=ktrain_lbl, b_sz=7.3)

    # Bottom row: Output <- Step 4 -> Error
    draw_box(4.85, 1.32, 2.45, 1.00, "#E0F2FE", "#0284C7", body_txt=done_lbl, b_sz=8.0)
    draw_box(7.85, 1.30, 2.25, 1.06, "#FCE7F3", "#DB2777", s4_t, s4_b, t_sz=8.0, b_sz=7.6)
    draw_box(10.45, 1.32, 1.77, 1.00, "#FEE2E2", "#DC2626", body_txt=err_lbl, b_sz=7.3, tc="#991B1B")

    # Clean non-crossing arrows
    arrow((1.90, 3.87), (2.35, 3.87), "#2563EB")
    arrow((4.65, 3.87), (5.00, 3.87), "#1D4ED8")
    arrow((7.40, 3.87), (7.75, 3.87), "#15803D")
    arrow((10.50, 3.87), (10.20, 3.87), "#64748B", ls="--")
    arrow((8.97, 3.18), (8.97, 2.36), "#B45309")
    arrow((7.85, 1.82), (7.30, 1.82), "#0284C7")
    arrow((10.10, 1.82), (10.45, 1.82), "#DC2626", ls=":")

    # Retry loop arrow (Step 4 top-left -> Step 2 bottom)
    arrow((8.40, 2.36), (6.20, 3.18), "#DB2777", rad=-0.22)
    ax.text(6.35, 2.75, retry_lbl, ha="center", va="center", fontproperties=fp(lang, 7.5, "bold"),
            color="#BE185D", bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#FBCFE8", alpha=0.96), zorder=6)

    # Bottom optional deduplication bar
    ext_box = FancyBboxPatch((0.15, 0.18), 12.25, 0.60, boxstyle="round,pad=0.06", facecolor="#F8FAFC", edgecolor="#64748B", linestyle="--", linewidth=1.1)
    ax.add_patch(ext_box)
    ax.text(6.27, 0.48, ext_lbl, ha="center", va="center", fontproperties=fp(lang, 8.2), color="#334155")

    fig.savefig(OUT_DIR / f"fig3_3_proposed_gpu_pipeline_{lang}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for lg in ("ja", "en"):
        make_fig3_1(lg)
        make_fig3_2(lg)
        make_fig3_3(lg)
    print("Generated 6 Chapter 3 figures in", OUT_DIR)
