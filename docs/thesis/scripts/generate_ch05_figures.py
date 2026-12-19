#!/usr/bin/env python3
"""Generate publication-grade Chapter 5 figure (JA and EN, 300 DPI) from frozen mechanism-v1 audit data."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "overleaf" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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


def make_fig5_1(lang: str):
    """Fig 5.1: (a) Head-negative softmax weight share across 3 anchors; (b) Trained-anchor slot ESS across 4 policies."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.5), dpi=300,
        gridspec_kw={"width_ratios": [1.08, 1.05], "wspace": 0.30}
    )

    if lang == "ja":
        anchors3 = ["初期パラメータ\n（未学習）", "従来手法\n学習済み最良", "提案手法①\n学習済み最良"]
        anchors2 = ["従来手法\n学習済み最良", "提案手法①\n学習済み最良"]
        lbl_m00 = "提案手法①（混在・重複許容）"
        lbl_m01 = "混在・重複排除"
        lbl_m10 = "提案手法②（単方向・重複許容）"
        lbl_m11 = "提案手法③（単方向・重複排除）"
        lbl_ref50 = "均等配分（50%）"
        ax1_title = "(a) 頭側負例が占める自己敵対的 softmax 重み割合"
        ax1_ylabel = "頭側負例の重み占有率 [%]"
        ax2_title = "(b) 学習済みアンカーにおける有効サンプル数（ESS）"
        ax2_ylabel = r"スロット ESS 平均（$1 / \sum w_{ij}^2$）"
        ann_gap = "+50.0%\n（単方向化）"
        ann_dup = "重複排除の差\n< 0.3%"
    else:
        anchors3 = ["Initial Weights\n(Untrained)", "Conventional\nTrained Best", "Proposed 1\nTrained Best"]
        anchors2 = ["Conventional\nTrained Best", "Proposed 1\nTrained Best"]
        lbl_m00 = "Proposed 1 (Mixed, Dup. Allowed)"
        lbl_m01 = "Mixed, Deduplicated"
        lbl_m10 = "Proposed 2 (Single-Dir., Dup. Allowed)"
        lbl_m11 = "Proposed 3 (Single-Dir., Dedup.)"
        lbl_ref50 = "Balanced Split (50%)"
        ax1_title = "(a) Head-Negative Share of Self-Adversarial Weight"
        ax1_ylabel = "Head-Negative Weight Share [%]"
        ax2_title = "(b) Effective Sample Size (ESS) on Trained Anchors"
        ax2_ylabel = r"Mean Slot ESS ($1 / \sum w_{ij}^2$)"
        ann_gap = "+50.0%\n(Single-Dir.)"
        ann_dup = "Dedup. delta\n< 0.3%"

    # Frozen mechanism-v1 audit values (docs/formal_v1/MECHANISM_RESULTS_2026-11-09.md)
    head_w_m00 = np.array([50.1818, 60.8161, 60.1239])
    head_w_m10 = np.array([50.0520, 50.0520, 50.0520])

    x1 = np.arange(3)
    w1 = 0.32
    b1 = ax1.bar(x1 - w1 / 2, head_w_m00, width=w1, label=lbl_m00, color="#D97706", edgecolor="#1E293B", linewidth=0.55, zorder=3)
    b2 = ax1.bar(x1 + w1 / 2, head_w_m10, width=w1, label=lbl_m10, color="#0D9488", edgecolor="#1E293B", linewidth=0.55, zorder=3)
    ax1.axhline(50.0, color="#64748B", linestyle="--", linewidth=1.2, label=lbl_ref50, zorder=2)

    for bars, col in ((b1, "#92400E"), (b2, "#0F766E")):
        for b in bars:
            h = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2, h + 0.7, f"{h:.2f}%",
                ha="center", va="bottom", fontproperties=fp(lang, 8.1, "bold"), color=col
            )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(anchors3, fontproperties=fp(lang, 8.8))
    ax1.set_ylabel(ax1_ylabel, fontproperties=fp(lang, 9.4))
    ax1.set_ylim(0, 82)
    ax1.set_title(ax1_title, fontproperties=fp(lang, 9.5, "bold"), pad=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(prop=fp(lang, 7.9), loc="upper left", frameon=True, framealpha=0.95)

    # Panel (b): Trained-anchor Slot ESS across all 4 policies
    ess_m00 = np.array([9.102620, 8.307785])
    ess_m01 = np.array([9.090913, 8.297095])
    ess_m10 = np.array([13.651107, 11.598290])
    ess_m11 = np.array([13.612242, 11.567306])

    x2 = np.arange(2)
    w2 = 0.18
    offsets = [-1.5 * w2, -0.5 * w2, 0.5 * w2, 1.5 * w2]
    series = [
        (ess_m00, lbl_m00, "#D97706"),
        (ess_m01, lbl_m01, "#F59E0B"),
        (ess_m10, lbl_m10, "#0D9488"),
        (ess_m11, lbl_m11, "#2563EB"),
    ]
    for off, (vals, lbl, col) in zip(offsets, series):
        bars = ax2.bar(x2 + off, vals, width=w2, label=lbl, color=col, edgecolor="#1E293B", linewidth=0.5, zorder=3)
        for b in bars:
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2, h + 0.25, f"{h:.2f}",
                ha="center", va="bottom", fontproperties=fp(lang, 7.7), color="#0F172A"
            )

    # Subtle bracket/annotations on trained anchors without touching legends or numbers
    ax2.annotate(
        ann_gap, xy=(0.0 + 0.5 * w2, 14.9), xytext=(0.0 - 0.85 * w2, 17.8),
        arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.15},
        ha="center", fontproperties=fp(lang, 7.9, "bold"), color="#0F766E"
    )
    ax2.annotate(
        ann_dup, xy=(1.0 + 1.0 * w2, 12.65), xytext=(1.0 + 0.85 * w2, 14.55),
        arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 1.05},
        ha="center", fontproperties=fp(lang, 7.7), color="#334155"
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(anchors2, fontproperties=fp(lang, 9.0))
    ax2.set_ylabel(ax2_ylabel, fontproperties=fp(lang, 9.4))
    ax2.set_ylim(0, 22.8)
    ax2.set_title(ax2_title, fontproperties=fp(lang, 9.5, "bold"), pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(prop=fp(lang, 7.6), loc="upper right", frameon=True, framealpha=0.95)

    out = OUT_DIR / f"fig5_1_softmax_weight_ess_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def main():
    for lang in ("ja", "en"):
        make_fig5_1(lang)


if __name__ == "__main__":
    main()
