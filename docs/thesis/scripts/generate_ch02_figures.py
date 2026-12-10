#!/usr/bin/env python3
"""Generate publication-grade Chapter 2 figures (JA and EN) for the Master's thesis."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib import font_manager as fm

OUT_DIR = Path(__file__).resolve().parents[1] / "overleaf" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load clean Japanese font from Windows Fonts when available
JP_FONT_PATH = Path("/mnt/c/Windows/Fonts/YuGothM.ttc")
if not JP_FONT_PATH.exists():
    JP_FONT_PATH = Path("/mnt/c/Windows/Fonts/meiryo.ttc")
JP_PROP = fm.FontProperties(fname=str(JP_FONT_PATH)) if JP_FONT_PATH.exists() else None
EN_PROP = fm.FontProperties(family="DejaVu Sans")


def fp(lang, size=11, weight="normal"):
    if lang == "ja" and JP_PROP is not None:
        p = fm.FontProperties(fname=str(JP_FONT_PATH), size=size)
        if weight == "bold":
            bold_path = Path("/mnt/c/Windows/Fonts/YuGothB.ttc")
            if bold_path.exists():
                p = fm.FontProperties(fname=str(bold_path), size=size)
        return p
    return fm.FontProperties(family="DejaVu Sans", size=size, weight=weight)


def make_fig2_1(lang: str):
    """Fig 2.1: Knowledge Graph structure, triples, and Link Prediction."""
    fig, ax = plt.subplots(figsize=(8.8, 4.7), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    if lang == "ja":
        nodes = {
            "japan": (1.65, 2.80, "日本\n(Japan)", "#DCEEFF", "#2563EB"),
            "tokyo": (5.00, 3.95, "東京\n(Tokyo)", "#DCEEFF", "#2563EB"),
            "osaka": (5.00, 1.65, "大阪\n(Osaka)", "#DCEEFF", "#2563EB"),
            "asia":  (8.35, 2.80, "アジア\n(Asia)", "#DCEEFF", "#2563EB"),
        }
        r_city = "都市"
        r_loc = "位置する"
        r_miss = "位置する？（欠損リンク）"
        title_box = "観測された正例（既知の正しいトリプル）とリンク予測の例"
        ex_text = (
            "正例の例:  (日本，都市，東京)，(日本，都市，大阪)，(日本，位置する，アジア)\n"
            "リンク予測の例:  尾側予測 (東京，位置する，?)  →  候補エンティティを順位付けして「アジア」を予測"
        )
    else:
        nodes = {
            "japan": (1.65, 2.80, "Japan", "#DCEEFF", "#2563EB"),
            "tokyo": (5.00, 3.95, "Tokyo", "#DCEEFF", "#2563EB"),
            "osaka": (5.00, 1.65, "Osaka", "#DCEEFF", "#2563EB"),
            "asia":  (8.35, 2.80, "Asia",  "#DCEEFF", "#2563EB"),
        }
        r_city = "has_city"
        r_loc = "located_in"
        r_miss = "located_in? (missing link)"
        title_box = "Observed Positive Examples (Known True Triples) and Link Prediction"
        ex_text = (
            "Positive examples:  (Japan, has_city, Tokyo),  (Japan, has_city, Osaka),  (Japan, located_in, Asia)\n"
            "Link prediction:  Tail query (Tokyo, located_in, ?)  ->  rank candidate entities to predict Asia"
        )

    ax.text(5.0, 5.10, title_box, ha="center", va="center", fontproperties=fp(lang, 11.5, "bold"), color="#1E293B")

    rad = 0.50
    for key, (x, y, lbl, fc, ec) in nodes.items():
        circ = Circle((x, y), rad, facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=3)
        ax.add_patch(circ)
        ax.text(x, y, lbl, ha="center", va="center", fontproperties=fp(lang, 10, "bold"), color="#0F172A", zorder=4)

    def draw_edge(k1, k2, label, color="#334155", ls="-", tx_off=(0.0, 0.22)):
        x1, y1 = nodes[k1][0], nodes[k1][1]
        x2, y2 = nodes[k2][0], nodes[k2][1]
        dx, dy = x2 - x1, y2 - y1
        dist = (dx ** 2 + dy ** 2) ** 0.5
        ux, uy = dx / dist, dy / dist
        p1 = (x1 + ux * (rad + 0.03), y1 + uy * (rad + 0.03))
        p2 = (x2 - ux * (rad + 0.03), y2 - uy * (rad + 0.03))
        arr = FancyArrowPatch(
            p1, p2,
            arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=1.9, linestyle=ls, color=color, zorder=2
        )
        ax.add_patch(arr)
        mx = (p1[0] + p2[0]) / 2 + tx_off[0]
        my = (p1[1] + p2[1]) / 2 + tx_off[1]
        ax.text(
            mx, my, label, ha="center", va="center",
            fontproperties=fp(lang, 9.4, "bold" if ls != "-" else "normal"),
            color=color,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.95),
            zorder=5
        )

    # Observed positive edges (solid)
    draw_edge("japan", "tokyo", r_city, tx_off=(-0.22, 0.28))
    draw_edge("japan", "osaka", r_city, tx_off=(-0.22, -0.28))
    draw_edge("japan", "asia",  r_loc,  tx_off=(0.0, 0.24))

    # Missing link to predict (dashed red)
    draw_edge("tokyo", "asia", r_miss, color="#DC2626", ls="--", tx_off=(0.55, 0.34))

    box = FancyBboxPatch((0.25, 0.14), 9.50, 0.72, boxstyle="round,pad=0.08", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.1)
    ax.add_patch(box)
    ax.text(5.0, 0.50, ex_text, ha="center", va="center", fontproperties=fp(lang, 8.6), color="#334155")

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / f"fig2_1_kg_link_prediction_{lang}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_2(lang: str):
    """Fig 2.2: TransE translation in continuous vector space."""
    fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=300)
    ax.set_xlim(-0.4, 8.2)
    ax.set_ylim(-0.3, 4.3)
    ax.axis("off")

    # Axes illustration
    ax.annotate("", xy=(7.8, 0.2), xytext=(0.2, 0.2), arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=1.2))
    ax.annotate("", xy=(0.2, 4.0), xytext=(0.2, 0.2), arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=1.2))
    dim_lbl = "連続ベクトル空間 $\\mathbb{R}^d$" if lang == "ja" else "Continuous Vector Space $\\mathbb{R}^d$"
    ax.text(7.7, 0.02, dim_lbl, ha="right", va="top", fontproperties=fp(lang, 9), color="#64748B")

    # Points
    o = (0.2, 0.2)
    eh = (2.1, 1.55)
    eh_r = (5.0, 2.85)
    et = (5.35, 2.75)       # true tail close to h+r
    et_neg = (6.8, 0.95)    # negative tail pushed far away

    def vec(p1, p2, col, lw=2.0, ls="-"):
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3", color=col, lw=lw, ls=ls))

    vec(o, eh, "#2563EB", 2.0)
    vec(eh, eh_r, "#0D9488", 2.2)
    vec(o, et, "#1D4ED8", 1.8, "--")

    # Scatter points
    ax.scatter([eh[0]], [eh[1]], s=65, color="#2563EB", zorder=5)
    ax.scatter([eh_r[0]], [eh_r[1]], s=65, color="#0D9488", zorder=5)
    ax.scatter([et[0]], [et[1]], s=80, color="#16A34A", zorder=5)
    ax.scatter([et_neg[0]], [et_neg[1]], s=80, color="#DC2626", marker="X", zorder=5)

    # Distance dashed lines
    ax.plot([eh_r[0], et[0]], [eh_r[1], et[1]], color="#16A34A", lw=1.6, ls=":")
    ax.plot([eh_r[0], et_neg[0]], [eh_r[1], et_neg[1]], color="#DC2626", lw=1.6, ls=":")

    if lang == "ja":
        ax.text(1.75, 1.65, "$\\mathbf{e}_h$\n(頭エンティティ)", ha="right", va="center", fontproperties=fp(lang, 9.5, "bold"), color="#1E40AF")
        ax.text(3.35, 2.45, "$+\\,\\mathbf{e}_r$ (関係ベクトル)", ha="center", va="center", fontproperties=fp(lang, 9.5, "bold"), color="#0F766E", rotation=22)
        ax.text(4.85, 3.25, "$\\mathbf{e}_h + \\mathbf{e}_r$", ha="center", va="center", fontproperties=fp(lang, 10, "bold"), color="#0F766E")
        ax.text(5.55, 2.85, "$\\mathbf{e}_t$ (正例の尾)\n距離を小さく学習", ha="left", va="center", fontproperties=fp(lang, 9.3, "bold"), color="#15803D")
        ax.text(6.95, 1.10, "$\\mathbf{e}_{t'}$ (負例の尾)\n距離を大きく学習", ha="left", va="center", fontproperties=fp(lang, 9.3, "bold"), color="#B91C1C")
        ax.text(5.2, 3.95, "正例 $(h, r, t)$: $\\|\\mathbf{e}_h + \\mathbf{e}_r - \\mathbf{e}_t\\|_1$ を最小化　／　負例 $(h, r, t')$: $\\|\\mathbf{e}_h + \\mathbf{e}_r - \\mathbf{e}_{t'}\\|_1$ を拡大",
                ha="center", va="center", fontproperties=fp(lang, 9.3), color="#1E293B",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    else:
        ax.text(1.85, 1.65, "$\\mathbf{e}_h$\n(head entity)", ha="right", va="center", fontproperties=fp(lang, 9.5, "bold"), color="#1E40AF")
        ax.text(3.35, 2.45, "$+\\,\\mathbf{e}_r$ (relation)", ha="center", va="center", fontproperties=fp(lang, 9.5, "bold"), color="#0F766E", rotation=22)
        ax.text(4.85, 3.25, "$\\mathbf{e}_h + \\mathbf{e}_r$", ha="center", va="center", fontproperties=fp(lang, 10, "bold"), color="#0F766E")
        ax.text(5.55, 2.85, "$\\mathbf{e}_t$ (positive tail)\npull closer", ha="left", va="center", fontproperties=fp(lang, 9.3, "bold"), color="#15803D")
        ax.text(6.95, 1.10, "$\\mathbf{e}_{t'}$ (negative tail)\npush apart", ha="left", va="center", fontproperties=fp(lang, 9.3, "bold"), color="#B91C1C")
        ax.text(4.2, 3.95, "Positive $(h, r, t)$: minimize $\\|\\mathbf{e}_h + \\mathbf{e}_r - \\mathbf{e}_t\\|_1$   |   Negative $(h, r, t')$: enlarge $\\|\\mathbf{e}_h + \\mathbf{e}_r - \\mathbf{e}_{t'}\\|_1$",
                ha="center", va="center", fontproperties=fp(lang, 9.1), color="#1E293B",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / f"fig2_2_transe_{lang}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_3(lang: str):
    """Fig 2.3: One-step training flow in muKG conventional CPU method."""
    fig, ax = plt.subplots(figsize=(9.6, 3.3), dpi=300)
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    cpu_box = FancyBboxPatch((0.15, 0.38), 5.05, 2.9, boxstyle="round,pad=0.1", facecolor="#FFF7ED", edgecolor="#EA580C", linewidth=1.6, linestyle="--")
    gpu_box = FancyBboxPatch((6.75, 0.38), 5.10, 2.9, boxstyle="round,pad=0.1", facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.6, linestyle="--")
    ax.add_patch(cpu_box)
    ax.add_patch(gpu_box)

    if lang == "ja":
        ax.text(2.68, 3.06, "CPU 側処理（逐次実行・主要ボトルネック）", ha="center", va="center", fontproperties=fp(lang, 10, "bold"), color="#C2410C")
        ax.text(9.30, 3.06, "GPU 側処理（並列計算）", ha="center", va="center", fontproperties=fp(lang, 10, "bold"), color="#1D4ED8")
        steps = [
            (0.35, 1.15, 1.75, 1.35, "1. ミニバッチ\n正例取得", "#FFFFFF", "#FB923C", "#7C2D12"),
            (2.40, 0.90, 2.60, 1.85, "2. 負例サンプリング\n・正例を1件ずつ処理\n・頭/尾を抽選して置換\n・集合差で衝突除外\n・不足分を再試行", "#FFEDD5", "#EA580C", "#9A3412"),
            (7.00, 1.15, 2.10, 1.35, "4. 順伝播・損失\nTransE スコア\n自己敵対的損失", "#FFFFFF", "#3B82F6", "#1E3A8A"),
            (9.45, 1.15, 2.15, 1.35, "5. 逆伝播・更新\n勾配計算\nAdam 更新", "#FFFFFF", "#3B82F6", "#1E3A8A"),
        ]
        tr_lbl = "3. H2D 転送\n(正例・負例)"
        note = "※ フルバッチ 1 ステップ中，ステップ 2（CPU 負例サンプリング）が全体の約 89.0% を占有"
    else:
        ax.text(2.68, 3.06, "CPU Execution (Sequential Bottleneck)", ha="center", va="center", fontproperties=fp(lang, 10, "bold"), color="#C2410C")
        ax.text(9.30, 3.06, "GPU Execution (Parallel Model Ops)", ha="center", va="center", fontproperties=fp(lang, 10, "bold"), color="#1D4ED8")
        steps = [
            (0.35, 1.15, 1.75, 1.35, "1. Fetch\nPositive\nMini-batch", "#FFFFFF", "#FB923C", "#7C2D12"),
            (2.40, 0.90, 2.60, 1.85, "2. Negative Sampling\n- Loop per positive\n- Sample head/tail\n- Set-diff filtering\n- Retry missing slots", "#FFEDD5", "#EA580C", "#9A3412"),
            (7.00, 1.15, 2.10, 1.35, "4. Forward & Loss\nTransE scoring\nSelf-adv. loss", "#FFFFFF", "#3B82F6", "#1E3A8A"),
            (9.45, 1.15, 2.15, 1.35, "5. Backward &\nOptimizer\nAdam update", "#FFFFFF", "#3B82F6", "#1E3A8A"),
        ]
        tr_lbl = "3. H2D\nTransfer"
        note = "Note: Step 2 (CPU negative sampling) accounts for ~89.0% of total full-batch step time."

    for (x, y, w, h, txt, fc, ec, tc) in steps:
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07", facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=3)
        ax.add_patch(b)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontproperties=fp(lang, 8.7, "bold" if "2." in txt else "normal"), color=tc, zorder=4)

    for (p1, p2) in [((2.13, 1.82), (2.37, 1.82)), ((5.03, 1.82), (6.96, 1.82)), ((9.13, 1.82), (9.42, 1.82))]:
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color="#334155", lw=1.8), zorder=4)

    ax.text(5.98, 2.30, tr_lbl, ha="center", va="center", fontproperties=fp(lang, 8.4, "bold"), color="#334155",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", linewidth=0.8), zorder=5)
    ax.text(6.00, 0.14, note, ha="center", va="center", fontproperties=fp(lang, 8.6), color="#9A3412")

    fig.tight_layout(pad=0.15)
    fig.savefig(OUT_DIR / f"fig2_3_mukg_flow_{lang}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_4(lang: str):
    """Fig 2.4: Measured Stage-T full-batch breakdown of conventional CPU method (Group A, 6 seeds)."""
    # Exact verified 6-seed Stage T means (ms) from confirmation_v1/analysis-01/recomputed_tasks.json
    vals = [414.730, 26.756, 21.705, 1.791, 0.899]
    total = 465.882
    pcts = [v / total * 100 for v in vals]

    if lang == "ja":
        labels = [
            "負例サンプリング (CPU)",
            "順伝播・損失計算 (GPU)",
            "逆伝播 (GPU)",
            "データ転送 (H2D)",
            "更新・勾配初期化 (GPU)",
        ]
        xlabel = "1 フルバッチあたりの平均処理時間 [ms]"
        title = "従来手法（$\\mu$KG CPU 実装）のフルバッチ 1 ステップ内訳（6 シード平均，計 465.882 ms）"
    else:
        labels = [
            "Negative Sampling (CPU)",
            "Forward & Loss (GPU)",
            "Backward Pass (GPU)",
            "H2D Data Transfer",
            "Optimizer & Zero-Grad (GPU)",
        ]
        xlabel = "Mean Time per Full Batch [ms]"
        title = "Full-Batch Step Time Breakdown of Conventional $\\mu$KG CPU Method (6-Seed Mean, Total 465.882 ms)"

    colors = ["#DC2626", "#2563EB", "#3B82F6", "#64748B", "#94A3B8"]

    fig, ax = plt.subplots(figsize=(8.2, 3.4), dpi=300)
    y_pos = list(range(len(labels)))[::-1]
    bars = ax.barh(y_pos, vals, color=colors, height=0.58, edgecolor="#1E293B", linewidth=0.6)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontproperties=fp(lang, 9.5))
    ax.set_xlim(0, 520)
    ax.set_xlabel(xlabel, fontproperties=fp(lang, 9.8))
    ax.set_title(title, fontproperties=fp(lang, 10.2, "bold"), pad=10, color="#0F172A")
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, v, pct in zip(bars, vals, pcts):
        ax.text(
            v + 6.5, bar.get_y() + bar.get_height() / 2,
            f"{v:.3f} ms ({pct:.2f}%)",
            va="center", ha="left",
            fontproperties=fp(lang, 9.0, "bold" if v > 100 else "normal"),
            color="#991B1B" if v > 100 else "#1E293B",
        )

    fig.tight_layout()
    fig.savefig(OUT_DIR / f"fig2_4_baseline_bottleneck_{lang}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for lang in ("ja", "en"):
        make_fig2_1(lang)
        make_fig2_2(lang)
        make_fig2_3(lang)
        make_fig2_4(lang)
    print("Generated all 8 Chapter 2 figures in:", OUT_DIR)
