"""Draw the DualBranch-Fusion architecture diagram -> docs/figures/architecture.png

    python scripts/draw_architecture.py

Typography follows GitHub (Segoe UI / system CJK font), formulas use TeX-style
mathtext, and every connector is drawn from horizontal / vertical segments.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({
    "font.family": ["Segoe UI", "Microsoft YaHei", "Noto Sans SC", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
})

INK, INK2, MUTED, LINE = "#1f2328", "#59636e", "#818b98", "#59636e"   # GitHub Primer greys
STYLE = {  # one hue per functional block
    "io":       ("#ffffff", "#59636e"),
    "feature":  ("#ddf4ff", "#0969da"),
    "stem":     ("#f6f8fa", "#818b98"),
    "temporal": ("#dafbe1", "#1a7f37"),
    "global":   ("#fff1e5", "#bc4c00"),
    "head":     ("#fbefff", "#8250df"),
    "loss":     ("#fff8c5", "#9a6700"),
}

W, H = 188, 92
fig, ax = plt.subplots(figsize=(18.8, 9.2))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, title, lines=(), kind="stem", tsize=12, lsize=11):
    fc, ec = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=fc, ec=ec, lw=1.5))
    n, gap, step = len(lines), 3.3, 3.0
    block = gap + (n - 1) * step if n else 0.0  # title-to-last-line extent, vertically centred in the box
    top = y + h / 2 + block / 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=tsize, weight="semibold", color=INK)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, top - gap - i * step, ln, ha="center", va="center", fontsize=lsize, color=INK2)
    return dict(x=x, y=y, w=w, h=h, cx=x + w / 2, cy=y + h / 2, l=x, r=x + w, t=y + h, b=y)


def wire(*pts, arrow=True, color=LINE, ls="-", lw=1.4):
    """Orthogonal connector through the given points (consecutive points share x or y)."""
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        assert abs(x0 - x1) < 1e-9 or abs(y0 - y1) < 1e-9, "connectors must be horizontal or vertical"
    xs, ys = zip(*pts)
    if not arrow:
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=1)
        return
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=1) if len(pts) > 2 else None
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1,
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color=color, lw=lw,
                                linestyle=ls, shrinkA=0, shrinkB=0))


def label(x, y, s, **kw):
    ax.text(x, y, s, fontsize=kw.pop("fontsize", 10.5), color=kw.pop("color", INK2), **kw)


# ---------------------------------------------------------------- header
ax.text(2, 88.6, "DualBranch-Fusion", fontsize=20, weight="bold", color=INK, va="center")
ax.text(37.5, 88.4, "基于六维力的医生操作意图识别网络", fontsize=15, weight="semibold", color=INK2, va="center")
label(2, 83.6, "输入过去 32 ms 的六维力 / 力矩，同时输出 7 类操作意图与下一时刻交互力", fontsize=11, va="center")
stats = "参数 0.76 M    ·    5 折交叉验证 Macro-F1 96.81 %"
ax.text(W - 2, 88.4, stats, ha="right", va="center", fontsize=11, color=INK,
        bbox=dict(boxstyle="round,pad=0.55", fc="#f6f8fa", ec="#d1d9e0"))

# ---------------------------------------------------------------- input + physics features
inp = box(2, 58, 20, 14, "输入窗口", [r"$\mathbf{X}\in\mathbb{R}^{32\times 6}$", r"$[F_x,F_y,F_z,M_x,M_y,M_z]$"],
          "io")
feat = box(2, 16, 20, 36, "物理先验特征", [
    r"$\mathbf{x}_t$",
    r"$\mathbf{u}=\mathbf{F}\,/\sqrt{\|\mathbf{F}\|^{2}+\varepsilon^{2}}$",
    r"$\log\,(1+\|\mathbf{F}\|)$",
    r"$\mathrm{onehot}(r_t)$",
    r"$\rightarrow\ \mathbb{R}^{32\times 17}$",
    "r：主导轴 + 0.5 N",
], "feature", lsize=11)
wire((inp["cx"], inp["b"]), (feat["cx"], feat["t"]))

# ---------------------------------------------------------------- shared stem (vertical stack)
ax.add_patch(FancyBboxPatch((27, 17.5), 25, 58, boxstyle="round,pad=0,rounding_size=1.4", fc="none",
                            ec="#d1d9e0", lw=1.2, ls=(0, (4, 3))))
label(39.5, 77.3, "共享 Stem", fontsize=11, ha="center", weight="semibold", color=INK2)
s1 = box(29, 61, 21, 10, "线性投影", [r"$17\rightarrow 128$"], "stem")
s2 = box(29, 41.5, 21, 13.5, "因果卷积", [r"Conv1d, $k=5$", "残差 + LayerNorm"], "stem")
s3 = box(29, 22, 21, 13.5, "位置编码", ["正弦 PE", r"$\mathbb{R}^{32\times 128}$"], "stem")
wire((feat["r"], feat["cy"]), (25, feat["cy"]), (25, s1["cy"]), (s1["l"], s1["cy"]))
wire((s1["cx"], s1["b"]), (s2["cx"], s2["t"]))
wire((s2["cx"], s2["b"]), (s3["cx"], s3["t"]))

# ---------------------------------------------------------------- two branches
YT, YG = 64, 28.75          # centre lines of the temporal / global rows
split = 55.5
wire((s3["r"], s3["cy"]), (split, s3["cy"]), arrow=False)
wire((split, s3["cy"]), (split, YT), arrow=False)
ax.plot(split, s3["cy"], "o", ms=4.5, color=LINE, zorder=2)

label(59, 74.2, "① 时序分支：双向局部动态", fontsize=11, weight="semibold", color="#1a7f37")
bl = box(59, YT - 6.5, 24, 13, "Bi-LSTM", ["双向 64 维，取末状态"], "temporal")
zt = box(88, YT - 4, 10, 8, r"$\mathbf{z}_t$", [], "io", tsize=14)
wire((split, YT), (bl["l"], YT))
wire((bl["r"], YT), (zt["l"], YT))

label(59, 40.2, "② 全局分支：长程依赖与力的演化趋势", fontsize=11, weight="semibold", color="#bc4c00")
ls = box(59, YG - 6.5, 15, 13, "LSTM", ["隐藏维度 128"], "global")
tf = box(78, YG - 6.5, 25, 13, r"Transformer $\times 2$", [r"4 头自注意力, Pre-LN"], "global")
ap = box(107, YG - 6.5, 16, 13, "注意力池化", [r"$\sum_\tau \alpha_\tau \mathbf{h}_\tau$"], "global")
zg = box(127, YG - 4, 10, 8, r"$\mathbf{z}_g$", [], "io", tsize=14)
wire((split, s3["cy"]), (ls["l"], YG))
wire((ls["r"], YG), (tf["l"], YG))
wire((tf["r"], YG), (ap["l"], YG))
wire((ap["r"], YG), (zg["l"], YG))

# ---------------------------------------------------------------- gated fusion + classification head
gt = box(127, YT - 8, 22, 16, "门控融合", [r"$\mathbf{a}=\sigma(W[\mathbf{z}_t;\mathbf{z}_g])$",
                                          r"$\mathbf{z}=\mathbf{a}\odot\mathbf{z}_t+(1-\mathbf{a})\odot\mathbf{z}_g$"],
         "head", lsize=10)
wire((zt["r"], YT), (gt["l"], YT))
wire((zg["cx"], zg["t"]), (zg["cx"], gt["b"]))
ch = box(154, YT - 8, 22, 16, "分类头", ["LayerNorm, Dropout", r"Linear $128\rightarrow 7$"], "head")
wire((gt["r"], YT), (ch["l"], YT))
oc = box(154, 74, 22, 9, "意图概率", [r"STOP, X$\pm$, Y$\pm$, Z$\pm$"], "io", tsize=11, lsize=9.5)
wire((ch["cx"], ch["t"]), (oc["cx"], oc["b"]))

# ---------------------------------------------------------------- regression head (auxiliary task)
rh = box(141, YG - 7.5, 19, 15, "回归头", ["LN, Linear, GELU", r"Linear $128\rightarrow 6$"], "head", lsize=10.5)
wire((zg["r"], YG), (rh["l"], YG))
add = (165, YG)
ax.add_patch(Circle(add, 2.1, fc="white", ec=LINE, lw=1.4, zorder=3))
ax.text(*add, "+", ha="center", va="center", fontsize=14, color=INK, zorder=4)
wire((rh["r"], YG), (add[0] - 2.1, YG))
orr = box(170, YG - 7.5, 16, 15, r"$\hat{\mathbf{w}}_{t+1}$", ["下一时刻", "六维力"], "io", tsize=14, lsize=10.5)
wire((add[0] + 2.1, YG), (orr["l"], YG))
# residual skip: the last raw frame x_t is added to the predicted increment (enters the sum from below)
wire((feat["cx"], feat["b"]), (feat["cx"], 2.5), (add[0], 2.5), (add[0], YG - 2.1),
     color=MUTED, ls=(0, (4, 2.5)), lw=1.3)
label(add[0] - 1.5, 4.0, r"残差：最后一帧原始力", fontsize=10, ha="right", color=MUTED)

# ---------------------------------------------------------------- training objective
lo = box(59, 6.5, 64, 11, "不确定性加权多任务损失",
         [r"$\mathcal{L}=e^{-s_c}\,\mathcal{L}_{\mathrm{CE}}+s_c+\frac{1}{2}\,(e^{-s_r}\,\mathcal{L}_{\mathrm{SmoothL1}}+s_r)$"],
         "loss", lsize=14)

out = ROOT / "docs/figures/architecture.png"
fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print(out)
