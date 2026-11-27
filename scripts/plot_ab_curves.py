#!/usr/bin/env python3
"""生成 A/B 拼图 SNIPS/logs/training-curves-ab.png：

  A（左）training reward —— 训练过程本身（每步 4 prompt × 16 rollout 的平均奖励，50 步滚动）
  B（右）test error rate —— 判据指标（每 200 步一个检查点评 test 700 条；第 0 步=训练前模型 100%）

两图共用同一套颜色与 x 轴（0–2000 训练步），方便一眼对上"训练信号"和"判据指标"。
B 上把各模型"达到 4.8% 判据线所需训练迭代次数"用同色竖虚线落到 x 轴，并在轴下标出步数。

数据：SNIPS/logs/<模型>/curves.csv（A）、SNIPS/logs/nm-sweep.csv（B）、
      SNIPS/logs/evaluate-summary.txt 里 RandomInit 的错误率（B 的起点，缺失时按 100%）。

用法（仓库根目录）：
  python scripts/plot_ab_curves.py
"""
import csv
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "SNIPS", "logs")
MODELS = ["ATLAS", "SPHERE",
          "FIXA", "GRPO-baseline"]
COLORS = {
    "ATLAS": "#1f77b4",
    "SPHERE": "#ff7f0e",
    "FIXA": "#2ca02c",
    "GRPO-baseline": "#d62728",
}
INIT_ERROR_FALLBACK = 100.0

# 错误率首次不高于 4.8% 判据线所需的训练迭代次数
CRITERION = 4.8
STEPS_TO_CRITERION = {
    "SPHERE": 170,
    "ATLAS": 230,
    "FIXA": 510,
    "GRPO-baseline": 1320,
}
# x 轴数字的摆放：170 / 230 挨得太近，各自向内贴着自己的竖线，其余居中
LABEL_POS = {"SPHERE": (-2.0, "right"), "ATLAS": (2.0, "left"),
             "FIXA": (0.0, "center"), "GRPO-baseline": (0.0, "center")}


def load_reward(name):
    path = os.path.join(LOGS, name, "curves.csv")
    if not os.path.isfile(path):
        return None
    steps, roll = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            roll.append(float(row["roll50"]))
    return steps, roll


def init_error():
    path = os.path.join(LOGS, "evaluate-summary.txt")
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("RandomInit"):
                    m = re.search(r"ERROR_RATE=([\d.]+)%", line)
                    if m:
                        return float(m.group(1))
    except OSError:
        pass
    return INIT_ERROR_FALLBACK


def load_error():
    data = {m: ([0], [init_error()]) for m in MODELS}
    with open(os.path.join(LOGS, "nm-sweep.csv")) as f:
        for row in csv.DictReader(f):
            m = row["model"]
            if m not in data:
                continue
            data[m][0].append(int(row["step"].removeprefix("step")))
            data[m][1].append(100.0 - float(row["intent_acc"]))
    return data


def mark_criterion_steps(ax_b):
    """从 4.8% 判据线向下拉竖虚线到 x 轴，并在轴下标出该模型所需步数。"""
    for name in MODELS:
        step = STEPS_TO_CRITERION[name]
        color = COLORS[name]
        ax_b.plot([step, step], [-2.2, CRITERION], linestyle=(0, (3.2, 2.0)),
                  linewidth=1.2, color=color, alpha=0.95, clip_on=False, zorder=5)
        ax_b.plot([step], [CRITERION], marker="o", markersize=4.0, color=color,
                  markerfacecolor="white", markeredgewidth=1.2, zorder=5)
        ax_b.annotate(f"{step}", xy=(step, 0.0), xycoords=("data", "axes fraction"),
                      xytext=(LABEL_POS[name][0], -13.0), textcoords="offset points",
                      ha=LABEL_POS[name][1], va="top", fontsize=7.8, color=color,
                      fontweight="bold", annotation_clip=False, zorder=5)


def mark_criterion_steps_inset(axins, zoom_x, zoom_y):
    """放大图里同样标一遍：判据线向下拉虚虚线，底部写步数。"""
    # 小图上 60 步只占十几像素、一个三位数标签却要跨 ~100 步，170/230 只能上下错开
    labels = {"SPHERE": (152.0, 2.52, "left"), "ATLAS": (232.0, 2.92, "left"),
              "FIXA": (510.0, 2.52, "center"), "GRPO-baseline": (1320.0, 2.52, "center")}
    for name in MODELS:
        step = STEPS_TO_CRITERION[name]
        color = COLORS[name]
        if not (zoom_x[0] <= step <= zoom_x[1]):
            continue
        axins.plot([step, step], [zoom_y[0], CRITERION], linestyle=(0, (2.6, 1.8)),
                   linewidth=0.9, color=color, alpha=0.85, zorder=4)
        axins.plot([step], [CRITERION], marker="o", markersize=2.6, color=color,
                   markerfacecolor="white", markeredgewidth=0.9, zorder=6)
        x_text, y_text, ha = labels[name]
        axins.text(x_text, y_text, f"{step}", fontsize=6.8, color=color,
                   fontweight="bold", ha=ha, va="bottom", zorder=7,
                   bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))


def main():
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150)

    for name in MODELS:
        d = load_reward(name)
        if d is None:
            continue
        ax_a.plot(d[0], d[1], linewidth=1.5, color=COLORS[name], label=name)
    ax_a.set_title("A   training reward (rolling mean, 50)", fontsize=12)
    ax_a.set_xlabel("training step")
    ax_a.set_ylabel("mean reward")
    ax_a.set_xlim(0, 2100)
    ax_a.set_ylim(0, 1.0)
    ax_a.grid(alpha=0.3)
    ax_a.legend(loc="lower right", fontsize=9)

    errs = load_error()
    for name in MODELS:
        steps, err = errs[name]
        ax_b.plot(steps, err, marker="o", markersize=3.5, linewidth=1.4,
                  color=COLORS[name], label=name)
    ax_b.axhline(CRITERION, linestyle="--", linewidth=0.9, color="gray", alpha=0.8)
    ax_b.text(2090, CRITERION, "4.8% criterion", fontsize=8, color="gray",
              va="bottom", ha="right", zorder=6,
              bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=1.0))
    ax_b.text(40, init_error() - 5, "untrained model\n100% error", fontsize=9,
              color="#444444", va="top", ha="left")
    ax_b.set_title("B   test error rate (checkpoint every 200)", fontsize=12)
    ax_b.set_xlabel("training step", labelpad=13)
    ax_b.set_ylabel("test error rate (%)")
    ax_b.set_xlim(0, 2100)
    ax_b.set_ylim(0, 105)
    ax_b.set_xticks(range(0, 2001, 400))
    ax_b.grid(alpha=0.3)
    ax_b.legend(loc="center right", fontsize=9)

    mark_criterion_steps(ax_b)

    # 判据线附近的放大图 + 放大范围指示
    zoom_x = (150, 2050)
    zoom_y = (2.4, 5.8)
    axins = ax_b.inset_axes([0.27, 0.44, 0.45, 0.50])
    for name in MODELS:
        steps, err = errs[name]
        axins.plot(steps, err, marker="o", markersize=2.6, linewidth=1.2,
                   color=COLORS[name])
    axins.axhline(CRITERION, linestyle="--", linewidth=0.8, color="gray", alpha=0.8)
    axins.set_xlim(*zoom_x)
    axins.set_ylim(*zoom_y)
    axins.set_xticks(range(200, 1801, 400))
    axins.tick_params(labelsize=7)
    axins.grid(alpha=0.25)
    mark_criterion_steps_inset(axins, zoom_x, zoom_y)
    axins.set_title("zoom: step >= 200   (y 2.4-5.8%, grey dashed = 4.8% criterion)",
                    fontsize=7.5, pad=3)
    ax_b.add_patch(Rectangle((zoom_x[0], zoom_y[0]), zoom_x[1] - zoom_x[0],
                             zoom_y[1] - zoom_y[0], fill=False, edgecolor="0.55",
                             linewidth=0.8, zorder=2))
    for xy_a, xy_b in (((0, 1), (zoom_x[0], zoom_y[1])), ((1, 0), (zoom_x[1], zoom_y[0]))):
        ax_b.add_artist(ConnectionPatch(xyA=xy_a, coordsA=axins.transAxes,
                                        xyB=xy_b, coordsB=ax_b.transData,
                                        color="0.55", linewidth=0.8, zorder=1))

    fig.tight_layout()
    out = os.path.join(LOGS, "training-curves-ab.png")
    fig.savefig(out)
    fig.savefig(out.replace(".png", ".pdf"))
    print("[plot] A/B ->", out)


if __name__ == "__main__":
    main()
