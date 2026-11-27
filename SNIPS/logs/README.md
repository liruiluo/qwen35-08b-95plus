# SNIPS/logs —— 训练曲线与评测汇总

每个模型一个子目录，含 `curves.png` 训练曲线图与 `curves.csv` 逐 step
数据，生成脚本为 `scripts/plot_songce_curves.py`。`curves-all.png` 为
全部已训模型的对比总图。`error-rate-curves.png` 为 test 错误率-训练
步数曲线（从第 0 步的训练前模型 100% 画起），`error-rate-curves-zoom.png` 是判据线
附近的放大版，两者是高效性判据的可视化。`training-curves-ab.png` 把训练奖励（A）
和判据错误率（B）拼在一起，由 `scripts/plot_ab_curves.py` 生成。`evaluate.py` 的汇总输出
写在本目录 `evaluate-summary.txt`。

![训练奖励与判据指标 A/B](training-curves-ab.png)

![全部模型训练曲线对比](curves-all.png)

| 子目录 | 内容 | 说明 |
|---|---|---|
| `ATLAS/` | `curves.png` + `curves.csv` + `training-log.jsonl` | 项目算法 1 |
| `SPHERE/` | `curves.png` + `curves.csv` + `training-log.jsonl` | 项目算法 2 |
| `FIXA/` | `curves.png` + `curves.csv` + `training-log.jsonl` | 项目算法 3 |
| `GRPO-baseline/` | `curves.png` + `curves.csv` + `training-log.jsonl` | 基线模型 |

RandomInit 为训练前模型，无训练曲线，不建子目录，零样本错误率 100%。

各模型训练曲线：

![ATLAS 训练曲线](ATLAS/curves.png)

![SPHERE 训练曲线](SPHERE/curves.png)

![FIXA 训练曲线](FIXA/curves.png)

![GRPO-baseline 训练曲线](GRPO-baseline/curves.png)

## 高效性判据

大纲 4.2.2.4(3) 第 4 步要求"错误率达到判据线所需训练迭代次数"的对比。
各模型训练时每 200 步保存检查点，逐检查点加载权重后跑一次 test 集评测，
由 `scripts/nm_sweep.sh` 汇总为 `nm-sweep.csv` 并绘制
`error-rate-curves.png`，得到错误率-步数曲线。
错误率达到各阈值所需的训练步数：

| 错误率阈值 | ATLAS | SPHERE | FIXA | GRPO 基线 |
|---|---|---|---|---|
| 4.8% 判据线（曲线交点） | 230 | 170 | 510 | 1320 |
| 4.5%（首个检查点） | 600 | 600 | 600 | 未达到 |
| 4%（首个检查点） | 600 | 800 | 800 | 未达到 |

大纲判据线 4.8% 上 ATLAS 230、SPHERE 170、FIXA 510 步达到，
GRPO 基线到 1320 步才达到，项目算法所需训练步数少于基线。4.5% 与 4% 线
三算法全部达到，基线在整个 2000 步训练中均未达到，最低错误率 4.71%。
4.8% 行按错误率-步数曲线与判据线的交点读出（`training-curves-ab.png` 的 B 图
把这四个步数标在 x 轴上）；4.5%/4% 行按首个检查点口径。

![test 错误率-训练步数曲线](error-rate-curves.png)

曲线从第 0 步起：训练前模型错误率 100%，200 步时四条曲线都已降到 5% 附近。
判据线附近的穿越位置看放大图：

![test 错误率-训练步数曲线（放大）](error-rate-curves-zoom.png)

## curves.csv 字段

- `step`：训练步，从 0 起
- `mean_reward`：该步 4 prompt × 16 rollout 的平均训练奖励，即
  0.5×intent_ok + 0.5×shaped-slot
- `roll50`：最近 50 步 mean_reward 的滚动均值，用于平滑
