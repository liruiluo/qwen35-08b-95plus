# SNIPS 指令认知识别

对应国家科技重大专项课题二「交互式通讯学习算法体系」第三场景，
即测试大纲 4.2.2。本仓库将 Qwen3.5-0.8B 通过**强化学习**在 SNIPS
任务上训练至 **test 集 7 类意图分类准确率 97.14%**。

## 结果

SNIPS 指令认知识别任务，评价指标为 7 类意图分类准确率。
数据采用 JointBERT 标准划分，Train 13,084 / Dev 700 / Test 700。
下表为 test 集单次评测结果：

| 模型 | test 准确率 | 错误率 | 大纲判据（≤4.8%） |
|---|---|---|---|
| 训练前模型 | 0.00% | 100% | — |
| **ATLAS** | **97.14%** | **2.86%** | **通过** |
| SPHERE | 96.00% | 4.00% | 通过 |
| FIXA | 96.43% | 3.57% | 通过 |
| GRPO 基线 | 95.29% | 4.71% | — |

训练过程与判据指标画在一张图上：**A** 是训练奖励（每步 4 prompt × 16 rollout 的均值，
50 步滚动），**B** 是每 200 步检查点在 test 700 条上的错误率，起点是训练前模型的 100%。

![训练曲线 A/B](SNIPS/logs/training-curves-ab.png)

## 评测

按测试大纲 4.2.2.4(3) 的六个测试步骤组织。

环境为单张 GPU，Python 3.10 及以上，先 `pip install -r requirements.txt`
完成安装。Linux 上 torch 需为 CUDA 版，按 pytorch.org 官方指引安装。

运行前先把五个模型权重从共享盘放入 `SNIPS/models/` 各子目录。共享盘
根目录在训练 pod 挂载为
`/home/ai-jingyan-train/luolirui.1/qwen95-delivery/`，在跳板机 jd 挂载为
`/mnt/amg-nfs/luolirui.1/qwen95-delivery/`，各模型路径对照见
`SNIPS/models/MANIFEST.md`。在挂载共享盘的机器上、仓库根目录下执行：

```bash
D=/home/ai-jingyan-train/luolirui.1/qwen95-delivery   # jd 上改为 /mnt/amg-nfs/luolirui.1/qwen95-delivery
rsync -a --exclude 'step*' --exclude 'training-log.jsonl' --exclude 'evidence.json' $D/models/Qwen3.5-0.8B-RandomInit/ SNIPS/models/RandomInit/
rsync -a --exclude 'step*' --exclude 'training-log.jsonl' --exclude 'evidence.json' $D/ckpt/jb-grpobase6-s2000/ SNIPS/models/GRPO-baseline/
rsync -a --exclude 'step*' --exclude 'training-log.jsonl' --exclude 'evidence.json' $D/ckpt/jb-interpdef4s2000-last_adaptive/ SNIPS/models/ATLAS/
rsync -a --exclude 'step*' --exclude 'training-log.jsonl' --exclude 'evidence.json' $D/ckpt/jb-interpdef4s2000-all_hidden_adaptive/ SNIPS/models/SPHERE/
rsync -a --exclude 'step*' --exclude 'training-log.jsonl' --exclude 'evidence.json' $D/ckpt/jb-interpdef4s2000-last_fixed/ SNIPS/models/FIXA/
```

1. 测试数据样例，`SNIPS/dataset/` 下 test 共 700 条，行格式见其
   `README.md`：

   ```bash
   head -n 1 SNIPS/dataset/test.jsonl
   ```

2. 模型，`SNIPS/models/` 下三个项目算法模型、基线模型与训练前模型：

   ```bash
   ls SNIPS/models/
   ```

3. 训练曲线，`SNIPS/logs/README.md` 内嵌各模型训练曲线、对比总图与
   错误率-步数曲线，各模型子目录含 `curves.png`、`curves.csv` 与
   `training-log.jsonl`
4. 高效性测试，各模型每 200 步存检查点，逐检查点评测 test 集，由
   `scripts/nm_sweep.sh` 生成 `SNIPS/logs/nm-sweep.csv` 与曲线图
   `error-rate-curves.png`。错误率达到各阈值所需的训练步数：

   | 错误率阈值 | ATLAS | SPHERE | FIXA | GRPO 基线 |
   |---|---|---|---|---|
   | 4.8% 判据线（曲线交点） | 230 | 170 | 510 | 1320 |
   | 4.5%（首个检查点） | 600 | 600 | 600 | 未达到 |
   | 4%（首个检查点） | 600 | 800 | 800 | 未达到 |

   判据线 4.8% 上 ATLAS 230、SPHERE 170、FIXA 510 步达到，基线到 1320
   步才达到，项目算法所需训练步数少于基线，高效性测试通过。4.5% 与 4% 线
   三算法全部达到，基线 2000 步内未达到，其最低错误率为 4.71%。4.8% 行按
   错误率-步数曲线与判据线的交点读出，A/B 图（`SNIPS/logs/training-curves-ab.png`）
   B 图标的也是这四个步数；4.5%/4% 行按首个检查点口径。

   ![test 错误率-训练步数曲线](SNIPS/logs/error-rate-curves.png)

   曲线从第 0 步画起：训练前模型错误率 **100%**（准确率 0%），训练后降到个位数。
   判据线附近的穿越位置见放大图 `SNIPS/logs/error-rate-curves-zoom.png`。

   逐检查点的原始评测数据：

   ```bash
   cat SNIPS/logs/nm-sweep.csv
   ```

5. 运行评测，遍历测试样本，逐个输入上述 5 个模型并计算错误率：

   ```bash
   python SNIPS/scripts/evaluate.py
   ```

   评测脚本自动拉起推理引擎，逐模型加载权重，输出各模型错误率与
   判据标注。

6. 验收，训练前模型错误率为 100%。项目算法模型错误率不高于 4.8%，
   三个算法实测 2.86%、4.00% 与 3.57%

## 复现训练

```bash
# 1) 数据：JointBERT 原始文件 -> jsonl，--definitions 附带意图定义提示
bash scripts/get_data.sh
cd SNIPS && python prepare_jointbert.py --src ../jointbert-snips \
    --out-dir data-jbdef4 --definitions && cd ..

# 2) 模型：基座权重 Qwen3.5-0.8B 放入 base/，生成训练前模型，
#    随机初始化 seed 17
python scripts/make_random_init.py base/Qwen3.5-0.8B <随机初始化目录>

# 3) 启动推理引擎
bash engine/launch_engine.sh <base模型> 30001

# 4) 训练：每个算法一个 hydra 配置，见 configs/songce/
python methods/train_hydra.py -cn last_adaptive   # ATLAS
python methods/train_hydra.py -cn all_adaptive    # SPHERE
python methods/train_hydra.py -cn last_fixed      # FIXA
python methods/train_hydra.py -cn grpo_baseline   # GRPO 基线
```

`configs/songce/base.yaml` 中的模型与数据路径为训练服务器路径，
本机复现时按环境修改。

## 方法

训练算法为 **GRPO**（组相对策略优化）：对每个提示采样 16 条输出，以
组内相对优势替代价值网络估计。在此之上叠加 ICML 2026 论文 **SPHERE** 提出的**谱塑性正则**：
对 Transformer MLP 层输入的 Gram 矩阵施加 Parseval 型正则。

四个训练配置（三种算法 + 基线）：

- **ATLAS**：谱正则作用在最后一层，系数 α 自适应（α = Tr(A)/D，detached）
- **SPHERE**：谱正则作用在全部 24 层，系数自适应
- **FIXA**：谱正则作用在最后一层，系数固定 α = 1
- GRPO 基线：关闭谱正则项

评测采用 JointBERT 标准划分，划分依据见 `SNIPS/dataset/README.md`。

## 数据与引用

- SNIPS 语料：Coucke et al., 2018（arXiv:1805.10190）
- 划分：Chen et al., 2019（JointBERT, arXiv:1902.10909，
  数据文件 monologg/JointBERT）
- GRPO：Shao et al., 2024（DeepSeekMath, arXiv:2402.03300）
- SPHERE：Lirui Luo et al. Proceedings of the 43rd International
  Conference on Machine Learning (ICML), 2026（arXiv:2605.04712）

## License

Apache-2.0。
