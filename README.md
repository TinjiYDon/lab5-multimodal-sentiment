# 实验五：多模态情感分析（自适应门控融合 + 类别加权）

**代码仓库（GitHub，公开）：** https://github.com/TinjiYDon/lab5-multimodal-sentiment

《当代人工智能》实验五代码与实验记录。任务：给定社交媒体图文对（一条文本 + 一张图片），预测 `positive / neutral / negative` 三分类情感标签。

本仓库包含可复现的完整流程：数据审计 → 冻结编码器特征提取 → 融合头训练/调参 → 5 种模型 × 2 种损失 × 3 个种子的验证实验 → 分析作图 → 全量重训并生成测试集预测。

> 原始课程数据不随仓库提交（`.gitignore` 已忽略 `data/`、`train.txt`、`test_without_label.txt`）。请从课程发放的 `project5.zip` 解压到本目录后再运行。

---

## 1. 结果速览（验证集 801 条，3 个种子均值 ± 标准差）

所有模型共用同一组冻结特征、同一划分（分组分层 80/20）、相同训练预算；仅改变融合方式或损失函数。指标单位为 %。

| 方法（加权交叉熵 WCE） | Accuracy | Macro-F1 | Neutral F1 |
|---|---|---|---|
| 仅文本（RoBERTa-base） | 69.04 ± 1.32 | 59.84 ± 0.83 | 38.69 ± 0.28 |
| 仅图像（CLIP ViT-B/16） | 68.25 ± 1.08 | 60.64 ± 0.19 | 41.77 ± 1.28 |
| 晚期分数平均 | 71.41 ± 1.19 | 63.81 ± 0.39 | 44.02 ± 1.25 |
| 特征拼接（early fusion） | 72.45 ± 1.38 | 64.78 ± 0.98 | 46.24 ± 3.26 |
| **门控融合（Ours）** | **72.53 ± 1.11** | **64.73 ± 0.64** | **46.64 ± 1.57** |

类别加权消融（Macro-F1，CE → WCE）：仅文本 59.87 → 59.84；仅图像 60.17 → 60.64；特征拼接 63.73 → 64.78；门控融合 62.45 → **64.73**（+2.28 pp）。门控融合的 Neutral F1 从 41.18 提升到 46.64，但 Accuracy 从 73.03 降到 72.53，存在“少数类召回/宏平均换整体准确率”的取舍。

**必须如实说明的结论：**

1. 多模态融合相对最佳单模态有稳定增益：加权损失下，Macro-F1 从 60.64（最佳单模态）提升到 64.78（特征拼接），门控融合为 64.73；Accuracy 从 68.25 提升到 72.53。
2. **门控融合没有显著超过简单的特征拼接**：Macro-F1 差值 0.05 pp，远小于种子间标准差（0.6–1.0 pp）；它只是打平了强基线，不能声称“门控带来额外提升”。
3. 门控权重分析显示门控几乎饱和在文本侧：平均 `g_text = 0.906 ± 0.022`（范围 0.679–0.950），与文本单模态是否正确几乎不相关（r = 0.007）。也就是说，样本级“自适应”基本退化为一个近固定的文本偏置；这是本方案的主要局限，详见 `outputs/analysis_summary.md`。
4. 加权交叉熵主要提升 Macro-F1 与 Neutral 类 F1，通常以少量 Accuracy 下降为代价。

完整表格（含普通 CE）见 `outputs/results_summary.csv`；逐种子记录见 `outputs/runs_raw.csv`；图表见 `outputs/figures/`。

---

## 2. 环境

- 操作系统：Windows 11 专业版 64 位（10.0.26300）
- CPU：AMD Ryzen 7 7840H（8 核 16 线程）；内存 23.2 GB
- GPU：NVIDIA GeForce RTX 4060 Laptop，8 GB 显存
- Python 3.12.10
- 深度学习：PyTorch 2.9.1+cu128、Transformers 5.27.0、scikit-learn 1.9.0、NumPy 2.5.5、Pillow 13.0.0、Matplotlib 3.11.1、pandas 3.1.0
- 系统 Python 原本只有 CPU 版 PyTorch；本实验在独立虚拟环境（如 `D:\ml-env\lab5`）中安装了 CUDA 版，没有改动系统环境。

### 安装

```powershell
# 1) 创建独立环境（Python 3.12）
py -3.12 -m venv D:\ml-env\lab5
D:\ml-env\lab5\Scripts\Activate.ps1

# 2) 安装依赖（CUDA 12.8 版 PyTorch；CPU 机器可把 torch 一行换成普通 CPU wheel）
python -m pip install -r requirements.txt

# 可选：国内下载 Hugging Face 模型时设置镜像
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

`requirements.txt` 固定了本实验实际使用的版本；`torch==2.9.1+cu128` 需要从 PyTorch 官方 cu128 索引获取（文件内已写入 `--extra-index-url`）。如果没有 NVIDIA GPU，把 `torch==2.9.1+cu128` 改为对应平台的普通 `torch==2.9.1` 即可，特征提取会慢一些但流程完全一致。

### 模型权重（不提交到 Git）

| 用途 | Hugging Face 模型 | 本地缓存占用 |
|---|---|---|
| 文本编码器（冻结） | `roberta-base` | 约 478 MB |
| 图像编码器（冻结） | `openai/clip-vit-base-patch16` | 约 599 MB |

```powershell
python scripts/download_models.py
```

脚本会把权重下载到 `HF_HOME`（本机为 `D:\ml-cache\huggingface`）。之后运行时若已缓存，可设置 `HF_HUB_OFFLINE=1` 完全离线。

---

## 3. 数据准备与审计

从课程 `project5.zip` 解压到本目录，结构应为：

```text
project5/
├── data/
│   ├── 1.jpg, 1.txt, 2.jpg, 2.txt, ...   # 4869 对图文，guid 命名
├── train.txt                              # guid,tag  4000 条带标签
└── test_without_label.txt                 # guid,tag  511 条 tag 为 null
```

`scripts/audit_data.py` 的实测结论（详见 `outputs/data_audit.json`）：

- 4000 训练 / 511 测试 / 4869 对图文总数；另有 358 对图文未被两个清单引用，本实验未使用（避免无标签数据引入额外假设）。
- 训练标签：positive 2388（59.7%）、negative 1193（29.8%）、neutral 419（10.5%），类别明显不平衡。
- **混合编码坑**：4869 个 `.txt` 中 1131 个不是合法 UTF-8（其中 1128 个是 GB18030/GBK，2 个 CP1252，1 个 Latin-1）。直接 `read_text(encoding="utf-8")` 会崩溃；`src/data_utils.py` 按 UTF-8 → GB18030 → CP1252 → Latin-1 逐文件严格解码，不产生替换字符。训练集中 UTF-8 3057 条、GB18030 940 条、CP1252 2 条、Latin-1 1 条。
- 所有 4511 条被引用图片均通过 `PIL.Image.verify()` 与 RGB 转换检查；无缺失/损坏。宽中位数 600、高中位数 452。
- 文本长度 3–140 字符（中位 91，均值 90.8）；训练集 2029 条含 `#`、2178 条含 `@`、957 条含 URL、1635 条以 `RT ` 开头、945 条含非 ASCII 字符；716 条含截断省略号 `…`。说明原始文本已被平台截断到约 140 字符。
- **重复文本与标签冲突**：训练集有 122 个重复文本组（269 行），其中 34 组文本完全相同但标签不同。为防验证泄漏，划分时把规范化后的相同文本放进同一组（见下）。

---

## 4. 目录结构

```text
project5/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── final_head_config.json        # 调参选出的最终超参
├── report/
│   ├── template.docx                 # 课程实验报告模板（未改动样式）
│   ├── 实验五报告.docx               # 按模板生成的报告源文件
│   └── 实验五报告.pdf                # 报告 PDF（7 页，≤8 页）
├── scripts/
│   ├── audit_data.py                 # 数据审计（只读原始数据）
│   ├── download_models.py            # 下载两个冻结编码器
│   ├── audit_report_format.py        # 模板/报告 styles、页边距、页眉页脚语义一致性检查
│   └── verify_submission.py          # 提交前格式校验
├── src/
│   ├── __init__.py
│   ├── data_utils.py                 # 混合编码解码、标签读取、分组分层划分
│   ├── features.py                   # 冻结 RoBERTa / CLIP 特征提取（缓存 .npz）
│   ├── models.py                     # 5 种融合头（文本/图像/晚期/拼接/门控）
│   ├── engine.py                     # 训练、类别权重、指标、评估引擎
│   ├── tune.py                       # 16 组门控融合头超参搜索（seed 42）
│   ├── experiments.py                # 5 模型 × 2 损失 × 3 种子主实验
│   ├── analyze.py                    # 3 种子平均概率、门控统计、坏例、作图
│   ├── report_figure.py              # 生成报告内紧凑双面板图
│   └── predict.py                    # 全量 4000 重训 + 3 种子集成测试集预测
├── outputs/
│   ├── data_audit.json
│   ├── tune_results.csv / best_config.json
│   ├── results_summary.csv / results_summary.json / runs_raw.csv
│   ├── runs/                         # 每次运行 JSON（指标、曲线）+ npz（验证概率、门控）
│   ├── split_info.json               # 固定划分的 guid、类别计数、类权重
│   ├── analysis_summary.json/.md     # 门控/互补性/集成诊断
│   ├── bad_cases.csv                 # 门控+WCE 验证集错例（211 条）
│   ├── figures/
│   │   ├── model_comparison.png      # 5 模型 × 2 损失 Macro-F1 柱状图
│   │   ├── confusion_matrix.png      # 门控+WCE（3 种子平均概率）混淆矩阵
│   │   ├── gate_weights.png          # 门控权重按真实类别 / 文本正确性分布
│   │   ├── report_summary.png        # 报告内使用的双面板汇总图（RGBA）
│   │   └── report_summary_rgb.png    # 同上，RGB 版本（避免 LO 丢失 alpha 内容）
│   ├── test_predictions.txt          # 测试集结果文件（guid,tag）
│   ├── test_probabilities.csv        # 三类概率 + 每种子的预测
│   ├── test_prediction_summary.json
│   └── iterations/v1_gated_sum/      # 第一版 softmax 求和门控的调参/主表存档（负结果）
├── scripts/build_report.py           # 用 python-docx 按模板生成报告（不改样式/字号/字体）
└── cache/                            # 本地特征缓存（.gitignore 忽略，可重新生成）
```

---

## 5. 方法

### 5.1 冻结特征（两个模态共用，控制变量）

| 模态 | 编码器 | 特征 | 维度 |
|---|---|---|---|
| 文本 | `roberta-base`（冻结，`max_length=160`） | 最后一层 `[CLS]` 向量 + 注意力掩码均值池化向量拼接 | 768 + 768 = 1536 |
| 图像 | `openai/clip-vit-base-patch16` 视觉塔（冻结，224×224 中心裁剪） | `image_embeds`（CLIP 投影空间 512）+ `last_hidden_state[:,0]`（CLS 768） | 512 + 768 = 1280 |

编码器全部冻结、只在训练/验证集上训练轻量融合头，原因：训练集只有 3200 条，8 GB 显存下冻结特征可以快跑 30 组对照；而且所有融合方式共用完全相同的特征，融合方式差异可归因于融合模块本身。

### 5.2 五种融合头

所有头共享：模态投影 `Linear(dim→256) → LayerNorm → GELU → Dropout(0.2)`，隐藏层宽度 128（门控融合头总参数约 0.79 M）。各模型都输出 3 类 logits；除门控融合外没有额外参数。

- `text_only`：只用文本特征 → MLP 分类头（消融基线）。
- `image_only`：只用图像特征 → MLP 分类头（消融基线）。
- `late_avg`：文本、图像各一套投影 + 分类头，最终 logits = 0.5·(logits_t + logits_i)（决策级/晚期融合）。
- `concat`：把两个 256 维投影向量拼接成 512 维 → MLP 分类头（特征级/早期融合）。
- `gated`（**Ours**）：线性门 `g = sigmoid(W_g [z_t ; z_i]) ∈ [0,1]^2`，逐样本对两个模态加权后拼接 `[g_t·z_t ; g_i·z_i]` → MLP 分类头。保留两路完整向量（而不是加权求和）是为了不丢模态互补信息。

> 迭代记录：第一版用 `softmax(MLP([z_t;z_i]))` 门控后加权求和，验证集 Macro-F1 只有约 0.60，明显低于拼接；原因是求和瓶颈压缩了互补信息且门控网络过拟合。改为 sigmoid 门 + 拼接后 Macro-F1 达到 0.647，与拼接持平。旧版结果存档于 `outputs/iterations/v1_gated_sum/`，未混入最终结果。

### 5.3 类别加权损失

训练折的类计数为 positive 1910 / neutral 335 / negative 954。权重按 `w_c = (N / (3·n_c)) / mean(...)` 归一化到均值 1（训练集上约 positive 0.345、neutral 1.965、negative 0.690），用 `CrossEntropyLoss(weight=w)`。**权重只由训练部分计算**；验证集不参与权重估计。

### 5.4 数据划分（防重复文本泄漏）

用 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`，分组键为“小写化、压缩空白后的完整文本”。在 5 折中选与全训练类别分布最接近的一折作为验证：**训练 3199 / 验证 801**，验证集类别为 positive 478 / neutral 84 / negative 239；训练组与验证组的文本组重叠数为 **0**。所有模型、所有种子共用这一划分；种子（42、1337、2024）只改变头初始化与 batch 顺序。

### 5.5 训练与模型选择

- 融合头超参搜索：16 组候选（d=256、hidden∈{256,128}、dropout∈{0.2,0.4}、lr∈{1e-3,3e-4}、weight_decay∈{0.01,0.1}、cosine 60 epochs），在 seed 42 上按验证 Macro-F1 选最优：`hidden=128, dropout=0.2, lr=3e-4, weight_decay=0.1, epochs=60, batch=128, AdamW, grad_clip=1.0, cosine η_min=0.05·lr`。
- 主实验 5 模型 × 2 损失（CE / WCE）× 3 种子 = 30 次；每个 epoch 在验证集评估，保存验证 Macro-F1 最高 checkpoint（并列取更早 epoch）。**验证集同时用于调参/早停与报告，验证分数会略偏乐观**，这是本实验的局限之一。
- 测试集全程不参与调参/早停/类别权重计算。

### 5.6 测试集预测流程

1. 用全部 4000 条带标签数据（原训练 3199 + 原验证 801）重训 `gated + WCE`；
2. 重训轮数：在 3 个种子的验证曲线上逐 epoch 取平均 Macro-F1，选最高点对应的公共 epoch = **5**（scheduler 仍按 60 epochs 的 cosine 曲线运行到第 5 步，与验证时一致）；
3. 3 个种子（42、1337、2024）分别训练，测试集上平均三个种子的 softmax 概率后取 argmax；
4. `test_without_label.txt` 中 511 条 guid 顺序保持不变，只把 `null` 替换为 `positive / neutral / negative`，输出 `outputs/test_predictions.txt`。

测试集预测分布：positive 253（49.5%）、neutral 96（18.8%）、negative 162（31.7%）；三个种子各自预测分布与平均概率的分布见 `outputs/test_prediction_summary.json` 与 `outputs/test_probabilities.csv`。

---

## 6. 完整执行流程

以下命令均在项目根目录（`project5/`）执行，使用已激活的 Python 环境。

```powershell
# 0) 可选：把课程 project5.zip 解压到当前目录（确保 data/、train.txt、test_without_label.txt 就位）
#    Expand-Archive project5.zip -DestinationPath .

# 1) 数据审计（只读）
python scripts/audit_data.py

# 2) 下载冻结编码器权重（只需一次；已缓存会跳过）
python scripts/download_models.py

# 3) 提取冻结特征（缓存到 cache/，GPU 上分别约 6 s / 38 s）
python -m src.features --modality text  --model roberta-base                  --out cache/text_roberta-base.npz
python -m src.features --modality image --model openai/clip-vit-base-patch16 --out cache/image_clip-b16.npz

# 4) 融合头超参搜索（16 组 × seed 42，约 100 s；生成 outputs/best_config.json）
python -m src.tune

# 5) 主实验：5 模型 × 2 损失 × 3 种子（约 2.5 min；生成 outputs/runs/*、results_summary.*）
python -m src.experiments

# 6) 分析：集成诊断、门控统计、坏例、3 张图
python -m src.analyze

# 7) 全量重训 + 测试集预测（约 20 s）
python -m src.predict

# 8) 提交格式校验
python scripts/verify_submission.py
```

说明：

- 第 4 步 `src.tune` 会覆盖 `outputs/best_config.json`；本仓库已经保存了本次选中的配置，若只想复现当前结果，可直接从第 5 步开始。
- 第 5 步 `src.experiments` 默认复用已有 `outputs/runs/*.json|npz`；要完整重跑加 `--force`。
- 第 7 步会自动从 `outputs/runs/gated_wce_seed*.json` 的历史曲线计算公共重训轮数（本次为 5）；也可用 `--refit-epochs 5` 显式指定。
- 本机使用 `D:\ml-env\lab5\Scripts\python.exe` 作为 Python；通用环境直接用激活后的 `python` 即可。
- 如果从零重新下载模型，国内可先 `$env:HF_ENDPOINT="https://hf-mirror.com"`。

### 运行时间（本次实测）

| 步骤 | 用时 |
|---|---|
| 数据审计（含 4511 张图片校验） | 约 1 分钟内（磁盘 I/O 为主） |
| RoBERTa 特征提取 4511 条 | 5.6 s |
| CLIP 特征提取 4511 张图 | 38.3 s |
| 16 组超参搜索（seed 42） | 99.2 s |
| 30 次主实验 | 约 2.5 min |
| 全量重训 + 测试预测（3 seeds） | 约 20 s |

（RTX 4060 Laptop 8 GB，PyTorch 2.9.1+cu128；不含首次下载 2.7 GB PyTorch 与约 1 GB 模型权重的时间。）

---

## 7. 关键实验发现与讨论

1. **融合有效但增益主要来自“保留两路信息”，不是门控。** 两种单模态各有互补优势：在 WCE、3 种子平均概率下，验证集上“仅文本对/仅图像对”的样本为 135 / 136 条（共 801 条），两者都错 114 条；门控融合比任一单模态 Macro-F1 高约 4 pp。但门控融合 Macro-F1 64.73 与简单拼接 64.78 基本相等，无法证明门控的额外价值。
2. **门控权重饱和。** 平均 `g_text=0.906±0.022`，按真实类别：positive 0.905、neutral 0.920、negative 0.904；按文本单模态正确/错误：0.9066 / 0.9063（几乎一样）。门控几乎只是学到“整体更信文本”，没有真正按样本可靠性分配权重。原因可能是冻结特征下拼接已足够强、门控输入线性可分性太高、训练样本只有 3199 条；未来可尝试门控熵正则、模态 dropout、用单模态置信度/一致性作为门控输入，或在不平衡损失下专门训练门控。
3. **类别加权是把 Macro-F1 从 63 左右拉到 65 的关键。** 对门控融合，WCE 让 Neutral F1 41.18 → 46.64（+5.46 pp），Neg F1 64.42 → 66.57，但 Accuracy 73.03 → 72.53（-0.50 pp），Positive F1 81.73 → 80.99。对仅文本则几乎无变化（Macro-F1 59.87 → 59.84），说明加权只对会利用多模态信息的融合模型产生明显收益。
4. **门控融合的 3 种子概率平均诊断**：验证集 Accuracy 73.66%、Macro-F1 65.30%、Neutral F1 46.41%（拼接融合 WCE 的 3 种子平均为 73.28%、65.13%、45.41%）；这是集成诊断，不是主表的单模型均值。混淆矩阵（图 2）显示 Neutral 仍有 22 条被误判为 Positive、20 条误判为 Negative；中性/正负边界是主要瓶颈。
5. **错误类型（`outputs/bad_cases.csv` 共 211 条验证错例）**：主要是三类——(a) 中性 vs 正/负的标注边界模糊；(b) 反讽/否定/反语与常见词情感冲突（如“dejected”配“Valentine's Day”被判 positive）；(c) 文本是 URL/话题标签堆叠或新闻标题，单看文本几乎无情感信号，图像/上下文反而更关键。典型错例包括 guid 2070（真实 negative，融合预测 positive 0.976，文本与图像单模态都判 positive）、guid 4752（真实 positive，纯 URL 文本，融合预测 negative 0.975）等，详见 CSV。

### 局限

- 仅一个固定分组划分（801 条验证），且同一验证集用于早停与模型选择，报告的验证指标略偏乐观；未做 5 折交叉验证。
- 冻结编码器上限有限；没有微调 RoBERTa/CLIP，也没有尝试文本清洗、图像增强、OCR、CLIP 零样本/BLIP、Focal Loss、阈值校准等方向（在 8 页报告和本次时间内优先保证受控比较与可复现性）。
- 34 组重复文本标签冲突提示存在标注噪声；未做去噪或标签平滑。
- 门控权重接近饱和，结论仅适用于本数据/本特征/本训练预算；不能泛化为“门控融合一定无效”。

---

## 8. 参考的仓库、论文与工具

**预训练模型（Hugging Face）**

- `roberta-base`：Liu Y, Ott M, Goyal N, et al. RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692, 2019. https://huggingface.co/roberta-base
- `openai/clip-vit-base-patch16`：Radford A, Kim J W, Hallacy C, et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021. https://huggingface.co/openai/clip-vit-base-patch16

**方法/模型参考**

- Vaswani A, et al. Attention Is All You Need. NeurIPS, 2017.（Transformer）
- Devlin J, et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL, 2019.
- Li J, Li D, Savarese S, Hoi S. BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation. ICML, 2022.（仅调研，未使用）
- Lin T-Y, et al. Focal Loss for Dense Object Detection. ICCV, 2017.（仅调研，未使用）
- Arevalo J, Solorio T, Montes-y-Gómez M, González F A. Gated Multimodal Units for Information Fusion. ICLR Workshop, 2017.（门控融合思想来源）
- 课程提供的 `GloGNN` README 作为报告/仓库结构参考：https://github.com/RecklessRonan/GloGNN/blob/master/readme.md

**工具**

- PyTorch 2.9.1、Hugging Face Transformers 5.27.0、scikit-learn 1.9.0、Matplotlib 3.11.1、pandas 3.1.0、Pillow 13.0.0、NumPy 2.5.5。
- 本仓库代码为本次实验从零实现；参考了课程要求和上述论文/预训练模型，没有复制第三方仓库的实现代码。

---

## 9. 提交物与检查清单

- [x] 代码可执行、固定随机种子、数据划分/特征/权重/配置/每次运行日志可追溯
- [x] `requirements.txt` 完整
- [x] 完整详细 README（环境、结构、流程、参考）
- [x] 测试集预测文件 `outputs/test_predictions.txt`（511 行 + 表头；guid 顺序不变；标签仅三类；无 `null`）
- [x] 验证集结果、类别加权消融、门控诊断、坏例
- [x] 不提交原始数据文件（`.gitignore` 已忽略；提交 zip 需再次确认不含 `data/`、`train.txt`、`test_without_label.txt`）
- [x] 已上传公开 GitHub 仓库并在报告第一页填入地址：https://github.com/TinjiYDon/lab5-multimodal-sentiment
- [x] 最终 PDF 报告（由固定模板生成，7 页；见 `report/实验五报告.pdf`）

### 数据/结果完整性自检

```powershell
python scripts/verify_submission.py
```

会检查：测试预测行数/顺序/标签合法性、结果表与 JSON 一致、原始数据不在待提交包内（若指定 zip）等。
