r"""Build the Lab 5 report from the course template WITHOUT changing its styles.

Only text content, table cell text, and figures are replaced/inserted; the
template's styles, fonts, sizes, margins, header/footer and page setup stay
exactly as in report/template.docx.

Run with the Python that has python-docx installed (system Python on this PC):
    python scripts/build_report.py --github-url "https://github.com/TinjiYDon/lab5-multimodal-sentiment"
Outputs:
    ../提交_10245501470/实验五报告.docx
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.table import Table
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = ROOT / "report" / "template.docx"
DEFAULT_OUT = ROOT.parent / "提交_10245501470" / "实验五报告.docx"
FIG = ROOT / "outputs" / "figures"


def _first_rpr(p: Paragraph):
    for r in p.runs:
        if r._r.rPr is not None:
            return copy.deepcopy(r._r.rPr)
    return None


def set_paragraph_text(p: Paragraph, text: str) -> None:
    """Replace all paragraph content while keeping pPr and the first run's rPr."""
    rpr = _first_rpr(p)
    for child in list(p._p):
        if child.tag != qn("w:pPr"):
            p._p.remove(child)
    run = p.add_run(text)
    if rpr is not None:
        run._r.insert(0, rpr)


def new_paragraph(doc: Document, text: str, style: str = "Body Text") -> Paragraph:
    p = doc.add_paragraph(text, style=style)
    return p


def insert_after(anchor_element, element) -> None:
    anchor_element.addnext(element)


def append_para(doc: Document, anchor: Paragraph, text: str, style: str = "Body Text") -> Paragraph:
    p = new_paragraph(doc, text, style)
    insert_after(anchor._p, p._p)
    return p


def make_figure_table(template_tbl_el, doc: Document, image_path: Path, width_in: float):
    tbl_el = copy.deepcopy(template_tbl_el)
    tbl = Table(tbl_el, doc._body)
    cell = tbl.cell(0, 0)
    p = cell.paragraphs[0]
    for child in list(p._p):
        if child.tag != qn("w:pPr"):
            p._p.remove(child)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(image_path), width=Inches(width_in))
    return tbl_el


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=str(DEFAULT_TEMPLATE))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--github-url", default="https://github.com/TinjiYDon/lab5-multimodal-sentiment")
    args = ap.parse_args()

    doc = Document(args.template)
    # ---- locate template paragraphs by their unique placeholder text ----
    def norm(s: str) -> str:
        return " ".join(s.replace("\xa0", " ").split())

    def find(text: str) -> Paragraph:
        hits = [p for p in doc.paragraphs if norm(p.text) == norm(text)]
        if len(hits) != 1:
            raise AssertionError(f"expected exactly one paragraph {text!r}, got {len(hits)}")
        return hits[0]

    title = find("实验报告标题")
    purpose_lead = find("本实验旨在理解相关算法的基本原理，并通过实际编程验证其有效性。")
    purpose_items = [find(t) for t in [
        "理解算法的核心思想及数学原理。",
        "掌握模型训练和评估的基本流程。",
        "分析不同实验设置对模型性能的影响。",
    ]]
    env_lead = find("本实验的软硬件环境如下：")
    env_items = [find(t) for t in [
        "操作系统：Ubuntu 22.04", "编程语言：Python 3.11", "深度学习框架：PyTorch", "GPU：NVIDIA A100",
    ]]
    p18 = find("给定训练数据集：")
    p20 = find("其中  表示输入样本， 表示对应的标签。")
    p21 = find("我们的目标是学习参数为  的模型 ，使其能够准确预测输出。")
    p24 = find("模型通过最小化经验风险进行训练：")
    p26 = find("其中  表示损失函数。")
    p31 = find("首先对数据集进行预处理，包括数据清洗、格式转换以及训练集和测试集划分。")
    p34 = find("以下展示一个简单的训练过程：")
    p40 = find("不同方法的实验结果如表 1 所示。")
    caption1 = find("表 1　不同方法的性能比较")
    p43 = find("从实验结果可以看出，所提出的方法在 Accuracy 和 F1 两项指标上均取得了提升。")
    p46 = find("图 1 展示了实验结果的示意图。")
    caption_fig = find("图 1　实验结果可视化")
    p52 = find("通过上述实验，我们观察到以下现象：")
    disc_items = [find(t) for t in [
        "模型性能与训练设置存在一定关联。", "不同方法在性能和计算效率上存在差异。", "当前实验仍存在一定局限性。",
    ]]
    p58 = find("本实验完成了模型的实现、训练及性能评估，验证了相关方法的有效性。")
    p59 = find("未来可以进一步研究不同超参数、训练策略及数据规模对模型性能的影响。")
    ref_first = find("[1] Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need. NeurIPS, 2017.")

    # ---------- title / info table ----------
    set_paragraph_text(title, "多模态情感分析实验报告")
    info = doc.tables[0]
    info.cell(0, 1).paragraphs[0].runs[0].text = "当代人工智能"
    info.cell(0, 3).paragraphs[0].runs[0].text = "实验五：多模态情感分析"
    info.cell(1, 1).paragraphs[0].runs[0].text = "唐竟涵"
    info.cell(1, 3).paragraphs[0].runs[0].text = "10245501470"

    # GitHub line directly after the info table (first page requirement)
    gh = new_paragraph(doc, f"GitHub 仓库：{args.github_url}", style="Body Text")
    insert_after(info._tbl, gh._p)

    # ---------- 1 实验目的 ----------
    set_paragraph_text(purpose_lead,
        "本实验面向社交媒体图文配对数据，设计并实现一个多模态情感三分类模型：输入一条文本和一张图片，"
        "预测 positive、neutral、negative 标签；自行划分验证集、调整超参数，并输出测试集预测。")
    for p, t in zip(purpose_items, [
        "理解多模态表示与融合（特征级拼接、决策级分数平均、门控融合）的原理，能独立实现图文双塔与融合分类头。",
        "掌握类别不平衡场景下的实验方法：固定数据划分、控制变量、多随机种子、Macro-F1 与逐类指标、消融分析。",
        "能从数据与实现问题出发定位错误（混合编码、重复文本泄漏、框架接口变化），并用实验证据讨论模型优势与局限。",
    ]):
        set_paragraph_text(p, t)

    # ---------- 2 实验环境 ----------
    for p, t in zip(env_items, [
        "操作系统：Windows 11 专业版 64 位；CPU：AMD Ryzen 7 7840H（8 核 16 线程），内存 23.2 GB",
        "GPU：NVIDIA GeForce RTX 4060 Laptop，8 GB 显存",
        "编程语言与框架：Python 3.12.10、PyTorch 2.9.1+cu128、Transformers 5.27.0、scikit-learn 1.9.0",
        "预训练模型：roberta-base（文本，冻结）、openai/clip-vit-base-patch16（图像，冻结）",
    ]):
        set_paragraph_text(p, t)

    # ---------- 3 实验原理 ----------
    set_paragraph_text(p20,
        "其中 x_i=(t_i, v_i) 表示第 i 个图文对（t_i 为文本，v_i 为图像），"
        "y_i∈{positive, neutral, negative} 为情感标签，N=4000；训练/验证划分为 3199/801 条，"
        "另有 511 条无标签测试样本只用于最终预测。")
    set_paragraph_text(p21,
        "设文本编码器为 f_t、图像编码器为 f_v，第 i 个样本得到 h_i^t=f_t(t_i)、h_i^v=f_v(v_i)；"
        "融合分类头以两者为输入输出三类概率 p_θ(y|x_i)。评价同时采用 Accuracy 与 Macro-F1："
        "后者对三类 F1 等权平均，避免占比约 59.7% 的 positive 掩盖仅占 10.5% 的 neutral 的失败。")
    set_paragraph_text(p26,
        "其中 ℓ 为交叉熵损失，θ 为可训练的融合头参数（两个编码器冻结）。类别加权版本对类别 c 的样本损失乘权重 w_c："
        "CE_w = -(1/N) Σ_i w_{y_i} log p_θ(y_i|x_i)，w_c 取训练集类别频率的倒数并归一化到均值 1"
        "（positive 0.345、neutral 1.965、negative 0.690）。该加权提高少数类 neutral 的梯度占比，"
        "代价是 Accuracy 与 Macro-F1 之间可能出现取舍。")

    # ---------- 4 实验方法 / 4.1 数据处理 ----------
    set_paragraph_text(p31,
        "数据集共 4869 对图文（guid 命名）；train.txt 提供 4000 条带标签训练样本"
        "（positive 2388、negative 1193、neutral 419），test_without_label.txt 提供 511 条待预测样本"
        "（标签均为 null）；其余 358 对图文未被两个清单引用，本实验未使用。所有 4511 张被引用图片均通过 "
        "PIL 校验，宽中位数 600、高中位数 452。")
    a = append_para(doc, p31,
        "文本是社交媒体风格（中位长度 91 字符，最多 140 字符）：训练集中 2029 条含 hashtag、2178 条含 @、"
        "957 条含 URL、1635 条以 RT 开头、945 条含非 ASCII 字符，716 条含截断省略号。原始 txt 存在混合编码："
        "4869 个文件中 1131 个不是合法 UTF-8（1128 个 GB18030、2 个 CP1252、1 个 Latin-1），直接用 UTF-8 "
        "读取会抛出 UnicodeDecodeError。我们按 UTF-8 → GB18030 → CP1252 → Latin-1 逐文件严格解码，所有文件均成功"
        "且不使用替换字符；主实验保留解码后的原始文本，不做删词或改写。图像按 CLIPImageProcessor 统一为 224×224 中心裁剪。")
    b = append_para(doc, a,
        "为防止同一文本同时出现在训练与验证集，先统计重复：训练集有 122 个重复文本组（269 行），其中 34 组文本"
        "完全相同但标签不同（提示标注噪声）。采用 StratifiedGroupKFold（5 折，随机种子 42，分组键为小写化并压缩空白后"
        "的完整文本），选类别分布最接近全训练的一折作为验证集：训练 3199 条、验证 801 条（验证集 positive 478、"
        "neutral 84、negative 239），两组文本组重叠为 0。所有模型、所有随机种子共用该划分；测试集不参与任何统计、"
        "调参或早停。")

    # ---------- 4.2 模型实现 ----------
    set_paragraph_text(p34,
        "模型由冻结编码器与轻量融合头组成。文本编码器 RoBERTa-base 取最后一层 [CLS] 向量与注意力掩码均值池化向量"
        "拼接为 1536 维；图像编码器 CLIP ViT-B/16 取投影后的 image_embeds（512 维）与最后一层 CLS（768 维）拼接为 "
        "1280 维。两个模态分别经 Linear(→256)-LayerNorm-GELU-Dropout(0.2) 投影到 256 维，再按五种方式融合："
        "仅文本、仅图像、晚期分数平均、特征拼接、门控融合（Ours）。门控融合用线性门 g=sigmoid(W_g[z_t;z_i]) "
        "逐样本加权后拼接 [g_t z_t; g_i z_i]，再送入隐藏宽度 128 的 MLP 分类头；融合头约 0.79 M 参数。")
    code_p = find("以下展示一个简单的训练过程：") if False else None
    # The Source Code paragraph is identified by its style (its text is long).
    code_paras = [p for p in doc.paragraphs if p.style.name == "Source Code"]
    assert len(code_paras) == 1
    set_paragraph_text(code_paras[0],
        "# src/models.py (simplified): gated fusion head\n"
        "z_t = self.proj_t(h_t)              # [B, 256]\n"
        "z_i = self.proj_i(h_i)              # [B, 256]\n"
        "g = torch.sigmoid(self.gate(\n"
        "    torch.cat([z_t, z_i], dim=-1)))  # [B, 2]\n"
        "fused = torch.cat(\n"
        "    [g[:, 0:1] * z_t, g[:, 1:2] * z_i], dim=-1)\n"
        "logits = self.head(fused)\n"
        "# src/engine.py: class-weighted loss on the training fold\n"
        "w = class_weights(y_train)           # mean(w) = 1\n"
        "criterion = nn.CrossEntropyLoss(weight=w)")
    c = append_para(doc, code_paras[0],
        "训练使用 AdamW（lr=3×10^-4、weight_decay=0.1、dropout=0.2、batch=128、梯度裁剪 1.0、cosine 退火 60 epoch，"
        "最低学习率为初始的 5%）。融合头 d=256、hidden=128 等超参由 16 组候选在种子 42 上按验证 Macro-F1 选出；"
        "主实验为 5 种融合方式 × 2 种损失（普通 CE / 类别加权 WCE）× 3 个随机种子（42、1337、2024），共 30 次。"
        "每个 epoch 在验证集评估，保留 Macro-F1 最高 checkpoint；表中为 3 种子均值±标准差（%）。验证集同时用于选参/早停，"
        "因此验证分数略偏乐观。")
    d = append_para(doc, c,
        "实现问题与解决：（1）混合编码导致读取崩溃——按上文逐文件回退解码，并在 scripts/audit_data.py 中统计核验。"
        "（2）随机划分会让重复文本跨训练/验证泄漏——改用分组分层划分，重复文本同组、两组重叠为 0。"
        "（3）Transformers 5.27 的 CLIPVisionModelWithProjection 输出不再带 pooler_output，取 out.pooler_output 报 "
        "AttributeError——改为取 last_hidden_state[:,0] 作为 CLS 向量，并与 image_embeds 拼接。"
        "（4）第一版门控用 softmax(MLP([z_t;z_i])) 加权求和，验证 Macro-F1 只有约 0.60，明显低于拼接；改为线性 "
        "sigmoid 门 + 保留两路向量的门控拼接后升到 0.647，但只与拼接打平（见结果与讨论）。"
        "（5）sklearn log_loss 因 float32 概率和略偏 1 报 warning——在计算指标前转 float64 并归一化。")
    e = append_para(doc, d,
        "测试集预测：用全部 4000 条带标签数据重训门控融合 + WCE，重训轮数取 3 个种子验证 Macro-F1 曲线均值最高点"
        "（第 5 epoch，scheduler 仍按 60 epoch cosine 运行）；3 个种子分别训练后在测试集上平均 softmax 概率取 argmax。"
        "输出 511 条预测，positive/neutral/negative 分别为 253/96/162 条（49.5%/18.8%/31.7%）。")

    # ---------- 5.1 定量结果 ----------
    set_paragraph_text(p40,
        "表 1 给出加权交叉熵下三种核心设置的验证结果（3 种子均值，%）；普通 CE 与其余融合方式的完整结果在表后说明。")
    set_paragraph_text(caption1, "表 1　加权交叉熵下的验证集结果（3 种子均值，F1 为 Macro-F1）")
    results_tbl = doc.tables[1]
    rows = [
        ("仅文本", "69.04", "59.84"),
        ("仅图像", "68.25", "60.64"),
        ("门控融合", "72.53", "64.73"),
    ]
    for ri, (m, acc, f1) in enumerate(rows, start=1):
        cells = results_tbl.rows[ri].cells
        for ci, val in enumerate((m, acc, f1)):
            para = cells[ci].paragraphs[0]
            if para.runs:
                para.runs[0].text = val
                for extra in para.runs[1:]:
                    extra._r.getparent().remove(extra._r)
            else:
                para.add_run(val)

    set_paragraph_text(p43,
        "门控融合（加权 CE）取得 Accuracy 72.53±1.11%、Macro-F1 64.73±0.64%。相比最佳单模态（仅图像：68.25±1.08%、"
        "60.64±0.19%），Accuracy 提升 4.28 个百分点、Macro-F1 提升 4.09 个百分点；仅文本为 69.04±1.32%、59.84±0.83%。"
        "完整对照中，普通 CE 下特征拼接为 73.28±0.45%、63.73±1.16%，晚期分数平均为 72.91±1.23%、62.67±0.37%，"
        "门控融合为 73.03±0.62%、62.45±0.46%；加权 CE 下特征拼接为 72.45±1.38%、64.78±0.98%，晚期平均为 "
        "71.41±1.19%、63.81±0.39%，门控融合为 72.53±1.11%、64.73±0.64%。")
    r2 = append_para(doc, p43,
        "类别加权消融（Macro-F1，普通 CE → 加权 CE）：仅文本 59.87→59.84（几乎不变），仅图像 60.17→60.64（+0.47 pp），"
        "特征拼接 63.73→64.78（+1.05 pp），门控融合 62.45→64.73（+2.28 pp）。对门控融合，加权使 Neutral F1 从 "
        "41.18±0.59 升到 46.64±1.57（+5.46 pp）、Negative F1 从 64.42±1.36 升到 66.57±0.53，但 Accuracy 从 "
        "73.03±0.62 降到 72.53±1.11（-0.50 pp），Positive F1 从 81.73±0.66 降到 80.99±1.05。"
        "可见类别加权主要改善少数类与宏平均，存在准确率取舍。")
    r3 = append_para(doc, r2,
        "关键结论：门控融合与最简单的特征拼接 Macro-F1 仅差 0.05 个百分点（64.73 vs 64.78），远小于种子标准差"
        "（0.6–1.0 个百分点），即两者在本验证集上打平，没有证据表明门控优于拼接；门控融合只在 Accuracy 均值上略高 "
        "0.08 个百分点（72.53 vs 72.45），同样可视为持平。多模态融合相对最佳单模态的 Macro-F1 增益约 4.1 个百分点，"
        "是更可靠的结论。")

    # ---------- 5.2 可视化分析 ----------
    set_paragraph_text(p46,
        "图 1 左侧对比了各融合方式在两种损失下的 Macro-F1，右侧给出门控融合（加权 CE）的验证集混淆矩阵（3 种子平均概率）。")

    # existing placeholder table -> figure 1
    set_paragraph_text(caption_fig, "图 1　验证集结果：Macro-F1 对比（左）与门控融合混淆矩阵（右）")
    # Replace the placeholder box with a normal centered picture paragraph.
    # (LibreOffice clips inline pictures inside the template's fixed-height 1x1
    # table cell, so keeping the border table would hide the actual chart.)
    tbl = doc.tables[2]
    fig_p = doc.add_paragraph()
    fig_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    # Normal style in the template has a fixed line height, which clips inline
    # pictures to one text line. Use single (auto-height) spacing for this
    # picture-only paragraph; no font/style definition is changed.
    fig_p.paragraph_format.line_spacing = 1.0
    fig_p.paragraph_format.space_before = Pt(6)
    fig_p.paragraph_format.space_after = Pt(3)
    # RGB (no alpha channel): LibreOffice's DOCX->PDF path can drop RGBA plot content.
    fig_p.add_run().add_picture(str(FIG / "report_summary_rgb.png"), width=Inches(5.5))
    caption_fig._p.addprevious(fig_p._p)
    tbl._tbl.getparent().remove(tbl._tbl)

    # analysis text after figures
    a2 = append_para(doc, caption_fig,
        "由右图混淆矩阵（3 种子平均概率诊断，非主表的单模型均值）可见：Positive 478 条中 386 条正确、32 条误判为 Neutral、"
        "60 条误判为 Negative；Neutral 84 条中仅 42 条正确（22 条误判 Positive、20 条误判 Negative）；Negative 239 条中 "
        "162 条正确。整体 Accuracy 73.66%、Macro-F1 65.30%；拼接融合加权 CE 的 3 种子平均概率为 73.28%、65.13%，"
        "门控仍只是略高，不能作为显著优于拼接的证据。Neutral 的召回率约 50%，是主要短板。")
    a3 = append_para(doc, a2,
        "门控权重统计显示门控几乎饱和在文本侧：g_text 均值 0.906、标准差 0.022（范围 0.679–0.950），真实类别 "
        "positive/neutral/negative 的均值分别为 0.905/0.920/0.904；文本单模态判对与判错的样本 g_text 均值分别为 "
        "0.9066 与 0.9063，相关系数 r=0.007。门控并未学到“文本不可靠时多信图像”的样本级自适应，基本退化为近固定的文本偏置。")
    a4 = append_para(doc, a3,
        "互补性分析（加权 CE、3 种子平均概率）：仅文本 Accuracy 68.79%、仅图像 68.91%；801 条验证样本中两种单模态"
        "都正确 416 条、仅文本正确 135 条、仅图像正确 136 条、都错 114 条。门控融合判对 590 条，其中在“都错”中救回 "
        "16 条；在仅文本正确的 135 条中判对 55 条，在仅图像正确的 136 条中判对 114 条，说明融合能利用部分互补信息，"
        "但利用并不对称，仍有改进空间。")

    # ---------- 6 讨论 ----------
    for p, t in zip(disc_items, [
        "多模态融合有效，但简单拼接已是强基线：加权 CE 下拼接/门控的 Macro-F1 为 64.78/64.73，比最佳单模态 60.64 "
        "高约 4.1 pp；门控没有带来统计意义上的额外增益，不能把增益归因于门控。",
        "门控自适应不足：g_text 均值 0.906±0.022，与文本正确性几乎无关（r=0.007）；门控退化为近固定文本偏置。"
        "可能原因是冻结特征下简单拼接已很强、样本级门控训练信号弱、训练集仅 3199 条；未来可尝试门控熵正则、模态 "
        "dropout、单模态置信度/一致性作为门控输入或更细粒度的跨模态注意力。",
        "类别不平衡需单独处理：neutral 仅占 10.5%，加权 CE 使门控 Neutral F1 41.18→46.64、Macro-F1 62.45→64.73，"
        "但 Accuracy 73.03→72.53；报告此类任务应同时报 Accuracy、Macro-F1 和逐类 F1，避免只报 Accuracy 的乐观结论。",
    ]):
        set_paragraph_text(p, t)
    lim = append_para(doc, disc_items[-1],
        "局限与错误分析：验证集只有 801 条且同一验证集用于调参与早停，验证分数略偏乐观，未做交叉验证；仅使用单一分组划分"
        "和 3 个种子。错误分析（outputs/bad_cases.csv 共 211 条门控+WCE 集成错例）显示主要错误类型为：中性/正负边界模糊"
        "（如中性样本被高置信判为 positive）；反讽、否定或词面情感冲突（如 guid 2070 文本含“dejected”却因 Valentine's Day、"
        "husband 等词被判 positive，真实 negative，融合概率 0.976）；以及文本仅为 URL/标签或新闻标题、文本信号很弱"
        "（如 guid 4752 文本仅两个短链接，真实 positive 被判 negative 0.975）。此外，34 组重复文本存在冲突标签，提示"
        "标注噪声。未来可做文本清洗/hashtag 分词、图像增强、OCR、CLIP 零样本/BLIP、Focal Loss、阈值校准与多折交叉验证；"
        "本文优先保证受控比较和可复现性，未展开这些方向。")

    # ---------- 7 实验总结 ----------
    set_paragraph_text(p58,
        "本实验完成了多模态情感分析的数据审计、冻结 RoBERTa-base/CLIP ViT-B/16 特征提取、五种融合头实现、16 组超参搜索、"
        "5×2×3 主实验与门控分析，并生成测试集预测。加权交叉熵下门控融合在验证集取得 Accuracy 72.53±1.11%、"
        "Macro-F1 64.73±0.64%，较最佳单模态 Macro-F1 提升约 4.1 pp，验证了多模态互补性的价值。")
    set_paragraph_text(p59,
        "但实验也给出诚实的负结果：门控权重饱和、门控融合与简单特征拼接打平（Macro-F1 64.73 vs 64.78，差异远小于"
        "种子波动），不能宣称门控自适应带来了额外收益；类别加权以少量 Accuracy 换取 Neutral F1/Macro-F1 的明显提升。"
        "后续可围绕真正样本级可靠的门控、预训练编码器微调、数据清洗与增强、以及多折交叉验证开展改进。")

    # ---------- references: replace first, append others with same style ----------
    refs = [
        "[1] Liu Y, Ott M, Goyal N, et al. RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692, 2019.",
        "[2] Radford A, Kim J W, Hallacy C, et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021.",
        "[3] Arevalo J, Solorio T, Montes-y-Gómez M, González F A. Gated Multimodal Units for Information Fusion. ICLR Workshop, 2017.",
        "[4] Lin T-Y, Goyal P, Girshick R, He K, Dollár P. Focal Loss for Dense Object Detection. ICCV, 2017.",
        "[5] Li J, Li D, Savarese S, Hoi S. BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation. ICML, 2022.",
        "[6] Wolf T, Debut L, Sanh V, et al. Transformers: State-of-the-Art Natural Language Processing. EMNLP 2020 (demo).",
    ]
    set_paragraph_text(ref_first, refs[0])
    ref_anchor = ref_first
    for ref in refs[1:]:
        new_p = copy.deepcopy(ref_first._p)
        # clean content but keep pPr / rPr from the first reference paragraph
        for child in list(new_p):
            if child.tag != qn("w:pPr"):
                new_p.remove(child)
        ref_anchor._p.addnext(new_p)
        rp = Paragraph(new_p, doc._body)
        # reuse the first run's rPr by creating the paragraph with same style, then adding run
        run = rp.add_run(ref)
        # copy run formatting from the original first reference's first run
        rpr = _first_rpr(ref_first)
        if rpr is not None:
            run._r.insert(0, rpr)
        ref_anchor = rp

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    print("saved report ->", out)


if __name__ == "__main__":
    main()
