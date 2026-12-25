<div align="center">

<img src="./assets/hero-banner.svg" width="100%" alt="research-taste — 面向经验型 ML/AI 研究的第一性原理科研 Skill" />

<p>
  <a href="./README.md">English</a> · <b>简体中文</b>
  · <a href="#快速安装与使用">快速开始</a>
  · <a href="https://github.com/INWLY/research-figure">配套技能：research-figure</a>
  · <a href="./LICENSE">MIT</a>
</p>

</div>

从反常日志中发现问题，用公平对照实验检验解释，审计原始 CSV/JSONL 记录，并写出克制、严谨、零浮夸的实证论文。

**`research-taste`** 融合了 **何恺明（Kaiming He）的研究方法论** 与 **Princeton University · Zhuang Liu Lab 的 [`writing-guide`](https://github.com/zlab-princeton-internal/writing-guide)**（CC BY 4.0）。

> **需要顶会级科研绘图、复杂模型框架图、Matplotlib 绘图库或零竖线 LaTeX 三线表？** 全部绘图与制表能力已拆分到独立配套仓库 **[`INWLY/research-figure`](https://github.com/INWLY/research-figure)** — 两个 Skill 既可独立安装使用，也能在撰写论文时自动协同。

---

## 模式与入口

[`research-taste`](./.agents/skills/research-taste/SKILL.md) 面向经验型机器学习、计算机视觉、表征学习和生成模型研究，支持中英文，按手头问题按需加载：

| 模式 | 手头的材料 | 希望得到的结果 |
| :--- | :--- | :--- |
| **0 · 探索发现** | 日志、反常现象或失败实验 | 值得追的问题、竞争解释、低成本检验与停止条件 |
| **1 · 问题定义** | 已有想法 | 最接近的先例、最强反例与剩余可验证贡献 |
| **2 · 实验与消融** | 有限实验预算 | 公平对照、交互实验、核心证据与失败样例 |
| **D · 数据审计** | CSV 或 JSONL 记录 | 独立单位检查、排除原因、配对差值与出图 |
| **4 · 写作与审稿** | 草稿、引用、附录或冲突结果 | 读者优先论文稿、引用/版面体检或审稿意见 |
| **3 · 绘图与制表** | 配套 [`INWLY/research-figure`](https://github.com/INWLY/research-figure) | 矢量 PDF、模型架构图、无竖线三线表与印刷检查 |

**一个模拟案例。** 新分支比原基线高 7 个百分点；换成同 FLOPs 的加宽基线后，优势只剩 1 个百分点。分组看，白天高 4 个点，夜间低 11 个点。假设组内表现不变，夜间占比超过约 26.7% 就会翻转排名。下一步应检查样本构成并在新相机上复核，再判断能否主张跨相机泛化。

---

## 六大“何氏问题定义算子”（2009–2026）

Mode 1 脱胎于何恺明**放到同期竞争工作中**如何破局的真实切片（完整调研底稿见 [`research/kaiming-he-analysis.md`](./research/kaiming-he-analysis.md)）：

| 算子 | 核心动作 | 经典代表作 vs. 同期竞争工作 | 极简破局 |
| :--- | :--- | :--- | :--- |
| **1. 证伪归因** | 找出两种解释预测不同的观测。 | **ResNet** 与深层普通网络 | 更深网络训练误差也升高，单靠泛化差距难以解释。 |
| **2. 统一抽象** | 提出可检验的比较维度，再寻找反例。 | **MoCo** 与大批量或记忆库方案 | 同时检查字典规模、特征一致性和维护成本。 |
| **3. 跨范式拆解** | 拒绝表面照搬，列出物理与信息密度差异。 | **MAE** *(2021)* vs. BEiT | 空间冗余与像素语义 → **75%** 高掩码 + 非对称编解码。 |
| **4. 剥洋葱解构** | 从复杂管线逐层做减法，直到性能崩塌。 | **Deconstructing DDM / JiT** *(2024–2025)* | 回归古典 DAE 与流形假说 → 直接预测干净 `x`。 |
| **5. 外科手术解耦** | 用最小切口拆开被错误绑死的子问题。 | **Mask R-CNN** *(2017)* vs. FCIS | 逐类二值 Sigmoid FCN + 零量化双线性 **RoIAlign**。 |
| **6. 朴素基线** | 固定其他条件，在最简载体上检验核心改动。 | **Focal Loss / RetinaNet** | 检验降低易分类样本权重对密集检测的影响。 |

<table>
  <tr>
    <th width="50%">算子 1 · 破除迷思诊断图（Myth-Killer）</th>
    <th width="50%">算子 2 · 同期工作 2 维定位图</th>
  </tr>
  <tr>
    <td align="center">
      <img src="./assets/archetype1_myth_killer.png" alt="破除迷思诊断图（ResNet Fig. 1 风格示意曲线）" width="100%" /><br/>
      <sub>示意曲线：训练误差与测试误差同步升高，直接挑战“过拟合”归因。</sub>
    </td>
    <td align="center">
      <img src="./assets/positioning_2axis.png" alt="算子 2 示例：MoCo 同期工作 2 维定位图" width="100%" /><br/>
      <sub>将同期工作置于正交坐标轴，帮助定位假设性空白并回到原始文献核实。</sub>
    </td>
  </tr>
</table>

---

## 写作规范（何氏文风 + Princeton zlab `writing-guide`）

Mode 4（`references/writing-prose.md`、`review-checklist.md`、`latex-and-submission.md`）融合何恺明零浮夸实证文风与 Princeton Zhuang Liu Lab `writing-guide` 实用准则：

- **读者优先**：开篇建立真实冲突/张力；少造新词（通常 ≤1 个）；用 2–3 句明确写出核心贡献；不夸大结论。
- **结构与篇幅**：单段单一要点（单栏 5–8 行 / 双栏 ≤14 行）；摘要 <18 行；引言不放方法细节；Related Work 默认放 Conclusion 前（2–4 段 `\paragraph{}`）；禁用 `\subsubsection` 与单子节；Conclusion 须超越摘要；补充失败样例与局限性。
- **语言与格式**：删冗余词、禁用自夸词与 AI 套话（`novel`、`delve`、`underscore`）及缩写词（`isn't`）、统一一般现在时、句首大小写（sentence case）、克制破折号与加粗、合理精度（`81.2%` 而非 `81.23%`），内置中英去浮夸词典。
- **排版、引用与附录**：去孤行/寡段（`microtype`）、核验每条参考文献（优先会议版 `@inproceedings`、4 字母缩写、去页码卷号、规范 `\citet`/`\citep`）、附录与正文同标准（`\section*{\Large Appendix}`），附带常用 LaTeX 导言区宏包片段。

| 环节 | 普通 AI 默认输出 | 使用 `research-taste` 后 |
| :--- | :--- | :--- |
| **选题与方案** | *“我们提出全新的 X-Net，无缝融合三大协同模块。”* | **直击单一瓶颈：** 先做受控诊断隔离失效根因，再决定最小改动。 |
| **消融设计** | 更换训练配置后直接比较方法。 | 固定配置估计单因素效应；谈协同则补齐四格交互；主体实验聚焦核心论点。 |
| **论文写作** | “样本选择让模型学得更快。” | “本次训练从 10 h 缩至 7 h；计入 5 h 打分后首跑共 12 h，复用收益待验证。” |

---

## 架构设计

每次请求仅按需加载对应指南；图表绘制与表格模板交由独立配套仓库 **[`INWLY/research-figure`](https://github.com/INWLY/research-figure)** 处理：

<p align="center">
  <img src="./assets/workflow-architecture.svg" alt="双 Skill 架构图：research-taste 与 research-figure" width="100%" />
</p>

---

## 快速安装与使用

### 1. 全局安装 `research-taste`（按需搭配 `research-figure`）

**Windows（PowerShell）：**
```powershell
git clone https://github.com/INWLY/research-taste.git
cd research-taste

foreach ($base in @("$env:USERPROFILE\.gemini\config\skills", "$env:USERPROFILE\.agents\skills")) {
  $dest = Join-Path $base "research-taste"
  New-Item -ItemType Directory -Force $base | Out-Null
  Remove-Item -Recurse -Force $dest -ErrorAction SilentlyContinue
  Copy-Item -Recurse .\.agents\skills\research-taste $dest
}
```

**macOS / Linux（bash）：**
```bash
git clone https://github.com/INWLY/research-taste.git
cd research-taste

mkdir -p ~/.gemini/config/skills ~/.agents/skills
rm -rf ~/.gemini/config/skills/research-taste ~/.agents/skills/research-taste
cp -r .agents/skills/research-taste ~/.gemini/config/skills/research-taste
cp -r .agents/skills/research-taste ~/.agents/skills/research-taste
```

如需绘图、复杂模型架构图与无竖线 LaTeX 表格模板，请同步安装 **[`INWLY/research-figure`](https://github.com/INWLY/research-figure)**。

> 提示：`research/` 下的调研底稿仅供人类阅读，无需复制到全局 Skill 目录。

### 2. 从原始记录复现配对差值图（100% 独立运行）

在仓库根目录运行，输出目录须为空或尚未创建。[合成样例](./tests/fixtures/runs.csv)含 3 对有效结果（+2、−1、+1 pp；均值 +0.67 pp，样本标准差 1.53 pp）、1 次失败与 2 条未配对记录。

```sh
uv run --with matplotlib --with numpy .agents/skills/research-taste/scripts/paired_runs.py tests/fixtures/runs.csv --baseline Base --method Ours --metric acc --step 100 --split test --direction higher --plot --outdir demo_figs/paired
uv run --with matplotlib --with numpy python -m unittest discover -s tests -v
```

去掉 `--plot` 即可仅用 Python 标准库运行审计。详见 [`references/data-analysis.md`](./.agents/skills/research-taste/references/data-analysis.md) 与 [`tests/behavior.md`](./tests/behavior.md)。

---

## 常用触发提示词

- **Mode 0 · 发现问题：** “我只有这批失败日志。请找一个值得追的问题，先设计一次不用训练的检查，并说明什么结果会让你停下来。”
- **Mode 1 · 选题诊断：** “找最可能推翻这个创新点的先例，说明还剩什么可验证的问题。”
- **Mode 2 · 消融设计：** “围绕单一默认锚点设计 `E0`–`E5` 消融矩阵，优先扫机制曲线并纳入失败样例。”
- **Mode D · 整理数据：** “按数据集和种子比较这两种方法。列出重复、失败与未配对行，画出每对差值。”
- **Mode 4 · 写作与审稿：** “按 `research-taste` 审查我的论文：去浮夸、核查段落长度、引用规范与附录结构，指出缺口。”

---

## 仓库结构

```text
research-taste/
├── README.md                                  # 英文说明
├── README_zh.md                               # 中文说明
├── LICENSE                                    # MIT 开源协议
├── assets/
│   ├── hero-banner.svg
│   ├── workflow-architecture.svg
│   ├── archetype1_myth_killer.png
│   └── positioning_2axis.png
├── tests/
│   ├── fixtures/runs.csv
│   ├── behavior.md                            # 科研判断复测题
│   └── test_evidence.py                       # paired_runs.py 独立回归测试
├── research/
│   └── kaiming-he-analysis.md                 # 深度调研底稿：何恺明 8 篇代表作 × 同期工作
└── .agents/skills/research-taste/           # 可直接安装的 Agent Skill 本体
    ├── SKILL.md                               # 精简路由入口（Modes 0、1、2、D、4a–4c）与协同规则
    ├── references/
    │   ├── exploration.md                     # 从异常出发寻找问题
    │   ├── problem-formulation.md             # 先例、反例与六大何氏算子
    │   ├── ablation-and-experiments.md        # 对照、交互、预算与失败样例
    │   ├── data-analysis.md                   # 分析设计与 paired_runs.py 约定
    │   ├── writing-prose.md                   # 叙事选型、章节结构与中英去浮夸
    │   ├── review-checklist.md                # 8 项何氏对抗审稿清单与证据核对
    │   └── latex-and-submission.md            # 引用清洗、附录、版面与导言区宏
    └── scripts/
        └── paired_runs.py                     # 独立 CSV / JSONL 配对审计与绘图
```

---

## 致谢与参考来源

- 经验研究方法论灵感来自 **何恺明（Kaiming He）** 2009–2026 年代表作，详见 [`research/kaiming-he-analysis.md`](./research/kaiming-he-analysis.md)。
- 论文写作、结构、引用、附录、排版与投稿规范部分融合自 **Princeton University · Zhuang Liu Lab**：[`zlab-princeton-internal/writing-guide`](https://github.com/zlab-princeton-internal/writing-guide)（CC BY 4.0）。
- 配套绘图、复杂模型架构图与无竖线 LaTeX 表格技能：**[`INWLY/research-figure`](https://github.com/INWLY/research-figure)**。

## 开源协议

基于 [MIT License](./LICENSE) 开源。
