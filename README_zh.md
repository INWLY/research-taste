<div align="center">

<img src="./assets/hero-banner.svg" alt="researcher-taste — 致敬何恺明研究方法论的第一性原理科研 Skill" width="100%" />

<p>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-2D3748.svg?style=flat-square" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Agent_Skill-SKILL.md-C44E52.svg?style=flat-square" alt="Agent Skill" />
  <img src="https://img.shields.io/badge/Research_Modes-4_On--Demand-2B6CB0.svg?style=flat-square" alt="4 种按需加载模式" />
  <img src="https://img.shields.io/badge/Python-3.9%2B-2A9D8F.svg?style=flat-square" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/Methodology-Kaiming_He_(2009–2026)-B45309.svg?style=flat-square" alt="方法论：何恺明" />
</p>

<p>
  <a href="./README.md">English</a> · <b>简体中文</b>
</p>

<p>
  一套以 <b>何恺明（Kaiming He）</b> 17 年代表作为黄金范本打造的 AI 科研 Agent Skill：<br/>
  从<b>发现并定义真问题</b>、<b>设计控制变量消融</b>、<b>绘制顶会级极简图表</b>到<b>撰写零浮夸科学论文</b>。
</p>

</div>

---

## 为什么做 `researcher-taste`？

大多数 AI 科研助手的默认习惯往往是“缝合式补丁”：动辄建议 *“模块 A + 模块 B + 模块 C”*，论文里塞满营销形容词（*“首次提出、颠覆性、无缝融合、显著超越所有 SOTA”*），画出来的图表花哨拥挤、信息密度低。

`researcher-taste` 把顶尖经验研究者的科研品味工程化为可执行的工作流与规范：

- **先重构问题，再堆架构。** 在写复杂模块之前，先用一张 2 曲线诊断图证伪流行误解，或用 2 维坐标系看清同期工作留下的结构性空位。
- **把消融当成“实验物理”。** 全文锚定单一灰底默认基准，每张子表只改变一个变量，扫描连续工作区间与尺度定律，并诚实披露失败边界。
- **高信息密度视觉 & 零浮夸写作。** 内置顶会配色与 Matplotlib 积木库、对称矢量概念图模板、`booktabs` 灰底多子表、15 行 PyTorch 伪代码与中英双语去浮夸词典。

> **适用范围与反教条校准：** 最适合经验驱动的 ML、CV、表征学习与生成模型研究。面对系统架构、底层算子或纯理论论文时，保留第一性诊断、公平对照与零浮夸文风，但不僵化要求“15 行伪代码”或“极简基线”。若只需常规语法润色，请使用轻量级校对工具。

---

## 六大“何氏问题定义算子”（2009–2026）

Mode 1 的每一条算子都脱胎于何恺明**放到同期竞争工作中**如何破局的真实切片（完整调研底稿见 [`research/kaiming-he-analysis.md`](./research/kaiming-he-analysis.md)）：

| 算子 | 核心动作 | 经典代表作 vs. 同期竞争工作 | 极简破局 |
| :--- | :--- | :--- | :--- |
| **1. 证伪归因** | 先用 1 张诊断图拍死领域内“人人都信但没人验证”的解释。 | **ResNet** *(2015)* vs. Highway Networks（直接仿 LSTM 加门控，未诊断退化根因）。 | 画出 20 vs. 56 层训练/测试误差，一击否定“过拟合” → 零参数恒等捷径 `F(x) + x`。 |
| **2. 统一抽象** | 把零碎技巧放进 2 维坐标系，暴露结构性空白象限。 | **MoCo** *(2019)* vs. SimCLR（TPU 大 batch）与 Memory Bank（旧特征不一致）。 | 抽象为**动态字典查询（大 × 一致）** → Queue + Momentum Encoder 落在右上空位。 |
| **3. 跨范式拆解** | 拒绝表面照搬，列出两个模态/领域在物理与信息密度上的 2–3 条差异。 | **MAE** *(2021)* vs. BEiT（将 BERT 离散词表机械翻译为 dVAE）。 | 针对高空间冗余与像素语义层级 → **75%** 高掩码 + 非对称编解码（提速 3×+）。 |
| **4. 剥洋葱解构** | 从高度复杂的 SOTA 管线逐层做减法，还原真正起作用的 1–2 个核心。 | **Deconstructing DDM / JiT** *(2024–2025)* vs. 潜空间 VAE + 预测噪声定式。 | 回归古典 DAE 与流形假说 → 朴素 ViT 直接在原始像素大 patch 上预测干净 `x`。 |
| **5. 外科手术解耦** | 用最小切口拆开被历史惯性错误绑死的两个子问题。 | **Mask R-CNN** *(2017)* vs. FCIS（类别与掩码耦合竞争 + RoIPool 取整量化）。 | 逐类二值 Sigmoid FCN + 零量化双线性 **RoIAlign**。 |
| **6. 故意朴素载体** | 刻意剥离工程 trick，让核心洞见成为唯一变量。 | **Focal Loss / RetinaNet** *(2017)* vs. 复杂二阶段检测框架。 | 朴素一阶段检测器 + `(1 - p_t)^γ` 证明**类别不平衡**才是本质瓶颈。 |

---

## 图表与模板画廊（三风格预设：`paper-serif` + `cvpr-pastel` + `kaiming-minimal`）

Mode 3 现已内置**三风格多引擎绘图体系**——涵盖 **`paper-serif`**（旗舰 STIX/Times 真 LaTeX 数学排版 + 莫兰迪色板 + 3D 悬浮神经几何，`paper_arch_kit.py` v2 与 `kaiming_plot_kit.py` v7）、**`cvpr-pastel`**（现代 CVPR 2025–2026 马卡龙柔色架构与编辑级结果图）以及 **`kaiming-minimal`**（经典何恺明极简红蓝诊断与 3D 张量），并强制执行 **5 项视觉自检闭环（生成 → `resvg_py` 栅格化 SVG → 看图检视 → 修碰撞/对齐 → 重渲染）**：

### 旗舰 `paper-serif` 模型架构与机制图（`paper_arch_kit.py --all`）

<p align="center">
  <img src="./assets/showcase_arch_sadl_mechanism.png" alt="paper_arch_kit.py 生成的 SADL 供需机制图与内嵌 2D 相图" width="100%" /><br/>
  <sub><b>SADL 供需机制图（<code>paper_arch_kit.py --demo</code>）</b> — 原生 STIX 衬线公式、无边框淡彩模块、堆叠特征切片、渐变潜变量柱、演化热力图、双重梯度截断符号（<code>--×-- sg</code> / <code>⊘</code>）及<b>实时内嵌 2D 相图</b>。</sub>
</p>

<p align="center">
  <img src="./assets/showcase_arch_wavelet_pipeline.png" alt="paper_arch_kit.py v2 生成的多阶段小波视频流水线图" width="100%" /><br/>
  <sub><b>多阶段小波视频流水线（<code>paper_arch_kit.py --more</code>）</b> — 虚线阶段分组栏、迷你波形、分布圆、等式胶囊与箭头连接器，全矢量 Matplotlib 输出。</sub>
</p>

<table>
  <tr>
    <th width="50%">循环流展开（Looped Flow Unrolling）</th>
    <th width="50%">SADL 总览框架图</th>
  </tr>
  <tr>
    <td align="center">
      <img src="./assets/showcase_arch_looped_flow.png" alt="paper_arch_kit.py 生成的循环流展开图" width="100%" /><br/>
      <sub>极细矢线与 STIX 数学符号呈现潜状态循环展开。</sub>
    </td>
    <td align="center">
      <img src="./assets/showcase_arch_sadl_overview.png" alt="paper_arch_kit.py v2 生成的 SADL 总览框架图" width="100%" /><br/>
      <sub>清晰标注 <code>× sg</code> 梯度截断支路的整体架构视图。</sub>
    </td>
  </tr>
</table>

### 莫兰迪表征几何与嵌入分布（`kaiming_plot_kit.py --embeddings`）

<p align="center">
  <img src="./assets/showcase_exp_pca_neural_geometry.png" alt="kaiming_plot_kit.py v7 生成的莫兰迪 PCA 双标图与 4 幅 3D 悬浮神经几何流形" width="100%" /><br/>
  <sub><b>莫兰迪 PCA 双标图与 3D 悬浮神经几何（<code>kaiming_plot_kit.py --neural-geometry</code>）</b> — 上行：玫瑰–鼠尾草与鼠尾草–云雾莫兰迪双标图（雾感径向 KDE 晕染、极细地形等高线、放射状载荷箭头及右侧窄长 <code>Density</code> 色条 + 图例）；下行：4 幅无边框 3D 悬浮流形（<code>SEMANTIC CLUSTERS</code>、<code>PERIODIC CYCLES</code>、<code>CONTINUOUS CURVE</code>、<code>TEMPORAL HELIX</code>），带柔和倾斜底面、环境光投影阴影与垂线连丝。<i>（示意性合成数据）</i></sub>
</p>

<p align="center">
  <img src="./assets/showcase_exp_tsne_umap.png" alt="kaiming_plot_kit.py v7 生成的 2×2 莫兰迪 t-SNE 与 UMAP 分布图" width="100%" /><br/>
  <sub><b>2×2 莫兰迪 t-SNE &amp; UMAP 套件（<code>kaiming_plot_kit.py --embeddings</code>）</b> — (a) 冻结基线混叠分布（冷灰雾底），(b) 对齐后紧凑簇（玫瑰雾底 + 质心菱形），(c) 跨域 Source（<code>●</code>）与 Target（<code>△</code>）同簇对齐，(d) 按预测熵 <i>H(y|x)</i> 着色的连续潜流形与虚线漂移轨迹。<i>（示意性合成数据）</i></sub>
</p>

### 学术实验与诊断图表套件（`kaiming_plot_kit.py --academic --more-academic`）

<p align="center">
  <img src="./assets/showcase_exp_scaling_ebr.png" alt="EBR 与 ACTUS 风格的对数缩放加速曲线、分组柱状图与误差堆叠分解" width="100%" /><br/>
  <sub><b>缩放加速与分解套件（<code>kaiming_plot_kit.py --academic</code>）</b> — 空心白芯标记、Logit 精度轴与横向加速箭头（<code>7×</code> / <code>345×</code>）、深蓝分组柱与 100% 横向堆叠误差分解。<i>（示意性合成数据）</i></sub>
</p>

<p align="center">
  <img src="./assets/showcase_exp_radial_multimodal.png" alt="环形极坐标多指标柱状图、莫兰迪 3D PCA 与断轴点须图" width="100%" /><br/>
  <sub><b>多模态评估套件（<code>kaiming_plot_kit.py --academic</code>）</b> — (a) 环形多指标极坐标柱状图与蓝色最优标示，(b) 莫兰迪 3D PCA 表征散点，(c) 断轴中位数 + 95% Bootstrap 置信区间点须图（含噪声底纹）。<i>（示意性合成数据）</i></sub>
</p>

<table>
  <tr>
    <th width="50%">理论子空间投影几何</th>
    <th width="50%">流式漂移告警与熵等高线</th>
  </tr>
  <tr>
    <td align="center">
      <img src="./assets/showcase_exp_theory_geometry.png" alt="kaiming_plot_kit.py v5 生成的理论子空间投影几何图" width="100%" /><br/>
      <sub><code>--more-academic</code>：切空间 / Jacobian 分量投影示意（示意数据）。</sub>
    </td>
    <td align="center">
      <img src="./assets/showcase_exp_streaming_diagnostics.png" alt="kaiming_plot_kit.py v5 生成的流式漂移告警与熵等高线诊断图" width="100%" /><br/>
      <sub><code>--more-academic</code>：Cramér–Rao 漂移追踪与共识熵等高线（示意数据）。</sub>
    </td>
  </tr>
</table>

### `cvpr-pastel` 与 `kaiming-minimal` 画廊

<p align="center">
  <img src="./assets/showcase_cvpr_architecture.png" alt="CVPR Pastel 风格预设 — 层级几何注入架构图（由 kaiming_diagram_kit.py v2 生成）" width="100%" /><br/>
  <sub><b><code>cvpr-pastel</code> 架构图引擎（<code>kaiming_diagram_kit.py --cvpr</code>）</b> — 柔色马卡龙虚线容器与跨平台软阴影、纵向渐变层条、纯矢量可训练/冻结/灯泡/机器人图标、平滑 S 曲线跨层注入、淡彩丝带箭头与虚线放大微电路插图。</sub>
</p>

<p align="center">
  <img src="./assets/showcase_cvpr_plots.png" alt="CVPR 编辑级三联图 — 雷达图、气泡前沿与主次对比柱状图（由 kaiming_plot_kit.py 生成）" width="100%" /><br/>
  <sub><b><code>cvpr-pastel</code> 结果图套件（<code>kaiming_plot_kit.py --cvpr</code>）</b> — (a) 多基准雷达图与顶点最高值标红，(b) 精度-延迟气泡前沿（浅蓝最优角 + 弧线趋势箭头 + 圆角胶囊标注），(c) 深海军蓝主柱 + 柔蓝基线 + 斜纹陶土消融柱。<i>（示意数据）</i></sub>
</p>

<p align="center">
  <img src="./assets/showcase_data_gallery.png" alt="kaiming_plot_kit.py v7 生成的 2×2 顶会数据可视化画廊" width="100%" /><br/>
  <sub><b>2×2 顶会数据可视化画廊（<code>kaiming_plot_kit.py --gallery</code>）</b> — (a) 多随机种子误差带 + 放大镜 Inset + 自动避让尾标，(b) 对数 FLOPs 扩展与 Pareto 前沿，(c) 单因素双向柱状消融差值图，(d) 分块余弦距离矩阵与等高色条。<i>（示意性合成数据）</i></sub>
</p>

<table>
  <tr>
    <th width="50%">3D 等轴测张量切片（GroupNorm）</th>
    <th width="50%">非对称编解码架构（MAE）</th>
  </tr>
  <tr>
    <td align="center">
      <img src="./assets/showcase_groupnorm_cubes.png" alt="kaiming_diagram_kit.py 生成的 GroupNorm 3D 等轴测张量切片图" width="100%" /><br/>
      <sub><code>kaiming_diagram_kit.py --demo</code>：纯 Python 四立方体 <code>(N, C, H, W)</code> 切片图。</sub>
    </td>
    <td align="center">
      <img src="./assets/showcase_mae_architecture.png" alt="kaiming_diagram_kit.py 生成的 MAE 非对称编解码架构图" width="100%" /><br/>
      <sub><code>kaiming_diagram_kit.py --demo</code>：斜纹掩码网格、可见 Token 与梯度截断回路。</sub>
    </td>
  </tr>
</table>

<table>
  <tr>
    <th width="50%">原型 1 · 破除迷思诊断图（Myth-Killer）</th>
    <th width="50%">算子 2 · 同期工作 2 维定位图</th>
  </tr>
  <tr>
    <td align="center">
      <img src="./assets/archetype1_myth_killer.png" alt="破除迷思诊断图（ResNet Fig. 1 风格示意曲线）" width="100%" /><br/>
      <sub><code>kaiming_plot_kit.py --demo</code>（示意曲线）。去上/右框线、白描边防遮挡直标、利落双向间距箭头。</sub>
    </td>
    <td align="center">
      <img src="./assets/positioning_2axis.png" alt="算子 2 示例：MoCo 同期工作 2 维定位图" width="100%" /><br/>
      <sub>将同期工作置于两个正交坐标轴上，使结构性空白象限一目了然。</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>更多内置模板（<code>conceptual_side_by_side.svg</code>、<code>tikz_diagram.tex</code>、<code>ablation_subtable.tex</code>、<code>results_delta_table.tex</code>、<code>algorithm_pytorch.tex</code>）</b></summary>

- **[`templates/conceptual_side_by_side.svg`](./.agents/skills/researcher-taste/templates/conceptual_side_by_side.svg)** — 可直接编辑的并排范式对比矢量模板，对称几何语言与 `// stop-grad` 标记。
- **[`templates/tikz_diagram.tex`](./.agents/skills/researcher-taste/templates/tikz_diagram.tex)** — 独立 LaTeX/TikZ 模板（残差跳连 + 动量截断分支），与 Python 引擎完全共用一套色板。
- **[`templates/ablation_subtable.tex`](./.agents/skills/researcher-taste/templates/ablation_subtable.tex)** — 基于 `booktabs` + `subcaption` + `colortbl` 的紧凑 3 列消融矩阵：零竖线、`\aboverulesep=0pt` / `\extrarowheight=1.5pt`、并列最优统一加粗、`gray!10` 默认行高亮。
- **[`templates/results_delta_table.tex`](./.agents/skills/researcher-taste/templates/results_delta_table.tex)** — 基于 `booktabs` + `colortbl` + `multirow` + `graphicx` 的零竖线配色差值主结果表：浅蓝 `\poscell` 正增益、浅红 `\negcell` 退化、灰色内联 95% 置信区间（`\ci{...}`）与旋转竖向分组表头。
- **[`templates/algorithm_pytorch.tex`](./.agents/skills/researcher-taste/templates/algorithm_pytorch.tex)** — 约 15 行 MoCo 风格 PyTorch 伪代码，右对齐注释并用与正文等字号的 `\codehl{...}` 高亮最核心的 1–3 行：

```python
q = f_q.forward(x_q)        # queries: NxC
k = f_k.forward(x_k)        # keys: NxC
k = k.detach()              # ← 核心高亮：截断 keys 梯度
...
f_k.params = m * f_k.params + (1 - m) * f_q.params  # ← 动量更新
```

</details>

---

## 效果对比：普通 AI 腔 vs. `researcher-taste`

| 环节 | 普通 AI 默认输出 | 使用 `researcher-taste` 后 |
| :--- | :--- | :--- |
| **选题与方案** | *“我们提出全新的 X-Net，无缝融合自适应注意力、多尺度融合与对比正则三大协同模块。”* | **直击单一瓶颈：** *“传统 RoIPool 两次取整引入像素错位（图 1 诊断）。将类别预测与掩码解耦并替换为双线性 RoIAlign，无需额外分支即可解决对齐误差。”* |
| **消融设计** | 零散的 `w/o A`、`w/o B`、`w/o C` 开关表，训练设置不完全一致。 | **单一灰底默认锚点**；扫描连续区间（比例、深度、尺度）并配合双探针（`ft` vs. `lin`），用三拍法解读（*问题 → 规律 → 机制*）。 |
| **中文写作去浮夸** | *“随着深度学习的蓬勃发展，本文首次提出一种颠覆性框架，显著超越所有现有 SOTA！”* | *“掩码建模在自然语言中已趋成熟，但在视觉中仍受限于空间冗余与解码目标。在同等算力下，掩码 75% 原始像素块可提速 3× 并提升 +X.X%（表 2）。”* |
| **绘图与制表** | 彩虹配色、遮挡曲线的大图例框、粗重网格线、带竖线的 Word 风格表格。 | 低饱和学术色板、去上/右框线、贴线直标、无竖线 `booktabs` 网格、默认导出矢量 `.pdf` / `.svg` 与 300-DPI `.png`。 |

---

## 架构设计：渐进式按需加载（Progressive Disclosure）

不会把一大坨冗长 Prompt 一次性塞满上下文。`SKILL.md` 充当轻量化路由入口，只按当前任务加载对应的规范、脚本或模板：

<p align="center">
  <img src="./assets/workflow-architecture.svg" alt="researcher-taste 渐进式按需加载架构图" width="100%" />
</p>

---

## 快速安装与使用

### 1. 在当前仓库直接使用
Skill 已按标准规范放置在 `.agents/skills/researcher-taste/` 下，打开仓库即可被 Antigravity 及支持 `.agents/skills` 的 Agent 自动发现。

### 2. 安装为全局 Skill（所有项目生效）

**Windows（PowerShell）：** *(先清理旧版，避免 `Copy-Item -Recurse` 发生目录嵌套)*
```powershell
git clone https://github.com/INWLY/researcher-taste-skill.git
cd researcher-taste-skill

# Antigravity 全局 Skill 目录
$dest = "$env:USERPROFILE\.gemini\config\skills\researcher-taste"
New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
Remove-Item -Recurse -Force $dest -ErrorAction SilentlyContinue
Copy-Item -Recurse .\.agents\skills\researcher-taste $dest

# 通用 ~/.agents/skills 目录（兼容 Codex / Claude Code / Cursor 等）
$dest2 = "$env:USERPROFILE\.agents\skills\researcher-taste"
New-Item -ItemType Directory -Force (Split-Path $dest2) | Out-Null
Remove-Item -Recurse -Force $dest2 -ErrorAction SilentlyContinue
Copy-Item -Recurse .\.agents\skills\researcher-taste $dest2
```

**macOS / Linux（bash）：**
```bash
git clone https://github.com/INWLY/researcher-taste-skill.git
cd researcher-taste-skill

mkdir -p ~/.gemini/config/skills
rm -rf ~/.gemini/config/skills/researcher-taste
cp -r .agents/skills/researcher-taste ~/.gemini/config/skills/researcher-taste

mkdir -p ~/.agents/skills
rm -rf ~/.agents/skills/researcher-taste
cp -r .agents/skills/researcher-taste ~/.agents/skills/researcher-taste
```

> 提示：`research/` 下的调研底稿仅供人类阅读，不需要复制到全局 Skill 目录，以保持运行时轻量。

### 3. 运行数据绘图与架构图引擎
```bash
# paper-serif 衬线数学架构与机制图引擎（v2：SADL、循环流、小波流水线）：
uv run --with matplotlib --with numpy .agents/skills/researcher-taste/scripts/paper_arch_kit.py --all --outdir ./demo_figs

# 科研数据图与莫兰迪几何套件（v7：支持 --demo、--gallery、--cvpr、--academic、--more-academic、--embeddings、--neural-geometry）：
uv run --with matplotlib --with numpy .agents/skills/researcher-taste/scripts/kaiming_plot_kit.py --all --outdir ./demo_figs

# 编程式 SVG 架构图引擎（v2：GroupNorm 3D 立方体 + MAE + CVPR 柔色架构图 -> SVG + 2× PNG）：
uv run --with resvg-py .agents/skills/researcher-taste/scripts/kaiming_diagram_kit.py --demo --outdir ./demo_figs
```

---

## 常用触发提示词

- **Mode 1 · 选题诊断：** *“用 `researcher-taste` 帮我诊断这个研究 idea，把它放进 4 篇同期工作组成的 2 维坐标系里，并设计第 1 页的最小诊断实验图。”*
- **Mode 2 · 消融设计：** *“帮我围绕一个默认锚点设计 `E0`–`E5` 消融实验矩阵，优先扫机制曲线而不是只做模块开关。”*
- **Mode 3 · 绘图与 LaTeX：** *“用 `kaiming_plot_kit.py` 把这组 CSV 数据画成单栏顶会风格图（直接贴线标注，导出 `.pdf` + `.png`），并配三段式英文 caption。”*
- **Mode 4 · 写作与审稿：** *“按 `researcher-taste` 标准给我的引言/课程论文做去浮夸润色，输出倒推提纲、论断-证据对照表，并按 8 项何氏审稿清单挑刺。”*

---

## 仓库结构

```text
researcher-taste-skill/
├── README.md                                  # 英文主说明与图文展示
├── README_zh.md                               # 中文说明与图文展示
├── LICENSE                                    # MIT 开源协议
├── assets/                                    # Banner、架构图与示例图表画廊
│   ├── hero-banner.svg
│   ├── workflow-architecture.svg
│   ├── showcase_arch_sadl_mechanism.png       # paper-serif SADL 机制图 + 实时内嵌相图
│   ├── showcase_arch_wavelet_pipeline.png     # paper-serif 多阶段小波流水线（波形/分布圆/胶囊）
│   ├── showcase_arch_looped_flow.png          # paper-serif 循环流展开图
│   ├── showcase_arch_sadl_overview.png        # paper-serif SADL 总览图（× sg 梯度截断）
│   ├── showcase_exp_pca_neural_geometry.png   # 莫兰迪 PCA 双标图 + 4 幅 3D 悬浮神经几何流形
│   ├── showcase_exp_tsne_umap.png             # 2×2 莫兰迪 t-SNE & UMAP 嵌入分布套件
│   ├── showcase_exp_scaling_ebr.png           # Logit 缩放加速曲线、分组柱与误差堆叠分解
│   ├── showcase_exp_radial_multimodal.png     # 环形极坐标多指标柱、莫兰迪 3D PCA 与断轴点须图
│   ├── showcase_exp_theory_geometry.png       # 理论子空间投影几何诊断图
│   ├── showcase_exp_streaming_diagnostics.png # 流式漂移告警与共识熵等高线诊断图
│   ├── showcase_cvpr_architecture.png / .svg  # CVPR 柔色架构图（软阴影、矢量图标、S 曲线、放大插图）
│   ├── showcase_cvpr_plots.png                # CVPR 三联结果图（雷达图、气泡前沿、深蓝主柱+斜纹消融柱）
│   ├── showcase_data_gallery.png              # 2×2 顶会数据画廊（误差带、Pareto、双向差值柱、矩阵）
│   ├── showcase_groupnorm_cubes.png / .svg    # 3D 等轴测 (N, C, H, W) 张量切片图
│   ├── showcase_mae_architecture.png / .svg   # 非对称编解码架构图
│   ├── archetype1_myth_killer.png
│   ├── archetype5_sweet_spot.png
│   └── positioning_2axis.png
├── research/
│   └── kaiming-he-analysis.md                 # 深度调研底稿：何恺明 8 篇代表作 × 同期工作全景解剖
└── .agents/skills/researcher-taste/           # 可直接安装的 Agent Skill 本体
    ├── SKILL.md                               # 主入口、范围校准与四模式路由
    ├── references/
    │   ├── problem-formulation.md             # 六大何氏算子、6 行选题表与 Taste 体检
    │   ├── ablation-and-experiments.md        # 单一默认锚点、尺度/迁移方案与三拍解读
    │   ├── visuals-and-tables.md              # 多引擎选择矩阵、设计 Token 与 5 项视觉自检闭环
    │   └── paper-writing.md                   # 写作结构模板、中英去浮夸词典与 8 项审稿清单
    ├── scripts/
    │   ├── paper_arch_kit.py                  # v2 STIX 衬线 Matplotlib 机制与流水线绘图引擎
    │   ├── kaiming_plot_kit.py                # v7 Matplotlib 数据、莫兰迪 PCA/t-SNE/UMAP 与 3D 几何引擎
    │   └── kaiming_diagram_kit.py             # v2 编程式 SVG 架构图引擎（3D 立方体、网格、梯形）
    └── templates/
        ├── conceptual_side_by_side.svg        # 原型 2 并排范式对比 SVG 模板
        ├── tikz_diagram.tex                   # 独立 LaTeX/TikZ 残差与 stop-grad 模板
        ├── ablation_subtable.tex              # 原型 4 booktabs + colortbl 灰底多子表模板
        ├── results_delta_table.tex            # 配色差值主结果表（内联 95% CI + 旋转分组表头）
        └── algorithm_pytorch.tex              # 原型 3 高亮核心行的 PyTorch 伪代码模板
```

---

## 定制与贡献

如果你想为自己的研究方向（如 LLM Agent、3D 视觉、具身智能、AI for Science）扩充案例库，欢迎在 `references/` 下补充该领域的同期对比切片，并在 `SKILL.md` 的 Mode 1 路由中添加引用。欢迎提 Issue / PR。

---

## 开源协议

基于 [MIT License](./LICENSE) 开源。
