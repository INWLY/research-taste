<div align="center">

<img src="./assets/hero-banner.svg" alt="researcher-taste — 致敬何恺明研究方法论的第一性原理科研 Skill" width="100%" />

<p>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-2D3748.svg?style=flat-square" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Agent_Skill-SKILL.md-C44E52.svg?style=flat-square" alt="Agent Skill" />
  <img src="https://img.shields.io/badge/Research_Modes-6_On--Demand-2B6CB0.svg?style=flat-square" alt="6 种按需加载模式" />
  <img src="https://img.shields.io/badge/Python-3.9%2B-2A9D8F.svg?style=flat-square" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/Methodology-Kaiming_He_(2009–2026)-B45309.svg?style=flat-square" alt="方法论：何恺明" />
</p>

<p>
  <a href="./README.md">English</a> · <b>简体中文</b>
</p>

<p>
  以何恺明的研究方法为启发，从原始实验到可核查的论文主张。
</p>

</div>

---

## 可以从哪一步开始？

[researcher-taste](./.agents/skills/researcher-taste/SKILL.md) 面向经验型机器学习、计算机视觉、表征学习和生成模型研究。支持中英文，按当前问题选择入口，可以只要一个判断、一段摘要或一张图。

| 模式 | 手头的材料 | 希望得到的结果 |
|---|---|---|
| 0 | 日志、反常现象或失败实验 | 一个值得追的问题、竞争解释、低成本验证和停止条件 |
| 1 | 已有想法 | 最接近的先例、最强反例与剩余贡献 |
| 2 | 实验预算 | 公平对照、单因素效应或交互实验 |
| D | CSV 或 JSONL 记录 | 单位检查、排除原因、配对差值和不确定性 |
| 3 | 想用图表表达的发现 | 源码、图表和最终版面字号检查 |
| 4 | 草稿或互相冲突的结果 | 带图文引用的论文初稿、定向改写或审稿建议 |

**一个模拟案例。** 新分支比原基线高 7 个百分点。换成同 FLOPs 的加宽基线后，优势只剩 1 个百分点。分组看，白天高 4 个点，夜间低 11 个点。假设组内表现不变，夜间占比超过约 26.7% 就会翻转排名。下一步应检查样本构成，在新相机上复核，再判断能否主张跨相机泛化。

---

## 六大“何氏问题定义算子”（2009–2026）

Mode 1 的每一条算子都脱胎于何恺明**放到同期竞争工作中**如何破局的真实切片（完整调研底稿见 [`research/kaiming-he-analysis.md`](./research/kaiming-he-analysis.md)）：

| 算子 | 核心动作 | 经典代表作 vs. 同期竞争工作 | 极简破局 |
| :--- | :--- | :--- | :--- |
| **1. 证伪归因** | 找出两种解释预测不同的观测。 | **ResNet** 与深层普通网络 | 更深网络训练误差也升高，单靠泛化差距难以解释。 |
| **2. 统一抽象** | 提出可检验的比较维度，再寻找反例。 | **MoCo** 与大批量或记忆库方案 | 同时检查字典规模、特征一致性和维护成本。 |
| **3. 跨范式拆解** | 拒绝表面照搬，列出两个模态/领域在物理与信息密度上的 2–3 条差异。 | **MAE** *(2021)* vs. BEiT（将 BERT 离散词表机械翻译为 dVAE）。 | 针对高空间冗余与像素语义层级 → **75%** 高掩码 + 非对称编解码（提速 3×+）。 |
| **4. 剥洋葱解构** | 从高度复杂的 SOTA 管线逐层做减法，还原真正起作用的 1–2 个核心。 | **Deconstructing DDM / JiT** *(2024–2025)* vs. 潜空间 VAE + 预测噪声定式。 | 回归古典 DAE 与流形假说 → 朴素 ViT 直接在原始像素大 patch 上预测干净 `x`。 |
| **5. 外科手术解耦** | 用最小切口拆开被历史惯性错误绑死的两个子问题。 | **Mask R-CNN** *(2017)* vs. FCIS（类别与掩码耦合竞争 + RoIPool 取整量化）。 | 逐类二值 Sigmoid FCN + 零量化双线性 **RoIAlign**。 |
| **6. 朴素基线** | 固定其他条件，检验核心改动。 | **Focal Loss / RetinaNet** | 检验降低易分类样本权重对密集检测的影响。 |

---

## 写论文时默认同步出图

直接说“请根据项目中的模型代码和实验记录，写一篇英文论文初稿”即可。技能会查看代码、配置、已有图表和结果，把有证据支持的图嵌入正文，同时提供图注、引用和可复跑源码。只写方法章节时重点画模型图。仅润色、审稿、给提纲或明确只要文字时，会保持请求范围。缺少实验数据时只画已知机制，列明待补数据。

### 复杂模型框架图

先根据模型代码、配置或方法描述确定关键连接，再选取合适的布局。主图展示信息流，局部面板展开读者最需要理解的计算。写完整方法章节时会主动执行这一步。详见[复杂模型绘图指南](./.agents/skills/researcher-taste/references/complex-architecture.md)。

**分层注入。** 三组视觉特征分别在语言模型第 4、8、12 层之后注入。右侧展开查询、键值、门控和残差。星系图由解析函数合成。结构匹配的项目可以把 `--demo` 换成 `--config model.json`，提供 2–5 组层号和 1–4 张配准图像。

![视觉和语言双塔、分层注入、门控细节及图块对齐](./assets/layered_grounding.png)

**多尺度汇合。** 频谱、三个膨胀率的响应、权重和输出由同一次模拟前向计算产生。下方展示滤波过程、感受野和跨尺度归一化。示例没有训练权重。

![频域残差、并行膨胀滤波和尺度门控](./assets/temporal_pyramid.png)

**迭代反馈。** 第一轮的引导图返回第二轮，双竖线标记梯度截断。重建损失只作用于第二轮。下方拆开共享融合模块。特征平面表示结构，不包含预测数据。

![双路图像融合、反馈路径和互补门控](./assets/feedback_fusion.png)

从仓库根目录运行以下命令，生成 PDF、可编辑 SVG、300 dpi PNG 和记录节点及连线的 JSON。请使用新目录。工具会检查已注册的连线、汇合输入和排版后的字号，仍需对照实际模型核验图义。

```sh
uv run --with matplotlib --with numpy .agents/skills/researcher-taste/scripts/layered_grounding.py --demo --outdir demo_figs/complex
uv run --with matplotlib --with numpy .agents/skills/researcher-taste/scripts/temporal_pyramid.py --outdir demo_figs/complex
uv run --with matplotlib --with numpy .agents/skills/researcher-taste/scripts/feedback_fusion.py --outdir demo_figs/complex
```

### 一个多模态网络的框架图

![文本引导的定位网络，双编码器、残差路径、掩码头、训练分支及交叉注意力放大图](./assets/paper_fusion.png)

上方是双编码器和残差路径。下方拆开一个注意力头，标出查询、键和值的来源。雪花表示冻结，橙色虚线只在训练时使用。示意权重由合成向量计算。输出格子表示形状，未展示模型预测。

### 从动机到反例

以下三张图来自同一个模拟研究。固定屋顶区域、阈值和输入，先展示整体亮度变化带来的误报，再解释中位数校正，最后检验大面积变化会怎样影响结论。

![动机图，同一场景和色标对照误报](./assets/paper_motivation.png)

![模型图，双输入特征差及逐块决策放大](./assets/paper_model.png)

![实验图，偏移与覆盖率扫描和同一样本上的预测](./assets/paper_experiments.png)

在仓库根目录运行以下命令，使用新的输出目录。第二条命令生成三张图、配对模拟记录及可直接查看的 `paper.md` 和可编译的 `paper.tex`。所有示例均为合成数据，不能作为实际论文结果。更多布局见[论文配图指南](./.agents/skills/researcher-taste/references/paper-figures.md)。

```sh
uv run --with matplotlib --with numpy .agents/skills/researcher-taste/scripts/fusion_example.py --outdir demo_figs/fusion
uv run --with matplotlib --with numpy .agents/skills/researcher-taste/scripts/paper_example.py --outdir demo_figs/study
```

## 图表与模板画廊（三风格预设：`paper-serif` + `cvpr-pastel` + `kaiming-minimal`）

Mode 3 可选 `paper-serif`（STIX Mathtext）、`cvpr-pastel` 和 `kaiming-minimal`。以下画廊使用示意数据，复杂多面板图按宽版展示。论文排版时请拆分面板、检查实际字号并查看渲染结果。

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
  <sub><b>缩放与分解套件</b> — 以达到目标精度的最低已测成本比较。示例中 92% 精度下迭代数之比为 8×，99.75% 精度下计算量之比为 420×。数据为合成示意。</sub>
</p>

<p align="center">
  <img src="./assets/showcase_exp_radial_multimodal.png" alt="环形极坐标多指标柱状图、莫兰迪 3D PCA 与断轴点须图" width="100%" /><br/>
  <sub><b>多模态评估套件（<code>kaiming_plot_kit.py --academic</code>）</b> — (a) 环形多指标极坐标柱状图与蓝色最优标示，(b) 莫兰迪 3D PCA 表征散点，(c) 断轴中位数 + 示意区间点须图（含噪声底纹）。<i>（示意性合成数据）</i></sub>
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
| **消融设计** | 更换训练配置后直接比较方法。 | 固定配置估计单因素效应。若要讨论协同，补齐四个组合并检验交互。 |
| **论文写作** | “样本选择让模型学得更快。” | “本次训练从 10 小时缩至 7 小时。计入 5 小时打分后，首次运行共 12 小时。复用收益仍待测量。” |
| **绘图与制表** | 彩虹配色、遮挡曲线的大图例框、粗重网格线、带竖线的 Word 风格表格。 | 低饱和学术色板、去上/右框线、贴线直标、无竖线 `booktabs` 网格、默认导出矢量 `.pdf` / `.svg` 与 300-DPI `.png`。 |

---

## 架构设计：渐进式按需加载（Progressive Disclosure）

`SKILL.md` 按需引导加载相应的研究指南、脚本和模板。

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

### 4. 从原始记录复现一张配对差值图

在仓库根目录运行，输出目录须为空或尚未创建。[合成样例](./tests/fixtures/runs.csv) 有 3 对有效结果，差值为 +2、−1、+1 个百分点，平均 +0.67，样本标准差 1.53。另有一次失败和两条未配对记录，结论只适用于双方都成功的种子。

```sh
uv run --with matplotlib --with numpy .agents/skills/researcher-taste/scripts/paired_runs.py tests/fixtures/runs.csv --baseline Base --method Ours --metric acc --step 100 --split test --direction higher --plot --outdir demo_figs/paired
python .agents/skills/researcher-taste/scripts/check_svg.py demo_figs/paired/paired_01.svg --width 3.25
uv run --with matplotlib --with numpy python -m unittest discover -s tests -v
```

去掉 `--plot` 即可只用 Python 标准库整理数据。查看 `audit.csv`、`pairs.csv` 和 `summary.json`，核实原始行号、配对和排除原因。键冲突或缺少有效配对时会标记结果为暂定，并返回非零退出码。详见[输入规范](./.agents/skills/researcher-taste/references/data-analysis.md)和[科研判断复测题](./tests/behavior.md)。

---

## 常用触发提示词

- **Mode 0 · 发现问题**　“我只有这批失败日志。请找一个值得追的问题，先设计一次不用训练的检查，并说明什么结果会让你停下来。”
- **Mode 1 · 选题诊断**　“找最可能推翻这个创新点的先例，说明还剩什么可验证的问题。”
- **Mode D · 整理数据**　“按数据集和种子比较这两种方法。列出重复、失败与未配对行，画出每对的差值。”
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
│   ├── layered_grounding.png                  # 多层注入
│   ├── temporal_pyramid.png                   # 多尺度滤波
│   ├── feedback_fusion.png                    # 截断反馈
│   ├── paper_*.png                            # 模型图和整篇配图示例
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
├── tests/                                  # 自动化测试、合成数据和科研判断题
├── research/
│   └── kaiming-he-analysis.md                 # 深度调研底稿：何恺明 8 篇代表作 × 同期工作全景解剖
└── .agents/skills/researcher-taste/           # 可直接安装的 Agent Skill 本体
    ├── SKILL.md                               # 六种模式的入口
    ├── references/
    │   ├── exploration.md                    # 从异常出发寻找问题
    │   ├── problem-formulation.md            # 先例、反例与选题
    │   ├── ablation-and-experiments.md       # 对照、交互与预算
    │   ├── data-analysis.md                  # 分析设计与数据约定
    │   ├── complex-architecture.md           # 复杂模型构图与验证
    │   ├── paper-figures.md                  # 论文配图与模型拓扑
    │   ├── visuals-and-tables.md             # 图表选择和交付检查
    │   └── paper-writing.md                  # 研究叙事与审稿
    ├── scripts/
    │   ├── paired_runs.py                    # CSV / JSONL 配对审计与绘图
    │   ├── architecture.py                   # 组件、连线和打印字号检查
    │   ├── layered_grounding.py              # 可配置的双塔模型
    │   ├── temporal_pyramid.py               # 多尺度计算与示例图
    │   ├── feedback_fusion.py                # 迭代与互补门控
    │   ├── paper_canvas.py                   # 物理尺寸画布与出图检查
    │   ├── fusion_example.py                 # 多模态模型与机制放大图
    │   ├── paper_example.py                  # 模拟研究和图文稿件
    │   ├── check_svg.py                      # 印刷字号估算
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
