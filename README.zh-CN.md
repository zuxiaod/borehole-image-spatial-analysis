# 钻孔窥视图像空间分析

本仓库保存论文手稿中使用的算法和分析代码，用于将煤岩钻孔窥视图像中的人工标注转换为整孔深度坐标，并进行距离、断面位置、深度分辨率和敏感性分析。

仓库只发布代码，不发布论文手稿、Word 文件、原始 JPG 图像、人工标注源文件或派生结果 CSV。运行代码时，需要在本地准备相应的源数据。

## 代码结构

- `src/borehole_analysis/core.py`：核心算法，包括区间排序与合并、区间并集长度、共同深度窗口裁剪、覆盖率指标、深度占用率、描述性 percentile bootstrap、区间形态指标和 leave-one-out 工具。
- `analysis/extract_annotations.py`：将 Word 中嵌入的图像段与原始 JPG 文件匹配，读取红色矩形人工标注，并依据图像深度刻度换算为连续钻孔深度区间。
- `analysis/analyze_and_plot_stage4.py`：主分析和图件脚本，生成距离剖面、孔位热图、深度占用矩阵和孔位轨迹等结果。
- `analysis/extra_figures_stage4.py`：生成距离分布、近场/远场比较、断面位置排序、区间形态和空间异质性图件。
- `analysis/stage4_sensitivity_analysis.py`：执行 0-7 m 共同观测窗口和 40、50、60、100 m 候选断点敏感性分析。
- `scripts/reproduce_tables.py`：使用本地 CSV 输入重新生成表格级结果。
- `tests/test_core.py`：核心算法的单元测试。

## 方法摘要

### 1. 深度坐标映射

对第 `k` 个图像段，设顶部深度为 `s_k`、底部深度为 `e_k`、图像高度为 `H_k`，图像纵坐标 `y` 对应的钻孔深度为：

```text
d(y) = s_k + (y / H_k) * (e_k - s_k)
```

每个矩形标注的上下边界分别映射到深度轴。跨图像段的标注在连续深度轴上合并，图像段本身不作为统计边界。

### 2. 人工标注可见区间覆盖率

对一孔内所有映射区间进行排序，并合并重叠或直接相邻的区间。设有效观测孔深为 `L`，合并后的标注区间为 `[a_j, b_j]`，覆盖率定义为：

```text
C = length(union_j [a_j, b_j]) / L * 100%
```

统计单位是一整孔，即一个“超前距离 × 断面位置”观测单元。每孔的三个连续图像段只是技术分段，不是三个独立重复样本。

### 3. 深度占用率

将 0-10.15 m 深度划分为 0.05 m 网格。只有当某孔的有效深度达到该网格上边界时，该孔才进入该网格的分母；只要人工标注区间与网格相交，就计为该孔在该网格存在标注：

```text
P(r, k) = N_damaged(r, k) / N_observable(r, k)
```

没有可观测钻孔的网格记为缺失值，不记为零。

### 4. 描述性重采样

每个距离包含 5 个整孔观测值。代码使用固定随机种子 `20260818` 进行有放回重采样，并取 2.5% 和 97.5% 分位数作为描述性 percentile bootstrap 区间。这些区间用于表示当前 5 个断面位置组成下的变异，不是来自独立总体的确认性置信区间。

近场定义为 10-50 m，远场定义为 100-300 m，60 m 作为探索性候选过渡位置，不纳入两组。近场/远场差异同时按整孔层面和距离簇层面重采样。

### 5. 共同窗口和候选断点

为检查有效孔深不一致的影响，将全部钻孔裁剪到共同的 0-7 m 窗口，并以 7 m 作为统一分母。进一步计算 40、50、60 和 100 m 候选断点两侧的描述性均值差，不选择唯一最优断点，也不执行变点显著性检验。

## 本地运行

建议使用 Python 3.10 或更高版本：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
pytest -q
```

提取脚本默认从仓库上级目录寻找源文件。为避免把源数据放入代码仓库，也可以通过环境变量指定本地路径：

```powershell
$env:BOREHOLE_SOURCE_ROOT = "D:\你的源数据目录"
$env:BOREHOLE_DOCX = "D:\你的源数据目录\11512辅运巷沿空段窥视展开图.docx"
$env:BOREHOLE_OUTPUT_DIR = "D:\你的结果目录\analysis"
python analysis\extract_annotations.py
```

随后可运行：

```powershell
python analysis\stage4_sensitivity_analysis.py
python analysis\analyze_and_plot_stage4.py
python analysis\extra_figures_stage4.py
```

## 解释边界

该指标描述的是钻孔壁深度轴上被人工标注的可见区间比例，不等同于应力、裂隙体积、连通性、强度或承载力。研究数据来自单一巷道，人工标注也未进行盲法复标和读者间一致性检验，因此结果应作为可追溯的空间描述和后续监测选点依据，而不是普适性的力学边界。
