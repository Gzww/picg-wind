# PICG-Wind: 基于物理信息增量校正与场景性能约束的风电超短期功率预测方法

**Ultra-Short-Term Wind Power Forecasting with Incremental Correction Using Physical Information and Scenario Performance Constraints**

> **双盲审稿匿名配套仓库声明 / Double-Blind Peer-Review Notice**  
> 本仓库为处于外审阶段论文的双盲匿名可复现性配套代码库（`Anonymous Authors, Under Review`）。全仓已严格剥离所有作者与机构标识，支持审稿人在本地环境一键运行数学不变量单元测试与四平面闭环仿真验证。  
> *This repository serves as the double-blind anonymous reproducibility package for a manuscript currently under peer review. All author and institutional identifiers have been removed.*

---

## 1. 核心架构概览 / Four-Plane Collaborative Architecture

针对已融合局地气象观测且参数锁定的存量超短期预测主干，在尖峰重尾风速分布下面临的**常态低通平滑偏置 / 平稳期气象湍流负迁移**与**高风险爬坡拐点反相过冲**双重矛盾，本软件包按论文**图3**的四平面架构实现端到端解耦治理：

```text
[Plane I : 多源因果输入与质控层 (Sec. 1.1 & Table 1)]
   G1 (出力惯性与周期) + G2~G6 (平流/风切变/转向/动能通量/湍流脉动) + 二值可信度掩码 M_t
          │
          ├──► [Plane II : 冻结基础预测与状态感知平面 (Sec. 2.1)]
          │       参数锁定安全锚点 p_A ∈ [0,1]、分层波动风险 (q_t, π_t^up)、观测质量 g_t^Q ≥ 0
          │
          ▼
[Plane III : 同构双树物理增量与三级条件采用平面 (Sec. 2.2–2.3, Eqs. 2–13)]
   同构时序树 c_t^T 与物理树 c_t^P ──► 反事实差分 I_phys = c_t^P - c_t^T (正交抵消共模树偏置)
   ──► 第一级 κ 幅值解收缩 ──► 第二级 |δ_t| ≤ d_max 非扩张限幅 ──► 第三级四维风险—方向双线性采用门
          ▲
          │ 离线率定最优 (η*, κ*, mode*, w*) 或空可行域三级回退 w* = 0
[Plane IV : 多时段复合基准仿射凸规划与分级安全回退平面 (Sec. 2.4–2.5, Eqs. 14–17)]
   固定外层离散配置后 p_{t+1|t}(w) = p_A + z_t^T w 严格仿射化 ──► 多时段 MSE/MAE 紧致凸可行域全局寻优
```

---

## 2. 论文章节、公式与代码模块逐一映射 / Manuscript-to-Code Mapping

审稿人可按以下映射表直接定位论文每一张表与每一条公式的代码实现：

| 论文章节 / 公式 (Manuscript Ref.) | 物理/数学内涵 (Formulation) | 代码模块路径 (Module & Function) |
| :--- | :--- | :--- |
| **第 1.1 节 & 表1** | `G1`～`G6` 六个因果特征子空间与可信度掩码定义（44 数值 + 22 掩码 = 66 维实例化） | `src/picg_wind/features/schema.py` (`feature_dictionary_dataframe`) |
| **第 1.1 节** | 单向历史滤子、连续 16 步恒值覆冰锁定顺序检测、湿空气风功率密度 $\frac{1}{2}\rho v^3$、训练期先验归一化 | `src/picg_wind/features/boundary_layer.py` (`build_causal_feature_frame`, `detect_causal_sensor_freeze`) |
| **第 1.2 节 & 式(1)** | 训练期锁定的第 90/95 分位爬坡场景划分 $(\tau_{90}, \tau_{95})$ 与同源配对相对改善率 $\mathrm{Imp}(\%)$ | `src/picg_wind/scenarios/quantile_regimes.py` (`fit_train_quantile_thresholds`, `paired_relative_improvement_pct`) |
| **第 2.1 节** | 参数锁定安全锚点输出契约 $(p_A, q_t, \pi_t^{\mathrm{up}}, g_t^Q)$ 与禁止未来标签泄漏校验 | `src/picg_wind/anchor/interface.py` (`AnchorForecastState`, `validate_anchor_state_frame`) |
| **第 2.2 节 & 式(2)—式(5)** | 同构时序/物理对偶梯度提升树、多尺度后向滑动统计量、反事实物理增量 $I_{\mathrm{phys}} = c_t^P - c_t^T$ 与融合候选 $c_t^\eta$ | `src/picg_wind/correction/twin_trees.py` (`CounterfactualTwinTrees`, `build_multiscale_origin_features`) |
| **第 2.3 节 & 式(6)—式(13)** | $\kappa$ 幅值解收缩、对称硬饱和限幅 $|\delta_t|\le d_{\max}$、三类相位方向模式 $u_t$、四维双线性得分 $s_t$ 与准入开关 $a_t$ | `src/picg_wind/correction/cascaded_gate.py` (`calibrate_candidate_amplitude`, `apply_cascaded_bilinear_gate`) |
| **第 2.4 节 & 式(14)** | 验证集分段嵌套、冻结锚点与既有修正下确界复合基准、多子时段三项非对称运行护栏 | `src/picg_wind/convex_solver/affine_program.py` (`GuardrailConfig`, `_build_guardrail_specs`) |
| **第 2.5 节 & 式(15)—式(17)** | 四维样本基向量 $\boldsymbol{z}_t$ 仿射归约、多起点 `SLSQP` 与 `CLARABEL` 内点法凸求解、三级零退化安全回退 | `src/picg_wind/convex_solver/affine_program.py` (`build_affine_basis_matrix`, `select_parameters_via_convex_program`, `verify_with_interior_point_solver`) |
| **第 3.1 节 & 表2—表5** | 循环移动块配对重采样 95% 置信区间及论文 6 座风电场聚合实验结果对照表 | `src/picg_wind/evaluation/metrics.py` (`circular_moving_block_bootstrap_ci`), `results/table2..table5*.csv` |

---

## 3. 30 秒快速验证指南 / 30-Second Reviewer Quickstart

本仓库仅依赖标准科学计算栈（`numpy`, `pandas`, `scipy`, `scikit-learn`, `pyyaml`, `pytest`），无需 GPU 或下载 GB 级原始数据即可在数秒内完成数学定理核验与四平面闭环仿真：

```bash
# 1. 以可编辑模式安装核心包 / Install package
pip install -e ".[dev]"

# 2. 运行数学性质与因果无泄漏单元测试 / Run mathematical & causal invariant unit tests
pytest

# 3. 运行四平面端到端合成锋面爬坡与传感器覆冰退化闭环演示 (~4s)
python examples/quickstart_synthetic_demo.py
```

单元测试集（`tests/`）自动验证以下核心命题：
1. **严格因果非前瞻性**（`test_causal_features.py`）：篡改 $t+1 \dots T$ 任意未来功率或气象观测，$t$ 时刻及之前的 66 维特征与掩码输出保持 $10^{-12}$ 级严格不变，连续恒值检测绝不回溯改写历史；
2. **非扩张有界性与仿射恒等式**（`test_counterfactual_and_gate.py`）：任意输入下恒满足 $|p_{t+1|t}-p_A| \le d_{\max}$、$p_{t+1|t} \in [0,1]$、观测失效时瞬时无损退回 $p_A$，且前向门控式（12）与仿射映射式（16）误差小于 $10^{-14}$；
3. **凸护栏达标与空可行域零退化兜底**（`test_affine_convex_solver.py`）：有效物理增量下严格满足常态改善 $\ge 0.5\%$ 护栏，对抗性噪声候选导致可行域为空时自动触发三级回退 $\boldsymbol{w}^*=\boldsymbol{0}$。

---

## 4. 审稿期分级开源说明 / Peer-Review Staged Release Policy

为兼顾外审期间的**算法白盒可验证性**、**第三方数据集版权合规**以及**在研后续工作的知识产权保护**，本仓库按以下两阶段分级开放：

- **当前已开放（审稿阶段 / Available Now for Peer Review）**
  - 论文核心贡献全套源码：`G1`～`G6` 大气边界层因果特征与质量掩码构造器（`features/`）、分位运行场景划分（`scenarios/`）、同构双树反事实物理增量提纯与三级双线性门控（`correction/`）、多时段复合基准仿射严格凸规划与三级回退求解器（`convex_solver/`）、循环移动块重采样统计检验（`evaluation/`）；
  - 全套方法超参数与六风场实验协议配置（`configs/`）、公开数据集获取与字段映射规范（`data/README.md`）；
  - 端到端合成数据可运行闭环示例（`examples/`）、数学性质单元测试（`tests/`）及论文 **`表2`～`表5`** 汇总基准结果（`results/`）。
- **论文正式录用后解锁（Released Upon Formal Acceptance）**
  - 多课题共用的底层物理融合 Transformer 基础主干与 12 种深度对比基准完整训练流水线脚本；
  - 6 座风电场 5 组随机初始化的冻结基础锚点模型权重文件（`.pt` / `.joblib`）与逐时刻测试期预测明细日志，实现全表逐位一键重算。

---

## 5. 引用格式 / Citation (Double-Blind Placeholder)

```bibtex
@article{anonymous2026picg,
  title   = {Ultra-Short-Term Wind Power Forecasting with Incremental Correction Using Physical Information and Scenario Performance Constraints},
  author  = {Anonymous Authors},
  journal = {Under Double-Blind Peer Review},
  year    = {2026}
}
```
