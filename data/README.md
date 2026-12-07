# 数据集获取与非前瞻因果预处理协议 / Public Dataset & Causal Protocol

## 1. 公开数据集来源 / Public Dataset Source

本研究采用公开的**国家电网可再生能源发电预测竞赛数据集**（6 座风电场，装机容量 36～200 MW，2019—2020 年 15 min 采样分辨率）。为遵守第三方公开数据集分发规范并控制代码仓库体积，本仓库不直接托管原始气象与功率观测文件，审稿人可通过论文文献 `[20]` 对应的官方公开渠道直接获取：

The experiments in this study use all six wind farms (36–200 MW, 2019–2020, 15-min resolution) from the public **State Grid Renewable Energy Generation Forecasting Competition Dataset**:

- **Reference**: Chen Y, Xu J. *Solar and wind power data from the Chinese State Grid Renewable Energy Generation Forecasting Competition*. **Scientific Data**, 2022, 9: 577.
- **Official DOI**: https://doi.org/10.1038/s41597-022-01696-6

---

## 2. 原始字段映射规范 / Canonical Column Schema

将各场站原始表格按 15 min 规则时间网格对齐后，映射为如下标准字段即可直接调用 `picg_wind.features.build_causal_feature_frame` 构建论文 **表1** 所示的 `G1`～`G6` 因果特征与 22 维可信度掩码（合计 44 + 22 = 66 维）：

After aligning raw station tables onto a regular 15-min `DatetimeIndex`, map columns to the canonical schema below and pass the `DataFrame` to `picg_wind.features.build_causal_feature_frame`:

| Canonical Column | Physical Meaning | Unit / Range | Quality-Control Rule (Causal at $t$) |
| :--- | :--- | :--- | :--- |
| `Power_MW` | 场站实测有功功率 / Measured active power | MW | $>1.05 P_{\mathrm{rated}}$ set to `NaN` (invalid); $<0$ clipped to `0`; **never interpolated or smoothed** |
| `WS_10`, `WS_30`, `WS_50`, `WS_Hub` | 多高度水平风速 / Multi-height wind speed | $\mathrm{m \cdot s^{-1}}$ | $<0$ or consecutive 16 identical steps marked invalid (`valid_WS_* = 0`) |
| `WD_10`, `WD_30`, `WD_50`, `WD_Hub` | 多高度风向 / Multi-height wind direction | deg $[0, 360]$ | Outside $[0, 360]$ or 16-step constant freeze marked invalid (`valid_WD_* = 0`) |
| `Temperature_C` | 气温 / Ambient temperature | $^\circ\mathrm{C}$ | Outside $[-80, 80]$ or 16-step freeze marked invalid |
| `Pressure_hPa` | 气压 / Barometric pressure | $\mathrm{hPa}$ | Outside $[500, 1150]$ or 16-step freeze marked invalid |
| `Humidity` | 相对湿度 / Relative humidity | $\%$ $[0, 100]$ | Outside $[0, 100]$ or 16-step freeze marked invalid |

---

## 3. 严格非前瞻因果准则 / Non-Anticipative Causal Guarantees

1. **单向历史滤子 / Past-only filtration**: 在任意发布时刻 $t$，滞后项、一步差分、滚动窗口均值/标准差及连续 16 步恒值锁定检测均仅使用 $\tau \le t$ 的观测记录，绝不回溯修改历史标记。
2. **目标真实性保护 / Untouched target series**: 缺失填补（训练集先验中位数）与标准化（训练集均值/标准差）仅作用于模型输入特征张量，预测目标 $p_{t+1}$ 与误差评估始终采用未插值、未平滑的原始标幺实测功率。
3. **训练期阈值锁定 / Train-locked thresholds**: 第 90、95 百分位爬坡阈值 $(\tau_{90}, \tau_{95})$ 仅由训练集有效相邻差分样本拟合，并在验证集与测试集保持严格固定。
