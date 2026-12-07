# 论文汇总实验结果表 / Aggregated Manuscript Benchmark Tables

本目录提供与论文第 3 章 **`表2`～`表5`** 一一对应的聚合实验统计与评测结果（5 次独立随机初始化均值及 3 d 循环移动块重采样显著性标记），便于审稿人快速核对各运行场景指标：

This directory provides aggregated benchmark results corresponding 1-to-1 with **Tables 2–5** in Section 3 of the manuscript (means across 5 independent initializations and 3-day circular moving-block bootstrap significance flags):

- `table2_farm_scenarios.csv` — **表2**: 六座风电场装机容量、训练期爬坡分位阈值与测试期运行场景统计特征 / Installed capacities, train-locked ramp thresholds, and test-period scenario shares across WF1–WF6.
- `table3_main_rmse_12methods.csv` — **表3**: 12 种预测方法在主测试风电场（WF1、WF2）四类运行场景下的标幺 RMSE 对比 / Per-unit test RMSE across 12 forecasting methods and four operational scenarios on WF1 & WF2.
- `table4_adoption_ablation.csv` — **表4**: 不同修正采用机制的验证可行次数与本文相对配对 RMSE 改善率 / Validation feasibility and paired RMSE improvements over alternative adoption mechanisms.
- `table5_generalization.csv` — **表5**: 跨季独立重训与四座未参与建模风电场（WF3～WF6，含测风严重缺测场站 WF5）零重调迁移结果 / Cross-seasonal retraining and zero-retuning cross-farm transfer generalization results.
