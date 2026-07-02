# HIV Treatment Optimization with Neural ODE & Reinforcement Learning

**🏆 认证杯小美赛 B题 — 全国第一名 (2025)**

> 基于 Neural ODE（神经常微分方程）和强化学习的 HIV 长期治疗策略优化模型。

---

## 📋 项目概述

本项目针对 **HIV 长期治疗策略优化问题**，提出了一套融合物理先验知识、Neural ODE、因果推断和强化学习的端到端解决方案：

1. **Task 1** — 构建单周治疗质量代函数，量化评估每次治疗决策的即时效果
2. **Task 2** — 在 60 周的治疗周期内，比较不同策略的长期疗效

### 核心创新

| 模块 | 方法 |
|------|------|
| **动力学建模** | 混合物理先验 Neural ODE（V7）→ 纯物理 35 参数模型（V10） |
| **因果推断** | IPW（逆概率加权）估计药物因果效应 |
| **策略优化** | Policy Gradient 强化学习（REINFORCE） |
| **药物建模** | 22 种具体药物独立效力 + 10 个类别间交互效应 |

---

## 🏗️ 项目结构

```
HIV-Treatment-Optimization/
├── src/
│   ├── DrugFusion_ODE.py      # V10 最终模型：22种具体药效 + 10交互效应 (35参数)
│   ├── NeuralODE_RL.py         # V7 混合 Neural ODE + RL 模型
│   └── core.py                 # V1 初始基线模型
├── notebooks/
│   ├── data_visualize.ipynb    # 数据探索与可视化
│   ├── task1.ipynb             # Task 1 分析
│   └── model1.ipynb            # 初始模型实验
├── paper/                      # 竞赛论文 (LaTeX)
│   ├── mcmthesis.tex           # 论文主文件
│   ├── mcmthesis.cls           # LaTeX 模板
│   ├── ref.bib                 # 参考文献
│   ├── code/                   # 论文附带的 MATLAB/Python 代码
│   └── figures/                # 论文图表
├── docs/
│   ├── hiv_modeling_doc.md     # 建模技术文档
│   └── 变量名字.md             # 变量命名参考
├── models/
│   ├── best_hiv_model.pth      # 训练好的最佳模型权重
│   └── model1_params.json      # 模型参数配置
├── patient_plots/              # 样本患者轨迹图
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🧬 方法论

### V10 最终模型 (DrugFusion_ODE.py)

**纯物理模型 + 22 个具体药物效力参数 + 10 个交互效应 = 35 个可学习参数**

**动力学方程：**
```
dV/dt  = k1 · (1 - drug_effect) · V - k2 · CD4 · V
dCD4/dt = k3 · CD4 · (1 - V / V_max)
```

**药物效力建模：**
- 5 个药物类别，每类包含多种具体药物
- Base Drug Combo: FTC+TDF, 3TC+ABC, FTC+TAF, DRV+FTC+TDF, FTC+RTV+TDF, Other
- Comp. INI: DTG, RAL, EVG, Not Applied
- Comp. NNRTI: NVP, EFV, RPV, Not Applied
- Extra PI: DRV, RTV, LPV, RTV2, ATV, Not Applied
- Extra pk-En: False, True
- 类别间交互效应通过 10 个参数捕捉药物协同/拮抗

### V7 混合模型 (NeuralODE_RL.py)
- 物理方程 + 神经网络残差修正
- 可学习的动力学参数 (k1, k2, k3)
- 神经网络自动学习数据中未建模的复杂动态

### 强化学习 (Policy Gradient)
- 状态空间: [logVL, CD4]
- 动作空间: 药物组合离散选择
- 奖励函数: CD4 提升 + VL 抑制 - 波动惩罚 - 药物负担 - 换药惩罚
- 算法: REINFORCE with baseline

---

## 🚀 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/<your-username>/HIV-Treatment-Optimization.git
cd HIV-Treatment-Optimization

# 2. 安装依赖
pip install -r requirements.txt

# 3. 下载数据
# 数据来自 Health Gym: https://github.com/MLforHealth/HealthGym
# 将 HealthGymV2_CbdrhDatathon_ART4HIV(1).csv 放入 data/ 目录

# 4. 运行 V10 最终模型
python src/DrugFusion_ODE.py

# 5. 运行 V7 Neural ODE 模型
python src/NeuralODE_RL.py
```

---

## 📊 结果亮点

- **RL 策略在病毒抑制和 CD4 恢复上均显著优于历史基线**
- 学习到的药物效力参数与临床知识一致
- Neural ODE 有效捕捉了 HIV 动力学的非线性特征
- 在 100 名患者的对比实验中，RL 策略的长期治疗质量评分显著更高

---

## 📦 依赖

- Python 3.8+
- PyTorch
- numpy, pandas, matplotlib, seaborn
- scikit-learn, scipy
- torchdiffeq（可选，用于 Neural ODE 求解）

---

## 📄 许可

MIT License

## 👥 作者

认证杯小美赛 2025 B题 — 全国第一名团队
