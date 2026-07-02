#!/usr/bin/env python
# coding: utf-8

# # HIV Treatment Optimization Model - V10 (22 Specific Drug Efficacy Parameters)
#
# ## Core Improvements (based on v9)
# 1. Each specific drug has independent learnable efficacy parameters (22 total)
#    - Base Drug Combo: 6 types (FTC+TDF, 3TC+ABC, FTC+TAF, DRV+FTC+TDF, FTC+RTV+TDF, Other)
#    - Comp. INI: 4 types (DTG, RAL, EVG, Not Applied)
#    - Comp. NNRTI: 4 types (NVP, EFV, RPV, Not Applied)
#    - Extra PI: 6 types (DRV, RTV, LPV, RTV2, ATV, Not Applied)
#    - Extra pk-En: 2 types (False, True)
# 2. 3 kinetic parameters (k1, k2, k3)
# 3. 10 category interaction effect parameters C(5,2)=10
# 4. Pure physics model, no neural network residuals, strong interpretability
# 5. Total learnable parameters: 3 + 22 + 10 = 35

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from sklearn.preprocessing import StandardScaler, RobustScaler
from scipy import stats
import warnings
import seaborn as sns
import multiprocessing as mp
from functools import partial
import time
import builtins

# Neural ODE dependencies
try:
    from torchdiffeq import odeint_adjoint as odeint
    from torchdiffeq import odeint as odeint_normal
    TORCHDIFFEQ_AVAILABLE = True
except ImportError:
    print("[Warning] torchdiffeq not installed, run: pip install torchdiffeq")
    print("[Warning] Falling back to scipy.integrate.odeint")
    TORCHDIFFEQ_AVAILABLE = False
    from scipy.integrate import odeint as scipy_odeint

# ==========================
# V10 Configuration Parameters
# ==========================
# Data path
DATA_PATH = r"D:\myprogram\experience\math\recg\B题\data\HealthGymV2_CbdrhDatathon_ART4HIV(1).csv"
SAMPLE_PATIENT_FRACTION = 0.01  # Patient sampling ratio (set to 1.0 to use all data, beneficial for learning 22 drug efficacies)

# Drug column names and weights
DRUG_COLS = ['Base Drug Combo', 'Comp. INI', 'Comp. NNRTI', 'Extra PI', 'Extra pk-En']
DRUG_CATEGORY_WEIGHTS = {
    'Base Drug Combo': 0.30,
    'Comp. INI': 0.25,
    'Comp. NNRTI': 0.20,
    'Extra PI': 0.15,
    'Extra pk-En': 0.10
}

# ===== Specific Drug Configuration for Each Category =====
DRUG_OPTIONS = {
    'Base Drug Combo': {
        'num_options': 6,
        'names': ['FTC+TDF', '3TC+ABC', 'FTC+TAF', 'DRV+FTC+TDF', 'FTC+RTV+TDF', 'Other']
    },
    'Comp. INI': {
        'num_options': 4,
        'names': ['DTG', 'RAL', 'EVG', 'Not Applied']
    },
    'Comp. NNRTI': {
        'num_options': 4,
        'names': ['NVP', 'EFV', 'RPV', 'Not Applied']
    },
    'Extra PI': {
        'num_options': 6,
        'names': ['DRV', 'RTV', 'LPV', 'RTV2', 'ATV', 'Not Applied']
    },
    'Extra pk-En': {
        'num_options': 2,
        'names': ['False', 'True']
    }
}

# Calculate total drug efficacy parameters
TOTAL_DRUG_EFFICACY_PARAMS = sum(opt['num_options'] for opt in DRUG_OPTIONS.values())  # 6+4+4+6+2=22

# ===== V8 Added: Data Quality Configuration =====
# Outlier processing threshold (disabled)
OUTLIER_ZSCORE_THRESHOLD = 3.0       # Z-score threshold for outlier detection (no longer used)
CD4_MAX_VALID = 2000                  # CD4 maximum valid value (business rule)
CD4_CLIP_HIGH = 1800                  # CD4 high value clipping point (no longer used)
USE_OUTLIER_REMOVAL = False           # Whether to enable outlier removal
VL_MIN_VALID = 0                      # VL minimum valid value
VL_MAX_VALID = 1e7                    # VL maximum valid value (business rule)

# Feature engineering switches
USE_LOG_TRANSFORM = True              # Use log transformation for VL
USE_RATIO_FEATURES = True             # Add VL/CD4 ratio features
USE_TREND_FEATURES = True             # Add trend features (delta VL, delta CD4)
USE_INTERACTION_FEATURES = True       # Add feature interaction terms

# Data augmentation
USE_DATA_AUGMENTATION = False         # Disable training data augmentation
AUGMENT_NOISE_RATIO = 0.05            # Augmentation noise ratio
AUGMENT_MULTIPLIER = 2                # Number of augmented copies per sample

# Robust scaling
USE_ROBUST_SCALER = True              # Use RobustScaler instead of StandardScaler

# Neural ODE configuration
NEURAL_ODE_HIDDEN_DIM = 128           # (V10 no longer used, pure physics model)
NEURAL_ODE_NUM_LAYERS = 2             # (V10 no longer used, pure physics model)
NEURAL_ODE_EPOCHS = 500               # Training epochs (increased to 500, as 35 parameters need to be learned)
NEURAL_ODE_LR = 0.001                 # Learning rate (slightly increased to accelerate convergence)
NEURAL_ODE_BATCH_SIZE = 128           # Batch size (increased for acceleration)
NEURAL_ODE_SEQ_LEN = 4
NEURAL_ODE_MAX_PATIENTS = 2000        # Maximum training patients (increased to cover more drug combinations)

# Simulation acceleration configuration
USE_FAST_EULER_IN_ENV = True          # Enable fast Euler method (significantly accelerates RL training)
EULER_SUB_STEPS = 2

# Reward function parameters
REWARD_WEIGHTS = {
    'w1': 2.0,  # CD4 level reward
    'w2': 3.0,  # VL penalty
    'w3': 1.0,  # CD4 fluctuation penalty
    'w4': 0.5,  # Drug count penalty
    'w5': 0.5,  # Drug switch penalty
}
STATE_EPS = 1e-8
CD4_TARGET = 500
CD4_CAP = 1600

# Reinforcement learning hyperparameters
RL_EPISODES = 5000
USE_COMPLEX_POLICY = True
RL_LR = 0.0005
RL_LR_STEP_SIZE = 800
RL_LR_GAMMA = 0.2
RL_DISCOUNT = 0.95
RL_CLIP_MAXNORM = 1.0

# Environment simulation parameters
ENV_MAX_STEPS = 20
ENV_NOISE_SIGMA = (20, 10)
VL_CLIP_MAX = 1e5
DRUG_EFFECT_MIN = 0.3
DRUG_EFFECT_MAX = 0.95
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output_v10small')

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==========================================
# V8 Added: Data Quality Enhancement Module
# ==========================================

class DataQualityEnhancer:
    """V8 Data Quality Enhancement Module"""

    def __init__(self, zscore_threshold=OUTLIER_ZSCORE_THRESHOLD):
        self.zscore_threshold = zscore_threshold
        self.quality_report = {}

    def handle_outliers_zscore(self, df, columns, clip_method='winsorize'):
        """
        Handle outliers using Z-score method
        clip_method: 'winsorize' (clip to threshold) or 'remove' (delete rows)
        """
        df_clean = df.copy()
        total_outliers = 0

        print(f"\n  [Outlier Handling] Z-score threshold: {self.zscore_threshold}, method: {clip_method}")
        print(f"  {'Column':<15} {'Mean':>12} {'StdDev':>12} {'Outliers':>10} {'Outlier%':>12} {'Range':<25}")
        print(f"  {'-'*80}")

        for col in columns:
            if col not in df_clean.columns:
                continue

            data = df_clean[col].dropna()
            if len(data) == 0:
                continue

            mean_val = data.mean()
            std_val = data.std()

            if std_val == 0:
                continue

            z_scores = np.abs((df_clean[col] - mean_val) / std_val)
            outlier_mask = z_scores > self.zscore_threshold
            n_outliers = outlier_mask.sum()
            outlier_pct = n_outliers / len(df_clean) * 100

            if n_outliers > 0:
                # Record original range of outliers
                outlier_values = df_clean.loc[outlier_mask, col]
                outlier_min, outlier_max = outlier_values.min(), outlier_values.max()

                if clip_method == 'winsorize':
                    lower_bound = mean_val - self.zscore_threshold * std_val
                    upper_bound = mean_val + self.zscore_threshold * std_val
                    df_clean.loc[outlier_mask, col] = df_clean.loc[outlier_mask, col].clip(
                        lower=lower_bound, upper=upper_bound
                    )
                    clip_range = f"[{lower_bound:.1f}, {upper_bound:.1f}]"
                elif clip_method == 'remove':
                    df_clean = df_clean[~outlier_mask]
                    clip_range = "Removed"

                print(f"  {col:<15} {mean_val:>12.2f} {std_val:>12.2f} {n_outliers:>10} {outlier_pct:>11.2f}% {clip_range:<25}")
                print(f"    -> Original outlier range: [{outlier_min:.2f}, {outlier_max:.2f}]")
            else:
                print(f"  {col:<15} {mean_val:>12.2f} {std_val:>12.2f} {n_outliers:>10} {outlier_pct:>11.2f}% {'No action needed':<25}")

            self.quality_report[f'{col}_outliers_handled'] = n_outliers
            total_outliers += n_outliers

        print(f"  {'-'*80}")
        print(f"  [Outlier Handling Complete] Total {total_outliers} outliers processed")

        return df_clean

    def handle_cd4_extreme_values(self, df, max_valid=CD4_MAX_VALID, clip_value=CD4_CLIP_HIGH):
        df_clean = df.copy()

        if 'CD4' not in df_clean.columns:
            return df_clean

        extreme_mask = df_clean['CD4'] > max_valid
        n_extreme = extreme_mask.sum()


        if n_extreme > 0:
            extreme_values = df_clean.loc[extreme_mask, 'CD4']
            extreme_pct = n_extreme / len(df_clean) * 100

            bins = [max_valid, 2500, 3000, 4000, 5000, float('inf')]
            bin_labels = ['2000-2500', '2500-3000', '3000-4000', '4000-5000', '>5000']
            for i in range(len(bins)-1):
                count = ((extreme_values >= bins[i]) & (extreme_values < bins[i+1])).sum()
                if count > 0:
                    print(f"    {bin_labels[i]}: {count} samples")

            df_clean.loc[extreme_mask, 'CD4'] = clip_value
            self.quality_report['CD4_extreme_values_clipped'] = n_extreme
        else:

        return df_clean

    def validate_business_rules(self, df):
        issues = []

        # VL should be non-negative
        if 'VL' in df.columns:
            neg_vl = (df['VL'] < 0).sum()
            vl_null = df['VL'].isnull().sum()
            vl_zero = (df['VL'] == 0).sum()
            if neg_vl > 0:
                issues.append(f"VL negative count: {neg_vl}")

        # CD4 should be non-negative
        if 'CD4' in df.columns:
            neg_cd4 = (df['CD4'] < 0).sum()
            cd4_null = df['CD4'].isnull().sum()
            cd4_zero = (df['CD4'] == 0).sum()
            if neg_cd4 > 0:
                issues.append(f"CD4 negative count: {neg_cd4}")

        # PatientID and Timestep should not be null
        for col in ['PatientID', 'Timestep']:
            if col in df.columns:
                null_count = df[col].isnull().sum()
                unique_count = df[col].nunique()
                if null_count > 0:
                    issues.append(f"{col}空值数量: {null_count}")


        self.quality_report['业务规则问题'] = issues
        return len(issues) == 0

    def add_feature_engineering(self, df):
        """基于领域知识添加工程特征"""
        df_eng = df.copy()

        # VL/CD4比率 (免疫学指标)
        if USE_RATIO_FEATURES and 'VL' in df_eng.columns and 'CD4' in df_eng.columns:
            df_eng['VL_CD4_Ratio'] = df_eng['VL'] / (df_eng['CD4'] + 1)
            df_eng['logVL_CD4_Ratio'] = np.log10(df_eng['VL'] + 1) / (np.log10(df_eng['CD4'] + 1) + 0.1)

        # 趋势特征 (按患者)
        if USE_TREND_FEATURES:
            df_eng = df_eng.sort_values(['PatientID', 'Timestep'])

            # VL趋势 (与前一个的差值)
            df_eng['VL_Delta'] = df_eng.groupby('PatientID')['VL'].diff()
            df_eng['logVL_Delta'] = df_eng.groupby('PatientID')['logVL'].diff()

            # CD4趋势
            df_eng['CD4_Delta'] = df_eng.groupby('PatientID')['CD4'].diff()

            # 滚动统计 (3步窗口)
            df_eng['VL_Rolling_Mean'] = df_eng.groupby('PatientID')['VL'].transform(
                lambda x: x.rolling(window=3, min_periods=1).mean()
            )
            df_eng['CD4_Rolling_Mean'] = df_eng.groupby('PatientID')['CD4'].transform(
                lambda x: x.rolling(window=3, min_periods=1).mean()
            )

        # 交互特征
        if USE_INTERACTION_FEATURES and 'logVL' in df_eng.columns:
            # logVL * CD4 交互
            df_eng['logVL_CD4_Interaction'] = df_eng['logVL'] * df_eng['CD4'] / 1000

        # 填充特征工程产生的NaN
        for col in ['VL_Delta', 'logVL_Delta', 'CD4_Delta', 'VL_CD4_Ratio',
                    'logVL_CD4_Ratio', 'logVL_CD4_Interaction']:
            if col in df_eng.columns:
                df_eng[col] = df_eng[col].fillna(0)

        return df_eng

    def augment_data(self, df, noise_ratio=AUGMENT_NOISE_RATIO, multiplier=AUGMENT_MULTIPLIER):
        """
        通过噪声注入进行数据增强
        帮助模型对测量变异更具鲁棒性
        """
        if not USE_DATA_AUGMENTATION:
            return df

        augmented_dfs = [df]
        numeric_cols = ['VL', 'CD4', 'logVL']

        for i in range(multiplier - 1):
            df_aug = df.copy()

            for col in numeric_cols:
                if col in df_aug.columns:
                    # 添加与列标准差成比例的高斯噪声
                    std_val = df_aug[col].std()
                    noise = np.random.normal(0, std_val * noise_ratio, len(df_aug))
                    df_aug[col] = df_aug[col] + noise

            # 裁剪到有效范围
            if 'VL' in df_aug.columns:
                df_aug['VL'] = df_aug['VL'].clip(lower=1, upper=VL_MAX_VALID)
                df_aug['logVL'] = np.log10(df_aug['VL'] + 1)
            if 'CD4' in df_aug.columns:
                df_aug['CD4'] = df_aug['CD4'].clip(lower=1, upper=CD4_MAX_VALID)

            augmented_dfs.append(df_aug)

        return pd.concat(augmented_dfs, ignore_index=True)

    def get_quality_report(self):
        """返回数据质量处理报告"""
        return self.quality_report


# ==========================================
# Neural ODE模型定义 (V10 - 22个具体药物效力参数)
# ==========================================

class HybridNeuralODEFunc(nn.Module):
    """
    HIV动力学模型 V10版 - 纯物理模型 + 22个具体药物效力参数

    可学习参数:
    1. 动力学参数 (3个): k1 (病毒复制), k2 (免疫清除), k3 (CD4恢复)
    2. 具体药物效力 (22个):
       - Base Drug Combo (6个): FTC+TDF, 3TC+ABC, FTC+TAF, DRV+FTC+TDF, FTC+RTV+TDF, Other
       - Comp. INI (4个): DTG, RAL, EVG, Not Applied
       - Comp. NNRTI (4个): NVP, EFV, RPV, Not Applied
       - Extra PI (6个): DRV, RTV, LPV, RTV2, ATV, Not Applied
       - Extra pk-En (2个): False, True
    3. 类别间交互效应 (10个): 5个类别两两交互 C(5,2)=10

    物理方程:
    dV/dt = k1 * (1 - combined_drug_effect) * V - k2 * CD4 * V
    dCD4/dt = k3 * CD4 * (1 - V / V_max)

    其中 combined_drug_effect = sum(efficacy[category][drug_id]) + interaction_effects
    """

    def __init__(self, state_dim=2, drug_options=None, use_interaction=True):
        super(HybridNeuralODEFunc, self).__init__()

        self.state_dim = state_dim
        self.drug_options = drug_options if drug_options is not None else DRUG_OPTIONS
        self.use_interaction = use_interaction

        # 药物类别列表（保持顺序）
        self.drug_categories = ['Base Drug Combo', 'Comp. INI', 'Comp. NNRTI', 'Extra PI', 'Extra pk-En']
        self.num_categories = len(self.drug_categories)

        # ========================================
        # 可学习参数1: 动力学参数 (3个)
        # ========================================
        self.k1 = nn.Parameter(torch.tensor(0.5))    # 病毒复制率
        self.k2 = nn.Parameter(torch.tensor(0.01))   # 免疫清除率
        self.k3 = nn.Parameter(torch.tensor(0.1))    # CD4恢复率

        # V_max 固定为常数，不作为可学习参数
        self.register_buffer('V_max', torch.tensor(2000.0))

        # ========================================
        # 可学习参数2: 每种具体药物的效力 (22个)
        # ========================================
        # Base Drug Combo: 6种 (FTC+TDF, 3TC+ABC, FTC+TAF, DRV+FTC+TDF, FTC+RTV+TDF, Other)
        self.efficacy_base = nn.Parameter(torch.tensor([0.3, 0.25, 0.35, 0.4, 0.3, 0.15]))

        # Comp. INI: 4种 (DTG, RAL, EVG, Not Applied)
        self.efficacy_ini = nn.Parameter(torch.tensor([0.4, 0.3, 0.25, 0.0]))

        # Comp. NNRTI: 4种 (NVP, EFV, RPV, Not Applied)
        self.efficacy_nnrti = nn.Parameter(torch.tensor([0.2, 0.25, 0.2, 0.0]))

        # Extra PI: 6种 (DRV, RTV, LPV, RTV2, ATV, Not Applied)
        self.efficacy_pi = nn.Parameter(torch.tensor([0.25, 0.2, 0.22, 0.2, 0.22, 0.0]))

        # Extra pk-En: 2种 (False, True)
        self.efficacy_pken = nn.Parameter(torch.tensor([0.0, 0.15]))

        # ========================================
        # 可学习参数3: 类别间交互效应 (10个)
        # ========================================
        # 5个类别两两交互: C(5,2) = 10
        # 顺序: (Base,INI), (Base,NNRTI), (Base,PI), (Base,pkEn),
        #       (INI,NNRTI), (INI,PI), (INI,pkEn),
        #       (NNRTI,PI), (NNRTI,pkEn), (PI,pkEn)
        if self.use_interaction:
            self.category_interaction = nn.Parameter(torch.zeros(10))

        # 交互对索引映射
        self.interaction_pairs = [
            (0, 1), (0, 2), (0, 3), (0, 4),  # Base与其他
            (1, 2), (1, 3), (1, 4),           # INI与其他
            (2, 3), (2, 4),                   # NNRTI与其他
            (3, 4)                             # PI与pkEn
        ]

        # 存储当前药物选择
        self.current_drug_indices = None
        self.drug_effect = None  # 兼容旧接口

        # 总参数数量: 3 + 22 + 10 = 35
        self.total_params = 3 + 6 + 4 + 4 + 6 + 2 + (10 if use_interaction else 0)

    def set_drug_effect(self, drug_effect):
        """设置药物效力（兼容旧接口）"""
        self.drug_effect = drug_effect
        self.current_drug_indices = None

    def set_drug_indices(self, drug_indices):
        """
        V10新增: 设置药物索引向量
        drug_indices: [batch, 5] 或 [5] - 每个类别选择的具体药物索引
        例如: [2, 0, 3, 5, 1] 表示:
            - Base Drug Combo: 2 (FTC+TAF)
            - Comp. INI: 0 (DTG)
            - Comp. NNRTI: 3 (Not Applied)
            - Extra PI: 5 (Not Applied)
            - Extra pk-En: 1 (True)
        """
        self.current_drug_indices = drug_indices
        self.drug_effect = None  # 清除旧接口

    def get_efficacy_params(self):
        """获取所有效力参数（经过sigmoid约束到合理范围）"""
        return {
            'base': torch.sigmoid(self.efficacy_base) * 0.6,      # [0, 0.6]
            'ini': torch.sigmoid(self.efficacy_ini) * 0.5,        # [0, 0.5]
            'nnrti': torch.sigmoid(self.efficacy_nnrti) * 0.4,    # [0, 0.4]
            'pi': torch.sigmoid(self.efficacy_pi) * 0.4,          # [0, 0.4]
            'pken': torch.sigmoid(self.efficacy_pken) * 0.3       # [0, 0.3]
        }

    def compute_combined_effect(self, drug_indices):
        """
        V10: 基于具体药物索引计算综合药物效力
        drug_indices: [batch, 5] - 每个类别选择的药物索引
        返回: [batch, 1] - 综合效力
        """
        if drug_indices.dim() == 1:
            drug_indices = drug_indices.unsqueeze(0)

        batch_size = drug_indices.shape[0]
        device = drug_indices.device

        # 获取约束后的效力参数
        eff_params = self.get_efficacy_params()

        # 获取每个类别选择的药物索引
        idx_base = drug_indices[:, 0].long()
        idx_ini = drug_indices[:, 1].long()
        idx_nnrti = drug_indices[:, 2].long()
        idx_pi = drug_indices[:, 3].long()
        idx_pken = drug_indices[:, 4].long()

        # 查表获取各药物效力
        eff_base_selected = eff_params['base'][idx_base]      # [batch]
        eff_ini_selected = eff_params['ini'][idx_ini]          # [batch]
        eff_nnrti_selected = eff_params['nnrti'][idx_nnrti]    # [batch]
        eff_pi_selected = eff_params['pi'][idx_pi]             # [batch]
        eff_pken_selected = eff_params['pken'][idx_pken]       # [batch]

        # 基础综合效力 = 各类别效力之和
        base_effect = (eff_base_selected + eff_ini_selected + eff_nnrti_selected +
                       eff_pi_selected + eff_pken_selected)

        # 计算交互效应
        if self.use_interaction:
            interaction = torch.tanh(self.category_interaction) * 0.1  # 限制在 [-0.1, 0.1]

            # 构建各类别的"是否实际使用药物"标志
            # Not Applied 或 False 表示未使用
            used_base = torch.ones(batch_size, device=device)  # Base总是使用
            used_ini = (idx_ini != 3).float()      # 3 = Not Applied
            used_nnrti = (idx_nnrti != 3).float()  # 3 = Not Applied
            used_pi = (idx_pi != 5).float()        # 5 = Not Applied
            used_pken = (idx_pken != 0).float()    # 0 = False

            used_flags = torch.stack([used_base, used_ini, used_nnrti, used_pi, used_pken], dim=1)  # [batch, 5]

            # 计算交互增益
            interaction_gain = torch.zeros(batch_size, device=device)
            for k, (i, j) in enumerate(self.interaction_pairs):
                # 只有两个类别都使用时才有交互效应
                interaction_gain += interaction[k] * used_flags[:, i] * used_flags[:, j]

            base_effect = base_effect + interaction_gain

        # 将综合效力限制在 [0.1, 0.95] 范围内
        combined_effect = torch.clamp(base_effect, 0.1, 0.95)

        return combined_effect.unsqueeze(1)  # [batch, 1]

    def forward(self, t, y):
        """
        计算状态导数 dy/dt

        物理方程:
        d(logVL)/dt = [k1 * (1 - drug_effect) * V - k2 * CD4 * V] / (V * ln(10))
        d(CD4)/dt = k3 * CD4 * (1 - V / V_max)
        """
        if y.dim() == 1:
            y = y.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        batch_size = y.shape[0]
        device = y.device

        logVL = y[:, 0:1]
        CD4 = y[:, 1:2]

        # 转换回原始VL值
        VL = torch.pow(10, logVL) - 1
        VL = torch.clamp(VL, min=1.0)
        CD4_clamped = torch.clamp(CD4, min=1.0)

        # 计算药物效力
        if self.current_drug_indices is not None:
            # V10: 使用具体药物索引计算综合效力
            drug_eff = self.compute_combined_effect(self.current_drug_indices)
            if drug_eff.shape[0] != batch_size:
                drug_eff = drug_eff.expand(batch_size, -1)
        elif self.drug_effect is None:
            drug_eff = torch.zeros(batch_size, 1, device=device)
        elif isinstance(self.drug_effect, (int, float)):
            drug_eff = torch.full((batch_size, 1), self.drug_effect, device=device)
        elif self.drug_effect.dim() == 0:
            drug_eff = self.drug_effect.unsqueeze(0).unsqueeze(0).expand(batch_size, 1)
        elif self.drug_effect.dim() == 1:
            drug_eff = self.drug_effect.unsqueeze(1)
        else:
            drug_eff = self.drug_effect

        # 参数约束
        k1 = torch.clamp(self.k1, 0.01, 5.0)
        k2 = torch.clamp(self.k2, 0.001, 0.5)
        k3 = torch.clamp(self.k3, 0.001, 1.0)

        # ========================================
        # 物理方程 (纯物理模型)
        # ========================================
        # dV/dt = k1 * (1 - drug_effect) * V - k2 * CD4 * V
        effective_k1 = k1 * (1 - drug_eff)
        dVdt = effective_k1 * VL - k2 * CD4_clamped * VL

        # dCD4/dt = k3 * CD4 * (1 - V / V_max)
        dCD4dt = k3 * CD4_clamped * (1 - VL / self.V_max)

        # 转换为 d(logVL)/dt
        dlogVLdt = dVdt / (VL * np.log(10) + 1e-8)

        dydt = torch.cat([dlogVLdt, dCD4dt], dim=-1)

        if squeeze_output:
            dydt = dydt.squeeze(0)

        return dydt

    def fast_euler_step(self, y, drug_effect=None, drug_indices=None, dt=1.0, sub_steps=2):
        """
        用于环境仿真的快速欧拉步
        V10改进: 支持 drug_indices 输入
        """
        if isinstance(y, np.ndarray):
            y_tensor = torch.tensor(y, dtype=torch.float32, device=next(self.parameters()).device)
        else:
            y_tensor = y.clone()

        if y_tensor.dim() == 1:
            y_tensor = y_tensor.unsqueeze(0)

        # V10: 优先使用 drug_indices
        if drug_indices is not None:
            if isinstance(drug_indices, np.ndarray):
                drug_indices = torch.tensor(drug_indices, dtype=torch.float32, device=y_tensor.device)
            self.set_drug_indices(drug_indices)
        else:
            self.set_drug_effect(drug_effect)

        h = dt / sub_steps
        for _ in range(sub_steps):
            dydt = self.forward(None, y_tensor)
            y_tensor = y_tensor + dydt * h

        result = y_tensor.squeeze(0)
        if isinstance(y, np.ndarray):
            return result.detach().cpu().numpy()
        return result

    def get_learned_efficacy(self):
        """V10: 获取学习到的所有药物效力参数"""
        with torch.no_grad():
            eff_params = self.get_efficacy_params()

            result = {
                'kinetic_params': {
                    'k1': torch.clamp(self.k1, 0.01, 5.0).item(),
                    'k2': torch.clamp(self.k2, 0.001, 0.5).item(),
                    'k3': torch.clamp(self.k3, 0.001, 1.0).item()
                },
                'Base Drug Combo': {
                    'names': self.drug_options['Base Drug Combo']['names'],
                    'efficacy': eff_params['base'].cpu().numpy()
                },
                'Comp. INI': {
                    'names': self.drug_options['Comp. INI']['names'],
                    'efficacy': eff_params['ini'].cpu().numpy()
                },
                'Comp. NNRTI': {
                    'names': self.drug_options['Comp. NNRTI']['names'],
                    'efficacy': eff_params['nnrti'].cpu().numpy()
                },
                'Extra PI': {
                    'names': self.drug_options['Extra PI']['names'],
                    'efficacy': eff_params['pi'].cpu().numpy()
                },
                'Extra pk-En': {
                    'names': self.drug_options['Extra pk-En']['names'],
                    'efficacy': eff_params['pken'].cpu().numpy()
                }
            }

            if self.use_interaction:
                interaction = torch.tanh(self.category_interaction).cpu().numpy() * 0.1
                result['category_interaction'] = {
                    'values': interaction,
                    'pairs': ['Base-INI', 'Base-NNRTI', 'Base-PI', 'Base-pkEn',
                              'INI-NNRTI', 'INI-PI', 'INI-pkEn',
                              'NNRTI-PI', 'NNRTI-pkEn', 'PI-pkEn']
                }

            result['total_params'] = self.total_params

            return result

    def print_learned_params(self):
        params = self.get_learned_efficacy()

        print("\n" + "="*70)
        print("="*70)

        for name, value in params['kinetic_params'].items():
            print(f"  {name}: {value:.6f}")

        for category in self.drug_categories:
            cat_data = params[category]
            print(f"\n【{category}效力】")
            for i, (name, eff) in enumerate(zip(cat_data['names'], cat_data['efficacy'])):
                print(f"  {i}: {name:<15} -> {eff:.4f}")

        if self.use_interaction and 'category_interaction' in params:
            print(f"\n【类别间交互效应 (10个)】")
            for pair, val in zip(params['category_interaction']['pairs'],
                                  params['category_interaction']['values']):
                sign = "+" if val >= 0 else ""
                print(f"  {pair:<15} -> {sign}{val:.4f}")

        print(f"\n【总可学习参数数量: {params['total_params']}】")
        print("="*70)


class NeuralODEModel(nn.Module):
    """完整的Neural ODE模型封装"""
    def __init__(self, ode_func, method='euler', rtol=1e-2, atol=1e-3):
        super(NeuralODEModel, self).__init__()
        self.ode_func = ode_func
        self.method = method
        self.rtol = rtol
        self.atol = atol

    def forward(self, y0, t, drug_effect=None):
        self.ode_func.set_drug_effect(drug_effect)

        if self.method == 'euler' or not TORCHDIFFEQ_AVAILABLE:
            return self._fast_euler_solve(y0, t)
        else:
            return odeint(self.ode_func, y0, t, method=self.method,
                         rtol=self.rtol, atol=self.atol)

    def _fast_euler_solve(self, y0, t):
        squeeze_batch = False
        if y0.dim() == 1:
            y0 = y0.unsqueeze(0)
            squeeze_batch = True

        batch_size, state_dim = y0.shape[0], y0.shape[-1]
        num_steps = len(t)

        solution = torch.zeros(num_steps, batch_size, state_dim,
                              device=y0.device, dtype=y0.dtype)
        solution[0] = y0
        current = y0.clone()

        for i in range(1, num_steps):
            dt = t[i] - t[i-1]
            current = current + self.ode_func(t[i-1], current) * dt
            solution[i] = current

        return solution.squeeze(1) if squeeze_batch else solution


# ==========================================
# 全局函数
# ==========================================

def compute_drug_effect(action_id, causal_factors, action_features_dict):
    """基于因果因子和药物特征计算药物效力"""
    base_effect = causal_factors.get(action_id, 0.5)
    if action_id in action_features_dict:
        features = action_features_dict[action_id]
        score_factor = features['weighted_score'] / 0.5
        adjusted_effect = 0.7 * base_effect + 0.3 * min(score_factor, 1.0)
        return np.clip(adjusted_effect, DRUG_EFFECT_MIN, DRUG_EFFECT_MAX)
    return np.clip(base_effect, DRUG_EFFECT_MIN, DRUG_EFFECT_MAX)


def get_drug_vector_from_action(action_id, idx_to_action, drug_cols):
    if action_id not in idx_to_action:
        return np.zeros(len(drug_cols))

    combo = idx_to_action[action_id]
    drug_vector = np.zeros(len(drug_cols))

    for i, val in enumerate(combo):
        drug_present = False
        if isinstance(val, (int, float)):
            if not np.isnan(val) and val > 0:
                drug_present = True
        elif isinstance(val, str):
            if val not in ['', 'None', 'nan', '0']:
                drug_present = True
        drug_vector[i] = 1.0 if drug_present else 0.0

    return drug_vector


def get_drug_indices_from_action(action_id, idx_to_action, drug_cols):
    """
    V10新增: 从action_id获取具体药物索引向量
    返回: [5] 的numpy数组，每个元素是该类别选择的具体药物索引

    索引含义:
    - Base Drug Combo: 0=FTC+TDF, 1=3TC+ABC, 2=FTC+TAF, 3=DRV+FTC+TDF, 4=FTC+RTV+TDF, 5=Other
    - Comp. INI: 0=DTG, 1=RAL, 2=EVG, 3=Not Applied
    - Comp. NNRTI: 0=NVP, 1=EFV, 2=RPV, 3=Not Applied
    - Extra PI: 0=DRV, 1=RTV, 2=LPV, 3=RTV2, 4=ATV, 5=Not Applied
    - Extra pk-En: 0=False, 1=True
    """
    if action_id not in idx_to_action:
        # 默认返回: Base=Other(5), INI=NotApplied(3), NNRTI=NotApplied(3), PI=NotApplied(5), pkEn=False(0)
        return np.array([5, 3, 3, 5, 0], dtype=np.float32)

    combo = idx_to_action[action_id]
    drug_indices = np.zeros(len(drug_cols), dtype=np.float32)

    for i, val in enumerate(combo):
        if isinstance(val, (int, float)):
            if np.isnan(val):
                # NaN 表示未使用，设置为 "Not Applied" 或 "False" 的索引
                if i == 0:  # Base Drug Combo
                    drug_indices[i] = 5  # Other
                elif i == 1:  # Comp. INI
                    drug_indices[i] = 3  # Not Applied
                elif i == 2:  # Comp. NNRTI
                    drug_indices[i] = 3  # Not Applied
                elif i == 3:  # Extra PI
                    drug_indices[i] = 5  # Not Applied
                elif i == 4:  # Extra pk-En
                    drug_indices[i] = 0  # False
            else:
                drug_indices[i] = int(val)
        elif isinstance(val, str):
            try:
                drug_indices[i] = int(float(val))
            except (ValueError, TypeError):
                # 无法解析，使用默认值
                if i == 0:
                    drug_indices[i] = 5
                elif i in [1, 2]:
                    drug_indices[i] = 3
                elif i == 3:
                    drug_indices[i] = 5
                else:
                    drug_indices[i] = 0

    return drug_indices


def build_reward_fn(state_mean, state_scale, state_eps, global_cd4_median, global_cd4_iqr, weights):
    """构建奖励函数闭包"""
    def calculate_reward(C_t, V_t, C_prev, N_drug, I_switch,
                         cd4_median=None, cd4_iqr=None):
        if cd4_median is None:
            cd4_median = global_cd4_median
        if cd4_iqr is None:
            cd4_iqr = global_cd4_iqr

        w1, w2, w3, w4, w5 = weights['w1'], weights['w2'], weights['w3'], weights['w4'], weights['w5']

        log_vl = np.log10(V_t + 1)
        logvl_std = (log_vl - state_mean[0]) / (state_scale[0] + state_eps)
        cd4_std = (C_t - state_mean[1]) / (state_scale[1] + state_eps)
        prev_cd4_std = (C_prev - state_mean[1]) / (state_scale[1] + state_eps) if C_prev > 0 else 0

        cd4_capped_std = (min(C_t, CD4_CAP) - state_mean[1]) / (state_scale[1] + state_eps)
        cd4_target_std = (CD4_TARGET - state_mean[1]) / (state_scale[1] + state_eps)
        cd4_deficit_sq = max(0, cd4_target_std - cd4_std) ** 2
        term1 = w1 * (cd4_capped_std - cd4_deficit_sq)
        term2 = w2 * logvl_std

        delta_C = abs(cd4_std - prev_cd4_std) if C_prev > 0 else 0
        term3 = w3 * (delta_C - cd4_median) / cd4_iqr if cd4_iqr > 0 else 0
        term4 = w4 * N_drug
        term5 = w5 * I_switch

        return term1 - term2 - term3 - term4 - term5

    return calculate_reward


# ==========================================
# Neural ODE训练器
# ==========================================

class NeuralODETrainer:
    """Neural ODE训练器 - V10版支持22个具体药物效力学习"""

    def __init__(self, model, device=DEVICE):
        self.model = model.to(device)
        self.device = device
        self.optimizer = None
        self.scheduler = None

    def prepare_training_data(self, df, causal_factors, action_features, idx_to_action=None,
                              drug_cols=None, max_patients=NEURAL_ODE_MAX_PATIENTS):
        """
        从DataFrame准备训练数据
        V10改进: 返回药物索引向量用于学习22个具体药物的效力参数
        """
        sequences = []
        patient_groups = list(df.groupby('PatientID'))

        if len(patient_groups) > max_patients:
            indices = np.random.choice(len(patient_groups), max_patients, replace=False)
            patient_groups = [patient_groups[i] for i in indices]

        num_categories = len(drug_cols) if drug_cols is not None else 5

        for pid, group in patient_groups:
            group = group.sort_values('Timestep')

            if len(group) < NEURAL_ODE_SEQ_LEN + 1:
                continue

            logVL = group['logVL'].values
            CD4 = group['CD4'].values
            actions = group['Action'].values

            # V10: 收集药物索引向量
            drug_effects = []
            drug_indices_list = []
            for a in actions:
                eff = compute_drug_effect(a, causal_factors, action_features)
                drug_effects.append(eff)

                # V10: 获取具体药物索引
                if idx_to_action is not None and drug_cols is not None:
                    drug_idx = get_drug_indices_from_action(a, idx_to_action, drug_cols)
                else:
                    drug_idx = np.array([5, 3, 3, 5, 0], dtype=np.float32)  # 默认值
                drug_indices_list.append(drug_idx)

            drug_effects = np.array(drug_effects)
            drug_indices_arr = np.array(drug_indices_list)

            for i in range(len(group) - NEURAL_ODE_SEQ_LEN):
                seq = {
                    'logVL': logVL[i:i+NEURAL_ODE_SEQ_LEN+1],
                    'CD4': CD4[i:i+NEURAL_ODE_SEQ_LEN+1],
                    'drug_effect': drug_effects[i:i+NEURAL_ODE_SEQ_LEN],
                    'drug_indices': drug_indices_arr[i:i+NEURAL_ODE_SEQ_LEN]  # V10: 药物索引
                }
                sequences.append(seq)

        print(f"[Neural ODE] 准备了 {len(sequences)} 条训练序列")
        print(f"[V10] 每条序列包含 {num_categories} 个类别的具体药物索引")
        return sequences

    def train(self, sequences, epochs=NEURAL_ODE_EPOCHS, lr=NEURAL_ODE_LR,
              batch_size=NEURAL_ODE_BATCH_SIZE):
        """
        训练Neural ODE
        V10改进: 使用药物索引训练，学习22个具体药物的效力参数
        """

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=20, verbose=True
        )

        n_seqs = len(sequences)
        seq_len = NEURAL_ODE_SEQ_LEN + 1

        # V10: 获取类别数量
        num_categories = sequences[0]['drug_indices'].shape[1] if len(sequences) > 0 else 5

        all_states = torch.zeros(n_seqs, seq_len, 2)
        all_drug_effects = torch.zeros(n_seqs, NEURAL_ODE_SEQ_LEN)
        all_drug_indices = torch.zeros(n_seqs, NEURAL_ODE_SEQ_LEN, num_categories)  # V10: 药物索引

        for i, seq in enumerate(sequences):
            all_states[i, :, 0] = torch.tensor(seq['logVL'], dtype=torch.float32)
            all_states[i, :, 1] = torch.tensor(seq['CD4'], dtype=torch.float32)
            all_drug_effects[i] = torch.tensor(seq['drug_effect'], dtype=torch.float32)
            all_drug_indices[i] = torch.tensor(seq['drug_indices'], dtype=torch.float32)  # V10

        all_states = all_states.to(self.device)
        all_drug_effects = all_drug_effects.to(self.device)
        all_drug_indices = all_drug_indices.to(self.device)

        state_mean = all_states.mean(dim=(0, 1))
        state_std = all_states.std(dim=(0, 1)) + 1e-6
        all_states_norm = (all_states - state_mean) / state_std

        self.state_mean = state_mean
        self.state_std = state_std

        t = torch.linspace(0, 1, seq_len).to(self.device)

        best_loss = float('inf')
        loss_history = []

        print(f"[Neural ODE] 开始训练，共 {epochs} 轮...")
        print(f"[V10] 训练将学习 3个动力学参数 + 22个药物效力参数 + 10个交互参数")
        start_time = time.time()

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            perm = torch.randperm(n_seqs)

            for i in range(0, n_seqs, batch_size):
                batch_idx = perm[i:min(i+batch_size, n_seqs)]
                batch_states = all_states_norm[batch_idx]
                batch_drug = all_drug_effects[batch_idx]
                batch_drug_indices = all_drug_indices[batch_idx]  # V10

                self.optimizer.zero_grad()

                y0 = batch_states[:, 0, :]

                # V10: 使用药物索引（取序列中第一个时间步的药物组合）
                # 或者可以取众数，这里简化为取第一个
                first_drug_indices = batch_drug_indices[:, 0, :]  # [batch, num_categories]

                try:
                    # V10: 设置药物索引让模型计算综合效力
                    if hasattr(self.model.ode_func, 'set_drug_indices'):
                        self.model.ode_func.set_drug_indices(first_drug_indices)
                        self.model.ode_func.drug_effect = None
                    else:
                        # 兼容旧模型: 使用平均效力
                        avg_drug_effect = batch_drug.mean(dim=1)
                        self.model.ode_func.set_drug_effect(avg_drug_effect)

                    pred = self.model(y0, t, drug_effect=None)
                    pred = pred.permute(1, 0, 2)

                    loss = torch.mean((pred - batch_states) ** 2)

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()

                    epoch_loss += loss.item()
                    n_batches += 1

                except Exception as e:
                    print(f"[警告] 训练批次出错: {e}")
                    continue

            avg_loss = epoch_loss / max(n_batches, 1)
            loss_history.append(avg_loss)
            self.scheduler.step(avg_loss)

            if avg_loss < best_loss:
                best_loss = avg_loss
                self.best_state_dict = self.model.state_dict().copy()

            if (epoch + 1) % 20 == 0:
                elapsed = time.time() - start_time

                # V10: 打印学习到的药物效力
                if hasattr(self.model.ode_func, 'get_learned_efficacy'):
                    learned = self.model.ode_func.get_learned_efficacy()
                    print(f"[Neural ODE] Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}, "
                          f"Best: {best_loss:.6f}, 耗时: {elapsed:.1f}s")
                    # V10: 打印动力学参数
                    k_params = learned['kinetic_params']
                    print(f"  [V10] k1={k_params['k1']:.4f}, k2={k_params['k2']:.4f}, k3={k_params['k3']:.4f}")
                else:
                    print(f"[Neural ODE] Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}, "
                          f"Best: {best_loss:.6f}, 耗时: {elapsed:.1f}s")

        if hasattr(self, 'best_state_dict'):
            self.model.load_state_dict(self.best_state_dict)

        total_time = time.time() - start_time
        print(f"[Neural ODE] 训练完成! 最终损失: {best_loss:.6f}, 总耗时: {total_time:.1f}s")

        # V10: 打印最终学习到的所有药物效力
        if hasattr(self.model.ode_func, 'print_learned_params'):
            self.model.ode_func.print_learned_params()
        elif hasattr(self.model.ode_func, 'get_learned_efficacy'):
            learned = self.model.ode_func.get_learned_efficacy()
            print(f"\n[V10] 最终学习到的药物效力参数:")
            for category in ['Base Drug Combo', 'Comp. INI', 'Comp. NNRTI', 'Extra PI', 'Extra pk-En']:
                if category in learned:
                    cat_data = learned[category]
                    print(f"  {category}:")
                    for name, eff in zip(cat_data['names'], cat_data['efficacy']):
                        print(f"    {name}: {eff:.4f}")

        return {
            'loss_history': loss_history,
            'best_loss': best_loss,
            'time': total_time,
            'state_mean': state_mean.cpu().numpy(),
            'state_std': state_std.cpu().numpy()
        }


# ==========================================
# 主程序
# ==========================================

def main():
    # ==========================================
    # 0. 初始化设置
    # ==========================================
    torch.manual_seed(42)
    np.random.seed(42)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    output_dir = os.path.join(parent_dir, '结果full_v10small')

    if not os.path.exists(LOG_DIR):
        os.makedirs(LOG_DIR, exist_ok=True)
    log_file = os.path.join(LOG_DIR, 'run.log')

    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"日志初始化 {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    _orig_print = builtins.print
    def tee_print(*args, **kwargs):
        _orig_print(*args, **kwargs)
        with open(log_file, 'a', encoding='utf-8') as f:
            _orig_print(*args, file=f, **{k: kwargs.get(k) for k in ('sep', 'end', 'flush') if k in kwargs})
    builtins.print = tee_print

    print("="*60)
    print("HIV治疗优化模型 V9版 - 可学习药物效力参数")
    print("="*60)
    print(f"[配置] DATA_PATH={DATA_PATH}")
    print(f"[配置] DEVICE={DEVICE}")
    print(f"[配置] Neural ODE: hidden={NEURAL_ODE_HIDDEN_DIM}, layers={NEURAL_ODE_NUM_LAYERS}")
    print(f"[配置] 数据质量: Z-score阈值={OUTLIER_ZSCORE_THRESHOLD}")
    print(f"[配置] 特征工程: ratio={USE_RATIO_FEATURES}, trend={USE_TREND_FEATURES}")
    print(f"[配置] 数据增强: enabled={USE_DATA_AUGMENTATION}, noise={AUGMENT_NOISE_RATIO}")
    print(f"[V9新增] 药物效力参数将通过训练自动学习")

    dirs = {
        'task1_data': os.path.join(output_dir, 'task1', 'data'),
        'task1_img': os.path.join(output_dir, 'task1', 'images'),
        'task2_data': os.path.join(output_dir, 'task2', 'data'),
        'task2_img': os.path.join(output_dir, 'task2', 'images')
    }

    for d in dirs.values():
        if not os.path.exists(d):
            os.makedirs(d)

    print(f"结果将保存至: {output_dir}")
    print(f"CPU核心数: {mp.cpu_count()}, GPU可用: {torch.cuda.is_available()}")

    # ==========================================
    # 1. 数据加载与质量增强
    # ==========================================
    print("\n=== 1. 数据加载与质量增强 ===")

    try:
        df = pd.read_csv(DATA_PATH)
        print(f"已加载数据集: {len(df)} 条记录")
    except FileNotFoundError:
        raise FileNotFoundError(f"数据文件未找到: {DATA_PATH}")

    # 患者抽样
    patient_ids = df['PatientID'].dropna().unique()
    if 0 < SAMPLE_PATIENT_FRACTION < 1.0:
        sample_size = max(1, int(len(patient_ids) * SAMPLE_PATIENT_FRACTION))
        sampled = np.random.choice(patient_ids, size=sample_size, replace=False)
        df = df[df['PatientID'].isin(sampled)].reset_index(drop=True)
        print(f"[抽样] 选取 {len(sampled)} 名患者, {len(df)} 条记录")

    # ===== V8新增: 数据质量增强 =====
    print("\n--- V8: 应用数据质量增强 ---")
    quality_enhancer = DataQualityEnhancer(zscore_threshold=OUTLIER_ZSCORE_THRESHOLD)

    # 步骤1: 业务规则验证
    print("[V8] 验证业务规则...")
    quality_enhancer.validate_business_rules(df)

    # 步骤2: 处理CD4极端值 (>2000) - 已禁用
    if USE_OUTLIER_REMOVAL:
        print("[V8] 处理CD4极端值...")
        df = quality_enhancer.handle_cd4_extreme_values(df)
    else:
        print("[V8] 跳过CD4极端值处理 (USE_OUTLIER_REMOVAL=False)")

    # 步骤3: 基础预处理
    def preprocess_data_v9(df):
        df_clean = df.copy()

        # 删除关键值缺失的行
        df_clean.dropna(subset=['CD4', 'VL'], inplace=True)

        # 处理负值 (业务规则)
        df_clean.loc[df_clean['VL'] < 0, 'VL'] = 1
        df_clean.loc[df_clean['CD4'] < 0, 'CD4'] = 1

        # VL对数变换 (处理右偏分布)
        df_clean['logVL'] = np.log10(df_clean['VL'] + 1)

        # 删除剩余NaN
        cols_to_fill = ['CD4', 'VL', 'Rel CD4']
        df_clean.dropna(subset=cols_to_fill, inplace=True)

        if 'PatientID' in df_clean.columns:
            df_clean = df_clean.sample(frac=1.0, random_state=42).reset_index(drop=True)
        return df_clean

    df_processed = preprocess_data_v9(df)

    # 步骤4: 使用Z-score处理异常值 - 已禁用
    if USE_OUTLIER_REMOVAL:
        print("[V8] 使用Z-score方法处理异常值...")
        df_processed = quality_enhancer.handle_outliers_zscore(
            df_processed,
            columns=['VL', 'CD4', 'logVL'],
            clip_method='winsorize'
        )
        # 裁剪后重新计算logVL
        df_processed['logVL'] = np.log10(df_processed['VL'] + 1)
    else:
        print("[V8] 跳过Z-score异常值处理 (USE_OUTLIER_REMOVAL=False)")

    print(f"[数据] 预处理后: {len(df_processed)} 条记录, {df_processed['PatientID'].nunique()} 名患者")
    print(f"logVL范围: [{df_processed['logVL'].min():.2f}, {df_processed['logVL'].max():.2f}]")
    print(f"CD4范围: [{df_processed['CD4'].min():.0f}, {df_processed['CD4'].max():.0f}]")

    drug_cols = DRUG_COLS

    # ==========================================
    # 1.1 药物分类系统
    # ==========================================
    print("\n=== 1.1 构建药物分类系统 ===")

    def analyze_drug_combinations(df, drug_cols):
        drug_combinations = df[drug_cols].drop_duplicates()
        action_map = {tuple(row): i for i, row in enumerate(drug_combinations.values)}
        idx_to_action = {i: tuple(row) for i, row in enumerate(drug_combinations.values)}

        action_features = {}
        for action_id, combo in idx_to_action.items():
            features = {
                'n_drugs': 0,
                'weighted_score': 0.0,
                'has_ini': 0,
                'has_nnrti': 0,
                'has_pi': 0,
                'has_pken': 0
            }

            for i, (col, val) in enumerate(zip(drug_cols, combo)):
                drug_present = False
                if isinstance(val, (int, float)):
                    if not np.isnan(val) and val > 0:
                        drug_present = True
                elif isinstance(val, str):
                    if val not in ['', 'None', 'nan', '0']:
                        drug_present = True

                if drug_present:
                    features['n_drugs'] += 1
                    features['weighted_score'] += DRUG_CATEGORY_WEIGHTS[col]

                    if 'INI' in col:
                        features['has_ini'] = 1
                    elif 'NNRTI' in col:
                        features['has_nnrti'] = 1
                    elif 'PI' in col:
                        features['has_pi'] = 1
                    elif 'pk-En' in col:
                        features['has_pken'] = 1

            if features['n_drugs'] == 0:
                features['n_drugs'] = 1
                features['weighted_score'] = DRUG_CATEGORY_WEIGHTS['Base Drug Combo']

            action_features[action_id] = features

        return action_map, idx_to_action, action_features

    action_map, idx_to_action, action_features = analyze_drug_combinations(df_processed, drug_cols)
    df_processed['Action'] = df_processed.apply(
        lambda row: action_map.get(tuple(row[drug_cols].values), 0), axis=1
    )
    num_actions = len(action_map)
    print(f"动作空间大小: {num_actions}")

    action_drug_count = {i: action_features[i]['n_drugs'] for i in range(num_actions)}

    def add_history_features(df):
        df_hist = df.copy()
        df_hist = df_hist.sort_values(['PatientID', 'Timestep'])
        df_hist['Prev_VL'] = df_hist.groupby('PatientID')['VL'].shift(1)
        df_hist['Prev_CD4'] = df_hist.groupby('PatientID')['CD4'].shift(1)
        df_hist['Prev_logVL'] = df_hist.groupby('PatientID')['logVL'].shift(1)
        df_hist['Prev_Action'] = df_hist.groupby('PatientID')['Action'].shift(1)
        df_hist.fillna(0, inplace=True)
        return df_hist

    df_enhanced = add_history_features(df_processed)

    # ===== V8新增: 特征工程 =====
    print("\n--- V8: 应用特征工程 ---")
    df_enhanced = quality_enhancer.add_feature_engineering(df_enhanced)

    # 打印新特征
    new_features = [col for col in df_enhanced.columns if col not in df_processed.columns]
    print(f"[V8] 添加了 {len(new_features)} 个工程特征: {new_features[:5]}...")

    df_enhanced.to_csv(os.path.join(dirs['task1_data'], 'task1_df_enhanced_v9.csv'), index=False)

    # 状态缩放器 - 使用RobustScaler更好地处理异常值
    if USE_ROBUST_SCALER:
        print("[V8] 使用RobustScaler提升异常值鲁棒性")
        state_scaler = RobustScaler()
    else:
        state_scaler = StandardScaler()

    state_scaler.fit(df_enhanced[['logVL', 'CD4']])

    # 对于RobustScaler，使用center_和scale_代替mean_和scale_
    if hasattr(state_scaler, 'center_'):
        STATE_MEAN = state_scaler.center_
        STATE_SCALE = state_scaler.scale_
    else:
        STATE_MEAN = state_scaler.mean_
        STATE_SCALE = state_scaler.scale_

    df_enhanced[['logVL_std', 'CD4_std']] = state_scaler.transform(df_enhanced[['logVL', 'CD4']])

    # CD4变化统计
    cd4_changes_flat = []
    for pid, group in df_enhanced.groupby('PatientID'):
        group = group.sort_values('Timestep')
        cd4_diff_std = group['CD4_std'].diff().dropna().abs().values
        cd4_changes_flat.extend(cd4_diff_std)
    cd4_changes_flat = np.array(cd4_changes_flat)
    global_cd4_median = np.median(cd4_changes_flat) if len(cd4_changes_flat) > 0 else 0
    global_cd4_iqr = np.percentile(cd4_changes_flat, 75) - np.percentile(cd4_changes_flat, 25) if len(cd4_changes_flat) > 0 else 1.0
    if global_cd4_iqr == 0:
        global_cd4_iqr = 1.0
    print(f"全局CD4变化统计: Median={global_cd4_median:.2f}, IQR={global_cd4_iqr:.2f}")

    # 保存质量报告
    quality_report = quality_enhancer.get_quality_report()
    with open(os.path.join(dirs['task1_data'], 'data_quality_report_v9.txt'), 'w', encoding='utf-8') as f:
        f.write("V8数据质量增强报告\n")
        f.write("="*50 + "\n")
        for key, value in quality_report.items():
            f.write(f"{key}: {value}\n")
    print(f"[V8] 质量报告已保存")

    # ==========================================
    # 2. 因果推断 (IPW)
    # ==========================================
    print("\n=== 2. 因果推断 (IPW) ===")

    class PropensityNet(nn.Module):
        def __init__(self, input_dim, output_dim):
            super(PropensityNet, self).__init__()
            self.fc = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, output_dim),
                nn.Softmax(dim=1)
            )
        def forward(self, x):
            return self.fc(x)

    # V8: 使用更多特征计算倾向性得分
    feature_cols = ['logVL', 'CD4', 'Rel CD4', 'Gender', 'Ethnic', 'Prev_logVL', 'Prev_CD4']

    # 如果可用，添加工程特征
    if USE_RATIO_FEATURES and 'VL_CD4_Ratio' in df_enhanced.columns:
        feature_cols.append('VL_CD4_Ratio')
    if USE_TREND_FEATURES and 'VL_Delta' in df_enhanced.columns:
        feature_cols.extend(['VL_Delta', 'CD4_Delta'])

    scaler = StandardScaler()
    X_ps = scaler.fit_transform(df_enhanced[feature_cols])
    y_ps = df_enhanced['Action'].values

    X_tensor = torch.FloatTensor(X_ps)
    y_tensor = torch.LongTensor(y_ps)

    ps_net = PropensityNet(len(feature_cols), num_actions)
    ps_optimizer = optim.Adam(ps_net.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print(f"训练倾向性得分模型，使用 {len(feature_cols)} 个特征...")
    for epoch in range(10):
        ps_optimizer.zero_grad()
        outputs = ps_net(X_tensor)
        loss = criterion(outputs, y_tensor)
        loss.backward()
        ps_optimizer.step()

    with torch.no_grad():
        ps_probs = ps_net(X_tensor)
        ps_scores = ps_probs.gather(1, y_tensor.unsqueeze(1)).squeeze().numpy()
    ps_scores = np.clip(ps_scores, 0.01, 0.99)
    df_enhanced['PS_Weight'] = 1.0 / ps_scores

    df_enhanced['Next_VL'] = df_enhanced.groupby('PatientID')['VL'].shift(-1)
    df_enhanced['Next_CD4'] = df_enhanced.groupby('PatientID')['CD4'].shift(-1)
    df_enhanced['Outcome_B'] = ((df_enhanced['Next_VL'] < 400) & (df_enhanced['Next_CD4'] > 500)).astype(float)

    df_causal = df_enhanced.dropna(subset=['Outcome_B'])
    causal_factors_ipw = {}
    for action_id in range(num_actions):
        subset = df_causal[df_causal['Action'] == action_id]
        if len(subset) > 0:
            weighted_mean = (subset['Outcome_B'] * subset['PS_Weight']).sum() / subset['PS_Weight'].sum()
            causal_factors_ipw[action_id] = weighted_mean

    if len(causal_factors_ipw) > 0:
        vals = list(causal_factors_ipw.values())
        print(f"[因果] IPW非空动作数={len(causal_factors_ipw)}, 均值={np.mean(vals):.4f}")

    causal_df = pd.DataFrame(list(causal_factors_ipw.items()), columns=['Action', 'CausalFactor'])
    causal_df.to_csv(os.path.join(dirs['task1_data'], 'task1_causal_factors_ipw_v9.csv'), index=False)

    # ==========================================
    # 3. Neural ODE训练
    # ==========================================
    print("\n=== 3. Neural ODE训练 ===")

    # V9: 使用 num_drugs 参数，让模型学习每种药物的效力
    num_drugs = len(drug_cols)
    print(f"[V10] 药物类别数量: {num_drugs}")
    print(f"[V10] 药物类别: {drug_cols}")
    print(f"[V10] 总药物效力参数: {TOTAL_DRUG_EFFICACY_PARAMS} (6+4+4+6+2=22)")

    ode_func = HybridNeuralODEFunc(
        state_dim=2,
        drug_options=DRUG_OPTIONS,  # V10: 传入具体药物配置
        use_interaction=True         # V10: 启用类别间交互
    )
    neural_ode_model = NeuralODEModel(ode_func, method='euler', rtol=1e-3, atol=1e-4)

    trainer = NeuralODETrainer(neural_ode_model, device=DEVICE)

    # V8: 在Neural ODE训练前应用数据增强
    if USE_DATA_AUGMENTATION:
        print("[V8] 为Neural ODE训练应用数据增强...")
        df_for_training = quality_enhancer.augment_data(df_enhanced)
        print(f"[V8] 增强后训练数据: {len(df_for_training)} 条记录")
    else:
        df_for_training = df_enhanced

    # V10: 传入 idx_to_action 和 drug_cols 用于构建药物索引
    training_sequences = trainer.prepare_training_data(
        df_for_training, causal_factors_ipw, action_features,
        idx_to_action=idx_to_action,
        drug_cols=drug_cols,
        max_patients=NEURAL_ODE_MAX_PATIENTS
    )

    # V10: 存储学习到的药物效力
    learned_drug_efficacy = None

    if len(training_sequences) > 0:
        training_result = trainer.train(
            training_sequences,
            epochs=NEURAL_ODE_EPOCHS,
            lr=NEURAL_ODE_LR,
            batch_size=NEURAL_ODE_BATCH_SIZE
        )

        neural_ode_info = {
            'best_loss': training_result['best_loss'],
            'time': training_result['time'],
            'state_mean': training_result['state_mean'].tolist(),
            'state_std': training_result['state_std'].tolist()
        }

        plt.figure(figsize=(10, 5))
        plt.plot(training_result['loss_history'], label='Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title('Neural ODE Training Loss (V10 - Pure Physics Model)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(dirs['task1_img'], 'neural_ode_training_loss_v10.png'), dpi=150)
        plt.close()

        # V10: 打印所有学习到的参数
        if hasattr(ode_func, 'print_learned_params'):
            ode_func.print_learned_params()

        # V10: 获取并保存学习到的参数
        if hasattr(ode_func, 'get_learned_params'):
            learned_params = ode_func.get_learned_params()

            # 保存动力学参数
            dynamics_df = pd.DataFrame([learned_params['dynamics']])
            dynamics_df.to_csv(os.path.join(dirs['task1_data'], 'learned_dynamics_params_v10.csv'), index=False)

            # 保存药物效力参数
            drug_efficacy_df = pd.DataFrame({
                'Drug': list(learned_params['drug_efficacy'].keys()),
                'Learned_Efficacy': list(learned_params['drug_efficacy'].values())
            })
            drug_efficacy_df.to_csv(os.path.join(dirs['task1_data'], 'learned_drug_efficacy_v10.csv'), index=False)

            # 保存药物交互矩阵
            interaction = ode_func.get_interaction_matrix().detach().cpu().numpy()
            interaction_df = pd.DataFrame(
                interaction,
                index=ode_func.drug_names,
                columns=ode_func.drug_names
            )
            interaction_df.to_csv(os.path.join(dirs['task1_data'], 'learned_drug_interaction_v10.csv'))

            print(f"\n[V10] 参数已保存:")
            print(f"  - learned_dynamics_params_v10.csv (动力学参数)")
            print(f"  - learned_drug_efficacy_v10.csv (药物效力)")
            print(f"  - learned_drug_interaction_v10.csv (药物交互矩阵)")

    else:
        print("[警告] 训练序列不足，跳过Neural ODE训练")
        neural_ode_info = {'best_loss': float('inf'), 'time': 0}

    # ==========================================
    # 4. 奖励函数
    # ==========================================
    print("\n=== 4. 定义奖励函数 ===")

    calculate_reward = build_reward_fn(
        STATE_MEAN,
        STATE_SCALE,
        STATE_EPS,
        global_cd4_median,
        global_cd4_iqr,
        REWARD_WEIGHTS
    )
    print("奖励函数已定义")

    # ==========================================
    # 5. 仿真环境 (Neural ODE)
    # ==========================================
    print("\n=== 5. 初始化仿真环境 (Neural ODE) ===")

    class HIVPatientEnvV9:
        """V10版 HIV患者环境 (使用Neural ODE + 22个具体药物效力)"""

        def __init__(self, initial_state=None, neural_ode_model=None,
                     state_mean=None, state_std=None,
                     causal_factors=None, action_features=None,
                     action_drug_count=None, reward_fn=None,
                     idx_to_action=None, drug_cols=None):

            self.initial_vl = initial_state[0] if initial_state is not None else 1000
            self.initial_cd4 = initial_state[1] if initial_state is not None else 500

            self.neural_ode_model = neural_ode_model
            self.ode_func = neural_ode_model.ode_func if neural_ode_model is not None else None
            self.state_mean = state_mean if state_mean is not None else torch.zeros(2)
            self.state_std = state_std if state_std is not None else torch.ones(2)

            self._state_mean_np = self.state_mean.cpu().numpy() if torch.is_tensor(self.state_mean) else self.state_mean
            self._state_std_np = self.state_std.cpu().numpy() if torch.is_tensor(self.state_std) else self.state_std

            self.causal_factors = causal_factors or {}
            self.action_features = action_features or {}
            self.action_drug_count = action_drug_count or {}

            # V10: 用于获取药物索引
            self.idx_to_action = idx_to_action or {}
            self.drug_cols = drug_cols or DRUG_COLS
            self.num_categories = len(self.drug_cols)

            if reward_fn is None:
                raise ValueError("未提供奖励函数")
            self.reward_fn = reward_fn

            self.previous_vl = self.initial_vl
            self.previous_cd4 = self.initial_cd4
            self.previous_action = None
            self.time_step = 0

        def reset(self):
            self.vl = self.initial_vl
            self.cd4 = self.initial_cd4
            self.previous_vl = self.initial_vl
            self.previous_cd4 = self.initial_cd4
            self.previous_action = None
            self.time_step = 0
            return self._get_obs()

        def _get_obs(self):
            log_vl = np.log10(self.vl + 1)
            return np.array([log_vl, self.cd4], dtype=np.float32)

        def _get_drug_indices(self, action):
            """V10: 获取动作对应的具体药物索引"""
            return get_drug_indices_from_action(action, self.idx_to_action, self.drug_cols)

        def _get_drug_vector(self, action):
            """V9兼容: 获取动作对应的药物向量 (0/1)"""
            return get_drug_vector_from_action(action, self.idx_to_action, self.drug_cols)

        def step(self, action):
            # V10: 获取具体药物索引
            drug_indices = self._get_drug_indices(action)

            # 兼容旧接口: 同时计算传统效力
            effect = compute_drug_effect(action, self.causal_factors, self.action_features)

            self.previous_vl = self.vl
            self.previous_cd4 = self.cd4

            if self.ode_func is not None and USE_FAST_EULER_IN_ENV:
                with torch.no_grad():
                    log_vl = np.log10(self.vl + 1)
                    state = np.array([log_vl, self.cd4], dtype=np.float32)
                    state_norm = (state - self._state_mean_np) / (self._state_std_np + 1e-6)

                    try:
                        # V10: 优先使用药物索引
                        if hasattr(self.ode_func, 'set_drug_indices'):
                            next_state_norm = self.ode_func.fast_euler_step(
                                state_norm, drug_indices=drug_indices, dt=1.0, sub_steps=EULER_SUB_STEPS
                            )
                        else:
                            next_state_norm = self.ode_func.fast_euler_step(
                                state_norm, drug_effect=effect, dt=1.0, sub_steps=EULER_SUB_STEPS
                            )
                        next_state = next_state_norm * (self._state_std_np + 1e-6) + self._state_mean_np
                        next_log_vl = next_state[0]
                        next_cd4 = next_state[1]
                        next_vl = 10 ** next_log_vl - 1
                    except Exception:
                        next_vl = self.vl * (1 - effect * 0.3)
                        next_cd4 = self.cd4 * (1 + 0.05 * (1 - self.vl / 2000))

            elif self.neural_ode_model is not None:
                with torch.no_grad():
                    log_vl = np.log10(self.vl + 1)
                    state = torch.tensor([[log_vl, self.cd4]], dtype=torch.float32, device=DEVICE)
                    state_norm = (state - self.state_mean.to(DEVICE)) / (self.state_std.to(DEVICE) + 1e-6)

                    t = torch.tensor([0.0, 1.0], device=DEVICE)

                    try:
                        # V9: 优先使用药物向量
                        if hasattr(self.ode_func, 'set_drug_vector'):
                            drug_vector_tensor = torch.tensor(drug_vector, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                            self.ode_func.set_drug_vector(drug_vector_tensor)
                            self.ode_func.drug_effect = None
                            solution = self.neural_ode_model(state_norm.squeeze(0), t, drug_effect=None)
                        else:
                            drug_effect_tensor = torch.tensor([effect], device=DEVICE)
                            solution = self.neural_ode_model(state_norm.squeeze(0), t, drug_effect=drug_effect_tensor)

                        next_state_norm = solution[-1]
                        next_state = next_state_norm * (self.state_std.to(DEVICE) + 1e-6) + self.state_mean.to(DEVICE)
                        next_log_vl = next_state[0].item()
                        next_cd4 = next_state[1].item()
                        next_vl = 10 ** next_log_vl - 1
                    except Exception:
                        next_vl = self.vl * (1 - effect * 0.3)
                        next_cd4 = self.cd4 * (1 + 0.05 * (1 - self.vl / 2000))
            else:
                next_vl = self.vl * (1 - effect * 0.3)
                next_cd4 = self.cd4 * (1 + 0.05 * (1 - self.vl / 2000))

            next_vl += np.random.normal(0, ENV_NOISE_SIGMA[0])
            next_cd4 += np.random.normal(0, ENV_NOISE_SIGMA[1])

            # V8: 应用业务规则裁剪
            next_vl = np.clip(next_vl, 1, VL_CLIP_MAX)
            next_cd4 = np.clip(next_cd4, 1, CD4_MAX_VALID)

            self.vl = float(next_vl)
            self.cd4 = float(next_cd4)
            self.time_step += 1

            N_drug = self.action_drug_count.get(action, 3)
            I_switch = 1 if self.previous_action is not None and action != self.previous_action else 0

            reward = self.reward_fn(self.cd4, self.vl, self.previous_cd4, N_drug, I_switch)

            self.previous_action = action
            done = self.time_step >= ENV_MAX_STEPS

            return self._get_obs(), reward, done, {
                'vl': self.vl,
                'cd4': self.cd4,
                'logVL': np.log10(self.vl + 1),
                'n_drug': N_drug,
                'switched': I_switch,
                'drug_effect': effect
            }

    # ==========================================
    # 6. 强化学习训练
    # ==========================================
    print("\n=== 6. 强化学习 (RL) 训练 ===")

    rl_scaler = state_scaler
    rl_mean = torch.FloatTensor(STATE_MEAN)
    rl_std = torch.FloatTensor(STATE_SCALE)

    if hasattr(trainer, 'state_mean'):
        node_state_mean = trainer.state_mean
        node_state_std = trainer.state_std
    else:
        node_state_mean = torch.zeros(2)
        node_state_std = torch.ones(2)

    env_common_kwargs = {
        'neural_ode_model': neural_ode_model,
        'state_mean': node_state_mean,
        'state_std': node_state_std,
        'causal_factors': causal_factors_ipw,
        'action_features': action_features,
        'action_drug_count': action_drug_count,
        'reward_fn': calculate_reward,
        'idx_to_action': idx_to_action,  # V9新增
        'drug_cols': drug_cols             # V9新增
    }

    print(f"归一化参数:")
    print(f"  logVL: center={STATE_MEAN[0]:.4f}, scale={STATE_SCALE[0]:.4f}")
    print(f"  CD4:   center={STATE_MEAN[1]:.4f}, scale={STATE_SCALE[1]:.4f}")

    class ComplexPolicyNetwork(nn.Module):
        def __init__(self, state_dim, action_dim):
            super(ComplexPolicyNetwork, self).__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, 512),
                nn.ReLU(),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, action_dim),
                nn.Softmax(dim=-1)
            )
        def forward(self, x):
            return self.net(x)

    state_dim = 2
    agent = ComplexPolicyNetwork(state_dim, num_actions)
    optimizer = optim.Adam(agent.parameters(), lr=RL_LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=RL_LR_STEP_SIZE, gamma=RL_LR_GAMMA)

    def train_rl_in_simulator(agent, num_episodes=RL_EPISODES):
        rewards_history = []
        best_avg_reward = float('-inf')

        for episode in range(num_episodes):
            init_vl = np.random.uniform(100, 10000)
            init_cd4 = np.random.uniform(200, 800)

            env = HIVPatientEnvV9(
                initial_state=[init_vl, init_cd4],
                **env_common_kwargs
            )
            state = env.reset()

            log_probs = []
            rewards = []

            done = False
            while not done:
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                state_norm = (state_tensor - rl_mean) / (rl_std + 1e-6)

                probs = agent(state_norm)
                m = Categorical(probs)
                action = m.sample()
                log_prob = m.log_prob(action)

                next_state, reward, done, _ = env.step(action.item())

                log_probs.append(log_prob)
                rewards.append(reward)
                state = next_state

            R = 0
            returns = []
            for r in rewards[::-1]:
                R = r + RL_DISCOUNT * R
                returns.insert(0, R)
            returns = torch.tensor(returns)
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)

            loss = 0
            for log_prob, R in zip(log_probs, returns):
                loss -= log_prob * R

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=RL_CLIP_MAXNORM)
            optimizer.step()
            scheduler.step()

            rewards_history.append(sum(rewards))

            if (episode+1) % 100 == 0:
                avg_reward = np.mean(rewards_history[-100:])
                current_lr = optimizer.param_groups[0]['lr']
                print(f"Episode {episode+1}/{num_episodes}, "
                      f"总奖励: {sum(rewards):.2f}, "
                      f"平均(100): {avg_reward:.2f}, "
                      f"LR: {current_lr:.6f}")

                if avg_reward > best_avg_reward:
                    best_avg_reward = avg_reward
                    torch.save(agent.state_dict(),
                              os.path.join(dirs['task1_data'], 'best_policy_model_v9.pt'))

        # 绘制训练曲线
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.plot(rewards_history, alpha=0.4, label='Episode Reward')
        window = 50
        if len(rewards_history) >= window:
            moving_avg = np.convolve(rewards_history, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(rewards_history)), moving_avg, 'r-',
                    linewidth=2, label=f'Moving Avg ({window})')
        plt.title("Training Rewards (V8 - Data Quality Enhanced)")
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.hist(rewards_history[-500:], bins=30, alpha=0.7, edgecolor='black')
        plt.title("Reward Distribution (Last 500 Episodes)")
        plt.xlabel("Total Reward")
        plt.ylabel("Frequency")
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(dirs['task1_img'], 'task1_rl_training_rewards_v9.png'), dpi=150)
        plt.close()

        pd.DataFrame(rewards_history, columns=['Reward']).to_csv(
            os.path.join(dirs['task1_data'], 'task1_rl_training_rewards_v9.csv'), index=False)

    train_rl_in_simulator(agent, num_episodes=RL_EPISODES)

    # ==========================================
    # 7. 评估
    # ==========================================

    def evaluate_rl_on_real_data(agent, trajectories):
        matches = 0
        total_steps = 0

        with torch.no_grad():
            for traj in trajectories[:100]:
                states = traj['states'][:, :2]
                real_actions = traj['actions']

                states_tensor = torch.FloatTensor(states)
                probs = agent(states_tensor)
                pred_actions = torch.argmax(probs, dim=1).numpy()

                matches += np.sum(pred_actions == real_actions)
                total_steps += len(real_actions)

        consistency = matches/total_steps if total_steps > 0 else 0


    trajectories = []
    df_norm = df_enhanced.copy()
    df_norm[['logVL', 'CD4']] = state_scaler.transform(df_norm[['logVL', 'CD4']])

    for pid, group in df_norm.groupby('PatientID'):
        group = group.sort_values('Timestep')
        traj = {
            'states': group[['logVL', 'CD4']].values,
            'actions': group['Action'].values
        }
        trajectories.append(traj)

    evaluate_rl_on_real_data(agent, trajectories)

    def run_simulation_analysis(agent, agent_type='rl', num_episodes=50):
        results = {
            'total_reward': [],
            'final_vl': [],
            'final_cd4': [],
            'final_logVL': [],
            'num_switches': [],
            'avg_drug_effect': []
        }

        for _ in range(num_episodes):
            init_vl = np.random.uniform(2000, 10000)
            init_cd4 = np.random.uniform(200, 400)

            env = HIVPatientEnvV9(
                initial_state=[init_vl, init_cd4],
                **env_common_kwargs
            )
            state = env.reset()

            ep_reward = 0
            switches = 0
            drug_effects = []

            done = False
            while not done:
                if agent_type == 'rl':
                    with torch.no_grad():
                        state_norm = (torch.FloatTensor(state).unsqueeze(0) - rl_mean) / (rl_std + 1e-6)
                        probs = agent(state_norm)
                        action = torch.argmax(probs).item()
                elif agent_type == 'random':
                    action = np.random.choice(num_actions)

                next_state, reward, done, info = env.step(action)
                ep_reward += reward
                state = next_state
                switches += info.get('switched', 0)
                drug_effects.append(info.get('drug_effect', 0.5))

            results['total_reward'].append(ep_reward)
            results['final_vl'].append(info['vl'])
            results['final_cd4'].append(info['cd4'])
            results['final_logVL'].append(info['logVL'])
            results['num_switches'].append(switches)
            results['avg_drug_effect'].append(np.mean(drug_effects))

        return results

    rl_results = run_simulation_analysis(agent, 'rl', num_episodes=100)
    base_results = run_simulation_analysis(agent, 'random', num_episodes=100)

    rl_df = pd.DataFrame({'TotalReward': rl_results['total_reward'], 'Group': 'RL'})
    base_df = pd.DataFrame({'TotalReward': base_results['total_reward'], 'Group': 'Baseline'})
    comparison_df = pd.concat([rl_df, base_df])
    comparison_df.to_csv(os.path.join(dirs['task1_data'], 'analysis_comparison_metrics_v9.csv'), index=False)

    def calculate_long_term_quality(vl_traj, cd4_traj, actions_traj, patient_id=None):
        n_steps = len(vl_traj)
        if n_steps == 0:
            return 0

        total_reward = 0
        prev_cd4 = cd4_traj[0] if len(cd4_traj) > 0 else 500
        prev_action = actions_traj[0] if len(actions_traj) > 0 else 0

        for i in range(min(len(vl_traj), len(cd4_traj))):
            V_t = vl_traj[i]
            C_t = cd4_traj[i]

            action = actions_traj[i] if i < len(actions_traj) else prev_action
            N_drug = action_drug_count.get(action, 3)
            I_switch = 1 if i > 0 and action != prev_action else 0

            step_reward = calculate_reward(C_t, V_t, prev_cd4, N_drug, I_switch)
            total_reward += step_reward

            prev_cd4 = C_t
            prev_action = action

        return total_reward

    def simulate_long_term(agent, strategy_type='rl', horizon=48, initial_state=None):
        if initial_state is None:
            initial_state = [np.random.uniform(1000, 100000), np.random.uniform(200, 400)]

        env = HIVPatientEnvV9(
            initial_state=initial_state,
            **env_common_kwargs
        )
        state = env.reset()

        vl_traj = [10**(state[0]) - 1]
        cd4_traj = [state[1]]
        actions_traj = []

        fixed_action = np.random.choice(num_actions)

        for t in range(horizon):
            if strategy_type == 'rl':
                with torch.no_grad():
                    state_norm = (torch.FloatTensor(state).unsqueeze(0) - rl_mean) / (rl_std + 1e-6)
                    probs = agent(state_norm)
                    action = torch.argmax(probs).item()
            elif strategy_type == 'fixed':
                action = fixed_action
            else:
                action = 0

            next_state, reward, done, info = env.step(action)
            state = next_state

            vl_traj.append(info['vl'])
            cd4_traj.append(info['cd4'])
            actions_traj.append(action)

        quality_score = calculate_long_term_quality(vl_traj, cd4_traj, actions_traj)
        return {'vl': vl_traj, 'cd4': cd4_traj, 'actions': actions_traj, 'score': quality_score}

    results_t2 = {'rl': [], 'historical': [], 'fixed': []}
    trajectories_t2 = {
        'rl_vl': [], 'rl_cd4': [],
        'hist_vl': [], 'hist_cd4': [],
        'fixed_vl': [], 'fixed_cd4': []
    }
    patients_groups = [g for _, g in df_enhanced.groupby('PatientID') if len(g) >= 20]
    num_patients = len(patients_groups)

    if num_patients > 0:
        selected_indices = np.random.choice(num_patients, size=min(100, num_patients), replace=False)
        selected_patients = [patients_groups[i] for i in selected_indices]


        for group in selected_patients:
            group = group.sort_values('Timestep')
            patient_id = group['PatientID'].iloc[0]
            hist_vl = group['VL'].values
            hist_cd4 = group['CD4'].values
            hist_actions = group['Action'].values

            hist_score = calculate_long_term_quality(hist_vl, hist_cd4, hist_actions, patient_id=patient_id)
            results_t2['historical'].append(hist_score)

            initial_state = [hist_vl[0], hist_cd4[0]]
            horizon = len(group)

            res_rl = simulate_long_term(agent, 'rl', horizon=horizon, initial_state=initial_state)
            results_t2['rl'].append(res_rl['score'])

            res_fixed = simulate_long_term(agent, 'fixed', horizon=horizon, initial_state=initial_state)
            results_t2['fixed'].append(res_fixed['score'])

            # 存储轨迹数据用于绘图
            trajectories_t2['rl_vl'].append(res_rl['vl'])
            trajectories_t2['rl_cd4'].append(res_rl['cd4'])
            trajectories_t2['hist_vl'].append(hist_vl.tolist())
            trajectories_t2['hist_cd4'].append(hist_cd4.tolist())
            trajectories_t2['fixed_vl'].append(res_fixed['vl'])
            trajectories_t2['fixed_cd4'].append(res_fixed['cd4'])

        scores_df = pd.DataFrame({
            'RL_Score': results_t2['rl'],
            'Historical_Score': results_t2['historical'],
            'Fixed_Score': results_t2['fixed']
        })
        scores_df.to_csv(os.path.join(dirs['task2_data'], 'task2_long_term_scores_v9.csv'), index=False)

        plt.figure(figsize=(10, 6))
        plt.boxplot([results_t2['rl'], results_t2['historical'], results_t2['fixed']],
                    labels=['RL (Dynamic)', 'Historical (Baseline)', 'Fixed Strategy'])
        plt.title('Treatment Quality Comparison (V8 - Data Quality Enhanced)')
        plt.ylabel('Quality Score')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.savefig(os.path.join(dirs['task2_img'], 'task2_quality_boxplot_v9.png'), dpi=150)
        plt.close()


        def compute_avg_trajectory(traj_list, max_len=48):
            padded = []
            for traj in traj_list:
                if len(traj) >= max_len:
                    padded.append(traj[:max_len])
                else:
                    padded.append(list(traj) + [traj[-1]] * (max_len - len(traj)))
            return np.mean(padded, axis=0), np.std(padded, axis=0)

        common_horizon = min(48, min(len(t) for t in trajectories_t2['rl_vl']) if trajectories_t2['rl_vl'] else 48)

        rl_vl_mean, rl_vl_std = compute_avg_trajectory(trajectories_t2['rl_vl'], common_horizon)
        hist_vl_mean, hist_vl_std = compute_avg_trajectory(trajectories_t2['hist_vl'], common_horizon)
        fixed_vl_mean, fixed_vl_std = compute_avg_trajectory(trajectories_t2['fixed_vl'], common_horizon)

        time_steps = np.arange(common_horizon)

        plt.figure(figsize=(12, 6))
        plt.semilogy(time_steps, rl_vl_mean, 'b-', linewidth=2, label='RL (Dynamic)')
        plt.fill_between(time_steps,
                         np.maximum(rl_vl_mean - rl_vl_std, 1),
                         rl_vl_mean + rl_vl_std,
                         alpha=0.2, color='blue')
        plt.semilogy(time_steps, hist_vl_mean, 'r--', linewidth=2, label='Historical (Baseline)')
        plt.fill_between(time_steps,
                         np.maximum(hist_vl_mean - hist_vl_std, 1),
                         hist_vl_mean + hist_vl_std,
                         alpha=0.2, color='red')
        plt.semilogy(time_steps, fixed_vl_mean, 'g:', linewidth=2, label='Fixed Strategy')
        plt.fill_between(time_steps,
                         np.maximum(fixed_vl_mean - fixed_vl_std, 1),
                         fixed_vl_mean + fixed_vl_std,
                         alpha=0.2, color='green')
        plt.axhline(y=200, color='k', linestyle='--', alpha=0.5, label='Detection Limit (200)')
        plt.xlabel('Time Step (Weeks)')
        plt.ylabel('Viral Load (copies/mL) - Log Scale')
        plt.title('Viral Load Trajectory Comparison (V8 - Data Quality Enhanced)')
        plt.legend(loc='upper right')
        plt.grid(True, linestyle='--', alpha=0.6, which='both')
        plt.tight_layout()
        plt.savefig(os.path.join(dirs['task2_img'], 'task2_vl_trajectory_comparison_v9.png'), dpi=150)
        plt.close()

        # ========== CD4细胞计数轨迹对比图 ==========
        rl_cd4_mean, rl_cd4_std = compute_avg_trajectory(trajectories_t2['rl_cd4'], common_horizon)
        hist_cd4_mean, hist_cd4_std = compute_avg_trajectory(trajectories_t2['hist_cd4'], common_horizon)
        fixed_cd4_mean, fixed_cd4_std = compute_avg_trajectory(trajectories_t2['fixed_cd4'], common_horizon)

        plt.figure(figsize=(12, 6))
        plt.plot(time_steps, rl_cd4_mean, 'b-', linewidth=2, label='RL (Dynamic)')
        plt.fill_between(time_steps,
                         rl_cd4_mean - rl_cd4_std,
                         rl_cd4_mean + rl_cd4_std,
                         alpha=0.2, color='blue')
        plt.plot(time_steps, hist_cd4_mean, 'r--', linewidth=2, label='Historical (Baseline)')
        plt.fill_between(time_steps,
                         hist_cd4_mean - hist_cd4_std,
                         hist_cd4_mean + hist_cd4_std,
                         alpha=0.2, color='red')
        plt.plot(time_steps, fixed_cd4_mean, 'g:', linewidth=2, label='Fixed Strategy')
        plt.fill_between(time_steps,
                         fixed_cd4_mean - fixed_cd4_std,
                         fixed_cd4_mean + fixed_cd4_std,
                         alpha=0.2, color='green')
        plt.axhline(y=500, color='k', linestyle='--', alpha=0.5, label='Target CD4 (500)')
        plt.axhline(y=200, color='orange', linestyle='--', alpha=0.5, label='Critical CD4 (200)')
        plt.xlabel('Time Step (Weeks)')
        plt.ylabel('CD4 Count (cells/μL)')
        plt.title('CD4 Count Trajectory Comparison (V8 - Data Quality Enhanced)')
        plt.legend(loc='lower right')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(dirs['task2_img'], 'task2_cd4_trajectory_comparison_v9.png'), dpi=150)
        plt.close()

        vl_reduction_rl = (rl_vl_mean[0] - rl_vl_mean[-1]) / rl_vl_mean[0] * 100 if rl_vl_mean[0] > 0 else 0
        vl_reduction_hist = (hist_vl_mean[0] - hist_vl_mean[-1]) / hist_vl_mean[0] * 100 if hist_vl_mean[0] > 0 else 0
        cd4_increase_rl = rl_cd4_mean[-1] - rl_cd4_mean[0]
        cd4_increase_hist = hist_cd4_mean[-1] - hist_cd4_mean[0]


        from scipy.stats import ttest_rel

        if len(results_t2['rl']) > 1:
            t_stat, p_val = ttest_rel(results_t2['rl'], results_t2['historical'])
            print(f"RL vs Historical: t={t_stat:.4f}, p={p_val:.4f}")

            t_stat2, p_val2 = ttest_rel(results_t2['rl'], results_t2['fixed'])
            print(f"RL vs Fixed: t={t_stat2:.4f}, p={p_val2:.4f}")

        means = {
            'RL': np.mean(results_t2['rl']),
            'Historical': np.mean(results_t2['historical']),
            'Fixed': np.mean(results_t2['fixed'])
        }
        best_strategy = max(means, key=means.get)

    drug_features_df = pd.DataFrame([
        {'Action': k, **v} for k, v in action_features.items()
    ])
    drug_features_df.to_csv(os.path.join(dirs['task1_data'], 'task1_drug_features_v10.csv'), index=False)

    save_dict = {
        'policy_state_dict': agent.state_dict(),
        'neural_ode_state_dict': neural_ode_model.state_dict(),
        'reward_weights': REWARD_WEIGHTS,
        'drug_category_weights': DRUG_CATEGORY_WEIGHTS,
        'num_actions': num_actions,
        'state_center': STATE_MEAN,
        'state_scale': STATE_SCALE,
        'state_space': 'logVL_CD4',
        'version': 'v10_pure_physics_model',
        'data_quality_config': {
            'use_outlier_removal': USE_OUTLIER_REMOVAL,
            'cd4_max_valid': CD4_MAX_VALID,
            'use_ratio_features': USE_RATIO_FEATURES,
            'use_trend_features': USE_TREND_FEATURES,
            'use_data_augmentation': USE_DATA_AUGMENTATION,
            'use_robust_scaler': USE_ROBUST_SCALER
        }
    }

    if hasattr(trainer, 'state_mean'):
        save_dict['node_state_mean'] = trainer.state_mean.cpu().numpy()
        save_dict['node_state_std'] = trainer.state_std.cpu().numpy()

    # V10: 保存所有学习到的参数
    if hasattr(ode_func, 'get_learned_params'):
        learned_params = ode_func.get_learned_params()
        save_dict['learned_params'] = {
            'dynamics': learned_params['dynamics'],
            'drug_efficacy': learned_params['drug_efficacy'],
            'drug_interaction': ode_func.get_interaction_matrix().detach().cpu().numpy().tolist(),
            'total_params': learned_params['total_params']
        }

    torch.save(save_dict, os.path.join(dirs['task1_data'], 'final_model_v10.pt'))

    if hasattr(ode_func, 'print_learned_params'):
        ode_func.print_learned_params()

if __name__ == '__main__':
    mp.freeze_support()
    main()
