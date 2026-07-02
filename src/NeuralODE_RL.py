#!/usr/bin/env python
# coding: utf-8

# # HIV治疗优化模型 - 综合整合版 v7 (Neural ODE版)
#
# ## 核心改进 (基于v5)
# 1. 使用Neural ODE替代传统ODE参数回归
# 2. 神经网络自动学习HIV动力学微分方程
# 3. 药物条件化的Neural ODE，药效作为网络输入
# 4. 更强的模型表达能力，自动捕捉复杂动态
# 5. 保留多进程数据预处理与RL框架

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
import seaborn as sns
import multiprocessing as mp
from functools import partial
import time
import builtins

# Neural ODE依赖
try:
    from torchdiffeq import odeint_adjoint as odeint
    from torchdiffeq import odeint as odeint_normal
    TORCHDIFFEQ_AVAILABLE = True
except ImportError:
    TORCHDIFFEQ_AVAILABLE = False
    from scipy.integrate import odeint as scipy_odeint

# ==========================
# 可调参数集中配置
# ==========================
# 数据与抽样
DATA_PATH = r"D:\myprogram\experience\math\recg\B题\data\HealthGymV2_CbdrhDatathon_ART4HIV(1).csv"
SAMPLE_PATIENT_FRACTION = 0.01  # 按患者抽样比例；Neural ODE训练需要更多数据

# 药物分类权重与列名
DRUG_COLS = ['Base Drug Combo', 'Comp. INI', 'Comp. NNRTI', 'Extra PI', 'Extra pk-En']
DRUG_CATEGORY_WEIGHTS = {
    'Base Drug Combo': 0.30,
    'Comp. INI': 0.25,
    'Comp. NNRTI': 0.20,
    'Extra PI': 0.15,
    'Extra pk-En': 0.10
}

# Neural ODE配置
NEURAL_ODE_HIDDEN_DIM = 128   # 隐藏层维度 (减小以加速)
NEURAL_ODE_NUM_LAYERS = 3    # 网络层数 (减小以加速)
NEURAL_ODE_EPOCHS = 150      # 训练轮数
NEURAL_ODE_LR = 0.0005        # 学习率 (稍大以补偿更少epochs)
NEURAL_ODE_BATCH_SIZE = 64   # 批大小 (增大以加速)
NEURAL_ODE_SEQ_LEN = 4       # 序列长度（用于训练）
NEURAL_ODE_MAX_PATIENTS = 1000  # 最大训练患者数

# 仿真加速配置
USE_FAST_EULER_IN_ENV = True   # 环境中使用快速欧拉法代替odeint
EULER_SUB_STEPS = 2            # 欧拉法子步数

# 奖励函数参数
REWARD_WEIGHTS = {
    'w1': 2.0,  # CD4水平/目标差距项（正向）
    'w2': 3.0,  # 病毒载量logVL惩罚
    'w3': 1.0,  # CD4波动惩罚（相对IQR）
    'w4': 0.5,  # 药物数量惩罚
    'w5': 0.5,  # 换药惩罚
}
STATE_EPS = 1e-8
CD4_TARGET = 500   # 奖励函数中的CD4目标值
CD4_CAP = 1600     # 奖励函数中的CD4封顶值

# 强化学习超参
RL_EPISODES = 4000  # 训练轮数
USE_COMPLEX_POLICY = True
RL_LR = 0.0005
RL_LR_STEP_SIZE = 800
RL_LR_GAMMA = 0.2
RL_DISCOUNT = 0.95
RL_CLIP_MAXNORM = 1.0

# 环境仿真
ENV_MAX_STEPS = 20
ENV_NOISE_SIGMA = (20, 10)
VL_CLIP_MAX = 1e5
DRUG_EFFECT_MIN = 0.3
DRUG_EFFECT_MAX = 0.95
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '更详细的输出_v7')

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 设备配置
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==========================================
# Neural ODE 模型定义
# ==========================================

class NeuralODEFunc(nn.Module):
    """
    Neural ODE的核心：学习HIV动力学的微分方程
    输入: [logVL, CD4, drug_effect] (3维)
    输出: [d(logVL)/dt, d(CD4)/dt] (2维)
    """
    def __init__(self, state_dim=2, drug_dim=1, hidden_dim=128, num_layers=3):
        super(NeuralODEFunc, self).__init__()

        self.state_dim = state_dim
        self.drug_dim = drug_dim
        input_dim = state_dim + drug_dim  # logVL, CD4, drug_effect

        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.Tanh())  # 使用Tanh保持输出有界

        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(hidden_dim, state_dim))

        self.net = nn.Sequential(*layers)

        # 药物效应（在forward时设置）
        self.drug_effect = None

    def set_drug_effect(self, drug_effect):
        """设置当前的药物效应"""
        self.drug_effect = drug_effect

    def forward(self, t, y):
        """
        ODE函数: dy/dt = f(t, y)
        y: [batch, 2] 或 [2] -> [logVL, CD4]
        """
        if y.dim() == 1:
            y = y.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        batch_size = y.shape[0]

        # 获取药物效应
        if self.drug_effect is None:
            drug_eff = torch.zeros(batch_size, 1, device=y.device)
        elif isinstance(self.drug_effect, (int, float)):
            drug_eff = torch.full((batch_size, 1), self.drug_effect, device=y.device)
        elif self.drug_effect.dim() == 0:
            drug_eff = self.drug_effect.unsqueeze(0).unsqueeze(0).expand(batch_size, 1)
        elif self.drug_effect.dim() == 1:
            drug_eff = self.drug_effect.unsqueeze(1)
        else:
            drug_eff = self.drug_effect

        # 拼接状态和药物效应
        x = torch.cat([y, drug_eff], dim=-1)

        # 通过网络计算导数
        dydt = self.net(x)

        if squeeze_output:
            dydt = dydt.squeeze(0)

        return dydt


class HybridNeuralODEFunc(nn.Module):
    """
    混合Neural ODE：结合物理先验和神经网络
    物理先验: dV/dt = k1*(1-drug)*V - k2*T*V, dT/dt = k3*(1-V/Vmax)*T
    神经网络: 学习残差修正项
    """
    def __init__(self, state_dim=2, drug_dim=1, hidden_dim=64, num_layers=2):
        super(HybridNeuralODEFunc, self).__init__()

        self.state_dim = state_dim

        # 可学习的物理参数
        self.k1 = nn.Parameter(torch.tensor(0.5))  # 病毒复制
        self.k2 = nn.Parameter(torch.tensor(0.01))  # 免疫清除
        self.k3 = nn.Parameter(torch.tensor(0.1))   # CD4恢复
        self.V_max = nn.Parameter(torch.tensor(2000.0))  # 最大病毒载量参考值

        # 神经网络残差修正 (简化结构)
        input_dim = state_dim + drug_dim
        if num_layers <= 2:
            self.residual_net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, state_dim)
            )
        else:
            layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
            for _ in range(num_layers - 2):
                layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
            layers.append(nn.Linear(hidden_dim, state_dim))
            self.residual_net = nn.Sequential(*layers)

        # 残差权重（控制神经网络修正的强度）
        self.residual_weight = nn.Parameter(torch.tensor(0.1))

        self.drug_effect = None

        # 缓存clamp后的参数（避免重复计算）
        self._cached_k1 = None
        self._cached_k2 = None
        self._cached_k3 = None
        self._cached_V_max = None
        self._cached_rw = None

    def set_drug_effect(self, drug_effect):
        self.drug_effect = drug_effect

    def _update_cached_params(self):
        """更新缓存的参数（训练时调用）"""
        self._cached_k1 = torch.clamp(self.k1, 0.05, 3.0)
        self._cached_k2 = torch.clamp(self.k2, 0.002, 0.1)
        self._cached_k3 = torch.clamp(self.k3, 0.01, 0.5)
        self._cached_V_max = torch.clamp(self.V_max, 500, 5000)
        self._cached_rw = torch.sigmoid(self.residual_weight)

    def forward(self, t, y):
        if y.dim() == 1:
            y = y.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        batch_size = y.shape[0]

        # 状态: [logVL, CD4]
        logVL = y[:, 0:1]
        CD4 = y[:, 1:2]

        # 转换为原始VL（用于物理方程）
        VL = torch.pow(10, logVL) - 1
        VL = torch.clamp(VL, min=1.0)
        CD4_clamped = torch.clamp(CD4, min=1.0)

        # 药物效应
        if self.drug_effect is None:
            drug_eff = torch.zeros(batch_size, 1, device=y.device)
        elif isinstance(self.drug_effect, (int, float)):
            drug_eff = torch.full((batch_size, 1), self.drug_effect, device=y.device)
        elif self.drug_effect.dim() == 0:
            drug_eff = self.drug_effect.unsqueeze(0).unsqueeze(0).expand(batch_size, 1)
        elif self.drug_effect.dim() == 1:
            drug_eff = self.drug_effect.unsqueeze(1)
        else:
            drug_eff = self.drug_effect

        # 物理先验部分（使用缓存或实时计算）
        k1 = self._cached_k1 if self._cached_k1 is not None else torch.clamp(self.k1, 0.05, 3.0)
        k2 = self._cached_k2 if self._cached_k2 is not None else torch.clamp(self.k2, 0.002, 0.1)
        k3 = self._cached_k3 if self._cached_k3 is not None else torch.clamp(self.k3, 0.01, 0.5)
        V_max = self._cached_V_max if self._cached_V_max is not None else torch.clamp(self.V_max, 500, 5000)
        rw = self._cached_rw if self._cached_rw is not None else torch.sigmoid(self.residual_weight)

        effective_k1 = k1 * (1 - drug_eff)
        dVdt_phys = effective_k1 * VL - k2 * CD4_clamped * VL
        dTdt_phys = k3 * (1 - VL / V_max) * CD4_clamped

        # 转换为logVL的导数: d(logVL)/dt = (1/V) * dV/dt / ln(10)
        dlogVLdt_phys = dVdt_phys / (VL * np.log(10) + 1e-8)

        # 神经网络残差修正
        x = torch.cat([y, drug_eff], dim=-1)
        residual = self.residual_net(x)

        # 组合物理先验和残差
        dlogVLdt = dlogVLdt_phys + rw * residual[:, 0:1]
        dCD4dt = dTdt_phys + rw * residual[:, 1:2]

        dydt = torch.cat([dlogVLdt, dCD4dt], dim=-1)

        if squeeze_output:
            dydt = dydt.squeeze(0)

        return dydt

    def fast_euler_step(self, y, drug_effect, dt=1.0, sub_steps=2):
        """
        快速欧拉法单步预测（用于环境仿真，避免odeint开销）
        y: [logVL, CD4] numpy array 或 tensor
        drug_effect: float
        返回: [logVL, CD4] numpy array
        """
        # 转为tensor
        if isinstance(y, np.ndarray):
            y_tensor = torch.tensor(y, dtype=torch.float32, device=next(self.parameters()).device)
        else:
            y_tensor = y.clone()

        if y_tensor.dim() == 1:
            y_tensor = y_tensor.unsqueeze(0)

        self.set_drug_effect(drug_effect)

        # 多子步欧拉积分
        h = dt / sub_steps
        for _ in range(sub_steps):
            dydt = self.forward(None, y_tensor)
            y_tensor = y_tensor + dydt * h

        result = y_tensor.squeeze(0)
        if isinstance(y, np.ndarray):
            return result.detach().cpu().numpy()
        return result


class NeuralODEModel(nn.Module):
    """
    完整的Neural ODE模型，封装积分过程（优化版）
    """
    def __init__(self, ode_func, method='euler', rtol=1e-2, atol=1e-3):
        super(NeuralODEModel, self).__init__()
        self.ode_func = ode_func
        self.method = method  # 默认euler加速
        self.rtol = rtol
        self.atol = atol

    def forward(self, y0, t, drug_effect=None):
        """求解ODE"""
        self.ode_func.set_drug_effect(drug_effect)

        # 优先使用快速欧拉法
        if self.method == 'euler' or not TORCHDIFFEQ_AVAILABLE:
            return self._fast_euler_solve(y0, t)
        else:
            return odeint(self.ode_func, y0, t, method=self.method,
                         rtol=self.rtol, atol=self.atol)

    def _fast_euler_solve(self, y0, t):
        """快速欧拉法"""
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
# 全局函数定义
# ==========================================

def compute_drug_effect(action_id, causal_factors, action_features_dict):
    """依据因果因子与药物特征计算药物效力"""
    base_effect = causal_factors.get(action_id, 0.5)
    if action_id in action_features_dict:
        features = action_features_dict[action_id]
        score_factor = features['weighted_score'] / 0.5
        adjusted_effect = 0.7 * base_effect + 0.3 * min(score_factor, 1.0)
        return np.clip(adjusted_effect, DRUG_EFFECT_MIN, DRUG_EFFECT_MAX)
    return np.clip(base_effect, DRUG_EFFECT_MIN, DRUG_EFFECT_MAX)


def build_reward_fn(state_mean, state_scale, state_eps, global_cd4_median, global_cd4_iqr, weights):
    """构建闭包形式的奖励函数"""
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
# Neural ODE 训练器
# ==========================================

class NeuralODETrainer:
    """Neural ODE训练器"""

    def __init__(self, model, device=DEVICE):
        self.model = model.to(device)
        self.device = device
        self.optimizer = None
        self.scheduler = None

    def prepare_training_data(self, df, causal_factors, action_features, max_patients=NEURAL_ODE_MAX_PATIENTS):
        """准备训练数据：从DataFrame提取轨迹序列"""
        sequences = []
        patient_groups = list(df.groupby('PatientID'))

        if len(patient_groups) > max_patients:
            indices = np.random.choice(len(patient_groups), max_patients, replace=False)
            patient_groups = [patient_groups[i] for i in indices]

        for pid, group in patient_groups:
            group = group.sort_values('Timestep')

            if len(group) < NEURAL_ODE_SEQ_LEN + 1:
                continue

            logVL = group['logVL'].values
            CD4 = group['CD4'].values
            actions = group['Action'].values

            # 计算药物效应序列
            drug_effects = []
            for a in actions:
                eff = compute_drug_effect(a, causal_factors, action_features)
                drug_effects.append(eff)
            drug_effects = np.array(drug_effects)

            # 滑动窗口生成序列
            for i in range(len(group) - NEURAL_ODE_SEQ_LEN):
                seq = {
                    'logVL': logVL[i:i+NEURAL_ODE_SEQ_LEN+1],
                    'CD4': CD4[i:i+NEURAL_ODE_SEQ_LEN+1],
                    'drug_effect': drug_effects[i:i+NEURAL_ODE_SEQ_LEN]
                }
                sequences.append(seq)

        return sequences

    def train(self, sequences, epochs=NEURAL_ODE_EPOCHS, lr=NEURAL_ODE_LR,
              batch_size=NEURAL_ODE_BATCH_SIZE):
        """训练Neural ODE"""

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=20, verbose=True
        )

        # 转换数据为张量
        n_seqs = len(sequences)
        seq_len = NEURAL_ODE_SEQ_LEN + 1

        all_states = torch.zeros(n_seqs, seq_len, 2)
        all_drug_effects = torch.zeros(n_seqs, NEURAL_ODE_SEQ_LEN)

        for i, seq in enumerate(sequences):
            all_states[i, :, 0] = torch.tensor(seq['logVL'], dtype=torch.float32)
            all_states[i, :, 1] = torch.tensor(seq['CD4'], dtype=torch.float32)
            all_drug_effects[i] = torch.tensor(seq['drug_effect'], dtype=torch.float32)

        all_states = all_states.to(self.device)
        all_drug_effects = all_drug_effects.to(self.device)

        # 标准化
        state_mean = all_states.mean(dim=(0, 1))
        state_std = all_states.std(dim=(0, 1)) + 1e-6
        all_states_norm = (all_states - state_mean) / state_std

        self.state_mean = state_mean
        self.state_std = state_std

        # 时间点
        t = torch.linspace(0, 1, seq_len).to(self.device)

        best_loss = float('inf')
        loss_history = []

        start_time = time.time()

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            # 随机打乱
            perm = torch.randperm(n_seqs)

            for i in range(0, n_seqs, batch_size):
                batch_idx = perm[i:min(i+batch_size, n_seqs)]
                batch_states = all_states_norm[batch_idx]  # [B, T, 2]
                batch_drug = all_drug_effects[batch_idx]    # [B, T-1]

                self.optimizer.zero_grad()

                # 初始状态
                y0 = batch_states[:, 0, :]  # [B, 2]

                # 平均药物效应（简化处理）
                avg_drug_effect = batch_drug.mean(dim=1)  # [B]

                # 前向传播
                try:
                    pred = self.model(y0, t, drug_effect=avg_drug_effect)  # [T, B, 2]
                    pred = pred.permute(1, 0, 2)  # [B, T, 2]

                    # 计算损失
                    loss = torch.mean((pred - batch_states) ** 2)

                    # 反向传播
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()

                    epoch_loss += loss.item()
                    n_batches += 1

                except Exception as e:
                    continue

            avg_loss = epoch_loss / max(n_batches, 1)
            loss_history.append(avg_loss)
            self.scheduler.step(avg_loss)

            if avg_loss < best_loss:
                best_loss = avg_loss
                self.best_state_dict = self.model.state_dict().copy()

            if (epoch + 1) % 20 == 0:
                elapsed = time.time() - start_time
                print(f"[Neural ODE] Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}, "
                      f"Best: {best_loss:.6f}, Time: {elapsed:.1f}s")

        # 加载最佳模型
        if hasattr(self, 'best_state_dict'):
            self.model.load_state_dict(self.best_state_dict)

        total_time = time.time() - start_time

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
    # 0. 配置与初始化
    # ==========================================
    torch.manual_seed(42)
    np.random.seed(42)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    output_dir = os.path.join(parent_dir, '结果v10.0.1')

    if not os.path.exists(LOG_DIR):
        os.makedirs(LOG_DIR, exist_ok=True)
    log_file = os.path.join(LOG_DIR, 'run.log')

    with open(log_file, 'w', encoding='utf-8') as f:

    _orig_print = builtins.print
    def tee_print(*args, **kwargs):
        _orig_print(*args, **kwargs)
        with open(log_file, 'a', encoding='utf-8') as f:
            _orig_print(*args, file=f, **{k: kwargs.get(k) for k in ('sep', 'end', 'flush') if k in kwargs})
    builtins.print = tee_print

    dirs = {
        'task1_data': os.path.join(output_dir, 'task1', '数据'),
        'task1_img': os.path.join(output_dir, 'task1', '图片'),
        'task2_data': os.path.join(output_dir, 'task2', '数据'),
        'task2_img': os.path.join(output_dir, 'task2', '图片')
    }

    for d in dirs.values():
        if not os.path.exists(d):
            os.makedirs(d)


    # ==========================================
    # 1. 数据处理与预处理
    # ==========================================



    # 患者抽样
    patient_ids = df['PatientID'].dropna().unique()
    if 0 < SAMPLE_PATIENT_FRACTION < 1.0:
        sample_size = max(1, int(len(patient_ids) * SAMPLE_PATIENT_FRACTION))
        sampled = np.random.choice(patient_ids, size=sample_size, replace=False)
        df = df[df['PatientID'].isin(sampled)].reset_index(drop=True)


    def preprocess_data_basic(df):
        df_clean = df.copy()
        df_clean.dropna(subset=['CD4', 'VL'], inplace=True)
        df_clean['logVL'] = np.log10(df_clean['VL'] + 1)
        cols_to_fill = ['CD4', 'VL', 'Rel CD4']
        df_clean.dropna(subset=cols_to_fill, inplace=True)
        if 'PatientID' in df_clean.columns:
            df_clean = df_clean.sample(frac=1.0, random_state=42).reset_index(drop=True)
        return df_clean

    df_processed = preprocess_data_basic(df)

    drug_cols = DRUG_COLS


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
    df_enhanced.to_csv(os.path.join(dirs['task1_data'], 'task1_df_enhanced_v7.csv'), index=False)

    # 状态标准化器
    state_scaler = StandardScaler()
    state_scaler.fit(df_enhanced[['logVL', 'CD4']])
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

    feature_cols = ['logVL', 'CD4', 'Rel CD4', 'Gender', 'Ethnic', 'Prev_logVL', 'Prev_CD4']
    scaler = StandardScaler()
    X_ps = scaler.fit_transform(df_enhanced[feature_cols])
    y_ps = df_enhanced['Action'].values

    X_tensor = torch.FloatTensor(X_ps)
    y_tensor = torch.LongTensor(y_ps)

    ps_net = PropensityNet(len(feature_cols), num_actions)
    ps_optimizer = optim.Adam(ps_net.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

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

    causal_df = pd.DataFrame(list(causal_factors_ipw.items()), columns=['Action', 'CausalFactor'])
    causal_df.to_csv(os.path.join(dirs['task1_data'], 'task1_causal_factors_ipw_v7.csv'), index=False)


    # 创建混合Neural ODE模型
    ode_func = HybridNeuralODEFunc(
        state_dim=2,
        drug_dim=1,
        hidden_dim=NEURAL_ODE_HIDDEN_DIM,
        num_layers=NEURAL_ODE_NUM_LAYERS
    )
    neural_ode_model = NeuralODEModel(ode_func, method='euler', rtol=1e-3, atol=1e-4)

    trainer = NeuralODETrainer(neural_ode_model, device=DEVICE)

    training_sequences = trainer.prepare_training_data(
        df_enhanced, causal_factors_ipw, action_features,
        max_patients=NEURAL_ODE_MAX_PATIENTS
    )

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
        plt.title('Neural ODE Training Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(dirs['task1_img'], 'neural_ode_training_loss_v7.png'), dpi=150)
        plt.close()

    else:
        neural_ode_info = {'best_loss': float('inf'), 'time': 0}

    # ==========================================
    # 4. 奖励函数
    # ==========================================

    calculate_reward = build_reward_fn(
        STATE_MEAN,
        STATE_SCALE,
        STATE_EPS,
        global_cd4_median,
        global_cd4_iqr,
        REWARD_WEIGHTS
    )


    class HIVPatientEnvV7:

        def __init__(self, initial_state=None, neural_ode_model=None,
                     state_mean=None, state_std=None,
                     causal_factors=None, action_features=None,
                     action_drug_count=None, reward_fn=None):

            self.initial_vl = initial_state[0] if initial_state is not None else 1000
            self.initial_cd4 = initial_state[1] if initial_state is not None else 500

            self.neural_ode_model = neural_ode_model
            self.ode_func = neural_ode_model.ode_func if neural_ode_model is not None else None
            self.state_mean = state_mean if state_mean is not None else torch.zeros(2)
            self.state_std = state_std if state_std is not None else torch.ones(2)

            # 预计算标准化参数（避免每步重复转换）
            self._state_mean_np = self.state_mean.cpu().numpy() if torch.is_tensor(self.state_mean) else self.state_mean
            self._state_std_np = self.state_std.cpu().numpy() if torch.is_tensor(self.state_std) else self.state_std

            self.causal_factors = causal_factors or {}
            self.action_features = action_features or {}
            self.action_drug_count = action_drug_count or {}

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

        def step(self, action):
            effect = compute_drug_effect(action, self.causal_factors, self.action_features)

            self.previous_vl = self.vl
            self.previous_cd4 = self.cd4

            if self.ode_func is not None and USE_FAST_EULER_IN_ENV:
                with torch.no_grad():
                    log_vl = np.log10(self.vl + 1)
                    state = np.array([log_vl, self.cd4], dtype=np.float32)
                    state_norm = (state - self._state_mean_np) / (self._state_std_np + 1e-6)

                    try:
                        next_state_norm = self.ode_func.fast_euler_step(
                            state_norm, effect, dt=1.0, sub_steps=EULER_SUB_STEPS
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
                    drug_effect_tensor = torch.tensor([effect], device=DEVICE)

                    try:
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

            next_vl = np.clip(next_vl, 1, VL_CLIP_MAX)
            next_cd4 = np.clip(next_cd4, 1, 2000)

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


    rl_scaler = state_scaler
    rl_mean = torch.FloatTensor(STATE_MEAN)
    rl_std = torch.FloatTensor(STATE_SCALE)

    # Neural ODE标准化参数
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
        'reward_fn': calculate_reward
    }

    print(f"  logVL: mean={rl_scaler.mean_[0]:.4f}, std={rl_scaler.scale_[0]:.4f}")
    print(f"  CD4:   mean={rl_scaler.mean_[1]:.4f}, std={rl_scaler.scale_[1]:.4f}")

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

            env = HIVPatientEnvV7(
                initial_state=[init_vl, init_cd4],
                **env_common_kwargs
            )
            state = env.reset()
            current_lr = optimizer.param_groups[0]['lr']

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
                      f"Total Reward: {sum(rewards):.2f}, "
                      f"Avg(100): {avg_reward:.2f}, "
                      f"LR: {current_lr:.6f}")

                if avg_reward > best_avg_reward:
                    best_avg_reward = avg_reward
                    torch.save(agent.state_dict(),
                              os.path.join(dirs['task1_data'], 'best_policy_model_v7.pt'))

        # 绘制训练曲线
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.plot(rewards_history, alpha=0.4, label='Episode Reward')
        window = 50
        if len(rewards_history) >= window:
            moving_avg = np.convolve(rewards_history, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(rewards_history)), moving_avg, 'r-',
                    linewidth=2, label=f'Moving Avg ({window})')
        plt.title("Training Rewards (V7 - Neural ODE)")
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
        plt.savefig(os.path.join(dirs['task1_img'], 'task1_rl_training_rewards_v7.png'), dpi=150)
        plt.close()

        pd.DataFrame(rewards_history, columns=['Reward']).to_csv(
            os.path.join(dirs['task1_data'], 'task1_rl_training_rewards_v7.csv'), index=False)

    train_rl_in_simulator(agent, num_episodes=RL_EPISODES)

    # ==========================================
    # 7. 验证与离线评估
    # ==========================================
    print("\n=== 7. 验证与离线评估 ===")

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
        print(f"策略与历史行为一致性: {consistency:.2%}")

        with open(os.path.join(dirs['task1_data'], 'task1_evaluation_metrics_v7.txt'), 'w') as f:
            f.write(f"Policy Consistency: {consistency:.4f}\n")
            f.write(f"\n【V7核心改进】Neural ODE动力学建模\n")
            f.write(f"  Neural ODE训练损失: {neural_ode_info.get('best_loss', 'N/A')}\n")
            f.write(f"  训练耗时: {neural_ode_info.get('time', 'N/A'):.2f}秒\n")
            if hasattr(ode_func, 'k1'):
                f.write(f"\n学习到的物理参数:\n")
                f.write(f"  k1: {ode_func.k1.item():.4f}\n")
                f.write(f"  k2: {ode_func.k2.item():.4f}\n")
                f.write(f"  k3: {ode_func.k3.item():.4f}\n")

    trajectories = []
    df_norm = df_enhanced.copy()
    df_norm[['logVL', 'CD4']] = rl_scaler.transform(df_norm[['logVL', 'CD4']])

    for pid, group in df_norm.groupby('PatientID'):
        group = group.sort_values('Timestep')
        traj = {
            'states': group[['logVL', 'CD4']].values,
            'actions': group['Action'].values
        }
        trajectories.append(traj)

    print(f"已构建 {len(trajectories)} 条评估轨迹。")
    evaluate_rl_on_real_data(agent, trajectories)

    # ==========================================
    # 8. 对比实验与统计分析
    # ==========================================
    print("\n=== 8. 对比实验与统计分析 ===")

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

            env = HIVPatientEnvV7(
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

    print("正在运行对比实验...")
    rl_results = run_simulation_analysis(agent, 'rl', num_episodes=100)
    base_results = run_simulation_analysis(agent, 'random', num_episodes=100)

    print(f"\nRL策略: 平均奖励={np.mean(rl_results['total_reward']):.2f}, "
          f"平均最终VL={np.mean(rl_results['final_vl']):.1f}, "
          f"平均最终CD4={np.mean(rl_results['final_cd4']):.1f}")
    print(f"随机策略: 平均奖励={np.mean(base_results['total_reward']):.2f}, "
          f"平均最终VL={np.mean(base_results['final_vl']):.1f}, "
          f"平均最终CD4={np.mean(base_results['final_cd4']):.1f}")

    rl_df = pd.DataFrame({'TotalReward': rl_results['total_reward'], 'Group': 'RL'})
    base_df = pd.DataFrame({'TotalReward': base_results['total_reward'], 'Group': 'Baseline'})
    comparison_df = pd.concat([rl_df, base_df])
    comparison_df.to_csv(os.path.join(dirs['task1_data'], 'analysis_comparison_metrics_v7.csv'), index=False)

    # ==========================================
    # 9. Task 2: 长期治疗策略对比
    # ==========================================
    print("\n=== 9. Task 2: 长期治疗策略对比 ===")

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

        env = HIVPatientEnvV7(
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
    # 新增：用于存储轨迹数据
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

        print(f"筛选出 {len(selected_patients)} 名长期记录患者进行 Task 2 对比...")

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
        scores_df.to_csv(os.path.join(dirs['task2_data'], 'task2_long_term_scores_v7.csv'), index=False)

        plt.figure(figsize=(10, 6))
        plt.boxplot([results_t2['rl'], results_t2['historical'], results_t2['fixed']],
                    labels=['RL (Dynamic)', 'Historical (Baseline)', 'Fixed Strategy'])
        plt.title('Treatment Quality Comparison (V7 - Neural ODE)')
        plt.ylabel('Quality Score')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.savefig(os.path.join(dirs['task2_img'], 'task2_quality_boxplot_v7.png'), dpi=150)
        plt.close()

        # ========== 新增：VL病毒载量轨迹对比图（对数坐标）==========
        print("正在生成VL和CD4轨迹对比图...")

        # 计算各策略的平均轨迹
        def compute_avg_trajectory(traj_list, max_len=48):
            """计算平均轨迹，处理不同长度的序列"""
            # 找到最常见的长度或使用max_len
            padded = []
            for traj in traj_list:
                if len(traj) >= max_len:
                    padded.append(traj[:max_len])
                else:
                    # 用最后一个值填充
                    padded.append(list(traj) + [traj[-1]] * (max_len - len(traj)))
            return np.mean(padded, axis=0), np.std(padded, axis=0)

        # 选择统一的时间步长
        common_horizon = min(48, min(len(t) for t in trajectories_t2['rl_vl']) if trajectories_t2['rl_vl'] else 48)

        rl_vl_mean, rl_vl_std = compute_avg_trajectory(trajectories_t2['rl_vl'], common_horizon)
        hist_vl_mean, hist_vl_std = compute_avg_trajectory(trajectories_t2['hist_vl'], common_horizon)
        fixed_vl_mean, fixed_vl_std = compute_avg_trajectory(trajectories_t2['fixed_vl'], common_horizon)

        time_steps = np.arange(common_horizon)

        # VL对比图（对数坐标）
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
        plt.title('Viral Load Trajectory Comparison (V7 - Neural ODE)')
        plt.legend(loc='upper right')
        plt.grid(True, linestyle='--', alpha=0.6, which='both')
        plt.tight_layout()
        plt.savefig(os.path.join(dirs['task2_img'], 'task2_vl_trajectory_comparison_v7.png'), dpi=150)
        plt.close()
        print(f"  VL轨迹对比图已保存")

        # ========== 新增：CD4细胞计数轨迹对比图 ==========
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
        plt.title('CD4 Count Trajectory Comparison (V7 - Neural ODE)')
        plt.legend(loc='lower right')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(dirs['task2_img'], 'task2_cd4_trajectory_comparison_v7.png'), dpi=150)
        plt.close()
        print(f"  CD4轨迹对比图已保存")

        # 计算并打印改善统计
        vl_reduction_rl = (rl_vl_mean[0] - rl_vl_mean[-1]) / rl_vl_mean[0] * 100 if rl_vl_mean[0] > 0 else 0
        vl_reduction_hist = (hist_vl_mean[0] - hist_vl_mean[-1]) / hist_vl_mean[0] * 100 if hist_vl_mean[0] > 0 else 0
        cd4_increase_rl = rl_cd4_mean[-1] - rl_cd4_mean[0]
        cd4_increase_hist = hist_cd4_mean[-1] - hist_cd4_mean[0]

        print(f"\n=== 轨迹改善统计 ===")
        print(f"VL降低幅度: RL策略={vl_reduction_rl:.1f}%, 历史基准={vl_reduction_hist:.1f}%")
        print(f"CD4提升幅度: RL策略={cd4_increase_rl:.1f} cells/μL, 历史基准={cd4_increase_hist:.1f} cells/μL")

        from scipy.stats import ttest_rel

        print("\n=== 统计检验结果 ===")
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
        print(f"\n平均得分: 最佳策略={best_strategy}, RL={means['RL']:.2f}, "
              f"Historical={means['Historical']:.2f}, Fixed={means['Fixed']:.2f}")

    # ==========================================
    # 10. 保存模型与总结
    # ==========================================
    print("\n=== 10. 保存模型与总结 ===")

    drug_features_df = pd.DataFrame([
        {'Action': k, **v} for k, v in action_features.items()
    ])
    drug_features_df.to_csv(os.path.join(dirs['task1_data'], 'task1_drug_features_v7.csv'), index=False)

    # 保存完整模型
    save_dict = {
        'policy_state_dict': agent.state_dict(),
        'neural_ode_state_dict': neural_ode_model.state_dict(),
        'reward_weights': REWARD_WEIGHTS,
        'drug_category_weights': DRUG_CATEGORY_WEIGHTS,
        'num_actions': num_actions,
        'rl_scaler_mean': rl_scaler.mean_,
        'rl_scaler_scale': rl_scaler.scale_,
        'state_space': 'logVL_CD4',
        'version': 'v7_neural_ode'
    }

    if hasattr(trainer, 'state_mean'):
        save_dict['node_state_mean'] = trainer.state_mean.cpu().numpy()
        save_dict['node_state_std'] = trainer.state_std.cpu().numpy()

    if hasattr(ode_func, 'k1'):
        save_dict['learned_ode_params'] = {
            'k1': ode_func.k1.item(),
            'k2': ode_func.k2.item(),
            'k3': ode_func.k3.item(),
            'V_max': ode_func.V_max.item(),
            'residual_weight': torch.sigmoid(ode_func.residual_weight).item()
        }

    torch.save(save_dict, os.path.join(dirs['task1_data'], 'final_model_v7.pt'))

# Windows多进程入口点
# ==========================================
if __name__ == '__main__':
    mp.freeze_support()
    main()
