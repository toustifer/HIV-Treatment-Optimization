import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Categorical

# Configuration parameters
DATA_PATH = "path_to_data.csv"  # Data file path
SAMPLE_FRACTION = 0.01  # Patient sampling ratio

# Drug categories and their weights
DRUG_CATEGORIES = ['BaseDrug', 'CompINI', 'CompNNRTI', 'ExtraPI', 'ExtraPK']
DRUG_WEIGHTS = {'BaseDrug': 0.30, 'CompINI': 0.25, 'CompNNRTI': 0.20, 'ExtraPI': 0.15, 'ExtraPK': 0.10}

# Neural ODE hyperparameters
NEURAL_ODE_HIDDEN_DIM = 128  # Hidden layer dimension
NEURAL_ODE_EPOCHS = 150  # Number of epochs
NEURAL_ODE_LR = 0.0005  # Learning rate
NEURAL_ODE_BATCH_SIZE = 64  # Batch size

# Reinforcement learning parameters
RL_EPISODES = 4000  # Number of episodes for RL training
RL_LR = 0.0005  # Learning rate for RL
RL_LR_STEP_SIZE = 800  # Step size for learning rate decay
RL_LR_GAMMA = 0.2  # Learning rate decay factor
RL_DISCOUNT = 0.95  # Discount factor for RL

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class HybridNeuralODEFunc(nn.Module):
    """
    Hybrid Neural ODE model with physical dynamics + drug efficacy learning.
    """
    def __init__(self, state_dim=2, drug_dim=1, hidden_dim=64):
        super(HybridNeuralODEFunc, self).__init__()

        # Learnable parameters for dynamics
        self.k1 = nn.Parameter(torch.tensor(0.5))  # Viral replication rate
        self.k2 = nn.Parameter(torch.tensor(0.01))  # Immune clearance rate
        self.k3 = nn.Parameter(torch.tensor(0.1))   # CD4 recovery rate
        self.V_max = nn.Parameter(torch.tensor(2000.0))  # Max virus count

        # Neural network for residual correction
        self.residual_net = nn.Sequential(
            nn.Linear(state_dim + drug_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, state_dim)
        )

        self.residual_weight = nn.Parameter(torch.tensor(0.1))  # Residual correction weight

    def set_drug_effect(self, drug_effect):
        """
        Set the drug effect for the current step.
        """
        self.drug_effect = drug_effect

    def forward(self, t, y):
        """
        Compute the derivative dy/dt based on the hybrid model:
        d(logVL)/dt = [k1 * (1 - drug_effect) * V - k2 * CD4 * V] / (V * ln(10))
        d(CD4)/dt = k3 * CD4 * (1 - V / V_max)
        """
        logVL = y[:, 0:1]  # Log virus load
        CD4 = y[:, 1:2]  # CD4 count

        # Convert logVL to original VL
        VL = torch.pow(10, logVL) - 1
        VL = torch.clamp(VL, min=1.0)
        CD4_clamped = torch.clamp(CD4, min=1.0)

        # Calculate the viral dynamics (physical model)
        effective_k1 = self.k1 * (1 - self.drug_effect)
        dVdt = effective_k1 * VL - self.k2 * CD4_clamped * VL
        dTdt = self.k3 * (1 - VL / self.V_max) * CD4_clamped

        # Convert to logVL derivative
        dlogVLdt = dVdt / (VL * np.log(10) + 1e-8)

        # Apply neural network residual correction
        x = torch.cat([y, self.drug_effect], dim=-1)
        residual = self.residual_net(x)

        # Combine physical model and neural network correction
        dlogVLdt += self.residual_weight * residual[:, 0:1]
        dCD4dt = dTdt + self.residual_weight * residual[:, 1:2]

        dydt = torch.cat([dlogVLdt, dCD4dt], dim=-1)
        return dydt


class NeuralODEModel(nn.Module):
    """
    Wrapper for the Neural ODE model to integrate over time using an ODE solver.
    """
    def __init__(self, ode_func, method='euler', rtol=1e-2, atol=1e-3):
        super(NeuralODEModel, self).__init__()
        self.ode_func = ode_func
        self.method = method
        self.rtol = rtol
        self.atol = atol

    def forward(self, y0, t, drug_effect=None):
        """
        Solve the ODE using the chosen method (e.g., Euler, scipy odeint).
        """
        self.ode_func.set_drug_effect(drug_effect)
        if self.method == 'euler':
            return self._fast_euler_solve(y0, t)
        else:
            return odeint(self.ode_func, y0, t, method=self.method, rtol=self.rtol, atol=self.atol)

    def _fast_euler_solve(self, y0, t):
        """
        Fast Euler integration step for the ODE model.
        """
        batch_size, state_dim = y0.shape[0], y0.shape[-1]
        num_steps = len(t)
        solution = torch.zeros(num_steps, batch_size, state_dim, device=y0.device, dtype=y0.dtype)
        solution[0] = y0
        current = y0.clone()

        for i in range(1, num_steps):
            dt = t[i] - t[i-1]
            current = current + self.ode_func(t[i-1], current) * dt
            solution[i] = current

        return solution.squeeze(1)


# Reinforcement learning model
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


# Environment class for simulating HIV patient dynamics
class HIVPatientEnv:
    def __init__(self, initial_state=None, neural_ode_model=None, state_mean=None, state_std=None, reward_fn=None):
        self.initial_vl = initial_state[0] if initial_state else 1000
        self.initial_cd4 = initial_state[1] if initial_state else 500
        self.neural_ode_model = neural_ode_model
        self.state_mean = state_mean if state_mean else torch.zeros(2)
        self.state_std = state_std if state_std else torch.ones(2)
        self.reward_fn = reward_fn

        self.vl = self.initial_vl
        self.cd4 = self.initial_cd4
        self.previous_vl = self.initial_vl
        self.previous_cd4 = self.initial_cd4
        self.time_step = 0

    def reset(self):
        self.vl = self.initial_vl
        self.cd4 = self.initial_cd4
        self.previous_vl = self.initial_vl
        self.previous_cd4 = self.initial_cd4
        self.time_step = 0
        return self._get_obs()

    def _get_obs(self):
        log_vl = np.log10(self.vl + 1)
        return np.array([log_vl, self.cd4], dtype=np.float32)

    def step(self, action):
        # Simulate one step in the environment
        effect = np.random.random()  # Placeholder for drug effect
        self.previous_vl = self.vl
        self.previous_cd4 = self.cd4

        next_vl = self.vl * (1 - effect * 0.3)  # Simplified effect computation
        next_cd4 = self.cd4 * (1 + 0.05 * (1 - self.vl / 2000))  # Simplified effect computation

        self.vl = np.clip(next_vl, 1, 1e5)
        self.cd4 = np.clip(next_cd4, 1, 2000)

        self.time_step += 1
        reward = self.reward_fn(self.cd4, self.vl, self.previous_cd4, 3, 1)  # Placeholder for drug count and switch

        done = self.time_step >= 20  # Placeholder for max steps
        return self._get_obs(), reward, done, {'vl': self.vl, 'cd4': self.cd4}

    def get_drug_effect(self, action):
        # Compute drug effect (simplified version)
        return np.random.random()


# Initialize the environment and model
env = HIVPatientEnv(initial_state=[1000, 500], neural_ode_model=None, reward_fn=None)
model = ComplexPolicyNetwork(2, 10)  # Example state and action dimensions
optimizer = optim.Adam(model.parameters(), lr=RL_LR)
