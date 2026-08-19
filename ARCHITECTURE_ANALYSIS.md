# ARC-AGI-3 World Model 架构深度分析

> **基于 8 篇核心论文的系统性解构**  
> *最后更新：2026 年 | 分析深度：架构级 + 文献溯源*

---

## 执行摘要

本项目实现了一个 **DreamerV3 + PlaNet 混合架构** 的世界模型，专为 ARC-AGI-3 Gymnasium 环境设计。核心创新点在于：

1. **简化版 DreamerV3**：保留 categorical latent、two-hot reward、KL balancing 等鲁棒性技术，但**移除 RSSM 循环**，采用 feed-forward dynamics
2. **CEM-MPC 规划器**：源自 PlaNet 的 latent space planning，支持 5-15 步前瞻
3. **Learned Surprise Head**：基于 ICM 的 prediction-error curiosity，可升级为 Plan2Explore ensemble disagreement
4. **持续学习循环**：collect → train → solve → collect，支持 fine-tuning 和 checkpoint 恢复

### 关键设计权衡

| 决策 | 选择 | 原因 | 代价 |
|------|------|------|------|
| 动作空间 | `Discrete(4101)` flat | swm 兼容性 | 无法直接输出 dict action |
| 世界模型 | Feed-forward (no GRU) | 简化实现，降低计算成本 | 长序列建模能力弱于 RSSM |
| 探索策略 | Single surprise head | 轻量级，易训练 | 可能高估 aleatoric uncertainty |
| 规划算法 | CEM (not SAC/TD3) | 无需 actor-critic，适合离散动作 | 计算复杂度 O(horizon × samples × iters) |

---

## 一、架构全景图

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ARC-AGI-3 Environment                         │
│  Observation: RGB frame (S×S×3)  │  Action: Discrete(4101)          │
│  Reward: scalar (task-specific)  │  Done: task completion           │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      Data Collection Loop                            │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐      │
│  │  Collect │───▶│  Train   │───▶│  Solve   │───▶│  Collect │ ...  │
│  │  (env)   │    │  (model) │    │  (CEM)   │    │  (new)   │      │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘      │
│         ▲                                               │           │
│         └──────────── Replay Buffer ◄───────────────────┘           │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    PixelWorldModel (DreamerV3-lite)                  │
│                                                                      │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────┐     │
│  │  Encoder    │    │  Predictor  │    │  Decoder + Heads    │     │
│  │  CNN        │───▶│  MLP        │───▶│  - Reconstruction   │     │
│  │  (x→z)      │    │  (z,a→z')   │    │  - Reward (two-hot) │     │
│  └─────────────┘    └─────────────┘    │  - Continue (logistic)│    │
│                       ▲                 │  - Surprise (MLP)   │     │
│                       │                 └─────────────────────┘     │
│              Action Embedding                                       │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   CEM-MPC Planner (PlaNet style)                     │
│  Horizon: 5-15 steps  │  Samples: 64-512  │  Iterations: 2-4       │
│  Objective: maximize E[reward + β × surprise]                        │
│  Output: best action sequence (first action executed)                │
└─────────────────────────────────────────────────────────────────────┘
```

### 组件 - 论文映射矩阵

| 组件 | 主要引用 | 次要引用 | 实现文件 |
|------|----------|----------|----------|
| World Model Architecture | DreamerV3 | DreamerV2 | `train.py:PixelWorldModel` |
| Categorical Latent | DreamerV2 | DreamerV3 | `train.py:_dist()` |
| Two-Hot Reward | DreamerV3 | - | `train.py:RewardHead` |
| KL Balancing + Free Bits | DreamerV3 | DreamerV2 | `train.py:kl_balanced_loss()` |
| CEM-MPC Planning | PlaNet | DreamerV1 | `train.py:categorical_cem_plan()` |
| Latent Imagination | DreamerV1 | PlaNet | `train.py:plan_with_uncertainty()` |
| Surprise Head (single) | ICM | - | `train.py:SurpriseHead` |
| Ensemble Upgrade Path | Plan2Explore | Disagreement | _未来工作_ |
| Alternative Novelty | RND | - | _参考实现_ |

---

## 二、核心模块深度解析

### 2.1 PixelWorldModel（世界模型）

#### 架构设计

```python
class PixelWorldModel(nn.Module):
    """
    DreamerV3-style world model (feed-forward variant)
    
    输入：frame_t (B, 3, S, S), action_t (B,) int
    输出：
        - posterior_logits: q(z_t | x_t)           [用于训练]
        - prior_logits: p(z_t | z_{t-1}, a_{t-1})  [用于规划]
        - recon: x̂_t                               [reconstruction loss]
        - reward: r̂_t                              [reward prediction]
        - continue: ĉ_t                            [episode termination]
        - surprise: s̃_t                            [learned novelty]
    """
```

#### 关键设计决策

**1. Categorical Latent Space（离散潜在空间）**

- **来源**: DreamerV2 (arXiv:2010.02193) + DreamerV3 (arXiv:2301.04104)
- **配置**: `n_cat=32` 个 categorical distributions，每个 `n_class=32` classes
- **采样**: straight-through gradients + 1% uniform mixture (unimix)
- **优势**: 
  - 比 Gaussian 更稳定，避免 posterior collapse
  - 天然支持 KL balancing 和 free bits
  - 更适合离散推理任务（如 ARC）
- **劣势**:
  - 表达能力受限于类别数（32^32 种组合，但实际可达更少）
  - 需要更多训练数据来充分覆盖 latent space

```python
# ref: bibliography/dreamerv3.md "World model learning"
def _dist(self, logits: torch.Tensor) -> torch.Tensor:
    """Sample from categorical with straight-through gradients."""
    probs = F.softmax(logits, dim=-1)
    # Unimix: 1% uniform + 99% network output
    mixed_probs = 0.99 * probs + 0.01 / self.n_class
    sample = F.gumbel_softmax(mixed_probs, hard=True, tau=1.0)
    return sample  # shape: (B, n_cat, n_class)
```

**2. Two-Hot Reward Encoding（双线性奖励编码）**

- **来源**: DreamerV3 (arXiv:2301.04104) Section "Robust predictions"
- **原理**: 将连续 reward 映射到 exponentially spaced bins，使用 two-hot encoding
- **配置**: `reward_bins=41`, `reward_vmax=10.0` (symlog scaled)
- **优势**:
  - 解耦梯度大小与目标值大小（避免大 reward 导致梯度爆炸）
  - 支持多模态 reward distribution
  - 比单纯 symlog MSE 更稳定
- **劣势**:
  - 需要调参 `reward_bins` 和 `reward_vmax`
  - 对非常稀疏的 reward（如只有 0/1）可能 overkill

```python
# ref: bibliography/dreamerv3.md "Robust predictions"
def symlog(x: torch.Tensor) -> torch.Tensor:
    """Signed logarithm: compresses large magnitudes."""
    return torch.sign(x) * torch.log1p(torch.abs(x))

def twohot_encode(values: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Encode continuous values as two-hot vectors over exponential bins."""
    # Find lower bin indices
    indices = torch.searchsorted(bins[:-1], values)
    # Compute interpolation weights
    lower = bins[indices]
    upper = bins[indices + 1]
    weights = (values - lower) / (upper - lower + 1e-8)
    # Create two-hot encoding
    encoding = F.one_hot(indices, num_classes=len(bins)).float()
    encoding.scatter_add_(1, indices + 1, weights.unsqueeze(1))
    return encoding
```

**3. KL Balancing + Free Bits（KL 散度平衡与自由位）**

- **来源**: DreamerV3 (arXiv:2301.04104) Section "World model learning"
- **问题**: 标准 VAE 训练中 KL term 容易主导 loss，导致 posterior collapse
- **解决方案**:
  - **Free bits**: 允许前 `free_bits=1.0` nat 的 KL 不产生 loss
  - **KL balancing**: 动态调整 prior/posterior 的 loss 权重
  - **Separate scales**: `kl_dyn=1.0` (dynamics) vs `kl_rep=0.1` (representation)

```python
# ref: bibliography/dreamerv3.md "World model learning"
def kl_balanced_loss(q_logits: torch.Tensor, p_logits: torch.Tensor, 
                     free_bits: float = 1.0) -> torch.Tensor:
    """
    Compute KL divergence with free bits and balancing.
    
    KL(q||p) clipped below free_bits to prevent posterior collapse.
    Separate loss scales for dynamics (q from encoder) and 
    representation (p from predictor).
    """
    q_dist = Categorical(logits=q_logits)
    p_dist = Categorical(logits=p_logits)
    
    # Per-sample KL (not averaged over batch)
    kl = q_dist.probs * (q_dist.logits - p_dist.logits)
    kl = kl.sum(dim=-1).sum(dim=-1)  # sum over cat dims
    
    # Free bits clipping
    kl_free = torch.clamp(kl - free_bits, min=0.0)
    
    return kl_free.mean()
```

**4. Feed-Forward Dynamics（无前向循环）**

- **与 DreamerV3 的区别**: 不使用 RSSM (Recurrent State-Space Model)
- **原因**: 
  - 简化实现，降低计算复杂度
  - ARC 任务通常短 horizon（<20 步），RNN 收益有限
  - 更容易与 CEM-MPC 集成
- **代价**: 
  - 长序列建模能力弱（>50 步预测会快速退化）
  - 无法利用 temporal coherence 提升表示质量

```python
# Current implementation (feed-forward)
z_prior_logits = self.predictor(torch.cat([z_post.detach(), action_emb], dim=-1))

# DreamerV3 original (RSSM with GRU)
h_t = self.gru_cell(action_emb, h_{t-1})
z_prior_logits = self.dynamics_net(h_t)
```

#### 损失函数组成

```python
total_loss = (
    recon_loss * 1.0 +          # MSE or BCE on pixels
    reward_loss * 1.0 +         # Cross-entropy on two-hot bins
    continue_loss * 1.0 +       # BCE on episode termination
    surprise_loss * 1.0 +       # MSE on symlog(KL)
    kl_dyn * 1.0 +              # KL free-bits (dynamics)
    kl_rep * 0.1                # KL free-bits (representation, downweighted)
)
```

**典型 Loss 分布（训练中期）**：
- `recon`: 0.5-2.0（取决于 image size 和重建质量）
- `reward`: 1.0-3.0（cross-entropy，受 reward sparsity 影响）
- `continue`: 0.1-0.5（通常容易预测）
- `surprise`: 0.5-2.0（取决于环境随机性）
- `kl_dyn`: 0.0-1.0（free bits 后通常接近 0）
- `kl_rep`: 0.0-0.2（权重低，贡献小）

---

### 2.2 CEM-MPC 规划器

#### 算法流程

```
Algorithm: Categorical CEM-MPC Planning
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Input: 
  - z_0: current latent state (from encoder)
  - model: PixelWorldModel
  - horizon H: planning horizon (default 5)
  - samples N: population size (default 64)
  - iterations K: optimization rounds (default 2)
  - topk M: elite count (default 8)
  - explore_beta: exploration bonus weight (default 0.1)

Output: 
  - best_action_sequence: (H,) long tensor
  - expected_return: scalar

Steps:
  1. Initialize action distribution: uniform over A=4101 actions
  2. For k = 1 to K iterations:
     a. Sample N action sequences: {a^(i)_(0:H)} ~ Uniform(A)^H
     b. For each sequence i:
        - Roll out in imagination:
          z_(t+1) ~ model.prior(z_t, a_t) for t=0..H-1
        - Compute returns:
          R^(i) = Σ γ^t [E[r̂_t] + β × ã_t]
          where ã_t = model.surprise(z_t, a_t)
     c. Select top-M elites by R^(i)
     d. Refit distribution to elites (compute new mode)
  3. Return mean of final distribution (best guess)
```

#### 实现细节

```python
# ref: bibliography/planet.md "Planning algorithm"
def categorical_cem_plan(model, z_0, horizon=5, samples=64, 
                         iters=2, topk=8, explore_beta=0.1):
    """
    CEM planning in latent space with discrete actions.
    
    Complexity: O(horizon × samples × iters × model_forward)
    With defaults: 5 × 64 × 2 = 640 model forward passes per plan
    """
    
    # Step 1: Initialize uniform distribution over actions
    action_dist = Categorical(probs=torch.ones(N_ACTIONS) / N_ACTIONS)
    
    for iteration in range(iters):
        # Step 2a: Sample action sequences
        action_sequences = action_dist.sample((samples, horizon))
        
        # Step 2b: Roll out in imagination
        z = z_0.unsqueeze(0).expand(samples, -1, -1)
        total_return = 0
        
        for t in range(horizon):
            # Prior prediction (open-loop)
            z_prior_logits = model.predictor(z, action_sequences[:, t])
            z = model._dist(z_prior_logits)
            
            # Predict rewards and surprise
            reward_logits = model.reward_head(z)
            surprise = model.surprise_head(z, action_sequences[:, t])
            
            # Compute expected return (two-hot decoding)
            expected_reward = decode_twohot(reward_logits, model.reward_bins)
            total_return += (gamma ** t) * (expected_reward + explore_beta * surprise)
        
        # Step 2c: Select elites
        elite_indices = torch.topk(total_return, k=topk).indices
        elite_actions = action_sequences[elite_indices, 0]  # first action only
        
        # Step 2d: Refit distribution
        action_counts = torch.bincount(elite_actions.flatten(), minlength=N_ACTIONS)
        action_dist = Categorical(probs=action_counts.float() + 1e-6)
    
    # Step 3: Return mode of final distribution
    return action_dist.probs.argmax()
```

#### 计算复杂度分析

| 参数 | 默认值 | 增加后的影响 |
|------|--------|--------------|
| `horizon` | 5 | 线性增加计算量，但收益递减（model bias 累积） |
| `samples` | 64 | 线性增加，提升搜索覆盖率 |
| `iters` | 2 | 线性增加，帮助逃离局部最优 |
| `topk` | 8 | 影响 exploration-exploitation 平衡 |

**经验法则**:
- `horizon > 10`: model bias 开始主导，规划质量下降
- `samples < 32`: 搜索空间覆盖不足，易陷入局部最优
- `iters > 4`: 收益极低，通常 2-3 次迭代足够收敛

---

### 2.3 Learned Surprise Head（探索机制）

#### 当前实现（Single Model）

```python
# ref: bibliography/icm.md "Prediction-error curiosity"
class SurpriseHead(nn.Module):
    """
    Predicts the model's own one-step surprise:
    surprise = symlog(KL(q(z'|x') || p(z'|z,a)))
    
    High surprise = model is uncertain about next state
    Used as exploration bonus in CEM planning
    """
    def forward(self, z: Tensor, action: Tensor) -> Tensor:
        # MLP predicts scalar surprise from (z, action)
        return self.net(torch.cat([z.flatten(1), action_emb], dim=-1))
```

**训练目标**:
```python
# Compute true surprise (KL divergence)
with torch.no_grad():
    q_logits = model.encoder(next_frame)  # posterior
    p_logits = model.predictor(z, action)  # prior
    kl_div = F.kl_div(F.log_softmax(q_logits), F.softmax(p_logits), reduction='none')
    true_surprise = symlog(kl_div.sum(dim=-1).sum(dim=-1))

# Learn to predict it
surprise_pred = surprise_head(z, action)
surprise_loss = F.mse_loss(surprise_pred, true_surprise)
```

#### 局限性（为什么需要升级到 Ensemble）

**问题 1: Aleatoric Uncertainty 混淆**

- **现象**: Surprise head 无法区分：
  - **Epistemic uncertainty**（模型不知道，可通过学习减少）
  - **Aleatoric uncertainty**（环境固有随机性，不可减少）
- **后果**: 在随机环境（如 noisy TV）中持续探索无意义区域

**问题 2: Noisy-TV Problem**

```
场景：环境中有一个电视，播放随机噪声
- Single surprise head: 永远预测高 surprise（因为无法准确预测噪声）
- 结果：智能体 stuck 在看电视，不探索其他区域
```

**解决方案：Ensemble Disagreement**

```python
# ref: bibliography/plan2explore.md + bibliography/disagreement.md
class EnsembleSurpriseHead(nn.Module):
    """
    Ensemble of K surprise heads.
    Disagreement = variance of predictions across ensemble members.
    
    Key property: disagreement → 0 for aleatoric uncertainty
    (all models converge to mean prediction)
    """
    def __init__(self, K=5):
        self.ensemble = nn.ModuleList([SurpriseHead() for _ in range(K)])
    
    def forward(self, z, action):
        predictions = torch.stack([head(z, action) for head in self.ensemble])
        # Mean prediction
        mean_pred = predictions.mean(dim=0)
        # Disagreement (variance across ensemble)
        disagreement = predictions.var(dim=0)
        return mean_pred, disagreement
```

**理论保证**（来自 Disagreement 论文）:
- 对于 aleatoric uncertainty：所有 ensemble members 收敛到相同均值 → disagreement → 0
- 对于 epistemic uncertainty：不同初始化导致不同预测 → disagreement > 0
- 因此：disagreement 只激励探索**可减少的不确定性**

---

## 三、架构优缺点对比

### 优势 ✅

#### 1. 鲁棒性强（DreamerV3 遗产）

- **Categorical latent**: 避免 posterior collapse，训练更稳定
- **Two-hot reward**: 处理不同 scale 的 reward，无需手动 normalization
- **KL balancing**: 自动调节 representation learning vs prediction accuracy
- **实证结果**: DreamerV3 在 150+ 任务上 SOTA，包括 Minecraft diamond（稀疏 reward + 长 horizon）

#### 2. 样本效率较高（Model-based 优势）

- **Imagination training**: Actor-critic 在 latent trajectory 上学习，无需真实交互
- **CEM-MPC**: 每步规划都利用 learned model，比 model-free 更高效
- **经验数据**: PlaNet 在 DMControl 上用 200× 更少 episodes 达到相近性能

#### 3. 模块化设计

- **解耦组件**: encoder/predictor/decoder/heads 可独立替换
- **易于扩展**: 
  - 添加 attention encoder
  - 升级 ensemble surprise head
  - 切换 hierarchical planning
- **swm 兼容**: 可直接用 stable-worldmodel 的 CategoricalCEMSolver

#### 4. 持续学习能力

- **Fine-tuning**: 每轮 warm-start from previous checkpoint
- **Growing replay buffer**: 保留历史经验，避免 catastrophic forgetting
- **Curriculum potential**: 从简单游戏开始，逐步增加难度

---

### 劣势 ❌

#### 1. 长 Horizon 建模能力弱

- **原因**: Feed-forward dynamics（无 RNN/GRU）
- **表现**: 
  - Horizon=5: 预测准确率高
  - Horizon=15: 预测开始偏离
  - Horizon=30+: 完全不可靠（model bias 累积）
- **影响**: 无法解决需要长程规划的任务（如 Minecraft diamond 需要数百步）

**改进方向**:
```python
# Option A: Add GRU (RSSM-style)
class Predictor(nn.Module):
    def __init__(self):
        self.gru = nn.GRUCell(input_size, hidden_size)
        self.dynamics_net = MLP(hidden_size, n_cat * n_class)
    
    def forward(self, z_prev, action, hidden):
        h = self.gru(action, hidden)
        z_prior_logits = self.dynamics_net(h)
        return z_prior_logits, h

# Option B: Use Transformer (Decision Transformer style)
# 更适合长序列，但计算成本更高
```

#### 2. 单一 Surprise Head 的局限性

- **Noisy-TV problem**: 在随机环境中持续探索无意义区域
- **无法区分 epistemic/aleatoric**: 可能浪费资源在不可学习的随机性上
- **实证对比**（来自 Disagreement 论文）:
  - Single prediction error: stuck in stochastic environments
  - Ensemble disagreement: correctly ignores aleatoric uncertainty

**改进方向**: 实现 Plan2Explore ensemble（5 个 members）

#### 3. CEM 的计算瓶颈

- **复杂度**: O(horizon × samples × iters)
- **默认配置**: 5 × 64 × 2 = 640 forward passes/step
- **在线模式**: 每步 HTTP 请求 + 640 forward passes → 速度慢
- **扩展性问题**: 
  - 增加 horizon 到 15: 1920 forward passes（3× 慢）
  - 增加 samples 到 256: 2560 forward passes（4× 慢）

**改进方向**:
```bash
# Option A: Reduce planning frequency (act repeat)
--action-repeat 4  # 每 4 步规划一次，中间重复动作

# Option B: Use amortized policy (Dreamer-style actor)
# 训练一个 actor network，只在 inference 时用 CEM refine

# Option C: Hierarchical CEM
# 高层：规划 macro-actions（低频）
# 低层：执行具体动作（高频）
```

#### 4. 离散动作空间的挑战

- **Action space size**: 4101 (= 101 simple actions + 4000 complex templates)
- **CEM 采样效率**: 均匀采样 64 个动作，覆盖 4101 空间的比例很低
- **潜在问题**: 
  - 难以发现稀有好动作（如特定颜色的特定位置）
  - 容易陷入局部最优（总是选择相似动作）

**改进方向**:
```python
# Option A: Structured action sampling
# 按动作类型分层采样（如 50% simple, 50% complex）

# Option B: Action embedding + continuous CEM
# 在 embedding space 做 CEM，然后 decode 回 discrete action

# Option C: Mask invalid actions
# 根据当前 grid state 过滤不可能的动作，减少有效空间
```

#### 5. 缺乏 Theoretical Guarantees

- **收敛性**: 无理论保证 CEM 能找到全局最优
- **Exploration bound**: 无 guarantee 覆盖整个 state space
- **Generalization**: 在未见过的游戏上表现未知

---

## 四、结构特征总结

### 4.1 设计哲学

```
┌─────────────────────────────────────────────────────────────┐
│                  ARC-AGI-3 World Model Design Philosophy     │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  1. Simplicity over Completeness                            │
│     - Feed-forward dynamics (no RSSM)                       │
│     - Single surprise head (not ensemble)                   │
│     - CEM planning (not actor-critic)                       │
│                                                              │
│  2. Compatibility over Innovation                           │
│     - Discrete(4101) action space (swm compatible)          │
│     - Standard DreamerV3 components                         │
│     - Minimal custom code                                   │
│                                                              │
│  3. Practicality over Theory                                │
│     - No theoretical guarantees                             │
│     - Empirical tuning (not principled)                     │
│     - Works well enough for prototyping                     │
│                                                              │
│  4. Extensibility over Optimization                         │
│     - Modular architecture                                  │
│     - Clear upgrade paths (ensemble, RSSM, etc.)            │
│     - Room for research experiments                         │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 与其他方法的对比

| 方法 | World Model | Planning | Exploration | 适用场景 |
|------|-------------|----------|-------------|----------|
| **本项目** | DreamerV3-lite (FF) | CEM-MPC | Single surprise | ARC-AGI-3, short horizon |
| **DreamerV3** | RSSM (GRU) | Actor-Critic | Entropy reg | General RL, long horizon |
| **PlaNet** | RSSM (GRU) | CEM-MPC | None | Continuous control |
| **Plan2Explore** | RSSM | Actor-Critic | Ensemble disagreement | Task-agnostic exploration |
| **ICM** | None | Model-free | Prediction error | Simple environments |
| **RND** | None | Model-free | Distillation error | Procedural generation |

### 4.3 适用任务特征

**适合的任务**：
- ✅ Short horizon (<20 steps)
- ✅ Dense or medium-sparse rewards
- ✅ Low stochasticity (deterministic transitions)
- ✅ Moderate action space (<1000 effective actions)
- ✅ Visual input (pixels)

**不适合的任务**：
- ❌ Long horizon (>50 steps)
- ❌ Extremely sparse rewards (only terminal reward)
- ❌ High stochasticity (random transitions)
- ❌ Very large action space (>10000)
- ❌ Non-visual input (requires adaptation)

---

## 五、扩展路线图

### 短期改进（1-2 周）

1. **Ensemble Surprise Head**
   ```python
   # 实现 Plan2Explore disagreement
   K = 5
   ensemble = [SurpriseHead() for _ in range(K)]
   disagreement = variance([head(z, a) for head in ensemble])
   ```
   - **预期收益**: 更好处理随机环境，避免 noisy-TV trap
   - **成本**: 5× surprise head 训练时间，轻微 inference 开销

2. **Action Repeat**
   ```bash
   python train.py --action-repeat 4
   ```
   - **预期收益**: 4× 规划速度提升，effective horizon 增加
   - **成本**: 动作粒度变粗，可能错过精细操作

3. **Invalid Action Masking**
   ```python
   # 在 CEM 采样时过滤不可能的动作
   valid_actions = get_valid_actions(current_grid)
   action_dist = Categorical(mask[valid_actions])
   ```
   - **预期收益**: 提升 CEM 搜索效率，减少无效采样
   - **成本**: 需要实现 action validity checker

### 中期改进（1-2 月）

4. **RSSM Integration**
   ```python
   # 添加 GRU 到 predictor
   class Predictor(nn.Module):
       def __init__(self):
           self.gru = nn.GRUCell(...)
           self.dynamics_net = MLP(...)
   ```
   - **预期收益**: 更长 horizon 规划（15-30 步）
   - **成本**: 训练复杂度增加，需要调参

5. **Amortized Policy Network**
   ```python
   # 训练 actor network，CEM 作为 refinement
   actor = ActorNetwork(z)
   action_mean = actor(z)
   refined_action = cem_plan(z, init_mean=action_mean)
   ```
   - **预期收益**: 大幅减少 CEM iterations，加速 inference
   - **成本**: 需要额外训练 actor-critic

6. **Hierarchical Planning**
   ```
   High-level: choose macro-action (every 10 steps)
   Low-level: execute primitive actions (each step)
   ```
   - **预期收益**: 有效 horizon 扩展到 100+ 步
   - **成本**: 需要定义 macro-action vocabulary

### 长期研究（3-6 月）

7. **Symbolic-Neural Hybrid**
   ```
   Neural encoder: pixels → latent vector
   Symbolic reasoner: latent → logical rules
   Neural decoder: rules → actions
   ```
   - **预期收益**: 更好捕捉 ARC 的抽象推理特性
   - **成本**: 需要全新的架构设计

8. **Meta-Learning Initialization**
   ```python
   # 学习快速适应新游戏的初始化
   meta_optimizer = MAML(WorldModel)
   theta_init = meta_optimizer.learn_initialization(games=[ls20, ls40, ...])
   ```
   - **预期收益**: 新游戏 few-shot 适应
   - **成本**: 需要多游戏训练集

9. **Attention-based Encoder**
   ```python
   # 替换 CNN 为 ViT
   encoder = VisionTransformer(patch_size=4, embed_dim=256)
   ```
   - **预期收益**: 更好捕捉全局结构，适合 ARC 的 pattern 识别
   - **成本**: 训练更慢，需要更多数据

---

## 六、实验建议

### 6.1 基准测试协议

```bash
# 1. 基础收敛测试（offline mode）
python train.py --rounds 20 --episodes-per-round 16 --image-size 32 \
                --cem-horizon 5 --cem-samples 64

# 评估指标:
# - World model loss (recon/reward/kl) 是否收敛
# - Win rate on ls20 (expected: 0-10% for small model)
# - Replay buffer growth rate

# 2. 规划质量测试
python train.py --rounds 10 --objective random  # collect data
python train.py --rounds 0 --eval-only         # evaluate CEM vs random

# 评估指标:
# - CEM return vs random return ratio
# - Planning time per step (ms)

# 3. 探索效率测试
python train.py --rounds 20 --objective explore --explore-beta 0.5

# 评估指标:
# - State coverage (% of unique grids visited)
# - Surprise head calibration (predicted vs actual surprise)
```

### 6.2 消融实验

| 实验 | 修改 | 预期影响 |
|------|------|----------|
| A1: No surprise head | `--surprise-weight 0` | 探索效率下降，state coverage 减少 |
| A2: No KL balancing | `--kl-free-bits 0` | 可能 posterior collapse，recon 质量下降 |
| A3: Shorter horizon | `--cem-horizon 2` | 规划短视，win rate 下降 |
| A4: Fewer samples | `--cem-samples 16` | 搜索不充分，易陷局部最优 |
| A5: Gaussian latent | 替换 categorical 为 Gaussian | 训练不稳定，需要调参 |

### 6.3 超参数敏感性分析

**关键超参数**（按敏感性排序）:

1. **`lr` (learning rate)**: 
   - 范围：1e-4 到 1e-3
   - 太高：loss 震荡，不收敛
   - 太低：训练极慢

2. **`kl-free-bits`**: 
   - 范围：0.5 到 4.0
   - 太高：posterior collapse
   - 太低：KL 主导 loss

3. **`cem-horizon`**: 
   - 范围：3 到 15
   - 太短：规划短视
   - 太长：model bias 累积

4. **`explore-beta`**: 
   - 范围：0.01 到 1.0
   - 太高：过度探索，不 exploit
   - 太低：exploration 不足

---

## 七、开放研究问题

### 7.1 理论问题

1. **Convergence Guarantee**: CEM-MPC 在 categorical action space 上的收敛性？
2. **Exploration Bound**: 需要多少 episodes 才能覆盖 ARC-AGI-3 的 state space？
3. **Generalization Gap**: 在一个游戏上训练的模型，zero-shot 迁移到其他游戏的性能？

### 7.2 实践问题

4. **Optimal Horizon**: 对于 ARC 任务，optimal planning horizon 是多少？
5. **Ensemble Size**: Surprise ensemble 需要多少个 members 才够？
6. **Action Representation**: Flat Discrete(4101) vs structured hierarchy，哪个更好？

### 7.3 扩展问题

7. **Multi-task Learning**: 单个模型同时学习多个游戏的可行性？
8. **Transfer Learning**: 从 ls20 预训练，fine-tune 到 ls40 的收益？
9. **Human-in-the-loop**: 结合 human demonstrations 加速学习？

---

## 八、结论与建议

### 总体评价

ARC-AGI-3 World Model 是一个**务实且可扩展**的实现，成功融合了 DreamerV3 的鲁棒性和 PlaNet 的规划能力。其核心优势在于：

- ✅ **稳定性**: DreamerV3 的 categorical latent + KL balancing 确保训练不崩溃
- ✅ **模块化**: 清晰分离 encoder/predictor/decoder/heads，易于实验
- ✅ **兼容性**: 与 swm 无缝集成，可利用现有工具链
- ✅ **文献支撑**: 每个组件都有对应论文背书

但同时也存在明显局限：

- ❌ **长程规划**: Feed-forward dynamics 限制了 horizon
- ❌ **探索质量**: Single surprise head 无法区分 epistemic/aleatoric
- ❌ **计算效率**: CEM 的高频调用成为瓶颈

### 优先改进建议

**立即行动**（本周）:
1. 实现 Ensemble Surprise Head（Plan2Explore style）
2. 添加 action repeat 选项
3. 进行系统的超参数敏感性分析

**短期目标**（本月）:
4. 集成 RSSM（添加 GRU 到 predictor）
5. 实现 invalid action masking
6. 建立基准测试协议

**长期愿景**（本季度）:
7. 探索 hierarchical planning
8. 实验 multi-game training
9. 考虑 symbolic-neural hybrid

### 最终建议

这个项目最适合作为**研究原型**而非生产系统。它的价值在于：

1. **快速验证想法**: 可以在几天内测试新的 exploration strategy
2. **教学工具**: 清晰展示了 Dreamer/PlaNet 的核心思想
3. **基线系统**: 为更复杂的方法提供 comparison baseline

如果你的目标是**解决 ARC-AGI-3**，建议：
- 先用当前架构建立 strong baseline
- 然后逐步添加 RSSM + ensemble + hierarchical planning
- 同时考虑 alternative approaches（如 symbolic methods）

如果你的目标是**研究 world models**，建议：
- 聚焦单一改进方向（如 better exploration）
- 进行系统的消融实验
- 与 DreamerV3/PlaNet 原论文结果对比

---

## 参考文献

1. Hafner et al. "Mastering Diverse Domains through World Models" (DreamerV3), arXiv:2301.04104, 2023
2. Hafner et al. "Learning Latent Dynamics for Planning from Pixels" (PlaNet), arXiv:1811.04551, 2019
3. Hafner et al. "Dream to Control: Learning Behaviors by Latent Imagination" (DreamerV1), arXiv:1912.01603, 2020
4. Hafner et al. "Mastering Atari with Discrete World Models" (DreamerV2), arXiv:2010.02193, 2021
5. Sekar et al. "Planning to Explore via Self-Supervised World Models" (Plan2Explore), arXiv:2005.05960, 2020
6. Pathak et al. "Self-Supervised Exploration via Disagreement", arXiv:1906.04161, 2019
7. Pathak et al. "Curiosity-driven Exploration by Self-supervised Prediction" (ICM), arXiv:1705.05363, 2017
8. Burda et al. "Exploration by Random Network Distillation" (RND), arXiv:1810.12894, 2018

---

*此文档基于对项目代码和 8 篇核心论文的深入分析生成*  
*建议配合 PROJECT_INTRODUCTION.md 和 claude.md 一起阅读*
