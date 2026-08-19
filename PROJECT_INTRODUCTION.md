# arcagi3-worldmodel 项目详细介绍

## 项目概述

**arcagi3-worldmodel** 是一个将 ARC-AGI-3 游戏 API 封装为 Gymnasium 环境的项目，并实现了一个 DreamerV3 风格的世界模型（world model），用于在 ARC-AGI-3 任务上进行学习和规划。该项目遵循官方 Gymnasium 的 *Create a Custom Environment* 指南和 ARC-AGI-3 的 REST API 规范构建。

### 核心目标

1. **提供标准 RL 接口**：通过 `reset()` / `step()` 循环驱动 ARC-AGI-3 游戏，兼容任何 Gymnasium 工具（wrappers、向量化、RL 库）
2. **实现世界模型学习**：基于 DreamerV3 架构，学习环境的动态模型并进行 latent imagination 规划
3. **支持持续学习**：实现 collect → train → solve → collect 的循环，支持在线 fine-tuning
4. **探索驱动**：使用 learned surprise head 进行不确定性驱动的探索（非 ε-greedy）

---

## 项目结构

```
/workspace/
├── README.md                 # 项目主文档
├── data_models.py            # 数据类型定义（Pydantic 模型、颜色枚举等）
├── client.py                 # ARC-AGI-3 API 客户端（HTTP + Mock）
├── env.py                    # Gymnasium 环境实现
├── train.py                  # 持续学习脚本（世界模型 + CEM-MPC 规划）
├── pyproject.toml            # 项目依赖配置
├── uv.lock                   # 依赖锁定文件
├── .env.template             # 环境变量模板
├── bibliography/             # 论文文献库
│   ├── README.md
│   ├── dreamerv3.md          # DreamerV3 (arXiv:2301.04104)
│   ├── dreamerv2.md          # DreamerV2 (arXiv:2010.02193)
│   ├── dreamerv1.md          # DreamerV1 (arXiv:1912.01603)
│   ├── planet.md             # PlaNet (arXiv:1811.04551)
│   ├── plan2explore.md       # Plan2Explore (arXiv:2005.05960)
│   ├── icm.md                # ICM (arXiv:1705.05363)
│   ├── disagreement.md       # Disagreement Exploration (arXiv:1906.04161)
│   └── rnd.md                # RND (arXiv:1810.12894)
├── shell/
│   └── test.sh               # 测试脚本
└── tests/
    ├── test_env.py           # 环境测试
    ├── test_swm_integration.py # stable-worldmodel 集成测试
    └── test_train.py         # 训练脚本测试
```

---

## 核心模块详解

### 1. `data_models.py` - 数据类型定义

定义了与 ARC-AGI-3 API 交互所需的所有数据结构：

#### 常量
- `GRID = 64`: 游戏帧大小为 64×64
- `NUM_COLORS = 16`: 16 种固定颜色

#### `Color` (IntEnum)
16 种 ARC-AGI 颜色的枚举，可直接用作颜色 ID：
```python
class Color(IntEnum):
    BLACK = 0      # (0, 0, 0)
    BLUE = 1       # (0, 116, 217)
    RED = 2        # (255, 65, 54)
    GREEN = 3      # (46, 204, 64)
    YELLOW = 4     # (255, 220, 0)
    GREY = 5       # (170, 170, 170)
    FUCHSIA = 6    # (240, 18, 190)
    ORANGE = 7     # (255, 133, 27)
    AZURE = 8      # (127, 219, 255)
    MAROON = 9     # (135, 12, 37)
    WHITE = 10     # (255, 255, 255)
    DARK_GREY = 11 # (99, 99, 99)
    PINK = 12      # (255, 167, 167)
    TEAL = 13      # (0, 128, 128)
    PURPLE = 14    # (128, 0, 128)
    NEAR_BLACK = 15 # (60, 60, 60)
```

#### `GameState` (str, Enum)
游戏生命周期状态：
- `NOT_PLAYED`: 未开始
- `NOT_FINISHED`: 进行中
- `WIN`: 胜利（终止状态）
- `GAME_OVER`: 失败（终止状态）

#### `FrameData` (Pydantic BaseModel)
API 返回的帧数据快照：
```python
class FrameData(BaseModel):
    game_id: str
    guid: str                      # 会话 ID
    frame: list[list[list[int]]]   # 64×64 颜色 ID 网格列表
    state: GameState
    levels_completed: int          # 已完成关卡数
    win_levels: int                # 胜利所需关卡数
    action_input: dict[str, Any]
    available_actions: list[int]
```

---

### 2. `client.py` - API 客户端

实现了与 ARC-AGI-3 服务器通信的客户端接口。

#### `ArcClient` (抽象基类)
定义了客户端接口：
```python
def list_games() -> list[str]
def open_scorecard(tags=None) -> str
def get_scorecard(card_id: str) -> dict
def close_scorecard(card_id: str) -> dict
def reset(game_id: str, card_id: str, guid: str = "") -> FrameData
def action(action_id, game_id, guid, x, y, reasoning) -> FrameData
def close()
```

#### `HttpArcClient` (真实 API 客户端)
- **Base URL**: `https://three.arcprize.org`（或本地 `http://localhost:8001`）
- **认证**: `X-API-Key` header
- **Session 管理**: 使用 `requests.Session` 保持 session affinity（AWSALB cookie）
- **API 端点**:
  - `GET /api/games`: 获取可用游戏列表
  - `POST /api/scorecard/open`: 打开计分板
  - `POST /api/scorecard/close`: 关闭计分板
  - `POST /api/cmd/RESET`: 重置/开始游戏
  - `POST /api/cmd/ACTION1..ACTION6`: 执行动作

#### `MockArcClient` (离线模拟客户端)
- 无需网络/API key
- 用于测试、开发和初始实验
- 模拟一个简单的游戏环境

---

### 3. `env.py` - Gymnasium 环境

实现了 `ArcAgi3Env` 类，将 ARC-AGI-3 游戏封装为标准 Gymnasium 环境。

#### 设计特点

**单一环境，双重用途**：
- 可独立使用：`gym.make("arcagi3/ArcAgi3-v0", game_id="ls20")`
- 可与 stable-worldmodel (swm) 配合使用：`swm.World("swm/ArcAgi3-v0", ...)`

**动作空间设计**：
```python
# 扁平的 Discrete(4101) 空间
# 5 个简单动作 + 64×64 点击位置 = 4101 个动作
action_space = spaces.Discrete(N_ACTIONS)  # N_ACTIONS = 5 + 64*64 = 4101

# 编码规则：
# index 0..4           -> ACTION1..ACTION5 (简单动作)
# index 5 + (y*64 + x) -> ACTION6 click at (x, y)
```

**观察空间**：
```python
# 64×64 网格，每个单元格一个颜色 ID (0-15)
observation_space = spaces.Box(low=0, high=15, shape=(64, 64), dtype=np.uint8)
```

#### 核心方法

```python
def reset(seed=None, options=None) -> tuple[np.ndarray, dict]:
    """
    - 调用 POST /api/cmd/RESET
    - 自动管理 scorecard（打开/重启）
    - 返回 observation 和 info dict
    """

def step(action) -> tuple[np.ndarray, float, bool, bool, dict]:
    """
    - 接受 flat int 或 {"id", "x", "y"} dict
    - 调用 POST /api/cmd/ACTIONn
    - reward = levels_completed 增量 + WIN 奖励 (+1)
    - terminated = True 当 state 为 WIN 或 GAME_OVER
    """

def render() -> Any:
    """支持 'ansi', 'rgb_array', 'human' 模式"""
```

#### Info Dict 内容
```python
info = {
    "state": "NOT_FINISHED" | "WIN" | "GAME_OVER",
    "available_actions": [1, 2, ...],
    "levels_completed": int,
    "win_levels": int,
    "guid": str,
    "game_id": str,
    "card_id": str,
    "action_input": {...},
    "frame_stack": [...]  # 完整的多层原始帧
}
```

#### 辅助函数
```python
def encode_action(action_id: int, x: int = 0, y: int = 0) -> int:
    """将 (id, x, y) 映射到 flat Discrete index"""

def decode_action(index: int) -> dict[str, int]:
    """逆操作，返回 {"id", "x", "y"}"""

def register_swm():
    """注册 swm 命名空间的环境 (swm/ArcAgi3-v0, swm/ArcAgi3Mock-v0)"""
```

---

### 4. `train.py` - 持续学习脚本

一个自包含的脚本，实现了完整的 **collect → train → solve → collect** 循环。

#### 架构概览

```
round 0 : 无模型 → 随机行动 → 填充 replay buffer → 训练
round k : 使用 CEM-MPC 规划（基于当前世界模型）→ 收集新经验 → fine-tune 模型
```

#### 世界模型架构 (PixelWorldModel)

DreamerV3 风格的 feed-forward 世界模型（无 RSSM GRU）：

```
encoder (CNN)        frame_t              -> POSTERIOR logits q(z|x)
action embedding     action_t (Discrete)  -> a_t
predictor (MLP)      [z_t, a_t]           -> PRIOR/dynamics logits p(z'|z,a)
decoder (deconv)     z                    -> frame (recon loss)
reward head (MLP)    z                    -> two-hot/symlog reward
continue head (MLP)  z                    -> episode continue flag
surprise head (MLP)  [z_t, a_t]           -> LEARNED novelty signal
```

**关键特性**：

1. **Categorical Latents**: 
   - 潜变量是 `n_cat` 个 softmax 分类变量的向量
   - 默认：32 classes × 8 categoricals = 256 dim
   - Straight-through sampling + 1% unimix

2. **Two-Hot Reward Head**:
   - symlog 压缩大范围值
   - 41 bins 均匀分布在 symlog 空间 [-20, 20]
   - Cross-entropy loss

3. **Learned Surprise Head**:
   - 预测模型的 one-step surprise KL
   - 用于 exploration bonus 和 confidence 估计
   - `confidence = exp(-surprise)` ∈ (0, 1]

4. **KL Balancing** (DreamerV3):
   - Dynamics KL: `KL(q(z'|x') || p(z'|z,a))` with free bits
   - Representation KL: `KL(p(z'|z,a) || q(z'|x'))` with free bits
   - β_dyn = 1.0, β_rep = 0.1, free_bits = 1.0 nat

#### 损失函数
```python
loss = recon + reward_weight * reward_loss + continue_weight * cont_loss \
       + surprise_weight * surprise_loss + kl_dyn * kl_dyn_t + kl_rep * kl_rep_t
```

#### CEM-MPC 规划器

Categorical Cross-Entropy Method for Model Predictive Control：

```python
def cem_plan(model, frame, candidates, horizon, samples, iters, topk, objective):
    """
    1. 从当前帧编码得到初始 latent z0
    2. 初始化均匀分布 over candidates
    3. For each CEM iteration:
       - 采样 samples 个 action sequences
       - 在 latent space 中 rollout (prior prediction)
       - 计算每个 sequence 的 cost:
         * reward: -(predicted_reward + explore_beta * predicted_surprise)
         * explore: -predicted_surprise
       - 选择 topk elites
       - 更新 categorical distribution
    4. 返回 best first action
    """
```

**规划目标**：
- `--objective reward`: 任务导向，带 exploration bonus
- `--objective explore`: 纯 novelty-seeking

#### 持续学习循环

```python
for round in rounds:
    # 1. COLLECT
    if model is None:
        policy = RandomCandidatePolicy(candidates)  # Round 0: random
    else:
        policy = MPCPolicy(model, candidates)       # Round k+: MPC
    
    world.collect(writer=buffer, episodes=N, seed=...)
    
    # 2. TRAIN
    loader = DataLoader(buffer, batch_size=..., shuffle=True)
    fit(model, loader, epochs=..., lr=...)
    save_checkpoint(model, path)
    
    # 3. EVAL
    results = greedy_eval(model, candidates, episodes=...)
    log(win_rate, mean_levels, mean_len)
```

#### 命令行参数

```bash
# 环境
--online                    # 使用真实 API
--game GAME_ID              # 指定游戏（如 ls20, sc25）

# 循环控制
--rounds N                  # 轮数（<=0 表示无限运行直到 Ctrl-C）
--episodes-per-round N      # 每轮收集的 episode 数
--num-envs N                # 并行环境数
--max-episode-steps N       # 最大步数（默认 80）

# 模型配置
--image-size N              # 输入图像大小（默认 32）
--latent-dim N              # 潜变量维度（默认 128）
--latent-classes N          # 每个 categorical 的类别数（默认 32）
--reward-bins N             # two-head bins 数（默认 41）

# 训练超参数
--epochs-per-round N        # 每轮训练 epoch 数
--batch-size N              # 批次大小
--lr FLOAT                  # 学习率（默认 3e-4）
--reward-weight FLOAT       # reward loss 权重
--continue-weight FLOAT     # continue loss 权重
--surprise-weight FLOAT     # surprise loss 权重
--kl-free-bits FLOAT        # KL free bits（默认 1.0）
--kl-dyn FLOAT              # dynamics KL weight（默认 1.0）
--kl-rep FLOAT              # representation KL weight（默认 0.1）

# 规划配置
--cem-horizon N             # CEM rollout 长度（默认 5）
--cem-samples N             # CEM 采样数（默认 64）
--cem-iters N               # CEM 迭代次数（默认 2）
--cem-topk N                # CEM elite 数量（默认 8）
--objective reward|explore  # 规划目标
--explore-beta FLOAT        # exploration bonus 权重（默认 0.1）
--click-stride N            # ACTION6 点击网格步长（1=全分辨率 64×64）

# 监控
--eval-episodes N           # 每轮评估 episode 数
--record-stats              # 记录 episode 统计信息
--video-dir DIR             # 录制评估视频到目录

# 其他
--resume CKPT_PATH          # 从 checkpoint 恢复/继续
--seed N                    # 随机种子
--device cuda|cpu           # 设备
--ckpt-dir DIR              # checkpoint 目录
--log-file FILE             # 日志文件
--verbose                   # DEBUG 级别日志
```

#### 使用示例

```bash
# 离线模式（mock game，无需 API key）
python train.py --rounds 10 --episodes-per-round 16 --image-size 32 --eval-episodes 2

# 恢复/继续学习
python train.py --resume checkpoints/mock-grid-v0.pt --rounds 5

# 纯探索模式
python train.py --rounds 5 --objective explore

# 在线模式（真实 API）
python train.py --online --game ls20 --rounds 10 --eval-episodes 2

# 无限运行（直到 Ctrl-C）
python train.py --rounds 0 --episodes-per-round 16
```

---

### 5. `bibliography/` - 论文文献库

项目基于以下核心论文，每个 `<slug>.md` 是从对应 PDF 提取的 Markdown 版本：

| 论文 | arXiv | 年份 | 用途 |
|------|-------|------|------|
| **DreamerV3** | [2301.04104](https://arxiv.org/abs/2301.04104) | 2023 | 世界模型基线：随机 categorical latent + symlog/two-hot/free-bits/KL-balancing |
| **PlaNet** | [1811.04551](https://arxiv.org/abs/1811.04551) | 2019 | Latent world-model + CEM-MPC 规划框架 |
| **DreamerV1** | [1912.01603](https://arxiv.org/abs/1912.01603) | 2020 | Latent imagination 中的 actor-critic |
| **DreamerV2** | [2010.02193](https://arxiv.org/abs/2010.02193) | 2021 | Categorical latent + KL balancing 的来源 |
| **Plan2Explore** | [2005.05960](https://arxiv.org/abs/2005.05960) | 2020 | Ensemble-disagreement 探索：surprise head 的升级路径 |
| **Disagreement** | [1906.04161](https://arxiv.org/abs/1906.04161) | 2019 | 为什么 disagreement 优于 prediction-error curiosity |
| **ICM** | [1705.05363](https://arxiv.org/abs/1705.05363) | 2017 | Prediction-error curiosity，learned-surprise head 的基础 |
| **RND** | [1810.12894](https://arxiv.org/abs/1810.12894) | 2018 | 通过 distillation error 的新奇性信号 |

代码中通过 `# ref: bibliography/<slug>.md` 注释引用这些论文。

---

## 安装与使用

### 安装

```bash
# 核心依赖（包括 stable-worldmodel）
pip install -e .

# + HTTP 客户端依赖（requests）
pip install -e ".[http]"

# + 开发依赖（pytest, requests）
pip install -e ".[dev]"
```

### 快速开始

#### 离线模式（无需 API key）

```python
import gymnasium as gym
import env  # 注册 gym IDs
from env import encode_action

# 创建 mock 环境
e = gym.make("arcagi3/ArcAgi3Mock-v0", render_mode="ansi")
obs, info = e.reset(seed=0)

# 执行动作（ACTION6 click at (12, 30)）
obs, reward, terminated, truncated, info = e.step(encode_action(6, x=12, y=30))

print(info["state"], info["available_actions"])
print(e.render())
e.close()
```

#### 在线模式（真实 API）

```bash
# 设置 API key
cp .env.template .env
# 编辑 .env，设置 ARC_API_KEY=your_key
```

```python
import gymnasium as gym
import env

# 创建真实 API 环境
e = gym.make("arcagi3/ArcAgi3-v0", game_id="ls20")
obs, info = e.reset(seed=0)  # POST /api/cmd/RESET

# 执行动作（dict 形式也可）
obs, reward, term, trunc, info = e.step({"id": 6, "x": 12, "y": 30})

e.close()  # 自动关闭 scorecard
```

### 与 stable-worldmodel 集成

```python
import stable_worldmodel as swm
from env import register_swm

# 注册 swm 命名空间
register_swm()  # 注册 swm/ArcAgi3-v0 和 swm/ArcAgi3Mock-v0

# 创建 world
world = swm.World("swm/ArcAgi3Mock-v0", num_envs=4, image_shape=(64, 64))
world.set_policy(swm.policy.RandomPolicy(seed=0))

# 收集数据到 LanceDB dataset
world.collect("data/arc.lance", episodes=8, seed=0)

# 加载数据集
ds = swm.data.load_dataset("data/arc.lance", num_steps=4)
# ds.pixels, ds.action, ds.reward, ...
```

---

## ARC-AGI-3 → Gymnasium 映射表

| ARC-AGI-3 | Gymnasium |
|-----------|-----------|
| `POST /api/cmd/RESET` | `env.reset()`（也在 GAME_OVER 后重启） |
| `POST /api/cmd/ACTION1..6` | `env.step(action)` |
| `frame` (64×64 grid) | observation `Box(0, 15, (64, 64), uint8)` |
| `state` ∈ {NOT_PLAYED, NOT_FINISHED, WIN, GAME_OVER} | `info["state"]`; WIN/GAME_OVER ⇒ `terminated=True` |
| `levels_completed` 增加 | `reward` (delta), WIN 时 +`win_bonus` |
| `available_actions`, `win_levels`, `guid`, full frame stack | `info[...]` |
| scorecard open/close | 在 `reset()`/`close()` 中自动管理 |

**Truncation**: 由 `TimeLimit` wrapper 处理（通过 `max_episode_steps=80`）

---

## 设计理念与技术决策

### 1. 为什么使用扁平 Discrete 动作空间？

- **stable-worldmodel 要求**: swm 的 `EverythingToInfoWrapper` 拒绝 dict actions，`CategoricalCEMSolver` 断言 Discrete
- **简化规划**: CEM-MPC 可以直接在 flat index 上操作
- **便利性**: `step()` 仍接受 dict 形式 `{id, x, y}` 作为语法糖

### 2. 为什么选择 feed-forward 而非 RSSM？

- **简化实现**: 去掉 GRU 递归，降低复杂度
- **足够表达力**: 对于 ARC-AGI-3 的短 horizon 规划，feed-forward 已足够
- **训练稳定性**: 减少 vanishing/exploding gradient 问题

### 3. 为什么使用 learned surprise head 而非 ensemble disagreement？

- **计算效率**: 单个 head 比 ensemble 更快
- **足够有效**: 对于初步探索，amortized surprise 是合理的近似
- **升级路径**: 代码结构支持未来切换到 Plan2Explore 的 ensemble 方法

### 4. 为什么采用 continual learning 而非从头训练？

- **数据效率**: 每轮 fine-tune 利用之前学到的知识
- **适应性强**: 可以适应游戏的变化或新游戏
- **符合实际**: ARC-AGI-3 的 server-side state 无法 arbitrary reset，必须 episode-rollout

---

## 测试

```bash
# 运行所有测试
pytest -q

# 包括 gymnasium.utils.env_checker.check_env 验证
```

测试覆盖：
- 环境基本功能（reset, step, render）
- Gymnasium contract 合规性
- stable-worldmodel 集成
- 训练脚本端到端运行

---

## 已知限制与开放研究问题

### 限制

1. **网络延迟**: 在线模式下每个 step 是一次 HTTP 调用，速度受限
2. **Server-side state**: ARC-AGI-3 状态在游戏服务器上，无法 arbitrary reset
3. **稀疏奖励**: ARC-AGI-3 的奖励非常稀疏（仅在完成关卡时）
4. **小模型**: 当前 CNN 世界模型容量有限

### 开放研究方向

1. **Scaling**: 增大模型容量、horizon、候选动作集
2. **Reward shaping**: 设计更好的内在奖励信号
3. **Ensemble upgrade**: 实现 Plan2Explore 的 disagreement ensemble
4. **Hierarchical planning**: 分层规划以处理 long-horizon 任务
5. **Transfer learning**: 在不同游戏间迁移学到的世界模型

---

## 总结

**arcagi3-worldmodel** 是一个完整的、可运行的世界模型实现，具备以下特点：

✅ **生产就绪**: 完整的错误处理、日志、checkpointing  
✅ **研究友好**: 模块化设计、清晰的文献引用、可扩展架构  
✅ **双重模式**: 离线 mock + 在线真实 API  
✅ **持续学习**: collect → train → solve 循环，支持 warm-start  
✅ **探索驱动**: learned surprise head 提供 uncertainty-driven exploration  
✅ **Gymnasium 兼容**: 标准接口，易于集成现有 RL 工具链  
✅ **swm-ready**: 原生支持 stable-worldmodel  

这个项目的 scaffolding 已经完整且正确——实际解决 ARC-AGI-3 问题是开放研究，scaling 模型/horizon 和 reward shaping 是下一步的研究方向。

---

## 参考资源

- [ARC-AGI-3 GitHub](https://github.com/arcprize/ARC-AGI-3-Agents)
- [ARC-AGI-3 REST API Docs](https://docs.arcprize.org)
- [Gymnasium Custom Env Guide](https://gymnasium.farama.org/introduction/create_custom_env/)
- [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel)

---

*文档生成时间: 2026*  
*基于项目版本: arcagi3-worldmodel (Git repository)*
