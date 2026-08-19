# Claude.md - AI Assistant Decision Guide for arcagi3-worldmodel

## 项目核心认知

这是一个 **ARC-AGI-3 Gymnasium 环境 + DreamerV3 世界模型** 的实现项目。关键特点：

1. **单一环境设计**: `ArcAgi3Env` 既可直接用，也可与 stable-worldmodel (swm) 配合
2. **持续学习循环**: collect → train → solve → collect（Dreamer/Plan2Explore 风格）
3. **探索驱动**: learned surprise head 提供 uncertainty-driven exploration（非 ε-greedy）
4. **双重模式**: offline mock（测试/开发）+ online real API（真实游戏）

---

## 决策指导原则

### 1. 代码修改时的优先级

```
最高优先级 → 保持 swm 兼容性
            ↓
        保持 Gymnasium contract
            ↓
        保持向后兼容（已有 checkpoint）
            ↓
        性能优化
```

**原因**: 
- swm 的 `EverythingToInfoWrapper` 拒绝 dict actions
- swm 的 `CategoricalCEMSolver` 断言 Discrete action space
- 改变动作空间会破坏现有训练流程

### 2. 世界模型架构决策树

```
用户要求改进世界模型
    │
    ├─→ 需要更长 horizon？→ 增加 --cem-horizon（但注意计算成本 O(horizon × samples × iters)）
    │
    ├─→ 需要更好探索？→ 考虑实现 Plan2Explore ensemble disagreement
    │                   → 或调整 --explore-beta / --surprise-weight
    │
    ├─→ 需要更大容量？→ 增加 --latent-dim / --latent-classes
    │                   → 增加 CNN channels
    │
    └─→ 需要更稳定？→ 调整 KL 权重 (--kl-dyn, --kl-rep, --kl-free-bits)
                      → 检查 reward scaling (--reward-bins, --reward-vmax)
```

### 3. 训练问题诊断流程

```
训练不收敛/性能差
    │
    ├─→ 检查 replay buffer 是否足够大（至少 > batch_size）
    │   └─→ early rounds: len(buffer) < batch_size → drop_last=False 已处理
    │
    ├─→ 检查 loss 组成（看 log 中 recon/reward/cont/surprise/kl）
    │   ├─→ recon 高 → encoder/decoder 容量不足
    │   ├─→ reward 高 → reward head 或 symlog support 问题
    │   ├─→ kl 主导 → 调整 --kl-dyn / --kl-rep
    │   └─→ surprise 高 → 环境本身很随机 or 模型未收敛
    │
    ├─→ 检查规划效果
    │   ├─→ MPC 比 random 差 → model bias（预测偏离真实）
    │   │   └─→ 减少 --cem-horizon 或增加训练数据
    │   │
    │   └─→ 评估 win_rate=0 → 正常（小模型 + 短 horizon 难解决 ARC）
    │       └─→ 这是开放研究问题，不是 bug
    │
    └─→ 检查在线模式网络延迟
        └─→ 每 step 一次 HTTP 调用是设计使然，无法优化
```

### 4. 文献引用规则

当修改或解释以下组件时，**必须**引用对应论文：

| 组件 | 引用文件 | 关键概念 | ARCHITECTURE_ANALYSIS.md 章节 |
|------|----------|----------|------------------------------|
| World Model Architecture | `bibliography/dreamerv3.md` | categorical latents, two-hot reward, KL balancing | 二.1 |
| CEM-MPC Planning | `bibliography/planet.md` | latent space planning | 二.2 |
| Actor-Critic in Imagination | `bibliography/dreamerv1.md` | latent imagination | 二.2 |
| Categorical Latent + KL | `bibliography/dreamerv2.md` | discrete representations | 二.1 |
| Learned Surprise Head | `bibliography/icm.md` | prediction-error curiosity | 二.3 |
| Ensemble Upgrade Path | `bibliography/plan2explore.md` + `bibliography/disagreement.md` | disagreement-based exploration | 二.3 |
| Alternative Novelty | `bibliography/rnd.md` | distillation error | 五 |

**示例**:
```python
# ref: bibliography/dreamerv3.md "World model learning": categoricals are a
# 1% uniform + 99% network mixture (unimix), sampled with straight-through.
def _dist(self, logits: torch.Tensor) -> torch.Tensor:
    ...
```

### 4.1 架构分析文档索引

详见 **ARCHITECTURE_ANALYSIS.md**（856 行深度分析），包含：
- 完整架构图与组件映射矩阵
- 每个模块的设计决策与优缺点对比
- 与其他方法（DreamerV3/PlaNet/Plan2Explore）的系统性对比
- 短/中/长期扩展路线图（含代码示例）
- 实验建议与消融方案
- 开放研究问题

### 5. 测试验证要求

任何修改后必须验证：

```bash
# 1. 基础环境测试
pytest tests/test_env.py -v

# 2. swm 集成测试
pytest tests/test_swm_integration.py -v

# 3. 训练脚本端到端（offline mode）
python train.py --rounds 2 --episodes-per-round 4 --image-size 16 --eval-episodes 1

# 4. Gymnasium contract 检查
python -c "from gymnasium.utils.env_checker import check_env; \
           import env; e = env.make_mock_env(); check_env(e)"
```

---

## 常见陷阱与解决方案

### 陷阱 1: 动作空间混淆

**问题**: 用户期望 dict action，但环境使用 flat Discrete

**解决**: 
```python
# 正确用法（两者都可）:
env.step(encode_action(6, x=12, y=30))  # flat int
env.step({"id": 6, "x": 12, "y": 30})   # dict（语法糖）

# 规划器输出 flat int:
action = cem_plan(...)  # returns int
obs, rew, term, trunc, info = env.step(action)
```

### 陷阱 2: 在线模式速度慢

**问题**: `--num-envs` 太大导致 HTTP 请求堆积

**解决**: 
```bash
# 推荐配置（在线模式）:
python train.py --online --game ls20 --num-envs 2 --episodes-per-round 8

# 而非:
python train.py --online --game ls20 --num-envs 16  # 太慢
```

### 陷阱 3: Checkpoint 不兼容

**问题**: 修改模型结构后旧 checkpoint 无法加载

**解决**:
```python
# 方案 A: 保持 config 不变，只改训练超参数
# 方案 B: 从 scratch 重新训练（记录新 config）
# 方案 C: partial load（只加载匹配的层）

# 当前设计：checkpoint 包含 config，自动检测 image_size 等
if resume_path:
    model, config = load_checkpoint(resume_path, device)
    S = config["image_size"]  # 自动匹配
```

### 陷阱 4: Surprise head 不学习

**问题**: surprise loss 始终很高或很低

**诊断**:
```python
# 检查 surprise_target 的分布
surprise_target = symlog(kl_divergence)  # 应该在合理范围

# 调整权重
--surprise-weight 0.1  # 降低（默认 1.0）
--explore-beta 0.01    # 降低 exploration bonus（默认 0.1）
```

### 陷阱 5: CEM 规划陷入局部最优

**问题**: 总是选择相同的 action sequence

**解决**:
```bash
# 增加 exploration:
--cem-samples 128      # 更多采样（默认 64）
--cem-iters 4          # 更多迭代（默认 2）
--explore-beta 0.5     # 更高 exploration bonus

# 或切换到纯探索模式:
--objective explore
```

---

## 扩展建议（未来工作）

### 短期（易实现）

1. **Ensemble Surprise Head**: 
   - 实现 Plan2Explore 的 disagreement-based novelty
   - 5 个 ensemble members，计算方差作为 surprise

2. **Curriculum Learning**:
   - 从简单游戏开始（如 ls20），逐步增加难度
   - 利用 checkpoint 迁移学习

3. **Better Reward Shaping**:
   - 加入 intermediate rewards（如接近目标）
   - 需要修改 env.py 的 reward 计算逻辑

### 中期（需要实验）

4. **Hierarchical CEM**:
   - 高层规划：选择 macro-actions
   - 低层执行：细化为具体动作

5. **Attention-based Encoder**:
   - 替换 CNN 为 ViT-style encoder
   - 更好捕捉全局结构

6. **Multi-game Training**:
   - 单个模型学习多个游戏
   - 需要 game embedding 或 conditional computation

### 长期（开放研究）

7. **Symbolic World Model**:
   - 结合 neural + symbolic representation
   - 更适合 ARC 的抽象推理特性

8. **Meta-Learning Initialization**:
   - 学习快速适应新游戏的初始化
   - MAML / Reptile 风格

---

## 快速参考卡片

### 关键文件路径
```
/workspace/
├── env.py              # 环境实现（修改动作/观察空间）
├── train.py            # 训练循环（修改模型/规划/损失）
├── client.py           # API 客户端（修改网络逻辑）
├── data_models.py      # 数据类型（修改 FrameData 等）
└── bibliography/       # 论文文献（引用来源）
```

### 常用命令
```bash
# 快速测试
pytest -q

# 离线训练（debug）
python train.py --rounds 2 --episodes-per-round 4 --image-size 16

# 离线训练（标准）
python train.py --rounds 10 --episodes-per-round 16 --image-size 32

# 在线训练
python train.py --online --game ls20 --rounds 10 --eval-episodes 2

# 恢复训练
python train.py --resume checkpoints/ls20.pt --rounds 5

# 纯探索
python train.py --rounds 5 --objective explore

# 录制视频
python train.py --rounds 10 --video-dir runs/videos --eval-episodes 2
```

### 关键超参数默认值
```
--image-size 32
--latent-dim 128
--latent-classes 32
--reward-bins 41
--lr 3e-4
--batch-size 64
--epochs-per-round 5
--cem-horizon 5
--cem-samples 64
--cem-iters 2
--cem-topk 8
--explore-beta 0.1
--kl-free-bits 1.0
--kl-dyn 1.0
--kl-rep 0.1
```

---

## 自我演化机制

当你（AI assistant）回答关于这个项目的问题时：

1. **首先检查**: 是否有现有实现？是否符合文献？
2. **然后建议**: 最小改动方案是什么？是否需要引用论文？
3. **最后验证**: 如何测试这个改动？可能影响哪些部分？

如果用户提出新功能需求：
- 先查 bibliography 看是否有相关论文支持
- 评估与现有架构的兼容性（特别是 swm）
- 提供渐进式实现路径（从简单到复杂）

如果用户报告 bug：
- 先复现（使用 offline mock mode）
- 定位模块（env/client/train/world-model）
- 检查是否是已知限制（见"已知限制"章节）

---

*此文档应随项目演进定期更新*  
*最后更新：基于 PROJECT_INTRODUCTION.md 生成*
