# MaiGenerator v3 — 可玩性 & 专家混合架构设计

## 改动总览

| # | 改动 | 影响 |
|---|------|------|
| 1 | MoE 难度专家 | Decoder FFN 替换为 MoE，不同难度路由到不同专家 |
| 2 | RST 遍历代替 EOS | 不生成 EOS，生成 RST 填满歌曲时长 |
| 3 | Slide 路径点 Token | 长 Slide 拆分为中间状态 token，解决 Causal Attention 撞尾 |
| 4 | 音频双向 + 谱面因果 | 音频 Encoder 无因果 mask，Decoder 强化近期 attention |
| 5 | 推理时同时押守卫 | 生成时追踪活跃按键数，过滤非法 token |

---

## 1. MoE 难度专家网络

### 设计

```
Decoder FFN (原)              Decoder FFN (MoE)
┌──────────┐                 ┌──────────┐
│ Linear↑  │                 │  Router  │──→ diff_embed
│  GELU    │                 │ Softmax  │
│ Linear↓  │                 └────┬─────┘
└──────────┘                 ┌────┼────┐
                             │ E0 │E1 │...│E5│  ← 6 experts
                             │BAS│ADV│...│ReM│
                             └──┬─┴──┬─┴──┬┘
                                │    │    │
                             ┌──▼────▼────▼──┐
                             │ Weighted Sum   │
                             └───────────────┘
```

- 6 个专家 (BASIC ~ ReMASTER + 宴会谱)
- Router 输入 = difficulty_embedding，输出 softmax 权重
- 训练时用真实难度标签路由，推理时用户指定难度
- 参数增量：6× 原 FFN ≈ +30M（仅 Decoder FFN 替换）

### Router

```python
class DifficultyRouter(nn.Module):
    def __init__(self, d_model, n_experts=6):
        self.router = nn.Linear(d_model, n_experts)
    
    def forward(self, diff_emb):
        # diff_emb: [B, d_model] from difficulty embedding
        weights = F.softmax(self.router(diff_emb), dim=-1)  # [B, 6]
        return weights
```

### 负载均衡

训练时加 auxiliary loss 防止所有样本都路由到同一专家：

```python
L_balance = α * CV(router_weights)²  # 变异系数惩罚
```

---

## 2. RST 遍历代替 EOS

### 当前问题

```
模型生成: [BOS] ... [tap_5] [EOS]   ← ~100 tokens
歌曲时长: 120秒 = 120 × 75 / 8 ≈ 1125 音频帧

只生成了 ~10% 的时长就停了
```

### 改进方案

**不生成 EOS**。改为：

1. 训练时：每个谱面末尾填充 RST 到歌曲时长对应的 token 数
2. 推理时：强制生成 N 帧（N = 歌曲时长 ÷ 每帧时长），每帧可生成 1 个 RST 或多个音符 token
3. 用 `max_beats` 参数控制总长度

```python
# 推理时
beats_per_token = 0.5  # 假设 {8} 拍号
total_beats = song_duration_seconds * bpm / 60
max_frames = int(total_beats / beats_per_token)

for frame in range(max_frames):
    # 每帧生成: RST 或多个音符
    tokens = generate_one_frame()
    if all_rst(tokens):
        continue  # 该帧空，继续下一帧
```

### 帧格式

```
帧定义: 一个节拍位上的完整事件组

[div_8]                           ← 拍号变更
Frame 0:  [RST]                   ← 空帧
Frame 1:  [tap_1]                 ← 单点
Frame 2:  [hld_3] [DUR] [2] [1]  ← 长按
Frame 3:  [SLD_BEG] [3] [sld_1] [sld_3] [sld_5] [SLD_END] ← 滑动
Frame 4:  [RST]                   ← 空帧
...
歌曲结束时自然结束（无需 EOS）
```

---

## 3. Slide 路径点 Token 展开

### 当前问题

```
SLD_BEG → 模型一次生成整个 slide → SLD_END

Causal Attention 看到: [tap_1] ... [SLD_BEG] [sld_3] [sld_6] [sld_1] [SLD_END]
                                                              ↑
                       模型生成 SLD_END 时，要回溯到 sld_1，
                       中间可能隔了几十个 token，Attention 衰减
```

### 改进方案

长 Slide 展开为逐帧的中间状态 token：

```
原:  [SLD_BEG] [3] [sld_3] [sld_6] [sld_1] [SLD_END]

新:  [SLD_BEG] [3] [sld_3]
     [SLD_MID] [sld_6]          ← 中间帧：slide 进行到 6
     [SLD_MID] [sld_1]          ← 中间帧：slide 进行到 1
     [SLD_END]                  ← 结束
```

每个 `[SLD_MID]` 帧插入到正常音符帧之间，确保：
- Decoder 在生成下一步时，能看到"slide 当前在哪个位置"
- 撞尾检测变成"下一个路标点 vs 上一个路标点"

### Token 新增

```
SLD_MID = 229     ← 新增：slide 中间帧标记
```

### 训练数据处理

```python
def unfold_slides(chart_tokens):
    """将 Slide 展开为逐帧 token"""
    unfolded = []
    i = 0
    while i < len(chart_tokens):
        tok = chart_tokens[i]
        if tok == SLD_BEG:
            n_pts = chart_tokens[i+1]
            pts = chart_tokens[i+2 : i+2+n_pts]
            # 第一个点
            unfolded.append(SLD_BEG)
            unfolded.append(1)  # remaining
            unfolded.append(pts[0])
            # 中间点
            for j, pt in enumerate(pts[1:-1]):
                unfolded.append(SLD_MID)
                unfolded.append(n_pts - j - 1)
                unfolded.append(pt)
            # 最后一点
            unfolded.append(SLD_END)
            i += 2 + n_pts + 1  # skip SLD_END
        else:
            unfolded.append(tok)
        i += 1
    return unfolded
```

---

## 4. 注意力机制优化

### 音频 Encoder：双向（不变）

```python
# 音频编码器 — 无 causal mask
audio_feat = audio_encoder(audio_tokens)  # 每个位置可以看前后所有位置
```

### 谱面 Decoder：Causal + 近期强化

```python
# 标准 causal mask
causal_mask = torch.triu(ones, diagonal=1)  # 只能看过去

# 近期强化: 对距离 ≤ W 的位置用更大的 attention bias
local_bias = torch.zeros(T, T)
for i in range(T):
    for j in range(max(0, i-W), i+1):
        local_bias[i, j] = distance_decay(i - j)  # 越近权重越大
```

或更简单：在 Decoder 的 Self-Attention 中加 **滑动窗口 + 全局** 混合：

```python
# 混合注意力: 50% 全局因果 + 50% 局部窗口
attn_scores = 0.5 * global_attn(scores) + 0.5 * local_window_attn(scores) 
```

---

## 5. 推理时同时押守卫

### HandTracker（生成时实时校验）

```python
@dataclass
class HandState:
    active_notes: int = 0          # 当前同时按下的键数
    left_busy_until: float = 0     # 左手空闲时间(拍)
    right_busy_until: float = 0    # 右手空闲时间(拍)
    left_pos: int = None           # 左手当前按键(HOLD中)
    right_pos: int = None          # 右手当前按键(HOLD中)
    slide_active: bool = False     # Slide 进行中
    slide_hand: str = None         # Slide 用哪只手

def allowed_tokens(state, current_beat):
    """
    根据双手状态计算允许的 token。
    
    规则:
      1. active_notes >= 2 → 只能选 RST, DUR, SLD_MID, SLD_END
      2. HOLD/SLIDE 占用中 → 该手不能新按键
      3. 同时押 ≤ 2 (宴会谱除外)
      4. 新按键与占用手的按键距离 ≤ 4 (单手够不到对面)
      5. Slide 中途不能切换手
    """
    allowed = set()
    
    # 基础允许
    allowed.update({RST, DUR})
    
    if state.active_notes < 2:
        # 可以按新键
        if state.left_busy_until <= current_beat:
            allowed.update(all_left_taps)
            allowed.update(all_left_holds)
        if state.right_busy_until <= current_beat:
            allowed.update(all_right_taps)
            allowed.update(all_right_holds)
    
    if state.slide_active:
        allowed.add(SLD_MID)
        allowed.add(SLD_END)
    
    return allowed
```

### 星星 (SLIDE) 不计入同时押

Slide 在 maimai 中用整只手在触摸屏上划，不计入 TAP/HOLD 的按键数。

```python
# 同时押计数时跳过 slide
if not note.is_slide:
    active_notes += 1
```

---

## 6. 节拍先验强引导 (Onset Feature Injection)

### 问题

EnCodec 特征面向通用音频重建，对平缓段落（钢琴、弦乐长音）的"节拍感"不敏感。这些段落没有能量爆发，但有明确的**拍点**。模型在这些段落容易迷路。

### 设计

```
音频 (24kHz) ──→ Onset Detector ──→ onset[t] [T,1] @75Hz
                       │
                       ▼
  Audio Encoder K,V ──→ FiLM(K,V | onset) ──→ Cross-Attention
                         拍点位置 K/V 放大
```

```python
class OnsetFiLM(nn.Module):
    """节拍先验注入：拍点位置放大 Cross-Attn 的 K/V"""
    def __init__(self, d_model=512):
        self.gamma = nn.Linear(1, d_model)
        self.beta  = nn.Linear(1, d_model)
    
    def forward(self, K, V, onset):  # onset: [B,T,1]
        g, b = self.gamma(onset), self.beta(onset)
        return K*(1+g)+b, V*(1+g)+b
```

### 节拍提取（离线预处理）

```python
import librosa, numpy as np
onset = librosa.onset.onset_strength(y=audio, sr=24000, hop_length=320)
onset = onset / (onset.max() + 1e-8)  # [T], 75Hz
```

### 效果

| 场景 | 原 EnCodec | + Onset FiLM |
|------|-----------|-------------|
| 鼓点密集 | ✅ 能量强 | ✅ 强上加强 |
| 钢琴平缓 | ❌ 位置模糊 | ✅ 拍点峰值放大 |
| 弦乐长音 | ❌ 无能量变化 | ✅ 小节线锚点 |

**参数量: ~1K**（可忽略）

---

## 实现路线

### Phase 1: RST 遍历 + 无 EOS（1-2 天）

| 文件 | 改动 |
|------|------|
| `tokenizer.py` | `encode_chart_with_header` 末尾追加 RST 填充 |
| `train.py` | 移除 EOS 依赖，加入 `--max-beats` 参数 |
| `inference.py` | 按歌曲时长生成固定帧数，自动填充 RST |

### Phase 2: Slide 路径点展开（2-3 天）

| 文件 | 改动 |
|------|------|
| `tokenizer.py` | 新增 `SLD_MID` token (229) |
| `train.py` | 预处理时展开 Slide |
| `inference.py` | 推理时逐帧展开 |

### Phase 3: MoE 专家（3-5 天）

| 文件 | 改动 |
|------|------|
| `model.py` | Decoder FFN → MoE + DifficultyRouter |
| `train.py` | 新增 L_balance 负载均衡损失 |

### Phase 4: HandTracker（2-3 天）

| 文件 | 改动 |
|------|------|
| `inference.py` | 新增 HandState + `allowed_tokens()` + 约束采样 |

---

## VRAM 影响

| 组件 | 参数增量 | 显存增量 |
|------|---------|---------|
| MoE (6 experts) | +30M | +4 GB |
| SLD_MID token | 0 | 0 |
| HandTracker | 0 | 0 |
| **总计** | **+30M** | **~+4 GB** |

> 24GB 显存需降 batch_size 到 4

---

## 优先级

| 优先级 | 方案 | 原因 |
|--------|------|------|
| 🔴 P0 | RST 遍历 | 解决"只生成 30s 就停"的核心问题 |
| 🔴 P0 | Slide 展开 | 解决撞尾生成的根本原因 |
| 🟡 P1 | HandTracker | 推理时保证可玩性 |
| 🟢 P2 | MoE 专家 | 不同难度差异化，锦上添花 |
