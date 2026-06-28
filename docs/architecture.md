# MaiGenerator 模型架构详解

## 概述

MaiGenerator 是一个基于 Encoder-Decoder Transformer 的舞萌 (maimai) 谱面自动生成模型。输入音频 + 条件参数 (BPM/难度/等级/曲风)，自回归输出谱面 token 序列。

```
  Audio tokens ──→ AudioEncoder ──→ audio_feat [T_aud/8, 512]
                                       │ Cross-Attention
  Chart tokens ──→ ChartDecoder ───────┘
  (autoregressive,  + BPM/Diff/Level/Genre conditioning
   causal mask)     + time-aligned RoPE positions
```

---

## 模型规格

| 参数 | 值 | 说明 |
|------|-----|------|
| `d_model` | 512 | 隐藏维度 |
| `enc_layers` | 4 | 音频 Encoder 层数 |
| `dec_layers` | 8 | 谱面 Decoder 层数 |
| `heads` | 8 | 注意力头数 |
| `d_ff` | 2048 | FFN 中间维度 |
| `dropout` | 0.1 | Dropout 比率 |
| `audio_downsample` | 8 | 音频序列降采样因子 |
| 总参数量 | ~85M | fp32 ≈ 340MB, bf16 ≈ 170MB |
| 训练显存 | ~15-17GB | batch_size=8, bf16+AMP |
| 推理显存 | ~4-6GB | batch_size=1 |

---

## 模块详解

### 1. 音频编码器 (Audio Encoder)

```
输入: audio_tokens [B, T_aud]           -- EnCodec 2层RVQ token, T_aud ≈ 14001×2 = 28002
  ├─ audio_embed (2051→512)             -- EnCodec token embedding
  ├─ audio_pos_embed (32768→512)        -- 绝对位置编码
  ├─ Conv1d ds=8                        -- 8倍降采样: 28002→3500
  ├─ Dropout(0.1)
  ├─ 4× EncoderBlock                    -- Pre-LN, Self-Attn + FFN
  │    └─ RoPE (标准位置)               -- 双向注意力 (无 causal mask)
  └─ LayerNorm → [B, T_aud/8, 512]
```

- **降采样**: Conv1d(kernel=8, stride=8) + GELU，大幅降低交叉注意力的计算量
- **OnsetFiLM**: 可选注入——对 encoder 输出做特征调制 (`gamma * onset + beta`)，onset 曲线来自音频能量差分

### 2. 条件嵌入 (Condition Embeddings)

四种条件求和后加到每个 chart token embedding 上：

| 条件 | 编码方式 | 输出形状 |
|------|----------|----------|
| BPM | `Linear(1→512)→SiLU→Linear(512→512)` | [B, 512] |
| Difficulty | `Embedding(5→512)` (0=BASIC..4=ReMASTER) | [B, 512] |
| Level | `Linear(1→512)→SiLU→Linear(512→512)` | [B, 512] |
| Genre | `Embedding(16→512)` | [B, 512] |

其中 `diff_embed` 同时用于 MoE 路由器。

### 3. 谱面解码器 (Chart Decoder)

```
输入: chart_tokens [B, T_chart]
  ├─ chart_embed (vocab→512)            -- 主 token embedding
  ├─ chart_type_embed (7→512)           -- 结构类型 embedding (REST/TAP/HOLD/SLIDE/BREAK/TOUCH/CONTROL)
  ├─ chart_pos_embed (9→512)           -- 按键位置 embedding (0-7 + none)
  ├─ + 条件 embedding
  │
  ├─ 8× DecoderBlock                    -- Pre-LN, Causal Self-Attn + Cross-Attn + FFN
  │    ├─ Causal Self-Attn + RoPE       -- 时间对齐位置 (chart positions)
  │    ├─ Cross-Attn (→ audio_feat)     -- 可选的 OnsetFiLM 调制
  │    └─ FFN: Layer 0-5 共享 / Layer 6-7 MoE
  │
  └─ LayerNorm → [B, T_chart, 512]
```

#### DecoderBlock 内部流程

```
x_norm = LayerNorm(x)
Q,K,V = proj(x_norm)
Q,K = RoPE(Q,K, chart_positions)        -- 时间对齐旋转位置编码
attn = SDPA(Q,K,V, causal=True)         -- FlashAttention
x = x + out_proj(attn)

x_norm = LayerNorm(x)
Qc = cross_q(x_norm)
Kc,Vc = cross_k/v(enc_out)              -- 可选 onset_film(enc_out)
attn_c = SDPA(Qc,Kc,Vc)
x = x + cross_out(attn_c)

x_norm = LayerNorm(x)
if is_moe:
    x = x + MoEFFN(x_norm, diff_emb)    -- 难度条件 MoE
else:
    x = x + FFN(x_norm)                 -- 共享 FFN
```

### 4. MoE FFN (混合专家)

仅在 decoder 最后 2 层 (layer 6-7) 使用 MoE：

```
MoEFFN:
  输入: x [B,T,512], diff_emb [B,512]
  router = Linear(512→4)               -- 4 专家
  weights = softmax(router(diff_emb))  -- 仅依赖难度，不依赖 token 内容
  out = Σ weights[i] × Expert_i(x)
```

- 4 个专家，每个专家 = `Linear(512→2048)→GELU→Dropout→Linear(2048→512)→Dropout`
- 路由仅依赖难度嵌入→同一首歌所有 token 共享权重
- 前 6 层共享 FFN 捕获跨难度通用模式

### 5. 输出头 (Output Heads)

| Head | 输出维度 | 用途 |
|------|----------|------|
| `output_head` | chart_vocab (~300+) | 主 token 预测 |
| `presence_head` | 2 | 是否有音符 (vs 控制符) |
| `type_head` | 7 | 音符类型 (REST/TAP/HOLD/SLIDE/BREAK/TOUCH/CONTROL) |
| `position_head` | 8 | 按键位置 0-7 |
| `division_head` | 11 | 拍号分类 |
| `sim_head` | 2 | 是否同时押标记 |
| `duration_head` | 2 | 是否需要 duration 参数 |

训练时 aux loss = 各辅助头的交叉熵加权和。

---

## 核心设计: 时间对齐 RoPE

这是模型最核心的设计：chart token 使用对应音频帧索引作为 RoPE 位置。

```python
def compute_chart_positions(chart_tokens, bpm, downsample=8):
    """为每个 chart token 计算对应的降采样音频帧索引"""
    # beat → 秒 → 音频帧 → 降采样帧
    time_sec = current_beat * 60.0 / bpm
    position = time_sec * 75 / downsample   # 75 = EnCodec 帧率
```

效果: decoder 的自注意力和交叉注意力都在"音频时间轴"上对齐，模型自然学会音符和音乐节奏的对应关系。

---

## 显存优化策略

| 策略 | 效果 |
|------|------|
| bfloat16 训练 | 参数显存减半 |
| AMP (GradScaler) | 自动混合精度 |
| Gradient Checkpointing | ~40% 显存节省 |
| 分块 Logit 计算 | OOM 时自动缩小 chunk |
| 动态 Batch | 按 chart 长度分组，短谱面大 batch |
| Memory Guard | 预留 >94% 时自动缩 chunk |
| expandable_segments | PyTorch CUDA 分配器优化 |

---

## 关键常量

| 常量 | 值 | 说明 |
|------|-----|------|
| `AUDIO_VOCAB_SIZE` | 2051 | EnCodec 2层: 3(special) + 2×1024 |
| `AUDIO_FRAME_RATE` | 75 Hz | 24000/320 |
| `CHART_VOCAB_SIZE` | ~300+ | 动态扩展 (config vocab) |
| `NUM_DIFFICULTIES` | 5 | BASIC/ADVANCED/EXPERT/MASTER/ReMASTER |
| `NUM_TOKEN_TYPES` | 7 | REST/TAP/HOLD/SLIDE/BREAK/TOUCH/CONTROL |
| `NUM_POSITIONS` | 9 | 按钮位置 0-7 + none(8) |
