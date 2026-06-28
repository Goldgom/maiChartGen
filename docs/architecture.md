# MaiGenerator 模型架构详解

## 概述

MaiGenerator 是一个基于 Encoder-Decoder Transformer 的舞萌 (maimai) 谱面自动生成模型。输入音频 + 条件参数 (BPM/难度/等级/曲风)，自回归输出谱面 token 序列。

```mermaid
flowchart LR
    A["🎵 Audio tokens<br/>EnCodec 2-layer RVQ"] --> ENC["Audio Encoder<br/>4× Self-Attn + FFN<br/>Conv1d 8× downsample"]
    ENC --> FEAT["audio_feat<br/>[T/8, 512]"]
    
    subgraph Cond["Conditions"]
        BPMc["BPM"] & DIFFc["Difficulty"] & LVLc["Level"] & GENREc["Genre"]
    end
    
    FEAT -->|"Cross-Attn K,V"| DEC["Chart Decoder<br/>8× (Causal Self-Attn + Cross-Attn + FFN)<br/>Layer 0-5: Shared | Layer 6-7: MoE×4"]
    Cond -->|"embed sum"| DEC
    DEC --> LOGITS["token logits"]
    
    LOGITS --> CONST["Constraint Decode<br/>grammar + beat + duration"]
    CONST --> GUIDE["Sampling Guidance<br/>density / type-bias / break-penalty"]
    GUIDE --> SAMP["sample_token<br/>T + top-K + top-P"]
    SAMP -->|"next token"| DEC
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
| 总参数量 | 由训练脚本报告 | 取决于 enc/dec 层数 + vocab 大小 |
| 训练显存 | ~15-17GB | batch_size=8, bf16+AMP+grad_ckpt |
| 推理显存 | ~4-6GB | batch_size=1 |

---

## 模块详解

### 1. 音频编码器 (Audio Encoder)

```mermaid
flowchart TD
    IN["audio_tokens [B, T_aud]"] --> EMB["audio_embed (2051→512)"]
    EMB --> POS["+ audio_pos_embed (32768→512)"]
    POS --> CONV["Conv1d 8× downsample + GELU"]
    CONV --> DO["Dropout(0.1)"]
    DO --> EB1["4× EncoderBlock"]
    EB1 --> LN["LayerNorm"]
    LN --> OUT["audio_feat [B, T_aud/8, 512]"]
    
    subgraph EB["EncoderBlock (×4)"]
        direction LR
        A1["Pre-LN"] --> A2["Self-Attn + RoPE<br/>(bidirectional)"]
        A2 --> A3["+ Residual"]
        A3 --> A4["Pre-LN → FFN<br/>Linear→GELU→Linear"]
        A4 --> A5["+ Residual"]
    end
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

```mermaid
flowchart TD
    IN2["chart_tokens [B, T_chart]"] --> E1["chart_embed (vocab→512)"]
    E1 --> E2["+ chart_type_embed (7→512)"]
    E2 --> E3["+ chart_pos_embed (9→512)"]
    E3 --> E4["+ condition sum"]
    E4 --> DB["8× DecoderBlock"]
    DB --> LN2["LayerNorm"]
    LN2 --> OUT2["[B, T_chart, 512]"]
    
    subgraph DB2["DecoderBlock (×8)"]
        direction LR
        B1["Pre-LN"] --> B2["Causal Self-Attn + RoPE<br/>(audio-frame positions)"]
        B2 --> B3["+ Residual"]
        B3 --> B4["Pre-LN → Cross-Attn<br/>(→ audio_feat)"]
        B4 --> B5["+ Residual"]
        B5 --> B6["Pre-LN → FFN<br/>Layer 0-5: Shared<br/>Layer 6-7: MoE×4"]
        B6 --> B7["+ Residual"]
    end
```

#### DecoderBlock 内部流程

```mermaid
flowchart TD
    X["x [B,T,512]"] --> N1["LayerNorm"]
    N1 --> QKV["Q,K,V = proj(x_norm)"]
    QKV --> ROPE["Q,K = RoPE(Q,K, chart_positions)"]
    ROPE --> SDPA1["SDPA(Q,K,V, causal=True)"]
    SDPA1 --> ADD1["x + out_proj(attn)"]
    
    ADD1 --> N2["LayerNorm"]
    N2 --> QC["Qc = cross_q(x_norm)"]
    QC --> KCVC["Kc,Vc = cross_k/v(enc_out)"]
    KCVC --> SDPA2["SDPA(Qc,Kc,Vc)"]
    SDPA2 --> ADD2["x + cross_out(attn_c)"]
    
    ADD2 --> N3["LayerNorm"]
    N3 --> MOE{"is_moe?"}
    MOE -->|"Yes (L6-7)"| ME["MoEFFN(x_norm, diff_emb)<br/>4 experts × difficulty routing"]
    MOE -->|"No (L0-5)"| FF["FFN(x_norm)<br/>Linear→GELU→Linear"]
    ME --> ADD3["x + ffn_out"]
    FF --> ADD3
```

### 4. MoE FFN (混合专家)

仅在 decoder 最后 2 层 (layer 6-7) 使用 MoE：

```mermaid
flowchart LR
    subgraph MoE["MoEFFN"]
        X2["x [B,T,512]"] --> R["router: Linear(512→4)"]
        D["diff_emb [B,512]"] --> R
        R --> W["weights = softmax(router(diff_emb))"]
        W --> SUM["out = Σ weights[i] × Expert_i(x)"]
        E1["Expert 0"] & E2["Expert 1"] & E3["Expert 2"] & E4["Expert 3"] --> SUM
        X2 --> E1 & E2 & E3 & E4
    end
    
    subgraph Expert["Each Expert"]
        L1["Linear(512→2048)"] --> G["GELU"] --> D1["Dropout"] --> L2["Linear(2048→512)"] --> D2["Dropout"]
    end
```

- 4 个专家，路由仅依赖难度嵌入 → 同一首歌所有 token 共享权重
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

## KV-Cache 推理加速

推理时使用 KV-Cache 将自回归复杂度从 O(n²) 降至 O(n)：

```mermaid
flowchart TD
    subgraph Prefill["预填充 (Prefill)"]
        BOS["BOS token → Decoder"]
        BOS --> CKV["缓存 K,V (position=0)"]
        BOS --> XKV["预计算 Cross-Attn K,V<br/>(encoder 输出固定)"]
    end
    
    subgraph Loop["自回归循环 (每步 O(1))"]
        LOGIT["取 last position logits"]
        LOGIT --> CONST2["约束 + 引导 + 采样"]
        CONST2 --> NEW["新 token"]
        NEW --> EMB2["embed + cond"]
        EMB2 --> DEC2["Decoder: Q(1 token) × K,V(cached)"]
        DEC2 --> APPEND["追加新 K,V 到缓存"]
        APPEND --> LOGIT
    end
    
    Prefill --> Loop
```

- **Self-Attn**: 每步只计算 1 个新 token 的 Q/K/V，K/V 追加到预分配缓存
- **Cross-Attn**: encoder 输出固定，K/V 仅计算一次
- **内存**: 预分配 `[1, heads, max_tokens, head_dim]` 的 K/V 缓存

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
