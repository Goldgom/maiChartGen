# MaiGenerator 推理流程文档

## 一、整体架构

```
MP3音频 ──→ MaiTrackTokenizer(EnCodec 2层RVQ) ──→ 28002 tokens
                                                      │
  BPM=140, DIFF=MASTER, LV=13.0 ──→ Condition Embeddings ─┤
                                                      │
      ┌───────────────────────────────────────────────┘
      ▼
  generate_chart()  自回归循环
      │
      ▼
  token序列 [BOS, div_4, tap_3, ... , EOS]
      │
      ▼
  tokens_to_maitext()  ──→  maidata.txt
```

## 二、输入

| 参数 | 类型 | 说明 |
|------|------|------|
| `audio_tokens` | `[1, T]` int | EnCodec 2层RVQ交错token |
| `bpm` | float | 歌曲BPM |
| `difficulty` | int | 0=BASIC, 1=ADVANCED, 2=EXPERT, 3=MASTER, 4=ReMASTER |
| `level_value` | float | 数值等级 (如 13.0) |
| `genre` | int | 曲风索引 |
| `max_tokens` | int | 最大生成token数 (默认4096) |
| `temperature` | float | 采样温度 (默认0.8) |
| `top_k` | int | Top-K过滤 (默认50) |
| `top_p` | float | Nucleus过滤 (默认0.95) |
| `eos_suppress` | float | EOS抑制强度 (默认1.5) |

## 三、流程详解

### 阶段 1：音频编码（一次，不复计算）

```
28002 raw tokens (2层RVQ交错)
  │
  ├─→ audio_embed(2051→512)           [1, 28002, 512]
  ├─→ + audio_pos_embed               [1, 28002, 512]
  ├─→ Conv1d 8x 降采样                [1, 3500, 512]
  ├─→ Dropout(0.1)
  ├─→ 6层 EncoderBlock (Self-Attn + FFN)
  └─→ LayerNorm → aud_feat            [1, 3500, 512]
```

### 阶段 2：条件编码

```
BPM(140)  ──→ bpm_proj(1→512→512)     ──→ [1, 512]
DIFF(3)   ──→ diff_embed(5→512)       ──→ [1, 512]  (也用于MoE路由)
LEVEL(13) ──→ level_proj(1→512→512)   ──→ [1, 512]
GENRE(0)  ──→ genre_embed(16→512)     ──→ [1, 512]
                 ↓ 求和
              cond = [1, 512]   ← 加到每个 chart token embedding
```

### 阶段 3：自回归生成循环

```
初始化:
  tokens = [BOS]
  current_beat = 1.0    (BOS推1拍 @ div_4)
  div_value = 4
  pos_cache = [0.0]

循环 (max 4096 次):
  ┌─────────────────────────────────────────────┐
  │ 1. Embed tokens → emb [1, T, 512]           │
  │    emb += cond (加到每个位置)                 │
  │                                             │
  │ 2. 12层 DecoderBlock                         │
  │    Layer 0-7: 共享FFN                        │
  │    Layer 8-11: MoE FFN ×6专家 (diff_emb路由) │
  │    每层: Causal Self-Attn + Cross-Attn(aud)  │
  │                                             │
  │ 3. output_head → logits [256]               │
  │                                             │
  │ 4. 约束修改 logits:                          │
  │    ├─ chart_sec < audio_sec*0.7 → EOS=-inf  │
  │    ├─ chart_sec < audio_sec   → EOS-=30     │
  │    ├─ chart_sec > audio_sec   → EOS+=100    │
  │    ├─ 屏蔽: PAD,BOS,SEP,MASK,RST,META,SLD_MID│
  │    └─ SIM追踪: 最多2同时押                    │
  │                                             │
  │ 5. sample_token(logits) → next_tok           │
  │    (temperature=0.8, top_k=50, top_p=0.95)  │
  │                                             │
  │ 6. 记录位置 (先记录再推进，对齐训练)           │
  │    pos_cache.append(pos)                     │
  │                                             │
  │ 7. 推进 beat:                               │
  │    DUR_TOKEN → skip_beat=2 (跳3个token)      │
  │    DIV token → 更新 div_value + 推beat       │
  │    音符token → 推 4.0/div_value 拍            │
  └─────────────────────────────────────────────┘
```

### 阶段 4：Token 解码 → maidata.txt

```
tokens → MaiChartTokenizer.decode() → Chart对象
       → notes_to_maitext()          → maidata文本
       → 包装 &title, &wholebpm 等   → 输出文件
```

## 四、关键设计决策

### 4.1 Beat 推进（对齐训练）

训练代码 `compute_chart_positions` 的行为：
- 每个 token **除 DUR_TOKEN(18)** 外都推进 beat
- DIV token: 先更新 div_value，再用新值推进
- BOS: 推进 4.0/4.0 = 1.0 拍
- DUR + 2 个参数 token: DUR 不推，参数推（训练 bug，推理已修正为都不推）

推理已精确对齐（先记录位置 → 再推进 beat）。

### 4.2 EOS 控制（时间驱动）

```
chart_sec = current_beat × 60 / BPM

chart_sec < audio_sec × 0.7  →  EOS 绝对禁止 (-inf)
chart_sec < audio_sec         →  EOS 轻度抑制 (-30)
chart_sec ≥ audio_sec         →  EOS 强制 (+100)
```

`audio_sec = raw_tokens / 2 / 75`（/2 因为 2 层 RVQ 交错）

### 4.3 MoE 路由

仅 decoder 后半层（layer 8-11）使用 MoE：
- 路由器输入: `diff_embed(difficulty)` [B, 512]
- 输出: 6 个专家的 softmax 权重
- 同一首歌所有 token 共享相同权重（只依赖难度，不依赖 token 内容）
- 前 8 层共享 FFN（捕获跨难度的通用模式）

### 4.4 Token 屏蔽

推理时屏蔽以下 token（模型不应生成）：
- `PAD(0), BOS(1), SEP(3), MASK(4)` — 特殊控制符
- `RST(17)` — 休止符（由 beat 增加自然产生空隙）
- `220-224` — 元数据 token（BPM/DIFF/LEVEL/GENRE/END，已改为条件注入）
- `SLD_MID(229)` — slide 中间点（由 unfold_slides 自动处理）

### 4.5 同时押限制

所有难度最多 2 同时押（`max_sim=2`）：
- SIM_BEG 后：屏蔽 count > 2 的 logits
- 位置数达到 2 后：强制 SIM_END

## 五、常见问题

| 问题 | 原因 | 状态 |
|------|------|------|
| 谱面太短 | meta token 吃掉 token 预算 | ✅ 已修（去 header + 屏蔽） |
| OOM 推理 | 缺降采样，28002² 自注意力 | ✅ 已修（加 Conv1d） |
| 时长不匹配 | audio_sec 没除 2 (RVQ) | ✅ 已修 |
| Beat 不对齐 | 先推后记 vs 先记后推 | ✅ 已修 |
| 大量 hold | 模型欠拟合 epoch 10 | ⏳ 需更多训练 |
| 无理配置 | MultiTouch/Overlap | ⏳ 对抗训练中 |
