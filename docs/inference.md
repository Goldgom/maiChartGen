# MaiGenerator 推理流程详解

## 概述

推理采用自回归逐 token 生成，结合约束解码确保输出合法。模型不生成 EOS，由引擎根据歌曲时长自动终止。

```bash
# 按 song-id 推理 (自动检测 BPM)
python inference.py --checkpoint checkpoints/best.pt --song-id 10

# 直接指定音频 + 参数
python inference.py --checkpoint checkpoints/best.pt --audio track.mp3 \
    --bpm 173 --diff MASTER --level 12.4

# 输出到文件
python inference.py --checkpoint checkpoints/best.pt --song-id 10 --output result.txt
```

---

## 一、整体流程

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. 加载模型 + Config Vocab                                      │
│    checkpoint → MaiGenerator → warm-start (shape matching)      │
├─────────────────────────────────────────────────────────────────┤
│ 2. 音频编码 (一次，缓存)                                         │
│    track.mp3 → EnCodec 2层 → 28002 tokens                       │
│    → audio_embed + pos_embed                                    │
│    → Conv1d 8x downsample                                       │
│    → 4层 EncoderBlock → audio_feat [1, 3500, 512]              │
├─────────────────────────────────────────────────────────────────┤
│ 3. 条件编码                                                     │
│    BPM,Diff,Level,Genre → cond [1, 512]                        │
├─────────────────────────────────────────────────────────────────┤
│ 4. 自回归生成循环                                               │
│    tokens = [BOS]                                               │
│    for step in range(max_tokens):                              │
│      a. Embed tokens + cond                                     │
│      b. 8层 DecoderBlock (Causal Self-Attn + Cross-Attn)       │
│      c. output_head → logits                                    │
│      d. 约束修改 logits (grammar + 时长 + 节拍)                  │
│      e. sample_token (temp + top-k + top-p)                    │
│      f. 推进节拍位置, 更新 DecodeState                          │
│      g. chart_beat ≥ total_beats → 插入 EOS, 结束              │
├─────────────────────────────────────────────────────────────────┤
│ 5. 后处理                                                       │
│    sanitize_sim_tokens → clamp_duration_tokens                  │
├─────────────────────────────────────────────────────────────────┤
│ 6. 解码输出                                                     │
│    tokens → MaiChartTokenizer.decode() → Chart                 │
│    → tokens_to_maitext() → maidata.txt                         │
└─────────────────────────────────────────────────────────────────┘
```

---

## 二、约束解码系统

约束解码是推理质量的核心保障——在每一步生成前，根据当前状态过滤非法 token。

### 架构

```mermaid
flowchart TD
    DS["DecodeState (constrained_decode.py)"]
    
    subgraph Grammar["ChartGrammarState (grammar.py)"]
        N["NORMAL"]
        SC["SIM_COUNT"]
        SB["SIM_BODY"]
        ND["NEED_DUR"]
        DN["DUR_NUM"]
        DD["DUR_DEN"]
        SLB["SLIDE_BODY"]
    end
    
    subgraph Beat["节拍/时长约束"]
        CB2["current_beat"]
        TB["total_beats"]
        DV["div_value"]
        PD["pending_duration_start_beat"]
        MD["min_division"]
    end
    
    DS --> Grammar
    DS --> Beat
```

### 语法模式状态机

```mermaid
stateDiagram-v2
    [*] --> NORMAL
    
    NORMAL --> SIM_COUNT: SIM_BEG
    NORMAL --> SLIDE_BODY: SLD_BEG
    NORMAL --> NEED_DUR: HLD token
    
    SIM_COUNT --> SIM_BODY: count=2
    SIM_BODY --> NORMAL: SIM_END (no hold)
    SIM_BODY --> NEED_DUR: SIM_END (has hold)
    
    NEED_DUR --> DUR_NUM: DUR token
    DUR_NUM --> DUR_DEN
    DUR_DEN --> NORMAL
    
    SLIDE_BODY --> NEED_DUR: SLD_END
```

### 节拍推进规则

| Token 类型 | 推进节拍? | 说明 |
|------------|-----------|------|
| 音符 token (TAP/BRK/HLD/SLD/TCH/CONFIG) | ✅ | 推进 4.0/div_value 拍 |
| RST | ✅ | 推进 4.0/div_value 拍 |
| SLD_BEG, SIM_BEG | ✅ | 推进 (组事件占一个时间槽) |
| DUR + params | ❌ | 结构 token，skip_beat=2 |
| DIV 变更 | ✅ | 更新 div_value 后推进 |
| SIM/SLD 体内 token | ❌ | 不推进 |
| BOS | ✅ | 推进 (起始偏移 2 秒) |

### 允许 Token 过滤

```python
def allowed_tokens(state):
    # 1. 语法模式过滤
    allowed = grammar.allowed_tokens()  # 根据 GrammarMode

    # 2. Duration 范围过滤
    if mode == DUR_NUM:  # num/den ≤ remaining_beats
        allowed &= {n: n/max_den ≤ remaining_beats}
    if mode == DUR_DEN:
        allowed &= {d: pending_num/d ≤ remaining_beats}

    # 3. 逐 token 安全检查
    for tok in allowed:
        if is_candidate_safe(tok):  # 检查节拍余量等
            filtered.add(tok)
    return filtered
```

### 采样策略

采样支持多种引导机制，在约束 decode 的 allowed token 集合内进一步调控：

```python
# 1. 基础采样
logits = logits / temperature
logits = top_k_filter(logits, top_k)
logits = top_p_filter(logits, top_p)

# 2. 重复惩罚
if rep_penalty > 1.0:
    for tok in recent_tokens:
        logits[tok] /= rep_penalty

# 3. 空拍连续惩罚
if last N tokens are all RST:
    logits[RST] -= rest_streak_penalty

# 4. 密度引导
deficit = expected_notes - generated_notes
if deficit > 0:
    logits[note_ids] += density_bias * deficit
    logits[RST] -= density_bias * deficit

# 5. 类型偏置
logits += type_bias_vector  # tap/hold/slide/break/touch/rest/sim

# 6. BREAK 比例控制
if break_ratio > max_break_ratio:
    logits[break_ids] -= break_penalty * (1 + 8×excess)

# 7. Config 密度偏置
logits[multi_note_configs] += config_density_bias × extra_notes

return multinomial(softmax(logits))
```

---

## 三、KV-Cache 增量推理

推理使用 KV-Cache 避免重复计算：

```mermaid
sequenceDiagram
    participant Enc as Audio Encoder
    participant Dec as Chart Decoder
    participant Cache as KV-Cache
    
    Note over Enc: 一次编码
    Enc->>Dec: audio_feat (cross-attn K,V 预计算)
    
    Note over Dec: Prefill
    Dec->>Cache: BOS → 缓存 K,V(pos=0)
    
    loop 自回归生成
        Dec->>Dec: 仅处理 1 个新 token
        Dec->>Cache: 追加 K,V
        Cache->>Dec: 完整 K,V 序列
        Dec->>Dec: output_head → logits
        Note over Dec: 约束 + 引导 + 采样
    end
```

复杂度: O(n²) → O(n)，显存需求固定，不随生成长度增长。

---

## 四、终止条件

模型**永不生成 EOS** (logits[EOS] = -inf)，由引擎决定何时结束：

```python
if decode_state.current_beat >= total_beats:
    tokens.append(EOS)  # 引擎插入
    break
```

`total_beats = audio_duration_sec × bpm / 60`

起始偏移 `start_offset_beats = 2.0 × max(bpm, 30) / 60` (2 秒空白)

---

## 五、后处理

### sanitize_sim_tokens

修复/移除非法的 SIM 组:
- 移除超过 max_sim 限制的组
- 移除格式不完整的组
- 将多键组降级为合法配置

### clamp_duration_tokens

重新扫描所有 DUR token:
- 对超出 remaining_beats 的时长进行 `snap_duration`
- 使用最近的有效 (num, den) 组合

### 统计报告

```python
duration_report() → {durations, max_beats, overrun}
simultaneous_report() → {groups, max_count, over_limit, first_bad}
```

---

## 六、命令行参数

### 基础参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--checkpoint` | (必须) | 模型权重路径 |
| `--audio` | - | 音频文件路径 |
| `--song-id` | - | 按 ID 查找 datasets/{id}/track.mp3 |
| `--bpm` | auto | BPM (song-id 模式自动检测) |
| `--diff` | MASTER | BASIC/ADVANCED/EXPERT/MASTER/ReMASTER |
| `--level` | 12.0 | 目标等级值 |
| `--genre` | 0 | 曲风索引 |
| `--output` | - | 输出 maidata.txt 路径 |

### 采样控制

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--temperature` | 0.8 | 采样温度 |
| `--top-k` | 50 | Top-K 过滤 |
| `--top-p` | 0.95 | Nucleus 过滤 |
| `--rep-penalty` | 1.0 | 重复惩罚 |
| `--rest-streak-penalty` | 0.0 | 连续空拍惩罚 |
| `--rest-streak-threshold` | 4 | 空拍惩罚触发阈值 |
| `--sim-penalty` | 1.0 | SIM_BEG 惩罚 |

### 采样引导

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--density-bias` | 0.0 | 密度引导强度 |
| `--target-notes` | auto | 目标 note 数 |
| `--config-density-bias` | 0.0 | 多 note config 偏好 |
| `--tap-bias` / `--hold-bias` / `--slide-bias` | 0.0 | 各类型偏置 |
| `--break-bias` / `--touch-bias` / `--rest-bias` | 0.0 | 各类型偏置 |
| `--break-penalty` | 1.5 | BREAK 比例惩罚 |
| `--max-break-ratio` | 0.08 | BREAK 比例上限 |

### 约束参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--max-tokens` | 4096 | 最大 token 数 |
| `--min-division` | 4 | 最细拍号 |
| `--max-duration-beats` | 4.0 | 最大 HOLD/SLIDE 时长 |
| `--max-sim` | 2 | 最大同时押数 |

### 性能参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--device` | cuda | 推理设备 |
| `--precision` | float32 | float16/bfloat16 精度 |
| `--compile` | False | torch.compile 加速 |

---

## 七、输出格式

生成的 `maidata.txt` 格式：

```
&title=Generated Chart
&wholebpm=173
&artist=MaiGenerator
&lv_4=12.4
&inote_4=
{4}1
{4}3h[2:1]
{4}1/5
...
E
```

可直接导入 maimai 模拟器或谱面编辑器使用。
