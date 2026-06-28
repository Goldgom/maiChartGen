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

```
DecodeState (constrained_decode.py)
├── ChartGrammarState (grammar.py)     -- 硬语法约束
│   ├── GrammarMode.NORMAL             -- 正常模式
│   ├── GrammarMode.SIM_COUNT          -- 等待同时押计数
│   ├── GrammarMode.SIM_BODY           -- 同时押体内
│   ├── GrammarMode.NEED_DUR           -- 等待 DUR token
│   ├── GrammarMode.DUR_NUM            -- 等待时长分子
│   ├── GrammarMode.DUR_DEN            -- 等待时长分母
│   └── GrammarMode.SLIDE_BODY         -- Slide 路径体内
│
└── 节拍/时长约束
    ├── current_beat                   -- 当前节拍位置
    ├── total_beats                    -- 歌曲总拍数
    ├── div_value                      -- 当前拍号
    ├── pending_duration_start_beat    -- 待定 HOLD/SLIDE 起始 beat
    └── min_division                   -- 最细拍号限制
```

### 语法模式状态机

```
                    ┌──────────┐
        ┌──────────→│  NORMAL  │←──────────┐
        │           └────┬─────┘           │
        │   SIM_BEG      │     HLD/SLD     │
        │           ┌────▼─────┐           │
        │           │ SIM_COUNT│           │
        │           └────┬─────┘           │
        │   count=2      │                 │
        │           ┌────▼─────┐           │
        │           │ SIM_BODY │           │
        │           └────┬─────┘           │
        │   SIM_END      │                 │
        │   (no hold)    │  (has hold)     │
        │           ┌────▼─────┐           │
        │           │ NEED_DUR │←──────────┤
        │           └────┬─────┘           │
        │           ┌────▼─────┐           │
        │           │ DUR_NUM  │           │
        │           └────┬─────┘           │
        │           ┌────▼─────┐           │
        └───────────│ DUR_DEN  │───────────┘
                    └──────────┘

SLIDE 路径:
  NORMAL →(SLD_BEG)→ SLIDE_BODY →(SLD_END)→ NEED_DUR → ... → NORMAL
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

```python
def sample_token(logits, temperature=0.8, top_k=50, top_p=0.95):
    logits = logits / temperature
    logits[logits < top_k_min] = -inf     # Top-K
    cumsum(softmax) > top_p → -inf        # Top-P (nucleus)
    return multinomial(softmax(logits))
```

---

## 三、终止条件

模型**永不生成 EOS** (logits[EOS] = -inf)，由引擎决定何时结束：

```python
if decode_state.current_beat >= total_beats:
    tokens.append(EOS)  # 引擎插入
    break
```

`total_beats = audio_duration_sec × bpm / 60`

起始偏移 `start_offset_beats = 2.0 × max(bpm, 30) / 60` (2 秒空白)

---

## 四、后处理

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

## 五、命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--checkpoint` | (必须) | 模型权重路径 |
| `--audio` | - | 音频文件路径 |
| `--song-id` | - | 按 ID 查找 datasets/{id}/track.mp3 |
| `--bpm` | auto | BPM (song-id 模式自动检测) |
| `--diff` | MASTER | BASIC/ADVANCED/EXPERT/MASTER/REMASTER |
| `--level` | 12.0 | 目标等级值 |
| `--genre` | 0 | 曲风索引 |
| `--max-tokens` | 4096 | 最大生成 token 数 |
| `--temperature` | 0.8 | 采样温度 |
| `--top-k` | 50 | Top-K 过滤 |
| `--top-p` | 0.95 | Nucleus 过滤 |
| `--min-division` | 4 | 最细拍号 (屏蔽 div_1/div_2) |
| `--max-duration-beats` | 4.0 | 最大 HOLD/SLIDE 时长 |
| `--max-sim` | 2 | 最大同时押数 |
| `--sim-penalty` | 1.0 | SIM_BEG logit 惩罚 |
| `--output` | - | 输出 maidata.txt 路径 |

---

## 六、输出格式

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
