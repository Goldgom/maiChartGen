# MaiGenerator 分词器设计详解

## 概述

MaiGenerator 使用两套独立的分词器：

| 分词器 | 文件 | 类型 | 词表大小 |
|--------|------|------|----------|
| MaiChartTokenizer | `tokenizer.py` | 规则驱动，双向无损 | ~300+ (动态) |
| MaiTrackTokenizer | `Tokenizer/MaiTrackTokenizer.py` | EnCodec 预训练 | 2051 |

---

## 一、谱面分词器 (MaiChartTokenizer)

### 设计原则

- **规则驱动**: 完全确定性，编码-解码无损往返
- **紧凑**: 每个音符事件 → 1~5 个 token
- **可扩展**: 支持动态 config vocab 学习新谱面模式
- **事件驱动**: hold/slide 声明一次 + DUR，无延续 token

### 词表布局

```
  0-4:   特殊控制符 (PAD, BOS, EOS, SEP, MASK)
  5-15:  拍号 (div_1, div_2, div_4, div_8, div_16, div_32, div_48, div_64, div_128, div_192, div_384)
  16:    休止符 [RST]
  17:    时长标记 [DUR] — 后跟 2 个参数 token
  18-25: TAP 按键 (tap_1 ~ tap_8)
  26-33: BREAK 按键 (brk_1 ~ brk_8)
  34-41: HOLD 按键 (hld_1 ~ hld_8)
  42-49: SLIDE 路径点 (sld_1 ~ sld_8)
  50:    [SLD_BEG] — slide 开始
  51:    [SLD_END] — slide 结束
  52:    [SIM_BEG] — 同时押开始
  53:    [SIM_END] — 同时押结束
  54-95: TOUCH 按键 (A1-A8, B1-B8, C1-C8, D1-D8, E1-E8, C)
  96-119: Duration 参数 (分子/分母离散值)
  120-219: 保留
  220-231: 元数据/辅助 token (兼容)
  256+:   Config Vocab (整拍配置，动态扩展)
```

### Token 类型分类

#### 时间线 Token (is_timeline_token)

这些 token 在解码后推进节拍位置：

```
[RST], [SIM_BEG], [SLD_BEG] + 所有音符 token (TAP/BREAK/HOLD/SLIDE/TOUCH/CONFIG)
```

#### 结构 Token (不推进节拍)

```
[DUR] + 2 params, [SIM_END], [SLD_END], 拍号变更 token, 控制符
```

### 编码示例

```
原始谱面事件                  → Token 序列
─────────────────────────────────────────────
{4}                          → [div_4]
{4}1                         → [tap_1]
{4}1/3                       → [SIM_BEG] [sim_count_2] [tap_1] [tap_3] [SIM_END]
{4}1h[2:1]                   → [hld_1] [DUR] [dur_num_2] [dur_den_1]
{4}3>6[4:1]                  → [SLD_BEG] [2] [sld_3] [sld_6] [SLD_END] [DUR] [dur_num_4] [dur_den_1]
{4}                          → [RST]
E                            → [EOS]
```

### Config Vocab (整拍配置)

为提高 token 效率，常见音符组合被编码为单一 config token (id ≥ 256):

```
单键:  tap_1 ~ tap_8, brk_1 ~ brk_8, hld_p + duration
触控:  A~E 各位置
双押:  (type1, pos1, type2, pos2) 组合
Slide: (sld, start, end, dur_num, dur_den)
```

训练时，`learn_config_vocab_from_charts()` 扫描所有真实谱面，收集出现的模式并注册为 config token。推理时必须加载相同的 config vocab。

### Duration 编码

HOLD/SLIDE 时长使用 3 个 token: `[DUR] [num] [den]`

| 参数 | 可选值 |
|------|--------|
| 分子 (num) | 1, 2, 3, 4, 6, 8, 12, 16 |
| 分母 (den) | 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64 |

时长 = num/den 拍，限制 ≤ 4.0 拍。

---

## 二、音频分词器 (MaiTrackTokenizer)

### 基础模型

使用 Meta EnCodec 24kHz 预训练模型：

| 参数 | 值 |
|------|-----|
| 采样率 | 24000 Hz |
| 帧步长 | 320 samples |
| 帧率 | 75 Hz (13.3ms/token) |
| 每层码本大小 | 1024 |
| 总码本层数 | 8 (仅使用前 2 层) |

### Token 布局

```
Layer 0 codes (0..1023) → token IDs 3..1026
Layer 1 codes (0..1023) → token IDs 1027..2050
Special: PAD=0, BOS=1, EOS=2
Total: 2051
```

### 交错编码

2 层 RVQ 的 token 交错排列:

```
[L0_t0, L1_t0, L0_t1, L1_t1, L0_t2, L1_t2, ...]
```

2 分钟歌曲 ≈ 14001 帧 × 2 层 = 28002 tokens

### 输入预处理

```python
def load_audio(path):
    data, sr = sf.read(path)           # 任意格式
    if stereo → mono (mean)
    resample → 24000 Hz
    return tensor [1, samples]
```

---

## 三、谱面编码头 (encode_chart_with_header)

训练时使用的完整编码函数：

```python
def encode_chart_with_header(chart, bpm, difficulty, level_value, genre):
    """
    [BOS]                    -- 序列开始
    [div_N]                  -- 拍号 (如有变化)
    [音符token]...           -- 谱面主体
    [EOS]                    -- 序列结束
    """
```

注意：BPM/Difficulty/Level/Genre 通过条件嵌入注入模型，不编码到 token 序列中。

---

## 四、词表版本管理

- `TOKENIZER_VERSION = 3` — 词表版本号
- 索引文件命名: `samples_v{TOKENIZER_VERSION}_{split}_{tag}.json`
- 词表变化时需要重建所有索引: `python train.py --rebuild-cache`
- Config vocab 保存在独立的 `config_vocab_v{TOKENIZER_VERSION}_{tag}.json`
