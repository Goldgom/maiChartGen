# MaiGenerator 分词器设计详解

## 概述

MaiGenerator 使用两套独立的分词器：

| 分词器 | 文件 | 类型 | 词表大小 |
|--------|------|------|----------|
| MaiChartTokenizer | `tokenizer.py` | 规则基础 + 配置学习，双向无损 | ~300+ (动态) |
| MaiTrackTokenizer | `Tokenizer/MaiTrackTokenizer.py` | EnCodec 预训练 | 2051 |

---

## 一、谱面分词器 (MaiChartTokenizer)

### 设计原则

- **两层词表**: 基础 token (0-255) 规则固定 + Config token (256+) 组合枚举 + 数据学习
- **无损往返**: 编码-解码完全可逆，`decode(encode(chart)) == chart`
- **紧凑**: 单个 Config token 可编码完整时间槽的所有音符
- **事件驱动**: hold/slide 可用传统 DUR 序列，也可用 Config token 单 token 表示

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
  54-93: TOUCH 按键 (A1-A8, B1-B8, C1-C8, D1-D8, E1-E8)
  94:    TOUCH 中央 [C]
  95:    [SIM_COUNT_2] — 同时押计数
  96-103: Duration 分子 (1,2,3,4,6,8,12,16)
  104-115: Duration 分母 (1,2,3,4,6,8,12,16,24,32,48,64)
  116-219: 保留
  220-231: 元数据/辅助 token (META_*, SLD_MID, HLD_ON, SLD_ON)
  232-255: 保留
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

Config token (id ≥ 256) 将整个时间槽的所有音符编码为单一 token。词表分两阶段构建：

**阶段 1 — 组合枚举** (`_build_config_vocab`, 模块导入时)

遍历所有可能的音符组合，预先注册：

| 模式 | 枚举范围 | 示例 |
|------|----------|------|
| 单键 TAP | 8 个位置 | `cfg_tap_4` |
| 单键 BREAK | 8 个位置 | `cfg_brk_1` |
| 单键 HOLD | 8 位置 × 所有合法 duration | `cfg_hld_3_4_16` |
| 单键 Touch | 41 个触控区域 | `cfg_tch_E5` |
| 双押 (pair) | C(8,2) × 3² 类型组合 (+ duration) | `cfg_pair_hld_1_hld_5_4_16` |
| Slide 2 点 | 8×7 始终点 × 所有 duration | `cfg_sld_1_5_2_1` |
| Slide 3 点 | 8×7×6 路径 × 所有 duration | `cfg_sld_2_4_6_4_1` |

**阶段 2 — 数据学习** (`learn_config_vocab_from_charts`, 训练时)

扫描训练集中所有谱面，注册阶段 1 未覆盖的模式（如 3+ 键同时押 `multi`、多点触控 `touch_multi` 等）。

```python
def learn_config_vocab_from_charts(charts):
    for chart in charts:
        for note in chart.notes:
            learn_config_from_note(note)  # 注册未见过的 note 组合
```

训练时 config vocab 存入 `config_vocab_v{TOKENIZER_VERSION}_{tag}.json`，推理时从 checkpoint 自动加载。

**编码逻辑**: 谱面编码时，优先尝试将整个时间槽匹配为一个 Config token；无法匹配时回退到传统逐 token 编码 (SIM_BEG + notes + SIM_END + DUR 等)。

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
