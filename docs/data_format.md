# 数据格式与解析详解

## 概述

MaiGenerator 的数据来源是 maimai 谱面社区格式 `maidata.txt`，配合对应的 `track.mp3` 音频文件。

---

## 一、数据集结构

```
datasets/
├── 10/                        # 歌曲 ID (文件夹名)
│   ├── maidata.txt            # 谱面数据
│   └── track.mp3              # 音频文件
├── 100/
│   ├── maidata.txt
│   └── track.mp3
├── ...
└── .train_cache/              # 训练缓存目录
    ├── audio_10.pt
    ├── samples_v3_train_full.json
    └── ...
```

---

## 二、maidata.txt 格式

### 文件头

```
&title=ウミユリ海底譚
&artist=n-buna feat. 初音ミク
&wholebpm=140
&genre=POPS & ANIME
&version=1.0
&first=0.5
&lv_1=5
&lv_2=7
&lv_3=9+
&lv_4=11.8
&des_4=譜面作者名
&inote_1=
...
E
&inote_2=
...
E
&inote_3=
...
E
&inote_4=
...
E
```

### 关键字段

| 字段 | 说明 | 示例 |
|------|------|------|
| `&title` | 歌曲标题 (含标签) | `ウミユリ海底譚 [SD]` |
| `&artist` | 艺术家 | `n-buna` |
| `&wholebpm` | 歌曲 BPM | `140` |
| `&genre` | 曲风分类 | `POPS & ANIME` |
| `&first` | 起始偏移 (秒) | `0.5` |
| `&lv_N` | 第 N 难度的等级 | `11.8`, `13+` |
| `&des_N` | 第 N 难度的谱面作者 | `はっぴー` |
| `&inote_N` | 第 N 难度的谱面数据 | 见下方 |

### 谱面数据语法

```
{拍号}音符
```

#### 音符类型

| 语法 | 含义 | 示例 |
|------|------|------|
| `{4}1` | TAP 按键1 | 第 1 个按钮 |
| `{4}1b` | BREAK 按键1 | 加分音符 |
| `{4}1h[2:1]` | HOLD 按键1, 持续 2:1 拍 | 长按 |
| `{4}1x` | 烟花 TAP | EX 音符 |
| `{4}1/3` | 同时押 (1+3) | 双键 |
| `{4}3>6[4:1]` | SLIDE 从3到6, 持续 4:1 拍 | 滑动 |
| `{4}C` | TOUCH C区 | 触控面板 |
| `{4}Cf` | TOUCH C区 flick | 滑触 |
| `{4}` | 休止 | 空拍 |
| `E` | 谱面结束 | 终止标记 |

#### 拍号

```
{1}  = 全音符 (4拍)
{2}  = 二分音符 (2拍)
{4}  = 四分音符 (1拍)
{8}  = 八分音符 (0.5拍)
{16} = 十六分音符 (0.25拍)
{32} = 三十二分音符
{48} = 四十八分音符
{64} = 六十四分音符
{128}= 一百二十八分音符
{192}= 一百九十二分音符
{384}= 三百八十四分音符
```

#### Duration 格式

`h[beat:subdiv]` 或 `[beat:subdiv]`:
- `h[1:1]` = 1 拍
- `h[2:1]` = 2 拍
- `h[4:3]` = 4/3 拍
- `h[8:1]` = 8 拍 (超出 4.0 会被截断)

---

## 三、数据结构 (mai_parser)

### Song (歌曲)

```python
@dataclass
class Song:
    song_id: str           # 文件夹名
    title: str             # 原始标题
    title_clean: str       # 清理后的标题
    artist: str
    bpm: float
    genre: str
    cabinet: Cabinet       # SD / DX
    charts: dict[int, Chart]  # key=难度索引 (1-7)
    tags: list[str]        # [SD], [DX], [宴] 等
```

### Chart (谱面)

```python
@dataclass
class Chart:
    difficulty_index: int
    difficulty: Difficulty
    level: str             # "12.4", "13+"
    level_value: float     # 12.4
    notes: list[TouchNote]
    note_count: int
    tap_count / hold_count / slide_count / break_count / touch_count
```

### TouchNote (音符)

```python
@dataclass
class TouchNote:
    beat_div: int          # 拍号 {4}, {8}, ...
    is_rest: bool          # 休止符
    is_end: bool           # E 终止
    is_break: bool         # 'b' BREAK
    is_hold: bool          # 'h[...]' HOLD
    is_slide: bool         # '>' SLIDE
    is_touch: bool         # 触控面板
    is_simultaneous: bool  # '/' 同时押
    positions: list[int]   # 按键位置 1-8
    touch_regions: list[str]
    hold_duration: tuple[int,int] | None
    slide_path: list[int]
```

### Difficulty 枚举

```python
class Difficulty(Enum):
    BASIC = 1       # lv_1 / inote_1
    ADVANCED = 2    # lv_2 / inote_2
    EXPERT = 3      # lv_3 / inote_3
    MASTER = 4      # lv_4 / inote_4
    ReMASTER = 5    # lv_5 / inote_5 (SD) 或 lv_6 (DX)
```

### Cabinet 枚举

```python
class Cabinet(Enum):
    SD = "SD"       # 旧框体
    DX = "DX"       # 新框体 (支持触控)
    UNKNOWN = "UNKNOWN"
```

---

## 四、数据加载 (SongDataset)

```python
from mai_parser import SongDataset

ds = SongDataset("datasets")
ds.load(use_cache=True)   # use_cache=True 使用 pickle 缓存加速

for song in ds:
    for diff_idx, chart in song.charts.items():
        print(f"{song.title} [{diff_idx}] {chart.level} - {chart.note_count} notes")
```

### 缓存机制

首次 `load()` 解析所有 maidata.txt → 生成 `datasets/.song_cache.pkl`，后续加载直接读缓存。

### 统计信息

```python
ds.stats()
# {
#   "total_songs": 1730,
#   "sd_songs": 1200,
#   "dx_songs": 530,
#   "total_charts": 6500,
#   "genres": ["POPS & ANIME", "VOCALOID", ...],
#   "level_distribution": {
#     "BASIC": {"min": 1.0, "max": 7.0, "avg": 4.2},
#     "ADVANCED": {...}, ...
#   }
# }
```

---

## 五、数据流总览

```
datasets/{id}/
├── maidata.txt ──→ mai_parser ──→ Song/Chart/TouchNote
│                                      │
│                                      ├─→ tokenizer.encode() ──→ chart tokens
│                                      │       │
│                                      │       └─→ train.py: 训练目标
│                                      │
│                                      └─→ inference.py: 评估参考
│
└── track.mp3 ──→ MaiTrackTokenizer ──→ audio tokens
                        │
                        ├─→ 预缓存: audio_{id}.pt
                        └─→ 训练/推理输入
```
