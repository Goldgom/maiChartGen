# MaiGenerator

基于 EnCodec 音频编码 + Transformer 的舞萌 (maimai) 谱面生成模型。

## 项目结构

```
maiGenerator/
├── model.py                  # 模型定义 (MaiGenerator)
├── train.py                  # 训练脚本 (含数据缓存)
├── inference.py              # 推理/生成脚本
├── tokenizer.py              # 谱面分词器 (256 vocab)
├── mai_parser/               # 谱面数据解析
│   ├── models.py             # Song / Chart / TouchNote
│   ├── parser.py             # maidata.txt 解析器
│   └── dataset.py            # 数据集加载
├── Tokenizer/
│   ├── MaiChartTokenizer.py  # VQ-VAE 可学习分词器
│   └── MaiTrackTokenizer.py  # EnCodec 音频分词器
├── datasets/                 # 1730首歌曲 (maidata.txt + track.mp3)
└── checkpoints/              # 模型检查点
```

## 模型架构

```
                    ┌──────────────────────────────┐
  音频 Token         │  Audio Encoder               │
  (EnCodec, 2051)    │  6× TransformerEncoder       │
  75Hz               │  Self-Attn + FFN             │────── audio_feat
                     │  Conv1d 8x downsample        │      [T/8, 512]
                     └──────────────────────────────┘
                                                           │
  ┌──────────────────────┐                                │ Cross-
  │  BPM / Difficulty     │                                │ Attn
  │  Level / Genre        │──→ Condition Embeddings ──────┤
  └──────────────────────┘                                │
                                                           │
                     ┌──────────────────────────────┐     │
  谱面 Token          │  Chart Decoder               │◄────┘
  (256 vocab)         │  12× TransformerDecoder      │
  逐token自回归        │  ┌─────────────────────────┐│
                      │  │ Layer 0-7: 共享 FFN      ││──→ logits [256]
                      │  │ Layer 8-11: MoE FFN (6专家)││
                      │  │  按难度嵌入路由          ││
                      │  └─────────────────────────┘│
                      │  Causal Self-Attn            │
                      │  + Cross-Attn + OnsetFiLM    │
                      └──────────────────────────────┘

关键设计:
- 谱面 RoPE 使用 BPM 转换的音频帧号，实现时间强对齐
- 混合架构: 前8层共享FFN捕获通用模式，后4层MoE按难度路由
- OnsetFiLM: 在 Cross-Attention 的 K/V 注入节拍强度调制
```

### 参数量

| 组件 | 参数 |
|------|------|
| Audio Embedding (2051→512) | 1.05M |
| Audio Encoder (6层) | 18.9M |
| Chart Embedding (256→512) | 0.13M |
| Condition Embeddings | 0.01M |
| Chart Decoder: 共享FFN (8层) | 25.2M |
| Chart Decoder: MoE FFN (4层×6专家) | 50.4M |
| OnsetFiLM + Output Head | 0.13M |
| **合计** | **~96M** |

## 快速开始

### 1. 环境

```bash
pip install torch torchaudio encodec soundfile tqdm
```

### 2. 数据准备

将 maidata.txt + track.mp3 放入 `datasets/<song_id>/`：

```
datasets/
├── 10/
│   ├── maidata.txt
│   └── track.mp3
├── 100/
│   ├── maidata.txt
│   └── track.mp3
└── ...
```

### 3. 预处理（一次性，~3.5h）

```bash
python train.py --preprocess-only
```

将所有 MP3 用 EnCodec 编码为 token 并缓存到 `datasets/.train_cache/`。

### 4. 训练

```bash
# 小规模测试 (~200首歌)
python train.py --quick --epochs 2

# 完整训练 (服务器 22GB+)
python train.py --epochs 100 --batch_size 6

# 本地 16GB: 先改 enc_layers=4, dec_layers=8, n_experts=2, moe_layers=[6,7]
python train.py --epochs 100 --batch_size 4
```

### 5. 推理

```bash
python inference.py \
    --checkpoint checkpoints/best.pt \
    --audio "infer/人は猫.mp3" \
    --bpm 150 --diff MASTER --level 12.0 \
    --temperature 0.8 --output "人は猫_maidata.txt"
```

## 训练命令

```bash
# 服务器 (22GB+ GPU, ~18-20GB)
python train.py --epochs 100 --batch_size 6

# 本地 16GB: 先改 enc_layers=4, dec_layers=8, n_experts=2, moe_layers=[6,7]
python train.py --epochs 100 --batch_size 4
```

> 100 epoch 预计 60~90 小时，checkpoint 每 5 epoch 保存

### 数据集

| 指标 | 数值 |
|------|------|
| 歌曲总数 | 1,730 |
| 训练样本 | 4,993 |
| 验证样本 | 555 |
| 谱面类型 | SD / DX / FULLTOUCH |
| 难度范围 | BASIC ~ ReMASTER (lv1~15) |

每个样本 = 歌曲 × 难度独立，包含完整元数据头：

```
[BOS] [META_BPM] bpm [META_DIFF] diff [META_LEVEL] lv [META_END] [SEP] ...chart... [EOS]
```

## Token 体系

### 谱面 Token (256)

| 范围 | 类型 | 说明 |
|------|------|------|
| 0-4 | 特殊 | PAD, BOS, EOS, SEP, MASK |
| 5-16 | 拍号 | div_1 ~ div_384 |
| 17 | 休止 | RST |
| 18 | 时长 | DUR (+2字节) |
| 19-26 | TAP | tap_1 ~ tap_8 |
| 27-34 | BREAK | brk_1 ~ brk_8 |
| 35-42 | HOLD | hld_1 ~ hld_8 |
| 43-51 | SLIDE | sld + ctrl |
| 52-54 | 同时押 | SIM_BEG/END |
| 55-91 | Touch | A1-E8, C |
| 220-224 | 元数据 | META_BPM/DIFF/LEVEL/END |

### 音频 Token (2051)

EnCodec 24kHz, 2-layer RVQ, 1024 bins/layer, 75Hz 帧率。

## 设计要点

1. **时间对齐**: 谱面位置编码 = BPM 转换的音频帧号，Cross-Attention 自然聚焦当前时刻
2. **难度条件**: 难度枚举 + 数值 level 嵌入到每个 token
3. **元数据头**: 训练时每段谱面前缀完整歌曲信息，推理时用户提供
4. **全类型支持**: SD/DX/FULLTOUCH 统一 token 体系

## License

MIT
