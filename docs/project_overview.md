# MaiGenerator 项目总览

## 项目定位

MaiGenerator 是基于 Transformer 的舞萌 (maimai) 谱面自动生成系统。给定音频 + 条件参数 (BPM/难度/等级)，自回归生成可玩的谱面 token 序列。

## 项目结构

```
maiGenerator/
├── model.py                  # 模型定义 (MaiGenerator: Encoder-Decoder Transformer)
├── train.py                  # 训练脚本 (含数据缓存、动态batch、OOM恢复)
├── inference.py              # 推理/生成脚本 (含约束解码)
├── tokenizer.py              # 谱面分词器 (规则驱动, ~300+ vocab, 双向无损)
├── targets.py                # 辅助训练目标 (presence/type/position/division/sim/duration)
├── grammar.py                # 谱面语法状态机 (ChartGrammarState, GrammarMode)
├── constrained_decode.py     # 约束解码 (DecodeState, 节拍/时长/sim验证)
├── demo.py                   # 解析器演示脚本
├── mai_parser/               # 谱面数据解析
│   ├── __init__.py           # 导出接口
│   ├── models.py             # Song / Chart / TouchNote / Difficulty / Cabinet
│   ├── parser.py             # maidata.txt 文本解析器
│   └── dataset.py            # SongDataset / ChartDataset
├── Tokenizer/
│   ├── MaiChartTokenizer.py  # VQ-VAE 可学习分词器 (实验性)
│   └── MaiTrackTokenizer.py  # EnCodec 音频分词器 (24kHz, 2层RVQ)
├── datasets/                 # 1730+ 首歌曲 (maidata.txt + track.mp3)
├── checkpoints/              # 模型检查点目录
├── docs/                     # 文档
│   ├── architecture.md       # 模型架构详解
│   ├── tokenizer.md          # 分词器设计
│   ├── training.md           # 训练流程
│   ├── inference.md          # 推理流程
│   ├── data_format.md        # 数据格式
│   ├── v3_design.md          # V3 设计文档
│   ├── inference_design.md   # 推理设计文档
│   └── hand_constraint_design.md # 双手约束设计
├── infer/                    # 推理相关
├── scripts/                  # 工具脚本
├── test/                     # 测试
├── third_party/              # 第三方依赖
└── utils/                    # 工具函数
```

## 快速开始

### 环境要求

- Python 3.10+
- CUDA 12.x (推荐 24GB+ 显存)
- PyTorch 2.x
- EnCodec (Meta 音频编解码)

### 安装

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install encodec soundfile tqdm numpy
```

### 训练

```bash
# 1. 音频预处理 (仅需一次)
python train.py --preprocess-only

# 2. 训练
python train.py                          # 默认参数
python train.py --epochs 50 --lr 1e-4   # 自定义
python train.py --quick                  # 快速测试 (200首)

# 3. 恢复训练
python train.py --resume checkpoints/best.pt
```

### 推理

```bash
# 按歌曲 ID
python inference.py --checkpoint checkpoints/best.pt --song-id 10

# 指定难度
python inference.py --checkpoint checkpoints/best.pt --song-id 10 --diff MASTER --level 12.4

# 输出到文件
python inference.py --checkpoint checkpoints/best.pt --song-id 10 --output result.txt

# 自定义采样
python inference.py --checkpoint checkpoints/best.pt --song-id 10 \
    --temperature 1.0 --top-k 100 --max-sim 2
```

## 核心设计理念

### 1. 时间对齐 RoPE
Chart token 的 RoPE 位置使用对应音频帧索引，确保解码器在"音频时间轴"上工作，自然对齐音乐节奏。

### 2. 事件驱动 Tokenization
HOLD/SLIDE 声明一次 + duration，无延续 token。这大幅减少了序列长度和 attention 复杂度。

### 3. 约束解码
推理时通过语法状态机 + 节拍/时长约束，确保输出 token 序列始终可解析为合法谱面。

### 4. 混合专家 (MoE)
Decoder 后半层使用难度条件 MoE，让同一模型能生成 BASIC 到 ReMASTER 不同风格的谱面。

### 5. 显存自适应
分块 logit 计算、OOM 自动降级、显存守卫等多层保护，确保在有限显存下稳定训练。

## 文档索引

| 文档 | 内容 |
|------|------|
| [architecture.md](docs/architecture.md) | 模型架构、模块详解、MoE/ViT/显存优化 |
| [tokenizer.md](docs/tokenizer.md) | 谱面/音频分词器设计、词表布局、编码规则 |
| [training.md](docs/training.md) | 训练流程、数据缓存、动态batch、loss计算 |
| [inference.md](docs/inference.md) | 推理流程、约束解码、状态机、后处理 |
| [data_format.md](docs/data_format.md) | maidata.txt格式、数据结构、数据加载 |
| [v3_design.md](docs/v3_design.md) | V3架构设计 (MoE/RST遍历/Slide展开) |
| [inference_design.md](docs/inference_design.md) | 推理设计决策 (Beat对齐/EOS控制/Token屏蔽) |
| [hand_constraint_design.md](docs/hand_constraint_design.md) | 双手可玩性约束设计 |

## 技术栈

| 组件 | 技术 |
|------|------|
| 模型架构 | Encoder-Decoder Transformer |
| 注意力 | PyTorch SDPA (FlashAttention) |
| 位置编码 | RoPE (时间对齐自定义位置) |
| 音频编码 | Meta EnCodec 24kHz (2层RVQ) |
| 混合精度 | bfloat16 AMP |
| MoE | 难度条件路由 (4专家, 最后2层) |
| 约束解码 | 语法状态机 + 节拍/时长验证 |
| 数据 | 1730+ 首 maimai 谱面 (maidata.txt) |
