# MaiGenerator 训练流程详解

## 概述

训练流程分为三个阶段：**音频预分词** → **索引构建** → **模型训练**。采用磁盘缓存策略避免重复计算。

---

## 一、数据缓存策略

```
datasets/.train_cache/
├── audio_{song_id}.pt          # 音频 EnCodec token (持久化，每首歌一个)
├── samples_v3_train_full.json  # 训练集索引 (元数据)
├── samples_v3_val_full.json    # 验证集索引
├── config_vocab_v3_full.json   # Config 词表
└── genres.json                 # 曲风列表
```

三层缓存：
1. **音频 token** (`audio_*.pt`): 最重，永久缓存
2. **样本索引** (`samples_*.json`): 存储每条样本的元信息
3. **Config 词表** (`config_vocab_*.json`): 跨训练/推理共享

---

## 二、音频预分词 (`python train.py --preprocess-only`)

```
流程:
  1. 遍历 datasets/ 下所有歌曲
  2. SongDataset.load() → 解析 maidata.txt + 扫描 track.mp3
  3. MaiTrackTokenizer.encode(track.mp3, n_layers=2)
     └─ 加载 MP3 → 24kHz mono → EnCodec → 2层RVQ交错 token
  4. 截断到 max_audio_tokens (24000)
  5. torch.save → datasets/.train_cache/audio_{song_id}.pt
```

特点：
- 最大耗时步骤，仅需执行一次
- `--force` 可强制重建
- `--quick` 限制前 200 首歌（快速测试）

---

## 三、样本索引构建

```
MaiTrainingDataset.__init__():
  1. 检查索引文件是否存在 (samples_v{TOKENIZER_VERSION}_{split}_{tag}.json)
  2. 如存在 → 直接加载，跳过构建
  3. 如不存在或 --rebuild-cache:
     a. learn_config_vocab_from_charts() → 扫描所有谱面，构建 config 词表
     b. 遍历每首歌的每个难度:
        - 跳过 note_count < 5 的谱面
        - 跳过 chart_tokens 超过 max_chart_tokens (4096) 的谱面
        - encode_chart_with_header() → token 序列
        - 检查对应的 audio_*.pt 是否存在
     c. 随机打乱 → 90%/10% train/val 切分
     d. 写入 JSON 索引
```

每条样本包含：

```json
{
  "audio_file": "audio_10.pt",
  "chart_tokens": [1, 5, 19, 17, 96, 108, ...],
  "bpm": 173.0,
  "difficulty": 3,
  "level_value": 12.4,
  "genre": 5,
  "song_id": "10"
}
```

---

## 四、动态 Batching

### TokenBudgetBatchSampler

按 chart token 长度排序后分组，使相似长度的序列在同一 batch：

```
规则:
  - 按 chart_tokens 长度升序排列
  - 累计 (max_len × batch_size) ≤ max_batch_tokens (默认 5200)
  - batch_size ≤ max_batch_size (默认 4)
  - batch 填满后打乱顺序
```

效果：短谱面可以用更大的 batch (如 bs=4)，长谱面自动降为 bs=1~2。

### collate_fn

```
输入: 变长样本列表
输出:
  - audio_tokens:  [B, max_audio_len]    (右侧 zero-pad)
  - chart_tokens:  [B, max_chart_len]    (右侧 PAD=0)
  - bpm/difficulty/level_value/genre: [B, 1]
```

---

## 五、训练循环

### 单步前向

```python
# Teacher forcing: 输入 tokens[:-1]，预测 tokens[1:]
chart_input = chart_tokens[:, :-1]
chart_target = chart_tokens[:, 1:]

outputs = model(
    audio_tokens, chart_input,
    bpm, difficulty, level_value, genre,
    return_aux=True,     # 辅助预测头
    return_hidden=True   # 返回 hidden state 用于分块 loss
)
loss = compute_loss(outputs, chart_target, cfg, model=model)
```

### Loss 计算

```python
L_total = L_token                                  # 主 token 交叉熵
        + 0.2 × L_presence                          # 辅助: 是否有音符
        + 0.2 × L_type                              # 辅助: 音符类型
        + 0.1 × L_position                          # 辅助: 按键位置
        + 0.1 × L_division                          # 辅助: 拍号分类
        + 0.1 × L_sim                               # 辅助: 同时押标记
        + 0.1 × L_duration                          # 辅助: 需要 duration
```

主 loss 使用分块计算避免 OOM:

```python
def _chunked_token_loss(hidden, targets, output_head, chunk_size):
    for start in range(0, T, chunk_size):
        logits = output_head(hidden[:, start:start+chunk_size])
        loss += cross_entropy(logits, targets[:, start:start+chunk_size])
    return loss / valid_tokens
```

### 自适应 Chunk 大小

```
初始: auto = logit_chunk_elements / (batch_size × vocab_size)
OOM 时: 自动减半，最低 min_logit_chunk_elements
显存 >94% 时: 自动缩小 20%
```

### 优化器与调度器

| 组件 | 配置 |
|------|------|
| 优化器 | AdamW (lr=3e-4, wd=0.01, β=[0.9, 0.95]) |
| 调度器 | Warmup + Cosine Decay |
| Warmup | 2000 steps |
| 梯度累积 | 1 step (可调) |
| 梯度裁剪 | max_norm=1.0 |
| 混合精度 | bfloat16 AMP (GradScaler for fp16) |

### Checkpoint 格式

```python
{
    "epoch": 42,
    "model_state": {...},        # model.state_dict()
    "optimizer_state": {...},    # optimizer.state_dict()
    "scheduler_state": {...},    # scheduler.state_dict()
    "scaler_state": {...},       # GradScaler (fp16)
    "config": {                  # 完整训练配置 + config_vocab
        "d_model": 512, ...,
        "config_vocab": [[...], ...]
    },
    "train_loss": 1.234,
    "val_loss": 1.456
}
```

---

## 六、恢复训练

```bash
python train.py --resume checkpoints/best.pt
```

恢复逻辑：
1. 加载 checkpoint
2. 模型参数 shape 匹配检查 → 跳过不匹配的参数
3. 若结构完全匹配 → 恢复 optimizer/scheduler
4. 否则 → 仅恢复模型权重，重新初始化 optimizer
5. 从 `epoch+1` 继续

---

## 七、命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 100 | 训练轮数 |
| `--lr` | 3e-4 | 学习率 |
| `--batch_size` | 4 | 基础 batch size |
| `--grad-accum` | 1 | 梯度累积步数 |
| `--dynamic-batching` | True | 动态 batch |
| `--max-batch-tokens` | 5200 | 动态 batch token 上限 |
| `--max-batch-size` | 4 | 动态 batch size 上限 |
| `--logit-chunk-size` | 256 | 分块计算大小 |
| `--logit-chunk-elements` | 8M | 分块元素预算 |
| `--preprocess-only` | - | 仅预处理音频 |
| `--rebuild-cache` | - | 重建索引/音频缓存 |
| `--quick` | - | 快速模式 (200首歌) |
| `--resume` | - | 恢复路径 |
| `--num-workers` | 2 | DataLoader 进程数 |

---

## 八、训练监控

每 `log_interval=50` 步输出：

```
step=  150 loss=1.8523 ppl=6.4 lr=2.87e-04 tok/s=12345 bs=2 len=1847 chunk=128
```

- `loss`: 移动平均交叉熵
- `ppl`: perplexity = exp(loss)
- `lr`: 当前学习率
- `tok/s`: 每秒处理的目标 token 数
- `bs`: 当前 batch size (动态)
- `len`: 当前 chart 序列长度
- `chunk`: 分块计算大小
