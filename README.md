# MaiGenerator

基于 EnCodec 音频编码 + Transformer 的舞萌 (maimai) 谱面自动生成模型。

![Logo](docs/logo.png)

**KV-Cache 高速推理 | 密度引导采样 | 多 note 类型偏置控制 | Config Token 体系**

- 模型下载
    通过网盘分享的文件：best.pt
    链接: https://pan.baidu.com/s/1WXTmCchDQSm6obVyy9vaDw?pwd=pjsk 提取码: pjsk

## 演示

**MASTER 13.5 | Doctor Who | BPM 66 (实际生成使用 132 以取得更好效果)**

<video src="docs/out.mp4" controls width="100%"></video>

> 示例谱面由 MaiGenerator 生成，MajdataView 渲染。如视频无法加载，[点击此处直接播放](docs/out.mp4)。

## 项目结构

```
maiGenerator/
├── model.py                  # 模型定义 (MaiGenerator, KV-cache)
├── train.py                  # 训练脚本 (bf16 + AMP + grad checkpoint)
├── inference.py              # 推理/生成脚本 (含采样引导)
├── web_server.py             # Web 界面 (参数调节 + 可视化)
├── tokenizer.py              # 谱面分词器 (0-255 基础 + 256+ Config 扩展)
├── grammar.py                # 硬语法约束 (ChartGrammarState)
├── constrained_decode.py     # 约束解码状态机 (DecodeState)
├── targets.py                # 辅助训练目标构建
├── mai_parser/               # 谱面数据解析
│   ├── models.py             # Song / Chart / TouchNote
│   ├── parser.py             # maidata.txt 解析器
│   └── dataset.py            # 数据集加载
├── Tokenizer/
│   ├── MaiChartTokenizer.py  # VQ-VAE 可学习分词器
│   └── MaiTrackTokenizer.py  # EnCodec 音频分词器 (2-layer RVQ)
├── datasets/                 # 歌曲数据 (maidata.txt + track.mp3)
├── checkpoints/              # 模型检查点
├── test/                     # 推理测试用例
├── docs/                     # 文档
├── scripts/                  # 工具脚本
├── third_party/              # 第三方: MajdataView (WebGL + 源码)
└── web_outputs/              # Web 服务器生成结果缓存
```

## 模型架构

```mermaid
flowchart TB
    subgraph Inputs
        AUD["🎵 Audio<br/>EnCodec 2-layer RVQ<br/>24kHz → 75Hz<br/>vocab=2051"]
        BPM["BPM"]
        DIFF["Difficulty<br/>0=BASIC…4=ReMASTER"]
        LVL["Level<br/>e.g. 13.5"]
        GENRE["Genre"]
    end

    subgraph AudioEncoder["Audio Encoder (4×)"]
        AE["Embedding + PosEmbed<br/>Conv1d 8× downsample"]
        AEB["4× EncoderBlock<br/>Self-Attn (Flash) + FFN<br/>RoPE (time positions)"]
        AEN["LayerNorm"]
        AE --> AEB --> AEN
    end

    subgraph Conditions
        direction LR
        CB["BPM → SiLU MLP"]
        CD["Diff Embedding"]
        CL["Level → SiLU MLP"]
        CG["Genre Embedding"]
    end

    subgraph ChartDecoder["Chart Decoder (8×) | KV-Cache"]
        CEMB["chart_embed + type_embed + pos_embed<br/>+ condition sum"]
        D0["Layer 0-5: Shared FFN<br/>Causal Self-Attn + Cross-Attn<br/>RoPE (audio-frame positions)<br/>+ OnsetFiLM modulation"]
        D1["Layer 6-7: MoE FFN (4 experts)<br/>Difficulty-conditioned routing"]
        DN["LayerNorm"]
        CEMB --> D0 --> D1 --> DN
    end

    subgraph Heads
        MAIN["output_head → token logits"]
        AUX["6 aux heads:<br/>presence / type / position<br/>division / sim / duration"]
    end

    subgraph Sampling
        CONST["Constraint Decode<br/>grammar + beat + duration"]
        GUIDE["Sampling Guidance<br/>density-bias + type-bias<br/>break-penalty + rep-penalty"]
        SAMP["sample_token<br/>temperature + top-k + top-p"]
    end

    AUD --> AE
    BPM --> CB
    DIFF --> CD
    LVL --> CL
    GENRE --> CG
    CB & CD & CL & CG -->|"sum"| CEMB
    AEN -->|"cross-attn K,V"| D0
    AEN -->|"cross-attn K,V"| D1
    CD -->|"router"| D1
    DN --> MAIN
    DN --> AUX
    MAIN --> CONST --> GUIDE --> SAMP
    SAMP -->|"next token (autoregressive)"| CEMB
```

**默认配置:** `d_model=512`, `heads=8`, `d_ff=2048`, `enc_layers=4`, `dec_layers=8`

**训练:** `bfloat16` + AMP + gradient checkpointing + dynamic batching (~15-17GB VRAM)

**推理:** KV-Cache 增量解码 (O(n))，支持 `float16`/`bfloat16` 精度 + `torch.compile`

**关键设计:**

- **时间对齐 RoPE**: 谱面位置编码 = BPM 转换的音频帧索引，Self/Cross-Attention 自然聚焦当前音乐时刻
- **混合 Decoder**: 前 6 层共享 FFN 捕获通用模式，后 2 层 MoE（4 专家）按难度嵌入路由
- **OnsetFiLM**: Cross-Attention 的 K/V 注入节拍强度调制
- **KV-Cache**: Self-Attn K/V 累积缓存 + Cross-Attn K/V 预计算，推理从 O(n²) 降至 O(n)
- **Config Token**: 单 token 编码完整 note（类型 + 位置 + 时长），支持 pair/slide/touch_multi 组合
- **6 Aux Heads**: 训练时提供结构化辅助监督（presence/type/position/division/sim/duration）
- **采样引导**: 密度引导 + note 类型偏置 + BREAK 比例控制，精细调控谱面风格

## 快速开始

### 1. 环境

```bash
pip install torch torchaudio encodec soundfile tqdm numpy
```

### 2. 数据准备

将 `maidata.txt` + `track.mp3` 放入 `datasets/<song_id>/`：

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

### 3. 预处理（一次性，对所有 MP3 做 EnCodec 编码）

```bash
python train.py --preprocess-only
```

缓存写入 `datasets/.train_cache/audio_<id>.pt`。

### 4. 训练

默认配置针对 ~15-17GB VRAM（4 enc + 8 dec，bf16 + AMP + grad checkpoint + dynamic batching）。

```bash
# 小规模测试 (~200 首歌)
python train.py --quick --epochs 2

# 完整训练
python train.py --epochs 100

# 恢复训练
python train.py --resume checkpoints/best.pt

# 重建索引（tokenizer 变更后）
python train.py --rebuild-cache
```

关键默认值：`lr=3e-4`, `warmup=2000 steps`, `cosine schedule`, `batch_size=8`（dynamic batching 按 token 数自动调）, `save_interval=5 epochs`。

### 5. 推理

#### 基础用法

```bash
python inference.py \
    --checkpoint checkpoints/best.pt \
    --audio "path/to/track.mp3" \
    --bpm 150 --diff MASTER --level 12.0 \
    --temperature 0.8 --output "maidata.txt"
```

#### Web 界面（推荐）

```bash
pip install flask
python web_server.py --port 5000
# 浏览器访问 http://127.0.0.1:5000
```

提供完整的参数调节面板、一键生成、谱面统计、MajdataView 可视化预览。

##### 启动参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--checkpoint` | `checkpoints/best.pt` | 模型检查点路径 |
| `--port` | `5000` | 服务端口 |
| `--host` | `127.0.0.1` | 绑定地址（`0.0.0.0` 允许局域网访问） |
| `--device` | `cuda` | 推理设备 |
| `--precision` | `float32` | 推理精度（`float16`/`bfloat16` ≈ 2x 加速） |

##### 功能概览

| 功能 | 说明 |
|------|------|
| 🎵 拖拽上传 | 支持 MP3/WAV 拖拽或点击上传 |
| 🎯 基础参数 | BPM、难度（BASIC~ReMASTER）、定数 |
| 🎲 采样控制 | Temperature、Top-K、Top-P 滑块实时调节 |
| 📊 密度引导 | Density Bias、目标 Note 数、Config Density Bias |
| 🎼 类型偏置 | 独立调节 TAP / HOLD / SLIDE / BREAK / TOUCH 偏好 |
| 🛡 约束控制 | Break Penalty、Max Break Ratio、Sim Penalty、Max Tokens |
| ⚡ 预设系统 | 一键切换 MASTER 13+ / EXPERT 12 / ReMASTER 14 / 高密度 / 滑星多 |
| 📝 谱面预览 | 生成后实时显示 maidata.txt 文本 + note 统计（TAP/HOLD/SLIDE/BREAK/TOUCH/TOTAL） |
| 🎮 MajdataView | 内嵌 WebGL 可视化，谱面自动注入，无需手动拖文件 |
| 📥 下载 | 一键下载生成的 maidata.txt + 音频文件 |

##### 使用流程

1. 启动 `python web_server.py`
2. 打开浏览器访问 `http://127.0.0.1:5000`
3. 拖入或选择 MP3/WAV 音频文件
4. 调节参数（或使用预设一键配置）
5. 点击"生成谱面"，等待进度条完成
6. 在"谱面预览"标签查看文本谱面和统计数据
7. 切换到"MajdataView"标签查看 WebGL 可视化（文件自动注入）

#### 推荐参数（高质量 MASTER 谱面）

```bash
python inference.py \
    --checkpoint checkpoints/best.pt \
    --audio "path/to/track.mp3" \
    --bpm <BPM> --diff MASTER --level <LEVEL> \
    --temperature 1.0 \
    --top-k 500 --top-p 0.95 \
    --density-bias 1.0 \
    --target-notes 650 \
    --config-density-bias 0.4 \
    --hold-bias 0.2 \
    --slide-bias 0.8 \
    --break-penalty 2.5 \
    --max-break-ratio 0.06 \
    --output "maidata.txt"
```

`--target-notes` 未指定时按 level 自动估算（e.g. lv14 → ~4.8 notes/s）。所有采样引导参数均可独立开关，互不依赖。

## 推理参数完整参考

### 基础参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--checkpoint` | str | **必填** | 模型检查点路径 |
| `--audio` | str | - | 音频文件路径 (mp3/wav) |
| `--song-id` | str | - | datasets/ 中的歌曲 ID（自动读 track.mp3 + 检测 BPM） |
| `--bpm` | float | auto/150 | BPM（--song-id 时从 maidata.txt 自动检测） |
| `--diff` | str | MASTER | 难度：BASIC / ADVANCED / EXPERT / MASTER / ReMASTER |
| `--level` | float | 12.0 | 目标定数（如 13.5） |
| `--genre` | int | 0 | 流派 ID |
| `--output` | str | - | 输出 maidata.txt 路径 |

### 采样控制

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--temperature` | float | 0.8 | 温度（越高越随机，推荐 0.7~1.2） |
| `--top-k` | int | 50 | Top-K 过滤（0=关闭，放宽到 200-500 可增多样性） |
| `--top-p` | float | 0.95 | Nucleus 过滤（1.0=关闭） |
| `--rep-penalty` | float | 1.0 | 重复惩罚（>1.0 时近期出现过的 token logit 除以该值） |
| `--rest-streak-penalty` | float | 0.0 | 连续空拍惩罚（连续 N 个 RST 后压低 RST logit） |
| `--rest-streak-threshold` | int | 4 | 触发 rest-streak-penalty 的连续 RST 数 |
| `--sim-penalty` | float | 1.0 | SIM_BEG logit 惩罚（越大同时押越少） |

### 采样引导参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--density-bias` | float | 0.0 | 密度引导强度。已生成 note 数落后于目标比例时，boost note token logits、压低 RST |
| `--target-notes` | int | auto | 目标总 note 数（未指定时按 level 自动估算） |
| `--config-density-bias` | float | 0.0 | 多 note config token 偏好（如 pair/multi 同时押），正值 = 更多同时押 |
| `--config-density-include-break` | flag | False | 允许 config-density-bias 也 boost BREAK config token |
| `--tap-bias` | float | 0.0 | TAP 类型 logit 偏置 |
| `--hold-bias` | float | 0.0 | HOLD 类型 logit 偏置（推荐 0.1~0.3） |
| `--slide-bias` | float | 0.0 | SLIDE 类型 logit 偏置（推荐 0.3~1.0） |
| `--break-bias` | float | 0.0 | BREAK（绝赞）类型 logit 偏置 |
| `--touch-bias` | float | 0.0 | TOUCH 类型 logit 偏置（DX 触控） |
| `--rest-bias` | float | 0.0 | RST logit 偏置（负值 = 减少空拍） |
| `--sim-bias` | float | 0.0 | SIM_BEG logit 偏置 |
| `--break-penalty` | float | 1.5 | BREAK 比例超过 max-break-ratio 时的惩罚强度 |
| `--break-window` | int | 64 | BREAK 比例检查的近期 token 窗口大小 |
| `--max-break-ratio` | float | 0.08 | BREAK 占全部 note 的软上限 |

### 约束参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--max-tokens` | int | 4096 | 最大生成 token 数 |
| `--min-division` | int | 4 | 最小拍号（屏蔽 div_1 / div_2） |
| `--max-duration-beats` | float | 4.0 | HOLD / SLIDE 最大持续拍数 |
| `--max-sim` | int | 2 | 同时押最大数量 |

### 性能参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--device` | str | cuda | 设备（cuda / cpu） |
| `--precision` | str | float32 | 推理精度（float16 / bfloat16 ≈ 2x 加速） |
| `--compile` | flag | False | 启用 torch.compile reduce-overhead（PyTorch 2.0+） |

## Token 体系

### 基础谱面 Token (0-115)

| Token ID | 符号 | 说明 |
|----------|------|------|
| 0 | PAD | 填充 |
| 1 | BOS | 序列起始 |
| 2 | EOS | 序列结束 |
| 3 | SEP | 分隔符 |
| 4 | MASK | 掩码 |
| 5-15 | div_1 ~ div_384 | 拍号（11 种：1,2,4,8,16,32,48,64,128,192,384） |
| 16 | RST | 休止（空拍，谱面中的逗号） |
| 17 | DUR | 时长标记（后跟 2 token: beat 分子 + subdiv 分母） |
| 18-25 | tap_1 ~ tap_8 | TAP（单点） |
| 26-33 | brk_1 ~ brk_8 | BREAK（绝赞） |
| 34-41 | hld_1 ~ hld_8 | HOLD（长条） |
| 42-49 | sld_1 ~ sld_8 | SLIDE 路径点 |
| 50 | SLD_BEG | 滑星起始 |
| 51 | SLD_END | 滑星结束 |
| 52 | SIM_BEG | 同时押起始 |
| 53 | SIM_END | 同时押结束 |
| 54-93 | A1~E8 | Touch 触控（5 区 × 8 位置 = 40 token） |
| 94 | C | Touch 中央 |
| 95 | SIM_COUNT_2 | 同时押计数（2） |
| 96-103 | DUR_NUM | 时长分子（1,2,3,4,6,8,12,16） |
| 104-115 | DUR_DEN | 时长分母（1,2,3,4,6,8,12,16,24,32,48,64） |

### 元数据 / 辅助 Token (220-231)

| Token ID | 符号 | 说明 |
|----------|------|------|
| 220 | META_BPM | BPM 元数据（后跟 BPM//2） |
| 221 | META_DIFF | 难度枚举（0-4） |
| 222 | META_LEVEL | 定数（后跟 level×10） |
| 223 | META_GENRE | 流派 ID |
| 224 | META_END | 元数据头结束 |
| 229 | SLD_MID | 滑星中间途经点 |
| 230 | HLD_ON | 长条持续中（信息性，不占拍） |
| 231 | SLD_ON | 滑星持续中（信息性） |

> 116-219 和 225-228、232-255 为预留区间。

### Config Token (256+)

每个 Config Token 编码一个完整时间槽的所有 note。词表分两阶段构建：

1. **组合枚举**（模块导入时）：遍历所有可能的 tap/brk/hld/sld/pair 组合并预注册
2. **数据学习**（训练时）：扫描训练集谱面，注册未覆盖的 multi/touch_multi 等模式

| 格式 | 示例 | 说明 |
|------|------|------|
| `("tap", pos)` | `cfg_tap_4` | 单 TAP |
| `("brk", pos)` | `cfg_brk_1` | 单 BREAK |
| `("hld", pos, num, den)` | `cfg_hld_3_4_16` | 单 HOLD（含时长） |
| `("sld", a, b, num, den)` | `cfg_sld_1_5_2_1` | 2 点 SLIDE |
| `("sld", a, b, c, num, den)` | `cfg_sld_2_4_6_4_1` | 3 点 SLIDE |
| `("tch", region)` | `cfg_tch_E5` | 单 Touch |
| `("pair", t1, p1, t2, p2, [dur])` | `cfg_pair_hld_1_hld_5_4_16` | 双押（有 HLD 时含时长） |

**优势**: 单 token = 完整 note 规格，无需 DUR 后续 token，生成更稳定。编码时优先匹配 Config token，无法匹配时回退到逐 token 编码。训练和推理共享同一套 config vocab（通过 checkpoint 传递）。

### 音频 Token

EnCodec 24kHz, 2-layer RVQ (1024 bins/layer), 75Hz 帧率, vocab size = 2051。

## 数据集

| 指标 | 数值 |
|------|------|
| 歌曲总数 | 1,730 |
| 训练样本 | ~4,500（90% split） |
| 验证样本 | ~500（10% split） |
| 谱面类型 | SD / DX / FULLTOUCH |
| 难度范围 | BASIC ~ ReMASTER (lv 1~15) |

每个样本 = 歌曲 × 难度独立。训练时谱面以完整元数据头前缀：

```
[BOS] [META_BPM] <bpm//2> [META_DIFF] <diff> [META_LEVEL] <level*10> [META_GENRE] <genre> [META_END] [SEP] ...chart tokens... [EOS]
```

## License

MIT
