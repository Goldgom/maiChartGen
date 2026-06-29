"""
MaiGenerator Web Server — 谱面生成 + 可视化

Usage:
    python web_server.py
    python web_server.py --port 8080 --host 0.0.0.0
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import traceback
import uuid
from pathlib import Path
from threading import Lock

import torch
from flask import Flask, render_template_string, request, jsonify, send_file

from model import MaiGenerator, AUDIO_FRAME_RATE
from Tokenizer.MaiTrackTokenizer import MaiTrackTokenizer
from tokenizer import MaiChartTokenizer, tokens_to_maitext, load_config_vocab
from inference import generate_chart

# ── Globals ──
app = Flask(__name__, static_folder=None)
MODEL: MaiGenerator | None = None
DEVICE: torch.device = None
AUDIO_TOK: MaiTrackTokenizer = None
MODEL_LOCK = Lock()
OUTPUT_DIR = Path("web_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Model loading ──
def load_model(checkpoint_path: str, device_str: str = "cuda", precision: str = "float32"):
    global MODEL, DEVICE, AUDIO_TOK
    DEVICE = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"Device: {DEVICE}")

    ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    config = ckpt.get("config", {})
    if "config_vocab" in config:
        load_config_vocab(config["config_vocab"])

    model = MaiGenerator(
        d_model=config.get("d_model", 512),
        enc_layers=config.get("enc_layers", 4),
        dec_layers=config.get("dec_layers", 8),
        heads=config.get("heads", 8),
        d_ff=config.get("d_ff", 2048),
        use_moe=config.get("use_moe", True),
        n_experts=config.get("n_experts", 4),
        moe_layers=config.get("moe_layers", None),
    ).to(DEVICE)

    model_state = model.state_dict()
    filtered = {k: v for k, v in ckpt["model_state"].items()
                if k in model_state and tuple(v.shape) == tuple(model_state[k].shape)}
    model.load_state_dict(filtered, strict=False)

    if precision == "float16":
        model = model.half()
    elif precision == "bfloat16":
        model = model.bfloat16()

    model.eval()
    AUDIO_TOK = MaiTrackTokenizer(n_layers=2, device=str(DEVICE))
    MODEL = model
    print(f"Model loaded (epoch {ckpt.get('epoch', '?')}), vocab={model.chart_vocab_size}")


# ── Routes ──
@app.route("/")
def index():
    return render_template_string(HTML_INDEX)


@app.route("/majdata")
def majdata():
    """Serve MajdataView WebGL build."""
    return send_file("third_party/majdata_build/release/index.html")


@app.route("/majdata/<path:filename>")
def majdata_static(filename):
    """Serve MajdataView static assets."""
    return send_file(f"third_party/majdata_build/release/{filename}")


@app.route("/api/generate", methods=["POST"])
def api_generate():
    if MODEL is None:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body"}), 400

    # ── Parse parameters ──
    audio_path = data.get("audio_path", "")
    bpm = float(data.get("bpm", 150))
    difficulty = int(data.get("difficulty", 3))  # 3 = MASTER
    level_value = float(data.get("level", 12.0))
    temperature = float(data.get("temperature", 0.8))
    top_k = int(data.get("top_k", 50))
    top_p = float(data.get("top_p", 0.95))
    density_bias = float(data.get("density_bias", 0.0))
    target_notes = data.get("target_notes")
    if target_notes is not None:
        target_notes = int(target_notes)
    config_density_bias = float(data.get("config_density_bias", 0.0))
    hold_bias = float(data.get("hold_bias", 0.0))
    slide_bias = float(data.get("slide_bias", 0.0))
    tap_bias = float(data.get("tap_bias", 0.0))
    break_bias = float(data.get("break_bias", 0.0))
    touch_bias = float(data.get("touch_bias", 0.0))
    break_penalty = float(data.get("break_penalty", 1.5))
    max_break_ratio = float(data.get("max_break_ratio", 0.08))
    rep_penalty = float(data.get("rep_penalty", 1.0))
    rest_streak_penalty = float(data.get("rest_streak_penalty", 0.0))
    rest_streak_threshold = int(data.get("rest_streak_threshold", 4))
    sim_penalty = float(data.get("sim_penalty", 1.0))
    max_sim = int(data.get("max_sim", 2))
    min_division = int(data.get("min_division", 4))
    max_duration_beats = float(data.get("max_duration_beats", 4.0))
    max_tokens = int(data.get("max_tokens", 4096))

    if not audio_path or not os.path.exists(audio_path):
        return jsonify({"error": f"Audio file not found: {audio_path}"}), 400

    session_id = uuid.uuid4().hex[:8]

    try:
        with MODEL_LOCK:
            t0 = time.time()

            # ── Tokenize audio ──
            audio_tokens = AUDIO_TOK.encode(audio_path, add_bos=False, add_eos=False)
            audio_duration_sec = len(audio_tokens) / 2 / AUDIO_FRAME_RATE
            total_beats = audio_duration_sec * bpm / 60.0

            # ── Generate ──
            audio_t = torch.tensor([audio_tokens], dtype=torch.long)
            chart_tokens = generate_chart(
                MODEL, audio_t,
                bpm=bpm, difficulty=difficulty, level_value=level_value,
                max_tokens=max_tokens,
                temperature=temperature, top_k=top_k, top_p=top_p,
                min_division=min_division,
                max_duration_beats=max_duration_beats,
                max_sim=max_sim, sim_penalty=sim_penalty,
                repetition_penalty=rep_penalty,
                rest_streak_penalty=rest_streak_penalty,
                rest_streak_threshold=rest_streak_threshold,
                density_bias=density_bias,
                target_notes=target_notes,
                type_biases={
                    "tap": tap_bias, "hold": hold_bias, "slide": slide_bias,
                    "break": break_bias, "touch": touch_bias,
                },
                config_density_bias=config_density_bias,
                break_penalty=break_penalty,
                max_break_ratio=max_break_ratio,
            )

            elapsed = time.time() - t0

            # ── Decode ──
            chart_tok = MaiChartTokenizer()
            decoded = chart_tok.decode(chart_tokens)
            chart_text = tokens_to_maitext(chart_tokens, bpm)

            # ── Save output files ──
            out_id = f"{session_id}"
            maidata_path = OUTPUT_DIR / f"{out_id}_maidata.txt"
            lines = [
                f"&title=Generated Chart",
                f"&wholebpm={bpm}",
                f"&artist=MaiGenerator",
                f"&lv_{difficulty+1}={level_value}",
                f"&inote_{difficulty+1}=",
            ]
            lines.append(chart_text)
            maidata_path.write_text("\n".join(lines).rstrip("\n"), encoding="utf-8")

            # Copy audio for MajdataView
            import shutil
            audio_out = OUTPUT_DIR / f"{out_id}_track.mp3"
            if not audio_out.exists():
                shutil.copy(audio_path, audio_out)

            return jsonify({
                "success": True,
                "session_id": session_id,
                "tokens": len(chart_tokens),
                "elapsed_sec": round(elapsed, 1),
                "tokens_per_sec": round(len(chart_tokens) / max(elapsed, 0.1), 1),
                "audio_duration_sec": round(audio_duration_sec, 1),
                "total_beats": round(total_beats, 1),
                "chart_stats": {
                    "tap": decoded.tap_count,
                    "hold": decoded.hold_count,
                    "slide": decoded.slide_count,
                    "break": decoded.break_count,
                    "touch": decoded.touch_count,
                    "total": decoded.note_count,
                },
                "chart_text": chart_text,
                "maidata_url": f"/api/output/{out_id}_maidata.txt",
                "audio_url": f"/api/output/{out_id}_track.mp3",
            })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/output/<filename>")
def serve_output(filename):
    path = OUTPUT_DIR / filename
    if not path.exists():
        return "Not found", 404
    return send_file(str(path))


@app.route("/api/audio/info")
def api_audio_info():
    """Return audio info (duration, beats) for preview."""
    audio_path = request.args.get("path", "")
    bpm = float(request.args.get("bpm", 150))
    if not audio_path or not os.path.exists(audio_path):
        return jsonify({"error": "Audio not found"}), 400
    tokens = AUDIO_TOK.encode(audio_path, add_bos=False, add_eos=False) if AUDIO_TOK else []
    duration = len(tokens) / 2 / AUDIO_FRAME_RATE
    beats = duration * bpm / 60.0
    return jsonify({"duration_sec": round(duration, 1), "total_beats": round(beats, 1), "tokens": len(tokens)})


# ═══════════════════════════════════════════════════════════════════
# HTML UI
# ═══════════════════════════════════════════════════════════════════

HTML_INDEX = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MaiGenerator — AI 舞萌谱面生成器</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family: 'Segoe UI', system-ui, sans-serif; background: #0f0f1a; color: #e0e0e0; min-height:100vh; }
.header { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); padding: 20px 32px;
          border-bottom: 2px solid #e94560; display:flex; align-items:center; gap:16px; }
.header h1 { font-size:24px; background: linear-gradient(90deg, #e94560, #f39c12); -webkit-background-clip:text;
             -webkit-text-fill-color:transparent; }
.header .badge { background:#e9456020; color:#e94560; padding:4px 12px; border-radius:100px; font-size:13px; }
.container { display:flex; gap:20px; padding:20px; max-width:1600px; margin:0 auto; min-height:calc(100vh - 80px); }
.panel { background:#1a1a2e; border-radius:12px; padding:20px; border:1px solid #2a2a4a; }
.panel-left { flex:0 0 420px; overflow-y:auto; max-height:calc(100vh - 120px); }
.panel-right { flex:1; display:flex; flex-direction:column; gap:16px; }
.panel-right-top { flex:1; overflow-y:auto; }
.panel-right-bottom { background:#1a1a2e; border-radius:12px; padding:16px; border:1px solid #2a2a4a; }

h3 { color:#e94560; margin-bottom:12px; font-size:15px; text-transform:uppercase; letter-spacing:1px; }
.form-group { margin-bottom:12px; }
.form-group label { display:block; font-size:13px; color:#888; margin-bottom:4px; }
.form-group input, .form-group select { width:100%; padding:8px 12px; background:#0f0f1a; border:1px solid #2a2a4a;
  color:#e0e0e0; border-radius:6px; font-size:14px; }
.form-group input:focus, .form-group select:focus { outline:none; border-color:#e94560; }
.form-group input[type="range"] { -webkit-appearance:none; height:6px; background:#2a2a4a; border:none; padding:0;
  border-radius:3px; }
.form-group input[type="range"]::-webkit-slider-thumb { -webkit-appearance:none; width:16px; height:16px;
  background:#e94560; border-radius:50%; cursor:pointer; }
.form-row { display:flex; gap:8px; }
.form-row .form-group { flex:1; }

.btn { padding:10px 24px; border:none; border-radius:8px; font-size:15px; font-weight:600; cursor:pointer;
  transition: all 0.2s; }
.btn-primary { background:linear-gradient(135deg, #e94560, #c0392b); color:#fff; width:100%; }
.btn-primary:hover { transform:translateY(-1px); box-shadow:0 4px 20px #e9456040; }
.btn-primary:disabled { opacity:0.5; cursor:not-allowed; transform:none; }
.btn-majdata { background:#2a2a4a; color:#e0e0e0; border:1px solid #3a3a5a; width:100%; margin-top:8px; }
.btn-majdata:hover { background:#3a3a5a; }

.file-upload { border:2px dashed #2a2a4a; border-radius:8px; padding:16px; text-align:center;
  cursor:pointer; transition:0.2s; margin-bottom:8px; }
.file-upload:hover, .file-upload.drag-over { border-color:#e94560; background:#e9456010; }
.file-upload .icon { font-size:32px; margin-bottom:4px; }
.file-upload .text { font-size:13px; color:#888; }
.file-selected { font-size:12px; color:#4caf50; word-break:break-all; }

.progress { display:none; margin-top:12px; }
.progress.active { display:block; }
.progress-bar { height:4px; background:#2a2a4a; border-radius:2px; overflow:hidden; margin:8px 0; }
.progress-bar-fill { height:100%; background:linear-gradient(90deg, #e94560, #f39c12); border-radius:2px;
  animation: shimmer 1.5s infinite; width:30%; }
@keyframes shimmer { 0% { width:20%; } 50% { width:70%; } 100% { width:20%; } }
.progress-text { font-size:12px; color:#888; }

.stats { display:grid; grid-template-columns: repeat(6, 1fr); gap:8px; margin-bottom:12px; }
.stat { background:#0f0f1a; border-radius:8px; padding:10px; text-align:center; }
.stat .value { font-size:22px; font-weight:700; color:#e94560; }
.stat .label { font-size:11px; color:#888; margin-top:2px; }

.chart-preview { background:#0f0f1a; border-radius:8px; padding:12px; font-family:'Consolas','Courier New',monospace;
  font-size:12px; white-space:pre-wrap; word-break:break-all; max-height:300px; overflow-y:auto;
  border:1px solid #2a2a4a; line-height:1.6; }

.majdata-panel { background:#0f0f1a; border-radius:8px; overflow:hidden; border:1px solid #2a2a4a; height:500px; }
.majdata-panel iframe { width:100%; height:100%; border:none; }

.tabs { display:flex; gap:4px; margin-bottom:12px; }
.tab { padding:6px 16px; border-radius:6px 6px 0 0; cursor:pointer; font-size:13px;
  background:#0f0f1a; color:#888; border:1px solid #2a2a4a; border-bottom:none; }
.tab.active { background:#1a1a2e; color:#e94560; border-color:#e94560 #2a2a4a #1a1a2e; }
.tab-content { display:none; }
.tab-content.active { display:block; }

.presets { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:12px; }
.preset { padding:4px 10px; border-radius:100px; font-size:11px; cursor:pointer; background:#2a2a4a;
  color:#aaa; border:1px solid transparent; transition:0.2s; }
.preset:hover { border-color:#e94560; color:#e94560; }
.preset.active { background:#e9456020; color:#e94560; border-color:#e94560; }

.divider { border:none; border-top:1px solid #2a2a4a; margin:12px 0; }

.toast { position:fixed; top:20px; right:20px; padding:12px 20px; border-radius:8px; color:#fff; font-size:14px;
  z-index:9999; opacity:0; transition:opacity 0.3s; }
.toast.success { background:#27ae60; opacity:1; }
.toast.error { background:#e74c3c; opacity:1; }
</style>
</head>
<body>

<div class="header">
  <h1>🎹 MaiGenerator</h1>
  <span class="badge">AI Chart Generator</span>
  <span style="flex:1"></span>
  <span style="font-size:13px;color:#888;">Powered by Transformer + EnCodec</span>
</div>

<div class="container">
  <!-- Left panel: Controls -->
  <div class="panel panel-left">
    <h3>📁 音频文件</h3>
    <div class="file-upload" id="fileUpload">
      <div class="icon">🎵</div>
      <div class="text">拖拽 MP3/WAV 文件到此处<br>或点击选择文件</div>
      <input type="file" id="fileInput" accept=".mp3,.wav" style="display:none">
    </div>
    <div class="file-selected" id="fileSelected"></div>

    <h3>🎯 基础参数</h3>
    <div class="form-row">
      <div class="form-group"><label>BPM</label><input type="number" id="bpm" value="270" step="0.1" min="30" max="999"></div>
      <div class="form-group"><label>难度</label><select id="difficulty"><option value="0">BASIC</option><option value="1">ADVANCED</option><option value="2">EXPERT</option><option value="3" selected>MASTER</option><option value="4">ReMASTER</option></select></div>
      <div class="form-group"><label>定数</label><input type="number" id="level" value="13.5" step="0.1" min="1" max="15"></div>
    </div>

    <h3>🎲 采样控制</h3>
    <div class="form-row">
      <div class="form-group"><label>Temperature</label><input type="range" id="temperature" value="1.0" min="0.1" max="2.0" step="0.05" oninput="document.getElementById('temperatureVal').textContent=this.value"><span style="font-size:12px;color:#e94560;" id="temperatureVal">1.0</span></div>
    </div>
    <div class="form-row">
      <div class="form-group"><label>Top-K</label><input type="number" id="topK" value="500" min="0" max="2000"></div>
      <div class="form-group"><label>Top-P</label><input type="range" id="topP" value="0.95" min="0.5" max="1.0" step="0.01" oninput="document.getElementById('topPVal').textContent=this.value"><span style="font-size:12px;color:#e94560;" id="topPVal">0.95</span></div>
    </div>

    <h3>📊 密度引导</h3>
    <div class="form-row">
      <div class="form-group"><label>Density Bias</label><input type="range" id="densityBias" value="1.0" min="0" max="3.0" step="0.1" oninput="document.getElementById('densityBiasVal').textContent=this.value"><span style="font-size:12px;color:#e94560;" id="densityBiasVal">1.0</span></div>
      <div class="form-group"><label>目标 Note 数</label><input type="number" id="targetNotes" value="650" min="10" max="2000"></div>
    </div>
    <div class="form-row">
      <div class="form-group"><label>Config Density Bias</label><input type="range" id="configDensityBias" value="0.4" min="0" max="1.0" step="0.05" oninput="document.getElementById('configDensityBiasVal').textContent=this.value"><span style="font-size:12px;color:#e94560;" id="configDensityBiasVal">0.4</span></div>
    </div>

    <h3>🎼 类型偏置</h3>
    <div class="form-row">
      <div class="form-group"><label>TAP</label><input type="range" id="tapBias" value="0" min="-2.0" max="3.0" step="0.05" oninput="document.getElementById('tapBiasVal').textContent=this.value"><span style="font-size:12px;" id="tapBiasVal">0.0</span></div>
      <div class="form-group"><label>HOLD</label><input type="range" id="holdBias" value="0.2" min="-2.0" max="3.0" step="0.05" oninput="document.getElementById('holdBiasVal').textContent=this.value"><span style="font-size:12px;color:#4caf50;" id="holdBiasVal">0.2</span></div>
    </div>
    <div class="form-row">
      <div class="form-group"><label>SLIDE</label><input type="range" id="slideBias" value="0.8" min="-2.0" max="3.0" step="0.05" oninput="document.getElementById('slideBiasVal').textContent=this.value"><span style="font-size:12px;color:#2196f3;" id="slideBiasVal">0.8</span></div>
      <div class="form-group"><label>BREAK</label><input type="range" id="breakBias" value="0" min="-2.0" max="3.0" step="0.05" oninput="document.getElementById('breakBiasVal').textContent=this.value"><span style="font-size:12px;color:#f39c12;" id="breakBiasVal">0.0</span></div>
    </div>
    <div class="form-row">
      <div class="form-group"><label>TOUCH</label><input type="range" id="touchBias" value="0" min="-2.0" max="3.0" step="0.05" oninput="document.getElementById('touchBiasVal').textContent=this.value"><span style="font-size:12px;" id="touchBiasVal">0.0</span></div>
    </div>

    <h3>🛡 约束</h3>
    <div class="form-row">
      <div class="form-group"><label>Break Penalty</label><input type="range" id="breakPenalty" value="2.5" min="0" max="10" step="0.1" oninput="document.getElementById('breakPenaltyVal').textContent=this.value"><span style="font-size:12px;color:#f39c12;" id="breakPenaltyVal">2.5</span></div>
      <div class="form-group"><label>Max Break Ratio</label><input type="range" id="maxBreakRatio" value="0.06" min="0.01" max="0.3" step="0.01" oninput="document.getElementById('maxBreakRatioVal').textContent=this.value"><span style="font-size:12px;color:#f39c12;" id="maxBreakRatioVal">0.06</span></div>
    </div>
    <div class="form-row">
      <div class="form-group"><label>Sim Penalty</label><input type="range" id="simPenalty" value="1.0" min="0" max="5" step="0.1" oninput="document.getElementById('simPenaltyVal').textContent=this.value"><span style="font-size:12px;" id="simPenaltyVal">1.0</span></div>
      <div class="form-group"><label>Max Tokens</label><input type="number" id="maxTokens" value="4096" min="256" max="8192"></div>
    </div>

    <button class="btn btn-primary" id="generateBtn" onclick="generate()">🎹 生成谱面</button>

    <div class="progress" id="progress">
      <div class="progress-bar"><div class="progress-bar-fill"></div></div>
      <div class="progress-text">正在生成中...</div>
    </div>
  </div>

  <!-- Right panel: Results -->
  <div class="panel-right">
    <div class="presets" id="presets">
      <span style="font-size:12px;color:#888;margin-right:4px;">预设:</span>
      <span class="preset active" onclick="applyPreset('master')">MASTER 13+</span>
      <span class="preset" onclick="applyPreset('expert')">EXPERT 12</span>
      <span class="preset" onclick="applyPreset('remaster')">ReMASTER 14</span>
      <span class="preset" onclick="applyPreset('dense')">高密度</span>
      <span class="preset" onclick="applyPreset('slide')">滑星多</span>
    </div>

    <div class="tabs">
      <span class="tab active" onclick="switchTab('preview')">📝 谱面预览</span>
      <span class="tab" onclick="switchTab('majdata')">🎮 MajdataView</span>
    </div>

    <!-- Tab: Preview -->
    <div class="tab-content active" id="tab-preview">
      <div class="stats" id="stats" style="display:none">
        <div class="stat"><div class="value" id="statTap">-</div><div class="label">TAP</div></div>
        <div class="stat"><div class="value" id="statHold">-</div><div class="label">HOLD</div></div>
        <div class="stat"><div class="value" id="statSlide">-</div><div class="label">SLIDE</div></div>
        <div class="stat"><div class="value" id="statBreak">-</div><div class="label">BREAK</div></div>
        <div class="stat"><div class="value" id="statTouch">-</div><div class="label">TOUCH</div></div>
        <div class="stat"><div class="value" id="statTotal">-</div><div class="label">TOTAL</div></div>
      </div>
      <div id="genInfo" style="font-size:12px;color:#888;margin-bottom:8px;display:none;"></div>
      <div class="chart-preview" id="chartPreview">点击"生成谱面"开始...</div>
    </div>

    <!-- Tab: MajdataView (local build, auto-inject files) -->
    <div class="tab-content" id="tab-majdata">
      <div class="majdata-panel">
        <iframe id="majdataFrame" src="/majdata" allow="autoplay; fullscreen" allowfullscreen></iframe>
      </div>
      <div style="display:flex;align-items:center;gap:12px;margin-top:8px;font-size:13px;">
        <span style="color:#888;" id="majdataHint">⬆️ 谱面已自动注入，点击 MajdataView 右上角 Upload 即可加载（无需选文件）</span>
        <span id="majdataStatus" style="color:#4caf50;display:none;">✅ 已注入</span>
      </div>
    </div>

    <div class="panel-right-bottom" id="downloads" style="display:none;">
      <span style="font-size:13px;color:#e0e0e0;">📥 下载:</span>
      <a id="dlMaidata" href="#" style="color:#e94560;margin-left:12px;font-size:13px;">maidata.txt</a>
      <a id="dlAudio" href="#" style="color:#2196f3;margin-left:12px;font-size:13px;">track.mp3</a>
      <span id="genTime" style="color:#888;font-size:11px;margin-left:12px;"></span>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
var selectedFile = null;
var lastResult = null;

// ── File upload ──
var fileUpload = document.getElementById('fileUpload');
var fileInput = document.getElementById('fileInput');
fileUpload.onclick = () => fileInput.click();
fileUpload.ondragover = (e) => { e.preventDefault(); fileUpload.classList.add('drag-over'); };
fileUpload.ondragleave = () => fileUpload.classList.remove('drag-over');
fileUpload.ondrop = (e) => {
  e.preventDefault(); fileUpload.classList.remove('drag-over');
  handleFile(e.dataTransfer.files[0]);
};
fileInput.onchange = () => handleFile(fileInput.files[0]);

function handleFile(file) {
  if (!file) return;
  selectedFile = file;
  document.getElementById('fileSelected').textContent = '✅ ' + file.name + ' (' + (file.size/1024/1024).toFixed(1) + ' MB)';
}

// ── Presets ──
var presets = {
  master: { bpm:270, difficulty:3, level:13.5, temperature:1.0, topK:500, topP:0.95, densityBias:1.0, targetNotes:650, configDensityBias:0.4, holdBias:0.2, slideBias:0.8, breakPenalty:2.5, maxBreakRatio:0.06, tapBias:0, breakBias:0, touchBias:0, simPenalty:1.0 },
  expert: { bpm:200, difficulty:2, level:12.0, temperature:0.9, topK:300, topP:0.95, densityBias:0.8, targetNotes:450, configDensityBias:0.2, holdBias:0.3, slideBias:0.4, breakPenalty:2.0, maxBreakRatio:0.06, tapBias:0, breakBias:0, touchBias:0, simPenalty:1.0 },
  remaster: { bpm:240, difficulty:4, level:14.0, temperature:1.1, topK:600, topP:0.9, densityBias:1.2, targetNotes:800, configDensityBias:0.5, holdBias:0.1, slideBias:1.0, breakPenalty:3.0, maxBreakRatio:0.05, tapBias:0, breakBias:0, touchBias:0.1, simPenalty:0.5 },
  dense: { bpm:270, difficulty:3, level:13.5, temperature:1.0, topK:500, topP:0.95, densityBias:2.0, targetNotes:900, configDensityBias:0.8, holdBias:0, slideBias:0.5, breakPenalty:2.5, maxBreakRatio:0.06, tapBias:0, breakBias:0, touchBias:0, simPenalty:0.3 },
  slide: { bpm:270, difficulty:3, level:13.5, temperature:1.0, topK:500, topP:0.95, densityBias:1.0, targetNotes:650, configDensityBias:0.4, holdBias:0, slideBias:1.5, breakPenalty:2.5, maxBreakRatio:0.06, tapBias:0, breakBias:0, touchBias:0, simPenalty:1.0 },
};

function applyPreset(name) {
  var p = presets[name];
  if (!p) return;
  for (var k in p) {
    var el = document.getElementById(k);
    if (el) {
      el.value = p[k];
      var span = document.getElementById(k + 'Val');
      if (span) span.textContent = p[k];
    }
  }
  document.querySelectorAll('.preset').forEach(x => x.classList.remove('active'));
  event.target.classList.add('active');
}

function getParams() {
  return {
    audio_path: selectedFile ? URL.createObjectURL(selectedFile) : '',
    bpm: parseFloat(document.getElementById('bpm').value),
    difficulty: parseInt(document.getElementById('difficulty').value),
    level: parseFloat(document.getElementById('level').value),
    temperature: parseFloat(document.getElementById('temperature').value),
    top_k: parseInt(document.getElementById('topK').value),
    top_p: parseFloat(document.getElementById('topP').value),
    density_bias: parseFloat(document.getElementById('densityBias').value),
    target_notes: parseInt(document.getElementById('targetNotes').value) || null,
    config_density_bias: parseFloat(document.getElementById('configDensityBias').value),
    hold_bias: parseFloat(document.getElementById('holdBias').value),
    slide_bias: parseFloat(document.getElementById('slideBias').value),
    tap_bias: parseFloat(document.getElementById('tapBias').value),
    break_bias: parseFloat(document.getElementById('breakBias').value),
    touch_bias: parseFloat(document.getElementById('touchBias').value),
    break_penalty: parseFloat(document.getElementById('breakPenalty').value),
    max_break_ratio: parseFloat(document.getElementById('maxBreakRatio').value),
    rep_penalty: 1.0,
    rest_streak_penalty: 0,
    sim_penalty: parseFloat(document.getElementById('simPenalty').value),
    max_tokens: parseInt(document.getElementById('maxTokens').value),
  };
}

// ── Generate ──
async function generate() {
  // Upload file first
  if (!selectedFile) { showToast('请先选择音频文件', 'error'); return; }
  
  var btn = document.getElementById('generateBtn');
  var prog = document.getElementById('progress');
  btn.disabled = true;
  prog.classList.add('active');

  // Upload audio to server
  var formData = new FormData();
  formData.append('file', selectedFile);
  
  try {
    var uploadResp = await fetch('/api/upload', { method:'POST', body:formData });
    var uploadJson = await uploadResp.json();
    if (uploadJson.error) { throw new Error(uploadJson.error); }
    
    var params = getParams();
    params.audio_path = uploadJson.path;
    
    var resp = await fetch('/api/generate', {
      method:'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(params)
    });
    
    var data = await resp.json();
    if (data.error) { throw new Error(data.error); }
    
    lastResult = data;
    displayResult(data);
    showToast('✅ 生成完成! ' + data.chart_stats.total + ' notes, ' + data.elapsed_sec + 's');
  } catch(e) {
    showToast('❌ ' + e.message, 'error');
  } finally {
    btn.disabled = false;
    prog.classList.remove('active');
  }
}

function displayResult(data) {
  document.getElementById('stats').style.display = 'grid';
  var s = data.chart_stats;
  document.getElementById('statTap').textContent = s.tap;
  document.getElementById('statHold').textContent = s.hold;
  document.getElementById('statSlide').textContent = s.slide;
  document.getElementById('statBreak').textContent = s.break;
  document.getElementById('statTouch').textContent = s.touch;
  document.getElementById('statTotal').textContent = s.total;
  
  document.getElementById('genInfo').style.display = 'block';
  document.getElementById('genInfo').textContent = 
    'Token: ' + data.tokens + ' | 耗时: ' + data.elapsed_sec + 's | ' +
    data.tokens_per_sec + ' tok/s | 时长: ' + data.audio_duration_sec + 's | ' +
    data.total_beats + ' beats';
  
  document.getElementById('chartPreview').textContent = data.chart_text;
  
  document.getElementById('downloads').style.display = 'block';
  document.getElementById('dlMaidata').href = data.maidata_url;
  document.getElementById('dlAudio').href = data.audio_url;
  document.getElementById('genTime').textContent = '生成于 ' + new Date().toLocaleTimeString();

  // ── Auto-inject into MajdataView iframe ──
  autoInjectMajdata(data.maidata_url, data.audio_url, data.session_id);
}

async function autoInjectMajdata(chartUrl, audioUrl, sessionId) {
  var frame = document.getElementById('majdataFrame');
  if (!frame) return;
  
  var status = document.getElementById('majdataStatus');
  var hint = document.getElementById('majdataHint');
  
  try {
    var [chartResp, audioResp] = await Promise.all([
      fetch(chartUrl), fetch(audioUrl)
    ]);
    var chartBlob = await chartResp.blob();
    var audioBlob = await audioResp.blob();
    
    var chartBlobUrl = URL.createObjectURL(chartBlob);
    var audioBlobUrl = URL.createObjectURL(audioBlob);
    
    var msg = {
      source: 'maigenerator',
      chartUrl: chartBlobUrl,
      audioUrl: audioBlobUrl,
      chartName: 'maidata.txt',
      audioName: 'track.mp3',
      action: 'inject'
    };
    
    // Keep sending until iframe is ready (handles page load delay)
    var attempts = 0;
    var doSend = function() {
      if (frame.contentWindow) {
        frame.contentWindow.postMessage(msg, '*');
      }
      attempts++;
      if (attempts < 15) setTimeout(doSend, 600);
    };
    setTimeout(doSend, 1000);
    
    // Auto-switch to MajdataView tab after a moment
    setTimeout(function() {
      switchTabDirect('majdata');
      if (status) status.style.display = 'inline';
      if (hint) hint.textContent = '⬆️ 文件已自动注入，等待 MajdataView 加载后点击 Upload 即可（无需选文件）';
    }, 2000);
    
  } catch(e) {
    console.error('[MaiGen] Auto-inject failed:', e);
    if (hint) hint.textContent = '⬆️ 自动注入失败，请手动拖入文件';
  }
}

function switchTabDirect(name) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  var tabBtn = document.querySelectorAll('.tab');
  if (name === 'preview' && tabBtn[0]) tabBtn[0].classList.add('active');
  if (name === 'majdata' && tabBtn[1]) tabBtn[1].classList.add('active');
  var tabContent = document.getElementById('tab-' + name);
  if (tabContent) tabContent.classList.add('active');
}

function switchTab(name) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  event.target.classList.add('active');
}

function showToast(msg, type) {
  var t = document.getElementById('toast');
  t.textContent = msg;
  t.className = 'toast ' + (type || 'success');
  setTimeout(() => t.style.opacity = '0', 3000);
}
</script>
</body>
</html>"""


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Upload audio file for generation."""
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No filename"}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in (".mp3", ".wav"):
        return jsonify({"error": "Only .mp3 / .wav supported"}), 400

    uid = uuid.uuid4().hex[:8]
    save_path = OUTPUT_DIR / f"{uid}_input{ext}"
    file.save(str(save_path))
    return jsonify({"path": str(save_path.absolute()), "filename": file.filename})


# ═══════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="MaiGenerator Web Server")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--precision", type=str, default="float32")
    args = parser.parse_args()

    print("Loading model...")
    load_model(args.checkpoint, args.device, args.precision)

    print(f"\n🌐 Server: http://{args.host}:{args.port}")
    print(f"🎮 MajdataView: http://{args.host}:{args.port}/majdata")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
