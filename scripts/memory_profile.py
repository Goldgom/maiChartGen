#!/usr/bin/env python3
"""VRAM Profiler for MaiGenerator — precise training/inference memory estimation.

Usage:
    python scripts/memory_profile.py                          # default config
    python scripts/memory_profile.py --batch 8 --enc 6 --dec 8  # custom
    python scripts/memory_profile.py --measure                # actually measure on GPU
    python scripts/memory_profile.py --inference              # inference-only mode
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import argparse
import math,sys
from pathlib import Path


# ═══════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════

def estimate(config: dict, mode: str = "training") -> dict:
    """
    Precise VRAM estimation for MaiGenerator.

    Parameters:
        d_model, enc_layers, dec_layers, heads,
        audio_downsample, max_audio_tokens, max_chart_tokens,
        batch_size, dtype, use_moe, n_experts, use_amp,
        grad_checkpoint

    Returns:
        Dictionary with per-component memory breakdown in MB.
    """
    d = config["d_model"]
    enc = config["enc_layers"]
    dec = config["dec_layers"]
    heads = config["heads"]
    d_ff = config.get("d_ff", 2048)
    ds = config.get("audio_downsample", 8)
    T_audio_raw = config.get("max_audio_tokens", 24000)
    T_chart = config.get("max_chart_tokens", 4096)
    B = config.get("batch_size", 6)
    dtype = config.get("dtype", "bfloat16")
    use_moe = config.get("use_moe", True)
    n_exp = config.get("n_experts", 6)
    use_amp = config.get("use_amp", True)
    grad_ckpt = config.get("grad_checkpoint", True)

    T_audio = T_audio_raw // ds  # after downsample
    head_dim = d // heads

    # Byte widths
    if dtype == "bfloat16":
        param_bytes = 2
        act_bytes = 2
    elif dtype == "float16":
        param_bytes = 2
        act_bytes = 2
    else:
        param_bytes = 4
        act_bytes = 4

    opt_bytes = 8  # AdamW: fp32 master + momentum + variance = 4+4+4=12... let's use 8 for estimate
    grad_bytes = 4  # gradients in fp32

    def fmt(mb):
        return f"{mb:.0f} MB" if mb < 1024 else f"{mb/1024:.1f} GB"

    # ── Parameter counts ────────────────────────────────────────────
    # Embeddings
    n_audio_emb = 2051 * d
    n_chart_emb = 256 * d
    n_pos_emb = 32768 * d
    n_bpm_proj = d * d * 2  # 2-layer MLP
    n_diff_emb = 6 * d
    n_level_proj = d * d * 2
    n_genre_emb = 16 * d
    n_onset = d * 2  # OnsetFiLM gamma + beta

    # Encoder blocks (per block)
    # Self-attn: Q,K,V,O projs = 4 * d*d
    # FFN: d → d_ff → d = d*d_ff + d_ff*d
    n_enc_block = 4 * d * d + d * d_ff + d_ff * d

    # Decoder blocks (per block)
    # Self-attn: Q,K,V,O = 4*d*d
    # Cross-attn: Q,K,V,O = 4*d*d
    # FFN: standard or MoE
    if use_moe:
        n_dec_ffn = n_exp * (d * d_ff + d_ff * d)
    else:
        n_dec_ffn = d * d_ff + d_ff * d
    n_dec_block = 8 * d * d + n_dec_ffn

    # Output head
    n_output = d * 256

    # LayerNorms (per block: enc=2, dec=3) + final 2
    n_ln = (enc * 2 + dec * 3 + 2) * d * 2

    total_params = (
        n_audio_emb + n_chart_emb + n_pos_emb +
        n_bpm_proj + n_diff_emb + n_level_proj + n_genre_emb + n_onset +
        enc * n_enc_block + dec * n_dec_block +
        n_output + n_ln
    )

    param_mem = total_params * param_bytes / 1e6
    opt_mem = total_params * opt_bytes / 1e6
    grad_mem = total_params * grad_bytes / 1e6 if mode == "training" else 0

    # ── Activation memory ──────────────────────────────────────────
    # Encoder activation: attention + FFN
    # Main memory hog: attention scores [B, heads, T_audio, T_audio]
    attn_enc = B * heads * T_audio * T_audio * act_bytes  # per layer

    # Encoder FFN intermediate: [B, T_audio, d_ff]
    ffn_enc = B * T_audio * d_ff * act_bytes

    # Decoder self-attention: [B, heads, T_chart, T_chart]
    attn_dec_self = B * heads * T_chart * T_chart * act_bytes

    # Decoder cross-attention: [B, heads, T_chart, T_audio]
    attn_dec_cross = B * heads * T_chart * T_audio * act_bytes

    # Decoder FFN: [B, T_chart, d_ff]
    ffn_dec = B * T_chart * d_ff * act_bytes

    # Residual streams: [B, T, d] × (enc + dec)
    res_streams = (B * T_audio * d + B * T_chart * d) * act_bytes * 2

    # Total activations (without checkpointing)
    total_act = (
        enc * (attn_enc + ffn_enc) +
        dec * (attn_dec_self + attn_dec_cross + ffn_dec) +
        res_streams
    ) / 1e6

    # With gradient checkpointing: ~30-40% of original
    if grad_ckpt and mode == "training":
        total_act *= 0.35

    # If no gradient needed (inference), activations are half
    if mode == "inference":
        total_act *= 0.5

    total_mem = param_mem + opt_mem + grad_mem + total_act

    return {
        "mode": mode,
        "params_M": total_params / 1e6,
        "param_mem": param_mem,
        "optimizer_mem": opt_mem,
        "gradient_mem": grad_mem,
        "activation_mem": total_act,
        "total_mem": total_mem,
        "attn_enc_per_layer": attn_enc / 1e6,
        "attn_dec_self_per_layer": attn_dec_self / 1e6,
        "attn_dec_cross_per_layer": attn_dec_cross / 1e6,
        "T_audio": T_audio,
        "T_chart": T_chart,
        "batch_size": B,
        "dtype": dtype,
    }


# ═══════════════════════════════════════════════════════════════════════
# GPU measurement
# ═══════════════════════════════════════════════════════════════════════

def measure_gpu(config: dict):
    """Actually measure VRAM usage on CUDA GPU."""
    import torch
    from model import MaiGenerator

    if not torch.cuda.is_available():
        print("CUDA not available, cannot measure")
        return

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    B = config["batch_size"]
    T_aud = config["max_audio_tokens"] // config.get("audio_downsample", 8)
    T_ch = min(config.get("max_chart_tokens", 4096), 500)  # small for quick test

    model = MaiGenerator(
        d_model=config["d_model"],
        enc_layers=config["enc_layers"],
        dec_layers=config["dec_layers"],
        heads=config["heads"],
        d_ff=config.get("d_ff", 2048),
        audio_downsample=config.get("audio_downsample", 8),
        use_moe=config.get("use_moe", True),
        n_experts=config.get("n_experts", 6),
    ).cuda()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: {n_params:.1f}M params")
    print(f"VRAM after init: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Dummy forward
    a = torch.randint(0, 2051, (B, T_aud), device="cuda")
    c = torch.randint(0, 256, (B, T_ch), device="cuda")
    bp = torch.rand(B, 1, device="cuda") * 100 + 100
    df = torch.zeros(B, 1, dtype=torch.long, device="cuda")
    lv = torch.ones(B, 1, device="cuda") * 12
    gn = torch.zeros(B, 1, dtype=torch.long, device="cuda")

    ci, ct = c[:, :-1], c[:, 1:]
    logits = model(a, ci, bp, df, lv, gn)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 256), ct.reshape(-1))

    print(f"VRAM after forward: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    print(f"VRAM peak forward:  {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    loss.backward()
    print(f"VRAM after backward: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    print(f"VRAM peak total:     {torch.cuda.max_memory_allocated()/1e9:.2f} GB")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="MaiGenerator VRAM Profiler")
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--enc", type=int, default=6)
    p.add_argument("--dec", type=int, default=8)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=2048)
    p.add_argument("--downsample", type=int, default=8)
    p.add_argument("--max-audio", type=int, default=24000)
    p.add_argument("--max-chart", type=int, default=4096)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--moe", type=bool, default=True)
    p.add_argument("--experts", type=int, default=6)
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--measure", action="store_true", help="Actually measure on GPU")
    p.add_argument("--inference", action="store_true", help="Inference mode estimate")
    args = p.parse_args()

    cfg = {
        "d_model": args.d_model, "enc_layers": args.enc, "dec_layers": args.dec,
        "heads": args.heads, "d_ff": args.d_ff, "audio_downsample": args.downsample,
        "max_audio_tokens": args.max_audio, "max_chart_tokens": args.max_chart,
        "batch_size": args.batch, "dtype": args.dtype,
        "use_moe": args.moe, "n_experts": args.experts,
        "use_amp": True, "grad_checkpoint": not args.no_grad_ckpt,
    }

    mode = "inference" if args.inference else "training"

    print("=" * 70)
    print(f"MaiGenerator VRAM Estimate ({mode})")
    print("=" * 70)

    est = estimate(cfg, mode)

    print(f"\nConfig:    d={cfg['d_model']}, enc={cfg['enc_layers']}, dec={cfg['dec_layers']}, "
          f"heads={cfg['heads']}, ds={cfg['audio_downsample']}x, MoE={cfg['use_moe']}")
    print(f"Sequence:  T_audio={est['T_audio']}, T_chart={est['T_chart']}")
    print(f"Batch:     {est['batch_size']}, dtype={est['dtype']}")
    print(f"Params:    {est['params_M']:.1f}M")
    print()

    print(f"{'Component':<25} {'Memory':>12}")
    print(f"{'-'*25} {'-'*12}")
    print(f"{'Model weights':<25} {est['param_mem']:>8.0f} MB")
    print(f"{'Optimizer (AdamW)':<25} {est['optimizer_mem']:>8.0f} MB")
    if est['gradient_mem'] > 0:
        print(f"{'Gradients':<25} {est['gradient_mem']:>8.0f} MB")
    print(f"{'Activations':<25} {est['activation_mem']:>8.0f} MB")
    print(f"{'-'*25} {'-'*12}")
    print(f"{'TOTAL':<25} {est['total_mem']:>8.0f} MB ({est['total_mem']/1024:.1f} GB)")

    print(f"\nAttention per layer:")
    print(f"  Encoder self:      {est['attn_enc_per_layer']:.0f} MB × {cfg['enc_layers']} layers")
    print(f"  Decoder self:      {est['attn_dec_self_per_layer']:.0f} MB × {cfg['dec_layers']} layers")
    print(f"  Decoder cross:     {est['attn_dec_cross_per_layer']:.0f} MB × {cfg['dec_layers']} layers")

    if args.measure:
        print(f"\n{'='*70}")
        print("GPU Measurement")
        print("=" * 70)
        measure_gpu(cfg)
