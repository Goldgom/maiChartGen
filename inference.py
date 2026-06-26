"""
Inference script for MaiGenerator — generate maimai charts from audio.

Usage:
    python inference.py --checkpoint checkpoints/best.pt --audio datasets/10/track.mp3
    python inference.py --checkpoint checkpoints/best.pt --song-id 10
    python inference.py --checkpoint checkpoints/best.pt --audio track.mp3 --bpm 173 --diff MASTER --level 12.4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tqdm import tqdm

from model import MaiGenerator, BOS, EOS, DIV_MAP, DUR_TOKEN, AUDIO_FRAME_RATE
from Tokenizer.MaiTrackTokenizer import MaiTrackTokenizer
from tokenizer import MaiChartTokenizer, build_metadata_header, PAD, SEP, MASK, token_name, tokens_to_maitext, SIM_BEG, SIM_END, HLD_ON, SLD_ON, HLD_TO_ID, SLD_BEG, SLD_END_TOKEN
from mai_parser import Difficulty, parse_maidata_file


def sample_token(logits: torch.Tensor, temperature: float = 0.8,
                 top_k: int = 50, top_p: float = 0.95) -> int:
    """Sample a token with temperature, top-k, top-p."""
    logits = logits / max(temperature, 1e-8)
    logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)

    if top_k > 0:
        k = min(top_k, logits.size(-1))
        min_val = torch.topk(logits, k).values[-1]
        logits[logits < min_val] = float("-inf")

    if top_p < 1.0:
        sorted_l, sorted_i = torch.sort(logits, descending=True)
        cum = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
        mask = cum > top_p
        mask[1:] = mask[:-1].clone()
        mask[0] = False
        sorted_l[mask] = float("-inf")
        logits = sorted_l.scatter(0, sorted_i, sorted_l)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).item()


@torch.no_grad()
def generate_chart(
    model: MaiGenerator,
    audio_tokens: torch.Tensor,
    bpm: float,
    difficulty: int,
    level_value: float,
    genre: int = 0,
    max_tokens: int = 4096,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    eos_suppress: float = 1.5,
) -> list[int]:
    """
    Autoregressive chart generation from audio.

    Args:
        model: Trained MaiGenerator.
        audio_tokens: [1, T_aud] — EnCodec tokens.
        bpm: BPM value.
        difficulty: 0=BASIC..4=ReMASTER.
        level_value: e.g. 12.4.
        genre: Genre index.
        max_tokens: Max tokens to generate.
        temperature: Sampling temperature.
        top_k: Top-K filter.
        top_p: Nucleus filter.

    Returns:
        List of chart token IDs (including BOS, metadata header, and EOS).
    """
    model.eval()
    device = next(model.parameters()).device

    if audio_tokens.dim() == 1:
        audio_tokens = audio_tokens.unsqueeze(0)
    audio_tokens = audio_tokens.to(device)

    # ── Encode audio (once) ──
    max_len = model.audio_pos_embed.num_embeddings  # 32768
    if audio_tokens.shape[1] > max_len:
        audio_tokens = audio_tokens[:, :max_len]
    T_aud = audio_tokens.shape[1]
    aud = model.audio_embed(audio_tokens)
    aud = aud + model.audio_pos_embed(
        torch.arange(T_aud, device=device).unsqueeze(0))

    # Downsample audio (same as training forward)
    if model.audio_downsample > 1:
        aud = aud.transpose(1, 2)
        aud = model.audio_down(aud)
        aud = aud.transpose(1, 2)
        T_aud = aud.shape[1]

    aud = model.dropout(aud)
    aud_pos = torch.arange(T_aud, device=device, dtype=torch.float32)
    for blk in model.audio_encoder:
        aud = blk(aud, positions=aud_pos)
    aud = model.enc_norm(aud)

    # ── Conditions ──
    bpm_t = torch.tensor([[bpm]], device=device, dtype=torch.float32)
    diff_t = torch.tensor([[difficulty]], device=device)
    level_t = torch.tensor([[level_value]], device=device, dtype=torch.float32)
    genre_t = torch.tensor([[genre]], device=device)

    cond = (model.bpm_proj(bpm_t).unsqueeze(1) +
            model.diff_embed(diff_t.squeeze(-1)).unsqueeze(1) +
            model.level_proj(level_t).unsqueeze(1) +
            model.genre_embed(genre_t.squeeze(-1)).unsqueeze(1))

    # ── Autoregressive loop ──
    tokens = [BOS]
    diff_vec = model.diff_embed(diff_t.squeeze(-1))  # [1, d_model]
    div_value = 4.0
    # BOS: position=0, advances 1 beat. Add 2s offset for chart start.
    start_offset_beats = 2.0 * max(bpm, 30.0) / 60.0  # 2 seconds → beats
    pos_cache = [0.0]
    current_beat = 4.0 / div_value + start_offset_beats
    skip_beat = 0

    # Audio duration: account for 2-layer RVQ interleaving
    audio_sec = audio_tokens.shape[1] / 2 / AUDIO_FRAME_RATE

    # SIM tracking: limit simultaneous notes (max 2 for all difficulties)
    max_sim = 2
    sim_state = 0
    sim_count = 0
    sim_seen = 0

    # Hold/Slide tracking: auto-inject HLD_ON/SLD_ON for context
    hold_beats = 0.0
    slide_beats = 0.0

    pbar = tqdm(total=max_tokens, desc="Generating", unit="tok")
    for _ in range(max_tokens):
        # ── Inject ongoing markers into context ──
        step_tokens = list(tokens)
        step = 4.0 / div_value
        if hold_beats > 0:
            step_tokens.append(HLD_ON)
            hold_beats -= step
        if slide_beats > 0:
            step_tokens.append(SLD_ON)
            slide_beats -= step

        tok_t = torch.tensor([step_tokens], device=device)
        emb = model.chart_embed(tok_t) + cond
        n_pos = len(step_tokens)
        chart_pos = torch.tensor([pos_cache + [pos_cache[-1]] * (n_pos - len(pos_cache))],
                                 device=device, dtype=torch.float32)

        x = emb
        for blk in model.chart_decoder:
            x = blk(x, enc_out=aud, self_positions=chart_pos,
                     diff_emb=diff_vec)
        x = model.dec_norm(x)

        logits = model.output_head(x[:, -1:, :]).squeeze(0).squeeze(0)

        # ── Constraints ──
        # Model NEVER generates EOS — inference engine decides when to end.
        logits[EOS] = float("-inf")

        # Break when chart exceeds audio duration
        chart_sec = current_beat * 60.0 / max(bpm, 30.0)
        if chart_sec >= audio_sec:
            pbar.update(1); pbar.set_postfix(tokens=len(tokens)+1, sec=f"{chart_sec:.0f}", end="engine")
            tokens.append(EOS)
            break

        # ── Suppress meta/control tokens (but NOT HLD_ON/SLD_ON — engine injects) ──
        _META = {PAD, BOS, SEP, MASK, 17} | set(range(220, 225)) | {229}
        for t in _META:
            logits[t] = float("-inf")
        if sim_state == 1:
            for t in range(max_sim + 1, 32):
                logits[t] -= 100.0
        elif sim_state == 2 and sim_seen >= sim_count:
            logits[SIM_END] += 100.0

        next_tok = sample_token(logits, temperature, top_k, top_p)
        tokens.append(next_tok)

        # ── Track hold/slide duration (detect DUR sequence end) ──
        # Pattern: HLD_n / SLD_END → DUR → beat → subdiv
        if skip_beat == 0 and next_tok != DUR_TOKEN and next_tok != PAD and next_tok != EOS:
            if len(tokens) >= 4 and tokens[-4] not in (DUR_TOKEN, PAD) and tokens[-3] == DUR_TOKEN:
                note_tok = tokens[-4]
                beat = tokens[-2]
                subdiv = max(next_tok, 1)
                if note_tok in HLD_TO_ID:
                    hold_beats = beat / subdiv
                elif note_tok == SLD_END_TOKEN:
                    # Find original SLD_BEG to get actual slide duration
                    slide_beats = beat / subdiv
        if next_tok == SIM_BEG:
            sim_state = 1
        elif sim_state == 1:
            sim_count = min(next_tok, max_sim)
            sim_seen = 0
            sim_state = 2 if sim_count > 0 else 0
        elif sim_state == 2:
            if next_tok == SIM_END:
                sim_state = 0
            else:
                sim_seen += 1

        # ── Record position BEFORE advancing beat (matches training order) ──
        bpm_v = max(bpm, 30.0)
        time_sec = current_beat * 60.0 / bpm_v
        pos_cache.append(time_sec * AUDIO_FRAME_RATE / model.audio_downsample)

        # ── Advance beat ──
        if skip_beat > 0:
            skip_beat -= 1
        elif next_tok == DUR_TOKEN:
            skip_beat = 2
        elif next_tok in (230, 231):
            pass  # HLD_ON, SLD_ON informational, don't advance beat
        elif next_tok != PAD:
            if next_tok in DIV_MAP:
                div_value = DIV_MAP[next_tok]
            current_beat += 4.0 / div_value

        pbar.update(1)
        if len(tokens) % 200 == 0:
            pbar.set_postfix(tokens=len(tokens), beat=f"{current_beat:.0f}", sec=f"{chart_sec:.0f}", div=f"{div_value}")
    pbar.close()

    return tokens


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

DIFF_MAP = {"BASIC": 0, "ADVANCED": 1, "EXPERT": 2, "MASTER": 3, "REMASTER": 4}


def main():
    parser = argparse.ArgumentParser(description="Generate maimai chart from audio")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--audio", type=str, default=None,
                        help="Path to audio file (mp3/wav)")
    parser.add_argument("--song-id", type=str, default=None,
                        help="Song ID in datasets/ (uses datasets/<id>/track.mp3)")
    parser.add_argument("--bpm", type=float, default=None,
                        help="BPM (auto-detect from maidata.txt if --song-id)")
    parser.add_argument("--diff", type=str, default="MASTER",
                        choices=list(DIFF_MAP.keys()))
    parser.add_argument("--level", type=float, default=12.0,
                        help="Target level value")
    parser.add_argument("--genre", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--eos-suppress", type=float, default=1.5,
                        help="Subtract from EOS logit (0=off)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for generated maidata.txt")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load model ──
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model = MaiGenerator(
        d_model=config.get("d_model", 512),
        enc_layers=config.get("enc_layers", 6),
        dec_layers=config.get("dec_layers", 8),
        heads=config.get("heads", 8),
        d_ff=config.get("d_ff", 2048),
        use_moe=config.get("use_moe", True),
        n_experts=config.get("n_experts", 6),
        moe_layers=config.get("moe_layers", None),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Model loaded (epoch {ckpt.get('epoch', '?')})")

    # ── Load / tokenize audio ──
    audio_tok = MaiTrackTokenizer(n_layers=2, device=str(device))

    if args.song_id:
        audio_path = Path("datasets") / args.song_id / "track.mp3"
        if not audio_path.exists():
            print(f"ERROR: {audio_path} not found")
            return
        print(f"Audio: {audio_path}")
        audio_tokens = audio_tok.encode(str(audio_path), add_bos=False, add_eos=False)

        # Auto-detect BPM from maidata
        if args.bpm is None:
            mdata = Path("datasets") / args.song_id / "maidata.txt"
            if mdata.exists():
                song = parse_maidata_file(str(mdata))
                bpm = song.bpm if song.bpm > 0 else 150.0
                print(f"Auto-detected BPM: {bpm}")
            else:
                bpm = 150.0
        else:
            bpm = args.bpm
    elif args.audio:
        print(f"Audio: {args.audio}")
        audio_tokens = audio_tok.encode(args.audio, add_bos=False, add_eos=False)
        bpm = args.bpm or 150.0
    else:
        print("ERROR: need --audio or --song-id")
        return

    print(f"Audio tokens: {len(audio_tokens)}")

    # ── Generate ──
    difficulty = DIFF_MAP[args.diff.upper()]
    print(f"Params: BPM={bpm}, Diff={args.diff}({difficulty}), Level={args.level}")
    print(f"Generating (max {args.max_tokens} tokens)...")

    audio_t = torch.tensor([audio_tokens], dtype=torch.long)
    chart_tokens = generate_chart(
        model, audio_t, bpm=bpm, difficulty=difficulty,
        level_value=args.level, genre=args.genre,
        max_tokens=args.max_tokens,
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
        eos_suppress=args.eos_suppress,
    )

    print(f"Generated {len(chart_tokens)} tokens")

    # ── Decode to human-readable ──
    chart_tok = MaiChartTokenizer()
    print(f"\nTokens: {chart_tok.tokens_to_str(chart_tokens, 60)}")

    # Decode to chart
    decoded = chart_tok.decode(chart_tokens)
    print(f"\nChart stats: TAP={decoded.tap_count} HOLD={decoded.hold_count} "
          f"SLIDE={decoded.slide_count} BREAK={decoded.break_count} "
          f"TOUCH={decoded.touch_count} TOTAL={decoded.note_count}")

    # ── Save ──
    if args.output:
        out_path = Path(args.output)
        # Convert tokens → proper maidata chart text
        chart_text = tokens_to_maitext(chart_tokens, bpm)
        lines = [f"&title=Generated Chart",
                 f"&wholebpm={bpm}",
                 f"&artist=MaiGenerator",
                 f"&lv_{difficulty+1}={args.level}",
                 f"&inote_{difficulty+1}="]
        lines.append(chart_text)
        out_path.write_text("\n".join(lines).rstrip("\n"), encoding="utf-8")
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
