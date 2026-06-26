"""
Cyclic adversarial training: train 5 epochs → validate with MaiMuriDX → penalize violations → repeat.

The adversarial penalty works by computing CE loss on generated (violated) token sequences
and subtracting it from the main loss, pushing the model away from invalid patterns.

Usage:
    python train_v2.py --epochs 20 --batch_size 4 --cycle 5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

_PROJ = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJ))
sys.path.insert(0, str(_PROJ / "third_party" / "MaiMuriDX"))

from model import MaiGenerator, BOS, EOS, PAD, DIV_MAP, DUR_TOKEN, AUDIO_FRAME_RATE
from tokenizer import tokens_to_maitext, DUR, SIM_BEG, SIM_END, HLD_ON, SLD_ON, HLD_TO_ID, SLD_BEG, SLD_END_TOKEN
from train import (
    MaiTrainingDataset, collate_fn, set_seed, lr_scheduler,
    DEFAULT_CONFIG, preprocess_audio,
)
from Tokenizer.MaiTrackTokenizer import MaiTrackTokenizer

# ═══════════════════════════════════════════════════════════════════════
# MaiMuriDX wrapper
# ═══════════════════════════════════════════════════════════════════════

def validate_with_maimuridx(simai_text: str) -> tuple[int, list[str]]:
    """Returns (violation_count, violation_types)."""
    from majparse import SimaiParser, NoteActionConverter
    from judge import JudgeManager, StaticMuriChecker
    from slides import init as init_slides
    init_slides()

    try:
        chart = SimaiParser.parse_simai_chart(simai_text, 0.0)
    except Exception:
        return 999, ["parse_error"]

    total = len(chart)
    if total == 0:
        return 0, []

    actions = NoteActionConverter.generate_action(chart)
    static = StaticMuriChecker.check(chart)
    judge = JudgeManager()
    judge.load_chart(chart, actions)
    while judge.note_pointer < total or len(judge.active_notes) > 0:
        judge.tick(1)

    types = [x.get("type", "?") for x in static] + \
            [x.get("type", "?") for x in judge.muri_record_list]
    return len(types), types


# ═══════════════════════════════════════════════════════════════════════
# Chart generation (same as inference.py but returns tokens only)
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def generate_chart_tokens(model, audio_tokens, bpm, difficulty, level, genre,
                          device, max_tokens=4096) -> list[int]:
    """Generate chart tokens. Engine-determined EOS (model never generates it)."""
    from inference import sample_token

    audio_t = audio_tokens.unsqueeze(0).to(device) if audio_tokens.dim() == 1 else audio_tokens.to(device)
    ml = model.audio_pos_embed.num_embeddings
    if audio_t.shape[1] > ml:
        audio_t = audio_t[:, :ml]

    T_aud = audio_t.shape[1]
    aud = model.audio_embed(audio_t)
    aud = aud + model.audio_pos_embed(torch.arange(T_aud, device=device).unsqueeze(0))
    if model.audio_downsample > 1:
        aud = aud.transpose(1, 2); aud = model.audio_down(aud); aud = aud.transpose(1, 2)
        T_aud = aud.shape[1]
    aud = model.dropout(aud)
    aud_pos = torch.arange(T_aud, device=device, dtype=torch.float32)
    for blk in model.audio_encoder:
        aud = blk(aud, positions=aud_pos)
    aud = model.enc_norm(aud)

    bpm_t = torch.tensor([[bpm]], device=device, dtype=torch.float32)
    diff_t = torch.tensor([[difficulty]], device=device)
    level_t = torch.tensor([[level]], device=device, dtype=torch.float32)
    genre_t = torch.tensor([[genre]], device=device)
    diff_vec = model.diff_embed(diff_t.squeeze(-1))

    cond = (model.bpm_proj(bpm_t).unsqueeze(1) +
            model.diff_embed(diff_t.squeeze(-1)).unsqueeze(1) +
            model.level_proj(level_t).unsqueeze(1) +
            model.genre_embed(genre_t.squeeze(-1)).unsqueeze(1))

    tokens = [BOS]
    div_value = 4.0
    pos_cache = [0.0]
    start_offset_beats = 2.0 * max(bpm, 30.0) / 60.0
    current_beat = 4.0 / div_value + start_offset_beats
    skip_beat = 0
    audio_sec = audio_t.shape[1] / 2 / AUDIO_FRAME_RATE
    max_sim, sim_state, sim_count, sim_seen = 2, 0, 0, 0
    hold_beats, slide_beats = 0.0, 0.0

    for _ in range(max_tokens):
        # ── Inject ongoing markers ──
        step_tokens = list(tokens)
        step = 4.0 / div_value
        if hold_beats > 0:
            step_tokens.append(HLD_ON); hold_beats -= step
        if slide_beats > 0:
            step_tokens.append(SLD_ON); slide_beats -= step

        tok_t = torch.tensor([step_tokens], device=device)
        emb = model.chart_embed(tok_t) + cond
        n_pos = len(step_tokens)
        chart_pos = torch.tensor([pos_cache + [pos_cache[-1]] * (n_pos - len(pos_cache))],
                                 device=device, dtype=torch.float32)

        x = emb
        for blk in model.chart_decoder:
            x = blk(x, enc_out=aud, self_positions=chart_pos, diff_emb=diff_vec)
        x = model.dec_norm(x)
        logits = model.output_head(x[:, -1:, :]).squeeze(0).squeeze(0)

        # Constraints
        logits[EOS] = float("-inf")
        chart_sec = current_beat * 60.0 / max(bpm, 30.0)
        if chart_sec >= audio_sec:
            tokens.append(EOS); break
        for t in {0, 1, 3, 4, 17} | set(range(220, 225)) | {229}:
            logits[t] = float("-inf")
        if sim_state == 1:
            for t in range(max_sim + 1, 32): logits[t] -= 100.0
        elif sim_state == 2 and sim_seen >= sim_count:
            logits[SIM_END] += 100.0

        next_tok = sample_token(logits, 0.8)
        tokens.append(next_tok)

        # ── Track hold/slide duration ──
        if skip_beat == 0 and next_tok not in (DUR_TOKEN, PAD, EOS):
            if len(tokens) >= 4 and tokens[-4] not in (DUR_TOKEN, PAD) and tokens[-3] == DUR_TOKEN:
                note_tok = tokens[-4]
                beat, subdiv = tokens[-2], max(next_tok, 1)
                if note_tok in HLD_TO_ID: hold_beats = beat / subdiv
                elif note_tok == SLD_END_TOKEN: slide_beats = beat / subdiv

        if next_tok == SIM_BEG: sim_state = 1
        elif sim_state == 1:
            sim_count = min(next_tok, max_sim); sim_seen = 0
            sim_state = 2 if sim_count > 0 else 0
        elif sim_state == 2:
            if next_tok == SIM_END: sim_state = 0
            else: sim_seen += 1

        bpm_v = max(bpm, 30.0)
        pos_cache.append(current_beat * 60.0 / bpm_v * AUDIO_FRAME_RATE / model.audio_downsample)

        if skip_beat > 0: skip_beat -= 1
        elif next_tok == DUR_TOKEN: skip_beat = 2
        elif next_tok != PAD:
            if next_tok in DIV_MAP: div_value = DIV_MAP[next_tok]
            current_beat += 4.0 / div_value

    return tokens


# ═══════════════════════════════════════════════════════════════════════
# Adversarial validation pass
# ═══════════════════════════════════════════════════════════════════════

def adversarial_pass(model, ds, cfg, device, n_samples=40):
    """Generate N charts, validate, return (clean_tokens, violated_tokens, stats)."""
    model.eval()
    clean = []
    violated = []
    violations = []

    samples = random.sample(list(ds), min(n_samples, len(ds)))

    for s in tqdm(samples, desc="  Validating", leave=False):
        try:
            at = torch.load(Path(cfg["cache_dir"]) / s["audio_file"], weights_only=True)
            bpm = float(s["bpm"]) if isinstance(s["bpm"], (int, float)) else float(s["bpm"][0])
            diff = int(s["difficulty"]) if isinstance(s["difficulty"], (int, float)) else int(s["difficulty"][0])
            lv = float(s["level_value"]) if isinstance(s["level_value"], (int, float)) else float(s["level_value"][0])
            gn = int(s["genre"]) if isinstance(s["genre"], (int, float)) else int(s["genre"][0])

            gen_tokens = generate_chart_tokens(model, at, bpm, diff, lv, gn, device)
            simai = f"&wholebpm={bpm}\n&inote_{diff+1}=\n{tokens_to_maitext(gen_tokens, bpm)}"
            n_v, v_types = validate_with_maimuridx(simai)

            violations.append(n_v)
            if n_v == 0:
                clean.append({"tokens": gen_tokens, "bpm": bpm, "diff": diff})
            else:
                violated.append({"tokens": gen_tokens, "bpm": bpm, "diff": diff, "violations": v_types})
        except Exception:
            violations.append(999)

    stats = {
        "clean": sum(1 for v in violations if v == 0),
        "total": len(violations),
        "avg_v": np.mean([v for v in violations if v < 999]) if violations else 0,
        "top_types": {},
    }
    for vi in violated:
        for t in vi.get("violations", []):
            stats["top_types"][t] = stats["top_types"].get(t, 0) + 1

    return clean, violated, stats


# ═══════════════════════════════════════════════════════════════════════
# Training with cyclic adversarial penalty
# ═══════════════════════════════════════════════════════════════════════

def train_epoch(model, loader, opt, sch, scaler, cfg, dev, dtype,
                violated_buffer: list, adv_weight: float):
    """Training epoch. If violated_buffer non-empty, apply adversarial penalty."""
    model.train()
    tl = 0.0; tt = 0; st = time.time()

    for step, batch in enumerate(tqdm(loader, desc=f"  Train")):
        a = batch["audio_tokens"].to(dev); c = batch["chart_tokens"].to(dev)
        bp = batch["bpm"].to(dev); df = batch["difficulty"].to(dev)
        lv = batch["level_value"].to(dev); gn = batch["genre"].to(dev)
        ci, ct = c[:, :-1], c[:, 1:]

        use_amp = cfg["dtype"] in ("float16", "bfloat16")
        with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
            logits = model(a, ci, bp, df, lv, gn)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                    ct.reshape(-1), ignore_index=PAD)
            loss = loss / cfg["grad_accum_steps"]

            # ── Adversarial penalty ──
            if adv_weight > 0 and violated_buffer and step % 50 == 0:
                vi = random.choice(violated_buffer)
                vt = vi["tokens"]
                if len(vt) >= 3:
                    bpm_v = torch.tensor([[vi["bpm"]]], device=dev, dtype=torch.float32)
                    diff_v = torch.tensor([[vi["diff"]]], device=dev)
                    gen_in = torch.tensor([vt[:-1]], device=dev)
                    gen_tgt = torch.tensor([vt[1:]], device=dev)

                    # Use a short audio window for efficiency
                    a_short = a[:1, :min(a.shape[1], 4000)]
                    with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                        p_logits = model(a_short, gen_in, bpm_v, diff_v,
                                         torch.tensor([[12.0]], device=dev, dtype=torch.float32),
                                         torch.tensor([[0]], device=dev))
                        penalty = F.cross_entropy(
                            p_logits.reshape(-1, p_logits.size(-1)),
                            gen_tgt.reshape(-1), ignore_index=PAD,
                        )
                    # SUBTRACT penalty → push model AWAY from violated patterns
                    loss = loss - adv_weight * penalty

        scaler.scale(loss).backward()
        if (step + 1) % cfg["grad_accum_steps"] == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()

        n = (ct != PAD).sum().item(); tl += loss.item() * cfg["grad_accum_steps"] * n; tt += n
        if step % cfg["log_interval"] == 0:
            print(f"  step={step:5d} loss={tl/max(1,tt):.4f} ppl={np.exp(tl/max(1,tt)):.1f} "
                  f"lr={sch.get_last_lr()[0]:.2e} tok/s={tt/max(1,time.time()-st):.0f}")
    return tl / max(1, tt)


@torch.no_grad()
def validate_epoch(model, loader, cfg, dev):
    model.eval(); tl = 0.0; tt = 0
    for batch in tqdm(loader, desc="  Val"):
        a = batch["audio_tokens"].to(dev); c = batch["chart_tokens"].to(dev)
        ci, ct = c[:, :-1], c[:, 1:]
        logits = model(a, ci, batch["bpm"].to(dev), batch["difficulty"].to(dev),
                        batch["level_value"].to(dev), batch["genre"].to(dev))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ct.reshape(-1), ignore_index=PAD)
        n = (ct != PAD).sum().item(); tl += loss.item() * n; tt += n
    return tl / max(1, tt)


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--cycle", type=int, default=5, help="Adversarial check every N epochs")
    parser.add_argument("--adv-weight", type=float, default=0.05, help="Penalty strength")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG.copy()
    cfg["max_epochs"] = args.epochs
    cfg["batch_size"] = args.batch_size
    cfg["cycle"] = args.cycle
    cfg["adv_weight"] = args.adv_weight

    set_seed(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg["dtype"]]
    print(f"Device: {dev}  dtype: {cfg['dtype']}  cycle={cfg['cycle']}  adv_weight={cfg['adv_weight']}")

    if dev.type == "cuda":
        torch.cuda.empty_cache()
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    Path(cfg["checkpoint_dir"]).mkdir(exist_ok=True)

    tr_ds = MaiTrainingDataset(cfg, "train", args.quick)
    vl_ds = MaiTrainingDataset(cfg, "val", args.quick)
    tr_ld = DataLoader(tr_ds, cfg["batch_size"], shuffle=True, collate_fn=collate_fn,
                       num_workers=cfg["num_workers"], pin_memory=True)
    vl_ld = DataLoader(vl_ds, cfg["batch_size"], collate_fn=collate_fn,
                       num_workers=cfg["num_workers"], pin_memory=True)
    print(f"Train: {len(tr_ds)}  Val: {len(vl_ds)}")

    model = MaiGenerator(
        d_model=cfg["d_model"], enc_layers=cfg["enc_layers"], dec_layers=cfg["dec_layers"],
        heads=cfg["heads"], d_ff=cfg["d_ff"], dropout=cfg["dropout"],
        audio_downsample=cfg["audio_downsample"],
        use_moe=cfg.get("use_moe", True), n_experts=cfg.get("n_experts", 6),
        moe_layers=cfg.get("moe_layers", None),
    ).to(dev)
    if cfg["grad_checkpoint"]:
        model._grad_ckpt = True

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Params: {n_params:.1f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                             weight_decay=cfg["weight_decay"], betas=(0.9, 0.95))
    steps = (len(tr_ld) // cfg["grad_accum_steps"]) * cfg["max_epochs"]
    sch = lr_scheduler(opt, cfg, steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg["dtype"] == "float16"))

    start_epoch = 1; best = float("inf")
    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer_state"])
        sch.load_state_dict(ck["scheduler_state"])
        scaler.load_state_dict(ck.get("scaler_state", {}))
        start_epoch = ck["epoch"] + 1
        best = ck.get("val_loss", float("inf"))
        print(f"Resumed from epoch {ck['epoch']}")

    violated_buffer = []
    adv_weight = 0.0  # no penalty until first adversarial pass

    for ep in range(start_epoch, cfg["max_epochs"] + 1):
        # ── Adversarial checkpoint ──
        if (ep - 1) % cfg["cycle"] == 0 and ep > 1:
            print(f"\n{'='*50}")
            print(f"🛡️  Adversarial check at epoch {ep-1}")
            print(f"{'='*50}")
            clean, violated, stats = adversarial_pass(model, vl_ds, cfg, dev, n_samples=40)
            print(f"  Clean: {stats['clean']}/{stats['total']}  avg violations: {stats['avg_v']:.1f}")
            if stats["top_types"]:
                print(f"  Top issues: {dict(sorted(stats['top_types'].items(), key=lambda x:-x[1])[:5])}")

            # Update buffer and enable penalty
            violated_buffer = violated
            adv_weight = cfg["adv_weight"] if violated_buffer else 0.0
            print(f"  Penalty buffer: {len(violated_buffer)} samples  weight={adv_weight}")

        # ── Train ──
        print(f"\n─── Epoch {ep}/{cfg['max_epochs']} ───")
        tl = train_epoch(model, tr_ld, opt, sch, scaler, cfg, dev, dtype, violated_buffer, adv_weight)
        vl = validate_epoch(model, vl_ld, cfg, dev)
        print(f"  Train loss={tl:.4f}  Val loss={vl:.4f}  ppl={np.exp(vl):.1f}")

        ck = {"epoch": ep, "model_state": model.state_dict(),
              "optimizer_state": opt.state_dict(), "scheduler_state": sch.state_dict(),
              "config": cfg, "train_loss": tl, "val_loss": vl}
        if ep % cfg["save_interval"] == 0:
            torch.save(ck, f"{cfg['checkpoint_dir']}/epoch_{ep:03d}.pt")
        if vl < best:
            best = vl
            torch.save(ck, f"{cfg['checkpoint_dir']}/best.pt")
            print(f"  ★ New best! val_loss={vl:.4f}")

    print(f"\nDone. Best val_loss={best:.4f}")


if __name__ == "__main__":
    main()
