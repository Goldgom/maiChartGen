"""
Adversarial training mode — penalize model for generating invalid chart configs.

Approach: after each validation epoch, generate charts for a subset of songs,
run MaiMuriDX, and apply a violation penalty on the next training epoch.

The penalty works by computing token-level blame: for each violation reported
by MaiMuriDX (MulitTouch, Overlap, TapOnSlide, etc.), we identify the tokens
involved and add a penalty loss that pushes the model away from those choices.

Usage:
    python scripts/train_adversarial.py --epochs 20 --batch_size 4 --resume checkpoints/best.pt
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

_PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJ))
sys.path.insert(0, str(_PROJ / "third_party" / "MaiMuriDX"))

from model import MaiGenerator, BOS, EOS, PAD, DIV_MAP, DUR_TOKEN, AUDIO_FRAME_RATE, is_timeline_token
from tokenizer import tokens_to_maitext, DUR, ID_TO_TAP, ID_TO_HLD, ID_TO_BRK, ID_TO_SLD, SLD_BEG, SLD_END_TOKEN, SIM_BEG, SIM_END
from train import (
    MaiTrainingDataset, collate_fn, set_seed, lr_scheduler,
    DEFAULT_CONFIG, preprocess_audio,
)
from Tokenizer.MaiTrackTokenizer import MaiTrackTokenizer


# ═══════════════════════════════════════════════════════════════════════
# MaiMuriDX wrapper
# ═══════════════════════════════════════════════════════════════════════

def validate_chart_simai(simai_text: str) -> dict:
    """Returns {"static": [...], "dynamic": [...], "total_notes": int}."""
    from majparse import SimaiParser, NoteActionConverter
    from judge import JudgeManager, StaticMuriChecker
    from slides import init as init_slides
    init_slides()

    try:
        chart = SimaiParser.parse_simai_chart(simai_text, 0.0)
    except Exception as e:
        return {"static": [], "dynamic": [], "total_notes": 0, "parse_error": str(e)}

    total = len(chart)
    if total == 0:
        return {"static": [], "dynamic": [], "total_notes": 0}

    actions = NoteActionConverter.generate_action(chart)
    static_r = StaticMuriChecker.check(chart)
    judge = JudgeManager()
    judge.load_chart(chart, actions)
    while judge.note_pointer < total or len(judge.active_notes) > 0:
        judge.tick(1)

    return {"static": static_r, "dynamic": judge.muri_record_list, "total_notes": total}


# ═══════════════════════════════════════════════════════════════════════
# Token → simai position tracker (maps violations to tokens)
# ═══════════════════════════════════════════════════════════════════════

def build_token_position_map(tokens: list[int], bpm: float) -> list[dict]:
    """Build mapping: token_index → {simai_char_offset, note_type, position}.
    Returns a list parallel to tokens, each entry describing what that token produced."""
    from tokenizer import MaiChartTokenizer
    tok = MaiChartTokenizer()

    mapping = []
    i = 0
    simai_offset = 0  # rough character offset in the simai output
    current_div = 4

    while i < len(tokens):
        t = tokens[i]
        info = {"token_idx": i, "token_id": t, "simai_start": simai_offset, "note_group": None}

        if t == BOS:
            info["role"] = "BOS"
            simai_offset += 0
            i += 1
        elif t == EOS:
            info["role"] = "EOS"
            simai_offset += 1
            i += 1
            break
        elif t in DIV_MAP:
            info["role"] = "DIV"
            info["div_value"] = DIV_MAP[t]
            current_div = DIV_MAP[t]
            simai_offset += len(f"{{{current_div}}}")
            i += 1
        elif t == DUR:
            info["role"] = "DUR"
            info["dur_beat"] = tokens[i + 1] if i + 1 < len(tokens) else 0
            info["dur_subdiv"] = tokens[i + 2] if i + 2 < len(tokens) else 1
            simai_offset += len(f"[{info['dur_beat']}:{info['dur_subdiv']}]")
            i += 3
            # Back-fill the DUR params
            for j in range(1, 3):
                if i - 3 + j < len(tokens):
                    mapping.append({"token_idx": i - 3 + j, "role": "DUR_PARAM", "simai_start": simai_offset})
        elif t in ID_TO_TAP:
            info["role"] = "TAP"
            info["position"] = ID_TO_TAP[t]
            simai_offset += len(f"{info['position']},")
            i += 1
        elif t in ID_TO_HLD:
            info["role"] = "HLD_START"
            info["position"] = ID_TO_HLD[t]
            # Next tokens should be DUR beat subdiv
            simai_offset += len(f"{info['position']}h")
            i += 1
        elif t in ID_TO_BRK:
            info["role"] = "BRK"
            info["position"] = ID_TO_BRK[t]
            simai_offset += len(f"{info['position']}b,")
            i += 1
        elif t in ID_TO_SLD:
            info["role"] = "SLD_WAYPOINT"
            info["position"] = ID_TO_SLD[t]
            simai_offset += len(f">{info['position']}")
            i += 1
        elif t == SLD_BEG:
            info["role"] = "SLD_BEG"
            n_pts = tokens[i + 1] if i + 1 < len(tokens) else 0
            info["slide_points"] = n_pts
            simai_offset += 1
            i += 2  # skip SLD_BEG + count
        elif t == SLD_END_TOKEN:
            info["role"] = "SLD_END"
            simai_offset += 0
            i += 1
        elif t == SIM_BEG:
            info["role"] = "SIM_BEG"
            simai_offset += 0
            i += 1
        elif t == SIM_END:
            info["role"] = "SIM_END"
            simai_offset += 0
            i += 1
        elif t == PAD:
            info["role"] = "PAD"
            i += 1
        else:
            info["role"] = f"UNKNOWN({t})"
            simai_offset += 1
            i += 1

        mapping.append(info)

    return mapping


# ═══════════════════════════════════════════════════════════════════════
# Adversarial training
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def generate_one(model, audio_tokens, bpm, difficulty, level, genre, device, max_tokens=4096):
    """Generate a single chart. Returns (tokens, simai_text, simai_raw)."""
    from inference import sample_token

    audio_t = audio_tokens.unsqueeze(0).to(device) if audio_tokens.dim() == 1 else audio_tokens.to(device)
    if audio_t.shape[1] > model.audio_pos_embed.num_embeddings:
        audio_t = audio_t[:, :model.audio_pos_embed.num_embeddings]

    T_aud = audio_t.shape[1]
    aud = model.audio_embed(audio_t)
    aud = aud + model.audio_pos_embed(torch.arange(T_aud, device=device).unsqueeze(0))
    if model.audio_downsample > 1:
        aud = aud.transpose(1, 2); aud = model.audio_down(aud); aud = aud.transpose(1, 2)
        T_aud = aud.shape[1]
    aud = model.dropout(aud)
    for blk in model.audio_encoder:
        aud = blk(aud, positions=torch.arange(T_aud, device=device, dtype=torch.float32))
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
    current_beat = 0.0
    skip_beat = 0
    sim_state = 0
    slide_group_active = False
<<<<<<< HEAD
    # Audio duration in SECONDS (correct for 2-layer RVQ)
    audio_sec = audio_t.shape[1] / 2 / AUDIO_FRAME_RATE

    for _ in range(max_tokens):
        tok_t = torch.tensor([tokens], device=device)
        emb = model.chart_embed(tok_t) + cond
        chart_pos = torch.tensor([pos_cache], device=device, dtype=torch.float32)

        x = emb
        for blk in model.chart_decoder:
            x = blk(x, enc_out=aud, self_positions=chart_pos, diff_emb=diff_vec)
        x = model.dec_norm(x)
        logits = model.output_head(x[:, -1:, :]).squeeze(0).squeeze(0)

        # EOS control based on chart TIME vs audio TIME
        chart_sec = current_beat * 60.0 / max(bpm, 30.0)
        if chart_sec < audio_sec * 0.7:
            logits[EOS] = float("-inf")          # first 70%: absolute block
        elif chart_sec < audio_sec:
            logits[EOS] -= 30                     # 70-100%: mild suppress
        else:
            logits[EOS] += 100.0                  # past end: force EOS

        next_tok = sample_token(logits, 0.8)
        tokens.append(next_tok)

=======
    # Audio duration in SECONDS (correct for 2-layer RVQ)
    audio_sec = audio_t.shape[1] / 2 / AUDIO_FRAME_RATE

    for _ in range(max_tokens):
        tok_t = torch.tensor([tokens], device=device)
        emb = model.chart_embed(tok_t) + cond
        chart_pos = torch.tensor([pos_cache], device=device, dtype=torch.float32)

        x = emb
        for blk in model.chart_decoder:
            x = blk(x, enc_out=aud, self_positions=chart_pos, diff_emb=diff_vec)
        x = model.dec_norm(x)
        logits = model.output_head(x[:, -1:, :]).squeeze(0).squeeze(0)

        # EOS control based on chart TIME vs audio TIME
        chart_sec = current_beat * 60.0 / max(bpm, 30.0)
        if chart_sec < audio_sec * 0.7:
            logits[EOS] = float("-inf")          # first 70%: absolute block
        elif chart_sec < audio_sec:
            logits[EOS] -= 30                     # 70-100%: mild suppress
        else:
            logits[EOS] += 100.0                  # past end: force EOS

        next_tok = sample_token(logits, 0.8)
        tokens.append(next_tok)

>>>>>>> 9d7965c (6)
        if next_tok == EOS:
            break
        in_sim_body = sim_state != 0
        in_slide_body = slide_group_active and next_tok != SLD_BEG
        if skip_beat > 0:
            skip_beat -= 1
        elif next_tok == DUR_TOKEN:
<<<<<<< HEAD
            skip_beat = 2
=======
            skip_beat = 2
>>>>>>> 9d7965c (6)
        elif next_tok in DIV_MAP:
            div_value = DIV_MAP[next_tok]
        elif is_timeline_token(torch.tensor(next_tok, device=device)) and not in_sim_body and not in_slide_body:
            current_beat += 4.0 / div_value
        if next_tok == SLD_BEG:
            slide_group_active = True
        elif next_tok == SLD_END_TOKEN:
            slide_group_active = False
        if next_tok == SIM_BEG:
            sim_state = 1
        elif sim_state == 1:
            sim_state = 2
        elif sim_state == 2 and next_tok == SIM_END:
            sim_state = 0

        bpm_v = max(bpm, 30.0)
<<<<<<< HEAD
        pos_cache.append(current_beat * 60.0 / bpm_v * AUDIO_FRAME_RATE / model.audio_downsample)

    chart_text = tokens_to_maitext(tokens, bpm)
    simai_raw = f"&wholebpm={bpm}\n&inote_{difficulty+1}=\n{chart_text}"
    return tokens, chart_text, simai_raw


def adversarial_epoch(model, loader, opt, sch, scaler, cfg, epoch, dev, dtype):
    """Training epoch with periodic adversarial penalty."""
    model.train()
    tl = 0.0; tt = 0; st = time.time()
    adv_interval = max(1, len(loader) // 4)  # validate 4 times per epoch

    for step, batch in enumerate(tqdm(loader, desc=f"Epoch {epoch}")):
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

        # ── Adversarial penalty (periodic) ──
        if step > 0 and step % adv_interval == 0 and cfg.get("adv_penalty_weight", 0.1) > 0:
            # Generate one chart from a sample in this batch
            idx = random.randint(0, a.shape[0] - 1)
            try:
                gen_tokens, simai_text, _ = generate_one(
                    model, a[idx:idx+1],
                    bpm=bp[idx].item(), difficulty=df[idx].item(),
                    level=lv[idx].item(), genre=gn[idx].item(),
                    device=dev, max_tokens=4096,
                )
                v = validate_chart_simai(simai_text)
                n_v = len(v["static"]) + len(v["dynamic"])

                if n_v > 0:
                    # Penalty: push model away from generating violation patterns
                    # We do this by computing CE on the generated (bad) tokens
                    # and subtracting it from the loss → model learns to avoid
                    gen_t = torch.tensor([gen_tokens[1:]], device=dev)  # skip BOS
                    if gen_t.shape[1] > 0:
                        gen_in = torch.tensor([gen_tokens[:-1]], device=dev)
                        with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                            gen_logits = model(a[idx:idx+1, :min(a.shape[1], 4000)],
                                               gen_in, bp[idx:idx+1], df[idx:idx+1],
                                               lv[idx:idx+1], gn[idx:idx+1])
                            penalty = F.cross_entropy(
                                gen_logits.reshape(-1, gen_logits.size(-1)),
                                gen_t.reshape(-1), ignore_index=PAD,
                            )
                        adv_weight = cfg["adv_penalty_weight"] * min(n_v, 20)
                        loss = loss - adv_weight * penalty  # negative → push away
            except Exception as e:
                pass  # skip adversarial step on error

        scaler.scale(loss).backward()
        if (step + 1) % cfg["grad_accum_steps"] == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()

        n = (ct != PAD).sum().item()
        tl += loss.item() * cfg["grad_accum_steps"] * n; tt += n
        if step % cfg["log_interval"] == 0:
            print(f"  step={step:5d} loss={tl/max(1,tt):.4f} ppl={np.exp(tl/max(1,tt)):.1f} "
                  f"lr={sch.get_last_lr()[0]:.2e} tok/s={tt/max(1,time.time()-st):.0f}")
    return tl / max(1, tt)


@torch.no_grad()
def validate(model, loader, cfg, dev):
    model.eval(); tl = 0.0; tt = 0
    for batch in tqdm(loader, desc="Validating"):
        a = batch["audio_tokens"].to(dev); c = batch["chart_tokens"].to(dev)
        ci, ct = c[:, :-1], c[:, 1:]
        logits = model(a, ci, batch["bpm"].to(dev), batch["difficulty"].to(dev),
                        batch["level_value"].to(dev), batch["genre"].to(dev))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                ct.reshape(-1), ignore_index=PAD)
        n = (ct != PAD).sum().item(); tl += loss.item() * n; tt += n
    avg = tl / max(1, tt)
    print(f"  Val loss={avg:.4f} ppl={np.exp(avg):.1f}")
    return avg


def adversarial_validate(model, loader, cfg, dev):
    """Full validation: loss + MaiMuriDX violation rate."""
    avg_loss = validate(model, loader, cfg, dev)

    # Generate + validate a subset
    print("  Running adversarial check on 20 samples...")
    violations_list = []
    samples = list(loader.dataset)[:20]

    for sample in samples:
        try:
            at = torch.load(Path(cfg["cache_dir"]) / sample["audio_file"], weights_only=True)
            bpm = float(sample["bpm"][0]) if isinstance(sample["bpm"], (list, np.ndarray)) else sample["bpm"]
            diff = int(sample["difficulty"][0]) if isinstance(sample["difficulty"], (list, np.ndarray)) else sample["difficulty"]
            lv = float(sample["level_value"][0]) if isinstance(sample["level_value"], (list, np.ndarray)) else sample["level_value"]
            genre = int(sample["genre"][0]) if isinstance(sample["genre"], (list, np.ndarray)) else sample["genre"]

            _, _, simai = generate_one(model, at, bpm, diff, lv, genre, dev, max_tokens=4096)
            v = validate_chart_simai(simai)
            violations_list.append(len(v["static"]) + len(v["dynamic"]))
        except Exception:
            violations_list.append(999)

    avg_v = np.mean(violations_list)
    clean = sum(1 for v in violations_list if v == 0)
    print(f"  Adversarial: avg_violations={avg_v:.1f}  clean={clean}/{len(violations_list)}")
    return avg_loss, avg_v


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--adv-penalty", type=float, default=0.05,
                        help="Adversarial penalty weight (0=off)")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG.copy()
    cfg["max_epochs"] = args.epochs
    cfg["batch_size"] = args.batch_size
    cfg["learning_rate"] = args.lr
    cfg["adv_penalty_weight"] = args.adv_penalty

    set_seed(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg["dtype"]]
    print(f"Device: {dev}, dtype: {cfg['dtype']}, adv_penalty={cfg['adv_penalty_weight']}")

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

    start_epoch = 1
    best = float("inf")
    if args.resume and os.path.isfile(args.resume):
        print(f"Resuming from {args.resume}")
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer_state"])
        sch.load_state_dict(ck["scheduler_state"])
        scaler.load_state_dict(ck.get("scaler_state", {}))
        start_epoch = ck["epoch"] + 1
        best = ck.get("val_loss", float("inf"))
        print(f"  Epoch={ck['epoch']}  Train_loss={ck.get('train_loss','?'):.4f}  Val_loss={best:.4f}")

    for ep in range(start_epoch, cfg["max_epochs"] + 1):
        tl = adversarial_epoch(model, tr_ld, opt, sch, scaler, cfg, ep, dev, dtype)
        vl, adv_v = adversarial_validate(model, vl_ld, cfg, dev)
        ck = {"epoch": ep, "model_state": model.state_dict(),
              "optimizer_state": opt.state_dict(), "scheduler_state": sch.state_dict(),
              "config": cfg, "train_loss": tl, "val_loss": vl, "adv_violations": adv_v}
        if ep % cfg["save_interval"] == 0:
            torch.save(ck, f"{cfg['checkpoint_dir']}/epoch_{ep:03d}.pt")
        if vl < best:
            best = vl; torch.save(ck, f"{cfg['checkpoint_dir']}/best.pt")
            print(f"  New best! val_loss={vl:.4f} adv_v={adv_v:.1f}")
    print(f"Done. Best val_loss={best:.4f}")


if __name__ == "__main__":
    main()
=======
        pos_cache.append(current_beat * 60.0 / bpm_v * AUDIO_FRAME_RATE / model.audio_downsample)

    chart_text = tokens_to_maitext(tokens, bpm)
    simai_raw = f"&wholebpm={bpm}\n&inote_{difficulty+1}=\n{chart_text}"
    return tokens, chart_text, simai_raw


def adversarial_epoch(model, loader, opt, sch, scaler, cfg, epoch, dev, dtype):
    """Training epoch with periodic adversarial penalty."""
    model.train()
    tl = 0.0; tt = 0; st = time.time()
    adv_interval = max(1, len(loader) // 4)  # validate 4 times per epoch

    for step, batch in enumerate(tqdm(loader, desc=f"Epoch {epoch}")):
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

        # ── Adversarial penalty (periodic) ──
        if step > 0 and step % adv_interval == 0 and cfg.get("adv_penalty_weight", 0.1) > 0:
            # Generate one chart from a sample in this batch
            idx = random.randint(0, a.shape[0] - 1)
            try:
                gen_tokens, simai_text, _ = generate_one(
                    model, a[idx:idx+1],
                    bpm=bp[idx].item(), difficulty=df[idx].item(),
                    level=lv[idx].item(), genre=gn[idx].item(),
                    device=dev, max_tokens=4096,
                )
                v = validate_chart_simai(simai_text)
                n_v = len(v["static"]) + len(v["dynamic"])

                if n_v > 0:
                    # Penalty: push model away from generating violation patterns
                    # We do this by computing CE on the generated (bad) tokens
                    # and subtracting it from the loss → model learns to avoid
                    gen_t = torch.tensor([gen_tokens[1:]], device=dev)  # skip BOS
                    if gen_t.shape[1] > 0:
                        gen_in = torch.tensor([gen_tokens[:-1]], device=dev)
                        with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                            gen_logits = model(a[idx:idx+1, :min(a.shape[1], 4000)],
                                               gen_in, bp[idx:idx+1], df[idx:idx+1],
                                               lv[idx:idx+1], gn[idx:idx+1])
                            penalty = F.cross_entropy(
                                gen_logits.reshape(-1, gen_logits.size(-1)),
                                gen_t.reshape(-1), ignore_index=PAD,
                            )
                        adv_weight = cfg["adv_penalty_weight"] * min(n_v, 20)
                        loss = loss - adv_weight * penalty  # negative → push away
            except Exception as e:
                pass  # skip adversarial step on error

        scaler.scale(loss).backward()
        if (step + 1) % cfg["grad_accum_steps"] == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()

        n = (ct != PAD).sum().item()
        tl += loss.item() * cfg["grad_accum_steps"] * n; tt += n
        if step % cfg["log_interval"] == 0:
            print(f"  step={step:5d} loss={tl/max(1,tt):.4f} ppl={np.exp(tl/max(1,tt)):.1f} "
                  f"lr={sch.get_last_lr()[0]:.2e} tok/s={tt/max(1,time.time()-st):.0f}")
    return tl / max(1, tt)


@torch.no_grad()
def validate(model, loader, cfg, dev):
    model.eval(); tl = 0.0; tt = 0
    for batch in tqdm(loader, desc="Validating"):
        a = batch["audio_tokens"].to(dev); c = batch["chart_tokens"].to(dev)
        ci, ct = c[:, :-1], c[:, 1:]
        logits = model(a, ci, batch["bpm"].to(dev), batch["difficulty"].to(dev),
                        batch["level_value"].to(dev), batch["genre"].to(dev))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                ct.reshape(-1), ignore_index=PAD)
        n = (ct != PAD).sum().item(); tl += loss.item() * n; tt += n
    avg = tl / max(1, tt)
    print(f"  Val loss={avg:.4f} ppl={np.exp(avg):.1f}")
    return avg


def adversarial_validate(model, loader, cfg, dev):
    """Full validation: loss + MaiMuriDX violation rate."""
    avg_loss = validate(model, loader, cfg, dev)

    # Generate + validate a subset
    print("  Running adversarial check on 20 samples...")
    violations_list = []
    samples = list(loader.dataset)[:20]

    for sample in samples:
        try:
            at = torch.load(Path(cfg["cache_dir"]) / sample["audio_file"], weights_only=True)
            bpm = float(sample["bpm"][0]) if isinstance(sample["bpm"], (list, np.ndarray)) else sample["bpm"]
            diff = int(sample["difficulty"][0]) if isinstance(sample["difficulty"], (list, np.ndarray)) else sample["difficulty"]
            lv = float(sample["level_value"][0]) if isinstance(sample["level_value"], (list, np.ndarray)) else sample["level_value"]
            genre = int(sample["genre"][0]) if isinstance(sample["genre"], (list, np.ndarray)) else sample["genre"]

            _, _, simai = generate_one(model, at, bpm, diff, lv, genre, dev, max_tokens=4096)
            v = validate_chart_simai(simai)
            violations_list.append(len(v["static"]) + len(v["dynamic"]))
        except Exception:
            violations_list.append(999)

    avg_v = np.mean(violations_list)
    clean = sum(1 for v in violations_list if v == 0)
    print(f"  Adversarial: avg_violations={avg_v:.1f}  clean={clean}/{len(violations_list)}")
    return avg_loss, avg_v


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--adv-penalty", type=float, default=0.05,
                        help="Adversarial penalty weight (0=off)")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG.copy()
    cfg["max_epochs"] = args.epochs
    cfg["batch_size"] = args.batch_size
    cfg["learning_rate"] = args.lr
    cfg["adv_penalty_weight"] = args.adv_penalty

    set_seed(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg["dtype"]]
    print(f"Device: {dev}, dtype: {cfg['dtype']}, adv_penalty={cfg['adv_penalty_weight']}")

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

    start_epoch = 1
    best = float("inf")
    if args.resume and os.path.isfile(args.resume):
        print(f"Resuming from {args.resume}")
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer_state"])
        sch.load_state_dict(ck["scheduler_state"])
        scaler.load_state_dict(ck.get("scaler_state", {}))
        start_epoch = ck["epoch"] + 1
        best = ck.get("val_loss", float("inf"))
        print(f"  Epoch={ck['epoch']}  Train_loss={ck.get('train_loss','?'):.4f}  Val_loss={best:.4f}")

    for ep in range(start_epoch, cfg["max_epochs"] + 1):
        tl = adversarial_epoch(model, tr_ld, opt, sch, scaler, cfg, ep, dev, dtype)
        vl, adv_v = adversarial_validate(model, vl_ld, cfg, dev)
        ck = {"epoch": ep, "model_state": model.state_dict(),
              "optimizer_state": opt.state_dict(), "scheduler_state": sch.state_dict(),
              "config": cfg, "train_loss": tl, "val_loss": vl, "adv_violations": adv_v}
        if ep % cfg["save_interval"] == 0:
            torch.save(ck, f"{cfg['checkpoint_dir']}/epoch_{ep:03d}.pt")
        if vl < best:
            best = vl; torch.save(ck, f"{cfg['checkpoint_dir']}/best.pt")
            print(f"  New best! val_loss={vl:.4f} adv_v={adv_v:.1f}")
    print(f"Done. Best val_loss={best:.4f}")


if __name__ == "__main__":
    main()
>>>>>>> 9d7965c (6)
