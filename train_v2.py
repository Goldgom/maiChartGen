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
from torch.utils.data import DataLoader
from tqdm import tqdm

_PROJ = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJ))
sys.path.insert(0, str(_PROJ / "third_party" / "MaiMuriDX"))

from grammar import ChartGrammarState
from model import MaiGenerator, BOS, EOS, PAD, DIV_MAP, DUR_TOKEN, AUDIO_FRAME_RATE
from tokenizer import tokens_to_maitext, DUR, RST, SIM_BEG, SIM_END, SLD_BEG, SLD_END_TOKEN
from tokenizer import ID_TO_DUR_NUM, ID_TO_DUR_DEN, DUR_NUM_TO_ID, DUR_DEN_TO_ID
from train import (
    MaiTrainingDataset, collate_fn, set_seed, lr_scheduler,
    DEFAULT_CONFIG, preprocess_audio, compute_loss,
)
from tokenizer import export_config_vocab
from constrained_decode import DecodeState, snap_duration, clamp_duration_tokens, sanitize_sim_tokens
from Tokenizer.MaiTrackTokenizer import MaiTrackTokenizer
<<<<<<< HEAD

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
=======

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
>>>>>>> 9d7965c (6)
    return len(types), types


# ═══════════════════════════════════════════════════════════════════════
# Persistent hard-example memory
# ═══════════════════════════════════════════════════════════════════════

NEGATIVE_CONTROL_TOKENS = {DUR, SIM_BEG, SIM_END, SLD_BEG, SLD_END_TOKEN}


def _json_safe_entry(entry: dict) -> dict:
    return {
        "kind": str(entry.get("kind", "violated")),
        "audio_file": str(entry["audio_file"]),
        "bpm": float(entry["bpm"]),
        "diff": int(entry["diff"]),
        "level": float(entry.get("level", 12.0)),
        "genre": int(entry.get("genre", 0)),
        "tokens": [int(t) for t in entry["tokens"]],
        "violations": [str(v) for v in entry.get("violations", [])],
        "violation_count": int(entry.get("violation_count", len(entry.get("violations", [])))),
    }


class HardExampleMemory:
    """JSONL memory for model-generated clean/violated charts.

    Violated samples are used with unlikelihood loss. Clean samples are used as
    low-weight replay so the model also learns which generated structures are
    acceptable under MaiMuriDX instead of only becoming conservative.
    """

    def __init__(self, path: str | Path, max_entries: int = 2000):
        self.path = Path(path)
        self.max_entries = max_entries
        self.entries: list[dict] = []
        self.load()

    def load(self) -> None:
        self.entries = []
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                self.entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        self.entries = self.entries[-self.max_entries:]

    def add_many(self, entries: list[dict]) -> None:
        if not entries:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        safe_entries = [_json_safe_entry(e) for e in entries]
        self.entries.extend(safe_entries)
        self.entries = self.entries[-self.max_entries:]
        with self.path.open("w", encoding="utf-8") as f:
            for e in self.entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def sample(self, kind: str) -> dict | None:
        pool = [e for e in self.entries if e.get("kind") == kind]
        return random.choice(pool) if pool else None

    def recent(self, kind: str, limit: int = 256) -> list[dict]:
        pool = [e for e in self.entries if e.get("kind") == kind]
        return pool[-limit:]


def load_audio_from_entry(entry: dict, cfg: dict, dev: torch.device) -> torch.Tensor | None:
    audio_path = Path(cfg["cache_dir"]) / entry["audio_file"]
    if not audio_path.exists():
        return None
    audio = torch.load(audio_path, weights_only=True)
    max_audio = cfg.get("max_audio_tokens", audio.shape[0])
    if audio.shape[0] > max_audio:
        audio = audio[:max_audio]
    return audio.unsqueeze(0).to(dev)


def condition_tensors(entry: dict, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bpm = torch.tensor([[float(entry["bpm"])]], device=dev, dtype=torch.float32)
    diff = torch.tensor([[int(entry["diff"])]], device=dev, dtype=torch.long)
    level = torch.tensor([[float(entry.get("level", 12.0))]], device=dev, dtype=torch.float32)
    genre = torch.tensor([[int(entry.get("genre", 0))]], device=dev, dtype=torch.long)
    return bpm, diff, level, genre


def negative_token_mask(targets: torch.Tensor, inputs: torch.Tensor, max_positions: int) -> torch.Tensor:
    """Pick likely harmful decisions from a generated bad sequence.

    Without exact MaiMuriDX spans, this avoids punishing timeline dividers,
    rests, PAD/EOS, and DUR numeric parameters. It focuses on notes and chart
    structure tokens where most muri-causing choices live.
    """
    note_tokens = torch.zeros_like(targets, dtype=torch.bool)
    for tok in sorted(ChartGrammarState().allowed_tokens()):
        # Normal-mode allowed tokens include notes and div/RST. Div/RST are
        # filtered below; slide body points are covered through SLD tokens.
        note_tokens |= targets == tok

    control = torch.zeros_like(targets, dtype=torch.bool)
    for tok in NEGATIVE_CONTROL_TOKENS:
        control |= targets == tok

    skip = (
        (targets == PAD) | (targets == EOS) | (targets == BOS) |
        (targets == RST)
    )
    for div_id in DIV_MAP:
        skip |= targets == div_id

    # Skip DUR numerator/denominator target positions.
    prev_is_dur = inputs == DUR
    prevprev_is_dur = torch.zeros_like(prev_is_dur)
    if inputs.shape[1] > 1:
        prevprev_is_dur[:, 1:] = inputs[:, :-1] == DUR
    skip |= prev_is_dur | prevprev_is_dur

    mask = (note_tokens | control) & ~skip
    idx = mask.nonzero(as_tuple=False)
    if idx.shape[0] > max_positions:
        keep = idx[torch.randperm(idx.shape[0], device=idx.device)[:max_positions]]
        limited = torch.zeros_like(mask)
        limited[keep[:, 0], keep[:, 1]] = True
        mask = limited
    return mask


def unlikelihood_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not mask.any():
        return logits.new_zeros(())
    probs = torch.softmax(logits.float(), dim=-1)
    bad_probs = probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    loss = -torch.log1p(-bad_probs.clamp(max=1.0 - 1e-5))
    return loss[mask].mean()
<<<<<<< HEAD


# ═══════════════════════════════════════════════════════════════════════
# Chart generation (same as inference.py but returns tokens only)
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
=======


# ═══════════════════════════════════════════════════════════════════════
# Chart generation (same as inference.py but returns tokens only)
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
>>>>>>> 9d7965c (6)
def generate_chart_tokens(model, audio_tokens, bpm, difficulty, level, genre,
                          device, max_tokens=4096, min_division=4,
                          max_duration_beats=4.0, max_sim=2,
                          sim_penalty=1.0) -> list[int]:
<<<<<<< HEAD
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

=======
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

>>>>>>> 9d7965c (6)
    tokens = [BOS]
    pos_cache = [0.0]
    start_offset_beats = 2.0 * max(bpm, 30.0) / 60.0
    audio_sec = audio_t.shape[1] / 2 / AUDIO_FRAME_RATE
    total_beats = audio_sec * bpm / 60.0
    decode_state = DecodeState(
        bpm=bpm,
        total_beats=total_beats,
        start_offset_beats=start_offset_beats,
        min_division=min_division,
        max_sim=max_sim,
        max_duration_beats=max_duration_beats,
    )

    for _ in range(max_tokens):
        # Event-based representation: holds/slides are declared once with DUR.
        step_tokens = list(tokens)
<<<<<<< HEAD

        tok_t = torch.tensor([step_tokens], device=device)
        emb = model.chart_embed(tok_t) + cond
        n_pos = len(step_tokens)
        chart_pos = torch.tensor([pos_cache + [pos_cache[-1]] * (n_pos - len(pos_cache))],
                                 device=device, dtype=torch.float32)

        x = emb
        for blk in model.chart_decoder:
            x = blk(x, enc_out=aud, self_positions=chart_pos, diff_emb=diff_vec)
        x = model.dec_norm(x)
=======

        tok_t = torch.tensor([step_tokens], device=device)
        emb = model.chart_embed(tok_t) + cond
        n_pos = len(step_tokens)
        chart_pos = torch.tensor([pos_cache + [pos_cache[-1]] * (n_pos - len(pos_cache))],
                                 device=device, dtype=torch.float32)

        x = emb
        for blk in model.chart_decoder:
            x = blk(x, enc_out=aud, self_positions=chart_pos, diff_emb=diff_vec)
        x = model.dec_norm(x)
>>>>>>> 9d7965c (6)
        logits = model.output_head(x[:, -1:, :]).squeeze(0).squeeze(0)

        logits[EOS] = float("-inf")
        chart_sec = decode_state.current_beat * 60.0 / max(bpm, 30.0)
        if chart_sec >= audio_sec:
            tokens.append(EOS); break
        allowed = decode_state.allowed_tokens()
        if not allowed:
            tokens.append(EOS); break
        if SIM_BEG in allowed:
            logits[SIM_BEG] -= sim_penalty
        logits = decode_state.apply_logits_mask(logits)

        next_tok = sample_token(logits, 0.8)
        tokens.append(next_tok)

        # ── Snap duration as soon as DUR beat/subdiv is complete ──
        if len(tokens) >= 4 and tokens[-4] not in (DUR_TOKEN, PAD) and tokens[-3] == DUR_TOKEN:
            raw_num = ID_TO_DUR_NUM.get(tokens[-2], tokens[-2])
            raw_den = ID_TO_DUR_DEN.get(next_tok, max(next_tok, 1))
            beat, subdiv = snap_duration(raw_num, raw_den,
                                          decode_state.remaining_duration_beats(),
                                          decode_state.max_duration_beats)
            tokens[-2], tokens[-1] = DUR_NUM_TO_ID[beat], DUR_DEN_TO_ID[subdiv]
            next_tok = tokens[-1]

        bpm_v = max(bpm, 30.0)
        pos_cache.append(decode_state.current_beat * 60.0 / bpm_v * AUDIO_FRAME_RATE / model.audio_downsample)

        decode_state.step(next_tok)

    tokens = sanitize_sim_tokens(tokens, max_sim=max_sim)
    return clamp_duration_tokens(tokens, total_beats, start_offset_beats, min_division)
<<<<<<< HEAD


# ═══════════════════════════════════════════════════════════════════════
# Adversarial validation pass
# ═══════════════════════════════════════════════════════════════════════

def adversarial_pass(model, ds, cfg, device, n_samples=40):
    """Generate N charts, validate, return (clean_tokens, violated_tokens, stats)."""
    model.eval()
    clean = []
    violated = []
    violations = []

    samples = random.sample(ds.samples, min(n_samples, len(ds.samples)))

    for s in tqdm(samples, desc="  Validating", leave=False):
        try:
            at = torch.load(Path(cfg["cache_dir"]) / s["audio_file"], weights_only=True)
            bpm = float(s["bpm"]) if isinstance(s["bpm"], (int, float)) else float(s["bpm"][0])
            diff = int(s["difficulty"]) if isinstance(s["difficulty"], (int, float)) else int(s["difficulty"][0])
            lv = float(s["level_value"]) if isinstance(s["level_value"], (int, float)) else float(s["level_value"][0])
            gn = int(s["genre"]) if isinstance(s["genre"], (int, float)) else int(s["genre"][0])

=======


# ═══════════════════════════════════════════════════════════════════════
# Adversarial validation pass
# ═══════════════════════════════════════════════════════════════════════

def adversarial_pass(model, ds, cfg, device, n_samples=40):
    """Generate N charts, validate, return (clean_tokens, violated_tokens, stats)."""
    model.eval()
    clean = []
    violated = []
    violations = []

    samples = random.sample(ds.samples, min(n_samples, len(ds.samples)))

    for s in tqdm(samples, desc="  Validating", leave=False):
        try:
            at = torch.load(Path(cfg["cache_dir"]) / s["audio_file"], weights_only=True)
            bpm = float(s["bpm"]) if isinstance(s["bpm"], (int, float)) else float(s["bpm"][0])
            diff = int(s["difficulty"]) if isinstance(s["difficulty"], (int, float)) else int(s["difficulty"][0])
            lv = float(s["level_value"]) if isinstance(s["level_value"], (int, float)) else float(s["level_value"][0])
            gn = int(s["genre"]) if isinstance(s["genre"], (int, float)) else int(s["genre"][0])

>>>>>>> 9d7965c (6)
            gen_tokens = generate_chart_tokens(
                model, at, bpm, diff, lv, gn, device,
                max_duration_beats=cfg.get("max_duration_beats", 4.0),
                max_sim=cfg.get("max_sim", 2),
                sim_penalty=cfg.get("sim_penalty", 1.0),
            )
<<<<<<< HEAD
            simai = f"&wholebpm={bpm}\n&inote_{diff+1}=\n{tokens_to_maitext(gen_tokens, bpm)}"
            n_v, v_types = validate_with_maimuridx(simai)

=======
            simai = f"&wholebpm={bpm}\n&inote_{diff+1}=\n{tokens_to_maitext(gen_tokens, bpm)}"
            n_v, v_types = validate_with_maimuridx(simai)

>>>>>>> 9d7965c (6)
            violations.append(n_v)
            base_entry = {
                "audio_file": s["audio_file"],
                "tokens": gen_tokens,
                "bpm": bpm,
                "diff": diff,
                "level": lv,
                "genre": gn,
            }
            if n_v == 0:
                clean.append({**base_entry, "kind": "clean", "violation_count": 0})
            else:
                violated.append({
                    **base_entry,
                    "kind": "violated",
                    "violations": v_types,
                    "violation_count": n_v,
                })
<<<<<<< HEAD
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

=======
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

>>>>>>> 9d7965c (6)
def replay_ce_loss(model, entry: dict, cfg: dict, dev: torch.device,
                   dtype: torch.dtype, use_amp: bool) -> torch.Tensor | None:
    tokens = entry.get("tokens", [])
    if len(tokens) < 3:
        return None
    audio = load_audio_from_entry(entry, cfg, dev)
    if audio is None:
        return None
    if len(tokens) > cfg["max_chart_tokens"]:
        tokens = tokens[:cfg["max_chart_tokens"]]
    gen_in = torch.tensor([tokens[:-1]], device=dev, dtype=torch.long)
    gen_tgt = torch.tensor([tokens[1:]], device=dev, dtype=torch.long)
    bpm, diff, level, genre = condition_tensors(entry, dev)
    with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
        outputs = model(audio, gen_in, bpm, diff, level, genre,
                        return_aux=True, return_hidden=True)
        return compute_loss(outputs, gen_tgt, cfg, model=model)


def violation_unlikelihood(model, entry: dict, cfg: dict, dev: torch.device,
                           dtype: torch.dtype, use_amp: bool) -> torch.Tensor | None:
    tokens = entry.get("tokens", [])
    if len(tokens) < 3:
        return None
    audio = load_audio_from_entry(entry, cfg, dev)
    if audio is None:
        return None
    if len(tokens) > cfg["max_chart_tokens"]:
        tokens = tokens[:cfg["max_chart_tokens"]]
    gen_in = torch.tensor([tokens[:-1]], device=dev, dtype=torch.long)
    gen_tgt = torch.tensor([tokens[1:]], device=dev, dtype=torch.long)
    mask = negative_token_mask(gen_tgt, gen_in, cfg.get("adv_max_positions", 96))
    if not mask.any():
        return None
    bpm, diff, level, genre = condition_tensors(entry, dev)
    with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
        logits = model(audio, gen_in, bpm, diff, level, genre)
        loss = unlikelihood_loss(logits, gen_tgt, mask)
    return loss


def train_epoch(model, loader, opt, sch, scaler, cfg, dev, dtype,
                memory: HardExampleMemory, adv_weight: float):
    """Training epoch with clean replay and localized violation unlikelihood."""
<<<<<<< HEAD
    model.train()
    tl = 0.0; tt = 0; st = time.time()

    for step, batch in enumerate(tqdm(loader, desc=f"  Train")):
        a = batch["audio_tokens"].to(dev); c = batch["chart_tokens"].to(dev)
        bp = batch["bpm"].to(dev); df = batch["difficulty"].to(dev)
        lv = batch["level_value"].to(dev); gn = batch["genre"].to(dev)
        ci, ct = c[:, :-1], c[:, 1:]

=======
    model.train()
    tl = 0.0; tt = 0; st = time.time()

    for step, batch in enumerate(tqdm(loader, desc=f"  Train")):
        a = batch["audio_tokens"].to(dev); c = batch["chart_tokens"].to(dev)
        bp = batch["bpm"].to(dev); df = batch["difficulty"].to(dev)
        lv = batch["level_value"].to(dev); gn = batch["genre"].to(dev)
        ci, ct = c[:, :-1], c[:, 1:]

>>>>>>> 9d7965c (6)
        use_amp = cfg["dtype"] in ("float16", "bfloat16")
        with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
            outputs = model(a, ci, bp, df, lv, gn, return_aux=True, return_hidden=True)
            loss = compute_loss(outputs, ct, cfg, model=model)

        clean_loss_value = None
        adv_loss_value = None
        if memory.entries:
            if cfg.get("clean_replay_weight", 0.0) > 0 and step % cfg.get("clean_replay_every", 100) == 0:
                clean_entry = memory.sample("clean")
                if clean_entry is not None:
                    clean_loss = replay_ce_loss(model, clean_entry, cfg, dev, dtype, use_amp)
                    if clean_loss is not None:
                        clean_loss_value = float(clean_loss.detach().item())
                        loss = loss + cfg["clean_replay_weight"] * clean_loss

            if adv_weight > 0 and step % cfg.get("adv_every", 50) == 0:
                vi = memory.sample("violated")
                if vi is not None:
                    adv_loss = violation_unlikelihood(model, vi, cfg, dev, dtype, use_amp)
                    if adv_loss is not None:
                        adv_loss = adv_loss.clamp(max=cfg.get("adv_loss_cap", 8.0))
                        adv_loss_value = float(adv_loss.detach().item())
                        loss = loss + adv_weight * adv_loss

        loss = loss / cfg["grad_accum_steps"]
<<<<<<< HEAD

        scaler.scale(loss).backward()
        if (step + 1) % cfg["grad_accum_steps"] == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()

        n = (ct != PAD).sum().item(); tl += loss.item() * cfg["grad_accum_steps"] * n; tt += n
=======

        scaler.scale(loss).backward()
        if (step + 1) % cfg["grad_accum_steps"] == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()

        n = (ct != PAD).sum().item(); tl += loss.item() * cfg["grad_accum_steps"] * n; tt += n
>>>>>>> 9d7965c (6)
        if step % cfg["log_interval"] == 0:
            extras = ""
            if adv_loss_value is not None:
                extras += f" ul={adv_loss_value:.3f}"
            if clean_loss_value is not None:
                extras += f" clean={clean_loss_value:.3f}"
            print(f"  step={step:5d} loss={tl/max(1,tt):.4f} ppl={np.exp(tl/max(1,tt)):.1f} "
                  f"lr={sch.get_last_lr()[0]:.2e} tok/s={tt/max(1,time.time()-st):.0f}{extras}")
<<<<<<< HEAD
    return tl / max(1, tt)


@torch.no_grad()
=======
    return tl / max(1, tt)


@torch.no_grad()
>>>>>>> 9d7965c (6)
def validate_epoch(model, loader, cfg, dev):
    model.eval(); tl = 0.0; tt = 0
    for batch in tqdm(loader, desc="  Val"):
        a = batch["audio_tokens"].to(dev); c = batch["chart_tokens"].to(dev)
        ci, ct = c[:, :-1], c[:, 1:]
        outputs = model(a, ci, batch["bpm"].to(dev), batch["difficulty"].to(dev),
                        batch["level_value"].to(dev), batch["genre"].to(dev),
                        return_aux=True, return_hidden=True)
        loss = compute_loss(outputs, ct, cfg, model=model)
        n = (ct != PAD).sum().item(); tl += loss.item() * n; tt += n
    return tl / max(1, tt)
<<<<<<< HEAD


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
=======


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
>>>>>>> 9d7965c (6)
    parser.add_argument("--cycle", type=int, default=5, help="Adversarial check every N epochs")
    parser.add_argument("--adv-weight", type=float, default=0.02, help="Violation unlikelihood strength")
    parser.add_argument("--adv-every", type=int, default=50, help="Apply violation replay every N steps")
    parser.add_argument("--adv-max-positions", type=int, default=96, help="Max bad-token positions per replay")
    parser.add_argument("--adv-loss-cap", type=float, default=8.0, help="Clamp unlikelihood loss before weighting")
    parser.add_argument("--clean-replay-weight", type=float, default=0.02, help="Low-weight CE on clean generated charts")
    parser.add_argument("--clean-replay-every", type=int, default=100, help="Apply clean replay every N steps")
    parser.add_argument("--memory-path", type=str, default=None, help="JSONL hard-example memory path")
    parser.add_argument("--memory-max", type=int, default=2000, help="Max hard examples kept in memory")
    parser.add_argument("--adv-samples", type=int, default=40, help="Generated val samples per adversarial pass")
    parser.add_argument("--max-duration-beats", type=float, default=4.0,
                        help="Maximum generated hold/slide duration in adversarial checks")
    parser.add_argument("--max-sim", type=int, default=2,
                        help="Maximum simultaneous press count in adversarial checks")
    parser.add_argument("--sim-penalty", type=float, default=1.0,
                        help="Subtract from SIM_BEG logit in adversarial generation")
    parser.add_argument("--adv-check-only", action="store_true",
                        help="Run one MaiMuriDX adversarial check, update memory, then exit")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
<<<<<<< HEAD
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG.copy()
    cfg["max_epochs"] = args.epochs
    cfg["batch_size"] = args.batch_size
=======
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG.copy()
    cfg["max_epochs"] = args.epochs
    cfg["batch_size"] = args.batch_size
>>>>>>> 9d7965c (6)
    cfg["cycle"] = args.cycle
    cfg["adv_weight"] = args.adv_weight
    cfg["adv_every"] = args.adv_every
    cfg["adv_max_positions"] = args.adv_max_positions
    cfg["adv_loss_cap"] = args.adv_loss_cap
    cfg["clean_replay_weight"] = args.clean_replay_weight
    cfg["clean_replay_every"] = args.clean_replay_every
    cfg["memory_path"] = args.memory_path or str(Path(cfg["checkpoint_dir"]) / "hard_examples.jsonl")
    cfg["memory_max"] = args.memory_max
    cfg["adv_samples"] = args.adv_samples
    cfg["max_duration_beats"] = args.max_duration_beats
    cfg["max_sim"] = args.max_sim
    cfg["sim_penalty"] = args.sim_penalty

    set_seed(cfg["seed"])
<<<<<<< HEAD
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
=======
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
>>>>>>> 9d7965c (6)
        model_state = model.state_dict()
        filtered_state = {
            k: v for k, v in ck["model_state"].items()
            if k in model_state and tuple(v.shape) == tuple(model_state[k].shape)
        }
        skipped = len(ck["model_state"]) - len(filtered_state)
        incompatible = model.load_state_dict(filtered_state, strict=False)
        if skipped:
            print(f"  Skipped shape-mismatched params: {skipped}")
        if incompatible.missing_keys:
            print(f"  New params initialized: {len(incompatible.missing_keys)}")
        if incompatible.unexpected_keys:
            print(f"  Ignored checkpoint params: {len(incompatible.unexpected_keys)}")
        if not incompatible.missing_keys and not incompatible.unexpected_keys:
            opt.load_state_dict(ck["optimizer_state"])
            sch.load_state_dict(ck["scheduler_state"])
            scaler.load_state_dict(ck.get("scaler_state", {}))
        else:
            print("  Optimizer/scheduler not restored because model structure changed")
<<<<<<< HEAD
        start_epoch = ck["epoch"] + 1
        best = ck.get("val_loss", float("inf"))
        print(f"Resumed from epoch {ck['epoch']}")

=======
        start_epoch = ck["epoch"] + 1
        best = ck.get("val_loss", float("inf"))
        print(f"Resumed from epoch {ck['epoch']}")

>>>>>>> 9d7965c (6)
    memory = HardExampleMemory(cfg["memory_path"], max_entries=cfg["memory_max"])
    print(f"Hard-example memory: {cfg['memory_path']} ({len(memory.entries)} loaded)")
    adv_weight = 0.0  # no penalty until first adversarial pass

    if args.adv_check_only:
        print(f"\n{'='*50}")
        print("Adversarial check only")
        print(f"{'='*50}")
        clean, violated, stats = adversarial_pass(model, vl_ds, cfg, dev, n_samples=cfg["adv_samples"])
        print(f"  Clean: {stats['clean']}/{stats['total']}  avg violations: {stats['avg_v']:.1f}")
        if stats["top_types"]:
            print(f"  Top issues: {dict(sorted(stats['top_types'].items(), key=lambda x:-x[1])[:10])}")
        memory.add_many(clean + violated)
        print(f"  Added: {len(clean)} clean, {len(violated)} violated")
        print(f"  Memory: {len(memory.recent('clean'))} clean recent, "
              f"{len(memory.recent('violated'))} violated recent")
        return

    for ep in range(start_epoch, cfg["max_epochs"] + 1):
<<<<<<< HEAD
        # ── Adversarial checkpoint ──
        if (ep - 1) % cfg["cycle"] == 0 and ep > 1:
            print(f"\n{'='*50}")
=======
        # ── Adversarial checkpoint ──
        if (ep - 1) % cfg["cycle"] == 0 and ep > 1:
            print(f"\n{'='*50}")
>>>>>>> 9d7965c (6)
            print(f"🛡️  Adversarial check at epoch {ep-1}")
            print(f"{'='*50}")
            clean, violated, stats = adversarial_pass(model, vl_ds, cfg, dev, n_samples=cfg["adv_samples"])
            print(f"  Clean: {stats['clean']}/{stats['total']}  avg violations: {stats['avg_v']:.1f}")
            if stats["top_types"]:
                print(f"  Top issues: {dict(sorted(stats['top_types'].items(), key=lambda x:-x[1])[:5])}")

            memory.add_many(clean + violated)
            adv_weight = cfg["adv_weight"] if memory.recent("violated", 1) else 0.0
            print(f"  Memory: {len(memory.recent('clean'))} clean recent, "
                  f"{len(memory.recent('violated'))} violated recent  weight={adv_weight}")

        # ── Train ──
        print(f"\n─── Epoch {ep}/{cfg['max_epochs']} ───")
        tl = train_epoch(model, tr_ld, opt, sch, scaler, cfg, dev, dtype, memory, adv_weight)
<<<<<<< HEAD
        vl = validate_epoch(model, vl_ld, cfg, dev)
        print(f"  Train loss={tl:.4f}  Val loss={vl:.4f}  ppl={np.exp(vl):.1f}")

=======
        vl = validate_epoch(model, vl_ld, cfg, dev)
        print(f"  Train loss={tl:.4f}  Val loss={vl:.4f}  ppl={np.exp(vl):.1f}")

>>>>>>> 9d7965c (6)
        ck = {"epoch": ep, "model_state": model.state_dict(),
              "optimizer_state": opt.state_dict(), "scheduler_state": sch.state_dict(),
              "config": {**cfg, "config_vocab": export_config_vocab()},
              "train_loss": tl, "val_loss": vl}
<<<<<<< HEAD
        if ep % cfg["save_interval"] == 0:
            torch.save(ck, f"{cfg['checkpoint_dir']}/epoch_{ep:03d}.pt")
        if vl < best:
            best = vl
            torch.save(ck, f"{cfg['checkpoint_dir']}/best.pt")
            print(f"  ★ New best! val_loss={vl:.4f}")

    print(f"\nDone. Best val_loss={best:.4f}")


if __name__ == "__main__":
    main()
=======
        if ep % cfg["save_interval"] == 0:
            torch.save(ck, f"{cfg['checkpoint_dir']}/epoch_{ep:03d}.pt")
        if vl < best:
            best = vl
            torch.save(ck, f"{cfg['checkpoint_dir']}/best.pt")
            print(f"  ★ New best! val_loss={vl:.4f}")

    print(f"\nDone. Best val_loss={best:.4f}")


if __name__ == "__main__":
    main()
>>>>>>> 9d7965c (6)
