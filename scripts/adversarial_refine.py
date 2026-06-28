"""
Adversarial refinement loop — use MaiMuriDX to filter out invalid charts.

Workflow:
  1. Generate charts for all test songs using current model
  2. Run MaiMuriDX static + dynamic validation on each
  3. Report violations per chart
  4. Save clean chart tokens for retraining
  5. Repeat: retrain on clean data → generate → validate

Usage:
    # Single pass: generate + validate
    python scripts/adversarial_refine.py --checkpoint checkpoints/best.pt --split val

    # Full loop (run after each training epoch in a shell loop)
    python scripts/adversarial_refine.py --checkpoint checkpoints/best.pt --split train --max-songs 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm

# Add project root and third_party to path
_PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJ))
sys.path.insert(0, str(_PROJ / "third_party" / "MaiMuriDX"))

from model import MaiGenerator, BOS, EOS, AUDIO_FRAME_RATE, DIV_MAP, is_timeline_token
from Tokenizer.MaiTrackTokenizer import MaiTrackTokenizer
from tokenizer import tokens_to_maitext, PAD, DUR, SIM_BEG, SIM_END
DUR_TOKEN = DUR
from train import MaiTrainingDataset, DEFAULT_CONFIG


# ═══════════════════════════════════════════════════════════════════════
# MaiMuriDX validator wrapper
# ═══════════════════════════════════════════════════════════════════════

def validate_chart(chart_text: str) -> dict:
    """Run MaiMuriDX static + dynamic checks on a maidata chart string.
    Returns {"static": [...], "dynamic": [...], "total": int}."""
    from majparse import SimaiParser, NoteActionConverter
    from judge import JudgeManager, StaticMuriChecker
    from slides import init as init_slides

    init_slides()

    try:
        chart = SimaiParser.parse_simai_chart(chart_text, 0.0)
    except Exception as e:
        return {"static": [], "dynamic": [], "total": 0, "parse_error": str(e)}

    total = len(chart)
    if total == 0:
        return {"static": [], "dynamic": [], "total": 0}

    actions = NoteActionConverter.generate_action(chart)
    static_records = StaticMuriChecker.check(chart)

    judge = JudgeManager()
    judge.load_chart(chart, actions)
    while judge.note_pointer < total or len(judge.active_notes) > 0:
        judge.tick(1)

    return {
        "static": static_records,
        "dynamic": judge.muri_record_list,
        "total": total,
    }


# ═══════════════════════════════════════════════════════════════════════
# Generator
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def generate_from_dataset(
    model: MaiGenerator,
    dataset: MaiTrainingDataset,
    audio_tok: MaiTrackTokenizer,
    device: torch.device,
    max_tokens: int = 2048,
    temperature: float = 0.8,
    max_songs: int = 0,
) -> list[dict]:
    """Generate charts for songs in the dataset. Returns list of result dicts."""
    from inference import sample_token

    results = []
    songs = dataset.samples
    if max_songs > 0:
        songs = songs[:max_songs]

    for sample in tqdm(songs, desc="Generating charts"):
        audio_t = torch.load(
            dataset.cache / sample["audio_file"], weights_only=True
        ).unsqueeze(0).to(device)

        bpm = float(sample["bpm"][0]) if isinstance(sample["bpm"], list) else sample["bpm"]
        diff = int(sample["difficulty"][0]) if isinstance(sample["difficulty"], list) else sample["difficulty"]
        lv = float(sample["level_value"][0]) if isinstance(sample["level_value"], list) else sample["level_value"]
        genre = int(sample["genre"][0]) if isinstance(sample["genre"], list) else sample["genre"]

        # ── Audio encode ──
        max_len = model.audio_pos_embed.num_embeddings
        if audio_t.shape[1] > max_len:
            audio_t = audio_t[:, :max_len]
        T_aud = audio_t.shape[1]
        aud = model.audio_embed(audio_t)
        aud = aud + model.audio_pos_embed(torch.arange(T_aud, device=device).unsqueeze(0))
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

        # Conditions
        bpm_t = torch.tensor([[bpm]], device=device, dtype=torch.float32)
        diff_t = torch.tensor([[diff]], device=device)
        level_t = torch.tensor([[lv]], device=device, dtype=torch.float32)
        genre_t = torch.tensor([[genre]], device=device)
        diff_vec = model.diff_embed(diff_t.squeeze(-1))

        cond = (model.bpm_proj(bpm_t).unsqueeze(1) +
                model.diff_embed(diff_t.squeeze(-1)).unsqueeze(1) +
                model.level_proj(level_t).unsqueeze(1) +
                model.genre_embed(genre_t.squeeze(-1)).unsqueeze(1))

        # ── Autoregressive (copied from inference.py) ──
        tokens = [BOS]
        div_value = 4.0
        pos_cache = [0.0]
        current_beat = 0.0
        skip_beat = 0
<<<<<<< HEAD
        audio_sec = audio_t.shape[1] / 2 / AUDIO_FRAME_RATE
        audio_beats = audio_sec * bpm / 60.0 * 1.15
        max_sim = 2
        sim_state, sim_count, sim_seen = 0, 0, 0
        slide_group_active = False

        for _ in range(max_tokens):
            tok_t = torch.tensor([tokens], device=device)
            emb = model.chart_embed(tok_t) + cond
            chart_pos = torch.tensor([pos_cache], device=device, dtype=torch.float32)

            x = emb
            for blk in model.chart_decoder:
                x = blk(x, enc_out=aud, self_positions=chart_pos, diff_emb=diff_vec)
            x = model.dec_norm(x)
            logits = model.output_head(x[:, -1:, :]).squeeze(0).squeeze(0)

            if current_beat < audio_beats * 0.6:
                logits[EOS] = float("-inf")
            elif current_beat < audio_beats:
                logits[EOS] -= 30
            else:
                logits[EOS] += 100.0
                logits[19:55] -= 50.0
            if sim_state == 1:
                for t in range(max_sim + 1, 32):
                    logits[t] -= 100.0
            elif sim_state == 2 and sim_seen >= sim_count:
                logits[SIM_END] += 100.0

            next_tok = sample_token(logits, temperature)
            tokens.append(next_tok)

=======
        audio_sec = audio_t.shape[1] / 2 / AUDIO_FRAME_RATE
        audio_beats = audio_sec * bpm / 60.0 * 1.15
        max_sim = 2
        sim_state, sim_count, sim_seen = 0, 0, 0
        slide_group_active = False

        for _ in range(max_tokens):
            tok_t = torch.tensor([tokens], device=device)
            emb = model.chart_embed(tok_t) + cond
            chart_pos = torch.tensor([pos_cache], device=device, dtype=torch.float32)

            x = emb
            for blk in model.chart_decoder:
                x = blk(x, enc_out=aud, self_positions=chart_pos, diff_emb=diff_vec)
            x = model.dec_norm(x)
            logits = model.output_head(x[:, -1:, :]).squeeze(0).squeeze(0)

            if current_beat < audio_beats * 0.6:
                logits[EOS] = float("-inf")
            elif current_beat < audio_beats:
                logits[EOS] -= 30
            else:
                logits[EOS] += 100.0
                logits[19:55] -= 50.0
            if sim_state == 1:
                for t in range(max_sim + 1, 32):
                    logits[t] -= 100.0
            elif sim_state == 2 and sim_seen >= sim_count:
                logits[SIM_END] += 100.0

            next_tok = sample_token(logits, temperature)
            tokens.append(next_tok)

>>>>>>> 9d7965c (6)
            bpm_v = max(bpm, 30.0)
            pos_cache.append(current_beat * 60.0 / bpm_v * AUDIO_FRAME_RATE / model.audio_downsample)

            in_sim_body = sim_state != 0
            in_slide_body = slide_group_active and next_tok != SLD_BEG
            if next_tok == EOS:
                break
            if skip_beat > 0:
                skip_beat -= 1
            elif next_tok == DUR_TOKEN:
                skip_beat = 2
            elif next_tok in DIV_MAP:
                div_value = DIV_MAP[next_tok]
            elif is_timeline_token(torch.tensor(next_tok, device=dev)) and not in_sim_body and not in_slide_body:
                current_beat += 4.0 / div_value

            if next_tok == SLD_BEG:
                slide_group_active = True
            elif next_tok == SLD_END_TOKEN:
                slide_group_active = False

            if next_tok == SIM_BEG:
                sim_state = 1
            elif sim_state == 1:
                sim_count = min(next_tok, max_sim)
<<<<<<< HEAD
                sim_seen = 0
                sim_state = 2 if sim_count > 0 else 0
            elif sim_state == 2:
=======
                sim_seen = 0
                sim_state = 2 if sim_count > 0 else 0
            elif sim_state == 2:
>>>>>>> 9d7965c (6)
                sim_state = 0 if next_tok in (SIM_END, EOS) else sim_state
                if sim_state == 2:
                    sim_seen += 1

        # Decode
<<<<<<< HEAD
        chart_text = tokens_to_maitext(tokens, bpm)
        full_chart = f"&wholebpm={bpm}\n&inote_{diff+1}=\n{chart_text}"

        results.append({
            "song_id": sample.get("song_id", "?"),
            "bpm": bpm, "difficulty": diff, "level": lv,
            "tokens": tokens,
            "chart_text": full_chart,
            "num_tokens": len(tokens),
        })

    return results


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Adversarial refinement with MaiMuriDX")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--max-songs", type=int, default=0, help="0=all")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--output-dir", type=str, default="datasets/.refine_cache")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model = MaiGenerator(
        d_model=config.get("d_model", 512), enc_layers=config.get("enc_layers", 6),
        dec_layers=config.get("dec_layers", 8), heads=config.get("heads", 8),
        d_ff=config.get("d_ff", 2048),
        use_moe=config.get("use_moe", True), n_experts=config.get("n_experts", 6),
        moe_layers=config.get("moe_layers", None),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Model loaded (epoch {ckpt.get('epoch', '?')})")

    # Load dataset
    cfg = DEFAULT_CONFIG.copy()
    ds = MaiTrainingDataset(cfg, args.split)
    print(f"Dataset: {len(ds)} samples")

    # Generate
    results = generate_from_dataset(
        model, ds, None, device,
        max_tokens=2048, temperature=args.temperature,
        max_songs=args.max_songs,
    )
    print(f"Generated {len(results)} charts")

    # Validate
    violation_counts = []
    clean_tokens = []

    for r in tqdm(results, desc="Validating"):
        v = validate_chart(r["chart_text"])
        n_violations = len(v["static"]) + len(v["dynamic"])
        r["violations"] = n_violations
        r["violation_types"] = {
            "static": [x.get("type", "?") for x in v["static"]],
            "dynamic": [x.get("type", "?") for x in v["dynamic"]],
        }
        violation_counts.append(n_violations)

        if n_violations == 0:
            clean_tokens.append({
                "song_id": r["song_id"],
                "tokens": r["tokens"],
                "bpm": r["bpm"],
                "difficulty": r["difficulty"],
                "level": r["level"],
            })

    # Report
    print(f"\n{'='*50}")
    print(f"Violation Summary ({len(results)} charts)")
    print(f"{'='*50}")
    print(f"  Clean (0 violations):  {sum(1 for v in violation_counts if v == 0)}")
    print(f"  Minor (1-5):           {sum(1 for v in violation_counts if 1 <= v <= 5)}")
    print(f"  Moderate (6-20):       {sum(1 for v in violation_counts if 6 <= v <= 20)}")
    print(f"  Severe (>20):          {sum(1 for v in violation_counts if v > 20)}")
    print(f"  Avg violations/chart:  {np.mean(violation_counts):.1f}")

    # Show top violation types
    all_types = {}
    for r in results:
        for t in r["violation_types"]["static"]:
            all_types[t] = all_types.get(t, 0) + 1
        for t in r["violation_types"]["dynamic"]:
            all_types[t] = all_types.get(t, 0) + 1
    print(f"\n  Top violation types:")
    for t, c in sorted(all_types.items(), key=lambda x: -x[1])[:10]:
        print(f"    {t}: {c}")

    # Save clean tokens for retraining
    clean_path = out_dir / f"clean_{args.split}.json"
    clean_path.write_text(json.dumps(clean_tokens, ensure_ascii=False))
    print(f"\n  Clean charts saved: {clean_path} ({len(clean_tokens)} samples)")

    # Save full report
    report_path = out_dir / f"report_{args.split}.json"
    report = [{
        "song_id": r["song_id"], "bpm": r["bpm"],
        "difficulty": r["difficulty"], "level": r["level"],
        "num_tokens": r["num_tokens"], "violations": r["violations"],
        "violation_types": r["violation_types"],
    } for r in results]
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"  Report saved: {report_path}")


if __name__ == "__main__":
    main()
=======
        chart_text = tokens_to_maitext(tokens, bpm)
        full_chart = f"&wholebpm={bpm}\n&inote_{diff+1}=\n{chart_text}"

        results.append({
            "song_id": sample.get("song_id", "?"),
            "bpm": bpm, "difficulty": diff, "level": lv,
            "tokens": tokens,
            "chart_text": full_chart,
            "num_tokens": len(tokens),
        })

    return results


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Adversarial refinement with MaiMuriDX")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--max-songs", type=int, default=0, help="0=all")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--output-dir", type=str, default="datasets/.refine_cache")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model = MaiGenerator(
        d_model=config.get("d_model", 512), enc_layers=config.get("enc_layers", 6),
        dec_layers=config.get("dec_layers", 8), heads=config.get("heads", 8),
        d_ff=config.get("d_ff", 2048),
        use_moe=config.get("use_moe", True), n_experts=config.get("n_experts", 6),
        moe_layers=config.get("moe_layers", None),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Model loaded (epoch {ckpt.get('epoch', '?')})")

    # Load dataset
    cfg = DEFAULT_CONFIG.copy()
    ds = MaiTrainingDataset(cfg, args.split)
    print(f"Dataset: {len(ds)} samples")

    # Generate
    results = generate_from_dataset(
        model, ds, None, device,
        max_tokens=2048, temperature=args.temperature,
        max_songs=args.max_songs,
    )
    print(f"Generated {len(results)} charts")

    # Validate
    violation_counts = []
    clean_tokens = []

    for r in tqdm(results, desc="Validating"):
        v = validate_chart(r["chart_text"])
        n_violations = len(v["static"]) + len(v["dynamic"])
        r["violations"] = n_violations
        r["violation_types"] = {
            "static": [x.get("type", "?") for x in v["static"]],
            "dynamic": [x.get("type", "?") for x in v["dynamic"]],
        }
        violation_counts.append(n_violations)

        if n_violations == 0:
            clean_tokens.append({
                "song_id": r["song_id"],
                "tokens": r["tokens"],
                "bpm": r["bpm"],
                "difficulty": r["difficulty"],
                "level": r["level"],
            })

    # Report
    print(f"\n{'='*50}")
    print(f"Violation Summary ({len(results)} charts)")
    print(f"{'='*50}")
    print(f"  Clean (0 violations):  {sum(1 for v in violation_counts if v == 0)}")
    print(f"  Minor (1-5):           {sum(1 for v in violation_counts if 1 <= v <= 5)}")
    print(f"  Moderate (6-20):       {sum(1 for v in violation_counts if 6 <= v <= 20)}")
    print(f"  Severe (>20):          {sum(1 for v in violation_counts if v > 20)}")
    print(f"  Avg violations/chart:  {np.mean(violation_counts):.1f}")

    # Show top violation types
    all_types = {}
    for r in results:
        for t in r["violation_types"]["static"]:
            all_types[t] = all_types.get(t, 0) + 1
        for t in r["violation_types"]["dynamic"]:
            all_types[t] = all_types.get(t, 0) + 1
    print(f"\n  Top violation types:")
    for t, c in sorted(all_types.items(), key=lambda x: -x[1])[:10]:
        print(f"    {t}: {c}")

    # Save clean tokens for retraining
    clean_path = out_dir / f"clean_{args.split}.json"
    clean_path.write_text(json.dumps(clean_tokens, ensure_ascii=False))
    print(f"\n  Clean charts saved: {clean_path} ({len(clean_tokens)} samples)")

    # Save full report
    report_path = out_dir / f"report_{args.split}.json"
    report = [{
        "song_id": r["song_id"], "bpm": r["bpm"],
        "difficulty": r["difficulty"], "level": r["level"],
        "num_tokens": r["num_tokens"], "violations": r["violations"],
        "violation_types": r["violation_types"],
    } for r in results]
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"  Report saved: {report_path}")


if __name__ == "__main__":
    main()
>>>>>>> 9d7965c (6)
