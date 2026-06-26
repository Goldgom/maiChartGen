"""
Training script for MaiGenerator with robust disk caching.

Caching strategy:
  1. Audio tokens → datasets/.train_cache/audio_<id>.pt (persistent, per-song)
  2. Dataset index → datasets/.train_cache/samples_<split>.json (metadata, fast)
  3. Model checkpoints → checkpoints/ (periodic + best)

Usage:
    python train.py                           # train with defaults
    python train.py --epochs 50 --lr 1e-4    # custom settings
    python train.py --resume checkpoints/best.pt  # resume
    python train.py --preprocess-only         # only build audio cache
    python train.py --quick                   # fast test on ~200 songs
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from mai_parser import SongDataset
from tokenizer import MaiChartTokenizer, encode_chart_with_header, PAD, BOS
from Tokenizer.MaiTrackTokenizer import MaiTrackTokenizer
from model import MaiGenerator

# ═══════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════

DEFAULT_CONFIG = {
    # Model (4 enc + 8 dec, hybrid shared+MoE, ~12-14GB)
    "d_model": 512, "enc_layers": 4, "dec_layers": 8,
    "heads": 8, "d_ff": 2048, "dropout": 0.1,
    "audio_downsample": 8,
    # MoE: last 2 decoder layers use difficulty-conditioned MoE (4 experts)
    "use_moe": True, "n_experts": 4,
    "moe_layers": [6, 7],
    # Training (bs=6, accum=2 → effective bs=12, ~12-14GB)
    "batch_size": 2, "grad_accum_steps": 6,
    "learning_rate": 3e-4, "weight_decay": 0.01,
    "warmup_steps": 2000, "max_epochs": 100,
    "max_chart_tokens": 4096, "max_audio_tokens": 24000,
    # 24000 audio tokens = 5min @ 75Hz (300s × 75 = 22500)
    "datasets_dir": "datasets", "cache_dir": "datasets/.train_cache",
    "num_workers": 2, "seed": 42,  # 2 = multi-process DataLoader (server-safe)
    "log_interval": 50, "save_interval": 5,
    "checkpoint_dir": "checkpoints",
    "dtype": "bfloat16",          # bfloat16 for VRAM efficiency
    "use_amp": True,                # automatic mixed precision
    "grad_checkpoint": True,        # gradient checkpointing (~40% VRAM save)
    "quick_n_songs": 200,
}

# ═══════════════════════════════════════════════════════════════════════
# Genre cache
# ═══════════════════════════════════════════════════════════════════════

_genre_map: dict[str, int] = {}

def get_genre_id(genre: str) -> int:
    global _genre_map
    if not _genre_map:
        cache = Path(DEFAULT_CONFIG["cache_dir"]) / "genres.json"
        if cache.exists():
            genres = json.loads(cache.read_text())
        else:
            ds = SongDataset(DEFAULT_CONFIG["datasets_dir"]); ds.load(use_cache=True)
            genres = sorted(set(s.genre for s in ds if s.genre))
            cache.write_text(json.dumps(genres))
        _genre_map = {g: i for i, g in enumerate(genres)}
    return _genre_map.get(genre, 0)


# ═══════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════

class MaiTrainingDataset(Dataset):
    """Loads pre-tokenized data using JSON index + .pt audio cache files."""

    def __init__(self, config: dict, split: str = "train", quick: bool = False):
        self.cfg = config
        self.split = split
        self.cache = Path(config["cache_dir"])
        self.cache.mkdir(parents=True, exist_ok=True)
        self.samples: list[dict] = []
        self._load_or_build(quick)

    def _idx_path(self, quick: bool) -> Path:
        tag = "quick" if quick else "full"
        return self.cache / f"samples_{self.split}_{tag}.json"

    def _load_or_build(self, quick: bool):
        p = self._idx_path(quick)
        if p.exists():
            self.samples = json.loads(p.read_text())
            print(f"[{self.split}] Loaded {len(self.samples)} samples from index")
            return

        print(f"[{self.split}] Building sample index...")
        ds = SongDataset(self.cfg["datasets_dir"]); ds.load(use_cache=True)
        songs = list(ds)
        if quick:
            random.seed(self.cfg["seed"]); random.shuffle(songs)
            songs = songs[:self.cfg["quick_n_songs"]]

        for song in tqdm(songs, desc=f"Indexing {self.split}"):
            af = f"audio_{song.song_id}.pt"
            if not (self.cache / af).exists():
                continue
            gid = get_genre_id(song.genre)
            for idx, chart in song.charts.items():
                if chart.note_count < 5: continue
                ct = encode_chart_with_header(chart,
                    bpm=song.bpm if song.bpm > 0 else 150.0,
                    difficulty=min(idx - 1, 4),
                    level_value=chart.level_value if chart.level_value > 0 else 1.0,
                    genre=gid)
                if len(ct) > self.cfg["max_chart_tokens"]: continue
                self.samples.append({
                    "audio_file": af,
                    "chart_tokens": ct,
                    "bpm": song.bpm if song.bpm > 0 else 150.0,
                    "difficulty": min(idx - 1, 4),
                    "level_value": chart.level_value if chart.level_value > 0 else 1.0,
                    "genre": gid, "song_id": song.song_id,
                })

        random.seed(self.cfg["seed"]); random.shuffle(self.samples)
        split_idx = int(len(self.samples) * 0.9)
        self.samples = self.samples[:split_idx] if self.split == "train" else self.samples[split_idx:]
        p.write_text(json.dumps(self.samples, ensure_ascii=False))
        print(f"[{self.split}] Cached {len(self.samples)} samples")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        at = torch.load(self.cache / s["audio_file"], weights_only=True)
        ml = self.cfg["max_audio_tokens"]
        if at.shape[0] > ml: at = at[:ml]
        return {
            "audio_tokens": at,
            "chart_tokens": torch.tensor(s["chart_tokens"], dtype=torch.long),
            "bpm": torch.tensor([s["bpm"]], dtype=torch.float32),
            "difficulty": torch.tensor([s["difficulty"]], dtype=torch.long),
            "level_value": torch.tensor([s["level_value"]], dtype=torch.float32),
            "genre": torch.tensor([s["genre"]], dtype=torch.long),
        }


def collate_fn(batch):
    ma = max(b["audio_tokens"].shape[0] for b in batch)
    mc = max(b["chart_tokens"].shape[0] for b in batch)
    aud = torch.zeros(len(batch), ma, dtype=torch.long)
    ch = torch.full((len(batch), mc), PAD, dtype=torch.long)
    bp = torch.zeros(len(batch), 1); df = torch.zeros(len(batch), 1, dtype=torch.long)
    lv = torch.zeros(len(batch), 1); gn = torch.zeros(len(batch), 1, dtype=torch.long)
    for i, b in enumerate(batch):
        aud[i,:b["audio_tokens"].shape[0]] = b["audio_tokens"]
        ch[i,:b["chart_tokens"].shape[0]] = b["chart_tokens"]
        bp[i]=b["bpm"]; df[i]=b["difficulty"]; lv[i]=b["level_value"]; gn[i]=b["genre"]
    return {"audio_tokens":aud,"chart_tokens":ch,"bpm":bp,"difficulty":df,"level_value":lv,"genre":gn}


# ═══════════════════════════════════════════════════════════════════════
# Audio pre-tokenization
# ═══════════════════════════════════════════════════════════════════════

def preprocess_audio(config: dict, quick: bool = False):
    cache = Path(config["cache_dir"]); cache.mkdir(parents=True, exist_ok=True)
    ds = SongDataset(config["datasets_dir"]); ds.load(use_cache=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Audio tokenization on: {dev}")
    tok = MaiTrackTokenizer(n_layers=2, device=dev)

    songs = list(ds)
    if quick:
        random.seed(config["seed"]); random.shuffle(songs)
        songs = songs[:config["quick_n_songs"]]

    ml = config["max_audio_tokens"]; skipped = 0
    for song in tqdm(songs, desc="Tokenizing audio"):
        cf = cache / f"audio_{song.song_id}.pt"
        if cf.exists(): continue
        ap = Path(config["datasets_dir"]) / song.song_id / "track.mp3"
        if not ap.exists(): skipped += 1; continue
        try:
            tokens = tok.encode(str(ap), add_bos=False, add_eos=False)
            if len(tokens) > ml: tokens = tokens[:ml]
            torch.save(torch.tensor(tokens, dtype=torch.long), cf)
        except Exception as e:
            print(f"  Skip {song.song_id}: {e}"); skipped += 1
    print(f"Done. Skipped: {skipped}")


# ═══════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def lr_scheduler(opt, cfg, total):
    w = cfg["warmup_steps"]
    def fn(s):
        if s < w: return s / max(1, w)
        p = (s - w) / max(1, total - w)
        return 0.5 * (1 + np.cos(np.pi * p))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)

def train_epoch(model, loader, opt, sch, scaler, cfg, epoch, dev, dtype):
    model.train(); tl = 0.0; tt = 0; st = time.time()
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

        scaler.scale(loss).backward()
        if (step + 1) % cfg["grad_accum_steps"] == 0:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()

        n = (ct != PAD).sum().item(); tl += loss.item() * cfg["grad_accum_steps"] * n; tt += n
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

def train(config: dict, quick: bool = False, resume: str = None):
    set_seed(config["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[config["dtype"]]
    print(f"Device: {dev}, dtype: {config['dtype']}")

    # Memory optimization
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                               "expandable_segments:True")

    Path(config["checkpoint_dir"]).mkdir(exist_ok=True)

    tr_ds = MaiTrainingDataset(config, "train", quick)
    vl_ds = MaiTrainingDataset(config, "val", quick)
    tr_ld = DataLoader(tr_ds, config["batch_size"], shuffle=True, collate_fn=collate_fn,
                       num_workers=config["num_workers"], pin_memory=True)
    vl_ld = DataLoader(vl_ds, config["batch_size"], collate_fn=collate_fn,
                       num_workers=config["num_workers"], pin_memory=True)
    print(f"Train: {len(tr_ds)}  Val: {len(vl_ds)}")

    model = MaiGenerator(d_model=config["d_model"], enc_layers=config["enc_layers"],
        dec_layers=config["dec_layers"], heads=config["heads"],
        d_ff=config["d_ff"], dropout=config["dropout"],
        audio_downsample=config["audio_downsample"],
        use_moe=config.get("use_moe", True),
        n_experts=config.get("n_experts", 6),
        moe_layers=config.get("moe_layers", None)).to(dev)

    # Enable gradient checkpointing
    if config["grad_checkpoint"]:
        from torch.utils.checkpoint import checkpoint
        model._grad_ckpt = True

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Params: {n_params:.1f}M  (fp32={n_params*4:.0f}MB  {config['dtype']}={n_params*2:.0f}MB)")

    opt = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                             weight_decay=config["weight_decay"], betas=(0.9, 0.95))
    steps = (len(tr_ld) // config["grad_accum_steps"]) * config["max_epochs"]
    sch = lr_scheduler(opt, config, steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(config["dtype"] == "float16"))

    start_epoch = 1
    best = float("inf")
    if resume and os.path.isfile(resume):
        print(f"Resuming from {resume}")
        ck = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer_state"])
        sch.load_state_dict(ck["scheduler_state"])
        scaler.load_state_dict(ck.get("scaler_state", {}))
        start_epoch = ck["epoch"] + 1
        best = ck.get("val_loss", float("inf"))
        print(f"  Epoch={ck['epoch']}  Train_loss={ck.get('train_loss','?'):.4f}  Val_loss={best:.4f}")

    for ep in range(start_epoch, config["max_epochs"] + 1):
        tl = train_epoch(model, tr_ld, opt, sch, scaler, config, ep, dev, dtype)
        vl = validate(model, vl_ld, config, dev)
        ck = {"epoch": ep, "model_state": model.state_dict(),
              "optimizer_state": opt.state_dict(), "scheduler_state": sch.state_dict(),
              "config": config, "train_loss": tl, "val_loss": vl}
        if ep % config["save_interval"] == 0:
            torch.save(ck, f"{config['checkpoint_dir']}/epoch_{ep:03d}.pt")
        if vl < best:
            best = vl; torch.save(ck, f"{config['checkpoint_dir']}/best.pt")
            print(f"  New best! val_loss={vl:.4f}")
    print(f"Done. Best val_loss={best:.4f}")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--preprocess-only", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--resume", type=str, default=None)
    args = p.parse_args()

    cfg = DEFAULT_CONFIG.copy()
    cfg["max_epochs"] = args.epochs
    cfg["learning_rate"] = args.lr
    cfg["batch_size"] = args.batch_size

    if args.preprocess_only:
        preprocess_audio(cfg, args.quick)
    else:
        train(cfg, args.quick, args.resume)
