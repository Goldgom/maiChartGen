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
import inspect
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import BatchSampler, DataLoader, Dataset
from tqdm import tqdm

from mai_parser import SongDataset
from tokenizer import (
    MaiChartTokenizer, encode_chart_with_header, PAD, BOS, TOKENIZER_VERSION,
    export_config_vocab, learn_config_vocab_from_charts, load_config_vocab_file,
    save_config_vocab,
)
from Tokenizer.MaiTrackTokenizer import MaiTrackTokenizer
from model import MaiGenerator
import model as model_module
from targets import build_aux_targets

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
    # Training (bs=1, accum=12 → ~15-17GB, fits 23GB 4090)
    "batch_size": 1, "grad_accum_steps": 12,
    "dynamic_batching": True,
    "max_batch_tokens": 5200,
    "max_batch_size": 4,
    "learning_rate": 3e-4, "weight_decay": 0.01,
    "warmup_steps": 2000, "max_epochs": 100,
    "max_chart_tokens": 4096, "max_audio_tokens": 24000,
    # 24000 audio tokens = ~160s @ 75Hz × 2-layer RVQ
    "datasets_dir": "datasets", "cache_dir": "datasets/.train_cache",
    "num_workers": 2, "seed": 42,  # 2 = multi-process DataLoader (server-safe)
    "log_interval": 50, "save_interval": 5,
    "checkpoint_dir": "checkpoints",
    "dtype": "bfloat16",          # bfloat16 for VRAM efficiency
    "use_amp": True,                # automatic mixed precision
    "grad_checkpoint": True,        # gradient checkpointing (~40% VRAM save)
    "aux_presence_weight": 0.2,
    "aux_type_weight": 0.2,
    "aux_position_weight": 0.1,
    "aux_division_weight": 0.1,
    "aux_sim_weight": 0.1,
    "aux_duration_weight": 0.1,
    "logit_chunk_size": 256,
    "logit_chunk_elements": 8_000_000,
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

    def __init__(self, config: dict, split: str = "train", quick: bool = False,
                 rebuild_index: bool = False):
        self.cfg = config
        self.split = split
        self.rebuild_index = rebuild_index
        self.cache = Path(config["cache_dir"])
        self.cache.mkdir(parents=True, exist_ok=True)
        self.samples: list[dict] = []
        self._load_or_build(quick)

    def _idx_path(self, quick: bool) -> Path:
        tag = "quick" if quick else "full"
        return self.cache / f"samples_v{TOKENIZER_VERSION}_{self.split}_{tag}.json"

    def _vocab_path(self, quick: bool) -> Path:
        tag = "quick" if quick else "full"
        return self.cache / f"config_vocab_v{TOKENIZER_VERSION}_{tag}.json"

    def _load_or_build(self, quick: bool):
        p = self._idx_path(quick)
        if p.exists() and not self.rebuild_index:
            vp = self._vocab_path(quick)
            if vp.exists():
                load_config_vocab_file(str(vp))
                print(f"[{self.split}] Loaded config vocab: total={MaiChartTokenizer.vocab_size}")
            else:
                raise FileNotFoundError(
                    f"{vp} missing. Rebuild indexes with --rebuild-cache so chart token ids match vocab."
                )
            self.samples = json.loads(p.read_text())
            print(f"[{self.split}] Loaded {len(self.samples)} samples from index")
            return
        if p.exists() and self.rebuild_index:
            p.unlink()

        print(f"[{self.split}] Building sample index...")
        ds = SongDataset(self.cfg["datasets_dir"]); ds.load(use_cache=True)
        songs = list(ds)
        if quick:
            random.seed(self.cfg["seed"]); random.shuffle(songs)
            songs = songs[:self.cfg["quick_n_songs"]]

        learned = learn_config_vocab_from_charts(
            chart for song in songs for chart in song.charts.values()
        )
        vocab_path = self._vocab_path(quick)
        save_config_vocab(str(vocab_path))
        print(f"[{self.split}] Config vocab: +{learned} learned, total={MaiChartTokenizer.vocab_size}")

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


class TokenBudgetBatchSampler(BatchSampler):
    """Batch samples by chart length so short charts can use larger batches."""

    def __init__(self, samples: list[dict], max_tokens: int, max_batch_size: int,
                 shuffle: bool = True, seed: int = 42):
        self.samples = samples
        self.max_tokens = max_tokens
        self.max_batch_size = max_batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        indices = list(range(len(self.samples)))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(indices)
        indices.sort(key=lambda i: len(self.samples[i]["chart_tokens"]))

        batches: list[list[int]] = []
        batch: list[int] = []
        max_len = 0
        for idx in indices:
            length = len(self.samples[idx]["chart_tokens"])
            new_max = max(max_len, length)
            would_exceed_tokens = batch and new_max * (len(batch) + 1) > self.max_tokens
            would_exceed_size = batch and len(batch) >= self.max_batch_size
            if would_exceed_tokens or would_exceed_size:
                batches.append(batch)
                batch = []
                max_len = 0
                new_max = length
            batch.append(idx)
            max_len = new_max
        if batch:
            batches.append(batch)

        if self.shuffle:
            rng = random.Random(self.seed + self.epoch + 9973)
            rng.shuffle(batches)
        self.epoch += 1
        yield from batches

    def __len__(self):
        count = 0
        batch_size = 0
        max_len = 0
        for s in sorted(self.samples, key=lambda x: len(x["chart_tokens"])):
            length = len(s["chart_tokens"])
            new_max = max(max_len, length)
            if batch_size and (new_max * (batch_size + 1) > self.max_tokens or
                               batch_size >= self.max_batch_size):
                count += 1
                batch_size = 0
                max_len = 0
                new_max = length
            batch_size += 1
            max_len = new_max
        return count + (1 if batch_size else 0)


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

def preprocess_audio(config: dict, quick: bool = False, force: bool = False):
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
        if cf.exists() and not force: continue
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


def _masked_cross_entropy(logits, targets, ignore_index):
    valid = targets != ignore_index
    if not valid.any():
        return logits.new_zeros(())
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           targets.reshape(-1), ignore_index=ignore_index)


def _chunked_token_loss(hidden, targets, output_head, chunk_size: int):
    valid_total = (targets != PAD).sum()
    if not valid_total.any():
        return hidden.new_zeros(())
    total = hidden.new_zeros(())
    T = hidden.shape[1]
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        logits = output_head(hidden[:, start:end, :])
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets[:, start:end].reshape(-1),
            ignore_index=PAD,
            reduction="sum",
        )
        total = total + loss_sum
    return total / valid_total.clamp_min(1)


def _auto_logit_chunk_size(hidden, vocab_size: int, cfg) -> int:
    explicit = int(cfg.get("logit_chunk_size", 0) or 0)
    budget = int(cfg.get("logit_chunk_elements", 0) or 0)
    if budget <= 0:
        return max(1, explicit or hidden.shape[1])
    auto = max(1, budget // max(1, hidden.shape[0] * vocab_size))
    if explicit > 0:
        auto = min(explicit, auto)
    return max(1, auto)


def compute_loss(outputs, targets, cfg, model=None):
    if isinstance(outputs, dict) and "hidden" in outputs:
        if model is None:
            raise ValueError("model is required when outputs contains hidden")
        token_loss = _chunked_token_loss(
            outputs["hidden"], targets, model.output_head,
            _auto_logit_chunk_size(outputs["hidden"], model.chart_vocab_size, cfg),
        )
    else:
        token_logits = outputs["token"] if isinstance(outputs, dict) else outputs
        token_loss = _masked_cross_entropy(token_logits, targets, PAD)
    if not isinstance(outputs, dict):
        return token_loss

    aux = build_aux_targets(targets)
    presence_loss = _masked_cross_entropy(outputs["presence"], aux["presence"], -100)
    type_loss = _masked_cross_entropy(outputs["type"], aux["type"], -100)
    position_loss = _masked_cross_entropy(outputs["position"], aux["position"], -100)
    division_loss = _masked_cross_entropy(outputs["division"], aux["division"], -100)
    sim_loss = _masked_cross_entropy(outputs["sim"], aux["sim"], -100)
    duration_loss = _masked_cross_entropy(outputs["duration"], aux["duration"], -100)
    return (token_loss
            + cfg.get("aux_presence_weight", 0.0) * presence_loss
            + cfg.get("aux_type_weight", 0.0) * type_loss
            + cfg.get("aux_position_weight", 0.0) * position_loss
            + cfg.get("aux_division_weight", 0.0) * division_loss
            + cfg.get("aux_sim_weight", 0.0) * sim_loss
            + cfg.get("aux_duration_weight", 0.0) * duration_loss)

def train_epoch(model, loader, opt, sch, scaler, cfg, epoch, dev, dtype):
    model.train(); tl = 0.0; tt = 0; st = time.time()
    for step, batch in enumerate(tqdm(loader, desc=f"Epoch {epoch}")):
        max_chart_id = int(batch["chart_tokens"].max().item())
        if max_chart_id >= model.chart_vocab_size:
            raise ValueError(
                f"chart token id {max_chart_id} >= model vocab {model.chart_vocab_size}. "
                "Config vocab/index mismatch; run with --rebuild-cache."
            )
        a = batch["audio_tokens"].to(dev); c = batch["chart_tokens"].to(dev)
        bp = batch["bpm"].to(dev); df = batch["difficulty"].to(dev)
        lv = batch["level_value"].to(dev); gn = batch["genre"].to(dev)
        ci, ct = c[:, :-1], c[:, 1:]

        use_amp = cfg["dtype"] in ("float16", "bfloat16")
        with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
            outputs = model(a, ci, bp, df, lv, gn, return_aux=True, return_hidden=True)
            loss = compute_loss(outputs, ct, cfg, model=model)
            loss = loss / cfg["grad_accum_steps"]

        scaler.scale(loss).backward()
        if (step + 1) % cfg["grad_accum_steps"] == 0:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()

        n = (ct != PAD).sum().item(); tl += loss.item() * cfg["grad_accum_steps"] * n; tt += n
        if step % cfg["log_interval"] == 0:
            chunk = _auto_logit_chunk_size(outputs["hidden"], model.chart_vocab_size, cfg)
            print(f"  step={step:5d} loss={tl/max(1,tt):.4f} ppl={np.exp(tl/max(1,tt)):.1f} "
                  f"lr={sch.get_last_lr()[0]:.2e} tok/s={tt/max(1,time.time()-st):.0f} "
                  f"bs={c.shape[0]} len={c.shape[1]} chunk={chunk}")
    return tl / max(1, tt)

@torch.no_grad()
def validate(model, loader, cfg, dev):
    model.eval(); tl = 0.0; tt = 0
    for batch in tqdm(loader, desc="Validating"):
        max_chart_id = int(batch["chart_tokens"].max().item())
        if max_chart_id >= model.chart_vocab_size:
            raise ValueError(
                f"chart token id {max_chart_id} >= model vocab {model.chart_vocab_size}. "
                "Config vocab/index mismatch; run with --rebuild-cache."
            )
        a = batch["audio_tokens"].to(dev); c = batch["chart_tokens"].to(dev)
        ci, ct = c[:, :-1], c[:, 1:]
        outputs = model(a, ci, batch["bpm"].to(dev), batch["difficulty"].to(dev),
                        batch["level_value"].to(dev), batch["genre"].to(dev),
                        return_aux=True, return_hidden=True)
        loss = compute_loss(outputs, ct, cfg, model=model)
        n = (ct != PAD).sum().item(); tl += loss.item() * n; tt += n
    avg = tl / max(1, tt)
    print(f"  Val loss={avg:.4f} ppl={np.exp(avg):.1f}")
    return avg

def train(config: dict, quick: bool = False, resume: str = None,
          rebuild_index: bool = False):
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

    tr_ds = MaiTrainingDataset(config, "train", quick, rebuild_index)
    vl_ds = MaiTrainingDataset(config, "val", quick, rebuild_index)
    dl_kwargs = {
        "collate_fn": collate_fn,
        "num_workers": config["num_workers"],
        "pin_memory": True,
    }
    if config["num_workers"] > 0:
        dl_kwargs.update({"persistent_workers": True, "prefetch_factor": 4})

    if config.get("dynamic_batching", False):
        tr_sampler = TokenBudgetBatchSampler(
            tr_ds.samples,
            max_tokens=int(config.get("max_batch_tokens", 5200)),
            max_batch_size=int(config.get("max_batch_size", config["batch_size"])),
            shuffle=True,
            seed=config["seed"],
        )
        vl_sampler = TokenBudgetBatchSampler(
            vl_ds.samples,
            max_tokens=int(config.get("max_batch_tokens", 5200)),
            max_batch_size=int(config.get("max_batch_size", config["batch_size"])),
            shuffle=False,
            seed=config["seed"],
        )
        tr_ld = DataLoader(tr_ds, batch_sampler=tr_sampler, **dl_kwargs)
        vl_ld = DataLoader(vl_ds, batch_sampler=vl_sampler, **dl_kwargs)
        print(f"Dynamic batching: max_batch_tokens={config.get('max_batch_tokens')} "
              f"max_batch_size={config.get('max_batch_size')}")
    else:
        tr_ld = DataLoader(tr_ds, config["batch_size"], shuffle=True, **dl_kwargs)
        vl_ld = DataLoader(vl_ds, config["batch_size"], **dl_kwargs)
    print(f"Train: {len(tr_ds)}  Val: {len(vl_ds)}")

    model = MaiGenerator(d_model=config["d_model"], enc_layers=config["enc_layers"],
        dec_layers=config["dec_layers"], heads=config["heads"],
        d_ff=config["d_ff"], dropout=config["dropout"],
        audio_downsample=config["audio_downsample"],
        use_moe=config.get("use_moe", True),
        n_experts=config.get("n_experts", 6),
        moe_layers=config.get("moe_layers", None)).to(dev)
    if "return_hidden" not in inspect.signature(model.forward).parameters:
        raise RuntimeError(
            f"Imported stale MaiGenerator from {model_module.__file__}; "
            "model.forward lacks return_hidden. Sync model.py with the chunked-logit version."
        )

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
        start_epoch = ck["epoch"] + 1
        best = ck.get("val_loss", float("inf"))
        print(f"  Epoch={ck['epoch']}  Train_loss={ck.get('train_loss','?'):.4f}  Val_loss={best:.4f}")

    for ep in range(start_epoch, config["max_epochs"] + 1):
        tl = train_epoch(model, tr_ld, opt, sch, scaler, config, ep, dev, dtype)
        vl = validate(model, vl_ld, config, dev)
        ck = {"epoch": ep, "model_state": model.state_dict(),
              "optimizer_state": opt.state_dict(), "scheduler_state": sch.state_dict(),
              "config": {**config, "config_vocab": export_config_vocab()},
              "train_loss": tl, "val_loss": vl}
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
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--dynamic-batching", action="store_true", default=None)
    p.add_argument("--no-dynamic-batching", action="store_false", dest="dynamic_batching")
    p.add_argument("--max-batch-tokens", type=int, default=None)
    p.add_argument("--max-batch-size", type=int, default=None)
    p.add_argument("--logit-chunk-size", type=int, default=None)
    p.add_argument("--logit-chunk-elements", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--preprocess-only", action="store_true")
    p.add_argument("--rebuild-cache", action="store_true",
                   help="Rebuild audio cache with --preprocess-only, or rebuild sample indexes for training")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--resume", type=str, default=None)
    args = p.parse_args()

    cfg = DEFAULT_CONFIG.copy()
    cfg["max_epochs"] = args.epochs
    cfg["learning_rate"] = args.lr
    cfg["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        cfg["grad_accum_steps"] = args.grad_accum
    if args.dynamic_batching is not None:
        cfg["dynamic_batching"] = args.dynamic_batching
    if args.max_batch_tokens is not None:
        cfg["max_batch_tokens"] = args.max_batch_tokens
    if args.max_batch_size is not None:
        cfg["max_batch_size"] = args.max_batch_size
    if args.logit_chunk_size is not None:
        cfg["logit_chunk_size"] = args.logit_chunk_size
    if args.logit_chunk_elements is not None:
        cfg["logit_chunk_elements"] = args.logit_chunk_elements
    if args.num_workers is not None:
        cfg["num_workers"] = args.num_workers

    if args.preprocess_only:
        preprocess_audio(cfg, args.quick, force=args.rebuild_cache)
    else:
        train(cfg, args.quick, args.resume, rebuild_index=args.rebuild_cache)
