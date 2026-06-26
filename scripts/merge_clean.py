"""
Convert clean generated chart tokens into training cache format for retraining.

Usage:
    python scripts/merge_clean.py --clean datasets/.refine_cache/clean_val.json --output datasets/.train_cache/clean_samples.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", type=str, required=True, help="clean_val.json from adversarial_refine")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    clean = json.loads(Path(args.clean).read_text())
    if args.max_samples > 0:
        clean = clean[:args.max_samples]

    # Convert to training index format (same as MaiTrainingDataset samples)
    samples = []
    for c in clean:
        samples.append({
            "audio_file": f"audio_{c['song_id']}.pt",  # reuse cached audio
            "chart_tokens": c["tokens"],
            "bpm": c["bpm"],
            "difficulty": c["difficulty"],
            "level_value": c["level"],
            "genre": 0,
            "song_id": c["song_id"],
            "_source": "generated_clean",  # tag for filtering
        })

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(samples, ensure_ascii=False))
    print(f"Saved {len(samples)} clean samples to {args.output}")


if __name__ == "__main__":
    main()
