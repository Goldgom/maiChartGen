"""
Demo & test script for mai_parser.

Usage:
    python demo.py                    # Parse a single file, show details
    python demo.py --scan             # Scan and show dataset stats
    python demo.py --full             # Full parse + stats
    python demo.py --tensor           # Test tensor conversion
    python demo.py --filter SD 10 14 # Filter SD songs level 10-14
"""

import sys
from pathlib import Path

# Add parent to path for local imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mai_parser import (
    Cabinet,
    Chart,
    Difficulty,
    Song,
    SongDataset,
    TouchNote,
    chart_to_sequence,
    chart_to_tensor,
    note_to_vector,
    parse_maidata_file,
    HAS_TORCH,
)


def demo_single_file():
    """Parse a single maidata.txt and print details."""
    test_file = Path("datasets/10/maidata.txt")
    if not test_file.exists():
        # Try to find any available file
        ds_root = Path("datasets")
        if ds_root.exists():
            for item in ds_root.iterdir():
                if item.is_dir():
                    candidate = item / "maidata.txt"
                    if candidate.exists():
                        test_file = candidate
                        break

    if not test_file.exists():
        print("ERROR: No maidata.txt found under datasets/")
        print("Run copy_mai.py first to populate the datasets folder.")
        return

    print(f"Parsing: {test_file}")
    song = parse_maidata_file(test_file)

    print(f"\n{'='*60}")
    print(f"Song ID:    {song.song_id}")
    print(f"Title:      {song.title}")
    print(f"Clean:      {song.title_clean}")
    print(f"Artist:     {song.artist}")
    print(f"BPM:        {song.bpm}")
    print(f"Genre:      {song.genre}")
    print(f"Cabinet:    {song.cabinet.value}")
    print(f"Version:    {song.version}")
    print(f"Tags:       {song.tags}")
    print(f"Is FULLTOUCH: {song.is_fulltouch}")

    print(f"\n--- Charts ---")
    for idx in sorted(song.charts.keys()):
        chart = song.charts[idx]
        diff_name = Difficulty.from_index(idx).name
        print(f"\n  [{diff_name}] lv{chart.level}  by {chart.charter or '?'}")
        print(f"    Notes: {chart.note_count} "
              f"(T:{chart.tap_count} H:{chart.hold_count} "
              f"S:{chart.slide_count} B:{chart.break_count} "
              f"Touch:{chart.touch_count})")

        # Show first 5 notes
        if chart.notes:
            print(f"    First 5 notes:")
            for i, note in enumerate(chart.notes[:5]):
                print(f"      [{i}] {_describe_note(note)}")

    print(f"\n{'='*60}")


def _describe_note(note: TouchNote) -> str:
    """Human-readable description of a note."""
    if note.is_rest:
        return f"REST (div={note.beat_div})"
    if note.is_end:
        return "END"
    parts = []
    if note.is_touch:
        parts.append("TOUCH")
        parts.extend(note.touch_regions)
    elif note.is_break:
        parts.append("BREAK")
    elif note.is_hold:
        parts.append("HOLD")
    elif note.is_slide:
        parts.append("SLIDE")
    elif note.is_simultaneous:
        parts.append("SIMUL")
    else:
        parts.append("TAP")
    if note.positions:
        parts.append(str(note.positions))
    if note.hold_duration:
        parts.append(f"dur={note.hold_duration}")
    if note.slide_path:
        parts.append(f"path={note.slide_path}")
    return " ".join(parts)


def demo_scan():
    """Scan datasets folder without parsing."""
    ds = SongDataset("datasets")
    folders = ds.scan()
    print(f"Found {len(folders)} song folders.\n")

    # Show a few examples
    sd_count = 0
    dx_count = 0
    other = 0
    for f in folders[:10]:
        print(f"  {f.name}")
    if len(folders) > 10:
        print(f"  ... and {len(folders) - 10} more")

    # Count by naming convention
    for f in folders:
        name = f.name
        if "_DX" in name or "[DX]" in name:
            dx_count += 1
        elif "_FULLTOUCH" in name:
            other += 1
        else:
            sd_count += 1

    print(f"\nApprox SD: {sd_count}, DX: {dx_count}, FULLTOUCH/Other: {other}")


def demo_full():
    """Full parse and stats."""
    ds = SongDataset("datasets")
    ds.load(use_cache=False, progress=True)

    stats = ds.stats()
    print(f"\n{'='*60}")
    print("DATASET STATISTICS")
    print(f"{'='*60}")
    print(f"Total songs:    {stats['total_songs']}")
    print(f"SD songs:       {stats['sd_songs']}")
    print(f"DX songs:       {stats['dx_songs']}")
    print(f"Unknown cab:    {stats['unknown_cabinet']}")
    print(f"Total charts:   {stats['total_charts']}")
    print(f"Genres:         {', '.join(stats['genres'][:10])}")
    if len(stats['genres']) > 10:
        print(f"                 ... +{len(stats['genres']) - 10} more")

    print(f"\nLevel Distribution:")
    for k, v in sorted(stats['level_distribution'].items()):
        print(f"  {k}: min={v['min']:.1f} max={v['max']:.1f} avg={v['avg']:.1f}")


def demo_tensor():
    """Test tensor conversion."""
    if not HAS_TORCH:
        print("PyTorch not installed. Install with: pip install torch")
        return

    import torch

    ds = SongDataset("datasets")
    ds.load(use_cache=True)

    # Find a song with a MASTER chart
    for song in ds:
        chart = song.get_chart(Difficulty.MASTER)
        if chart and chart.notes:
            print(f"Song: {song.title_clean} [{song.song_id}]")
            print(f"  Level: {chart.level}")

            # Convert to tensor
            tensor = chart_to_tensor(chart)
            print(f"  Tensor shape: {tensor.shape}")
            print(f"  Feature dim:  {tensor.shape[1]}")

            # Show first 3 vectors
            for i in range(min(3, tensor.shape[0])):
                non_zero = (tensor[i] != 0).nonzero(as_tuple=True)[0]
                feat_str = ", ".join(
                    f"f[{j.item()}]={tensor[i][j].item():.0f}"
                    for j in non_zero[:10]
                )
                print(f"  Note[{i}]: {feat_str}")

            # Try PyTorch Dataset
            try:
                chart_ds = __import__('mai_parser.dataset', fromlist=['ChartDataset']).ChartDataset(
                    ds, difficulty=Difficulty.MASTER
                )
                print(f"\n  PyTorch ChartDataset size: {len(chart_ds)}")
                stats = chart_ds.stats()
                print(f"  Level range: {stats['level_min']} - {stats['level_max']}")
                print(f"  Avg note count: {stats['note_count_avg']:.0f}")
            except Exception as e:
                print(f"  PyTorch Dataset error: {e}")

            break


def demo_filter(cabinet_str: str = "SD",
                min_lv: float = 10.0,
                max_lv: float = 14.0):
    """Filter songs by criteria."""
    cabinet = Cabinet(cabinet_str.upper())
    ds = SongDataset("datasets")
    ds.load(use_cache=True)

    results = ds.filter(
        cabinet=cabinet,
        difficulty=Difficulty.MASTER,
        min_level=min_lv,
        max_level=max_lv,
    )

    print(f"\nFilter: cabinet={cabinet.value}, "
          f"level={min_lv}-{max_lv}, difficulty=MASTER")
    print(f"Found {len(results)} songs:\n")

    for song in results[:20]:
        chart = song.get_chart(Difficulty.MASTER)
        if chart:
            print(f"  [{song.song_id}] {song.title_clean[:30]:30s} "
                  f"lv{chart.level:<6s} {song.artist[:20]}")
    if len(results) > 20:
        print(f"  ... and {len(results) - 20} more")


if __name__ == "__main__":
    args = sys.argv[1:]

    if "--scan" in args:
        demo_scan()
    elif "--full" in args:
        demo_full()
    elif "--tensor" in args:
        demo_tensor()
    elif "--filter" in args:
        try:
            cab = args[args.index("--filter") + 1] if len(args) > 1 else "SD"
            ml = float(args[args.index("--filter") + 2]) if len(args) > 2 else 10
            mx = float(args[args.index("--filter") + 3]) if len(args) > 3 else 14
        except (ValueError, IndexError):
            cab, ml, mx = "SD", 10.0, 14.0
        demo_filter(cab, ml, mx)
    else:
        demo_single_file()
