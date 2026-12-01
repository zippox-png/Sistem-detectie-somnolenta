"""Construieste setul de date pentru clasificarea ML din videoclipurile UTA-RLDD.

    python scripts/build_dataset.py D:/RLDD
    python scripts/build_dataset.py D:/RLDD --limit 3          # proba pe 3 clipuri
    python scripts/build_dataset.py D:/RLDD --workers 4        # 4 procese in paralel
    python scripts/build_dataset.py --skip-extract --window 30 --step 15

Pe arhive (cand nu incap toate videoclipurile pe disc):
    python scripts/build_dataset.py videos/Fold1_part1 --extract-only   # apoi stergi videoclipurile
    python scripts/build_dataset.py videos/Fold1_part2 --extract-only
    ...
    python scripts/build_dataset.py --skip-extract                      # ferestre din toate cadrele

Pasul 1 scrie cate un fisier data/frames/<video_id>.parquet (un rand pe cadru).
E lent (MediaPipe pe ~30 de ore de video), dar se poate intrerupe: la repornire
clipurile deja procesate se sar.
Pasul 2 agrega cadrele in ferestre si scrie data/features.parquet.
Pasul 2 e rapid, deci ferestrele se pot schimba fara sa refaci pasul 1.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml.dataset import (LABEL_NAMES, discover_videos, frames_path, load_frames,
                            process_video)
from src.ml.windows import build_windows, feature_columns

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rldd_root", type=Path, nargs="?",
                   help="folderul cu videoclipuri (Fold1_part1, ...); nu trebuie la --skip-extract")
    p.add_argument("--out", type=Path, default=ROOT / "data", help="unde se scriu rezultatele")
    p.add_argument("--fps", type=float, default=15.0, help="cadre procesate pe secunda (0 = toate)")
    p.add_argument("--max-width", type=int, default=640, help="latimea maxima a cadrelor")
    p.add_argument("--window", type=float, default=60.0, help="lungimea ferestrei (s)")
    p.add_argument("--step", type=float, default=30.0, help="pasul intre ferestre (s)")
    p.add_argument("--max-face-lost", type=float, default=0.3,
                   help="elimina ferestrele in care fata lipseste in peste atatea cadre")
    p.add_argument("--workers", type=int, default=1, help="procese in paralel la pasul 1")
    p.add_argument("--limit", type=int, default=None, help="proceseaza doar primele N clipuri")
    p.add_argument("--overwrite", action="store_true", help="refa si clipurile deja procesate")
    p.add_argument("--skip-extract", action="store_true",
                   help="doar pasul 2: ferestre din toate fisierele din <out>/frames")
    p.add_argument("--extract-only", action="store_true", help="doar pasul 1 (fara ferestre)")
    return p.parse_args()


def extract_all(videos, args):
    fps = args.fps or None
    total = len(videos)
    started = time.perf_counter()

    def report(i, result):
        video_id, info, seconds = result
        print(f"[{i}/{total}] {video_id}: {info}" + (f" ({seconds:.0f} s)" if seconds else ""))

    if args.workers <= 1:
        for i, meta in enumerate(videos, 1):
            print(f"[{i}/{total}] {meta['video_id']} <- {meta['path']}")
            report(i, process_video(meta, args.out, fps, args.max_width, args.overwrite,
                                    log_every_s=120.0))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process_video, meta, args.out, fps, args.max_width,
                                   args.overwrite) for meta in videos]
            for i, fut in enumerate(as_completed(futures), 1):
                report(i, fut.result())
    print(f"Pasul 1 gata in {(time.perf_counter() - started) / 60:.1f} min")


def load_all(paths):
    for path in paths:
        if not path.exists():
            print(f"  lipseste {path.name}, sar peste")
            continue
        loaded_meta, frames = load_frames(path)
        if loaded_meta is None:
            print(f"  {path.name} e gol, sar peste")
            continue
        yield loaded_meta, frames


def summarize(df):
    print(f"\n{len(df)} ferestre, {df['subject_id'].nunique()} subiecti, "
          f"{len(feature_columns(df))} trasaturi")
    counts = df["label"].value_counts().sort_index()
    for label, n in counts.items():
        print(f"  {LABEL_NAMES[label]:<10} {n:6d}  ({n / len(df):.0%})")
    per_subject = df.groupby("subject_id").size()
    print(f"  ferestre pe subiect: min {per_subject.min()}, mediana {per_subject.median():.0f}, "
          f"max {per_subject.max()}")
    missing = df.groupby("subject_id")["label"].nunique()
    incomplete = missing[missing < 3]
    if len(incomplete):
        print(f"  subiecti fara toate cele 3 clase: {', '.join(incomplete.index)}")


def main():
    args = parse_args()
    if args.skip_extract and args.extract_only:
        sys.exit("--skip-extract si --extract-only nu merg impreuna")

    if args.skip_extract:
        # toate clipurile procesate vreodata, chiar daca videoclipurile au fost sterse
        paths = sorted((args.out / "frames").glob("*.parquet"))
        if not paths:
            sys.exit(f"Nu exista fisiere de cadre in {args.out / 'frames'}")
        print(f"{len(paths)} fisiere de cadre")
    else:
        if args.rldd_root is None:
            sys.exit("Da folderul cu videoclipuri (sau --skip-extract)")
        videos, skipped = discover_videos(args.rldd_root)
        if skipped:
            print(f"Ignor {len(skipped)} fisiere video cu nume necunoscut (astept 0 / 5 / 10), ex: {skipped[0]}")
        if not videos:
            sys.exit(f"Nu am gasit niciun video RLDD in {args.rldd_root}")
        if args.limit:
            videos = videos[:args.limit]
        print(f"{len(videos)} clipuri, {len({v['subject_id'] for v in videos})} subiecti")
        extract_all(videos, args)
        if args.extract_only:
            return
        paths = [frames_path(args.out, v["video_id"]) for v in videos]

    df = build_windows(load_all(paths), args.window, args.step, args.max_face_lost)
    if df.empty:
        sys.exit("Nicio fereastra valida (clipuri prea scurte sau fata nedetectata).")
    out = args.out / "features.parquet"
    df.to_parquet(out, index=False)
    print(f"Scris {out}")
    summarize(df)


if __name__ == "__main__":
    main()
