"""Recreate the frozen confirmatory split from legally obtained ImageNet files.

The TSV contains relative paths and SHA-256 digests, never image bytes.
Default mode uses symlinks; --copy makes an independent directory tree.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import shutil


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-train", type=Path, required=True,
                        help="ImageNet-100 train root with WNID subdirectories")
    parser.add_argument("--out", type=Path, required=True,
                        help="new output directory; must not already exist")
    parser.add_argument("--manifest", type=Path,
                        default=Path(__file__).parent / "data" / "confirmatory_split.tsv")
    parser.add_argument("--source-val", type=Path,
                        help="ImageNet-100 official validation root with WNID subdirectories")
    parser.add_argument("--outside-out", type=Path,
                        help="create the separate 4,871-image outside-pool evaluation set")
    parser.add_argument("--outside-manifest", type=Path,
                        default=Path(__file__).parent / "data" / "outside_pool_val.tsv")
    parser.add_argument("--copy", action="store_true",
                        help="copy images rather than create symlinks")
    parser.add_argument("--skip-sha256", action="store_true",
                        help="skip byte-level verification (faster, weaker provenance)")
    args = parser.parse_args()
    source = args.source_train.resolve(strict=True)
    if bool(args.source_val) != bool(args.outside_out):
        parser.error("--source-val and --outside-out must be supplied together")
    if args.out.exists():
        parser.error(f"output exists: {args.out}")
    if args.outside_out and args.outside_out.exists():
        parser.error(f"outside-pool output exists: {args.outside_out}")

    counts = {"train": 0, "val": 0, "eval_final": 0}
    with args.manifest.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["source_relpath", "split", "wnid", "sha256"]:
            parser.error("unexpected manifest columns")
        rows = list(reader)
    if len(rows) != 128256:
        parser.error(f"expected 128256 retained images, got {len(rows)}")
    actual = {split: sum(row["split"] == split for row in rows) for split in counts}
    expected = {"train": 115426, "val": 6415, "eval_final": 6415}
    if actual != expected:
        parser.error(f"manifest split counts differ: {actual} != {expected}")

    # Validate all paths and class labels before creating the destination.
    checked = []
    for row in rows:
        rel = Path(row["source_relpath"])
        if (len(rel.parts) != 3 or ".." in rel.parts or rel.is_absolute() or
                rel.parts[0] != "train" or
                rel.parts[1] != row["wnid"] or
                row["split"] not in counts or
                not (source / rel.parts[1] / rel.parts[2]).is_file()):
            parser.error(f"invalid or missing source image: {rel}")
        src = source / rel.parts[1] / rel.parts[2]
        if not args.skip_sha256 and digest(src) != row["sha256"]:
            parser.error(f"SHA-256 mismatch: {src}")
        checked.append((src, row["split"], row["wnid"]))

    checked_val = []
    if args.source_val:
        source_val = args.source_val.resolve(strict=True)
        with args.outside_manifest.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if reader.fieldnames != ["source_relpath", "wnid", "sha256"]:
                parser.error("unexpected outside-pool manifest columns")
            outside_rows = list(reader)
        if len(outside_rows) != 4871:
            parser.error(f"expected 4871 outside-pool images, got {len(outside_rows)}")
        for row in outside_rows:
            rel = Path(row["source_relpath"])
            if (len(rel.parts) != 3 or ".." in rel.parts or rel.is_absolute() or
                    rel.parts[:2] != ("val", row["wnid"])):
                parser.error(f"invalid official-val path: {rel}")
            src = source_val / rel.parts[1] / rel.parts[2]
            if not src.is_file():
                parser.error(f"missing official-val image: {src}")
            if not args.skip_sha256 and digest(src) != row["sha256"]:
                parser.error(f"SHA-256 mismatch: {src}")
            checked_val.append((src, row["wnid"]))
        expected_classes = {row["wnid"] for row in rows}
        if {wnid for _, wnid in checked_val} != expected_classes:
            parser.error("outside-pool class set differs from confirmatory split")

    args.out.mkdir(parents=True)
    for index, (src, split, wnid) in enumerate(checked, 1):
        dst = args.out / split / wnid / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if args.copy:
            shutil.copy2(src, dst)
        else:
            dst.symlink_to(src)
        counts[split] += 1
        if index % 10000 == 0:
            print(f"processed {index}/{len(checked)}", flush=True)
    if counts != expected:
        raise RuntimeError(f"split counts differ: {counts} != {expected}")
    print(f"ready: {args.out} {counts}")

    if args.source_val:
        args.outside_out.mkdir(parents=True)
        for src, wnid in checked_val:
            dst = args.outside_out / wnid / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if args.copy:
                shutil.copy2(src, dst)
            else:
                dst.symlink_to(src)
        print(f"ready: {args.outside_out} {len(checked_val)} images")


if __name__ == "__main__":
    main()
