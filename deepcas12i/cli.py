"""Command line: python -m deepcas12i score windows.tsv -o scores.tsv"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

import pandas as pd

from . import DEFAULT_MODELS, __version__, score, verify_all_checksums


def main(argv: Optional[List[str]] = None) -> int:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    parser = argparse.ArgumentParser(prog="python -m deepcas12i", description=__doc__)
    parser.add_argument("--version", action="version", version=f"deepcas12i {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("score", help="score 34 nt target windows with Activity and Spectrum")
    run.add_argument("input", type=Path, help="tab-separated file with a Sequence2 column")
    run.add_argument("-o", "--output", type=Path, required=True, help="tab-separated file to write")
    run.add_argument(
        "--models",
        type=Path,
        default=DEFAULT_MODELS,
        help="folder containing activity/ and spectrum/ model subdirectories",
    )
    run.add_argument("--batch-size", type=int, default=512)
    run.add_argument("--keep-features", action="store_true", help="also write the 20 computed features")
    run.add_argument(
        "--use-existing-features",
        action="store_true",
        help="use the 20 precomputed biophysical feature columns from the input table",
    )
    run.add_argument("--verify", action="store_true", help="check all model files against SHA256SUMS first")
    args = parser.parse_args(argv)

    if args.verify:
        verify_all_checksums(args.models)
    table = pd.read_csv(args.input, sep="\t")
    result = score(
        table,
        args.models,
        keep_features=args.keep_features,
        use_existing_features=args.use_existing_features,
        batch_size=args.batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, sep="\t", index=False, float_format="%.8g")
    print(f"scored {len(result)} windows -> {args.output}")
    return 0
