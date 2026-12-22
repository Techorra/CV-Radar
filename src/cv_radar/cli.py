"""Command-line entry point."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from .agent import (
    DEFAULT_FALLBACK_MODELS,
    DEFAULT_MODEL,
    Screener,
    ScreeningSummary,
    VisionNotSupportedError,
)
from .key_rotator import (
    FailoverRunner,
    KeyConfigurationError,
    KeyRotator,
    load_api_keys,
    redact,
)
from .tools import ANYWHERE, InputError


def _batch_size(value: str) -> int:
    number = int(value)
    if not 1 <= number <= 15:
        raise argparse.ArgumentTypeError("must be between 1 and 15")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cv-radar", description="Screen PDF CVs against a hiring ad image."
    )
    parser.add_argument("--cv-dir", type=Path, default=Path("CVs"))
    parser.add_argument("--ad-dir", type=Path, default=Path("ad"))
    parser.add_argument("--ad-image", type=Path, help="use this ad image instead of --ad-dir")
    parser.add_argument(
        "--location",
        help="shortlist only people in or near this place, such as 'Berlin' or 'Leeds or York', "
        "or 'anywhere'; default: CV_RADAR_LOCATION from .env, else the location in the ad",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="default: %(default)s")
    parser.add_argument(
        "--fallback-models",
        default=",".join(DEFAULT_FALLBACK_MODELS),
        help="comma-separated models tried when --model is unavailable ('' for none)",
    )
    parser.add_argument("--batch-size", type=_batch_size, default=10, help="1-15, default: 10")
    parser.add_argument(
        "--output-json", type=Path, default=Path("outputs/screening_all_evaluations.json")
    )
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/perfect_candidates.csv"))
    parser.add_argument(
        "--api-keys",
        help="comma-separated keys; prefer .env, since arguments are kept in shell history",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show progress details")
    return parser


def _print_summary(summary: ScreeningSummary, args: argparse.Namespace) -> None:
    print(
        f"\nCVs found: {summary.total} | evaluated now: {summary.evaluated} | "
        f"from checkpoint: {summary.reused} | duplicates: {summary.duplicates}"
    )
    for name, why in summary.unreadable.items():
        print(f"  Needs manual review: {name}: {why}")
    for name in summary.failed:
        print(f"  Not evaluated, will retry next run: {name}")
    print(f"Target location: {summary.target_location or ANYWHERE}")
    print(f"Shortlisted: {summary.shortlisted} -> {args.output_csv}")
    print(f"All evaluations -> {args.output_json}")


def main(argv: Sequence[str] | None = None) -> int:
    """Return 0 on success, 1 on a setup error, 2 if some CVs were left unevaluated."""
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # names may not fit the Windows code page
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logging.getLogger("cv_radar").setLevel(logging.INFO if args.verbose else logging.WARNING)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    load_dotenv(find_dotenv(usecwd=True))

    try:
        keys = load_api_keys(args.api_keys)
        location = os.environ.get("CV_RADAR_LOCATION") if args.location is None else args.location
        fallbacks = [m.strip() for m in args.fallback_models.split(",") if m.strip()]
        summary = Screener(
            FailoverRunner(KeyRotator(keys), [args.model, *fallbacks]),
            cv_dir=args.cv_dir,
            ad_dir=args.ad_dir,
            ad_image=args.ad_image,
            output_json=args.output_json,
            output_csv=args.output_csv,
            batch_size=args.batch_size,
            target_location=location,
        ).run()
    except (KeyConfigurationError, InputError, VisionNotSupportedError, OSError) as error:
        print(f"Error: {redact(error)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Finished work is saved; run again to resume.", file=sys.stderr)
        return 130

    _print_summary(summary, args)
    if summary.stopped_reason:
        print(f"Stopped early: {summary.stopped_reason}", file=sys.stderr)
        print("Progress is saved. Run the same command later to resume.", file=sys.stderr)
    return 2 if summary.stopped_reason or summary.failed else 0


if __name__ == "__main__":
    sys.exit(main())
