"""Command-line entry point for the DL model."""
from models.lumi_common.cli import main as run
from .config import PartialMaskConfig
from .pipeline import analyze_video


def main(argv=None):
    return run(analyze_video, PartialMaskConfig, has_contrast=False, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
