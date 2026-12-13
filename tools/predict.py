"""Run inference from a source checkout; historical default is F_S."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mscr_ferret.cli import main as predict


def main():
    predict(default_model="fs")


if __name__ == "__main__":
    main()
