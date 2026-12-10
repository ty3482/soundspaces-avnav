"""Qualitative results (main text): belief, own map and plan on three recorded Replica test episodes."""
from pathlib import Path
import trace_fig as T

OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_qual.pdf"
EPS = [("frl_apartment_4-15754", [1, 11, 27, 45], 1, None),
       ("apartment_1-6808", [1, 10, 24, 39], 0, None),
       ("apartment_1-22097", [1, 3, 17, 95], 0, None)]
NOTES = {(1, 1): "one-step wrong peak outside the house",
         (2, 2): "on the source, no STOP yet",
         (2, 3): "STOP, 78 steps later"}

if __name__ == "__main__":
    T.render(EPS, OUT, NOTES)
