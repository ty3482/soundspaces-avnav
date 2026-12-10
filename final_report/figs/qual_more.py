"""Qualitative results (appendix): the other seven recorded Replica test episodes, same layout as fig_qual."""
from pathlib import Path
import trace_fig as T

OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_qual_more.pdf"
KEYS = ["frl_apartment_4-8447", "frl_apartment_4-10867", "apartment_1-9272", "apartment_1-9365", "apartment_1-23350",
        "apartment_1-26637", "apartment_1-30532"]


def picks(n):
    """Second step, a quarter and 60% of the way, and the last step."""
    return [1, int(0.25 * n), int(0.6 * n), n - 1]


if __name__ == "__main__":
    eps = [(k, picks(len(T.load(k)[1])), int(k.startswith("frl")), None) for k in KEYS]
    T.render(eps, OUT)
