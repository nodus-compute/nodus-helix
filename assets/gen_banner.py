#!/usr/bin/env python3
"""Generate assets/banner.svg, the nodus-helix README hero banner.

Deterministic: same output every run. Layout matches the nodus-loom header
visual language: a thread (horizontal line) through an outlined ring on the
left, bold lowercase tight-tracked wordmark on the same line, and the small
letter-spaced "BY NODUS COMPUTE" centered under the wordmark only, all on a
rounded dark card.
"""
import os

W, H = 1200, 260
CARD_FILL = "#0a0a0a"
INK = "#ffffff"
MUTED = "#9ca3af"
FONT = "-apple-system,BlinkMacSystemFont,Inter,Segoe UI,Helvetica,Arial,sans-serif"

CX, CY = 162.0, 130.0
RING_R = 30.0
THREAD_HALF = 95.0
STROKE = 4.0

WORD_X = 292.0
WORD_Y = 140.0
WORD_SIZE = 92
WORD_TRACK = -3
SUB_X = 536.0
SUB_Y = 192.0
SUB_SIZE = 17
SUB_TRACK = 3.4


def build() -> str:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'  <rect width="{W}" height="{H}" rx="24" fill="{CARD_FILL}"/>',
        '  <g fill="none" stroke="%s" stroke-width="%g" stroke-linecap="round">' % (INK, STROKE),
        f'    <path d="M{CX - THREAD_HALF:g} {CY:g}H{CX + THREAD_HALF:g}"/>',
        f'    <circle cx="{CX:g}" cy="{CY:g}" r="{RING_R:g}"/>',
        "  </g>",
        f'  <text x="{WORD_X:g}" y="{WORD_Y:g}" font-family="{FONT}" font-size="{WORD_SIZE}" font-weight="700" letter-spacing="{WORD_TRACK}" fill="{INK}">nodus-helix</text>',
        f'  <text x="{SUB_X:g}" y="{SUB_Y:g}" text-anchor="middle" font-family="{FONT}" font-size="{SUB_SIZE}" font-weight="500" letter-spacing="{SUB_TRACK}" fill="{MUTED}">BY NODUS COMPUTE</text>',
        "</svg>",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "banner.svg")
    with open(out, "w") as f:
        f.write(build())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
