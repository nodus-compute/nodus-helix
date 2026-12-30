#!/usr/bin/env python3
"""Generate assets/banner.svg, the nodus-helix README hero banner.

Deterministic: same output every run. Layout matches the nodus-loom header
visual language (mark on the left, bold lowercase wordmark, small
letter-spaced "BY NODUS COMPUTE" beneath), on a rounded dark card.
"""
import math
import os

W, H = 1200, 260
CARD_FILL = "#0a0a0a"
INK = "#ffffff"
MUTED = "#9ca3af"
FONT = "-apple-system,BlinkMacSystemFont,Inter,Segoe UI,Helvetica,Arial,sans-serif"

CX, CY = 158.0, 130.0
RING_R = 62.0
STRAND_R = 58.0
STRAND_AMP = 23.0
STROKE = 4.0


def strand(sign: float) -> str:
    pts = []
    n = 48
    for k in range(n + 1):
        t = k / n
        x = CX - STRAND_R + 2 * STRAND_R * t
        y = CY + sign * STRAND_AMP * math.sin(2 * math.pi * t)
        pts.append((x, y))
    return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)


def build() -> str:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'  <rect width="{W}" height="{H}" rx="24" fill="{CARD_FILL}"/>',
        '  <g fill="none" stroke="%s" stroke-width="%g" stroke-linecap="round" stroke-linejoin="round">'
        % (INK, STROKE),
        f'    <circle cx="{CX:g}" cy="{CY:g}" r="{RING_R:g}"/>',
        f'    <path d="{strand(1.0)}"/>',
        f'    <path d="{strand(-1.0)}"/>',
        "  </g>",
        f'  <text x="286" y="140" font-family="{FONT}" font-size="92" font-weight="700" letter-spacing="-3" fill="{INK}">nodus-helix</text>',
        f'  <text x="292" y="192" font-family="{FONT}" font-size="17" font-weight="500" letter-spacing="3.4" fill="{MUTED}">BY NODUS COMPUTE</text>',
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
