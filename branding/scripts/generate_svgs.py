#!/usr/bin/env python3
"""Generates the static (fixed-color) brand SVGs under branding/.
Re-run after any change to the brand direction doc's tokens or marks:
    python3 branding/scripts/generate_svgs.py && node branding/scripts/render.js
"""
import os

OUT = os.path.join(os.path.dirname(__file__), "..")

DARK = dict(bg="#0b0f14", panel="#11161d", border="#262c35", ink="#e6edf3",
            ink_muted="#8b98a5", teal="#2dd4bf")
LIGHT = dict(bg="#ffffff", panel="#f6f8fa", border="#d0d7de", ink="#1b1f24",
             ink_muted="#6e7781", teal="#0f8f82")

WORDMARK_GROUPS = """
<g fill="{teal}">
  <rect x="0" y="6" width="8" height="8" rx="1"/><rect x="40" y="6" width="8" height="8" rx="1"/>
  <rect x="0" y="16" width="8" height="8" rx="1"/><rect x="10" y="16" width="8" height="8" rx="1"/><rect x="40" y="16" width="8" height="8" rx="1"/>
  <rect x="0" y="26" width="8" height="8" rx="1"/><rect x="10" y="26" width="8" height="8" rx="1"/><rect x="40" y="26" width="8" height="8" rx="1"/>
  <rect x="0" y="36" width="8" height="8" rx="1"/><rect x="20" y="36" width="8" height="8" rx="1"/><rect x="40" y="36" width="8" height="8" rx="1"/>
  <rect x="0" y="46" width="8" height="8" rx="1"/><rect x="20" y="46" width="8" height="8" rx="1"/><rect x="40" y="46" width="8" height="8" rx="1"/>
  <rect x="0" y="56" width="8" height="8" rx="1"/><rect x="30" y="56" width="8" height="8" rx="1"/><rect x="40" y="56" width="8" height="8" rx="1"/>
  <rect x="0" y="66" width="8" height="8" rx="1"/><rect x="40" y="66" width="8" height="8" rx="1"/>
  <rect x="78" y="6" width="8" height="8" rx="1"/><rect x="88" y="6" width="8" height="8" rx="1"/><rect x="98" y="6" width="8" height="8" rx="1"/>
  <rect x="68" y="16" width="8" height="8" rx="1"/><rect x="108" y="16" width="8" height="8" rx="1"/>
  <rect x="68" y="26" width="8" height="8" rx="1"/><rect x="108" y="26" width="8" height="8" rx="1"/>
  <rect x="68" y="36" width="8" height="8" rx="1"/><rect x="108" y="36" width="8" height="8" rx="1"/>
  <rect x="68" y="46" width="8" height="8" rx="1"/><rect x="108" y="46" width="8" height="8" rx="1"/>
  <rect x="68" y="56" width="8" height="8" rx="1"/><rect x="108" y="56" width="8" height="8" rx="1"/>
  <rect x="78" y="66" width="8" height="8" rx="1"/><rect x="88" y="66" width="8" height="8" rx="1"/><rect x="98" y="66" width="8" height="8" rx="1"/>
</g>
<g fill="{ink}">
  <rect x="136" y="6" width="8" height="8" rx="1"/><rect x="176" y="6" width="8" height="8" rx="1"/>
  <rect x="136" y="16" width="8" height="8" rx="1"/><rect x="146" y="16" width="8" height="8" rx="1"/><rect x="166" y="16" width="8" height="8" rx="1"/><rect x="176" y="16" width="8" height="8" rx="1"/>
  <rect x="136" y="26" width="8" height="8" rx="1"/><rect x="156" y="26" width="8" height="8" rx="1"/><rect x="176" y="26" width="8" height="8" rx="1"/>
  <rect x="136" y="36" width="8" height="8" rx="1"/><rect x="156" y="36" width="8" height="8" rx="1"/><rect x="176" y="36" width="8" height="8" rx="1"/>
  <rect x="136" y="46" width="8" height="8" rx="1"/><rect x="176" y="46" width="8" height="8" rx="1"/>
  <rect x="136" y="56" width="8" height="8" rx="1"/><rect x="176" y="56" width="8" height="8" rx="1"/>
  <rect x="136" y="66" width="8" height="8" rx="1"/><rect x="176" y="66" width="8" height="8" rx="1"/>
  <rect x="204" y="6" width="8" height="8" rx="1"/><rect x="214" y="6" width="8" height="8" rx="1"/><rect x="224" y="6" width="8" height="8" rx="1"/><rect x="234" y="6" width="8" height="8" rx="1"/><rect x="244" y="6" width="8" height="8" rx="1"/>
  <rect x="204" y="16" width="8" height="8" rx="1"/>
  <rect x="204" y="26" width="8" height="8" rx="1"/>
  <rect x="204" y="36" width="8" height="8" rx="1"/><rect x="214" y="36" width="8" height="8" rx="1"/><rect x="224" y="36" width="8" height="8" rx="1"/><rect x="234" y="36" width="8" height="8" rx="1"/>
  <rect x="204" y="46" width="8" height="8" rx="1"/>
  <rect x="204" y="56" width="8" height="8" rx="1"/>
  <rect x="204" y="66" width="8" height="8" rx="1"/><rect x="214" y="66" width="8" height="8" rx="1"/><rect x="224" y="66" width="8" height="8" rx="1"/><rect x="234" y="66" width="8" height="8" rx="1"/><rect x="244" y="66" width="8" height="8" rx="1"/>
  <rect x="272" y="6" width="8" height="8" rx="1"/><rect x="312" y="6" width="8" height="8" rx="1"/>
  <rect x="272" y="16" width="8" height="8" rx="1"/><rect x="282" y="16" width="8" height="8" rx="1"/><rect x="302" y="16" width="8" height="8" rx="1"/><rect x="312" y="16" width="8" height="8" rx="1"/>
  <rect x="272" y="26" width="8" height="8" rx="1"/><rect x="292" y="26" width="8" height="8" rx="1"/><rect x="312" y="26" width="8" height="8" rx="1"/>
  <rect x="272" y="36" width="8" height="8" rx="1"/><rect x="292" y="36" width="8" height="8" rx="1"/><rect x="312" y="36" width="8" height="8" rx="1"/>
  <rect x="272" y="46" width="8" height="8" rx="1"/><rect x="312" y="46" width="8" height="8" rx="1"/>
  <rect x="272" y="56" width="8" height="8" rx="1"/><rect x="312" y="56" width="8" height="8" rx="1"/>
  <rect x="272" y="66" width="8" height="8" rx="1"/><rect x="312" y="66" width="8" height="8" rx="1"/>
</g>
"""

def wordmark(theme, scale, x, y):
    body = WORDMARK_GROUPS.format(teal=theme["teal"], ink=theme["ink"])
    return f'<g transform="translate({x},{y}) scale({scale})">{body}</g>'

def cards_icon(theme, cx, cy, scale, flat=False):
    """Stacked-card icon, local coords 0..44, placed via transform."""
    t = theme
    if flat:
        inner = f'''
        <rect x="12" y="9" width="26" height="18" rx="3" fill="{t['teal']}"/>
        '''
    else:
        inner = f'''
        <g transform="rotate(-8 22 22)"><rect x="6" y="20" width="26" height="18" rx="3" stroke="{t['border']}" stroke-width="2"/></g>
        <g transform="rotate(-3 22 22)"><rect x="9" y="15" width="26" height="18" rx="3" stroke="{t['border']}" stroke-width="2"/></g>
        <rect x="12" y="9" width="26" height="18" rx="3" fill="{t['teal']}"/>
        <circle cx="25" cy="18" r="2.4" fill="{t['bg']}"/>
        '''
    return f'<g transform="translate({cx},{cy}) scale({scale})">{inner}</g>'

def write(path, content):
    full = os.path.join(OUT, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w") as f:
        f.write(content.strip() + "\n")
    print("wrote", full)

def lockup_svg(theme, w, h, icon_px, icon_xy, word_scale, word_xy, tagline, compact=False):
    ix, iy = icon_xy
    icon = cards_icon(theme, ix, iy, icon_px / 44)
    wx, wy = word_xy
    word = wordmark(theme, word_scale, wx, wy)
    tagline_svg = ""
    if tagline:
        tagline_svg = f'<text x="{wx}" y="{wy + 84*word_scale + 34}" font-family="JetBrains Mono, ui-monospace, monospace" font-size="24" fill="{theme["ink_muted"]}" letter-spacing="0.5">{tagline}</text>'
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="{w}" height="{h}" fill="{theme['bg']}"/>
  {icon}
  {word}
  {tagline_svg}
</svg>'''

# Primary lockup — 960x240, icon + wordmark + tagline
for name, theme in [("dark", DARK), ("light", LIGHT)]:
    svg = lockup_svg(theme, 960, 240, 130, (40, 55), 1.9, (200, 42), "LLM-free memory for agents")
    write(f"logo/nomem-primary-{name}.svg", svg)

# Compact lockup — 480x120, icon + wordmark, no tagline
for name, theme in [("dark", DARK), ("light", LIGHT)]:
    svg = lockup_svg(theme, 480, 120, 64, (16, 28), 0.95, (100, 21), None)
    write(f"logo/nomem-compact-{name}.svg", svg)

# Standalone icon tile — 512x512, full stacked-card mark, rounded-square tile bg
def icon_tile_svg(theme, flat=False):
    inset = 56
    size = 512 - inset * 2
    icon = cards_icon(theme, inset, inset, size / 44, flat=flat)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
  <rect width="512" height="512" rx="96" fill="{theme['bg']}"/>
  {icon}
</svg>'''

write("icon/nomem-icon.svg", icon_tile_svg(DARK))
write("icon/nomem-icon-light.svg", icon_tile_svg(LIGHT))
write("icon/nomem-icon-flat.svg", icon_tile_svg(DARK, flat=True))

# Badge mark — 20x20, transparent background, single flattened card
def badge_svg(theme):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 44 44">
  <rect x="9" y="12" width="30" height="20" rx="4" fill="{theme['teal']}"/>
</svg>'''

write("badge/nomem-badge.svg", badge_svg(DARK))

# OG / social preview — 1280x640
def og_preview_svg(theme):
    t = theme
    # dot grid sits in the gap column between the name block (ends ~x=641)
    # and the color blocks (start x=780) — never overlaps either
    dots = []
    gx, gy, pitch = 690, 160, 16
    for r in range(10):
        for c in range(4):
            dots.append(f'<circle cx="{gx+c*pitch}" cy="{gy+r*pitch}" r="2.4"/>')
    dots_svg = "".join(dots)
    # icon echoed small, centered inside the teal block
    teal_cx, teal_cy = 780 + 190, 50 + 115
    icon_size = 92
    icon = cards_icon(t, teal_cx - icon_size / 2, teal_cy - icon_size / 2, icon_size / 44)
    word_scale = 1.7
    word_x, word_y = 80, 420
    tagline_y = word_y + 84 * word_scale + 38
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="640" viewBox="0 0 1280 640">
  <!--
    derivation —
    blocks: brand-teal full-value block (780,50,380x230) — biggest, the one
      color people know this brand by; ink block (780,310,230x160) + a
      border-tint relief block (1030,310,230x160) stepped beside it, all on
      the space-4 (16px) grid, radius-md (16) corners
    arrangement: blocks stacked top-right (x>=780), name bottom-left,
      nothing crosses between x=641 (end of the longest name line) and
      x=780 (start of the blocks)
    pattern: a 4x10 dot grid at 16px pitch in border color, filling that
      gap column — NoMem's own token/context budget grid (ctx.explain()),
      not a generic texture
    name: "NoMem", custom dot-matrix display face @1.7x, ink/teal split,
      bottom-left; tagline beneath in ink-muted
  -->
  <rect width="1280" height="640" fill="{t['bg']}"/>
  <g fill="{t['border']}" opacity="0.9">{dots_svg}</g>
  <rect x="780" y="310" width="230" height="160" rx="16" fill="{t['ink']}"/>
  <rect x="1030" y="310" width="230" height="160" rx="16" fill="{t['border']}" opacity="0.55"/>
  <rect x="780" y="50" width="380" height="230" rx="16" fill="{t['teal']}"/>
  {icon}
  {wordmark(t, word_scale, word_x, word_y)}
  <text x="{word_x + 4}" y="{tagline_y}" font-family="JetBrains Mono, ui-monospace, monospace" font-size="28" fill="{t['ink_muted']}" letter-spacing="0.5">LLM-free memory for agents</text>
</svg>'''

write("social/nomem-og-preview.svg", og_preview_svg(DARK))

print("done")
