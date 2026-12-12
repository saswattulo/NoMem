# NoMem brand assets

Generated from the brand direction plan: https://claude.ai/artifact/FdSoqCRDpCiXdzbtU5Xzd7
(logo, icon and palette decisions, with the reasoning behind each).

- **Icon**: stacked cards — three overlapping index-card shapes, the front
  one filled. Reads as "memory, plainly stored and retrieved," not an
  abstract AI glyph.
- **Wordmark**: a custom 5×7 dot-matrix display face, drawn letter by
  letter rather than set in an existing font — it echoes the dot/token
  grid NoMem's own CLI already draws in `ctx.explain()`. "NO" is always
  brand-teal, "MEM" is always ink.
- **Palette**: dark (`#0b0f14` bg / `#2dd4bf` teal / `#e6edf3` ink) is
  primary; light (`#ffffff` bg / `#0f8f82` teal / `#1b1f24` ink) is for
  white-background contexts (PyPI, GitHub light theme).

## What's here and where it's used

| File | Format | Where to use it |
| --- | --- | --- |
| `logo/nomem-primary-{dark,light}.svg` / `.png` / `@2x.png` | icon + full wordmark + tagline, 960×240 | README banner (GitHub), docs site header, blog/LinkedIn graphics |
| `logo/nomem-compact-{dark,light}.svg` / `.png` / `@2x.png` | icon + wordmark, no tagline, 480×120 | PyPI project header, CONTRIBUTING.md, release notes |
| `icon/nomem-icon.svg` + `nomem-icon-{512,256,128,64}.png` | full stacked-card mark, dark tile | GitHub repo social avatar, MCP Registry listing icon, Discord/Slack community icon |
| `icon/nomem-icon-light.svg` + `nomem-icon-light-512.png` | same, light tile | anywhere a white-background icon tile is required |
| `icon/nomem-icon-flat.svg` + `nomem-icon-flat-{48,32,16}.png` | single-card flattened mark (full stack doesn't read below ~32px) | favicon source, terminal-emulator tab icon |
| `icon/favicon.ico` | 16/32/48 multi-size ICO, built from the flattened PNGs | `<link rel="icon">` for a future docs site |
| `badge/nomem-badge.svg` | single flattened card, transparent bg, 20×20 | npm/PyPI-style badges, MCP registry `server.json` `icon` field |
| `social/nomem-og-preview.svg` / `.png` | 1280×640 | GitHub repo Settings → Social preview; link unfurls in Slack/X/LinkedIn |

To put the primary lockup at the top of `README.md` so it switches with
GitHub's light/dark theme (PyPI has no dark mode, so it always falls back
to the plain `<img>`):

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="branding/logo/nomem-primary-dark.png">
  <img alt="NoMem" src="branding/logo/nomem-primary-light.png">
</picture>
```

## Still open (see the plan doc for full reasoning)

1. The two-tone wordmark flattens to one color below ~28px tall.
2. Current wordmark uses a 5×7 dot grid per letter — a denser 7×9 grid is
   worth comparing before anything downstream (badges, favicons) locks in
   on today's letterforms.
3. Confirm the light-theme teal (`#0f8f82`, darkened for 4.5:1 contrast on
   white) still reads as "the same brand" as the dark-theme teal.

## Regenerating

The SVGs are generated (fixed hex colors, no CSS variables) and then
rasterized with headless Chromium:

```
python3 branding/scripts/generate_svgs.py
node branding/scripts/render.js   # requires the `playwright` npm package
```

`favicon.ico` is rebuilt from the flattened 16/32/48 PNGs with Pillow:

```python
from PIL import Image
im16, im32, im48 = (Image.open(f"branding/icon/nomem-icon-flat-{n}.png") for n in (16, 32, 48))
im48.save("branding/icon/favicon.ico", format="ICO", sizes=[(16,16),(32,32),(48,48)], append_images=[im16, im32])
```
