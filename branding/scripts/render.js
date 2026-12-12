// Rasterizes the branding SVGs (written by generate_svgs.py) to PNG.
// Requires the `playwright` npm package and a Chromium build. Set
// PW_CHROMIUM_PATH to a local Chromium executable if `chromium.launch()`
// without an executablePath doesn't find one on your machine.
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');

const ROOT = path.join(__dirname, '..');

const jobs = [
  // [svg relative path, [[outPngRelPath, width, height, deviceScale], ...]]
  ['logo/nomem-primary-dark.svg', [['logo/nomem-primary-dark.png', 960, 240, 1], ['logo/nomem-primary-dark@2x.png', 960, 240, 2]]],
  ['logo/nomem-primary-light.svg', [['logo/nomem-primary-light.png', 960, 240, 1], ['logo/nomem-primary-light@2x.png', 960, 240, 2]]],
  ['logo/nomem-compact-dark.svg', [['logo/nomem-compact-dark.png', 480, 120, 1], ['logo/nomem-compact-dark@2x.png', 480, 120, 2]]],
  ['logo/nomem-compact-light.svg', [['logo/nomem-compact-light.png', 480, 120, 1], ['logo/nomem-compact-light@2x.png', 480, 120, 2]]],
  ['icon/nomem-icon.svg', [
    ['icon/nomem-icon-512.png', 512, 512, 1],
    ['icon/nomem-icon-256.png', 256, 256, 1],
    ['icon/nomem-icon-128.png', 128, 128, 1],
    ['icon/nomem-icon-64.png', 64, 64, 1],
  ]],
  ['icon/nomem-icon-light.svg', [['icon/nomem-icon-light-512.png', 512, 512, 1]]],
  ['icon/nomem-icon-flat.svg', [
    ['icon/nomem-icon-flat-48.png', 48, 48, 1],
    ['icon/nomem-icon-flat-32.png', 32, 32, 1],
    ['icon/nomem-icon-flat-16.png', 16, 16, 1],
  ]],
  ['social/nomem-og-preview.svg', [['social/nomem-og-preview.png', 1280, 640, 1]]],
];

(async () => {
  const launchOpts = { headless: true, args: ['--no-sandbox'] };
  if (process.env.PW_CHROMIUM_PATH) launchOpts.executablePath = process.env.PW_CHROMIUM_PATH;
  const browser = await chromium.launch(launchOpts);
  for (const [svgRel, outputs] of jobs) {
    const svgPath = path.join(ROOT, svgRel);
    const svg = fs.readFileSync(svgPath, 'utf8');
    for (const [outRel, w, h, scale] of outputs) {
      const page = await browser.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: scale });
      // Force the inlined SVG to fill the viewport instead of rendering at its
      // native width/height and letting the viewport crop it.
      const scaledSvg = svg.replace(/<svg ([^>]*)width="[0-9.]+"([^>]*)height="[0-9.]+"/, '<svg $1width="100%"$2height="100%"');
      const html = `<!DOCTYPE html><html><head><style>html,body{margin:0;padding:0;}svg{display:block;}</style></head><body>${scaledSvg}</body></html>`;
      await page.setContent(html);
      const outPath = path.join(ROOT, outRel);
      fs.mkdirSync(path.dirname(outPath), { recursive: true });
      await page.screenshot({ path: outPath });
      await page.close();
      console.log('rendered', outRel);
    }
  }
  await browser.close();
})();
