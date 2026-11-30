// Original generic wearable illustrations (no brand features). Requires: npm install sharp
const sharp = require("sharp");
require("fs").mkdirSync("fig", { recursive: true });
const band = `<svg xmlns="http://www.w3.org/2000/svg" width="600" height="600" viewBox="0 0 600 600">
  <defs>
    <linearGradient id="strap" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2A3A44"/><stop offset="1" stop-color="#16222A"/></linearGradient>
    <linearGradient id="pod" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3B4D58"/><stop offset="1" stop-color="#1B2631"/></linearGradient>
  </defs>
  <ellipse cx="300" cy="330" rx="210" ry="150" fill="none" stroke="url(#strap)" stroke-width="70"/>
  <ellipse cx="300" cy="330" rx="210" ry="150" fill="none" stroke="#45596A" stroke-width="2" stroke-dasharray="3 9" opacity="0.6"/>
  <ellipse cx="300" cy="330" rx="245" ry="185" fill="none" stroke="#0F1A20" stroke-width="2" opacity="0.5"/>
  <rect x="200" y="140" width="200" height="120" rx="38" fill="url(#pod)" stroke="#0F1A20" stroke-width="3"/>
  <rect x="222" y="160" width="156" height="80" rx="26" fill="none" stroke="#5E7584" stroke-width="2" opacity="0.7"/>
  <circle cx="300" cy="200" r="7" fill="#800000"/>
  <g transform="translate(490,95)" stroke="#222222" stroke-width="7" stroke-linecap="round" fill="none">
    <line x1="0" y1="60" x2="0" y2="0"/><line x1="0" y1="60" x2="55" y2="60"/><line x1="0" y1="60" x2="-35" y2="95"/>
  </g>
  <g fill="#222222" font-family="Liberation Sans" font-size="30" font-weight="bold">
    <text x="480" y="82">z</text><text x="555" y="170">x</text><text x="440" y="215">y</text>
  </g>
</svg>`;
const watch = `<svg xmlns="http://www.w3.org/2000/svg" width="600" height="600" viewBox="0 0 600 600">
  <rect x="215" y="20" width="170" height="170" rx="40" fill="#8A8A8A"/>
  <rect x="215" y="410" width="170" height="170" rx="40" fill="#8A8A8A"/>
  <rect x="235" y="30" width="130" height="8" rx="4" fill="#A3A3A3"/>
  <rect x="235" y="560" width="130" height="8" rx="4" fill="#A3A3A3"/>
  <rect x="160" y="140" width="280" height="320" rx="72" fill="#1B2631"/>
  <rect x="182" y="162" width="236" height="276" rx="56" fill="#1C1C1C"/>
  <rect x="440" y="250" width="18" height="60" rx="8" fill="#1B2631"/>
  <circle cx="300" cy="275" r="72" fill="none" stroke="#333333" stroke-width="18"/>
  <circle cx="300" cy="275" r="72" fill="none" stroke="#B04040" stroke-width="18" stroke-linecap="round"
          stroke-dasharray="300 453" transform="rotate(-90 300 275)"/>
  <circle cx="300" cy="275" r="46" fill="none" stroke="#333333" stroke-width="14"/>
  <circle cx="300" cy="275" r="46" fill="none" stroke="#7F9BB3" stroke-width="14" stroke-linecap="round"
          stroke-dasharray="190 289" transform="rotate(-90 300 275)"/>
  <polyline points="212,395 236,395 248,370 262,415 276,382 290,395 330,395 342,378 356,408 370,395 388,395"
            fill="none" stroke="#C8CDD3" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"/>
</svg>`;
(async () => {
  await sharp(Buffer.from(band)).png().toFile("fig/device_band.png");
  await sharp(Buffer.from(watch)).png().toFile("fig/device_watch.png");
  console.log("ok");
})();
