'use strict';
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const read = name => fs.readFileSync(path.join(root, name), 'utf8');
const inputs = {
  '/*__KATEX_CSS__*/': 'vendor/katex/katex-embedded.css',
  '/*__APP_CSS__*/': 'src/app.css',
  '/*__KATEX_JS__*/': 'vendor/katex/renderer.js',
  '/*__APP_JS__*/': 'src/app.js',
  '/*__CODES_JS__*/': 'src/codes.js', // marker inside src/app.js, so it must come after APP_JS
};
let html = read('src/index.template.html');
for (const [marker, file] of Object.entries(inputs)) {
  if (html.split(marker).length !== 2) throw new Error(`Expected one marker: ${marker}`);
  html = html.replace(marker, () => read(file));
}
if (/\/\*__[A-Z_]+__\*\//.test(html)) throw new Error('Unresolved template marker');
if (process.argv.includes('--check')) {
  if (html !== read('index.html')) throw new Error('index.html is out of date; run node scripts/build.cjs');
  console.log('PASS: index.html matches the source build byte for byte');
} else {
  fs.writeFileSync(path.join(root, 'index.html'), html, 'utf8');
  console.log(`Built index.html (${Buffer.byteLength(html)} bytes)`);
}
