// Copy the three runtime artefacts into ./assets/ so Metro bundles them.
// Run by the `prestart` / `prebuild` npm hooks.

const fs = require('node:fs');
const path = require('node:path');

const root = path.resolve(__dirname, '../../..');
const assets = path.resolve(__dirname, '../assets');

const files = [
  [path.join(root, 'artefacts/bundle.json'), 'bundle.json'],
  [path.join(root, 'models/tokenizer.json'), 'tokenizer.json'],
  [path.join(root, 'models/onnx/model_quantized.onnx'), 'model_quantized.onnx'],
];

for (const [src, name] of files) {
  if (!fs.existsSync(src)) {
    console.error(
      `\nMissing ${src}\n` +
      `Run 'python -m intents.download_model' and 'intents export' from the repo root.\n`,
    );
    process.exit(1);
  }
}

fs.mkdirSync(assets, { recursive: true });
for (const [src, name] of files) {
  fs.copyFileSync(src, path.join(assets, name));
  console.log(`copied ${path.relative(process.cwd(), src)} → assets/${name}`);
}
