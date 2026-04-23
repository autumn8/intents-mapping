// Copy ../../artefacts/bundle.json into public/ so Vite serves it statically.
// Run by the `predev` / `prebuild` npm hooks — keeps the example in sync with
// the latest `intents export`.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(__dirname, '../../../artefacts/bundle.json');
const DST = path.resolve(__dirname, '../public/bundle.json');

if (!fs.existsSync(SRC)) {
  console.error(
    `\nbundle.json not found at ${SRC}\n` +
    `Run 'intents export' from the repo root first.\n`,
  );
  process.exit(1);
}

fs.mkdirSync(path.dirname(DST), { recursive: true });
fs.copyFileSync(SRC, DST);
console.log(`copied ${path.relative(process.cwd(), SRC)} → public/bundle.json`);
