import fs from 'fs';
import path from 'path';

const root = import.meta.dirname;
const mode = process.argv[2] || 'info';

if (mode === 'info') {
  const lsRoot = fs.readdirSync(root);
  const dataDir = path.join(root, 'data');
  const dataFiles = fs.existsSync(dataDir) ? fs.readdirSync(dataDir) : [];
  const btPath = path.join(root, 'tools/backtest.mjs');
  const bt = fs.existsSync(btPath) ? fs.readFileSync(btPath, 'utf8') : 'NO_BT';
  console.log(JSON.stringify({ cwd: process.cwd(), root, lsRoot, dataFiles: dataFiles.slice(0, 20), btLen: bt.length, btHead: bt.slice(0, 2500) }));
} else if (mode === 'read') {
  const file = path.join(root, process.argv[3]);
  const start = Number(process.argv[4] || 0);
  const count = Number(process.argv[5] || 150);
  const lines = fs.readFileSync(file, 'utf8').split('\n');
  console.log(`FILE ${process.argv[3]} (${lines.length} lines) [${start}..${Math.min(lines.length, start + count)}]\n` +
    lines.slice(start, start + count).map((l, idx) => `${start + idx + 1}: ${l}`).join('\n'));
}
