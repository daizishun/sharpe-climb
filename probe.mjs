import fs from 'fs';

const mode = process.argv[2] || 'info';

if (mode === 'info') {
  const dataFiles = fs.existsSync('data') ? fs.readdirSync('data') : [];
  const bt = fs.readFileSync('tools/backtest.mjs', 'utf8').split('\n').slice(0, 70).join('\n');
  console.log(JSON.stringify({ dataFiles, btHead: bt }));
} else if (mode === 'read') {
  const file = process.argv[3];
  const start = Number(process.argv[4] || 0);
  const count = Number(process.argv[5] || 120);
  const lines = fs.readFileSync(file, 'utf8').split('\n');
  console.log(`FILE ${file} (${lines.length} lines) [${start}..${start + count}]\n` +
    lines.slice(start, start + count).map((l, idx) => `${start + idx + 1}: ${l}`).join('\n'));
}
