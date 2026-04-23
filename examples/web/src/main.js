import { infer, warmup } from './infer.js';

const statusEl = document.getElementById('status');
const inputEl = document.getElementById('input');
const submitEl = document.getElementById('submit');
const outputEl = document.getElementById('output');

// Click any example chip to copy it into the input.
document.querySelectorAll('.examples code').forEach((el) => {
  el.addEventListener('click', () => {
    inputEl.value = el.textContent;
    inputEl.focus();
  });
});

async function classify() {
  const text = inputEl.value.trim();
  if (!text) return;
  submitEl.disabled = true;
  statusEl.textContent = 'Classifying…';
  try {
    const result = await infer(text);
    outputEl.textContent = JSON.stringify(result, null, 2);
    statusEl.textContent = `Done in ${result.latencyMs.toFixed(1)} ms`;
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  } finally {
    submitEl.disabled = false;
  }
}

submitEl.addEventListener('click', classify);
inputEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) classify();
});

// Warm the model up front so the first classify is fast.
warmup((progress) => {
  if (progress?.status === 'progress' && progress.file) {
    const pct = progress.progress ? ` ${progress.progress.toFixed(0)}%` : '';
    statusEl.textContent = `Loading ${progress.file}…${pct}`;
  }
})
  .then(() => {
    statusEl.textContent = 'Model Ready';
    submitEl.disabled = false;
  })
  .catch((err) => {
    statusEl.textContent = `Failed to load: ${err.message}`;
  });
