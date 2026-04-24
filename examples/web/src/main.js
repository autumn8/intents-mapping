import { infer, warmup, getBundle } from './infer.js';
import { createAsr } from './asr.js';
import { makeNormalizer } from './normalize.js';

const statusEl = document.getElementById('status');
const inputEl = document.getElementById('input');
const submitEl = document.getElementById('submit');
const micEl = document.getElementById('mic');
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

// Voice wiring. ASR -> normalize -> existing infer() pipeline.
const asr = createAsr();
let listening = false;
let normalize = (s) => s.trim();

function setListening(on) {
  listening = on;
  micEl.classList.toggle('listening', on);
  micEl.textContent = on ? '■ Stop' : '🎤 Speak';
}

micEl.addEventListener('click', () => {
  if (listening) {
    asr.stop();
    return;
  }
  setListening(true);
  statusEl.textContent = 'Listening…';
  asr.start({
    onPartial: (text) => {
      inputEl.value = text;
    },
    onFinal: (text) => {
      const cleaned = normalize(text);
      inputEl.value = cleaned;
      // Auto-classify so spoken input feels conversational.
      classify();
    },
    onError: (err) => {
      statusEl.textContent = `Mic error: ${err.message}`;
      setListening(false);
    },
    onEnd: () => {
      setListening(false);
    },
  });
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
    normalize = makeNormalizer(getBundle());
    if (asr.isSupported()) {
      micEl.disabled = false;
    } else {
      micEl.title = 'SpeechRecognition not supported in this browser';
      micEl.textContent = '🎤 (unsupported)';
    }
  })
  .catch((err) => {
    statusEl.textContent = `Failed to load: ${err.message}`;
  });
