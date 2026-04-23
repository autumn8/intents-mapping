import express from 'express';
import { infer, getEngine } from './infer.js';

const app = express();
app.use(express.json());

app.get('/health', (_req, res) => res.json({ ok: true }));

app.post('/infer', async (req, res) => {
  const text = req.body?.text;
  if (typeof text !== 'string' || !text.trim()) {
    return res.status(400).json({ error: 'body.text must be a non-empty string' });
  }
  try {
    const result = await infer(text);
    res.json(result);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: String(err?.message ?? err) });
  }
});

const PORT = Number(process.env.PORT) || 3000;

// Pre-warm the model so the first /infer isn't slow.
getEngine()
  .then(() => {
    app.listen(PORT, () => {
      console.log(`intents-api listening on http://localhost:${PORT}`);
      console.log(`  POST /infer  { "text": "Pay Bob R10" }`);
    });
  })
  .catch((err) => {
    console.error('failed to load engine:', err);
    process.exit(1);
  });
