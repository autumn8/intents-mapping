# Examples

Three reference implementations showing how to consume the intent-mapping
bundle on different platforms:

| Folder                               | Runtime            | Use when                                              |
|--------------------------------------|--------------------|-------------------------------------------------------|
| [`express-api/`](./express-api/)     | Node.js + Express  | Server-rendered apps, backend features, CLI tools     |
| [`web/`](./web/)                     | Browser (Vite)     | Web apps running fully in the browser                 |
| [`react-native/`](./react-native/)   | React Native       | Offline-capable mobile apps                           |

All three consume the same artefacts produced by `intents export` from the
project root:

```
../artefacts/bundle.json              # exemplar embeddings, labels, slot regex
../models/tokenizer.json              # WordPiece tokenizer
../models/onnx/model_quantized.onnx   # sentence encoder (~22 MB)
```

Before running any example, make sure the artefacts exist:

```sh
# from the repo root
source .venv/bin/activate
python -m intents.download_model   # one-time, downloads model + tokenizer
intents export                     # (re)build bundle.json
```

Then follow the README in each example folder.
