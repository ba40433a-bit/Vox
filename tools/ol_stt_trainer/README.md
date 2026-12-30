# OL-Owned Offline STT Training & Provisioning Toolkit

Zero third-party dependencies. Pure C++17 host tooling reusing existing VOX audio, `.ol` v1 container, `OlGruCtcModel`, and `OlCtcDecoder` implementations directly.

> **Important Honesty Notice**
> No trained production `.ol` weights, no verified wake-word templates, and no human speech corpus exist in this repository. Building or running this toolkit requires genuine OL-owned human recordings and external host compute. Do **not** fabricate training data, templates, or readiness claims.

---

## 1. Preserved Model Architecture (`OlCtcRnnV1` / Frozen `.ol` v1)

- **Audio Input:** 16,000 Hz, mono, PCM16 (`1/32768` scale)
- **Frontend (`VoxAcousticFrontend`):** 400-sample frames (25 ms), 160-sample hop (10 ms), FFT 512, 40 HTK log-Mel bins (`0..8000 Hz`, unit-sum triangular filters, `ln(max(0,E) + 1e-6)`), periodic Hann window, causal `StreamingCmvn` (`normalizationMode = 2`, 150-frame window, variance floor `1e-4`).
- **GRU Layout:** Unidirectional stacked GRU, gate order **`[z, r, n]`**, reset-after-recurrent-matmul, separate `bias_ih` & `bias_hh`, FP32 row-major `[outDim, inDim]`, canonical names `gru.layer{l}.weight_ih`, `weight_hh`, `bias_ih`, `bias_hh`, `ctc_proj.weight`, `ctc_proj.bias`.
- **Container Integrity:** 128-byte fixed header, 64-byte aligned sections, Castagnoli CRC32C per section, SHA-256 over `[0x50, totalFileSize)`. No cryptographic model-signing mechanism is used.

---

## 2. Human Recording Protocol (OL-Owned Corpus)

Collect consented human speech recordings as **uncompressed RIFF/WAVE PCM16 mono 16 kHz** (`0.2s–6.0s` per utterance):

| Category | Required Coverage |
|---|---|
| **Languages** | Urdu Arabic-script (`ur`), Roman Urdu (`ur-Latn`), English (`en`), plus mixed-script phone commands |
| **Speakers** | Distinct adult speakers across gender/age/accent; strictly **speaker-separated** across `train` / `val` / `test` (minimum 2+ distinct speakers per eval split before any accuracy claim) |
| **Speaking Speeds** | Slow deliberate, normal conversational, fast casual |
| **Microphone Distances** | Near (~0.3 m), arm's length (~0.7 m), room far-field (~2–3 m) |
| **Acoustic Conditions** | Quiet indoor, household noise, traffic/fan/TV background noise |
| **Hard Negatives** | Confusable non-commands and wake-word near-misses: `"hey box"`, `"hey fox"`, `"okay box"`, `"ok box"`, `"box listen"`, `"a vox"` |

### Manifest Format (`manifest.tsv`, UTF-8, tab-separated)

```tsv
utt_id	speaker_id	split	lang	wav_path	transcript
utt_0001	spk_01	train	en	wavs/spk01/0001.wav	open settings
utt_0002	spk_01	train	ur-Latn	wavs/spk01/0002.wav	wifi band karo
utt_0003	spk_01	train	ur	wavs/spk01/0003.wav	وائی فائی بند کرو
utt_0004	spk_02	val	en	wavs/spk02/0004.wav	turn on flashlight
utt_0005	spk_03	test	ur	wavs/spk03/0005.wav	ٹارچ آن کرو
```

- Relative `wav_path` entries are resolved relative to the manifest directory (`..` traversal is rejected).
- Validator enforces unique IDs, format (16 kHz mono PCM16), RMS silence floor, clipping ratio, DC offset, duplicate PCM SHA-256 across splits, valid UTF-8, and **zero speaker leakage** across splits.

---

## 3. Host Build Instructions

```bash
cmake -S tools/ol_stt_trainer -B build_ol_trainer -DCMAKE_BUILD_TYPE=Release
cmake --build build_ol_trainer --parallel
```

Outputs:
- `ol_dataset_tool` — manifest/WAV validation, JSON integrity report, deterministic vocab builder.
- `ol_stt_train` — genuine C++17 GRU+CTC+BPTT trainer with Adam, checkpoint resume, CER/WER/per-language eval, and `.ol` v1 export (re-validated via `OlModelLoader` & `OlGruCtcModel`).
- `ol_model_export` — `.ol` v1 container structural, SHA-256, CRC32C, and `OlGruCtcModel` compatibility verifier.

---

## 4. End-to-End Offline Workflow

### Step A — Validate Dataset & Build Deterministic Vocab
```bash
./build_ol_trainer/ol_dataset_tool /path/to/manifest.tsv \
  --report-json dataset_report.json \
  --vocab-out vocab.tsv
```

### Step B — Train on External Compute & Export `.ol` v1
```bash
./build_ol_trainer/ol_stt_train /path/to/manifest.tsv active.ol \
  --epochs 40 --hidden 128 --layers 2 --lr 0.001 --seed 42026 \
  --checkpoint trainer.ckpt --version 1.0.0-rc1
```

### Step C — Verify Exported Container Compatibility
```bash
./build_ol_trainer/ol_model_export --verify active.ol
```

### Step D — Provision into App-Private Storage
Install the validated `active.ol` strictly into app-private storage:
`filesDir/models/ol_stt/active.ol` via Settings -> `OL Speech Model` -> `Import .ol Model` (backed by `OlModelProvisioningManager.installModelFromStream(...)`).

---

## 5. Minimum Quality Thresholds (Advisory Metadata)

`OlModelContainerValidator` checks container structure, SHA-256 header digest, CRC32C section checksums, and non-empty `WEIGHTS_DATA`. It also inspects optional advisory `DEV_NOTES_JSON` fields:
- `genuineTrainingDeclared == true`
- `validationSpeakerCount >= 2`
- `valCer <= 0.35` and `valWer <= 0.60`

Note: Header flags, checksums, and `DEV_NOTES_JSON` metadata detect accidental corruption and report advisory metrics only; they do not prove speech-recognition accuracy.
