# Vox — OL Offline Android Voice Controller

**Vox** (`com.vox.assistant.ol.ugyqpc`, namespace `com.vox.assistant.ol`, `minSdk 24`) is an offline-first Android voice assistant and controller project owned by **OL**.

---

## Architecture Summary

### 1. Speech Recognition (`libvox_whisper.so` + Bundled Model)
- **Built-in Engine:** `whisper.cpp` (`v1.9.6`, MIT) integrated behind `VoxWhisperBridge.kt` and `app/src/main/cpp/jni/VoxWhisperBridge.cpp`.
- **Bundled Multilingual Asset:** `app/src/main/assets/models/ggml-base-q5_1.bin` (`59,707,625` bytes, SHA-256 `422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898`). If a source archive or checkout has a missing/empty/corrupt placeholder, the Gradle `ensureWhisperModel` task restores the model from a pinned Hugging Face revision and verifies its exact size and SHA-256 before tests or Android packaging. The verified model is then packaged in the APK/AAB and provisioned into app-private `filesDir/models/ggml-base-q5_1.bin`; installed VOX speech recognition works offline.
- **Notices:** Third-party MIT attribution is packaged in `app/src/main/assets/models/THIRD_PARTY_NOTICES.txt`.

### 2. OL Native Audio, Wake-Word & Custom STT Foundation (`libvox_native.so`)
- **Language:** Pure C++17 (`app/src/main/cpp/`) across `arm64-v8a`, `armeabi-v7a`, and `x86_64`.
- **Audio & Wake-Word (`VoxEngine`, `VoxAudioProcessor`, `VoxWakeWordEngine`):**
  - 16 kHz mono PCM16 capture with noise reduction, VAD, and pre-roll privacy controls.
  - Approved wake phrase: **Hey Vox**; explicit continuous-session stop phrase: **Off Vox** (and verified close variants).
  - Always-listening background wake detection remains strictly fail-closed until `VALIDATED` native wake calibration templates are installed.
- **Custom OL `.ol` STT Architecture (`vox::stt`, Host Trainer in `tools/ol_stt_trainer/`):**
  - Reserved OL `.ol` v1 container/loader/GRU-CTC/decoder modules exist natively for future custom OL-trained weights. No ECDSA or external model-signing layer is used.

### 3. Fail-Closed Speaker Authorization & Safety Gates
- **Speaker Verification:** Wired to `OlUnprovisionedSpeakerEmbeddingProvider` in `VoxApplication`. Because genuine trained OL speaker-verification weights are not yet provisioned, voice-protected command execution fails closed safely (except explicit microphone/session stop phrases such as `Off Vox`).
- **Sensitive Actions:** Managed by `VoxAuthorizationGate` with anti-spoofing, audio quality validation (`VoxAudioQualityChecker`), and physical on-device confirmation cards (`PendingConfirmationUi`).

### 4. Command Parsing & Accessibility Control
- Rule-based offline command parser (`VoxCommandParser` + `VoxLanguageNormalizer`) supporting English, Roman Urdu, and Urdu script across navigation, media, volume, flashlight, settings intents, app launch, dial/message composer intents, screen reading, and UI input while preserving original text-entry casing.

### 5. Privacy & Backup Exclusions
- `app/src/main/res/xml/backup_rules.xml` and `app/src/main/res/xml/data_extraction_rules.xml` exclude biometric profiles (`vox_biometric/`), wake calibration recordings (`wake_calibration/`), provisioned models (`models/`), and local command history (`vox_command_offline.db*`) from Android Auto Backup and device-to-device transfers.

---

## Build & Unsigned Release CI Workflow

The first build needs network access only if the pinned Whisper asset must be restored; the installed app does not download speech models and performs recognition offline.

### Local Commands
```bash
# Run JVM unit tests
./gradlew :app:testDebugUnitTest --stacktrace

# Build Debug APK + strictly unsigned Release APK & AAB
env -u KEYSTORE_PATH -u STORE_PASSWORD -u KEY_PASSWORD \
  ./gradlew :app:assembleDebug :app:assembleRelease :app:bundleRelease --stacktrace
```

### GitHub Actions (`.github/workflows/android-ci.yml`)
- Generates a temporary keystore for the Debug APK only (deleted after build).
- Builds **strictly unsigned** `app/build/outputs/apk/release/app-release-unsigned.apk` and `app/build/outputs/bundle/release/app-release.aab` for private offline `.p12` signing by the project owner in Termux.
- Verifies all three ABIs (`arm64-v8a`, `armeabi-v7a`, `x86_64`), JNI exports on `libvox_native.so` and `libvox_whisper.so`, bundled model SHA-256, `bundletool validate`, JVM tests, and C++17 native tests.

---

## Current Known Limitations
- **Speaker Verification Model:** Genuine OL speaker-verification weights are unprovisioned (`OlUnprovisionedSpeakerEmbeddingProvider`); protected commands fail closed by design.
- **Wake Calibration:** Multi-speaker real recordings and hard negatives must be collected on-device to reach `VALIDATED` wake-word activation.
- **Physical Device & Urdu Accuracy:** Android runtime/microphone/Accessibility verification requires a real Android device, and offline Urdu/Roman Urdu Whisper accuracy depends on acoustic conditions and bundled `ggml-base-q5_1.bin` characteristics.
