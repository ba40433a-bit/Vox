# VOX Source Repair Report

## Source used
- Owner-supplied `vox.zip` from the ChatGPT Library.
- Original archive: 1,948 entries; ZIP integrity test passed.
- Package identity preserved: `com.vox.assistant.ol.ugyqpc`.
- Namespace preserved: `com.vox.assistant.ol`.
- `minSdk` preserved: 24.
- Release signing remains disabled by default; CI still produces unsigned Release APK and AAB. No owner signing key or password was added.

## Changes made
1. Added the Gradle task `:app:ensureWhisperModel` in `app/build.gradle.kts`.
   - Detects missing, empty, truncated, or checksum-mismatched model assets.
   - Downloads only from a pinned Hugging Face revision.
   - Verifies exact size (59,707,625 bytes) and SHA-256 (`422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898`) before atomically replacing the placeholder.
   - Runs before Android packaging and JVM unit-test tasks.
   - The installed app still bundles the model and performs speech recognition offline; network is needed only at build time if the asset must be restored.
2. Updated `.github/workflows/android-ci.yml` to make `gradlew` executable before Gradle setup, restore/verify the pinned model before tests, and scan the full checked-out project for accidental signing keystores (excluding only the generated root `debug.keystore`).
3. Synced the archived AI Studio workflow copy with the actual GitHub workflow.
4. Fixed `VoxBuiltInSpeechRecognizer.isAvailable()` so an empty asset stream is not reported as available.
5. Added a regression test for the empty-model false-positive.
6. Corrected the JNI bridge source path in `README.md` and documented automatic build-time model restoration.
7. Removed the misleading server-side Gemini capability from `metadata.json` to match the offline-only project milestone.
8. Added an ignore rule for interrupted model-download temporary files and restored executable permission on `gradlew`.

## Verification performed
- ZIP integrity: PASS (original source archive opened and tested without corruption).
- GitHub Actions YAML parse: PASS (21 steps).
- Embedded shell syntax: PASS (12 `run:` blocks passed `bash -n`).
- `metadata.json`: PASS (valid JSON).
- Gradle wrapper shell syntax: PASS (`bash -n gradlew`).
- Native C++ host tests: PASS, 49/49 across six suites:
  - Acoustic frontend: 15/15
  - Wake-word engine: 7/7
  - OL model loader: 8/8
  - CTC decoder: 5/5
  - OL STT model: 9/9
  - OL STT pipeline: 5/5

## Not verified in this environment
- Gradle could not download its wrapper distribution because this environment has no DNS/network access to `services.gradle.org` (`UnknownHostException`). Therefore the Gradle Kotlin DSL task, JVM tests, Android APK/AAB builds, NDK ABI cross-compilation, and JNI exports were not executable here.
- The model binary is not embedded in this ZIP because the supplied archive contained a zero-byte placeholder and outbound downloads are blocked here. The new Gradle task restores and verifies it on a network-enabled build machine before tests or packaging. No fabricated model file was substituted.
- No remote GitHub Actions run was triggered, no GitHub push was made, and no APK/AAB artifact is claimed as built.
- Real Android microphone, wake-word calibration, speaker-verification model, and physical-device behavior remain outside this host-side verification.
