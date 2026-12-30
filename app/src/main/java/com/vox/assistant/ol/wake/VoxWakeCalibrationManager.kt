package com.vox.assistant.ol.wake

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.util.UUID
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * User-controlled OL Wake-Word recording, feature extraction, quality gating,
 * and leave-one-out FAR/FRR calibration manager.
 *
 * Strictly zero third-party dependencies, zero internet, zero fabricated templates:
 * - Captures genuine human audio via `AudioRecord` (16 kHz mono PCM16).
 * - Immediately wipes raw PCM from memory after extracting 30-dim CMS-normalized
 *   cepstral + delta features matching `VoxWakeWordFeatures.cpp`.
 * - Stores extracted template bank + metadata strictly in app-private storage:
 *   `filesDir/wake_calibration/`.
 * - Evaluates real FAR/FRR and positive-vs-hard-negative margin (`>= 0.06f`).
 * - NEVER marks zero-template banks as validated and NEVER forces the native C++
 *   wake-word engine to `VALIDATED` automatically.
 */
object VoxWakeCalibrationManager {

    const val SAMPLE_RATE_HZ = 16000
    const val FRAME_SAMPLES = 400
    const val HOP_SAMPLES = 160
    const val FFT_SIZE = 512
    const val NUM_MEL_BINS = 40
    const val NUM_CEPSTRAL = 16
    const val STATIC_USED_DIMS = 15
    const val FEATURE_DIM = 30
    const val MIN_PHRASE_FRAMES = 30
    const val MAX_PHRASE_FRAMES = 140
    const val MAX_TEMPLATES_PER_BANK = 16

    // Minimum real recording requirements before evaluation can pass.
    const val MIN_POSITIVE_SAMPLES_PER_PHRASE = 4
    const val MIN_HARD_NEGATIVE_SAMPLES = 6
    const val MAX_ALLOWED_FRR = 0.25f
    const val MAX_ALLOWED_FAR = 0.10f
    const val REQUIRED_HARD_NEG_MARGIN = 0.06f

    private const val CALIBRATION_RELATIVE_DIR = "wake_calibration"
    private const val MANIFEST_FILE_NAME = "calibration_manifest.json"
    private const val LOG_FLOOR_EPS = 1.0e-6
    private const val MAX_CAPTURE_SAMPLES = SAMPLE_RATE_HZ * 2 // 2.0 s bounded capture

    private val lock = Any()

    // Precomputed periodic Hann(400), unit-sum 40-bin HTK Mel filterbank, and orthonormal DCT-II [16 x 40].
    private val hannWindow: FloatArray by lazy {
        FloatArray(FRAME_SAMPLES) { n ->
            (0.5 - 0.5 * cos((2.0 * PI * n) / FRAME_SAMPLES)).toFloat()
        }
    }

    private data class MelFilter(val startBin: Int, val weights: FloatArray)

    private val melFilters: Array<MelFilter> by lazy {
        val spectrumBins = FFT_SIZE / 2 + 1
        val melLow = hzToMelHtk(0.0)
        val melHigh = hzToMelHtk(SAMPLE_RATE_HZ * 0.5)
        val points = DoubleArray(NUM_MEL_BINS + 2) { i ->
            melToHzHtk(melLow + (melHigh - melLow) * i / (NUM_MEL_BINS + 1))
        }
        val binFreq = DoubleArray(spectrumBins) { k -> k.toDouble() * SAMPLE_RATE_HZ / FFT_SIZE }
        Array(NUM_MEL_BINS) { m ->
            val left = points[m]
            val center = points[m + 1]
            val right = points[m + 2]
            val raw = DoubleArray(spectrumBins)
            var sum = 0.0
            var first = -1
            var last = -1
            for (k in 0 until spectrumBins) {
                val f = binFreq[k]
                val w = when {
                    f >= left && f <= center && center > left -> (f - left) / (center - left)
                    f > center && f <= right && right > center -> (right - f) / (right - center)
                    else -> 0.0
                }
                if (w > 0.0) {
                    raw[k] = w
                    sum += w
                    if (first < 0) first = k
                    last = k
                }
            }
            if (first < 0 || sum <= 0.0) {
                MelFilter(0, FloatArray(0))
            } else {
                val out = FloatArray(last - first + 1) { i -> (raw[first + i] / sum).toFloat() }
                MelFilter(first, out)
            }
        }
    }

    private val dctMatrix: Array<FloatArray> by lazy {
        val invSqrtM = sqrt(1.0 / NUM_MEL_BINS)
        val sqrt2OverM = sqrt(2.0 / NUM_MEL_BINS)
        Array(NUM_CEPSTRAL) { k ->
            val scale = if (k == 0) invSqrtM else sqrt2OverM
            FloatArray(NUM_MEL_BINS) { m ->
                (scale * cos((PI * k * (m + 0.5)) / NUM_MEL_BINS)).toFloat()
            }
        }
    }

    fun getCalibrationDir(appFilesDir: File): File =
        File(appFilesDir, CALIBRATION_RELATIVE_DIR).canonicalFile

    fun loadSummary(appFilesDir: File): WakeCalibrationSummary = synchronized(lock) {
        loadSummaryLocked(appFilesDir)
    }

    /**
     * Records a single bounded (~1.8 s) real human audio clip from the microphone,
     * runs acoustic quality checks, trims active speech, extracts 30-dim CMS features
     * matching `VoxWakeWordFeatures`, wipes raw PCM, and persists the template.
     */
    @SuppressLint("MissingPermission")
    fun recordAndEnrollSample(
        context: Context,
        target: WakeCalibrationTarget,
        condition: WakeRecordingCondition,
        durationMs: Int = 1700
    ): WakeCalibrationCaptureResult {
        if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            return WakeCalibrationCaptureResult.Rejected("Microphone permission is required for wake-word calibration.")
        }
        val clampedMs = durationMs.coerceIn(700, 1900)
        val targetSamples = ((SAMPLE_RATE_HZ.toLong() * clampedMs) / 1000L).toInt().coerceIn(FRAME_SAMPLES, MAX_CAPTURE_SAMPLES)
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE_HZ,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBuf <= 0) {
            return WakeCalibrationCaptureResult.Rejected("Device audio recorder unavailable at 16 kHz mono.")
        }

        val pcm = ShortArray(targetSamples)
        var recorder: AudioRecord? = null
        try {
            recorder = AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                SAMPLE_RATE_HZ,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                max(minBuf, SAMPLE_RATE_HZ)
            )
            if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                return WakeCalibrationCaptureResult.Rejected("Failed initializing AudioRecord for calibration.")
            }
            recorder.startRecording()
            var offset = 0
            while (offset < targetSamples) {
                val read = recorder.read(pcm, offset, targetSamples - offset)
                if (read <= 0) break
                offset += read
            }
            try {
                recorder.stop()
            } catch (_: Throwable) {
                // Ignore stop race.
            }
            if (offset < FRAME_SAMPLES * 10) {
                return WakeCalibrationCaptureResult.Rejected("Recording was too short or interrupted.")
            }
            val captured = if (offset == targetSamples) pcm else pcm.copyOf(offset)
            return enrollPcm16Sample(context.filesDir, captured, target, condition)
        } catch (t: Throwable) {
            return WakeCalibrationCaptureResult.Rejected(t.message ?: "Wake-word recording failed.")
        } finally {
            try {
                recorder?.release()
            } catch (_: Throwable) {
                // Best-effort cleanup.
            }
            pcm.fill(0)
        }
    }

    /**
     * Validates a real PCM16 capture, extracts 30-dim CMS-normalized features, wipes [pcm16],
     * and stores only the compact feature template in app-private storage.
     */
    fun enrollPcm16Sample(
        appFilesDir: File,
        pcm16: ShortArray,
        target: WakeCalibrationTarget,
        condition: WakeRecordingCondition
    ): WakeCalibrationCaptureResult {
        try {
            val trimmed = trimActiveSpeechRegion(pcm16)
            val quality = evaluateAudioQuality(trimmed)
            if (!quality.passed) {
                return WakeCalibrationCaptureResult.Rejected(
                    reason = quality.failureReason ?: "Recording failed acoustic quality checks.",
                    quality = quality
                )
            }
            val features = extractCmsFeatures30(trimmed)
            val frameCount = features.size / FEATURE_DIM
            if (frameCount < MIN_PHRASE_FRAMES || frameCount > MAX_PHRASE_FRAMES) {
                return WakeCalibrationCaptureResult.Rejected(
                    reason = "Phrase length ($frameCount frames) outside allowed [$MIN_PHRASE_FRAMES..$MAX_PHRASE_FRAMES] frames (300–1400 ms).",
                    quality = quality
                )
            }

            return synchronized(lock) {
                val dir = getCalibrationDir(appFilesDir)
                if (!dir.exists() && !dir.mkdirs()) {
                    return@synchronized WakeCalibrationCaptureResult.Rejected("Unable to create calibration storage.")
                }
                val current = loadSummaryLocked(appFilesDir)
                val existingForTarget = current.samples.count { it.target == target }
                if (existingForTarget >= MAX_TEMPLATES_PER_BANK) {
                    return@synchronized WakeCalibrationCaptureResult.Rejected(
                        "Bank limit reached ($MAX_TEMPLATES_PER_BANK templates) for ${target.label}. Reset to re-record."
                    )
                }

                val sampleId = UUID.randomUUID().toString().replace("-", "").take(16)
                val featFile = File(dir, "$sampleId.f32").canonicalFile
                if (!featFile.path.startsWith(dir.path + File.separator)) {
                    return@synchronized WakeCalibrationCaptureResult.Rejected("Invalid template destination path.")
                }
                writeFloatArrayLe(featFile, features)

                val meta = WakeRecordedSampleMeta(
                    id = sampleId,
                    target = target,
                    condition = condition,
                    recordedEpochMs = System.currentTimeMillis(),
                    frameCount = frameCount,
                    rms = quality.rms,
                    snrDbEstimate = quality.snrDbEstimate
                )
                val updatedSamples = current.samples + meta
                val updatedSummary = buildSummary(
                    status = WakeCalibrationStage.COLLECTING,
                    samples = updatedSamples,
                    lastEval = null
                )
                saveSummaryLocked(appFilesDir, updatedSummary)
                WakeCalibrationCaptureResult.Accepted(meta, quality, updatedSummary)
            }
        } finally {
            // Do not retain raw user PCM audio in memory after feature extraction.
            pcm16.fill(0)
        }
    }

    /**
     * Evaluates recorded positives against recorded hard negatives using leave-one-out
     * bounded DTW similarity. Refuses to pass with zero/insufficient templates.
     */
    fun evaluateCalibration(
        appFilesDir: File,
        activeTarget: WakeCalibrationTarget = WakeCalibrationTarget.HEY_VOX
    ): WakeCalibrationSummary = synchronized(lock) {
        val current = loadSummaryLocked(appFilesDir)
        val posMetas = current.samples.filter { it.target == activeTarget }
        val negMetas = current.samples.filter { it.target.isHardNegative }

        if (posMetas.size < MIN_POSITIVE_SAMPLES_PER_PHRASE || negMetas.size < MIN_HARD_NEGATIVE_SAMPLES) {
            val eval = WakeCalibrationEvaluation(
                evaluatedEpochMs = System.currentTimeMillis(),
                positiveCount = posMetas.size,
                negativeCount = negMetas.size,
                falseRejectRate = 1.0f,
                falseAcceptRate = 1.0f,
                minPositiveNegativeMargin = 0.0f,
                passedThresholds = false,
                summary = "Insufficient recordings: need >= $MIN_POSITIVE_SAMPLES_PER_PHRASE '${activeTarget.label}' and >= $MIN_HARD_NEGATIVE_SAMPLES hard negatives."
            )
            val updated = buildSummary(WakeCalibrationStage.COLLECTING, current.samples, eval)
            saveSummaryLocked(appFilesDir, updated)
            return@synchronized updated
        }

        val dir = getCalibrationDir(appFilesDir)
        val posFeats = posMetas.mapNotNull { readFloatArrayLe(File(dir, "${it.id}.f32")) }
        val negFeats = negMetas.mapNotNull { readFloatArrayLe(File(dir, "${it.id}.f32")) }
        if (posFeats.size != posMetas.size || negFeats.size != negMetas.size) {
            val eval = WakeCalibrationEvaluation(
                evaluatedEpochMs = System.currentTimeMillis(),
                positiveCount = posFeats.size,
                negativeCount = negFeats.size,
                falseRejectRate = 1.0f,
                falseAcceptRate = 1.0f,
                minPositiveNegativeMargin = 0.0f,
                passedThresholds = false,
                summary = "Template files corrupted or missing. Reset and re-record."
            )
            val updated = buildSummary(WakeCalibrationStage.INVALIDATED, current.samples, eval)
            saveSummaryLocked(appFilesDir, updated)
            return@synchronized updated
        }

        val threshold = 0.56f
        var falseRejects = 0
        var minPosScore = 1.0f
        for (i in posFeats.indices) {
            var bestOther = 0.0f
            for (j in posFeats.indices) {
                if (i == j) continue
                val sim = normalizedDtwSimilarity(posFeats[i], posFeats[j])
                if (sim > bestOther) bestOther = sim
            }
            if (bestOther < threshold) falseRejects++
            if (bestOther < minPosScore) minPosScore = bestOther
        }

        var falseAccepts = 0
        var maxNegScore = 0.0f
        for (neg in negFeats) {
            var bestPosMatch = 0.0f
            for (pos in posFeats) {
                val sim = normalizedDtwSimilarity(neg, pos)
                if (sim > bestPosMatch) bestPosMatch = sim
            }
            if (bestPosMatch >= threshold) falseAccepts++
            if (bestPosMatch > maxNegScore) maxNegScore = bestPosMatch
        }

        val frr = falseRejects.toFloat() / posFeats.size.toFloat()
        val far = falseAccepts.toFloat() / negFeats.size.toFloat()
        val margin = minPosScore - maxNegScore
        val passed = frr <= MAX_ALLOWED_FRR &&
            far <= MAX_ALLOWED_FAR &&
            margin >= REQUIRED_HARD_NEG_MARGIN

        val eval = WakeCalibrationEvaluation(
            evaluatedEpochMs = System.currentTimeMillis(),
            positiveCount = posFeats.size,
            negativeCount = negFeats.size,
            falseRejectRate = frr,
            falseAcceptRate = far,
            minPositiveNegativeMargin = margin,
            passedThresholds = passed,
            summary = if (passed) {
                "Local evaluation passed (FRR=${"%.1f".format(frr * 100)}%, FAR=${"%.1f".format(far * 100)}%, margin=${"%.3f".format(margin)}). Native template-bank installer still required before always-listening is enabled."
            } else {
                "Local evaluation failed thresholds (FRR=${"%.1f".format(frr * 100)}%, FAR=${"%.1f".format(far * 100)}%, margin=${"%.3f".format(margin)}). Re-record clearer positives and hard negatives."
            }
        )
        val stage = if (passed) {
            WakeCalibrationStage.EVALUATED_READY_FOR_NATIVE
        } else {
            WakeCalibrationStage.FAILED_QUALITY
        }
        val updated = buildSummary(stage, current.samples, eval)
        saveSummaryLocked(appFilesDir, updated)
        updated
    }

    sealed class NativeBankInstallResult {
        data class InstalledAsTestTemplates(
            val positiveCount: Int,
            val negativeCount: Int,
            val message: String
        ) : NativeBankInstallResult()

        data class Rejected(val reason: String) : NativeBankInstallResult()
    }

    /**
     * Transfers a locally evaluated recording bank into the native `VoxWakeWordEngine`
     * with full bounds, finiteness, and hard-negative validation.
     *
     * SECURITY: Native engine always records locally self-evaluated banks strictly as
     * `TEST_TEMPLATES_ONLY` (never `VALIDATED`) until independent multi-speaker verification
     * is completed.
     */
    fun installEvaluatedBankIntoNative(
        appFilesDir: File,
        activeTarget: WakeCalibrationTarget = WakeCalibrationTarget.HEY_VOX
    ): NativeBankInstallResult = installEvaluatedBankIntoNative(
        appFilesDir = appFilesDir,
        activeTarget = activeTarget,
        wakeApi = com.vox.assistant.ol.VoxNativeBridge.wakeWordApi
    )

    internal fun installEvaluatedBankIntoNative(
        appFilesDir: File,
        activeTarget: WakeCalibrationTarget = WakeCalibrationTarget.HEY_VOX,
        wakeApi: com.vox.assistant.ol.VoxNativeBridge.VoxNativeWakeWordApi
    ): NativeBankInstallResult = synchronized(lock) {
        val current = loadSummaryLocked(appFilesDir)
        val eval = current.lastEvaluation
        if (current.status != WakeCalibrationStage.EVALUATED_READY_FOR_NATIVE ||
            eval == null || !eval.passedThresholds
        ) {
            return@synchronized NativeBankInstallResult.Rejected(
                "Record and pass local FAR/FRR evaluation before installing templates into the native engine."
            )
        }

        val posMetas = current.samples.filter { it.target == activeTarget }
        val negMetas = current.samples.filter { it.target.isHardNegative }
        if (posMetas.isEmpty() || negMetas.isEmpty() ||
            posMetas.size > MAX_TEMPLATES_PER_BANK || negMetas.size > MAX_TEMPLATES_PER_BANK
        ) {
            return@synchronized NativeBankInstallResult.Rejected(
                "Template bank must contain 1..$MAX_TEMPLATES_PER_BANK positives and 1..$MAX_TEMPLATES_PER_BANK hard negatives."
            )
        }

        val dir = getCalibrationDir(appFilesDir)
        val ordered = posMetas + negMetas
        val phraseOrdinals = IntArray(ordered.size)
        val isNegative = BooleanArray(ordered.size)
        val frameCounts = IntArray(ordered.size)
        val loadedFeatures = ArrayList<FloatArray>(ordered.size)
        var totalFloats = 0

        for (i in ordered.indices) {
            val meta = ordered[i]
            val feats = readFloatArrayLe(File(dir, "${meta.id}.f32"))
                ?: return@synchronized NativeBankInstallResult.Rejected(
                    "Missing or unreadable feature template file for ${meta.target.label}."
                )
            val frames = feats.size / FEATURE_DIM
            if (feats.isEmpty() || feats.size % FEATURE_DIM != 0 ||
                frames != meta.frameCount ||
                frames < MIN_PHRASE_FRAMES || frames > MAX_PHRASE_FRAMES ||
                feats.any { !it.isFinite() }
            ) {
                return@synchronized NativeBankInstallResult.Rejected(
                    "Template ${meta.id} failed frame-count or finiteness checks."
                )
            }
            phraseOrdinals[i] = if (meta.target.isHardNegative) -1 else meta.target.ordinalCode
            isNegative[i] = meta.target.isHardNegative
            frameCounts[i] = frames
            loadedFeatures.add(feats)
            totalFloats += feats.size
        }

        val flat = FloatArray(totalFloats)
        var cursor = 0
        for (arr in loadedFeatures) {
            System.arraycopy(arr, 0, flat, cursor, arr.size)
            cursor += arr.size
        }

        val initErr = wakeApi.initializeWakeWord()
        if (initErr != com.vox.assistant.ol.VoxNativeBridge.WakeErrorCode.NONE &&
            initErr != com.vox.assistant.ol.VoxNativeBridge.WakeErrorCode.ALREADY_INITIALIZED
        ) {
            flat.fill(0f)
            for (arr in loadedFeatures) arr.fill(0f)
            return@synchronized NativeBankInstallResult.Rejected(
                "Native wake engine could not initialize (${initErr.name})."
            )
        }

        val err = try {
            wakeApi.installLocalCalibratedTemplateBank(
                phraseOrdinals = phraseOrdinals,
                isNegativeFlags = isNegative,
                frameCounts = frameCounts,
                flatFeatures = flat,
                falseRejectRate = eval.falseRejectRate,
                falseAcceptRate = eval.falseAcceptRate,
                minMargin = eval.minPositiveNegativeMargin
            )
        } finally {
            flat.fill(0f)
            for (arr in loadedFeatures) arr.fill(0f)
        }

        if (err != com.vox.assistant.ol.VoxNativeBridge.WakeErrorCode.NONE) {
            return@synchronized NativeBankInstallResult.Rejected(
                "Native wake engine rejected template bank (${err.name})."
            )
        }

        val nativeStatus = wakeApi.getWakeCalibrationStatus()
        if (nativeStatus == com.vox.assistant.ol.VoxNativeBridge.WakeCalibrationStatus.VALIDATED) {
            // Defense in depth: local install must never elevate native status to VALIDATED.
            wakeApi.clearWakeTemplates()
            com.vox.assistant.ol.service.VoxRuntimeState.setWakeCalibrationStatus(
                com.vox.assistant.ol.VoxNativeBridge.WakeCalibrationStatus.NOT_CALIBRATED.name
            )
            return@synchronized NativeBankInstallResult.Rejected(
                "Unexpected native VALIDATED state after local self-evaluation; bank cleared."
            )
        }
        com.vox.assistant.ol.service.VoxRuntimeState.setWakeCalibrationStatus(nativeStatus.name)

        NativeBankInstallResult.InstalledAsTestTemplates(
            positiveCount = posMetas.size,
            negativeCount = negMetas.size,
            message = "Installed ${posMetas.size} positive and ${negMetas.size} hard-negative templates " +
                "into native engine as ${nativeStatus.name} (not production VALIDATED)."
        )
    }

    fun invalidateAndReset(appFilesDir: File): WakeCalibrationSummary =
        invalidateAndReset(appFilesDir, com.vox.assistant.ol.VoxNativeBridge.wakeWordApi)

    internal fun invalidateAndReset(
        appFilesDir: File,
        wakeApi: com.vox.assistant.ol.VoxNativeBridge.VoxNativeWakeWordApi
    ): WakeCalibrationSummary = synchronized(lock) {
        try {
            wakeApi.clearWakeTemplates()
        } catch (_: Throwable) {
            // Best-effort native template wipe.
        }
        com.vox.assistant.ol.service.VoxRuntimeState.setWakeCalibrationStatus(
            com.vox.assistant.ol.VoxNativeBridge.WakeCalibrationStatus.NOT_CALIBRATED.name
        )
        try {
            val dir = getCalibrationDir(appFilesDir)
            if (dir.exists()) {
                dir.listFiles()?.forEach { file ->
                    if (file.isFile) file.delete()
                }
            }
        } catch (_: Throwable) {
            // Best-effort wipe.
        }
        val empty = WakeCalibrationSummary(status = WakeCalibrationStage.INVALIDATED)
        saveSummaryLocked(appFilesDir, empty)
        empty
    }

    internal fun evaluateAudioQuality(pcm16: ShortArray): WakeSampleQuality {
        val durationMs = ((pcm16.size.toLong() * 1000L) / SAMPLE_RATE_HZ).toInt()
        val frameCount = if (pcm16.size >= FRAME_SAMPLES) {
            1 + ((pcm16.size - FRAME_SAMPLES) / HOP_SAMPLES)
        } else {
            0
        }
        if (pcm16.isEmpty()) {
            return WakeSampleQuality(0, 0, 0f, 0f, 0f, 0f, false, "Recording is empty.")
        }

        var sum = 0.0
        var sumSq = 0.0
        var clipped = 0
        var noiseFloorSq = 0.0
        var noiseSamples = 0
        val edgeCount = min(pcm16.size / 10, FRAME_SAMPLES * 2)

        for (i in pcm16.indices) {
            val s = pcm16[i]
            val v = s / 32768.0
            sum += v
            sumSq += v * v
            if (s >= 32760 || s <= -32760) clipped++
            if (i < edgeCount || i >= pcm16.size - edgeCount) {
                noiseFloorSq += v * v
                noiseSamples++
            }
        }
        val mean = sum / pcm16.size
        val rms = sqrt(sumSq / pcm16.size).toFloat()
        val noiseRms = if (noiseSamples > 0) sqrt(noiseFloorSq / noiseSamples) else 1.0e-4
        val snrDb = (20.0 * log10(max(rms.toDouble(), 1.0e-5) / max(noiseRms, 1.0e-5))).toFloat()
        val clipRatio = clipped.toFloat() / pcm16.size.toFloat()
        val absDc = abs(mean).toFloat()

        val failReason = when {
            durationMs < 300 -> "Spoken phrase too short (${durationMs} ms < 300 ms)."
            durationMs > 1400 -> "Spoken phrase too long (${durationMs} ms > 1400 ms)."
            rms < 0.004f -> "Recording too quiet / silent (RMS=${"%.4f".format(rms)})."
            clipRatio > 0.05f -> "Recording heavily clipped (${"%.1f".format(clipRatio * 100)}%)."
            absDc > 0.05f -> "Excessive DC offset detected."
            else -> null
        }
        return WakeSampleQuality(
            durationMs = durationMs,
            frameCount = frameCount,
            rms = rms,
            snrDbEstimate = snrDb,
            clippedRatio = clipRatio,
            absDcOffset = absDc,
            passed = failReason == null,
            failureReason = failReason
        )
    }

    internal fun trimActiveSpeechRegion(pcm16: ShortArray): ShortArray {
        if (pcm16.size <= FRAME_SAMPLES * 2) return pcm16
        val window = HOP_SAMPLES
        val energies = DoubleArray(pcm16.size / window)
        var peak = 0.0
        for (i in energies.indices) {
            var e = 0.0
            val start = i * window
            for (j in 0 until window) {
                val v = pcm16[start + j] / 32768.0
                e += v * v
            }
            val rms = sqrt(e / window)
            energies[i] = rms
            if (rms > peak) peak = rms
        }
        if (peak < 0.003) return pcm16
        val gate = max(0.003, peak * 0.14)
        val first = energies.indexOfFirst { it >= gate }.takeIf { it >= 0 } ?: return pcm16
        val last = energies.indexOfLast { it >= gate }.takeIf { it >= first } ?: return pcm16
        val padFrames = 6 // 60 ms margin to preserve weak initial/final fricatives
        val startSample = max(0, (first - padFrames) * window)
        val endSample = min(pcm16.size, (last + 1 + padFrames) * window)
        return pcm16.copyOfRange(startSample, endSample)
    }

    internal fun extractCmsFeatures30(pcm16: ShortArray): FloatArray {
        if (pcm16.size < FRAME_SAMPLES) return FloatArray(0)
        val numFrames = 1 + ((pcm16.size - FRAME_SAMPLES) / HOP_SAMPLES)
        val cepstra = Array(numFrames) { FloatArray(NUM_CEPSTRAL) }
        val real = DoubleArray(FFT_SIZE)
        val imag = DoubleArray(FFT_SIZE)
        val power = DoubleArray(FFT_SIZE / 2 + 1)
        val logMel = DoubleArray(NUM_MEL_BINS)

        for (t in 0 until numFrames) {
            val base = t * HOP_SAMPLES
            real.fill(0.0)
            imag.fill(0.0)
            for (n in 0 until FRAME_SAMPLES) {
                real[n] = (pcm16[base + n] / 32768.0) * hannWindow[n]
            }
            fftInPlace(real, imag)
            for (k in power.indices) {
                power[k] = real[k] * real[k] + imag[k] * imag[k]
            }
            for (m in 0 until NUM_MEL_BINS) {
                val filter = melFilters[m]
                var e = 0.0
                for (i in filter.weights.indices) {
                    e += power[filter.startBin + i] * filter.weights[i]
                }
                logMel[m] = ln(max(0.0, e) + LOG_FLOOR_EPS)
            }
            for (k in 0 until NUM_CEPSTRAL) {
                val row = dctMatrix[k]
                var acc = 0.0
                for (m in 0 until NUM_MEL_BINS) {
                    acc += row[m] * logMel[m]
                }
                cepstra[t][k] = acc.toFloat()
            }
        }

        // Pack [c1..c15, delta_c1..delta_c15] with symmetric N=2 regression and edge clamping.
        val out = FloatArray(numFrames * FEATURE_DIM)
        val mean = DoubleArray(FEATURE_DIM)
        for (t in 0 until numFrames) {
            val cm2 = cepstra[max(0, t - 2)]
            val cm1 = cepstra[max(0, t - 1)]
            val c0 = cepstra[t]
            val cp1 = cepstra[min(numFrames - 1, t + 1)]
            val cp2 = cepstra[min(numFrames - 1, t + 2)]
            val rowOff = t * FEATURE_DIM
            for (i in 0 until STATIC_USED_DIMS) {
                val k = i + 1
                val s = c0[k]
                val d = ((cp1[k] - cm1[k]) + 2.0f * (cp2[k] - cm2[k])) * 0.1f
                out[rowOff + i] = s
                out[rowOff + STATIC_USED_DIMS + i] = d
                mean[i] += s
                mean[STATIC_USED_DIMS + i] += d
            }
        }
        for (d in 0 until FEATURE_DIM) {
            mean[d] /= numFrames.toDouble()
        }
        for (t in 0 until numFrames) {
            val rowOff = t * FEATURE_DIM
            for (d in 0 until FEATURE_DIM) {
                out[rowOff + d] = (out[rowOff + d] - mean[d]).toFloat()
            }
        }
        return out
    }

    internal fun normalizedDtwSimilarity(a: FloatArray, b: FloatArray): Float {
        val n = a.size / FEATURE_DIM
        val m = b.size / FEATURE_DIM
        if (n == 0 || m == 0) return 0.0f
        val radius = max(12, abs(n - m) + 4)
        val inf = 1.0e20
        var prev = DoubleArray(m + 1) { inf }
        var cur = DoubleArray(m + 1) { inf }
        prev[0] = 0.0

        for (i in 1..n) {
            cur.fill(inf)
            val lo = max(1, i - radius)
            val hi = min(m, i + radius)
            for (j in lo..hi) {
                val dist = cosineDistance(a, (i - 1) * FEATURE_DIM, b, (j - 1) * FEATURE_DIM)
                val bestPrev = min(prev[j - 1], min(prev[j] + 0.15, cur[j - 1] + 0.15))
                cur[j] = dist + bestPrev
            }
            val tmp = prev
            prev = cur
            cur = tmp
        }
        val avgCost = prev[m] / (n + m)
        return (1.0 - avgCost).toFloat().coerceIn(0.0f, 1.0f)
    }

    private fun cosineDistance(a: FloatArray, aOff: Int, b: FloatArray, bOff: Int): Double {
        var dot = 0.0
        var na = 0.0
        var nb = 0.0
        for (d in 0 until FEATURE_DIM) {
            val va = a[aOff + d].toDouble()
            val vb = b[bOff + d].toDouble()
            dot += va * vb
            na += va * va
            nb += vb * vb
        }
        val denom = sqrt(na * nb)
        if (denom < 1.0e-12) return 1.0
        return (1.0 - (dot / denom)).coerceIn(0.0, 2.0)
    }

    private fun fftInPlace(real: DoubleArray, imag: DoubleArray) {
        val n = real.size
        var j = 0
        for (i in 1 until n) {
            var bit = n ushr 1
            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit ushr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = real[i]; real[i] = real[j]; real[j] = tr
                val ti = imag[i]; imag[i] = imag[j]; imag[j] = ti
            }
        }
        var len = 2
        while (len <= n) {
            val ang = -2.0 * PI / len
            val wlenRe = cos(ang)
            val wlenIm = sin(ang)
            var i = 0
            while (i < n) {
                var wRe = 1.0
                var wIm = 0.0
                for (k in 0 until (len / 2)) {
                    val uRe = real[i + k]
                    val uIm = imag[i + k]
                    val vRe = real[i + k + len / 2] * wRe - imag[i + k + len / 2] * wIm
                    val vIm = real[i + k + len / 2] * wIm + imag[i + k + len / 2] * wRe
                    real[i + k] = uRe + vRe
                    imag[i + k] = uIm + vIm
                    real[i + k + len / 2] = uRe - vRe
                    imag[i + k + len / 2] = uIm - vIm
                    val nextRe = wRe * wlenRe - wIm * wlenIm
                    wIm = wRe * wlenIm + wIm * wlenRe
                    wRe = nextRe
                }
                i += len
            }
            len = len shl 1
        }
    }

    private fun hzToMelHtk(hz: Double): Double = 2595.0 * log10(1.0 + hz / 700.0)
    private fun melToHzHtk(mel: Double): Double = 700.0 * (10.0.pow(mel / 2595.0) - 1.0)

    private fun writeFloatArrayLe(file: File, values: FloatArray) {
        val bb = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in values) bb.putFloat(v)
        FileOutputStream(file).use { out ->
            out.write(bb.array())
            out.flush()
            out.fd.sync()
        }
    }

    private fun readFloatArrayLe(file: File): FloatArray? {
        if (!file.exists() || !file.isFile) return null
        return try {
            val bytes = file.readBytes()
            if (bytes.isEmpty() || bytes.size % 4 != 0) return null
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            FloatArray(bytes.size / 4) { bb.getFloat() }
        } catch (_: Throwable) {
            null
        }
    }

    private fun loadSummaryLocked(appFilesDir: File): WakeCalibrationSummary {
        return try {
            val file = File(getCalibrationDir(appFilesDir), MANIFEST_FILE_NAME)
            if (!file.exists() || !file.isFile) {
                return WakeCalibrationSummary()
            }
            val obj = JSONObject(String(file.readBytes(), StandardCharsets.UTF_8))
            val stage = runCatching {
                WakeCalibrationStage.valueOf(obj.optString("status", WakeCalibrationStage.NOT_CALIBRATED.name))
            }.getOrDefault(WakeCalibrationStage.NOT_CALIBRATED)

            val samplesArr = obj.optJSONArray("samples") ?: JSONArray()
            val samples = ArrayList<WakeRecordedSampleMeta>(samplesArr.length())
            for (i in 0 until samplesArr.length()) {
                val item = samplesArr.getJSONObject(i)
                val target = runCatching { WakeCalibrationTarget.valueOf(item.getString("target")) }.getOrNull() ?: continue
                val cond = runCatching { WakeRecordingCondition.valueOf(item.getString("condition")) }
                    .getOrDefault(WakeRecordingCondition.QUIET_NEAR)
                samples.add(
                    WakeRecordedSampleMeta(
                        id = item.getString("id"),
                        target = target,
                        condition = cond,
                        recordedEpochMs = item.optLong("recordedEpochMs", 0L),
                        frameCount = item.optInt("frameCount", 0),
                        rms = item.optDouble("rms", 0.0).toFloat(),
                        snrDbEstimate = item.optDouble("snrDbEstimate", 0.0).toFloat()
                    )
                )
            }
            val evalObj = obj.optJSONObject("lastEvaluation")
            val lastEval = evalObj?.let {
                WakeCalibrationEvaluation(
                    evaluatedEpochMs = it.optLong("evaluatedEpochMs", 0L),
                    positiveCount = it.optInt("positiveCount", 0),
                    negativeCount = it.optInt("negativeCount", 0),
                    falseRejectRate = it.optDouble("falseRejectRate", 1.0).toFloat(),
                    falseAcceptRate = it.optDouble("falseAcceptRate", 1.0).toFloat(),
                    minPositiveNegativeMargin = it.optDouble("minPositiveNegativeMargin", 0.0).toFloat(),
                    passedThresholds = it.optBoolean("passedThresholds", false),
                    summary = it.optString("summary", "")
                )
            }
            buildSummary(stage, samples, lastEval)
        } catch (_: Throwable) {
            WakeCalibrationSummary()
        }
    }

    private fun saveSummaryLocked(appFilesDir: File, summary: WakeCalibrationSummary) {
        val dir = getCalibrationDir(appFilesDir)
        if (!dir.exists() && !dir.mkdirs()) return
        val obj = JSONObject()
        obj.put("status", summary.status.name)
        val arr = JSONArray()
        for (s in summary.samples) {
            val item = JSONObject()
            item.put("id", s.id)
            item.put("target", s.target.name)
            item.put("condition", s.condition.name)
            item.put("recordedEpochMs", s.recordedEpochMs)
            item.put("frameCount", s.frameCount)
            item.put("rms", s.rms.toDouble())
            item.put("snrDbEstimate", s.snrDbEstimate.toDouble())
            arr.put(item)
        }
        obj.put("samples", arr)
        summary.lastEvaluation?.let { ev ->
            val evObj = JSONObject()
            evObj.put("evaluatedEpochMs", ev.evaluatedEpochMs)
            evObj.put("positiveCount", ev.positiveCount)
            evObj.put("negativeCount", ev.negativeCount)
            evObj.put("falseRejectRate", ev.falseRejectRate.toDouble())
            evObj.put("falseAcceptRate", ev.falseAcceptRate.toDouble())
            evObj.put("minPositiveNegativeMargin", ev.minPositiveNegativeMargin.toDouble())
            evObj.put("passedThresholds", ev.passedThresholds)
            evObj.put("summary", ev.summary)
            obj.put("lastEvaluation", evObj)
        }
        val tmp = File(dir, "$MANIFEST_FILE_NAME.tmp")
        val target = File(dir, MANIFEST_FILE_NAME)
        try {
            FileOutputStream(tmp).use { out ->
                out.write(obj.toString().toByteArray(StandardCharsets.UTF_8))
                out.flush()
                out.fd.sync()
            }
            if (target.exists()) target.delete()
            tmp.renameTo(target)
        } catch (_: Throwable) {
            tmp.delete()
        }
    }

    private fun buildSummary(
        status: WakeCalibrationStage,
        samples: List<WakeRecordedSampleMeta>,
        lastEval: WakeCalibrationEvaluation?
    ): WakeCalibrationSummary {
        val counts = WakeCalibrationTarget.entries.associateWith { t -> samples.count { it.target == t } }
        val pos = samples.count { !it.target.isHardNegative }
        val neg = samples.count { it.target.isHardNegative }
        val effectiveStatus = if (pos == 0 && neg == 0 && status == WakeCalibrationStage.EVALUATED_READY_FOR_NATIVE) {
            WakeCalibrationStage.NOT_CALIBRATED
        } else {
            status
        }
        return WakeCalibrationSummary(
            status = effectiveStatus,
            positiveSampleCount = pos,
            negativeSampleCount = neg,
            perTargetCounts = counts,
            lastEvaluation = lastEval,
            samples = samples
        )
    }
}
