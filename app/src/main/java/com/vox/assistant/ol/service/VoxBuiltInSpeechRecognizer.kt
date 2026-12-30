package com.vox.assistant.ol.service

import com.vox.assistant.ol.VoxWhisperBridge
import com.vox.assistant.ol.VoxWhisperBridge.WhisperApi
import java.io.File
import java.io.InputStream
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Built-in offline multilingual [OlSpeechRecognizer] powered by the bundled
 * MIT-licensed OpenAI Whisper model (`ggml-base-q5_1.bin`) and `whisper.cpp`
 * v1.9.6 (`libvox_whisper.so`).
 *
 * - Automatically unpacks the bundled model from APK/AAB assets on first use
 *   (no manual download, no `.ol` import, no internet access).
 * - Supports English (`en`), Urdu script (`ur`), and automatic multilingual
 *   detection (`auto`) for mixed Urdu-English speech.
 * - Fails closed if the native runtime or bundled asset is missing/corrupted.
 * - Never fabricates transcripts or returns stale output after cancellation.
 */
class VoxBuiltInSpeechRecognizer(
    private val appFilesDir: File,
    private val openBundledAsset: () -> InputStream?,
    private val whisperApi: WhisperApi = VoxWhisperBridge.api,
    private val maxThreads: Int = defaultThreadCount()
) : OlSpeechRecognizer {

    enum class ReadinessState(val userMessage: String) {
        READY("Built-in offline speech engine ready."),
        ASSET_MISSING("Built-in speech model asset is missing from this build."),
        MODEL_CORRUPTED("Built-in speech model failed integrity verification."),
        RUNTIME_UNAVAILABLE("Built-in speech runtime library is unavailable."),
        INIT_FAILED("Built-in speech engine failed to initialize."),
        SHUT_DOWN("Built-in speech engine has been shut down.")
    }

    private val lock = Any()
    private val cancelRequested = AtomicBoolean(false)

    @Volatile
    private var initialized: Boolean = false

    @Volatile
    private var shutDown: Boolean = false

    @Volatile
    private var lastState: ReadinessState = ReadinessState.ASSET_MISSING

    @Volatile
    private var lastDetail: String = "Built-in speech engine pending initialization."

    fun getReadinessState(): ReadinessState = lastState

    fun getReadinessDetail(): String = lastDetail

    fun ensureReady(): ReadinessState {
        synchronized(lock) {
            if (shutDown) {
                lastState = ReadinessState.SHUT_DOWN
                lastDetail = ReadinessState.SHUT_DOWN.userMessage
                return lastState
            }
            if (initialized && whisperApi.isLibraryLoaded()) {
                lastState = ReadinessState.READY
                return lastState
            }
            if (!whisperApi.isLibraryLoaded() && !whisperApi.ensureLibraryLoaded()) {
                initialized = false
                lastState = ReadinessState.RUNTIME_UNAVAILABLE
                lastDetail = ReadinessState.RUNTIME_UNAVAILABLE.userMessage
                return lastState
            }
            val provisioned = VoxBundledWhisperProvisioner.ensureProvisioned(
                appFilesDir = appFilesDir,
                openAssetStream = openBundledAsset
            )
            if (!provisioned.isReady || provisioned.modelFile == null) {
                initialized = false
                lastDetail = provisioned.detail
                lastState = when (provisioned.status) {
                    VoxBundledWhisperProvisioner.ProvisionStatus.CORRUPTED -> ReadinessState.MODEL_CORRUPTED
                    VoxBundledWhisperProvisioner.ProvisionStatus.IO_ERROR -> ReadinessState.INIT_FAILED
                    else -> ReadinessState.ASSET_MISSING
                }
                return lastState
            }
            val initCode = whisperApi.init(provisioned.modelFile.path)
            if (initCode != VoxWhisperBridge.ERR_NONE) {
                initialized = false
                lastState = ReadinessState.INIT_FAILED
                lastDetail = whisperApi.getLastError().ifBlank { ReadinessState.INIT_FAILED.userMessage }
                return lastState
            }
            initialized = true
            cancelRequested.set(false)
            lastState = ReadinessState.READY
            lastDetail = provisioned.detail
            return lastState
        }
    }

    override fun isAvailable(): Boolean {
        if (shutDown) return false
        if (lastState == ReadinessState.INIT_FAILED) return false
        if (!whisperApi.isLibraryLoaded() && !whisperApi.ensureLibraryLoaded()) {
            lastState = ReadinessState.RUNTIME_UNAVAILABLE
            lastDetail = ReadinessState.RUNTIME_UNAVAILABLE.userMessage
            return false
        }
        if (initialized) return true
        // Fast non-blocking check for UI threads: ready once native runtime is loaded and bundled asset exists or is unpacked.
        val inspected = VoxBundledWhisperProvisioner.inspectProvisionedModelFast(appFilesDir)
        if (inspected.isReady) return true
        if (openAssetPeekAvailable()) return true
        lastState = if (inspected.status == VoxBundledWhisperProvisioner.ProvisionStatus.CORRUPTED) {
            ReadinessState.MODEL_CORRUPTED
        } else {
            ReadinessState.ASSET_MISSING
        }
        lastDetail = inspected.detail
        return false
    }

    override fun recognize(
        pcm16: ShortArray,
        sampleRateHz: Int,
        localeTag: String
    ): OlSpeechRecognitionResult {
        if (sampleRateHz != EXPECTED_SAMPLE_RATE_HZ || pcm16.isEmpty()) {
            return OlSpeechRecognitionResult.Failed("Invalid audio input for speech recognition.")
        }
        if (cancelRequested.get()) {
            return OlSpeechRecognitionResult.Failed("Speech recognition cancelled.")
        }
        val state = ensureReady()
        if (state != ReadinessState.READY) {
            return OlSpeechRecognitionResult.Unavailable(lastDetail)
        }
        if (cancelRequested.get()) {
            return OlSpeechRecognitionResult.Failed("Speech recognition cancelled.")
        }
        val hint = mapLocaleToWhisperLanguage(localeTag)
        val output = whisperApi.transcribe(
            pcm16 = pcm16,
            sampleRateHz = sampleRateHz,
            languageHint = hint,
            maxThreads = maxThreads
        )
        if (cancelRequested.get() || output.statusCode == VoxWhisperBridge.ERR_CANCELLED) {
            return OlSpeechRecognitionResult.Failed("Speech recognition cancelled.")
        }
        if (output.statusCode != VoxWhisperBridge.ERR_NONE) {
            return OlSpeechRecognitionResult.Failed(
                output.errorDetail ?: "Offline speech transcription failed (code ${output.statusCode})."
            )
        }
        val text = output.text?.trim().orEmpty()
        if (text.isEmpty()) {
            return OlSpeechRecognitionResult.Failed("No speech detected.")
        }
        return OlSpeechRecognitionResult.Recognized(text)
    }

    override fun cancel() {
        cancelRequested.set(true)
        whisperApi.cancel()
    }

    override fun reset() {
        cancelRequested.set(false)
        whisperApi.reset()
    }

    override fun shutdown() {
        cancelRequested.set(true)
        synchronized(lock) {
            shutDown = true
            initialized = false
            whisperApi.shutdown()
            lastState = ReadinessState.SHUT_DOWN
            lastDetail = ReadinessState.SHUT_DOWN.userMessage
        }
    }

    private fun openAssetPeekAvailable(): Boolean {
        return try {
            val stream = openBundledAsset()
            if (stream != null) {
                stream.use { it.read() >= 0 }
            } else {
                false
            }
        } catch (_: Throwable) {
            false
        }
    }

    companion object {
        const val EXPECTED_SAMPLE_RATE_HZ = 16000

        fun mapLocaleToWhisperLanguage(localeTag: String): String {
            val tag = localeTag.trim().lowercase()
            return when {
                tag == "ur" || tag.startsWith("ur-") && !tag.contains("en") -> "ur"
                tag == "en" || tag.startsWith("en-") -> "en"
                else -> "auto"
            }
        }

        fun defaultThreadCount(): Int {
            val cores = try {
                Runtime.getRuntime().availableProcessors()
            } catch (_: Throwable) {
                2
            }
            return (cores - 1).coerceIn(1, 4)
        }
    }
}
