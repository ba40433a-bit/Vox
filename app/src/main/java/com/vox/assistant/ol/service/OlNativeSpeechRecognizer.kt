package com.vox.assistant.ol.service

import com.vox.assistant.ol.VoxNativeBridge
import com.vox.assistant.ol.VoxNativeBridge.SttErrorCode
import com.vox.assistant.ol.VoxNativeBridge.SttStage
import com.vox.assistant.ol.VoxNativeBridge.VoxNativeSttApi
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

/**
 * OL-owned [OlSpeechRecognizer] backed by [VoxNativeBridge.sttApi] and the native
 * `vox::stt::OlSttPipeline`.
 *
 * Security & readiness invariants:
 * - Loads model files strictly from app-private storage (`filesDir/models/ol_stt/<name>.ol`).
 * - Rejects traversal segments, path escapes, non-regular files, and non-`.ol` names.
 * - Requires both native initialization/structural validation and Kotlin `.ol` v1 container
 *   checksum/weights validation (`OlModelContainerValidator`). No model-signing system is used.
 * - Fails closed when no `.ol` model file is installed (`MODEL_MISSING`).
 * - Never returns partial, stale, or mock recognition transcripts.
 */
class OlNativeSpeechRecognizer internal constructor(
    private val appFilesDir: File,
    private val sttApi: VoxNativeSttApi = VoxNativeBridge.sttApi,
    private val modelFileName: String = DEFAULT_MODEL_FILE_NAME,
    private val containerValidator: (File) -> OlModelContainerValidator.ValidationReport = {
        OlModelContainerValidator.validateFile(it)
    }
) : OlSpeechRecognizer {

    enum class AvailabilityState(val userMessage: String) {
        LIBRARY_UNAVAILABLE("OL native speech library is unavailable."),
        INVALID_MODEL_PATH("Configured OL speech model path is outside approved private storage."),
        MODEL_MISSING("OL custom speech model is not installed."),
        MODEL_INIT_FAILED("OL speech model failed validation or initialization."),
        MODEL_CONTAINER_INVALID(
            "OL speech model failed container structure or checksum validation."
        ),
        SHUT_DOWN("OL speech recognizer has been shut down."),
        READY("OL speech recognizer ready.")
    }

    private val lock = Any()
    private val cancelRequested = AtomicBoolean(false)

    @Volatile
    private var shutDown: Boolean = false

    @Volatile
    private var lastAvailability: AvailabilityState = AvailabilityState.MODEL_MISSING

    @Volatile
    private var lastErrorDetail: String? = null

    fun getAvailabilityState(): AvailabilityState {
        synchronized(lock) {
            return evaluateAvailabilityLocked(allowInit = true)
        }
    }

    fun getLastErrorDetail(): String? = lastErrorDetail

    fun initialize(): AvailabilityState {
        synchronized(lock) {
            shutDown = false
            cancelRequested.set(false)
            return evaluateAvailabilityLocked(allowInit = true)
        }
    }

    /**
     * Safely replaces any currently loaded native model with the active file in
     * app-private storage, cancelling active inference and re-running structural
     * container validation.
     */
    fun replaceModel(): AvailabilityState {
        cancelRequested.set(true)
        synchronized(lock) {
            shutDown = false
            val resolved = resolveApprovedModelFile(appFilesDir, modelFileName)
            if (resolved == null) {
                lastErrorDetail = "Disallowed model file name or path."
                lastAvailability = AvailabilityState.INVALID_MODEL_PATH
                return lastAvailability
            }
            val (rootDir, modelFile) = resolved
            if (!modelFile.exists() || !modelFile.isFile) {
                try {
                    sttApi.shutdownStt()
                } catch (_: Throwable) {
                }
                lastErrorDetail = null
                lastAvailability = AvailabilityState.MODEL_MISSING
                return lastAvailability
            }
            if (!sttApi.isLibraryLoaded() && !sttApi.ensureLibraryLoaded()) {
                lastErrorDetail = null
                lastAvailability = AvailabilityState.LIBRARY_UNAVAILABLE
                return lastAvailability
            }
            val replaceErr = try {
                sttApi.replaceSttModel(modelFile.path, rootDir.path)
            } catch (t: Throwable) {
                lastErrorDetail = t.message ?: t::class.java.simpleName
                lastAvailability = AvailabilityState.MODEL_INIT_FAILED
                return lastAvailability
            }
            if (replaceErr != SttErrorCode.NONE) {
                lastErrorDetail = safeLastError().ifBlank { replaceErr.name }
                lastAvailability = AvailabilityState.MODEL_INIT_FAILED
                return lastAvailability
            }
            cancelRequested.set(false)
            return evaluateAvailabilityLocked(allowInit = false)
        }
    }

    override fun isAvailable(): Boolean {
        return getAvailabilityState() == AvailabilityState.READY
    }

    override fun recognize(
        pcm16: ShortArray,
        sampleRateHz: Int,
        localeTag: String
    ): OlSpeechRecognitionResult {
        val availability = synchronized(lock) {
            evaluateAvailabilityLocked(allowInit = true)
        }
        if (availability != AvailabilityState.READY) {
            val detail = lastErrorDetail
            val reason = if (!detail.isNullOrBlank() && availability == AvailabilityState.MODEL_INIT_FAILED) {
                "${availability.userMessage} ($detail)"
            } else {
                availability.userMessage
            }
            return OlSpeechRecognitionResult.Unavailable(reason)
        }

        if (pcm16.isEmpty()) {
            return OlSpeechRecognitionResult.Failed("Empty audio input.")
        }
        if (sampleRateHz != VoxNativeBridge.DEFAULT_SAMPLE_RATE_HZ) {
            return OlSpeechRecognitionResult.Failed(
                "Unsupported sample rate: ${sampleRateHz} Hz (expected ${VoxNativeBridge.DEFAULT_SAMPLE_RATE_HZ} Hz)."
            )
        }
        if (pcm16.size > VoxNativeBridge.STT_MAX_INPUT_SAMPLES) {
            return OlSpeechRecognitionResult.Failed(
                "Audio exceeds maximum length (${VoxNativeBridge.STT_MAX_INPUT_SAMPLES} samples)."
            )
        }

        if (cancelRequested.get()) {
            return OlSpeechRecognitionResult.Failed("Speech recognition cancelled.")
        }

        val outcome = try {
            sttApi.recognizeSttPcm16(pcm16, pcm16.size)
        } catch (t: Throwable) {
            val msg = t.message ?: t::class.java.simpleName
            lastErrorDetail = msg
            return OlSpeechRecognitionResult.Failed("Native STT call failed: $msg")
        }

        // Prevent delivering a stale transcript if cancellation arrived concurrently.
        if (cancelRequested.get()) {
            return OlSpeechRecognitionResult.Failed("Speech recognition cancelled.")
        }

        return mapOutcomeToResult(outcome)
    }

    override fun cancel() {
        cancelRequested.set(true)
        try {
            sttApi.cancelStt()
        } catch (_: Throwable) {
            // Best-effort cancellation.
        }
    }

    override fun reset() {
        cancelRequested.set(false)
        synchronized(lock) {
            if (!shutDown) {
                try {
                    sttApi.resetStt()
                } catch (_: Throwable) {
                    // Best-effort reset.
                }
            }
        }
    }

    override fun shutdown() {
        cancelRequested.set(true)
        synchronized(lock) {
            shutDown = true
            lastAvailability = AvailabilityState.SHUT_DOWN
            lastErrorDetail = null
            try {
                sttApi.shutdownStt()
            } catch (_: Throwable) {
                // Best-effort shutdown.
            }
        }
    }

    private fun evaluateAvailabilityLocked(allowInit: Boolean): AvailabilityState {
        if (shutDown) {
            lastAvailability = AvailabilityState.SHUT_DOWN
            return lastAvailability
        }

        val resolved = resolveApprovedModelFile(appFilesDir, modelFileName)
        if (resolved == null) {
            lastErrorDetail = "Disallowed model file name or path."
            lastAvailability = AvailabilityState.INVALID_MODEL_PATH
            return lastAvailability
        }
        val (rootDir, modelFile) = resolved
        if (!modelFile.exists() || !modelFile.isFile) {
            lastErrorDetail = null
            lastAvailability = AvailabilityState.MODEL_MISSING
            return lastAvailability
        }

        if (!sttApi.isLibraryLoaded() && !(allowInit && sttApi.ensureLibraryLoaded())) {
            lastErrorDetail = null
            lastAvailability = AvailabilityState.LIBRARY_UNAVAILABLE
            return lastAvailability
        }

        if (!sttApi.isSttInitialized() && allowInit) {
            val initErr = try {
                sttApi.initializeStt(modelFile.path, rootDir.path)
            } catch (t: Throwable) {
                lastErrorDetail = t.message ?: t::class.java.simpleName
                lastAvailability = AvailabilityState.MODEL_INIT_FAILED
                return lastAvailability
            }
            if (initErr != SttErrorCode.NONE && initErr != SttErrorCode.ALREADY_INITIALIZED) {
                val nativeErr = safeLastError()
                lastErrorDetail = nativeErr.ifBlank { initErr.name }
                lastAvailability = if (initErr == SttErrorCode.LIBRARY_UNAVAILABLE) {
                    AvailabilityState.LIBRARY_UNAVAILABLE
                } else {
                    AvailabilityState.MODEL_INIT_FAILED
                }
                return lastAvailability
            }
        }

        val status = try {
            sttApi.getSttStatus()
        } catch (t: Throwable) {
            lastErrorDetail = t.message ?: t::class.java.simpleName
            lastAvailability = AvailabilityState.MODEL_INIT_FAILED
            return lastAvailability
        }

        if (!status.libraryLoaded) {
            lastAvailability = AvailabilityState.LIBRARY_UNAVAILABLE
            return lastAvailability
        }
        if (!status.initialized || !status.structurallyValid) {
            lastErrorDetail = status.lastError
            lastAvailability = AvailabilityState.MODEL_INIT_FAILED
            return lastAvailability
        }
        val validationReport = containerValidator(modelFile)
        if (!validationReport.isContainerValid) {
            try {
                sttApi.shutdownStt()
            } catch (_: Throwable) {
                // Best-effort unload of rejected container.
            }
            lastErrorDetail = validationReport.detail.ifBlank { null }
            lastAvailability = AvailabilityState.MODEL_CONTAINER_INVALID
            return lastAvailability
        }

        lastErrorDetail = null
        lastAvailability = AvailabilityState.READY
        return lastAvailability
    }

    private fun mapOutcomeToResult(outcome: VoxNativeBridge.SttRecognitionOutcome): OlSpeechRecognitionResult {
        if (outcome.error == SttErrorCode.NONE) {
            val text = outcome.transcript
                ?: return OlSpeechRecognitionResult.Failed("Native STT returned no transcript buffer.")
            return OlSpeechRecognitionResult.Recognized(text)
        }

        val detail = outcome.errorMessage?.takeIf { it.isNotBlank() } ?: outcome.error.name
        lastErrorDetail = detail
        return when (outcome.error) {
            SttErrorCode.NONE -> {
                val text = outcome.transcript
                    ?: return OlSpeechRecognitionResult.Failed("Native STT returned no transcript buffer.")
                OlSpeechRecognitionResult.Recognized(text)
            }
            SttErrorCode.LIBRARY_UNAVAILABLE,
            SttErrorCode.NOT_INITIALIZED -> OlSpeechRecognitionResult.Unavailable(
                "OL speech recognition engine is unavailable: $detail"
            )
            SttErrorCode.CANCELLED -> OlSpeechRecognitionResult.Failed("Speech recognition cancelled.")
            SttErrorCode.EMPTY_INPUT -> OlSpeechRecognitionResult.Failed("Empty audio input.")
            SttErrorCode.BUFFER_TOO_SMALL,
            SttErrorCode.ALLOCATION_LIMIT_EXCEEDED,
            SttErrorCode.OUT_OF_MEMORY,
            SttErrorCode.NUMERICAL_ERROR,
            SttErrorCode.NON_FINITE_VALUE,
            SttErrorCode.INVALID_ARGUMENT,
            SttErrorCode.INVALID_MODEL_STATE,
            SttErrorCode.UNSUPPORTED_ARCHITECTURE,
            SttErrorCode.UNSUPPORTED_WEIGHT_TYPE,
            SttErrorCode.DIMENSION_MISMATCH,
            SttErrorCode.MISSING_TENSOR,
            SttErrorCode.DUPLICATE_TENSOR,
            SttErrorCode.UNEXPECTED_TENSOR,
            SttErrorCode.INVALID_TENSOR_SHAPE,
            SttErrorCode.INVALID_TENSOR_OFFSET,
            SttErrorCode.INVALID_WEIGHTS_DATA,
            SttErrorCode.ALREADY_INITIALIZED -> {
                val stagePrefix = if (outcome.stage != SttStage.NONE) "${outcome.stage.name}: " else ""
                OlSpeechRecognitionResult.Failed("${stagePrefix}$detail")
            }
        }
    }

    private fun safeLastError(): String {
        return try {
            sttApi.getSttLastError()
        } catch (_: Throwable) {
            ""
        }
    }

    companion object {
        const val APPROVED_MODEL_RELATIVE_DIR = "models/ol_stt"
        const val DEFAULT_MODEL_FILE_NAME = "active.ol"

        internal fun resolveApprovedModelFile(
            appFilesDir: File,
            fileName: String
        ): Pair<File, File>? {
            if (fileName.isBlank() ||
                fileName.contains('\u0000') ||
                fileName.contains('/') ||
                fileName.contains('\\') ||
                fileName.contains("..") ||
                !fileName.endsWith(".ol")
            ) {
                return null
            }
            return try {
                val canonicalRoot = File(appFilesDir, APPROVED_MODEL_RELATIVE_DIR).canonicalFile
                val canonicalFile = File(canonicalRoot, fileName).canonicalFile
                val rootPrefix = canonicalRoot.path + File.separator
                if (canonicalFile.parentFile != canonicalRoot || !canonicalFile.path.startsWith(rootPrefix)) {
                    null
                } else {
                    canonicalRoot to canonicalFile
                }
            } catch (_: Throwable) {
                null
            }
        }
    }
}
