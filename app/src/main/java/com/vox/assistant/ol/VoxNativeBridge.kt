package com.vox.assistant.ol

import com.vox.assistant.ol.security.AppIdentity

/**
 * Kotlin-to-C++ JNI bridge for VoxEngine and the Phase 3 native audio pipeline.
 *
 * Strictly manages native library loading, lifecycle transitions, PCM frame
 * submission, noise reduction / VAD controls, and error reporting without
 * exposing native pointers to Kotlin.
 */
object VoxNativeBridge {

    const val NATIVE_LIBRARY_NAME: String = "vox_native"
    const val DEFAULT_SAMPLE_RATE_HZ: Int = 16000
    const val DEFAULT_CHANNELS: Int = 1
    const val DEFAULT_FRAME_SAMPLES: Int = 320

    enum class NativeErrorCode(val code: Int) {
        NONE(0),
        INVALID_CONFIG(1),
        ALREADY_INITIALIZED(2),
        NOT_INITIALIZED(3),
        INVALID_STATE_TRANSITION(4),
        INTERNAL_ERROR(5),
        LIBRARY_UNAVAILABLE(-1);

        companion object {
            fun fromNativeCode(code: Int): NativeErrorCode =
                entries.firstOrNull { it.code == code } ?: INTERNAL_ERROR
        }
    }

    enum class AudioErrorCode(val code: Int) {
        NONE(0),
        INVALID_CONFIG(1),
        ALREADY_INITIALIZED(2),
        NOT_INITIALIZED(3),
        INVALID_BUFFER(4),
        BUFFER_OVERFLOW(5),
        BUFFER_UNDERFLOW(6),
        INTERNAL_ERROR(7),
        LIBRARY_UNAVAILABLE(-1);

        companion object {
            fun fromNativeCode(code: Int): AudioErrorCode =
                entries.firstOrNull { it.code == code } ?: INTERNAL_ERROR
        }
    }

    enum class VadState(val ordinalValue: Int) {
        SILENCE(0),
        SPEECH_START(1),
        SPEECH(2),
        SPEECH_END(3),
        UNKNOWN(-1);

        val isSpeechActive: Boolean
            get() = this == SPEECH_START || this == SPEECH

        companion object {
            fun fromNativeOrdinal(value: Int): VadState =
                entries.firstOrNull { it.ordinalValue == value } ?: UNKNOWN
        }
    }

    enum class CaptureState(val ordinalValue: Int) {
        IDLE(0),
        CAPTURING(1),
        PAUSED(2),
        STOPPED(3)
    }

    data class NativeEngineStatus(
        val libraryLoaded: Boolean,
        val initialized: Boolean,
        val state: String,
        val engineVersion: String?,
        val statusSummary: String?,
        val lastError: String?
    )

    enum class WakeCalibrationStatus(val ordinalValue: Int) {
        NOT_CALIBRATED(0),
        TEST_TEMPLATES_ONLY(1),
        VALIDATED(2);

        companion object {
            fun fromNativeOrdinal(value: Int): WakeCalibrationStatus =
                entries.firstOrNull { it.ordinalValue == value } ?: NOT_CALIBRATED
        }
    }

    enum class WakeErrorCode(val code: Int) {
        NONE(0),
        INVALID_CONFIG(1),
        ALREADY_INITIALIZED(2),
        NOT_INITIALIZED(3),
        INVALID_BUFFER(4),
        INTERNAL_ERROR(5),
        NOT_CALIBRATED(6),
        LIBRARY_UNAVAILABLE(-1);

        companion object {
            fun fromNativeCode(code: Int): WakeErrorCode =
                entries.firstOrNull { it.code == code } ?: INTERNAL_ERROR
        }
    }

    data class WakeWordTriggerEvent(
        val sequence: Long,
        val phraseOrdinal: Int,
        val confidence: Float
    )

    data class AudioFrameOutcome(
        val error: AudioErrorCode,
        val vadState: VadState,
        val denoisedSamples: Int = 0,
        val wakeTriggered: Boolean = false,
        val wakeTriggerEvent: WakeWordTriggerEvent? = null
    )

    internal interface VoxNativeAudioApi {
        fun isEngineInitialized(): Boolean
        fun isAudioInitialized(): Boolean
        fun initializeAudio(
            sampleRateHz: Int = DEFAULT_SAMPLE_RATE_HZ,
            channels: Int = DEFAULT_CHANNELS,
            frameSamples: Int = DEFAULT_FRAME_SAMPLES
        ): AudioErrorCode
        fun configureNoiseReduction(enabled: Boolean, strength: Float): AudioErrorCode
        fun configureVad(
            sensitivity: Float,
            minSpeechFrames: Int = 2,
            hangoverFrames: Int = 12
        ): AudioErrorCode
        fun setCaptureState(state: CaptureState): AudioErrorCode
        fun submitPcm16Frame(
            samples: ShortArray,
            sampleCount: Int = samples.size,
            denoisedOut: ShortArray? = null
        ): AudioFrameOutcome
        fun recordDroppedFrame(): AudioErrorCode
        fun shutdownAudio(): AudioErrorCode
    }

    internal interface VoxNativeWakeWordApi {
        fun initializeWakeWord(): WakeErrorCode
        fun shutdownWakeWord(): WakeErrorCode
        fun resetWakeWord(): WakeErrorCode
        fun configureWakeWord(
            enabled: Boolean,
            phraseOrdinal: Int,
            sensitivity: Float,
            cooldownMs: Int = 2000
        ): WakeErrorCode
        fun setWakeWordPaused(paused: Boolean): WakeErrorCode
        fun getWakeCalibrationStatus(): WakeCalibrationStatus
        fun getWakeDiagnostics(): String
        fun installLocalCalibratedTemplateBank(
            phraseOrdinals: IntArray,
            isNegativeFlags: BooleanArray,
            frameCounts: IntArray,
            flatFeatures: FloatArray,
            falseRejectRate: Float,
            falseAcceptRate: Float,
            minMargin: Float
        ): WakeErrorCode = WakeErrorCode.LIBRARY_UNAVAILABLE
        fun clearWakeTemplates(): WakeErrorCode = WakeErrorCode.LIBRARY_UNAVAILABLE
        fun getWakeTemplateCounts(): Pair<Int, Int> = 0 to 0
    }

    // ==========================================
    // Phase 5F: OL-STT Native Bridge Contracts
    // ==========================================

    const val STT_MAX_INPUT_SAMPLES: Int = 96_000
    internal const val STT_OUT_META_LENGTH: Int = 6

    enum class SttErrorCode(val code: Int) {
        NONE(0),
        NOT_INITIALIZED(1),
        ALREADY_INITIALIZED(2),
        INVALID_ARGUMENT(3),
        INVALID_MODEL_STATE(4),
        UNSUPPORTED_ARCHITECTURE(5),
        UNSUPPORTED_WEIGHT_TYPE(6),
        DIMENSION_MISMATCH(7),
        MISSING_TENSOR(8),
        DUPLICATE_TENSOR(9),
        UNEXPECTED_TENSOR(10),
        INVALID_TENSOR_SHAPE(11),
        INVALID_TENSOR_OFFSET(12),
        NON_FINITE_VALUE(13),
        ALLOCATION_LIMIT_EXCEEDED(14),
        OUT_OF_MEMORY(15),
        BUFFER_TOO_SMALL(16),
        EMPTY_INPUT(17),
        CANCELLED(18),
        NUMERICAL_ERROR(19),
        INVALID_WEIGHTS_DATA(20),
        LIBRARY_UNAVAILABLE(-1);

        companion object {
            fun fromNativeCode(code: Int): SttErrorCode =
                entries.firstOrNull { it.code == code } ?: INVALID_MODEL_STATE
        }
    }

    enum class SttStage(val ordinalValue: Int) {
        NONE(0),
        VALIDATION(1),
        INITIALIZATION(2),
        FRONTEND(3),
        GRU_INFERENCE(4),
        CTC_DECODE(5),
        CANCELLED(6);

        companion object {
            fun fromNativeOrdinal(value: Int): SttStage =
                entries.firstOrNull { it.ordinalValue == value } ?: VALIDATION
        }
    }

    data class SttEngineStatus(
        val libraryLoaded: Boolean,
        val initialized: Boolean,
        val structurallyValid: Boolean,
        val authenticModel: Boolean = false,
        val productionReady: Boolean = false,
        val inputDim: Int = 0,
        val vocabSize: Int = 0,
        val blankId: Int = 0,
        val maxFrames: Int = 0,
        val maxSamples: Int = 0,
        val scratchBytes: Long = 0L,
        val lastErrorCode: SttErrorCode = SttErrorCode.NOT_INITIALIZED,
        val lastStage: SttStage = SttStage.NONE,
        val lastLoaderError: Int = 0,
        val lastFrontendError: Int = 0,
        val lastError: String? = null
    )

    data class SttRecognitionOutcome(
        val error: SttErrorCode,
        val stage: SttStage = SttStage.NONE,
        val loaderError: Int = 0,
        val frontendError: Int = 0,
        val featureFrames: Int = 0,
        val tokenCount: Int = 0,
        val transcript: String? = null,
        val errorMessage: String? = null
    )

    internal interface VoxNativeSttApi {
        fun ensureLibraryLoaded(): Boolean
        fun isLibraryLoaded(): Boolean
        fun initializeStt(modelFilePath: String, allowedRootDir: String): SttErrorCode
        fun isSttInitialized(): Boolean
        fun getSttStatus(): SttEngineStatus
        fun getSttLastError(): String
        fun recognizeSttPcm16(
            pcmSamples: ShortArray,
            sampleCount: Int = pcmSamples.size
        ): SttRecognitionOutcome
        fun cancelStt()
        fun resetStt(): SttErrorCode
        fun shutdownStt(): SttErrorCode
        fun replaceSttModel(modelFilePath: String, allowedRootDir: String): SttErrorCode {
            shutdownStt()
            return initializeStt(modelFilePath, allowedRootDir)
        }
    }

    private val lock = Any()

    @Volatile
    private var loadAttempted: Boolean = false

    @Volatile
    private var libraryLoaded: Boolean = false

    @Volatile
    private var loadError: String? = null

    fun ensureLibraryLoaded(): Boolean {
        if (loadAttempted) return libraryLoaded
        synchronized(lock) {
            if (loadAttempted) return libraryLoaded
            loadAttempted = true
            try {
                System.loadLibrary(NATIVE_LIBRARY_NAME)
                libraryLoaded = true
                loadError = null
            } catch (t: Throwable) {
                libraryLoaded = false
                loadError = t.message ?: t::class.java.simpleName
            }
            return libraryLoaded
        }
    }

    fun isLibraryLoaded(): Boolean = libraryLoaded

    fun getLibraryLoadError(): String? = loadError

    // ==========================================
    // Phase 2: VoxEngine Core Lifecycle
    // ==========================================

    fun initialize(
        appId: String = AppIdentity.APPLICATION_ID,
        engineName: String = AppIdentity.RESERVED_NATIVE_ENGINE_NAME,
        enableDebugLogging: Boolean = BuildConfig.DEBUG
    ): NativeErrorCode {
        if (appId.isBlank() || engineName.isBlank()) {
            return NativeErrorCode.INVALID_CONFIG
        }
        synchronized(lock) {
            if (!ensureLibraryLoaded()) {
                return NativeErrorCode.LIBRARY_UNAVAILABLE
            }
            return try {
                if (nativeIsInitialized()) {
                    NativeErrorCode.ALREADY_INITIALIZED
                } else {
                    NativeErrorCode.fromNativeCode(
                        nativeInitialize(appId, engineName, enableDebugLogging)
                    )
                }
            } catch (t: Throwable) {
                loadError = t.message ?: t::class.java.simpleName
                NativeErrorCode.INTERNAL_ERROR
            }
        }
    }

    fun shutdown(): NativeErrorCode {
        synchronized(lock) {
            if (!libraryLoaded) {
                return NativeErrorCode.LIBRARY_UNAVAILABLE
            }
            return try {
                NativeErrorCode.fromNativeCode(nativeShutdown())
            } catch (t: Throwable) {
                loadError = t.message ?: t::class.java.simpleName
                NativeErrorCode.INTERNAL_ERROR
            }
        }
    }

    fun isInitialized(): Boolean {
        if (!libraryLoaded) return false
        return try {
            nativeIsInitialized()
        } catch (_: Throwable) {
            false
        }
    }

    fun getState(): String {
        if (!libraryLoaded) return "LIBRARY_UNAVAILABLE"
        return try {
            nativeGetState()
        } catch (_: Throwable) {
            "ERROR"
        }
    }

    fun getLastError(): String {
        if (!libraryLoaded) return loadError ?: "Native library not loaded."
        return try {
            nativeGetLastError()
        } catch (t: Throwable) {
            t.message ?: "Native error retrieval failed."
        }
    }

    fun getStatus(): NativeEngineStatus {
        if (!libraryLoaded) {
            return NativeEngineStatus(
                libraryLoaded = false,
                initialized = false,
                state = "LIBRARY_UNAVAILABLE",
                engineVersion = null,
                statusSummary = null,
                lastError = loadError ?: "Native library not loaded."
            )
        }
        return try {
            NativeEngineStatus(
                libraryLoaded = true,
                initialized = nativeIsInitialized(),
                state = nativeGetState(),
                engineVersion = nativeGetEngineVersion(),
                statusSummary = nativeGetStatusSummary(),
                lastError = nativeGetLastError().ifBlank { null }
            )
        } catch (t: Throwable) {
            NativeEngineStatus(
                libraryLoaded = true,
                initialized = false,
                state = "ERROR",
                engineVersion = null,
                statusSummary = null,
                lastError = t.message ?: t::class.java.simpleName
            )
        }
    }

    // ==========================================
    // Phase 3: Native Audio Pipeline, NR & VAD
    // ==========================================

    fun initializeAudio(
        sampleRateHz: Int = DEFAULT_SAMPLE_RATE_HZ,
        channels: Int = DEFAULT_CHANNELS,
        frameSamples: Int = DEFAULT_FRAME_SAMPLES
    ): AudioErrorCode {
        val validRate = sampleRateHz == 8000 || sampleRateHz == 16000 ||
            sampleRateHz == 32000 || sampleRateHz == 48000
        if (!validRate || channels != 1 || frameSamples !in 80..1024) {
            return AudioErrorCode.INVALID_CONFIG
        }
        synchronized(lock) {
            if (!ensureLibraryLoaded()) {
                return AudioErrorCode.LIBRARY_UNAVAILABLE
            }
            return try {
                AudioErrorCode.fromNativeCode(
                    nativeAudioInitialize(sampleRateHz, channels, frameSamples)
                )
            } catch (_: Throwable) {
                AudioErrorCode.INTERNAL_ERROR
            }
        }
    }

    fun shutdownAudio(): AudioErrorCode {
        synchronized(lock) {
            if (!libraryLoaded) {
                return AudioErrorCode.LIBRARY_UNAVAILABLE
            }
            return try {
                AudioErrorCode.fromNativeCode(nativeAudioShutdown())
            } catch (_: Throwable) {
                AudioErrorCode.INTERNAL_ERROR
            }
        }
    }

    fun isAudioInitialized(): Boolean {
        if (!libraryLoaded) return false
        return try {
            nativeAudioIsInitialized()
        } catch (_: Throwable) {
            false
        }
    }

    fun resetAudio(): AudioErrorCode {
        if (!libraryLoaded) return AudioErrorCode.LIBRARY_UNAVAILABLE
        return try {
            AudioErrorCode.fromNativeCode(nativeAudioReset())
        } catch (_: Throwable) {
            AudioErrorCode.INTERNAL_ERROR
        }
    }

    fun configureNoiseReduction(enabled: Boolean, strength: Float): AudioErrorCode {
        val clamped = strength.coerceIn(0f, 1f)
        if (!libraryLoaded) return AudioErrorCode.LIBRARY_UNAVAILABLE
        return try {
            AudioErrorCode.fromNativeCode(nativeAudioConfigureNoiseReduction(enabled, clamped))
        } catch (_: Throwable) {
            AudioErrorCode.INTERNAL_ERROR
        }
    }

    fun configureVad(
        sensitivity: Float,
        minSpeechFrames: Int = 2,
        hangoverFrames: Int = 12
    ): AudioErrorCode {
        if (minSpeechFrames < 1 || hangoverFrames < 1) {
            return AudioErrorCode.INVALID_CONFIG
        }
        val clamped = sensitivity.coerceIn(0f, 1f)
        if (!libraryLoaded) return AudioErrorCode.LIBRARY_UNAVAILABLE
        return try {
            AudioErrorCode.fromNativeCode(
                nativeAudioConfigureVad(clamped, minSpeechFrames, hangoverFrames)
            )
        } catch (_: Throwable) {
            AudioErrorCode.INTERNAL_ERROR
        }
    }

    fun setCaptureState(state: CaptureState): AudioErrorCode {
        if (!libraryLoaded) return AudioErrorCode.LIBRARY_UNAVAILABLE
        return try {
            AudioErrorCode.fromNativeCode(nativeAudioSetCaptureState(state.ordinalValue))
        } catch (_: Throwable) {
            AudioErrorCode.INTERNAL_ERROR
        }
    }

    fun recordDroppedFrame(): AudioErrorCode {
        if (!libraryLoaded) return AudioErrorCode.LIBRARY_UNAVAILABLE
        return try {
            AudioErrorCode.fromNativeCode(nativeAudioRecordDroppedFrame())
        } catch (_: Throwable) {
            AudioErrorCode.INTERNAL_ERROR
        }
    }

    fun submitPcm16Frame(
        samples: ShortArray,
        sampleCount: Int = samples.size,
        denoisedOut: ShortArray? = null
    ): AudioFrameOutcome {
        if (sampleCount <= 0 || sampleCount > samples.size) {
            return AudioFrameOutcome(AudioErrorCode.INVALID_BUFFER, VadState.UNKNOWN, 0)
        }
        if (denoisedOut != null && denoisedOut.size < sampleCount) {
            return AudioFrameOutcome(AudioErrorCode.INVALID_BUFFER, VadState.UNKNOWN, 0)
        }
        if (!libraryLoaded) {
            return AudioFrameOutcome(AudioErrorCode.LIBRARY_UNAVAILABLE, VadState.UNKNOWN, 0)
        }
        return try {
            val codeOrPacked = nativeAudioSubmitPcm16(samples, sampleCount, denoisedOut)
            if (codeOrPacked < 0) {
                AudioFrameOutcome(AudioErrorCode.fromNativeCode(-codeOrPacked), VadState.UNKNOWN, 0)
            } else {
                val lowNibble = codeOrPacked and 0x0F
                val vadOrdinal = lowNibble and 0x07
                val wakeFlag = (lowNibble and 0x08) != 0
                val writtenSamples = codeOrPacked ushr 4
                val triggerEvent = if (wakeFlag) consumeLastWakeTriggerInternal() else null
                AudioFrameOutcome(
                    error = AudioErrorCode.NONE,
                    vadState = VadState.fromNativeOrdinal(vadOrdinal),
                    denoisedSamples = writtenSamples,
                    wakeTriggered = triggerEvent != null,
                    wakeTriggerEvent = triggerEvent
                )
            }
        } catch (_: Throwable) {
            AudioFrameOutcome(AudioErrorCode.INTERNAL_ERROR, VadState.UNKNOWN, 0)
        }
    }

    // ==========================================
    // Phase 4A-4C: Native Wake Word Bridge
    // ==========================================

    fun initializeWakeWord(): WakeErrorCode {
        synchronized(lock) {
            if (!ensureLibraryLoaded()) {
                return WakeErrorCode.LIBRARY_UNAVAILABLE
            }
            return try {
                WakeErrorCode.fromNativeCode(nativeWakeInitialize())
            } catch (_: Throwable) {
                WakeErrorCode.INTERNAL_ERROR
            }
        }
    }

    fun shutdownWakeWord(): WakeErrorCode {
        synchronized(lock) {
            if (!libraryLoaded) return WakeErrorCode.LIBRARY_UNAVAILABLE
            return try {
                WakeErrorCode.fromNativeCode(nativeWakeShutdown())
            } catch (_: Throwable) {
                WakeErrorCode.INTERNAL_ERROR
            }
        }
    }

    fun resetWakeWord(): WakeErrorCode {
        if (!libraryLoaded) return WakeErrorCode.LIBRARY_UNAVAILABLE
        return try {
            WakeErrorCode.fromNativeCode(nativeWakeReset())
        } catch (_: Throwable) {
            WakeErrorCode.INTERNAL_ERROR
        }
    }

    fun configureWakeWord(
        enabled: Boolean,
        phraseOrdinal: Int,
        sensitivity: Float,
        cooldownMs: Int = 2000
    ): WakeErrorCode {
        if (phraseOrdinal != 0 || cooldownMs !in 0..15000 || !sensitivity.isFinite()) {
            return WakeErrorCode.INVALID_CONFIG
        }
        val clampedSensitivity = sensitivity.coerceIn(0.2f, 1.0f)
        if (!libraryLoaded) return WakeErrorCode.LIBRARY_UNAVAILABLE
        return try {
            WakeErrorCode.fromNativeCode(
                nativeWakeConfigure(enabled, phraseOrdinal, clampedSensitivity, cooldownMs)
            )
        } catch (_: Throwable) {
            WakeErrorCode.INTERNAL_ERROR
        }
    }

    fun setWakeWordPaused(paused: Boolean): WakeErrorCode {
        if (!libraryLoaded) return WakeErrorCode.LIBRARY_UNAVAILABLE
        return try {
            WakeErrorCode.fromNativeCode(nativeWakeSetPaused(paused))
        } catch (_: Throwable) {
            WakeErrorCode.INTERNAL_ERROR
        }
    }

    fun getWakeCalibrationStatus(): WakeCalibrationStatus {
        if (!libraryLoaded) return WakeCalibrationStatus.NOT_CALIBRATED
        return try {
            WakeCalibrationStatus.fromNativeOrdinal(nativeWakeGetCalibrationStatus())
        } catch (_: Throwable) {
            WakeCalibrationStatus.NOT_CALIBRATED
        }
    }

    fun getWakeDiagnostics(): String {
        if (!libraryLoaded) {
            return "engineReady=false;initialized=false;calibration=NOT_CALIBRATED;state=LIBRARY_UNAVAILABLE"
        }
        return try {
            nativeWakeGetDiagnostics()
        } catch (_: Throwable) {
            "engineReady=false;initialized=false;calibration=NOT_CALIBRATED"
        }
    }

    fun installLocalCalibratedTemplateBank(
        phraseOrdinals: IntArray,
        isNegativeFlags: BooleanArray,
        frameCounts: IntArray,
        flatFeatures: FloatArray,
        falseRejectRate: Float,
        falseAcceptRate: Float,
        minMargin: Float
    ): WakeErrorCode {
        if (phraseOrdinals.isEmpty() ||
            phraseOrdinals.size != isNegativeFlags.size ||
            phraseOrdinals.size != frameCounts.size ||
            flatFeatures.isEmpty()
        ) {
            return WakeErrorCode.INVALID_CONFIG
        }
        if (!libraryLoaded) return WakeErrorCode.LIBRARY_UNAVAILABLE
        return try {
            WakeErrorCode.fromNativeCode(
                nativeWakeInstallTemplateBank(
                    phraseOrdinals,
                    isNegativeFlags,
                    frameCounts,
                    flatFeatures,
                    falseRejectRate,
                    falseAcceptRate,
                    minMargin
                )
            )
        } catch (_: Throwable) {
            WakeErrorCode.INTERNAL_ERROR
        }
    }

    fun clearWakeTemplates(): WakeErrorCode {
        if (!libraryLoaded) return WakeErrorCode.LIBRARY_UNAVAILABLE
        return try {
            WakeErrorCode.fromNativeCode(nativeWakeClearTemplates())
        } catch (_: Throwable) {
            WakeErrorCode.INTERNAL_ERROR
        }
    }

    fun getWakeTemplateCounts(): Pair<Int, Int> {
        if (!libraryLoaded) return 0 to 0
        return try {
            val packed = nativeWakeGetTemplateCounts()
            val pos = (packed ushr 16) and 0xFFFF
            val neg = packed and 0xFFFF
            pos to neg
        } catch (_: Throwable) {
            0 to 0
        }
    }

    private fun consumeLastWakeTriggerInternal(): WakeWordTriggerEvent? {
        if (!libraryLoaded) return null
        return try {
            val packed = nativeWakeConsumeLastTrigger()
            if (packed == 0L) return null
            val phraseOrdinal = (packed and 0xFFL).toInt()
            val confQ8 = ((packed ushr 8) and 0xFFL).toInt()
            val sequence = packed ushr 16
            if (sequence <= 0L || phraseOrdinal != 0) return null
            WakeWordTriggerEvent(
                sequence = sequence,
                phraseOrdinal = phraseOrdinal,
                confidence = (confQ8 / 255.0f).coerceIn(0f, 1f)
            )
        } catch (_: Throwable) {
            null
        }
    }

    fun getVadState(): VadState {
        if (!libraryLoaded) return VadState.UNKNOWN
        return try {
            VadState.fromNativeOrdinal(nativeAudioGetVadState())
        } catch (_: Throwable) {
            VadState.UNKNOWN
        }
    }

    fun getAudioDiagnostics(): String {
        if (!libraryLoaded) {
            return "engineReady=false;initialized=false;state=LIBRARY_UNAVAILABLE"
        }
        return try {
            nativeAudioGetDiagnostics()
        } catch (t: Throwable) {
            "engineReady=false;initialized=false;error=${t.message ?: t::class.java.simpleName}"
        }
    }

    internal val audioApi: VoxNativeAudioApi = object : VoxNativeAudioApi {
        override fun isEngineInitialized(): Boolean = this@VoxNativeBridge.isInitialized()
        override fun isAudioInitialized(): Boolean = this@VoxNativeBridge.isAudioInitialized()
        override fun initializeAudio(
            sampleRateHz: Int,
            channels: Int,
            frameSamples: Int
        ): AudioErrorCode = this@VoxNativeBridge.initializeAudio(sampleRateHz, channels, frameSamples)

        override fun configureNoiseReduction(enabled: Boolean, strength: Float): AudioErrorCode =
            this@VoxNativeBridge.configureNoiseReduction(enabled, strength)

        override fun configureVad(
            sensitivity: Float,
            minSpeechFrames: Int,
            hangoverFrames: Int
        ): AudioErrorCode = this@VoxNativeBridge.configureVad(sensitivity, minSpeechFrames, hangoverFrames)

        override fun setCaptureState(state: CaptureState): AudioErrorCode =
            this@VoxNativeBridge.setCaptureState(state)

        override fun submitPcm16Frame(
            samples: ShortArray,
            sampleCount: Int,
            denoisedOut: ShortArray?
        ): AudioFrameOutcome = this@VoxNativeBridge.submitPcm16Frame(samples, sampleCount, denoisedOut)

        override fun recordDroppedFrame(): AudioErrorCode = this@VoxNativeBridge.recordDroppedFrame()
        override fun shutdownAudio(): AudioErrorCode = this@VoxNativeBridge.shutdownAudio()
    }

    internal val wakeWordApi: VoxNativeWakeWordApi = object : VoxNativeWakeWordApi {
        override fun initializeWakeWord(): WakeErrorCode = this@VoxNativeBridge.initializeWakeWord()
        override fun shutdownWakeWord(): WakeErrorCode = this@VoxNativeBridge.shutdownWakeWord()
        override fun resetWakeWord(): WakeErrorCode = this@VoxNativeBridge.resetWakeWord()
        override fun configureWakeWord(
            enabled: Boolean,
            phraseOrdinal: Int,
            sensitivity: Float,
            cooldownMs: Int
        ): WakeErrorCode = this@VoxNativeBridge.configureWakeWord(enabled, phraseOrdinal, sensitivity, cooldownMs)
        override fun setWakeWordPaused(paused: Boolean): WakeErrorCode =
            this@VoxNativeBridge.setWakeWordPaused(paused)
        override fun getWakeCalibrationStatus(): WakeCalibrationStatus =
            this@VoxNativeBridge.getWakeCalibrationStatus()
        override fun getWakeDiagnostics(): String = this@VoxNativeBridge.getWakeDiagnostics()
        override fun installLocalCalibratedTemplateBank(
            phraseOrdinals: IntArray,
            isNegativeFlags: BooleanArray,
            frameCounts: IntArray,
            flatFeatures: FloatArray,
            falseRejectRate: Float,
            falseAcceptRate: Float,
            minMargin: Float
        ): WakeErrorCode = this@VoxNativeBridge.installLocalCalibratedTemplateBank(
            phraseOrdinals,
            isNegativeFlags,
            frameCounts,
            flatFeatures,
            falseRejectRate,
            falseAcceptRate,
            minMargin
        )
        override fun clearWakeTemplates(): WakeErrorCode = this@VoxNativeBridge.clearWakeTemplates()
        override fun getWakeTemplateCounts(): Pair<Int, Int> = this@VoxNativeBridge.getWakeTemplateCounts()
    }

    // ==========================================
    // Phase 5F: OL-STT Safe Kotlin Wrappers
    // ==========================================

    internal fun decodeUtf8Transcript(bytes: ByteArray?): String? {
        if (bytes == null) return null
        return try {
            String(bytes, Charsets.UTF_8)
        } catch (_: Throwable) {
            null
        }
    }

    internal fun parseSttStatus(
        rawSummary: String?,
        libraryLoaded: Boolean,
        lastError: String?
    ): SttEngineStatus {
        if (!libraryLoaded) {
            return SttEngineStatus(
                libraryLoaded = false,
                initialized = false,
                structurallyValid = false,
                authenticModel = false,
                productionReady = false,
                lastErrorCode = SttErrorCode.LIBRARY_UNAVAILABLE,
                lastError = lastError ?: "Native library not loaded."
            )
        }
        val fields = HashMap<String, String>()
        rawSummary?.split(';')?.forEach { part ->
            val idx = part.indexOf('=')
            if (idx > 0 && idx < part.length - 1) {
                fields[part.substring(0, idx)] = part.substring(idx + 1)
            }
        }
        return SttEngineStatus(
            libraryLoaded = true,
            initialized = fields["initialized"] == "true",
            structurallyValid = fields["structurallyValid"] == "true",
            // Fail-closed Phase 5F guard: never trust a string flag as proof of authenticity or readiness.
            authenticModel = false,
            productionReady = false,
            inputDim = fields["inputDim"]?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
            vocabSize = fields["vocabSize"]?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
            blankId = fields["blankId"]?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
            maxFrames = fields["maxFrames"]?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
            maxSamples = fields["maxSamples"]?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
            scratchBytes = fields["scratchBytes"]?.toLongOrNull()?.coerceAtLeast(0L) ?: 0L,
            lastErrorCode = SttErrorCode.fromNativeCode(
                fields["lastErrorCode"]?.toIntOrNull() ?: SttErrorCode.NOT_INITIALIZED.code
            ),
            lastStage = SttStage.fromNativeOrdinal(fields["lastStage"]?.toIntOrNull() ?: 0),
            lastLoaderError = fields["lastLoaderError"]?.toIntOrNull() ?: 0,
            lastFrontendError = fields["lastFrontendError"]?.toIntOrNull() ?: 0,
            lastError = lastError?.ifBlank { null }
        )
    }

    fun initializeStt(modelFilePath: String, allowedRootDir: String): SttErrorCode {
        if (modelFilePath.isBlank() || allowedRootDir.isBlank()) {
            return SttErrorCode.INVALID_ARGUMENT
        }
        synchronized(lock) {
            if (!ensureLibraryLoaded()) {
                return SttErrorCode.LIBRARY_UNAVAILABLE
            }
            return try {
                SttErrorCode.fromNativeCode(nativeSttInitialize(modelFilePath, allowedRootDir))
            } catch (_: Throwable) {
                SttErrorCode.INVALID_MODEL_STATE
            }
        }
    }

    fun isSttInitialized(): Boolean {
        if (!libraryLoaded) return false
        return try {
            nativeSttIsInitialized()
        } catch (_: Throwable) {
            false
        }
    }

    fun getSttStatus(): SttEngineStatus {
        if (!libraryLoaded) {
            return parseSttStatus(
                rawSummary = null,
                libraryLoaded = false,
                lastError = loadError ?: "Native library not loaded."
            )
        }
        return try {
            parseSttStatus(
                rawSummary = nativeSttGetStatus(),
                libraryLoaded = true,
                lastError = nativeSttGetLastError()
            )
        } catch (t: Throwable) {
            SttEngineStatus(
                libraryLoaded = true,
                initialized = false,
                structurallyValid = false,
                authenticModel = false,
                productionReady = false,
                lastErrorCode = SttErrorCode.INVALID_MODEL_STATE,
                lastError = t.message ?: t::class.java.simpleName
            )
        }
    }

    fun getSttLastError(): String {
        if (!libraryLoaded) return loadError ?: "Native library not loaded."
        return try {
            nativeSttGetLastError()
        } catch (t: Throwable) {
            t.message ?: "Native STT error retrieval failed."
        }
    }

    fun recognizeSttPcm16(
        pcmSamples: ShortArray,
        sampleCount: Int = pcmSamples.size
    ): SttRecognitionOutcome {
        if (sampleCount == 0) {
            return SttRecognitionOutcome(
                error = SttErrorCode.EMPTY_INPUT,
                stage = SttStage.VALIDATION,
                errorMessage = "Empty PCM16 audio input."
            )
        }
        if (sampleCount < 0 || sampleCount > pcmSamples.size || sampleCount > STT_MAX_INPUT_SAMPLES) {
            return SttRecognitionOutcome(
                error = SttErrorCode.INVALID_ARGUMENT,
                stage = SttStage.VALIDATION,
                errorMessage = "Invalid PCM16 sample count: $sampleCount."
            )
        }
        if (!libraryLoaded) {
            return SttRecognitionOutcome(
                error = SttErrorCode.LIBRARY_UNAVAILABLE,
                stage = SttStage.VALIDATION,
                errorMessage = loadError ?: "Native library not loaded."
            )
        }
        val outMeta = IntArray(STT_OUT_META_LENGTH)
        return try {
            val utf8Bytes = nativeSttRecognizePcm16(pcmSamples, sampleCount, outMeta)
            val err = SttErrorCode.fromNativeCode(outMeta[0])
            val stage = SttStage.fromNativeOrdinal(outMeta[1])
            val loaderErr = outMeta[2]
            val frontendErr = outMeta[3]
            val featureFrames = outMeta[4].coerceAtLeast(0)
            val tokenCount = outMeta[5].coerceAtLeast(0)
            if (err != SttErrorCode.NONE) {
                SttRecognitionOutcome(
                    error = err,
                    stage = stage,
                    loaderError = loaderErr,
                    frontendError = frontendErr,
                    featureFrames = featureFrames,
                    tokenCount = tokenCount,
                    transcript = null,
                    errorMessage = getSttLastError().ifBlank { err.name }
                )
            } else {
                val decoded = decodeUtf8Transcript(utf8Bytes)
                if (decoded == null) {
                    SttRecognitionOutcome(
                        error = SttErrorCode.INVALID_MODEL_STATE,
                        stage = SttStage.CTC_DECODE,
                        loaderError = loaderErr,
                        frontendError = frontendErr,
                        featureFrames = featureFrames,
                        tokenCount = tokenCount,
                        transcript = null,
                        errorMessage = "Failed decoding UTF-8 transcript bytes."
                    )
                } else {
                    SttRecognitionOutcome(
                        error = SttErrorCode.NONE,
                        stage = stage,
                        loaderError = loaderErr,
                        frontendError = frontendErr,
                        featureFrames = featureFrames,
                        tokenCount = tokenCount,
                        transcript = decoded,
                        errorMessage = null
                    )
                }
            }
        } catch (t: Throwable) {
            SttRecognitionOutcome(
                error = SttErrorCode.INVALID_MODEL_STATE,
                stage = SttStage.VALIDATION,
                transcript = null,
                errorMessage = t.message ?: t::class.java.simpleName
            )
        }
    }

    fun cancelStt() {
        if (!libraryLoaded) return
        try {
            nativeSttCancel()
        } catch (_: Throwable) {
            // Best-effort cancellation.
        }
    }

    fun resetStt(): SttErrorCode {
        if (!libraryLoaded) return SttErrorCode.LIBRARY_UNAVAILABLE
        return try {
            SttErrorCode.fromNativeCode(nativeSttReset())
        } catch (_: Throwable) {
            SttErrorCode.INVALID_MODEL_STATE
        }
    }

    fun shutdownStt(): SttErrorCode {
        synchronized(lock) {
            if (!libraryLoaded) return SttErrorCode.LIBRARY_UNAVAILABLE
            return try {
                SttErrorCode.fromNativeCode(nativeSttShutdown())
            } catch (_: Throwable) {
                SttErrorCode.INVALID_MODEL_STATE
            }
        }
    }

    fun replaceSttModel(modelFilePath: String, allowedRootDir: String): SttErrorCode {
        if (modelFilePath.isBlank() || allowedRootDir.isBlank()) {
            return SttErrorCode.INVALID_ARGUMENT
        }
        synchronized(lock) {
            if (!ensureLibraryLoaded()) {
                return SttErrorCode.LIBRARY_UNAVAILABLE
            }
            return try {
                SttErrorCode.fromNativeCode(nativeSttReplaceModel(modelFilePath, allowedRootDir))
            } catch (_: Throwable) {
                SttErrorCode.INVALID_MODEL_STATE
            }
        }
    }

    internal val sttApi: VoxNativeSttApi = object : VoxNativeSttApi {
        override fun ensureLibraryLoaded(): Boolean = this@VoxNativeBridge.ensureLibraryLoaded()
        override fun isLibraryLoaded(): Boolean = this@VoxNativeBridge.isLibraryLoaded()
        override fun initializeStt(modelFilePath: String, allowedRootDir: String): SttErrorCode =
            this@VoxNativeBridge.initializeStt(modelFilePath, allowedRootDir)
        override fun isSttInitialized(): Boolean = this@VoxNativeBridge.isSttInitialized()
        override fun getSttStatus(): SttEngineStatus = this@VoxNativeBridge.getSttStatus()
        override fun getSttLastError(): String = this@VoxNativeBridge.getSttLastError()
        override fun recognizeSttPcm16(
            pcmSamples: ShortArray,
            sampleCount: Int
        ): SttRecognitionOutcome = this@VoxNativeBridge.recognizeSttPcm16(pcmSamples, sampleCount)
        override fun cancelStt() = this@VoxNativeBridge.cancelStt()
        override fun resetStt(): SttErrorCode = this@VoxNativeBridge.resetStt()
        override fun shutdownStt(): SttErrorCode = this@VoxNativeBridge.shutdownStt()
        override fun replaceSttModel(modelFilePath: String, allowedRootDir: String): SttErrorCode =
            this@VoxNativeBridge.replaceSttModel(modelFilePath, allowedRootDir)
    }

    // Native JNI declarations synchronized with app/src/main/cpp/jni/VoxNativeBridge.cpp
    private external fun nativeInitialize(
        appId: String,
        engineName: String,
        enableDebugLogging: Boolean
    ): Int

    private external fun nativeShutdown(): Int
    private external fun nativeIsInitialized(): Boolean
    private external fun nativeGetState(): String
    private external fun nativeGetLastError(): String
    private external fun nativeGetStatusSummary(): String
    private external fun nativeGetEngineVersion(): String

    private external fun nativeAudioInitialize(
        sampleRateHz: Int,
        channels: Int,
        frameSamples: Int
    ): Int

    private external fun nativeAudioShutdown(): Int
    private external fun nativeAudioIsInitialized(): Boolean
    private external fun nativeAudioReset(): Int
    private external fun nativeAudioConfigureNoiseReduction(enabled: Boolean, strength: Float): Int
    private external fun nativeAudioConfigureVad(
        sensitivity: Float,
        minSpeechFrames: Int,
        hangoverFrames: Int
    ): Int

    private external fun nativeAudioSetCaptureState(stateOrdinal: Int): Int
    private external fun nativeAudioRecordDroppedFrame(): Int
    private external fun nativeAudioSubmitPcm16(
        inputSamples: ShortArray,
        sampleCount: Int,
        denoisedOut: ShortArray?
    ): Int

    private external fun nativeAudioGetVadState(): Int
    private external fun nativeAudioGetDiagnostics(): String

    private external fun nativeWakeInitialize(): Int
    private external fun nativeWakeShutdown(): Int
    private external fun nativeWakeReset(): Int
    private external fun nativeWakeConfigure(
        enabled: Boolean,
        phraseOrdinal: Int,
        sensitivity: Float,
        cooldownMs: Int
    ): Int
    private external fun nativeWakeSetPaused(paused: Boolean): Int
    private external fun nativeWakeConsumeLastTrigger(): Long
    private external fun nativeWakeGetCalibrationStatus(): Int
    private external fun nativeWakeGetDiagnostics(): String
    private external fun nativeWakeClearTemplates(): Int
    private external fun nativeWakeGetTemplateCounts(): Int
    private external fun nativeWakeInstallTemplateBank(
        phraseOrdinals: IntArray,
        isNegativeFlags: BooleanArray,
        frameCounts: IntArray,
        flatFeatures: FloatArray,
        falseRejectRate: Float,
        falseAcceptRate: Float,
        minMargin: Float
    ): Int

    private external fun nativeSttInitialize(
        modelFilePath: String,
        allowedRootDir: String
    ): Int
    private external fun nativeSttIsInitialized(): Boolean
    private external fun nativeSttGetStatus(): String
    private external fun nativeSttGetLastError(): String
    private external fun nativeSttRecognizePcm16(
        pcmSamples: ShortArray,
        sampleCount: Int,
        outMeta: IntArray
    ): ByteArray?
    private external fun nativeSttCancel()
    private external fun nativeSttReset(): Int
    private external fun nativeSttShutdown(): Int
    private external fun nativeSttReplaceModel(
        modelFilePath: String,
        allowedRootDir: String
    ): Int
}
