package com.vox.assistant.ol

import android.app.Service
import com.vox.assistant.ol.VoxNativeBridge.SttEngineStatus
import com.vox.assistant.ol.VoxNativeBridge.SttErrorCode
import com.vox.assistant.ol.VoxNativeBridge.SttRecognitionOutcome
import com.vox.assistant.ol.VoxNativeBridge.SttStage
import com.vox.assistant.ol.VoxNativeBridge.VadState
import com.vox.assistant.ol.VoxNativeBridge.VoxNativeSttApi
import com.vox.assistant.ol.service.OlModelContainerValidator
import com.vox.assistant.ol.service.OlNativeSpeechRecognizer
import com.vox.assistant.ol.service.OlSpeechRecognitionResult
import com.vox.assistant.ol.service.SystemStatusHelper
import com.vox.assistant.ol.service.UnavailableOlSpeechRecognizer
import com.vox.assistant.ol.service.VoxCommandService
import com.vox.assistant.ol.service.VoxForegroundServiceCoordinator
import com.vox.assistant.ol.service.VoxForegroundServiceHost
import com.vox.assistant.ol.service.VoxOneShotSpeechSessionOrchestrator
import com.vox.assistant.ol.service.VoxUtteranceRingBuffer
import com.vox.assistant.ol.service.VoxUtteranceSessionCoordinator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Focused JVM unit tests for Phase 5F JNI/Kotlin OL-STT bridge contracts and
 * [OlNativeSpeechRecognizer] using a fake [VoxNativeSttApi].
 *
 * Does NOT compile/execute libvox_native.so and does NOT claim production
 * speech recognition accuracy or readiness.
 */
class OlNativeSpeechRecognizerTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeSttApi(
        var libraryLoadedFlag: Boolean = true,
        var ensureLoadResult: Boolean = true,
        var initializedFlag: Boolean = false,
        var initResult: SttErrorCode = SttErrorCode.NONE,
        var statusOverride: SttEngineStatus? = null,
        var lastErrorText: String = "",
        var onRecognize: (ShortArray, Int) -> SttRecognitionOutcome = { _, _ ->
            SttRecognitionOutcome(
                error = SttErrorCode.NONE,
                stage = SttStage.CTC_DECODE,
                featureFrames = 12,
                tokenCount = 2,
                transcript = "سلام"
            )
        }
    ) : VoxNativeSttApi {
        val initCalls = AtomicInteger(0)
        val recognizeCalls = AtomicInteger(0)
        val cancelCalls = AtomicInteger(0)
        val resetCalls = AtomicInteger(0)
        val shutdownCalls = AtomicInteger(0)
        var lastInitPath: String? = null
        var lastInitRoot: String? = null

        override fun ensureLibraryLoaded(): Boolean {
            if (ensureLoadResult) {
                libraryLoadedFlag = true
            }
            return ensureLoadResult
        }

        override fun isLibraryLoaded(): Boolean = libraryLoadedFlag

        override fun initializeStt(modelFilePath: String, allowedRootDir: String): SttErrorCode {
            initCalls.incrementAndGet()
            lastInitPath = modelFilePath
            lastInitRoot = allowedRootDir
            if (initResult == SttErrorCode.NONE) {
                initializedFlag = true
            }
            return initResult
        }

        override fun isSttInitialized(): Boolean = initializedFlag

        override fun getSttStatus(): SttEngineStatus {
            return statusOverride ?: SttEngineStatus(
                libraryLoaded = libraryLoadedFlag,
                initialized = initializedFlag,
                structurallyValid = initializedFlag,
                authenticModel = false,
                productionReady = false,
                lastErrorCode = if (initializedFlag) SttErrorCode.NONE else SttErrorCode.NOT_INITIALIZED,
                lastError = lastErrorText.ifBlank { null }
            )
        }

        override fun getSttLastError(): String = lastErrorText

        override fun recognizeSttPcm16(pcmSamples: ShortArray, sampleCount: Int): SttRecognitionOutcome {
            recognizeCalls.incrementAndGet()
            return onRecognize(pcmSamples, sampleCount)
        }

        override fun cancelStt() {
            cancelCalls.incrementAndGet()
        }

        override fun resetStt(): SttErrorCode {
            resetCalls.incrementAndGet()
            return if (initializedFlag) SttErrorCode.NONE else SttErrorCode.NOT_INITIALIZED
        }

        override fun shutdownStt(): SttErrorCode {
            shutdownCalls.incrementAndGet()
            initializedFlag = false
            return SttErrorCode.NONE
        }
    }

    private fun createDummyModelFile(filesDir: File, name: String = "active.ol"): File {
        val dir = File(filesDir, OlNativeSpeechRecognizer.APPROVED_MODEL_RELATIVE_DIR)
        assertTrue(dir.mkdirs() || dir.isDirectory)
        return File(dir, name).apply { writeBytes(ByteArray(128)) }
    }

    private fun readyStatus(): SttEngineStatus = SttEngineStatus(
        libraryLoaded = true,
        initialized = true,
        structurallyValid = true,
        authenticModel = true,
        productionReady = true,
        inputDim = 40,
        vocabSize = 64,
        blankId = 0,
        maxFrames = 600,
        maxSamples = VoxNativeBridge.STT_MAX_INPUT_SAMPLES,
        lastErrorCode = SttErrorCode.NONE
    )

    // Strictly scoped test-only validator for fake-adapter lifecycle tests.
    // Production OlNativeSpeechRecognizer defaults to OlModelContainerValidator::validateFile.
    private fun testOnlyValidContainer(): (File) -> OlModelContainerValidator.ValidationReport = {
        OlModelContainerValidator.ValidationReport(
            status = OlModelContainerValidator.ValidationStatus.VALID_AND_ATTESTED,
            weightsPresent = true,
            qualityAttestationPassed = true,
            detail = "Test-only fake adapter container validator."
        )
    }

    @Test
    fun bridge_error_and_stage_mappings_match_native_contracts() {
        assertEquals(SttErrorCode.LIBRARY_UNAVAILABLE, SttErrorCode.fromNativeCode(-1))
        assertEquals(SttErrorCode.NONE, SttErrorCode.fromNativeCode(0))
        assertEquals(SttErrorCode.NOT_INITIALIZED, SttErrorCode.fromNativeCode(1))
        assertEquals(SttErrorCode.ALREADY_INITIALIZED, SttErrorCode.fromNativeCode(2))
        assertEquals(SttErrorCode.NON_FINITE_VALUE, SttErrorCode.fromNativeCode(13))
        assertEquals(SttErrorCode.ALLOCATION_LIMIT_EXCEEDED, SttErrorCode.fromNativeCode(14))
        assertEquals(SttErrorCode.OUT_OF_MEMORY, SttErrorCode.fromNativeCode(15))
        assertEquals(SttErrorCode.BUFFER_TOO_SMALL, SttErrorCode.fromNativeCode(16))
        assertEquals(SttErrorCode.EMPTY_INPUT, SttErrorCode.fromNativeCode(17))
        assertEquals(SttErrorCode.CANCELLED, SttErrorCode.fromNativeCode(18))
        assertEquals(SttErrorCode.NUMERICAL_ERROR, SttErrorCode.fromNativeCode(19))
        assertEquals(SttErrorCode.INVALID_WEIGHTS_DATA, SttErrorCode.fromNativeCode(20))
        assertEquals(SttErrorCode.INVALID_MODEL_STATE, SttErrorCode.fromNativeCode(999))

        assertEquals(SttStage.NONE, SttStage.fromNativeOrdinal(0))
        assertEquals(SttStage.VALIDATION, SttStage.fromNativeOrdinal(1))
        assertEquals(SttStage.INITIALIZATION, SttStage.fromNativeOrdinal(2))
        assertEquals(SttStage.FRONTEND, SttStage.fromNativeOrdinal(3))
        assertEquals(SttStage.GRU_INFERENCE, SttStage.fromNativeOrdinal(4))
        assertEquals(SttStage.CTC_DECODE, SttStage.fromNativeOrdinal(5))
        assertEquals(SttStage.CANCELLED, SttStage.fromNativeOrdinal(6))
        assertEquals(SttStage.VALIDATION, SttStage.fromNativeOrdinal(99))
    }

    @Test
    fun bridge_parse_status_fails_closed_on_authentic_and_production_flags() {
        val status = VoxNativeBridge.parseSttStatus(
            rawSummary = "initialized=true;structurallyValid=true;authentic=true;productionReady=true;" +
                "inputDim=40;vocabSize=32;blankId=0;maxFrames=600;maxSamples=96000;" +
                "scratchBytes=1024;lastErrorCode=0;lastStage=5;lastLoaderError=0;lastFrontendError=0",
            libraryLoaded = true,
            lastError = ""
        )
        assertTrue(status.initialized)
        assertTrue(status.structurallyValid)
        assertFalse("Phase 5F must never accept authentic=true from status summary", status.authenticModel)
        assertFalse("Phase 5F must never accept productionReady=true from status summary", status.productionReady)
        assertEquals(40, status.inputDim)
        assertEquals(32, status.vocabSize)
        assertEquals(SttStage.CTC_DECODE, status.lastStage)
        assertNull(status.lastError)
    }

    @Test
    fun bridge_handles_missing_native_so_and_invalid_inputs_safely() {
        assertFalse(VoxNativeBridge.ensureLibraryLoaded())
        assertEquals(SttErrorCode.INVALID_ARGUMENT, VoxNativeBridge.initializeStt("", "/tmp"))
        assertEquals(SttErrorCode.INVALID_ARGUMENT, VoxNativeBridge.initializeStt("/tmp/a.ol", "   "))
        assertEquals(SttErrorCode.LIBRARY_UNAVAILABLE, VoxNativeBridge.initializeStt("/tmp/a.ol", "/tmp"))
        assertFalse(VoxNativeBridge.isSttInitialized())
        assertEquals(SttErrorCode.LIBRARY_UNAVAILABLE, VoxNativeBridge.resetStt())
        assertEquals(SttErrorCode.LIBRARY_UNAVAILABLE, VoxNativeBridge.shutdownStt())

        val emptyOutcome = VoxNativeBridge.recognizeSttPcm16(ShortArray(0), 0)
        assertEquals(SttErrorCode.EMPTY_INPUT, emptyOutcome.error)
        val oversizedOutcome = VoxNativeBridge.recognizeSttPcm16(
            ShortArray(16),
            VoxNativeBridge.STT_MAX_INPUT_SAMPLES + 1
        )
        assertEquals(SttErrorCode.INVALID_ARGUMENT, oversizedOutcome.error)
        val libUnavailable = VoxNativeBridge.recognizeSttPcm16(ShortArray(320), 320)
        assertEquals(SttErrorCode.LIBRARY_UNAVAILABLE, libUnavailable.error)
        assertNull(libUnavailable.transcript)
    }

    @Test
    fun utf8_urdu_and_supplementary_codepoint_decoding_preserves_exact_text() {
        val samples = listOf("سلام", "می\u200Cکی", "سلام Vox", "آواز 🎙")
        for (expected in samples) {
            val bytes = expected.toByteArray(Charsets.UTF_8)
            val decoded = VoxNativeBridge.decodeUtf8Transcript(bytes)
            assertEquals(expected, decoded)
        }
        assertNull(VoxNativeBridge.decodeUtf8Transcript(null))
    }

    @Test
    fun model_missing_invalid_path_library_unavailable_and_init_failure_fail_closed() {
        val filesDir = tempFolder.newFolder("files_a")

        // Missing model file.
        val missingApi = FakeSttApi()
        val missingRecognizer = OlNativeSpeechRecognizer(filesDir, missingApi)
        assertFalse(missingRecognizer.isAvailable())
        assertEquals(OlNativeSpeechRecognizer.AvailabilityState.MODEL_MISSING, missingRecognizer.getAvailabilityState())
        assertEquals(0, missingApi.initCalls.get())
        assertTrue(missingRecognizer.recognize(ShortArray(320), 16000, "ur-PK") is OlSpeechRecognitionResult.Unavailable)

        // Path traversal / invalid names.
        for (badName in listOf("../escape.ol", "sub/active.ol", "model.bin", "")) {
            val badRecognizer = OlNativeSpeechRecognizer(filesDir, missingApi, modelFileName = badName)
            assertFalse(badRecognizer.isAvailable())
            assertEquals(OlNativeSpeechRecognizer.AvailabilityState.INVALID_MODEL_PATH, badRecognizer.getAvailabilityState())
        }

        // Library unavailable with present model file.
        createDummyModelFile(filesDir)
        val noLibApi = FakeSttApi(libraryLoadedFlag = false, ensureLoadResult = false)
        val noLibRecognizer = OlNativeSpeechRecognizer(filesDir, noLibApi)
        assertFalse(noLibRecognizer.isAvailable())
        assertEquals(OlNativeSpeechRecognizer.AvailabilityState.LIBRARY_UNAVAILABLE, noLibRecognizer.getAvailabilityState())
        assertEquals(0, noLibApi.initCalls.get())

        // Model init failure.
        val failApi = FakeSttApi(
            initResult = SttErrorCode.INVALID_WEIGHTS_DATA,
            lastErrorText = "Invalid FP32 tensor layout"
        )
        val failRecognizer = OlNativeSpeechRecognizer(filesDir, failApi)
        assertFalse(failRecognizer.isAvailable())
        assertEquals(OlNativeSpeechRecognizer.AvailabilityState.MODEL_INIT_FAILED, failRecognizer.getAvailabilityState())
        val failRes = failRecognizer.recognize(ShortArray(320), 16000, "ur-PK")
        assertTrue(failRes is OlSpeechRecognitionResult.Unavailable)
        assertTrue((failRes as OlSpeechRecognitionResult.Unavailable).reason.contains("Invalid FP32 tensor layout"))
        assertEquals(0, failApi.recognizeCalls.get())
    }

    @Test
    fun invalid_container_is_never_available_or_invoked() {
        val filesDir = tempFolder.newFolder("files_invalid_container")
        createDummyModelFile(filesDir)
        val fakeApi = FakeSttApi(
            initializedFlag = false,
            statusOverride = SttEngineStatus(
                libraryLoaded = true,
                initialized = true,
                structurallyValid = true,
                authenticModel = false,
                productionReady = false,
                lastErrorCode = SttErrorCode.NONE
            )
        )
        val recognizer = OlNativeSpeechRecognizer(filesDir, fakeApi)
        assertFalse(recognizer.isAvailable())
        assertEquals(
            OlNativeSpeechRecognizer.AvailabilityState.MODEL_CONTAINER_INVALID,
            recognizer.getAvailabilityState()
        )
        val res = recognizer.recognize(ShortArray(320) { 100 }, 16000, "ur-PK")
        assertTrue(res is OlSpeechRecognitionResult.Unavailable)
        assertEquals(0, fakeApi.recognizeCalls.get())
        assertTrue("Invalid container must shut down native STT pipeline", fakeApi.shutdownCalls.get() >= 1)
    }

    @Test
    fun fake_ready_adapter_transfers_urdu_utf8_maps_errors_and_rejects_bad_pcm() {
        val filesDir = tempFolder.newFolder("files_ready")
        createDummyModelFile(filesDir)
        val fakeApi = FakeSttApi(
            statusOverride = readyStatus(),
            onRecognize = { _, _ ->
                SttRecognitionOutcome(
                    error = SttErrorCode.NONE,
                    stage = SttStage.CTC_DECODE,
                    featureFrames = 20,
                    tokenCount = 3,
                    transcript = "می\u200Cکی سلام Vox"
                )
            }
        )
        val recognizer = OlNativeSpeechRecognizer(
            filesDir,
            fakeApi,
            containerValidator = testOnlyValidContainer()
        )
        assertTrue(recognizer.isAvailable())
        assertEquals(1, fakeApi.initCalls.get())

        val ok = recognizer.recognize(ShortArray(320) { 500 }, 16000, "ur-PK")
        assertEquals(OlSpeechRecognitionResult.Recognized("می\u200Cکی سلام Vox"), ok)

        // Invalid PCM inputs.
        assertTrue(recognizer.recognize(ShortArray(0), 16000, "ur-PK") is OlSpeechRecognitionResult.Failed)
        assertTrue(recognizer.recognize(ShortArray(320), 8000, "ur-PK") is OlSpeechRecognitionResult.Failed)
        assertTrue(
            recognizer.recognize(ShortArray(VoxNativeBridge.STT_MAX_INPUT_SAMPLES + 1), 16000, "ur-PK")
                is OlSpeechRecognitionResult.Failed
        )

        // Error mapping cases.
        val mappedCases = listOf(
            SttErrorCode.NUMERICAL_ERROR to SttStage.GRU_INFERENCE,
            SttErrorCode.NON_FINITE_VALUE to SttStage.FRONTEND,
            SttErrorCode.BUFFER_TOO_SMALL to SttStage.CTC_DECODE,
            SttErrorCode.ALLOCATION_LIMIT_EXCEEDED to SttStage.VALIDATION,
            SttErrorCode.CANCELLED to SttStage.CANCELLED
        )
        for ((code, stage) in mappedCases) {
            fakeApi.onRecognize = { _, _ ->
                SttRecognitionOutcome(error = code, stage = stage, errorMessage = "err_${code.name}")
            }
            val res = recognizer.recognize(ShortArray(320) { 10 }, 16000, "ur-PK")
            assertTrue("Expected Failed for $code", res is OlSpeechRecognitionResult.Failed)
        }

        // Unavailable mapping case.
        fakeApi.onRecognize = { _, _ ->
            SttRecognitionOutcome(error = SttErrorCode.NOT_INITIALIZED, errorMessage = "not init")
        }
        assertTrue(recognizer.recognize(ShortArray(320) { 10 }, 16000, "ur-PK") is OlSpeechRecognitionResult.Unavailable)
    }

    @Test
    fun cancel_prevents_stale_transcript_and_shutdown_reinitialize_lifecycle_works() {
        val filesDir = tempFolder.newFolder("files_lifecycle")
        createDummyModelFile(filesDir)
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val fakeApi = FakeSttApi(
            statusOverride = readyStatus(),
            onRecognize = { _, _ ->
                entered.countDown()
                release.await(2, TimeUnit.SECONDS)
                SttRecognitionOutcome(
                    error = SttErrorCode.NONE,
                    stage = SttStage.CTC_DECODE,
                    transcript = "stale transcript"
                )
            }
        )
        val recognizer = OlNativeSpeechRecognizer(
            filesDir,
            fakeApi,
            containerValidator = testOnlyValidContainer()
        )
        assertTrue(recognizer.isAvailable())

        val executor = Executors.newSingleThreadExecutor()
        try {
            val resultHolder = arrayOfNulls<OlSpeechRecognitionResult>(1)
            val future = executor.submit {
                resultHolder[0] = recognizer.recognize(ShortArray(320) { 12 }, 16000, "ur-PK")
            }
            assertTrue(entered.await(2, TimeUnit.SECONDS))
            recognizer.cancel()
            release.countDown()
            future.get(2, TimeUnit.SECONDS)

            assertEquals(1, fakeApi.cancelCalls.get())
            assertTrue(resultHolder[0] is OlSpeechRecognitionResult.Failed)

            // Reset clears cancel flag so subsequent inference succeeds.
            fakeApi.onRecognize = { _, _ ->
                SttRecognitionOutcome(error = SttErrorCode.NONE, stage = SttStage.CTC_DECODE, transcript = "سلام")
            }
            recognizer.reset()
            assertEquals(1, fakeApi.resetCalls.get())
            assertEquals(
                OlSpeechRecognitionResult.Recognized("سلام"),
                recognizer.recognize(ShortArray(320) { 12 }, 16000, "ur-PK")
            )

            // Shutdown blocks calls until explicit initialize().
            recognizer.shutdown()
            assertEquals(1, fakeApi.shutdownCalls.get())
            assertFalse(recognizer.isAvailable())
            assertEquals(OlNativeSpeechRecognizer.AvailabilityState.SHUT_DOWN, recognizer.getAvailabilityState())
            assertTrue(recognizer.recognize(ShortArray(320) { 12 }, 16000, "ur-PK") is OlSpeechRecognitionResult.Unavailable)

            assertEquals(OlNativeSpeechRecognizer.AvailabilityState.READY, recognizer.initialize())
            assertTrue(recognizer.isAvailable())
        } finally {
            executor.shutdownNow()
        }
    }

    @Test
    fun one_shot_session_stays_unavailable_without_production_model_and_never_opens_mic() {
        val filesDir = tempFolder.newFolder("files_session")
        val fakeApi = FakeSttApi()
        val recognizer = OlNativeSpeechRecognizer(filesDir, fakeApi)
        val buffer = VoxUtteranceRingBuffer(capacitySamples = 16000 * 6)
        val sessionCoordinator = VoxUtteranceSessionCoordinator(buffer)
        val capturing = AtomicBoolean(false)
        val startCaptureCalls = AtomicInteger(0)
        val stopForegroundCalls = AtomicInteger(0)
        var statusBanner: String? = null

        lateinit var coordinator: VoxForegroundServiceCoordinator
        val orchestrator = VoxOneShotSpeechSessionOrchestrator(
            sessionCoordinator = sessionCoordinator,
            speechRecognizer = recognizer,
            recognitionExecutor = Executor { it.run() },
            timeoutScheduler = { _, _ -> {} },
            localeTagProvider = { "ur-PK" },
            isCaptureActive = { capturing.get() },
            startCapture = {
                startCaptureCalls.incrementAndGet()
                capturing.set(true)
                true
            },
            onTranscriptReady = { _, _, _ -> },
            onSessionFinished = { token, error ->
                coordinator.onSingleCommandRecognitionFinished(token, error)
            },
            testSdkInt = 33
        )
        coordinator = VoxForegroundServiceCoordinator(
            object : VoxForegroundServiceHost {
                override fun promoteToForeground(): Boolean = true
                override fun isAlwaysListeningEnabled(): Boolean = false
                override fun setAlwaysListeningEnabled(enabled: Boolean) {}
                override fun hasMicPermission(): Boolean = true
                override fun isSpeechRecognizerAvailable(): Boolean = recognizer.isAvailable()
                override fun isAudioCapturing(): Boolean = capturing.get()
                override fun startAudioLevelMonitoring(): Boolean {
                    startCaptureCalls.incrementAndGet()
                    return true
                }
                override fun stopAudioCapture() {
                    capturing.set(false)
                }
                override fun cancelUtteranceSessions() {
                    orchestrator.cancelActiveSession(reason = null, notifyLifecycle = false)
                    sessionCoordinator.cancelAll()
                }
                override fun beginOneShotSpeechSession(attemptToken: Long): Boolean =
                    orchestrator.beginSession(attemptToken)
                override fun setServiceRunning(running: Boolean) {}
                override fun setCommandListening(listening: Boolean) {}
                override fun setStatusBanner(message: String?) {
                    statusBanner = message
                }
                override fun stopForegroundNotification() {
                    stopForegroundCalls.incrementAndGet()
                }
                override fun stopServiceSelf(startId: Int) {}
                override fun logWarning(message: String, error: Throwable?) {}
                override fun isWakeWordPaused(): Boolean = false
                override fun setWakeWordPausedState(paused: Boolean) {}
                override fun isWakeWordCalibrated(): Boolean = false
            }
        )

        val result = coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 1)
        assertEquals(Service.START_NOT_STICKY, result)
        assertFalse(recognizer.isAvailable())
        assertEquals(0, startCaptureCalls.get())
        assertFalse(capturing.get())
        assertEquals(1, stopForegroundCalls.get())
        assertEquals(VoxOneShotSpeechSessionOrchestrator.UNAVAILABLE_MESSAGE, statusBanner)
    }

    @Test
    fun one_shot_session_forwards_reset_on_begin_and_cancel_on_abort() {
        val filesDir = tempFolder.newFolder("files_session_cancel")
        createDummyModelFile(filesDir)
        val fakeApi = FakeSttApi(statusOverride = readyStatus())
        val recognizer = OlNativeSpeechRecognizer(
            filesDir,
            fakeApi,
            containerValidator = testOnlyValidContainer()
        )
        val buffer = VoxUtteranceRingBuffer(capacitySamples = 16000 * 6)
        val sessionCoordinator = VoxUtteranceSessionCoordinator(buffer)
        val capturing = AtomicBoolean(false)

        lateinit var coordinator: VoxForegroundServiceCoordinator
        val orchestrator = VoxOneShotSpeechSessionOrchestrator(
            sessionCoordinator = sessionCoordinator,
            speechRecognizer = recognizer,
            recognitionExecutor = Executor { it.run() },
            timeoutScheduler = { _, _ -> {} },
            localeTagProvider = { "ur-PK" },
            isCaptureActive = { capturing.get() },
            startCapture = {
                capturing.set(true)
                true
            },
            onTranscriptReady = { _, _, _ -> },
            onSessionFinished = { token, error ->
                coordinator.onSingleCommandRecognitionFinished(token, error)
            },
            testSdkInt = 33
        )
        coordinator = VoxForegroundServiceCoordinator(
            object : VoxForegroundServiceHost {
                override fun promoteToForeground(): Boolean = true
                override fun isAlwaysListeningEnabled(): Boolean = false
                override fun setAlwaysListeningEnabled(enabled: Boolean) {}
                override fun hasMicPermission(): Boolean = true
                override fun isSpeechRecognizerAvailable(): Boolean = recognizer.isAvailable()
                override fun isAudioCapturing(): Boolean = capturing.get()
                override fun startAudioLevelMonitoring(): Boolean = true
                override fun stopAudioCapture() { capturing.set(false) }
                override fun cancelUtteranceSessions() {
                    orchestrator.cancelActiveSession(reason = null, notifyLifecycle = false)
                    sessionCoordinator.cancelAll()
                }
                override fun beginOneShotSpeechSession(attemptToken: Long): Boolean =
                    orchestrator.beginSession(attemptToken)
                override fun setServiceRunning(running: Boolean) {}
                override fun setCommandListening(listening: Boolean) {}
                override fun setStatusBanner(message: String?) {}
                override fun stopForegroundNotification() {}
                override fun stopServiceSelf(startId: Int) {}
                override fun logWarning(message: String, error: Throwable?) {}
                override fun isWakeWordPaused(): Boolean = false
                override fun setWakeWordPausedState(paused: Boolean) {}
                override fun isWakeWordCalibrated(): Boolean = false
            }
        )

        coordinator.onStartCommand(VoxCommandService.ACTION_LISTEN_ONCE, startId = 1)
        assertEquals(1, fakeApi.resetCalls.get())
        orchestrator.onPcm16Frame(ShortArray(320) { 100 }, 320, isSpeechActive = true)
        coordinator.onStartCommand(VoxCommandService.ACTION_STOP, startId = 2)
        assertTrue(fakeApi.cancelCalls.get() >= 1)
        assertFalse(capturing.get())
    }

    @Test
    fun system_status_helper_reflects_verified_and_unavailable_stt_recognizer() {
        val ctxRoot = tempFolder.newFolder("status_ctx")
        val context = TestJvmContext(ctxRoot, micPermissionGranted = true)

        val unreadyCaps = SystemStatusHelper.inspect(context, UnavailableOlSpeechRecognizer())
        assertFalse(unreadyCaps.isOnDeviceSpeechAvailable)
        assertFalse(unreadyCaps.isAnySpeechAvailable)
        assertEquals("Speech Unavailable", unreadyCaps.speechEngineLabel)

        createDummyModelFile(context.filesDir)
        val fakeApi = FakeSttApi(statusOverride = readyStatus())
        val recognizer = OlNativeSpeechRecognizer(
            appFilesDir = context.filesDir,
            sttApi = fakeApi,
            containerValidator = testOnlyValidContainer()
        )
        val readyCaps = SystemStatusHelper.inspect(context, speechRecognizer = recognizer)
        assertTrue(readyCaps.isOnDeviceSpeechAvailable)
        assertTrue(readyCaps.isAnySpeechAvailable)
        assertEquals("Built-in Whisper", readyCaps.speechEngineLabel)
        assertTrue(readyCaps.sttReadinessDetail.contains("Whisper Base Multilingual"))
    }
}
