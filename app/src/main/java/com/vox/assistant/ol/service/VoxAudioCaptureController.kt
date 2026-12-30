package com.vox.assistant.ol.service

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioRouting
import android.media.MediaRecorder
import android.os.Handler
import android.os.Looper
import android.os.Process
import com.vox.assistant.ol.VoxNativeBridge
import com.vox.assistant.ol.VoxNativeBridge.AudioErrorCode
import com.vox.assistant.ol.VoxNativeBridge.CaptureState
import com.vox.assistant.ol.VoxNativeBridge.VadState
import java.util.Arrays
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.sqrt

data class VoxAudioTelemetry(
    val captureState: CaptureState = CaptureState.IDLE,
    val vadState: VadState = VadState.SILENCE,
    val normalizedLevel: Float = 0f,
    val routeChanges: Int = 0,
    val framesSubmitted: Long = 0,
    val droppedFrames: Long = 0,
    val errorMessage: String? = null
)

internal interface VoxAudioRecorderHandle {
    val isInitialized: Boolean
    val isRecording: Boolean
    fun startRecording()
    fun read(buffer: ShortArray, offsetInShorts: Int, sizeInShorts: Int): Int
    fun stop()
    fun release()
    fun addOnRoutingChangedListener(listener: AudioRouting.OnRoutingChangedListener, handler: Handler)
    fun removeOnRoutingChangedListener(listener: AudioRouting.OnRoutingChangedListener)
}

private class AndroidAudioRecorderHandle(
    private val delegate: AudioRecord
) : VoxAudioRecorderHandle {
    override val isInitialized: Boolean
        get() = delegate.state == AudioRecord.STATE_INITIALIZED
    override val isRecording: Boolean
        get() = delegate.recordingState == AudioRecord.RECORDSTATE_RECORDING

    override fun startRecording() = delegate.startRecording()
    override fun read(buffer: ShortArray, offsetInShorts: Int, sizeInShorts: Int): Int =
        delegate.read(buffer, offsetInShorts, sizeInShorts)
    override fun stop() = delegate.stop()
    override fun release() = delegate.release()
    override fun addOnRoutingChangedListener(
        listener: AudioRouting.OnRoutingChangedListener,
        handler: Handler
    ) = delegate.addOnRoutingChangedListener(listener, handler)
    override fun removeOnRoutingChangedListener(listener: AudioRouting.OnRoutingChangedListener) =
        delegate.removeOnRoutingChangedListener(listener)
}

/**
 * Controlled single-instance Android AudioRecord capture pipeline feeding
 * 16 kHz mono PCM16 frames (20 ms / 320 samples) into the native C++17
 * noise reduction and VAD pipeline via [VoxNativeBridge], and forwarding
 * the resulting denoised PCM16 output downstream.
 *
 * Strictly respects RECORD_AUDIO permission and Android microphone privacy
 * indicators. Releases hardware AudioRecord resources on pause, stop,
 * permission revocation, and fatal stream failures.
 */
class VoxAudioCaptureController internal constructor(
    context: Context,
    private val onTelemetry: (VoxAudioTelemetry) -> Unit,
    @Volatile private var onPcm16Frame: ((ShortArray, Int, Boolean) -> Unit)?,
    private val nativeAudio: VoxNativeBridge.VoxNativeAudioApi,
    private val recorderFactory: (sampleRateHz: Int, channelConfig: Int, audioFormat: Int, bufferBytes: Int) -> VoxAudioRecorderHandle? =
        ::defaultAndroidRecorderFactory,
    private val minBufferSizeProvider: (sampleRateHz: Int, channelConfig: Int, audioFormat: Int) -> Int =
        { sampleRateHz, channelConfig, audioFormat ->
            AudioRecord.getMinBufferSize(sampleRateHz, channelConfig, audioFormat)
        }
) {
    constructor(
        context: Context,
        onTelemetry: (VoxAudioTelemetry) -> Unit = {},
        onPcm16Frame: ((ShortArray, Int, Boolean) -> Unit)? = null
    ) : this(
        context = context,
        onTelemetry = onTelemetry,
        onPcm16Frame = onPcm16Frame,
        nativeAudio = VoxNativeBridge.audioApi
    )

    private val appContext = context.applicationContext
    private val mainHandler: Handler? = try {
        Handler(Looper.getMainLooper())
    } catch (_: Throwable) {
        null
    }

    private val lock = Any()
    private val running = AtomicBoolean(false)
    private val paused = AtomicBoolean(false)
    private val routeChangeCount = AtomicInteger(0)
    private val framesSubmittedCount = AtomicLong(0L)
    private val droppedFramesCount = AtomicLong(0L)

    // Pre-allocated once per capture controller so zero allocations happen on the 20 ms hot path.
    private val rawFrameBuffer = ShortArray(FRAME_SAMPLES)
    private val denoisedFrameBuffer = ShortArray(FRAME_SAMPLES * 2)

    private var workerThread: Thread? = null
    private var activeRecorder: VoxAudioRecorderHandle? = null
    private var routingListener: AudioRouting.OnRoutingChangedListener? = null
    private var currentState: CaptureState = CaptureState.IDLE
    private var lastNoiseReductionEnabled: Boolean = true
    private var lastNoiseReductionStrength: Float = 0.65f
    private var lastVadSensitivity: Float = 0.65f
    private var fatalNotifiedForSession: Boolean = false
    @Volatile private var onWakeOutcome: ((VoxNativeBridge.AudioFrameOutcome) -> Unit)? = null
    @Volatile private var onFatalCaptureError: ((String, Boolean) -> Unit)? = null

    fun getCaptureState(): CaptureState = synchronized(lock) { currentState }

    fun isCapturing(): Boolean = running.get() && !paused.get()

    fun isPaused(): Boolean = paused.get() && !running.get()

    fun setPcm16Listener(listener: ((ShortArray, Int, Boolean) -> Unit)?) {
        onPcm16Frame = listener
    }

    fun setWakeOutcomeListener(listener: ((VoxNativeBridge.AudioFrameOutcome) -> Unit)?) {
        onWakeOutcome = listener
    }

    fun setFatalCaptureErrorListener(listener: ((reason: String, permissionRevoked: Boolean) -> Unit)?) {
        onFatalCaptureError = listener
    }

    fun start(
        noiseReductionEnabled: Boolean = true,
        noiseReductionStrength: Float = 0.65f,
        vadSensitivity: Float = 0.65f
    ): Boolean {
        if (!hasMicPermission()) {
            emit(
                VoxAudioTelemetry(
                    captureState = CaptureState.STOPPED,
                    droppedFrames = droppedFramesCount.get(),
                    errorMessage = "Microphone permission required."
                )
            )
            return false
        }

        synchronized(lock) {
            return startLocked(
                noiseReductionEnabled = noiseReductionEnabled,
                noiseReductionStrength = noiseReductionStrength,
                vadSensitivity = vadSensitivity
            )
        }
    }

    private fun startLocked(
        noiseReductionEnabled: Boolean,
        noiseReductionStrength: Float,
        vadSensitivity: Float
    ): Boolean {
        if (running.get() || activeRecorder != null) {
            // Prevent duplicate simultaneous microphone capture instances.
            return false
        }

        if (!hasMicPermission()) {
            emit(
                VoxAudioTelemetry(
                    captureState = CaptureState.STOPPED,
                    droppedFrames = droppedFramesCount.get(),
                    errorMessage = "Microphone permission required."
                )
            )
            return false
        }

        if (!nativeAudio.isEngineInitialized()) {
            emit(
                VoxAudioTelemetry(
                    captureState = CaptureState.STOPPED,
                    droppedFrames = droppedFramesCount.get(),
                    errorMessage = "Native VoxEngine must be initialized before audio capture."
                )
            )
            return false
        }

        if (!nativeAudio.isAudioInitialized()) {
            val initErr = nativeAudio.initializeAudio(
                sampleRateHz = SAMPLE_RATE_HZ,
                channels = CHANNELS,
                frameSamples = FRAME_SAMPLES
            )
            if (initErr != AudioErrorCode.NONE && initErr != AudioErrorCode.ALREADY_INITIALIZED) {
                emit(
                    VoxAudioTelemetry(
                        captureState = CaptureState.STOPPED,
                        droppedFrames = droppedFramesCount.get(),
                        errorMessage = "Audio processor initialization failed (${initErr.name})."
                    )
                )
                return false
            }
        }

        val nrErr = nativeAudio.configureNoiseReduction(noiseReductionEnabled, noiseReductionStrength)
        val vadErr = nativeAudio.configureVad(sensitivity = vadSensitivity)
        if (nrErr == AudioErrorCode.NOT_INITIALIZED || vadErr == AudioErrorCode.NOT_INITIALIZED) {
            emit(
                VoxAudioTelemetry(
                    captureState = CaptureState.STOPPED,
                    droppedFrames = droppedFramesCount.get(),
                    errorMessage = "Native audio processor is not initialized."
                )
            )
            return false
        }

        val minBufBytes = minBufferSizeProvider(
            SAMPLE_RATE_HZ,
            CHANNEL_CONFIG,
            AUDIO_FORMAT
        )
        if (minBufBytes == AudioRecord.ERROR_BAD_VALUE || minBufBytes == AudioRecord.ERROR) {
            emit(
                VoxAudioTelemetry(
                    captureState = CaptureState.STOPPED,
                    droppedFrames = droppedFramesCount.get(),
                    errorMessage = "AudioRecord configuration unsupported on this device."
                )
            )
            return false
        }
        val bufferBytes = maxOf(minBufBytes * 2, FRAME_SAMPLES * 2 * 4)

        val recorder = try {
            recorderFactory(
                SAMPLE_RATE_HZ,
                CHANNEL_CONFIG,
                AUDIO_FORMAT,
                bufferBytes
            )
        } catch (_: SecurityException) {
            emit(
                VoxAudioTelemetry(
                    captureState = CaptureState.STOPPED,
                    droppedFrames = droppedFramesCount.get(),
                    errorMessage = "Microphone access denied."
                )
            )
            return false
        } catch (_: Exception) {
            emit(
                VoxAudioTelemetry(
                    captureState = CaptureState.STOPPED,
                    droppedFrames = droppedFramesCount.get(),
                    errorMessage = "Failed to initialize microphone capture."
                )
            )
            return false
        }

        if (recorder == null || !recorder.isInitialized) {
            try {
                recorder?.release()
            } catch (_: Exception) {
            }
            emit(
                VoxAudioTelemetry(
                    captureState = CaptureState.STOPPED,
                    droppedFrames = droppedFramesCount.get(),
                    errorMessage = "Mic stream unavailable on this device. Use Speak Command."
                )
            )
            return false
        }

        val listener = AudioRouting.OnRoutingChangedListener {
            val changes = routeChangeCount.incrementAndGet()
            emit(
                VoxAudioTelemetry(
                    captureState = currentState,
                    routeChanges = changes,
                    framesSubmitted = framesSubmittedCount.get(),
                    droppedFrames = droppedFramesCount.get()
                )
            )
        }
        mainHandler?.let { handler ->
            try {
                recorder.addOnRoutingChangedListener(listener, handler)
                routingListener = listener
            } catch (_: Exception) {
                routingListener = null
            }
        }

        lastNoiseReductionEnabled = noiseReductionEnabled
        lastNoiseReductionStrength = noiseReductionStrength
        lastVadSensitivity = vadSensitivity
        fatalNotifiedForSession = false

        Arrays.fill(rawFrameBuffer, 0.toShort())
        Arrays.fill(denoisedFrameBuffer, 0.toShort())
        framesSubmittedCount.set(0L)
        droppedFramesCount.set(0L)

        activeRecorder = recorder
        running.set(true)
        paused.set(false)
        currentState = CaptureState.CAPTURING
        nativeAudio.setCaptureState(CaptureState.CAPTURING)

        val thread = Thread({ captureLoop(recorder) }, "VoxAudioCaptureThread").apply {
            isDaemon = true
        }
        workerThread = thread
        return try {
            thread.start()
            true
        } catch (_: Throwable) {
            releaseLocked(
                nextState = CaptureState.STOPPED,
                markPaused = false,
                errorMessage = "Unable to start microphone capture thread."
            )
            false
        }
    }

    /**
     * Pauses capture by fully stopping the worker thread and releasing the hardware
     * AudioRecord instance so Android removes the microphone privacy indicator immediately.
     */
    fun pause() {
        val threadToJoin: Thread?
        synchronized(lock) {
            if (!running.get() && paused.get()) return
            if (!running.get() && activeRecorder == null) return
            threadToJoin = workerThread
            releaseLocked(
                nextState = CaptureState.PAUSED,
                markPaused = true,
                errorMessage = null
            )
        }
        joinWorkerSafely(threadToJoin)
    }

    /**
     * Resumes from a paused state by allocating a fresh AudioRecord session only when
     * microphone permission and native audio preconditions hold and no capture is active.
     */
    fun resume(): Boolean {
        val fatalToNotify: Pair<String, Boolean>?
        val started: Boolean
        synchronized(lock) {
            if (running.get() || activeRecorder != null) {
                // Already capturing; never spawn a duplicate session.
                return false
            }
            if (!paused.get()) {
                return false
            }
            if (!hasMicPermission()) {
                releaseLocked(
                    nextState = CaptureState.STOPPED,
                    markPaused = false,
                    errorMessage = "Microphone permission was revoked."
                )
                fatalToNotify = consumeFatalNotificationLocked("Microphone permission was revoked.", true)
                started = false
            } else if (!nativeAudio.isEngineInitialized() || !nativeAudio.isAudioInitialized()) {
                releaseLocked(
                    nextState = CaptureState.STOPPED,
                    markPaused = false,
                    errorMessage = "Native audio processor is unavailable."
                )
                fatalToNotify = consumeFatalNotificationLocked("Native audio processor is unavailable.", false)
                started = false
            } else {
                started = startLocked(
                    noiseReductionEnabled = lastNoiseReductionEnabled,
                    noiseReductionStrength = lastNoiseReductionStrength,
                    vadSensitivity = lastVadSensitivity
                )
                fatalToNotify = null
            }
        }
        fatalToNotify?.let { (reason, permRevoked) ->
            onFatalCaptureError?.invoke(reason, permRevoked)
        }
        return started
    }

    fun updateParameters(
        noiseReductionEnabled: Boolean,
        noiseReductionStrength: Float,
        vadSensitivity: Float
    ) {
        synchronized(lock) {
            lastNoiseReductionEnabled = noiseReductionEnabled
            lastNoiseReductionStrength = noiseReductionStrength
            lastVadSensitivity = vadSensitivity
        }
        nativeAudio.configureNoiseReduction(noiseReductionEnabled, noiseReductionStrength)
        nativeAudio.configureVad(sensitivity = vadSensitivity)
    }

    fun stop() {
        val threadToJoin: Thread?
        synchronized(lock) {
            threadToJoin = workerThread
            releaseLocked(
                nextState = CaptureState.STOPPED,
                markPaused = false,
                errorMessage = null
            )
        }
        joinWorkerSafely(threadToJoin)
    }

    private fun joinWorkerSafely(threadToJoin: Thread?) {
        try {
            if (threadToJoin != null && threadToJoin !== Thread.currentThread()) {
                threadToJoin.join(500L)
            }
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
    }

    private fun releaseLocked(
        nextState: CaptureState,
        markPaused: Boolean,
        errorMessage: String?
    ) {
        running.set(false)
        paused.set(markPaused)
        currentState = nextState
        nativeAudio.setCaptureState(nextState)

        val recorder = activeRecorder
        activeRecorder = null
        workerThread = null
        val listener = routingListener
        routingListener = null

        if (recorder != null) {
            if (listener != null) {
                try {
                    recorder.removeOnRoutingChangedListener(listener)
                } catch (_: Exception) {
                }
            }
            try {
                try {
                    if (recorder.isRecording) {
                        recorder.stop()
                    }
                } catch (_: Exception) {
                }
            } finally {
                // Always release the hardware AudioRecord even if stop() throws.
                try {
                    recorder.release()
                } catch (_: Exception) {
                }
            }
        }

        Arrays.fill(rawFrameBuffer, 0.toShort())
        Arrays.fill(denoisedFrameBuffer, 0.toShort())

        emit(
            VoxAudioTelemetry(
                captureState = nextState,
                normalizedLevel = 0f,
                routeChanges = routeChangeCount.get(),
                framesSubmitted = framesSubmittedCount.get(),
                droppedFrames = droppedFramesCount.get(),
                errorMessage = errorMessage
            )
        )
    }

    private fun consumeFatalNotificationLocked(
        reason: String,
        permissionRevoked: Boolean
    ): Pair<String, Boolean>? {
        if (fatalNotifiedForSession) return null
        fatalNotifiedForSession = true
        return reason to permissionRevoked
    }

    private fun failFromWorker(recorder: VoxAudioRecorderHandle, reason: String, permissionRevoked: Boolean) {
        val fatalToNotify: Pair<String, Boolean>?
        synchronized(lock) {
            if (activeRecorder !== recorder) {
                // Session was already stopped, paused, or replaced by another caller.
                return
            }
            releaseLocked(
                nextState = CaptureState.STOPPED,
                markPaused = false,
                errorMessage = reason
            )
            fatalToNotify = consumeFatalNotificationLocked(reason, permissionRevoked)
        }
        fatalToNotify?.let { (msg, permRevoked) ->
            onFatalCaptureError?.invoke(msg, permRevoked)
        }
    }

    private fun captureLoop(recorder: VoxAudioRecorderHandle) {
        try {
            Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO)
        } catch (_: Throwable) {
            // Non-fatal if OS restricts priority adjustment
        }

        try {
            if (!running.get()) {
                return
            }
            try {
                recorder.startRecording()
            } catch (_: SecurityException) {
                failFromWorker(recorder, "Microphone permission revoked.", permissionRevoked = true)
                return
            } catch (_: Exception) {
                failFromWorker(recorder, "Unable to start microphone recording.", permissionRevoked = false)
                return
            }

            while (running.get()) {
                if (!hasMicPermission()) {
                    failFromWorker(recorder, "Microphone permission was revoked.", permissionRevoked = true)
                    return
                }

                val read = try {
                    recorder.read(rawFrameBuffer, 0, rawFrameBuffer.size)
                } catch (_: SecurityException) {
                    failFromWorker(recorder, "Microphone permission was revoked.", permissionRevoked = true)
                    return
                } catch (_: Exception) {
                    AudioRecord.ERROR_INVALID_OPERATION
                }

                if (!running.get()) {
                    return
                }

                when {
                    read > 0 -> {
                        val shouldContinue = processCapturedFrame(rawFrameBuffer, read)
                        if (!shouldContinue) {
                            failFromWorker(
                                recorder,
                                "Native audio processor was shut down.",
                                permissionRevoked = false
                            )
                            return
                        }
                    }

                    read == AudioRecord.ERROR_DEAD_OBJECT -> {
                        nativeAudio.recordDroppedFrame()
                        droppedFramesCount.incrementAndGet()
                        failFromWorker(
                            recorder,
                            "Microphone stream disconnected.",
                            permissionRevoked = false
                        )
                        return
                    }

                    read == AudioRecord.ERROR_INVALID_OPERATION || read == AudioRecord.ERROR_BAD_VALUE -> {
                        nativeAudio.recordDroppedFrame()
                        droppedFramesCount.incrementAndGet()
                        failFromWorker(
                            recorder,
                            "Audio capture interrupted.",
                            permissionRevoked = false
                        )
                        return
                    }
                }
            }
        } finally {
            Arrays.fill(rawFrameBuffer, 0.toShort())
            Arrays.fill(denoisedFrameBuffer, 0.toShort())
        }
    }

    /**
     * Submits [sampleCount] PCM16 samples to the native NR+VAD pipeline and writes
     * denoised audio into the pre-allocated reusable [denoisedFrameBuffer].
     *
     * Returns `false` if the native pipeline was shut down or unavailable so the capture loop exits.
     */
    internal fun processCapturedFrame(inputFrame: ShortArray, sampleCount: Int): Boolean {
        if (sampleCount <= 0 || sampleCount > inputFrame.size) {
            nativeAudio.recordDroppedFrame()
            val drops = droppedFramesCount.incrementAndGet()
            emit(
                VoxAudioTelemetry(
                    captureState = CaptureState.CAPTURING,
                    routeChanges = routeChangeCount.get(),
                    framesSubmitted = framesSubmittedCount.get(),
                    droppedFrames = drops,
                    errorMessage = "Invalid captured audio frame."
                )
            )
            return true
        }

        val outcome = nativeAudio.submitPcm16Frame(inputFrame, sampleCount, denoisedFrameBuffer)
        if (outcome.error != AudioErrorCode.NONE) {
            // Never forward raw, partial, or stale output when native processing fails.
            Arrays.fill(denoisedFrameBuffer, 0.toShort())
            if (outcome.error != AudioErrorCode.NOT_INITIALIZED &&
                outcome.error != AudioErrorCode.LIBRARY_UNAVAILABLE
            ) {
                nativeAudio.recordDroppedFrame()
            }
            val drops = droppedFramesCount.incrementAndGet()
            val fatal = outcome.error == AudioErrorCode.NOT_INITIALIZED ||
                outcome.error == AudioErrorCode.LIBRARY_UNAVAILABLE
            if (!fatal) {
                emit(
                    VoxAudioTelemetry(
                        captureState = CaptureState.CAPTURING,
                        routeChanges = routeChangeCount.get(),
                        framesSubmitted = framesSubmittedCount.get(),
                        droppedFrames = drops,
                        errorMessage = "Native audio frame dropped (${outcome.error.name})."
                    )
                )
            }
            return !fatal
        }

        val deliveredSamples = outcome.denoisedSamples
        if (deliveredSamples < 0 || deliveredSamples > denoisedFrameBuffer.size) {
            Arrays.fill(denoisedFrameBuffer, 0.toShort())
            nativeAudio.recordDroppedFrame()
            val drops = droppedFramesCount.incrementAndGet()
            emit(
                VoxAudioTelemetry(
                    captureState = CaptureState.CAPTURING,
                    routeChanges = routeChangeCount.get(),
                    framesSubmitted = framesSubmittedCount.get(),
                    droppedFrames = drops,
                    errorMessage = "Native denoised sample count out of bounds."
                )
            )
            return true
        }

        val submitted = framesSubmittedCount.incrementAndGet()
        if (deliveredSamples == 0) {
            // Partial read buffered in native ring buffer waiting for a complete frame.
            // Do not invoke downstream listener with stale/unwritten buffer contents.
            return true
        }

        onPcm16Frame?.invoke(denoisedFrameBuffer, deliveredSamples, outcome.vadState.isSpeechActive)
        if (outcome.wakeTriggered) {
            onWakeOutcome?.invoke(outcome)
        }
        val level = computeScaledLevel(denoisedFrameBuffer, deliveredSamples)
        emit(
            VoxAudioTelemetry(
                captureState = CaptureState.CAPTURING,
                vadState = outcome.vadState,
                normalizedLevel = level,
                routeChanges = routeChangeCount.get(),
                framesSubmitted = submitted,
                droppedFrames = droppedFramesCount.get()
            )
        )
        return true
    }

    internal fun currentDenoisedBufferRefForTesting(): ShortArray = denoisedFrameBuffer

    private fun hasMicPermission(): Boolean {
        return appContext.checkSelfPermission(
            Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED
    }

    private fun emit(telemetry: VoxAudioTelemetry) {
        onTelemetry(telemetry)
    }

    private fun computeScaledLevel(buffer: ShortArray, count: Int): Float {
        if (count <= 0) return 0f
        var sumSq = 0.0
        for (i in 0 until count) {
            val norm = buffer[i] / 32768.0
            sumSq += norm * norm
        }
        val rms = sqrt(sumSq / count).toFloat()
        return (rms * 5.5f).coerceIn(0f, 1f)
    }

    companion object {
        const val SAMPLE_RATE_HZ: Int = 16000
        const val CHANNELS: Int = 1
        const val CHANNEL_CONFIG: Int = AudioFormat.CHANNEL_IN_MONO
        const val AUDIO_FORMAT: Int = AudioFormat.ENCODING_PCM_16BIT
        const val FRAME_SAMPLES: Int = 320 // 20 ms at 16 kHz
    }
}

private fun defaultAndroidRecorderFactory(
    sampleRateHz: Int,
    channelConfig: Int,
    audioFormat: Int,
    bufferBytes: Int
): VoxAudioRecorderHandle {
    val record = AudioRecord(
        MediaRecorder.AudioSource.VOICE_RECOGNITION,
        sampleRateHz,
        channelConfig,
        audioFormat,
        bufferBytes
    )
    return AndroidAudioRecorderHandle(record)
}

