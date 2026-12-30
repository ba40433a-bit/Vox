package com.vox.assistant.ol

/**
 * Dedicated Kotlin JNI bridge for the built-in offline multilingual speech
 * recognition runtime (`libvox_whisper.so`, wrapping MIT-licensed whisper.cpp v1.9.6).
 *
 * Kept strictly separate from [VoxNativeBridge] so all OL native engine contracts
 * and 38 `libvox_native.so` JNI exports remain unchanged.
 */
object VoxWhisperBridge {

    const val ERR_NONE = 0
    const val ERR_INVALID_ARG = 1
    const val ERR_INIT_FAILED = 2
    const val ERR_NOT_INITIALIZED = 3
    const val ERR_CANCELLED = 4
    const val ERR_TRANSCRIBE_FAILED = 5

    data class TranscriptionOutput(
        val statusCode: Int,
        val text: String?,
        val errorDetail: String? = null
    )

    interface WhisperApi {
        fun isLibraryLoaded(): Boolean
        fun ensureLibraryLoaded(): Boolean
        fun init(modelPath: String): Int
        fun transcribe(pcm16: ShortArray, sampleRateHz: Int, languageHint: String, maxThreads: Int): TranscriptionOutput
        fun cancel()
        fun reset()
        fun shutdown()
        fun getLastError(): String
    }

    @Volatile
    private var libraryLoaded: Boolean = false

    @Volatile
    private var loadAttempted: Boolean = false

    val api: WhisperApi = object : WhisperApi {
        override fun isLibraryLoaded(): Boolean = libraryLoaded

        override fun ensureLibraryLoaded(): Boolean {
            if (libraryLoaded) return true
            if (loadAttempted) return false
            synchronized(this@VoxWhisperBridge) {
                if (libraryLoaded) return true
                if (loadAttempted) return false
                loadAttempted = true
                return try {
                    System.loadLibrary("vox_whisper")
                    libraryLoaded = true
                    true
                } catch (_: Throwable) {
                    false
                }
            }
        }

        override fun init(modelPath: String): Int {
            if (!ensureLibraryLoaded()) return ERR_INIT_FAILED
            return try {
                nativeInit(modelPath)
            } catch (_: Throwable) {
                ERR_INIT_FAILED
            }
        }

        override fun transcribe(
            pcm16: ShortArray,
            sampleRateHz: Int,
            languageHint: String,
            maxThreads: Int
        ): TranscriptionOutput {
            if (!ensureLibraryLoaded()) {
                return TranscriptionOutput(ERR_NOT_INITIALIZED, null, "Built-in speech runtime library unavailable.")
            }
            val status = IntArray(1) { ERR_TRANSCRIBE_FAILED }
            return try {
                val utf8 = nativeTranscribeUtf8(pcm16, sampleRateHz, languageHint, maxThreads, status)
                val code = status[0]
                if (code == ERR_NONE && utf8 != null) {
                    TranscriptionOutput(ERR_NONE, String(utf8, Charsets.UTF_8))
                } else {
                    TranscriptionOutput(code, null, getLastError().ifBlank { null })
                }
            } catch (t: Throwable) {
                TranscriptionOutput(ERR_TRANSCRIBE_FAILED, null, t.message ?: t::class.java.simpleName)
            }
        }

        override fun cancel() {
            if (!libraryLoaded) return
            try {
                nativeCancel()
            } catch (_: Throwable) {
            }
        }

        override fun reset() {
            if (!libraryLoaded) return
            try {
                nativeReset()
            } catch (_: Throwable) {
            }
        }

        override fun shutdown() {
            if (!libraryLoaded) return
            try {
                nativeShutdown()
            } catch (_: Throwable) {
            }
        }

        override fun getLastError(): String {
            if (!libraryLoaded) return "Built-in speech runtime library not loaded."
            return try {
                nativeGetLastError()
            } catch (_: Throwable) {
                ""
            }
        }
    }

    private external fun nativeInit(modelPath: String): Int
    private external fun nativeTranscribeUtf8(
        pcm16: ShortArray,
        sampleRateHz: Int,
        languageHint: String,
        maxThreads: Int,
        outStatusCode: IntArray
    ): ByteArray?
    private external fun nativeCancel()
    private external fun nativeReset()
    private external fun nativeShutdown()
    private external fun nativeGetLastError(): String
}
