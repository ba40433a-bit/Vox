package com.vox.assistant.ol.service

import android.content.Context

/**
 * Project-owned speech synthesis facade delegating strictly to [OlSpeechSynthesizer].
 * Never delegates to Android system TextToSpeech or any third-party TTS engine.
 */
class VoxTtsManager(
    @Suppress("UNUSED_PARAMETER") context: Context,
    private val synthesizer: OlSpeechSynthesizer = UnavailableOlSpeechSynthesizer()
) {
    @Volatile
    private var onSpeakingStateChanged: ((Boolean) -> Unit)? = null

    fun isAvailable(): Boolean = synthesizer.isAvailable()

    fun setOnSpeakingStateChanged(listener: ((Boolean) -> Unit)?) {
        onSpeakingStateChanged = listener
    }

    fun speak(
        text: String,
        volume: Float,
        speechRate: Float,
        localeTag: String
    ): OlSpeechSynthesisResult {
        if (text.isBlank()) {
            return OlSpeechSynthesisResult.Unavailable("Nothing to speak.")
        }
        onSpeakingStateChanged?.invoke(true)
        return try {
            synthesizer.speak(
                text = text,
                volume = volume.coerceIn(0f, 1f),
                speechRate = speechRate.coerceIn(0.5f, 2.0f),
                localeTag = localeTag
            )
        } finally {
            onSpeakingStateChanged?.invoke(false)
        }
    }

    fun shutdown() {
        onSpeakingStateChanged?.invoke(false)
        synthesizer.shutdown()
    }
}
