package com.vox.assistant.ol.service

/**
 * Project-owned OL contracts isolating future OL-STT and OL-TTS engines.
 * No third-party or Android SpeechRecognizer/TextToSpeech delegation is permitted here.
 */
sealed interface OlSpeechRecognitionResult {
    data class Recognized(val transcript: String) : OlSpeechRecognitionResult
    data class Unavailable(val reason: String) : OlSpeechRecognitionResult
    data class Failed(val reason: String) : OlSpeechRecognitionResult
}

interface OlSpeechRecognizer {
    fun isAvailable(): Boolean
    fun recognize(pcm16: ShortArray, sampleRateHz: Int, localeTag: String): OlSpeechRecognitionResult
    fun cancel() {}
    fun reset() {}
    fun shutdown() {}
}

class UnavailableOlSpeechRecognizer : OlSpeechRecognizer {
    override fun isAvailable(): Boolean = false

    override fun recognize(
        pcm16: ShortArray,
        sampleRateHz: Int,
        localeTag: String
    ): OlSpeechRecognitionResult = OlSpeechRecognitionResult.Unavailable(
        "OL custom speech recognition engine (OL-STT) is not yet installed."
    )
}

sealed interface OlSpeechSynthesisResult {
    data object Spoken : OlSpeechSynthesisResult
    data class Unavailable(val reason: String) : OlSpeechSynthesisResult
}

interface OlSpeechSynthesizer {
    fun isAvailable(): Boolean
    fun speak(text: String, volume: Float, speechRate: Float, localeTag: String): OlSpeechSynthesisResult
    fun shutdown() {}
}

class UnavailableOlSpeechSynthesizer : OlSpeechSynthesizer {
    override fun isAvailable(): Boolean = false

    override fun speak(
        text: String,
        volume: Float,
        speechRate: Float,
        localeTag: String
    ): OlSpeechSynthesisResult = OlSpeechSynthesisResult.Unavailable(
        "OL custom speech synthesis engine (OL-TTS) is not yet installed."
    )
}
