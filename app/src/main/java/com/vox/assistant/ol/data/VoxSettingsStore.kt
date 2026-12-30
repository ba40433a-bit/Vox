package com.vox.assistant.ol.data

import android.content.Context
import android.content.SharedPreferences

class VoxSettingsStore(context: Context) {
    private val prefs: SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    private val _preferences = MutableVoxState(readFromPrefs())
    val preferences: VoxState<VoxPreferences> = _preferences.asVoxState()

    private fun readFromPrefs(): VoxPreferences {
        return VoxPreferences(
            alwaysListening = prefs.getBoolean(KEY_ALWAYS_LISTENING, false),
            sensitivity = prefs.getFloat(KEY_SENSITIVITY, 0.85f).coerceIn(0.2f, 1.0f),
            wakePhrase = WakePhraseOption.fromLabel(
                prefs.getString(KEY_WAKE_PHRASE, WakePhraseOption.HEY_VOX.label)
                    ?: WakePhraseOption.HEY_VOX.label
            ),
            offlineLanguage = OfflineLanguageOption.fromLabel(
                prefs.getString(KEY_OFFLINE_LANGUAGE, OfflineLanguageOption.URDU_ENGLISH.label)
                    ?: OfflineLanguageOption.URDU_ENGLISH.label
            ),
            voiceReplyEnabled = prefs.getBoolean(KEY_VOICE_REPLY_ENABLED, true),
            replyVolume = prefs.getFloat(KEY_REPLY_VOLUME, 0.75f).coerceIn(0f, 1f),
            speechRate = prefs.getFloat(KEY_SPEECH_RATE, 1.0f).coerceIn(0.5f, 2.0f)
        )
    }

    fun updateAlwaysListening(enabled: Boolean) {
        prefs.edit().putBoolean(KEY_ALWAYS_LISTENING, enabled).apply()
        _preferences.value = _preferences.value.copy(alwaysListening = enabled)
    }

    fun updateSensitivity(value: Float) {
        val clamped = value.coerceIn(0.2f, 1.0f)
        prefs.edit().putFloat(KEY_SENSITIVITY, clamped).apply()
        _preferences.value = _preferences.value.copy(sensitivity = clamped)
    }

    fun updateWakePhrase(option: WakePhraseOption) {
        prefs.edit().putString(KEY_WAKE_PHRASE, option.label).apply()
        _preferences.value = _preferences.value.copy(wakePhrase = option)
    }

    fun updateOfflineLanguage(option: OfflineLanguageOption) {
        prefs.edit().putString(KEY_OFFLINE_LANGUAGE, option.label).apply()
        _preferences.value = _preferences.value.copy(offlineLanguage = option)
    }

    fun updateVoiceReplyEnabled(enabled: Boolean) {
        prefs.edit().putBoolean(KEY_VOICE_REPLY_ENABLED, enabled).apply()
        _preferences.value = _preferences.value.copy(voiceReplyEnabled = enabled)
    }

    fun updateReplyVolume(volume: Float) {
        val clamped = volume.coerceIn(0f, 1f)
        prefs.edit().putFloat(KEY_REPLY_VOLUME, clamped).apply()
        _preferences.value = _preferences.value.copy(replyVolume = clamped)
    }

    fun updateSpeechRate(rate: Float) {
        val clamped = rate.coerceIn(0.5f, 2.0f)
        prefs.edit().putFloat(KEY_SPEECH_RATE, clamped).apply()
        _preferences.value = _preferences.value.copy(speechRate = clamped)
    }

    companion object {
        private const val PREFS_NAME = "vox_command_settings"
        private const val KEY_ALWAYS_LISTENING = "always_listening"
        private const val KEY_SENSITIVITY = "sensitivity"
        private const val KEY_WAKE_PHRASE = "wake_phrase"
        private const val KEY_OFFLINE_LANGUAGE = "offline_language"
        private const val KEY_VOICE_REPLY_ENABLED = "voice_reply_enabled"
        private const val KEY_REPLY_VOLUME = "reply_volume"
        private const val KEY_SPEECH_RATE = "speech_rate"

        @Volatile
        private var instance: VoxSettingsStore? = null

        fun getInstance(context: Context): VoxSettingsStore {
            return instance ?: synchronized(this) {
                instance ?: VoxSettingsStore(context).also { instance = it }
            }
        }
    }
}
