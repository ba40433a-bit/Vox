package com.vox.assistant.ol.data

enum class WakePhraseOption(val label: String, val triggerTokens: List<String>) {
    HEY_VOX("Hey Vox", listOf("hey vox", "hey box", "hey fox", "a vox"));

    companion object {
        fun fromLabel(label: String): WakePhraseOption =
            entries.firstOrNull { it.label == label } ?: HEY_VOX
    }
}

enum class OfflineLanguageOption(
    val label: String,
    val localeTag: String,
    val supportedLocaleTags: List<String> = listOf(localeTag)
) {
    URDU_ENGLISH("Urdu / English", "ur-en", listOf("ur-PK", "en-US")),
    ENGLISH_US("English (US)", "en-US", listOf("en-US")),
    URDU_PK("Urdu (PK)", "ur-PK", listOf("ur-PK"));

    companion object {
        fun fromLabel(label: String): OfflineLanguageOption =
            entries.firstOrNull { it.label == label } ?: URDU_ENGLISH
    }
}

data class VoxPreferences(
    val alwaysListening: Boolean = false,
    val sensitivity: Float = 0.85f,
    val wakePhrase: WakePhraseOption = WakePhraseOption.HEY_VOX,
    val offlineLanguage: OfflineLanguageOption = OfflineLanguageOption.URDU_ENGLISH,
    val voiceReplyEnabled: Boolean = true,
    val replyVolume: Float = 0.75f,
    val speechRate: Float = 1.0f
)
