package com.vox.assistant.ol.command

/**
 * Offline language normalization & parsing modes for OL command understanding.
 */
enum class VoxLanguageMode(val code: String) {
    BILINGUAL_UR_EN("ur-en"),
    ENGLISH("en-US"),
    URDU("ur-PK");

    companion object {
        fun fromLocaleTag(tag: String): VoxLanguageMode = when {
            tag.equals("ur-en", ignoreCase = true) ||
                tag.equals("ur_en", ignoreCase = true) -> BILINGUAL_UR_EN
            tag.startsWith("ur", ignoreCase = true) -> URDU
            else -> ENGLISH
        }
    }
}

/**
 * Action risk tier used to enforce confirmation and fail-closed security gates.
 * Transcript text and wake-word activation NEVER bypass verification for any tier.
 */
enum class VoxActionRisk {
    READ_ONLY,
    STANDARD,
    SENSITIVE,
    DESTRUCTIVE
}

enum class VoxGlobalNavigation {
    BACK,
    HOME,
    RECENTS,
    NOTIFICATIONS,
    QUICK_SETTINGS,
    LOCK_SCREEN,
    SCREENSHOT
}

enum class VoxScrollDirection {
    UP,
    DOWN,
    LEFT,
    RIGHT,
    TOP,
    BOTTOM
}

enum class VoxSystemSettingTarget {
    WIFI,
    BLUETOOTH,
    INTERNET,
    SOUND,
    DISPLAY,
    BATTERY,
    ACCESSIBILITY,
    LOCATION,
    AIRPLANE,
    DND,
    APPS,
    STORAGE,
    DATE_TIME,
    SECURITY,
    GENERAL
}

enum class VoxMediaAction {
    PLAY_PAUSE,
    PLAY,
    PAUSE,
    NEXT,
    PREVIOUS,
    STOP
}

enum class VoxVolumeStream {
    MUSIC,
    RING,
    ALARM,
    NOTIFICATION,
    CALL
}

enum class VoxVolumeAction {
    RAISE,
    LOWER,
    MUTE,
    UNMUTE,
    SET_PERCENT
}

enum class VoxFlashlightAction {
    ON,
    OFF,
    TOGGLE
}

/**
 * Reusable, app-independent offline action abstractions spanning system APIs,
 * Android Intents, and user-enabled Accessibility UI control.
 */
enum class VoxActionType {
    SESSION_STOP,
    CONFIRM_PENDING,
    CANCEL_PENDING,
    REPEAT_LAST,
    OPEN_APP,
    NAVIGATE_GLOBAL,
    UI_CLICK,
    UI_LONG_PRESS,
    UI_FOCUS,
    UI_INPUT_TEXT,
    UI_APPEND_TEXT,
    UI_CLEAR_TEXT,
    UI_SELECT_TEXT,
    UI_COPY,
    UI_PASTE,
    UI_CUT,
    UI_SCROLL,
    UI_SWIPE,
    UI_READ_SCREEN,
    SYSTEM_SETTINGS,
    VOLUME_ADJUST,
    MEDIA_CONTROL,
    FLASHLIGHT,
    ALARM_SET,
    TIMER_SET,
    DIAL_NUMBER,
    COMPOSE_MESSAGE,
    QUERY_TIME,
    QUERY_DATE,
    QUERY_BATTERY,
    QUERY_DEVICE_STATUS,
    UNKNOWN
}

data class VoxParsedCommand(
    val originalText: String,
    val normalizedText: String,
    val actionType: VoxActionType,
    val risk: VoxActionRisk,
    val targetLabel: String? = null,
    val textPayload: String? = null,
    val appQuery: String? = null,
    val phoneNumber: String? = null,
    val messageBody: String? = null,
    val scrollDirection: VoxScrollDirection? = null,
    val globalNavigation: VoxGlobalNavigation? = null,
    val settingTarget: VoxSystemSettingTarget? = null,
    val mediaAction: VoxMediaAction? = null,
    val volumeStream: VoxVolumeStream = VoxVolumeStream.MUSIC,
    val volumeAction: VoxVolumeAction? = null,
    val flashlightAction: VoxFlashlightAction? = null,
    val numericValue: Int? = null,
    val timeHour: Int? = null,
    val timeMinute: Int? = null,
    val usedContextPronoun: Boolean = false,
    val reasonNote: String = ""
) {
    val requiresExplicitConfirmation: Boolean
        get() = risk == VoxActionRisk.SENSITIVE || risk == VoxActionRisk.DESTRUCTIVE
}

data class VoxPendingConfirmation(
    val nonce: String,
    val command: VoxParsedCommand,
    val expiresAtMs: Long,
    val reason: String
)

data class VoxCommandContextSnapshot(
    val activeForegroundPackage: String? = null,
    val activeForegroundAppLabel: String? = null,
    val lastTargetLabel: String? = null,
    val lastScrollDirection: VoxScrollDirection? = null,
    val lastCommand: VoxParsedCommand? = null,
    val hasPendingConfirmation: Boolean = false,
    val pendingConfirmationReason: String? = null
)
