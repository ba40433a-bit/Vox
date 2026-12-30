package com.vox.assistant.ol.command

import java.util.Locale
import java.util.regex.Pattern

/**
 * Reusable, rule-based offline command-understanding parser.
 *
 * Pipeline stage:
 *   normalized text -> intent classification -> entity/argument extraction
 *   -> contextual pronoun resolution -> risk tier classification.
 *
 * Supports English, Roman Urdu, and Urdu script phrasing across general
 * Android actions, app launches, Accessibility UI operations, media, volume,
 * settings, device queries, alarms/timers, and safe dial/compose Intents.
 */
object VoxCommandParser {

    private val TIME_PATTERN = Pattern.compile(
        "(\\d{1,2})(?::(\\d{2}))?\\s*(a\\.?m\\.?|p\\.?m\\.?)?",
        Pattern.CASE_INSENSITIVE
    )
    private val PERCENT_PATTERN = Pattern.compile("(\\d{1,3})\\s*(?:%|percent|fisad|فیصد)?")
    private val DURATION_PATTERN = Pattern.compile(
        "(\\d{1,3})\\s*(hour|hours|hr|hrs|ghante|ghanta|minute|minutes|min|mins|second|seconds|sec|secs|منٹ|گھنٹہ|گھنٹے|سیکنڈ)",
        Pattern.CASE_INSENSITIVE
    )
    private val PHONE_PATTERN = Pattern.compile("(\\+?[\\d][\\d\\s\\-]{2,16})")

    private val CONTEXT_PRONOUNS = setOf("it", "that", "this", "there", "that button", "that item", "isko", "usey", "اسے", "وہاں")

    private val DESTRUCTIVE_TERMS = listOf(
        "delete", "remove", "uninstall", "erase", "format", "factory reset", "reset",
        "wipe", "pay", "purchase", "buy now", "transfer", "send money", "checkout",
        "logout", "log out", "sign out", "deactivate", "clear data", "clear all",
        "destroy", "revoke", "block user", "report spam", "unsubscribe", "drop",
        "mitao", "mtao", "khatam", "hatao",
        "حذف", "مٹائیں", "مٹاؤ", "ختم کریں", "ادائیگی", "خریدی", "لاگ اؤٹ"
    )

    private val SENSITIVE_COMMIT_TERMS = listOf(
        "send", "submit", "post", "publish", "place order", "order now",
        "confirm", "approve", "grant", "allow", "permission", "bhejo", "بھیجیں", "بھیجو"
    )

    private val SENSITIVE_FIELD_TERMS = listOf(
        "password", "passcode", "pin", "otp", "cvv", "card number", "bank", "account", "secret",
        "پاس ورڈ", "پن", "کارڈ"
    )

    fun parse(
        rawText: String,
        context: VoxCommandContextSnapshot = VoxCommandContextSnapshot(),
        languageMode: VoxLanguageMode = VoxLanguageMode.BILINGUAL_UR_EN
    ): VoxParsedCommand {
        val original = rawText.trim()
        if (original.isEmpty()) {
            return VoxParsedCommand(
                originalText = original,
                normalizedText = "",
                actionType = VoxActionType.UNKNOWN,
                risk = VoxActionRisk.READ_ONLY,
                reasonNote = "Empty utterance"
            )
        }

        // 1. Session stop always wins and is checked strictly before general routing.
        if (VoxLanguageNormalizer.isSessionStopPhrase(original)) {
            return VoxParsedCommand(
                originalText = original,
                normalizedText = VoxLanguageNormalizer.normalizeCommandText(original),
                actionType = VoxActionType.SESSION_STOP,
                risk = VoxActionRisk.READ_ONLY,
                reasonNote = "Explicit session termination phrase"
            )
        }

        val normalized = VoxLanguageNormalizer.normalizeCommandText(original)
        if (normalized.isEmpty()) {
            return VoxParsedCommand(
                originalText = original,
                normalizedText = "",
                actionType = VoxActionType.UNKNOWN,
                risk = VoxActionRisk.READ_ONLY,
                reasonNote = "No command content after wake/polite cleanup"
            )
        }

        // 2. Confirmation / cancellation when a pending action is awaiting confirmation.
        if (context.hasPendingConfirmation) {
            if (VoxLanguageNormalizer.isConfirmationPhrase(normalized)) {
                return VoxParsedCommand(
                    originalText = original,
                    normalizedText = normalized,
                    actionType = VoxActionType.CONFIRM_PENDING,
                    risk = VoxActionRisk.STANDARD,
                    reasonNote = "Confirms pending action"
                )
            }
            if (VoxLanguageNormalizer.isCancellationPhrase(normalized)) {
                return VoxParsedCommand(
                    originalText = original,
                    normalizedText = normalized,
                    actionType = VoxActionType.CANCEL_PENDING,
                    risk = VoxActionRisk.READ_ONLY,
                    reasonNote = "Cancels pending action"
                )
            }
        }

        // 3. Repeat last / contextual follow-up.
        if (matchesAnyExact(normalized, "repeat", "do it again", "again", "do that again", "dobara", "phir se", "دوبارہ")) {
            val prev = context.lastCommand
            if (prev != null && prev.actionType != VoxActionType.UNKNOWN && prev.actionType != VoxActionType.SESSION_STOP) {
                return prev.copy(
                    originalText = original,
                    normalizedText = normalized,
                    usedContextPronoun = true,
                    reasonNote = "Replays last action from session context"
                )
            }
            return VoxParsedCommand(
                originalText = original,
                normalizedText = normalized,
                actionType = VoxActionType.REPEAT_LAST,
                risk = VoxActionRisk.READ_ONLY,
                reasonNote = "No previous action in session context"
            )
        }

        // 4. Parse composable intent families.
        // Explicit text-editing and UI pointer commands must precede substring-based
        // intents so e.g. "type turn on torch" or "click wifi" are not hijacked.
        parseTextEditAction(original, normalized, context, languageMode)?.let { return it }
        parseUiPointerAction(original, normalized, context)?.let { return it }
        parseFlashlight(original, normalized)?.let { return it }
        parseVolume(original, normalized)?.let { return it }
        parseTimerOrAlarm(original, normalized)?.let { return it }
        parseMedia(original, normalized)?.let { return it }
        parseGlobalNavigation(original, normalized)?.let { return it }
        parseReadScreen(original, normalized)?.let { return it }
        parseDeviceQuery(original, normalized)?.let { return it }
        parseScrollOrSwipe(original, normalized, context)?.let { return it }
        parseDialOrMessage(original, normalized)?.let { return it }
        parseSystemSettings(original, normalized)?.let { return it }
        parseOpenApp(original, normalized)?.let { return it }

        // 5. Fallback: unknown (never guesses a dangerous action).
        return VoxParsedCommand(
            originalText = original,
            normalizedText = normalized,
            actionType = VoxActionType.UNKNOWN,
            risk = VoxActionRisk.READ_ONLY,
            reasonNote = "No matching offline action pattern"
        )
    }

    /**
     * Safely splits compound natural commands like:
     *   "Settings mein jao aur Bluetooth on kar do."
     *   "Open Settings and open Wi-Fi"
     *
     * Never splits explicit text-entry payloads (e.g. "type bread and butter"),
     * session-stop phrases, or review-before-send commands. Only returns
     * multiple actions when every clause resolves to a known command.
     */
    fun parseSequence(
        rawText: String,
        context: VoxCommandContextSnapshot = VoxCommandContextSnapshot(),
        languageMode: VoxLanguageMode = VoxLanguageMode.BILINGUAL_UR_EN
    ): List<VoxParsedCommand> {
        val trimmed = rawText.trim()
        val single = parse(trimmed, context, languageMode)
        val isSingleCohesiveIdiom = !trimmed.contains(',') &&
            !trimmed.contains('،') &&
            single.actionType != VoxActionType.UNKNOWN &&
            (single.normalizedText.contains("date and time") ||
                single.normalizedText.startsWith("press and hold "))
        if (single.actionType == VoxActionType.SESSION_STOP ||
            single.actionType == VoxActionType.CONFIRM_PENDING ||
            single.actionType == VoxActionType.CANCEL_PENDING ||
            single.actionType == VoxActionType.COMPOSE_MESSAGE ||
            isSingleCohesiveIdiom
        ) {
            return listOf(single)
        }

        // Preserve explicit text-entry / review-before-send commands intact (never split payloads).
        val loweredPreComma = VoxLanguageNormalizer.stripWakePrefix(
            VoxLanguageNormalizer.stripPoliteAffixes(trimmed.lowercase(Locale.ROOT))
        )
        val explicitPayloadPrefixes = listOf(
            "type ", "write ", "enter ", "input ", "append ", "add text ", "mazeed likho ",
            "likho ", "لکھو ", "is text ko likho", "ye text likho"
        )
        if (explicitPayloadPrefixes.any { loweredPreComma.startsWith(it) } ||
            containsReviewBeforeSendMarker(VoxLanguageNormalizer.normalizeCommandText(trimmed))
        ) {
            return listOf(single)
        }

        // Split on explicit conjunctions AND raw commas (before comma->space folding)
        // so e.g. "WhatsApp kholo, search mein Ali likho." cleanly becomes two actions.
        val rawNoWake = stripLeadingWakePreserveComma(trimmed)
        val rawSplitter = Regex("""(?:\s*,\s*|\s*،\s*|\s+(?:aur\s+phir|and\s+then|aur|and|phir|then|اور\s+پھر|اور|پھر)\s+)""", RegexOption.IGNORE_CASE)
        val rawParts = rawNoWake.split(rawSplitter)
            .map { it.trim().trimEnd('.', '۔', '!', '?').trim() }
            .filter { it.isNotEmpty() }

        if (rawParts.size !in 2..4) {
            return listOf(single)
        }

        val parsedParts = mutableListOf<VoxParsedCommand>()
        var runningContext = context
        for (part in rawParts) {
            val cmd = parse(part, runningContext, languageMode)
            if (cmd.actionType == VoxActionType.UNKNOWN) {
                // Allow genuine cohesive single-action idioms containing "and" (e.g.
                // "open date and time settings" or "press and hold back button"),
                // but fail closed if any multi-clause compound command has an
                // unrecognized or ambiguous clause so it is never silently ignored.
                val loweredSingle = single.normalizedText
                val isKnownSingleIdiom =
                    single.actionType != VoxActionType.UNKNOWN &&
                        !trimmed.contains(',') &&
                        !trimmed.contains('،') &&
                        (loweredSingle.contains("date and time") ||
                            loweredSingle.startsWith("press and hold "))
                if (isKnownSingleIdiom) {
                    return listOf(single)
                }
                return listOf(
                    VoxParsedCommand(
                        originalText = rawText.trim(),
                        normalizedText = VoxLanguageNormalizer.normalizeCommandText(rawText),
                        actionType = VoxActionType.UNKNOWN,
                        risk = VoxActionRisk.READ_ONLY,
                        reasonNote = "Compound command rejected: unrecognized or ambiguous clause \"$part\""
                    )
                )
            }
            parsedParts += cmd
            runningContext = runningContext.copy(
                lastCommand = cmd,
                lastTargetLabel = cmd.targetLabel ?: runningContext.lastTargetLabel,
                lastScrollDirection = cmd.scrollDirection ?: runningContext.lastScrollDirection
            )
        }
        return parsedParts
    }

    fun describeParsedCommand(cmd: VoxParsedCommand): String {
        val actionLabel = when (cmd.actionType) {
            VoxActionType.OPEN_APP -> "Open app \"${cmd.appQuery.orEmpty()}\""
            VoxActionType.SYSTEM_SETTINGS -> "Open ${cmd.settingTarget?.name?.lowercase(Locale.ROOT)?.replace('_', ' ') ?: "device"} settings"
            VoxActionType.UI_CLICK -> "Tap \"${cmd.targetLabel.orEmpty()}\""
            VoxActionType.UI_LONG_PRESS -> "Long-press \"${cmd.targetLabel.orEmpty()}\""
            VoxActionType.UI_FOCUS -> "Focus \"${cmd.targetLabel.orEmpty()}\""
            VoxActionType.UI_INPUT_TEXT -> {
                val target = cmd.targetLabel?.let { " into \"$it\"" }.orEmpty()
                val textDesc = cmd.textPayload?.let { "\"$it\"" } ?: "(prompt)"
                "Type $textDesc$target"
            }
            VoxActionType.UI_APPEND_TEXT -> {
                val target = cmd.targetLabel?.let { " into \"$it\"" }.orEmpty()
                "Append \"${cmd.textPayload.orEmpty()}\"$target"
            }
            VoxActionType.UI_CLEAR_TEXT -> "Clear field \"${cmd.targetLabel ?: "focused"}\""
            VoxActionType.UI_SELECT_TEXT -> "Select all text"
            VoxActionType.UI_COPY -> "Copy text"
            VoxActionType.UI_PASTE -> "Paste text"
            VoxActionType.UI_CUT -> "Cut text"
            VoxActionType.UI_SCROLL -> "Scroll ${cmd.scrollDirection?.name?.lowercase(Locale.ROOT) ?: "down"}"
            VoxActionType.UI_SWIPE -> "Swipe ${cmd.scrollDirection?.name?.lowercase(Locale.ROOT) ?: "down"}"
            VoxActionType.UI_READ_SCREEN -> "Read screen"
            VoxActionType.NAVIGATE_GLOBAL -> "Navigate ${cmd.globalNavigation?.name?.lowercase(Locale.ROOT)?.replace('_', ' ') ?: "back"}"
            VoxActionType.FLASHLIGHT -> "Flashlight ${cmd.flashlightAction?.name?.lowercase(Locale.ROOT) ?: "toggle"}"
            VoxActionType.VOLUME_ADJUST -> "Adjust ${cmd.volumeStream.name.lowercase(Locale.ROOT)} volume (${cmd.volumeAction?.name?.lowercase(Locale.ROOT) ?: "change"})"
            VoxActionType.MEDIA_CONTROL -> "Media ${cmd.mediaAction?.name?.lowercase(Locale.ROOT)?.replace('_', ' ') ?: "play/pause"}"
            VoxActionType.ALARM_SET -> "Set alarm"
            VoxActionType.TIMER_SET -> "Set timer"
            VoxActionType.DIAL_NUMBER -> "Prepare call to ${cmd.phoneNumber.orEmpty()}"
            VoxActionType.COMPOSE_MESSAGE -> "Prepare message to ${cmd.phoneNumber.orEmpty()}"
            VoxActionType.QUERY_TIME -> "Check time"
            VoxActionType.QUERY_DATE -> "Check date"
            VoxActionType.QUERY_BATTERY -> "Check battery"
            VoxActionType.QUERY_DEVICE_STATUS -> "Check device status"
            VoxActionType.SESSION_STOP -> "Stop Vox session"
            VoxActionType.CONFIRM_PENDING -> "Confirm pending action"
            VoxActionType.CANCEL_PENDING -> "Cancel pending action"
            VoxActionType.REPEAT_LAST -> "Repeat last action"
            VoxActionType.UNKNOWN -> "Unrecognized command"
        }
        return if (cmd.requiresExplicitConfirmation) "$actionLabel [Confirm Required]" else actionLabel
    }

    fun describeSequenceForConfirmation(
        rawText: String,
        context: VoxCommandContextSnapshot = VoxCommandContextSnapshot(),
        languageMode: VoxLanguageMode = VoxLanguageMode.BILINGUAL_UR_EN
    ): String {
        val sequence = parseSequence(rawText, context, languageMode)
        if (sequence.isEmpty()) return rawText.trim()
        return if (sequence.size == 1) {
            describeParsedCommand(sequence.first())
        } else {
            sequence.mapIndexed { idx, cmd -> "${idx + 1}/${sequence.size}: ${describeParsedCommand(cmd)}" }
                .joinToString("; ")
        }
    }

    fun canonicalSequenceSignature(sequence: List<VoxParsedCommand>): String {
        return sequence.joinToString("|") { cmd ->
            listOf(
                cmd.actionType.name,
                cmd.risk.name,
                cmd.appQuery.orEmpty(),
                cmd.settingTarget?.name.orEmpty(),
                cmd.targetLabel.orEmpty(),
                cmd.textPayload.orEmpty(),
                cmd.phoneNumber.orEmpty(),
                cmd.messageBody.orEmpty(),
                cmd.scrollDirection?.name.orEmpty(),
                cmd.globalNavigation?.name.orEmpty(),
                cmd.mediaAction?.name.orEmpty(),
                cmd.volumeAction?.name.orEmpty(),
                cmd.flashlightAction?.name.orEmpty(),
                cmd.numericValue?.toString().orEmpty(),
                cmd.timeHour?.toString().orEmpty(),
                cmd.timeMinute?.toString().orEmpty()
            ).joinToString(":")
        }
    }

    private fun stripLeadingWakePreserveComma(raw: String): String {
        val prefixes = listOf("hey vox", "hey box", "hey fox", "a vox", "ہے واکس", "واکس")
        val lower = raw.lowercase(Locale.ROOT)
        for (prefix in prefixes) {
            if (lower.startsWith("$prefix,") || lower.startsWith("$prefix ")) {
                return raw.substring(prefix.length).trimStart(',', '،', ' ')
            }
        }
        return raw
    }

    private fun containsReviewBeforeSendMarker(n: String): Boolean {
        return REVIEW_BEFORE_SEND_MARKERS.any { n.contains(it) }
    }

    private fun parseFlashlight(original: String, n: String): VoxParsedCommand? {
        val isLight = containsAny(n, "flashlight", "torch", "flash light", "roshni", "ٹارچ", "لائٹ", "روشنی")
        if (!isLight) return null
        val action = when {
            containsAny(n, "off", "band", "disable", "بند") -> VoxFlashlightAction.OFF
            containsAny(n, "toggle", "switch", "تبدیل") -> VoxFlashlightAction.TOGGLE
            else -> VoxFlashlightAction.ON
        }
        return VoxParsedCommand(
            originalText = original,
            normalizedText = n,
            actionType = VoxActionType.FLASHLIGHT,
            risk = VoxActionRisk.STANDARD,
            flashlightAction = action
        )
    }

    private fun parseTimerOrAlarm(original: String, n: String): VoxParsedCommand? {
        if (containsAny(n, "timer", "countdown", "ٹائمر")) {
            val seconds = parseDurationSeconds(n)
            return VoxParsedCommand(
                originalText = original,
                normalizedText = n,
                actionType = VoxActionType.TIMER_SET,
                risk = VoxActionRisk.SENSITIVE,
                numericValue = seconds
            )
        }
        if (containsAny(n, "set alarm", "alarm", "wake me", "subah alarm", "alarm lagao", "الارم")) {
            val (hour, minute) = parseTime(n)
            return VoxParsedCommand(
                originalText = original,
                normalizedText = n,
                actionType = VoxActionType.ALARM_SET,
                risk = VoxActionRisk.SENSITIVE,
                timeHour = hour,
                timeMinute = minute
            )
        }
        return null
    }

    private fun parseVolume(original: String, n: String): VoxParsedCommand? {
        val mentionsStream = containsAny(
            n, "volume", "sound", "audio", "awaz", "louder", "quieter", "mute", "unmute", "silent", "silence",
            "اواز", "خاموش", "میوٹ", "اونچی", "اہستہ"
        )
        if (!mentionsStream) return null

        val stream = when {
            containsAny(n, "ring", "ringtone", "ringer", "گھنٹی") -> VoxVolumeStream.RING
            containsAny(n, "alarm", "الارم") -> VoxVolumeStream.ALARM
            containsAny(n, "notification", "notif", "نوٹیفکیشن") -> VoxVolumeStream.NOTIFICATION
            containsAny(n, "call", "voice call", "کال") -> VoxVolumeStream.CALL
            else -> VoxVolumeStream.MUSIC
        }

        val action: VoxVolumeAction
        var percent: Int? = null
        when {
            containsAny(n, "unmute", "sound on", "awaz chalo", "اواز چالو") -> action = VoxVolumeAction.UNMUTE
            containsAny(n, "mute", "silence", "quiet", "khamosh", "silent", "خاموش", "میوٹ") -> action = VoxVolumeAction.MUTE
            containsAny(n, "set", "to ", "kar do", "رکھو") && hasNumber(n) -> {
                val m = PERCENT_PATTERN.matcher(n)
                percent = if (m.find()) m.group(1)?.toIntOrNull()?.coerceIn(0, 100) else null
                action = if (percent != null) VoxVolumeAction.SET_PERCENT else VoxVolumeAction.RAISE
            }
            containsAny(n, "down", "lower", "decrease", "quieter", "softer", "kam", "dheemi", "کم", "اہستہ", "ہلکی") ->
                action = VoxVolumeAction.LOWER
            containsAny(n, "up", "raise", "increase", "louder", "barhao", "tez", "zyada", "زیادہ", "بڑھاؤ", "بڑھائیں", "تیز", "اونچی") ->
                action = VoxVolumeAction.RAISE
            else -> return null
        }

        return VoxParsedCommand(
            originalText = original,
            normalizedText = n,
            actionType = VoxActionType.VOLUME_ADJUST,
            risk = VoxActionRisk.STANDARD,
            volumeStream = stream,
            volumeAction = action,
            numericValue = percent
        )
    }

    private fun parseMedia(original: String, n: String): VoxParsedCommand? {
        val action = when {
            matchesAnyExact(n, "next", "skip", "next song", "next track", "agla gana", "اگلا گانا", "اگلا") ->
                VoxMediaAction.NEXT
            matchesAnyExact(n, "previous", "prev", "previous song", "previous track", "pichla gana", "پچھلا گانا") ->
                VoxMediaAction.PREVIOUS
            matchesAnyExact(n, "pause", "pause music", "pause video", "pause media", "roko", "روکو", "پاز") ->
                VoxMediaAction.PAUSE
            matchesAnyExact(n, "play", "resume", "play music", "resume music", "chalo", "چلاؤ") ->
                VoxMediaAction.PLAY
            matchesAnyExact(n, "stop music", "stop media", "stop audio", "stop video", "music band", "گانا بند") ->
                VoxMediaAction.STOP
            matchesAnyExact(n, "play pause", "toggle music", "toggle playback") ->
                VoxMediaAction.PLAY_PAUSE
            containsAny(n, "next song", "next track", "skip track", "skip song") -> VoxMediaAction.NEXT
            containsAny(n, "previous song", "previous track") -> VoxMediaAction.PREVIOUS
            else -> null
        } ?: return null

        return VoxParsedCommand(
            originalText = original,
            normalizedText = n,
            actionType = VoxActionType.MEDIA_CONTROL,
            risk = VoxActionRisk.STANDARD,
            mediaAction = action
        )
    }

    private fun parseGlobalNavigation(original: String, n: String): VoxParsedCommand? {
        val nav = when {
            matchesAnyExact(
                n,
                "go back", "back", "back karo", "navigate back",
                "previous screen", "go to previous screen",
                "piche jao", "peeche jao", "wapas jao",
                "pichli screen par wapas jao", "pichli screen par jao", "pichli screen",
                "واپس", "واپس جاؤ", "پیچھے", "پیچھے جاؤ",
                "پچھلی اسکرین پر واپس جاؤ", "پچھلی اسکرین"
            ) ->
                VoxGlobalNavigation.BACK
            matchesAnyExact(n, "go home", "home", "home screen", "go to home", "home jao", "ہوم", "ہوم اسکرین", "ہوم پر جاؤ") ->
                VoxGlobalNavigation.HOME
            matchesAnyExact(n, "recents", "recent apps", "open recents", "app switcher", "overview", "حالیہ ایپس") ->
                VoxGlobalNavigation.RECENTS
            containsAny(n, "open notifications", "show notifications", "notification shade", "notifications", "نوٹیفکیشن کھولو") ->
                VoxGlobalNavigation.NOTIFICATIONS
            containsAny(n, "quick settings", "control center", "open quick settings", "کوئیک سیٹنگز") ->
                VoxGlobalNavigation.QUICK_SETTINGS
            containsAny(n, "lock screen", "lock phone", "lock device", "screen lock", "اسکرین لاک", "فون لاک") ->
                VoxGlobalNavigation.LOCK_SCREEN
            containsAny(n, "screenshot", "take screenshot", "capture screen", "اسکرین شاٹ") ->
                VoxGlobalNavigation.SCREENSHOT
            else -> null
        } ?: return null

        val risk = if (nav == VoxGlobalNavigation.LOCK_SCREEN) {
            VoxActionRisk.SENSITIVE
        } else {
            VoxActionRisk.STANDARD
        }
        return VoxParsedCommand(
            originalText = original,
            normalizedText = n,
            actionType = VoxActionType.NAVIGATE_GLOBAL,
            risk = risk,
            globalNavigation = nav
        )
    }

    private fun parseReadScreen(original: String, n: String): VoxParsedCommand? {
        if (containsAny(
                n, "read screen", "read the screen", "what is on screen", "what's on screen",
                "describe screen", "screen par kya hai", "screen sunao",
                "اسکرین پڑھو", "اسکرین سناؤ", "اسکرین پر کیا ہے", "اسکرین بتاؤ"
            )
        ) {
            return VoxParsedCommand(
                originalText = original,
                normalizedText = n,
                actionType = VoxActionType.UI_READ_SCREEN,
                risk = VoxActionRisk.READ_ONLY
            )
        }
        return null
    }

    private fun parseDeviceQuery(original: String, n: String): VoxParsedCommand? {
        return when {
            containsWordOrPhrase(n, "what time", "current time", "tell me the time", "time", "waqt", "baje", "وقت", "ٹائم", "بجے") &&
                !containsAny(n, "date and time", "time settings", "timer") ->
                VoxParsedCommand(original, n, VoxActionType.QUERY_TIME, VoxActionRisk.READ_ONLY)
            containsWordOrPhrase(n, "what date", "today's date", "todays date", "what day", "tareekh", "تاریخ") &&
                !containsAny(n, "date and time", "date settings") ->
                VoxParsedCommand(original, n, VoxActionType.QUERY_DATE, VoxActionRisk.READ_ONLY)
            containsWordOrPhrase(n, "battery", "charge", "بیٹری") &&
                !containsAny(n, "battery settings", "open battery", "battery optimization") ->
                VoxParsedCommand(original, n, VoxActionType.QUERY_BATTERY, VoxActionRisk.READ_ONLY)
            containsAny(n, "which app", "what app", "current app", "device status", "phone status") ->
                VoxParsedCommand(original, n, VoxActionType.QUERY_DEVICE_STATUS, VoxActionRisk.READ_ONLY)
            else -> null
        }
    }

    private fun parseScrollOrSwipe(
        original: String,
        n: String,
        context: VoxCommandContextSnapshot
    ): VoxParsedCommand? {
        val isSwipe = containsAny(n, "swipe", "سوائپ")
        val isScroll = containsAny(n, "scroll", "سکرول", "اسکرول", "page down", "page up") ||
            matchesAnyExact(
                n,
                "نیچے جاؤ", "اوپر جاؤ", "نیچے آؤ", "اوپر آؤ", "واپس اوپر آؤ", "واپس نیچے آؤ",
                "niche jao", "neeche jao", "upar jao",
                "upar aao", "wapas upar aao", "neeche aao", "niche aao", "wapas neeche aao"
            )
        if (!isSwipe && !isScroll) return null

        val direction = when {
            containsAny(n, "top", "beginning", "start", "اوپر سب سے") -> VoxScrollDirection.TOP
            containsAny(n, "bottom", "end", "نیچے سب سے") -> VoxScrollDirection.BOTTOM
            containsAny(n, "left", "بائیں") -> VoxScrollDirection.LEFT
            containsAny(n, "right", "دائیں") -> VoxScrollDirection.RIGHT
            containsAny(n, "up", "above", "upar", "اوپر") -> VoxScrollDirection.UP
            containsAny(n, "down", "below", "neeche", "niche", "نیچے") -> VoxScrollDirection.DOWN
            containsAny(n, "more", "again", "aur", "مزید") && context.lastScrollDirection != null ->
                context.lastScrollDirection
            else -> VoxScrollDirection.DOWN
        }
        val usedContext = containsAny(n, "more", "again", "aur", "مزید") && context.lastScrollDirection != null

        return VoxParsedCommand(
            originalText = original,
            normalizedText = n,
            actionType = if (isSwipe) VoxActionType.UI_SWIPE else VoxActionType.UI_SCROLL,
            risk = VoxActionRisk.STANDARD,
            scrollDirection = direction,
            usedContextPronoun = usedContext
        )
    }

    private fun parseTextEditAction(
        original: String,
        n: String,
        context: VoxCommandContextSnapshot,
        languageMode: VoxLanguageMode
    ): VoxParsedCommand? {
        when {
            matchesAnyExact(n, "select all", "sab select karo", "سب منتخب کرو") ->
                return VoxParsedCommand(original, n, VoxActionType.UI_SELECT_TEXT, VoxActionRisk.STANDARD)
            matchesAnyExact(n, "copy", "copy that", "copy it", "کاپی", "کاپی کرو") ->
                return VoxParsedCommand(original, n, VoxActionType.UI_COPY, VoxActionRisk.STANDARD)
            matchesAnyExact(n, "cut", "cut that", "cut it", "کٹ", "کٹ کرو") ->
                return VoxParsedCommand(original, n, VoxActionType.UI_CUT, VoxActionRisk.SENSITIVE)
            matchesAnyExact(n, "paste", "paste here", "paste it", "پیسٹ", "پیسٹ کرو") ->
                return VoxParsedCommand(original, n, VoxActionType.UI_PASTE, VoxActionRisk.SENSITIVE)
            matchesAnyExact(
                n, "clear text", "clear field", "clear it", "erase text", "delete text",
                "clear input", "saaf karo", "ٹیکسٹ صاف کرو", "صاف کرو"
            ) -> {
                val risk = if (isSensitiveField(context.lastTargetLabel)) {
                    VoxActionRisk.DESTRUCTIVE
                } else {
                    VoxActionRisk.SENSITIVE
                }
                return VoxParsedCommand(
                    originalText = original,
                    normalizedText = n,
                    actionType = VoxActionType.UI_CLEAR_TEXT,
                    risk = risk,
                    targetLabel = context.lastTargetLabel,
                    usedContextPronoun = n.contains("it")
                )
            }
        }

        // Explicit field clear: "clear search field", "search wali field clear kar do", "search فیلڈ صاف کرو".
        val clearFieldMatch = Regex("""^(?:clear|erase)\s+(.+?)\s+(?:field|box|input)$""").find(n)
            ?: Regex("""^(.+?)\s+(?:wali\s+|wala\s+)?(?:field|box|input)\s+(?:clear|saaf|khali)(?:\s+kar\s*do|\s+karo)?$""").find(n)
            ?: Regex("""^(.+?)\s+فیلڈ\s+(?:صاف|خالی)(?:\s+کرو|\s+کر\s*دو)?$""").find(n)
        if (clearFieldMatch != null) {
            val target = clearFieldMatch.groupValues[1].trim()
            if (target.isNotEmpty() && target != "text") {
                val risk = if (isSensitiveField(target)) {
                    VoxActionRisk.DESTRUCTIVE
                } else {
                    VoxActionRisk.SENSITIVE
                }
                return VoxParsedCommand(
                    originalText = original,
                    normalizedText = n,
                    actionType = VoxActionType.UI_CLEAR_TEXT,
                    risk = risk,
                    targetLabel = target
                )
            }
        }

        // Natural review-before-send phrasing (never auto-sends; always SENSITIVE).
        for (marker in REVIEW_BEFORE_SEND_MARKERS) {
            if (n.contains(marker)) {
                val beforeMarker = n.substringBefore(marker).trim()
                val extractedPayload = beforeMarker
                    .removePrefix("is text ko likho")
                    .removePrefix("ye text likho")
                    .removePrefix("likho ")
                    .removePrefix("type ")
                    .removePrefix("write ")
                    .trim()
                    .ifBlank { null }
                return VoxParsedCommand(
                    originalText = original,
                    normalizedText = n,
                    actionType = VoxActionType.UI_INPUT_TEXT,
                    risk = VoxActionRisk.SENSITIVE,
                    textPayload = extractedPayload,
                    targetLabel = context.lastTargetLabel,
                    reasonNote = "Review before sending requested; never auto-sends"
                )
            }
        }

        // Honest placeholder phrasing: "naya text likho" -> prompts for text rather than typing literally.
        if (matchesAnyExact(n, "naya text likho", "new text likho", "enter new text", "type new text", "نیا ٹیکسٹ لکھو")) {
            return VoxParsedCommand(
                originalText = original,
                normalizedText = n,
                actionType = VoxActionType.UI_INPUT_TEXT,
                risk = classifyInputRisk(context.lastTargetLabel, languageMode),
                textPayload = null,
                targetLabel = context.lastTargetLabel,
                reasonNote = "Prompted for new text payload"
            )
        }

        val appendPrefixes = listOf("append ", "add text ", "mazeed likho ")
        val inputPrefixes = listOf("type ", "write ", "enter ", "input ", "likho ", "لکھو ")
        val rawTrimmed = VoxLanguageNormalizer.stripPoliteAffixes(
            VoxLanguageNormalizer.stripWakePrefix(original.trim())
        )
        val rawLower = rawTrimmed.lowercase(Locale.ROOT)

        for (prefix in appendPrefixes) {
            if (rawLower.startsWith(prefix)) {
                val rest = rawTrimmed.substring(prefix.length).trim()
                if (rest.isEmpty()) continue
                val (rawPayload, target) = splitTextAndTarget(rest)
                val payload = VoxLanguageNormalizer.cleanPayloadText(rawPayload)
                if (payload.isEmpty()) continue
                val resolvedTarget = when {
                    target == null -> context.lastTargetLabel
                    target.lowercase(Locale.ROOT) in CONTEXT_PRONOUNS -> context.lastTargetLabel
                    else -> target
                }
                return VoxParsedCommand(
                    originalText = original,
                    normalizedText = n,
                    actionType = VoxActionType.UI_APPEND_TEXT,
                    risk = classifyInputRisk(resolvedTarget, languageMode),
                    textPayload = payload,
                    targetLabel = resolvedTarget,
                    usedContextPronoun = target != null && target.lowercase(Locale.ROOT) in CONTEXT_PRONOUNS
                )
            }
        }

        for (prefix in inputPrefixes) {
            if (rawLower.startsWith(prefix)) {
                val rest = rawTrimmed.substring(prefix.length).trim()
                if (rest.isEmpty()) continue
                val (payload, target) = splitTextAndTarget(rest)
                val resolvedTarget = when {
                    target == null -> null
                    target.lowercase(Locale.ROOT) in CONTEXT_PRONOUNS -> context.lastTargetLabel
                    else -> target
                }
                return VoxParsedCommand(
                    originalText = original,
                    normalizedText = n,
                    actionType = VoxActionType.UI_INPUT_TEXT,
                    risk = classifyInputRisk(resolvedTarget, languageMode),
                    textPayload = VoxLanguageNormalizer.cleanPayloadText(payload),
                    targetLabel = resolvedTarget,
                    usedContextPronoun = target != null && target.lowercase(Locale.ROOT) in CONTEXT_PRONOUNS
                )
            }
        }

        // Roman Urdu / Urdu SOV text entry: e.g. "search mein Ali likho", "سرچ میں علی لکھو"
        // Keep target short (no action verbs) so compound commands are never swallowed as one entry.
        val sovMatch = Regex(
            """^(.+?)\s+(?:mein|main|me|میں)\s+(.+?)\s+(?:likho|likh\s*do|type\s+karo|enter\s+karo|daalo|لکھو|لکھ\s*دو|ٹائپ\s*کرو)$""",
            RegexOption.IGNORE_CASE
        ).find(rawTrimmed.trimEnd('.', '۔', '!', '?').trim())
        if (sovMatch != null) {
            val rawTarget = sovMatch.groupValues[1].trim()
            val payload = VoxLanguageNormalizer.cleanPayloadText(sovMatch.groupValues[2].trim())
            val targetNorm = VoxLanguageNormalizer.normalizeForMatching(rawTarget)
            val targetWordCount = targetNorm.split(' ').count { it.isNotBlank() }
            val hasVerbNoise = containsAny(targetNorm, "kholo", "open", "band", "scroll", "click", "کھولو", "بند")
            if (targetWordCount in 1..3 && !hasVerbNoise && payload.isNotEmpty()) {
                val resolvedTarget = if (targetNorm in CONTEXT_PRONOUNS) context.lastTargetLabel else rawTarget
                return VoxParsedCommand(
                    originalText = original,
                    normalizedText = n,
                    actionType = VoxActionType.UI_INPUT_TEXT,
                    risk = classifyInputRisk(resolvedTarget, languageMode),
                    textPayload = payload,
                    targetLabel = resolvedTarget,
                    usedContextPronoun = targetNorm in CONTEXT_PRONOUNS
                )
            }
        }

        return null
    }

    private val REVIEW_BEFORE_SEND_MARKERS = listOf(
        "aur send karne se pehle mujhe dikhao",
        "aur bhejne se pehle mujhe dikhao",
        "and show me before sending",
        "show me before sending",
        "اور بھیجنے سے پہلے مجھے دکھاؤ"
    )

    private fun parseDialOrMessage(original: String, n: String): VoxParsedCommand? {
        if (n.startsWith("call ") || n.startsWith("dial ") || n.startsWith("phone ") ||
            n.contains("کال کرو") || n.contains("کال ملاؤ") || n.contains("call karo") || n.contains("phone karo")
        ) {
            val matcher = PHONE_PATTERN.matcher(n)
            if (matcher.find()) {
                val digits = matcher.group(1)?.replace(Regex("[\\s\\-]"), "").orEmpty()
                if (digits.length >= 3) {
                    return VoxParsedCommand(
                        originalText = original,
                        normalizedText = n,
                        actionType = VoxActionType.DIAL_NUMBER,
                        risk = VoxActionRisk.SENSITIVE,
                        phoneNumber = digits,
                        reasonNote = "Opens dialer only; user confirms placing call"
                    )
                }
            }
        }

        val messagePrefixes = listOf("send message to ", "message ", "text ", "sms ", "پیغام بھیجو ", "میسج کرو ", "msg ")
        for (prefix in messagePrefixes) {
            if (n.startsWith(prefix)) {
                val rest = n.removePrefix(prefix).trim()
                val matcher = PHONE_PATTERN.matcher(rest)
                if (matcher.find()) {
                    val digits = matcher.group(1)?.replace(Regex("[\\s\\-]"), "").orEmpty()
                    if (digits.length >= 3) {
                        val afterNumber = rest.substring(matcher.end()).trim()
                        val body = afterNumber
                            .removePrefix("saying ")
                            .removePrefix("that ")
                            .removePrefix("message ")
                            .trim()
                            .ifBlank { null }
                        return VoxParsedCommand(
                            originalText = original,
                            normalizedText = n,
                            actionType = VoxActionType.COMPOSE_MESSAGE,
                            risk = VoxActionRisk.SENSITIVE,
                            phoneNumber = digits,
                            messageBody = body,
                            reasonNote = "Opens SMS composer only; user confirms sending"
                        )
                    }
                }
            }
        }
        return null
    }

    private fun parseSystemSettings(original: String, n: String): VoxParsedCommand? {
        val target = when {
            containsWordOrPhrase(n, "wi-fi", "wifi", "wireless", "وائی فائی") -> VoxSystemSettingTarget.WIFI
            containsWordOrPhrase(n, "bluetooth", "بلوٹوتھ") -> VoxSystemSettingTarget.BLUETOOTH
            containsAny(n, "internet settings", "mobile data", "network settings", "cellular", "انٹرنیٹ") ->
                VoxSystemSettingTarget.INTERNET
            containsWordOrPhrase(n, "accessibility", "اکسیسبیلٹی", "رسائی") -> VoxSystemSettingTarget.ACCESSIBILITY
            containsAny(n, "airplane mode", "flight mode", "ایئرپلین") -> VoxSystemSettingTarget.AIRPLANE
            containsWordOrPhrase(n, "do not disturb", "dnd settings", "dnd") -> VoxSystemSettingTarget.DND
            containsAny(n, "location settings", "gps settings", "open location") -> VoxSystemSettingTarget.LOCATION
            containsAny(n, "display settings", "brightness settings", "screen settings", "open display") ->
                VoxSystemSettingTarget.DISPLAY
            containsAny(n, "sound settings", "audio settings", "open sound") -> VoxSystemSettingTarget.SOUND
            containsAny(n, "battery settings", "battery optimization", "open battery") -> VoxSystemSettingTarget.BATTERY
            containsWordOrPhrase(n, "storage settings", "open storage", "storage") -> VoxSystemSettingTarget.STORAGE
            containsAny(n, "date and time", "date settings", "time settings") -> VoxSystemSettingTarget.DATE_TIME
            containsAny(n, "security settings", "lock settings", "open security") -> VoxSystemSettingTarget.SECURITY
            containsAny(n, "apps settings", "app settings", "manage apps", "installed apps") -> VoxSystemSettingTarget.APPS
            matchesAnyExact(
                n,
                "open settings", "settings", "system settings", "device settings",
                "settings mein jao", "settings kholo", "go to settings",
                "سیٹنگز", "سیٹنگز کھولو", "سیٹنگز میں جاؤ"
            ) ->
                VoxSystemSettingTarget.GENERAL
            else -> null
        } ?: return null

        return VoxParsedCommand(
            originalText = original,
            normalizedText = n,
            actionType = VoxActionType.SYSTEM_SETTINGS,
            risk = VoxActionRisk.SENSITIVE,
            settingTarget = target
        )
    }

    private fun parseUiPointerAction(
        original: String,
        n: String,
        context: VoxCommandContextSnapshot
    ): VoxParsedCommand? {
        val longPressPrefixes = listOf("long press ", "press and hold ", "hold ")
        for (prefix in longPressPrefixes) {
            if (n.startsWith(prefix)) {
                val rawTarget = n.removePrefix(prefix).removePrefix("on ").removePrefix("the ").trim()
                val (target, fromContext) = resolveTarget(rawTarget, context)
                if (!target.isNullOrBlank()) {
                    return VoxParsedCommand(
                        originalText = original,
                        normalizedText = n,
                        actionType = VoxActionType.UI_LONG_PRESS,
                        risk = classifyUiTargetRisk(target),
                        targetLabel = target,
                        usedContextPronoun = fromContext
                    )
                }
            }
        }

        val focusPrefixes = listOf("focus on ", "focus ", "move to ", "go to field ")
        for (prefix in focusPrefixes) {
            if (n.startsWith(prefix)) {
                val rawTarget = n.removePrefix(prefix).removePrefix("the ").trim()
                val (target, fromContext) = resolveTarget(rawTarget, context)
                if (!target.isNullOrBlank()) {
                    return VoxParsedCommand(
                        originalText = original,
                        normalizedText = n,
                        actionType = VoxActionType.UI_FOCUS,
                        risk = VoxActionRisk.STANDARD,
                        targetLabel = target,
                        usedContextPronoun = fromContext
                    )
                }
            }
        }

        val clickPrefixes = listOf(
            "click on ", "click ", "tap on ", "tap ", "press on ", "press ",
            "select ", "choose ", "hit ", "activate ", "دبائیں ", "کلک "
        )
        for (prefix in clickPrefixes) {
            if (n.startsWith(prefix)) {
                val rawTarget = n.removePrefix(prefix).removePrefix("the ").trim()
                val (target, fromContext) = resolveTarget(rawTarget, context)
                if (!target.isNullOrBlank()) {
                    return VoxParsedCommand(
                        originalText = original,
                        normalizedText = n,
                        actionType = VoxActionType.UI_CLICK,
                        risk = classifyUiTargetRisk(target),
                        targetLabel = target,
                        usedContextPronoun = fromContext
                    )
                }
            }
        }

        // Roman Urdu suffix pattern: "<label> par click karo" / "<label> dabao"
        val urClickSuffixes = listOf(" par click karo", " pe click karo", " par click", " dabao", " دباؤ", " پر کلک کرو")
        for (suffix in urClickSuffixes) {
            if (n.endsWith(suffix)) {
                val rawTarget = n.removeSuffix(suffix).trim()
                val (target, fromContext) = resolveTarget(rawTarget, context)
                if (!target.isNullOrBlank()) {
                    return VoxParsedCommand(
                        originalText = original,
                        normalizedText = n,
                        actionType = VoxActionType.UI_CLICK,
                        risk = classifyUiTargetRisk(target),
                        targetLabel = target,
                        usedContextPronoun = fromContext
                    )
                }
            }
        }

        return null
    }

    private fun parseOpenApp(original: String, n: String): VoxParsedCommand? {
        val prefixes = listOf("open ", "launch ", "start ", "open app ", "switch to ", "کھولو ", "چلاؤ ", "اوپن ")
        for (prefix in prefixes) {
            if (n.startsWith(prefix)) {
                val query = stripLeadingPossessives(
                    n.removePrefix(prefix).removePrefix("the ").removeSuffix(" app").trim()
                )
                if (query.isNotEmpty() && query !in CONTEXT_PRONOUNS) {
                    return VoxParsedCommand(
                        originalText = original,
                        normalizedText = n,
                        actionType = VoxActionType.OPEN_APP,
                        risk = VoxActionRisk.STANDARD,
                        appQuery = query
                    )
                }
            }
        }
        val urSuffixes = listOf(" kholo", " open karo", " mein jao", " کھولو", " اوپن کرو", " چلاؤ", " میں جاؤ")
        for (suffix in urSuffixes) {
            if (n.endsWith(suffix)) {
                val query = stripLeadingPossessives(n.removeSuffix(suffix).trim())
                if (query.isNotEmpty() && query !in CONTEXT_PRONOUNS) {
                    return VoxParsedCommand(
                        originalText = original,
                        normalizedText = n,
                        actionType = VoxActionType.OPEN_APP,
                        risk = VoxActionRisk.STANDARD,
                        appQuery = query
                    )
                }
            }
        }
        return null
    }

    private fun stripLeadingPossessives(raw: String): String {
        val possessives = listOf("mera ", "meri ", "mere ", "my ", "apna ", "apni ", "میرا ", "میری ", "میرے ", "اپنا ", "اپنی ")
        var current = raw.trim()
        for (p in possessives) {
            if (current.startsWith(p)) {
                current = current.removePrefix(p).trim()
                break
            }
        }
        return current
    }

    fun classifyUiTargetRisk(targetLabel: String?): VoxActionRisk {
        if (targetLabel.isNullOrBlank()) return VoxActionRisk.SENSITIVE
        val norm = VoxLanguageNormalizer.normalizeForMatching(targetLabel)
        if (DESTRUCTIVE_TERMS.any { norm.contains(it) }) return VoxActionRisk.DESTRUCTIVE
        if (SENSITIVE_COMMIT_TERMS.any { norm.contains(it) }) return VoxActionRisk.SENSITIVE
        if (SENSITIVE_FIELD_TERMS.any { norm.contains(it) }) return VoxActionRisk.SENSITIVE
        return VoxActionRisk.STANDARD
    }

    private fun classifyInputRisk(targetLabel: String?, @Suppress("UNUSED_PARAMETER") mode: VoxLanguageMode): VoxActionRisk {
        return if (isSensitiveField(targetLabel)) VoxActionRisk.SENSITIVE else VoxActionRisk.STANDARD
    }

    private fun isSensitiveField(targetLabel: String?): Boolean {
        if (targetLabel.isNullOrBlank()) return false
        val norm = VoxLanguageNormalizer.normalizeForMatching(targetLabel)
        return SENSITIVE_FIELD_TERMS.any { norm.contains(it) }
    }

    private fun resolveTarget(rawTarget: String, context: VoxCommandContextSnapshot): Pair<String?, Boolean> {
        val cleaned = rawTarget.trim()
        if (cleaned in CONTEXT_PRONOUNS) {
            return context.lastTargetLabel to true
        }
        return cleaned to false
    }

    private fun splitTextAndTarget(input: String): Pair<String, String?> {
        val lower = input.lowercase(Locale.ROOT)
        val markers = listOf(" into ", " in ", " inside ", " mein ", " میں ")
        for (marker in markers) {
            val idx = lower.lastIndexOf(marker)
            if (idx > 0 && idx + marker.length < input.length) {
                val payload = input.substring(0, idx).trim()
                val target = input.substring(idx + marker.length).trim()
                if (payload.isNotEmpty() && target.isNotEmpty()) {
                    return payload to target
                }
            }
        }
        return input to null
    }

    private fun parseTime(n: String): Pair<Int, Int> {
        val matcher = TIME_PATTERN.matcher(n)
        if (!matcher.find()) return 7 to 0
        val rawHour = matcher.group(1)?.toIntOrNull() ?: 7
        val rawMin = matcher.group(2)?.toIntOrNull() ?: 0
        val amPm = matcher.group(3)?.lowercase(Locale.ROOT)
        val hour = when {
            amPm != null && amPm.startsWith("p") && rawHour < 12 -> rawHour + 12
            amPm != null && amPm.startsWith("a") && rawHour == 12 -> 0
            else -> rawHour.coerceIn(0, 23)
        }
        return hour to rawMin.coerceIn(0, 59)
    }

    private fun parseDurationSeconds(n: String): Int {
        val matcher = DURATION_PATTERN.matcher(n)
        if (!matcher.find()) return 60
        val value = matcher.group(1)?.toIntOrNull()?.coerceIn(1, 3600) ?: 1
        val unit = matcher.group(2)?.lowercase(Locale.ROOT).orEmpty()
        return when {
            unit.startsWith("h") || unit.startsWith("ghant") || unit.contains("گھنٹ") -> value * 3600
            unit.startsWith("s") || unit.contains("سیکنڈ") -> value
            else -> value * 60
        }
    }

    private fun hasNumber(n: String): Boolean = n.any { it.isDigit() }

    private fun containsAny(haystack: String, vararg needles: String): Boolean =
        needles.any { haystack.contains(it) }

    /**
     * Matches pure ASCII words/phrases on ASCII word boundaries so e.g. "time"
     * does not hijack "bedtime" or "timeline", while Urdu/non-ASCII phrases use
     * direct substring matching.
     */
    private fun containsWordOrPhrase(haystack: String, vararg needles: String): Boolean =
        needles.any { needle ->
            if (needle.all { it.code < 128 }) {
                var fromIndex = 0
                while (true) {
                    val idx = haystack.indexOf(needle, fromIndex)
                    if (idx < 0) return@any false
                    val leftOk = idx == 0 || !isAsciiWordChar(haystack[idx - 1])
                    val endIdx = idx + needle.length
                    val rightOk = endIdx >= haystack.length || !isAsciiWordChar(haystack[endIdx])
                    if (leftOk && rightOk) return@any true
                    fromIndex = idx + 1
                }
                false
            } else {
                haystack.contains(needle)
            }
        }

    private fun isAsciiWordChar(ch: Char): Boolean =
        (ch in 'a'..'z') || (ch in 'A'..'Z') || (ch in '0'..'9') || ch == '_'

    private fun matchesAnyExact(value: String, vararg candidates: String): Boolean =
        candidates.any { value == it }
}
