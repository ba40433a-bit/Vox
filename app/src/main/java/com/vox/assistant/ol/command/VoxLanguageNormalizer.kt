package com.vox.assistant.ol.command

import java.util.Locale

/**
 * Deterministic, zero-dependency offline normalizer for English, Roman Urdu,
 * and Urdu script utterances.
 *
 * Handles:
 * - Arabic/Urdu character canonicalization (ي->ی, ك->ک, ة->ہ, diacritics/tatweel removal).
 * - Urdu and Arabic-Indic digit conversion (۰-۹, ٠-٩ -> 0-9).
 * - Polite filler and wake-phrase stripping.
 * - Strict, low-false-positive recognition of session termination ("Off Vox", etc.).
 * - Confirmation / cancellation phrase detection.
 */
object VoxLanguageNormalizer {

    private val WAKE_PREFIXES = listOf(
        "hey vox", "hey box", "hey fox", "a vox",
        "ہے واکس", "واکس"
    )

    private val POLITE_PREFIXES = listOf(
        "please ", "kindly ", "could you ", "can you ", "would you ",
        "just ", "zara ", "meharbani karke ", "meharbani ", "plz ",
        "براہ کرم ", "براہ مہربانی ", "ذرا ", "مہربانی کر کے "
    )

    private val POLITE_SUFFIXES = listOf(
        " please", " kindly", " zara", " shukriya", " thanks", " thank you",
        " براہ کرم", " شکریہ"
    )

    /**
     * Exact anchored session-stop phrases. Carefully avoids matching unrelated
     * commands such as "turn off wifi", "turn off flashlight", or "stop music".
     */
    private val SESSION_STOP_PHRASES = setOf(
        "off vox",
        "vox off",
        "stop vox",
        "vox stop",
        "turn off vox",
        "shut down vox",
        "shutdown vox",
        "close vox",
        "exit vox",
        "end vox",
        "end vox session",
        "stop listening",
        "stop session",
        "end session",
        "exit session",
        "quit listening",
        "goodbye vox",
        "bye vox",
        "sleep vox",
        "vox sleep",
        "vox band",
        "vox band karo",
        "band karo vox",
        "band ho jao vox",
        "sunna band karo",
        "bas vox",
        "آف واکس",
        "اف واکس",
        "واکس آف",
        "واکس اف",
        "واکس بند",
        "واکس بند کرو",
        "بند کرو واکس",
        "بس واکس",
        "ہو گیا واکس",
        "واکس روکو",
        "سننا بند کرو",
        "سیشن بند کرو",
        "سیشن ختم کرو"
    )

    private val CONFIRM_PHRASES = setOf(
        "yes", "confirm", "yes confirm", "proceed", "go ahead", "do it", "okay confirm",
        "ok confirm", "haan", "han", "ji", "ji haan", "theek hai", "kar do",
        "ہاں", "جی", "جی ہاں", "تصدیق", "تصدیق کرو", "ٹھیک", "ٹھیک ہے", "آگے بڑھو", "اگے بڑھو", "کر دو"
    )

    private val CANCEL_PHRASES = setOf(
        "no", "cancel", "abort", "never mind", "nevermind", "dont", "don't",
        "do not", "stop that", "nahi", "na", "rehne do", "mansookh", "cancel karo",
        "نہیں", "نہ", "کینسل", "منسوخ", "منسوخ کرو", "رہنے دو", "مت کرو"
    )

    fun normalizeForMatching(raw: String): String {
        val folded = foldCharactersAndDigits(raw)
        val cleaned = collapseWhitespace(stripEdgePunctuation(folded))
        return cleaned.lowercase(Locale.ROOT)
    }

    fun normalizeCommandText(raw: String): String {
        var text = normalizeForMatching(raw)
        text = stripWakePrefix(text)
        text = stripPoliteAffixes(text)
        return collapseWhitespace(text)
    }

    /**
     * Preserves original casing inside user-authored text payloads (e.g. "type Hello World")
     * while stripping surrounding whitespace and edge quotes.
     */
    fun cleanPayloadText(raw: String): String {
        var trimmed = raw.trim()
        if ((trimmed.startsWith('"') && trimmed.endsWith('"')) ||
            (trimmed.startsWith('\'') && trimmed.endsWith('\''))
        ) {
            if (trimmed.length >= 2) {
                trimmed = trimmed.substring(1, trimmed.length - 1).trim()
            }
        }
        return trimmed
    }

    /**
     * Returns true ONLY when the utterance explicitly asks to stop the Vox
     * continuous command session (e.g., "Off Vox", "واکس بند کرو").
     */
    fun isSessionStopPhrase(raw: String): Boolean {
        val normalized = stripPoliteAffixes(normalizeForMatching(raw))
        if (normalized.isEmpty()) return false
        if (normalized in SESSION_STOP_PHRASES) return true
        // Allow optional trailing wake address such as "stop listening vox".
        val trimmed = normalized
            .removeSuffix(" vox")
            .removeSuffix(" واکس")
            .trim()
        if (trimmed != normalized && trimmed in SESSION_STOP_PHRASES) return true
        return false
    }

    fun isConfirmationPhrase(raw: String): Boolean {
        val normalized = stripPoliteAffixes(stripWakePrefix(normalizeForMatching(raw)))
        return normalized in CONFIRM_PHRASES
    }

    fun isCancellationPhrase(raw: String): Boolean {
        val normalized = stripPoliteAffixes(stripWakePrefix(normalizeForMatching(raw)))
        return normalized in CANCEL_PHRASES
    }

    fun stripWakePrefix(normalized: String): String {
        var text = normalized.trim()
        for (prefix in WAKE_PREFIXES) {
            if (text == prefix) return ""
            if (text.startsWith(prefix)) {
                val boundaryIdx = prefix.length
                if (boundaryIdx < text.length) {
                    val next = text[boundaryIdx]
                    if (next.isWhitespace() || isWakeSeparator(next)) {
                        text = text.substring(boundaryIdx).trimStart { it.isWhitespace() || isWakeSeparator(it) }
                        break
                    }
                }
            }
        }
        return stripEdgePunctuation(text)
    }

    /**
     * Strips any leading wake prefix (case-insensitive) plus following separators
     * while preserving original casing of the command or text payload.
     */
    fun stripWakePrefixPreservingCase(
        raw: String,
        extraPrefixes: List<String> = emptyList()
    ): String {
        val text = raw.trim()
        if (text.isEmpty()) return ""
        val lower = text.lowercase(Locale.ROOT)
        val candidates = LinkedHashSet<String>(WAKE_PREFIXES.size + extraPrefixes.size).apply {
            addAll(extraPrefixes.map { it.trim().lowercase(Locale.ROOT) }.filter { it.isNotEmpty() })
            addAll(WAKE_PREFIXES)
        }
        for (prefix in candidates) {
            if (lower == prefix) return ""
            if (lower.startsWith(prefix)) {
                val boundaryIdx = prefix.length
                if (boundaryIdx < text.length) {
                    val next = text[boundaryIdx]
                    if (next.isWhitespace() || isWakeSeparator(next)) {
                        return text.substring(boundaryIdx)
                            .trimStart { it.isWhitespace() || isWakeSeparator(it) }
                    }
                }
            }
        }
        return text
    }

    private fun isWakeSeparator(ch: Char): Boolean {
        return ch == ',' || ch == '،' || ch == ':' || ch == ';' || ch == '؛' ||
            ch == '-' || ch == '—' || ch == '.' || ch == '۔' || ch == '!'
    }

    fun stripPoliteAffixes(normalized: String): String {
        var text = normalized.trim()
        var changed = true
        while (changed && text.isNotEmpty()) {
            changed = false
            for (prefix in POLITE_PREFIXES) {
                if (text.startsWith(prefix)) {
                    text = text.substring(prefix.length).trim()
                    changed = true
                    break
                }
            }
            for (suffix in POLITE_SUFFIXES) {
                if (text.endsWith(suffix)) {
                    text = text.substring(0, text.length - suffix.length).trim()
                    changed = true
                    break
                }
            }
        }
        return text
    }

    fun foldCharactersAndDigits(input: String): String {
        val sb = StringBuilder(input.length)
        for (ch in input) {
            when (ch) {
                // Urdu / Arabic letter canonicalization
                '\u064A', '\u0649' -> sb.append('\u06CC') // ي / ى -> ی
                '\u0643' -> sb.append('\u06A9') // ك -> ک
                '\u0629' -> sb.append('\u06C1') // ة -> ہ
                '\u0623', '\u0625', '\u0622' -> sb.append('\u0627') // أ إ آ -> ا
                // Tatweel and common harakat/diacritics
                '\u0640' -> Unit
                in '\u064B'..'\u065F', '\u0670' -> Unit
                // Eastern Arabic-Indic digits (٠-٩)
                in '\u0660'..'\u0669' -> sb.append(('0'.code + (ch.code - '\u0660'.code)).toChar())
                // Extended Arabic-Indic / Urdu digits (۰-۹)
                in '\u06F0'..'\u06F9' -> sb.append(('0'.code + (ch.code - '\u06F0'.code)).toChar())
                // Zero-width joiners/marks -> space
                '\u200C', '\u200D', '\u200E', '\u200F' -> sb.append(' ')
                // Normalize punctuation separators while keeping colons for times (7:30) and + for phones
                ',', '،', '۔', '!', '?', '؟', ';', '؛' -> sb.append(' ')
                else -> sb.append(ch)
            }
        }
        return sb.toString()
    }

    private fun stripEdgePunctuation(input: String): String {
        var start = 0
        var end = input.length
        while (start < end && isEdgeNoise(input[start])) start++
        while (end > start && isEdgeNoise(input[end - 1])) end--
        return if (start == 0 && end == input.length) input else input.substring(start, end)
    }

    private fun isEdgeNoise(ch: Char): Boolean {
        return ch.isWhitespace() || ch == '.' || ch == ',' || ch == '!' || ch == '?' ||
            ch == '۔' || ch == '،' || ch == '؟' || ch == '"' || ch == '\'' || ch == '-'
    }

    private fun collapseWhitespace(input: String): String {
        val sb = StringBuilder(input.length)
        var lastWasSpace = true
        for (ch in input) {
            if (ch.isWhitespace()) {
                if (!lastWasSpace) {
                    sb.append(' ')
                    lastWasSpace = true
                }
            } else {
                sb.append(ch)
                lastWasSpace = false
            }
        }
        if (sb.isNotEmpty() && sb[sb.length - 1] == ' ') {
            sb.setLength(sb.length - 1)
        }
        return sb.toString()
    }
}
