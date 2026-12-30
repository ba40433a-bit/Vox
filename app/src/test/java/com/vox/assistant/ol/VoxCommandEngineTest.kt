package com.vox.assistant.ol

import com.vox.assistant.ol.command.VoxActionRisk
import com.vox.assistant.ol.command.VoxActionType
import com.vox.assistant.ol.command.VoxCommandParser
import com.vox.assistant.ol.command.VoxContextResolver
import com.vox.assistant.ol.command.VoxGlobalNavigation
import com.vox.assistant.ol.command.VoxLanguageNormalizer
import com.vox.assistant.ol.command.VoxMediaAction
import com.vox.assistant.ol.command.VoxScrollDirection
import com.vox.assistant.ol.command.VoxSystemSettingTarget
import com.vox.assistant.ol.command.VoxVolumeAction
import com.vox.assistant.ol.command.VoxVolumeStream
import com.vox.assistant.ol.data.OfflineLanguageOption
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Focused JVM unit tests for offline Urdu/English command normalization,
 * general intent/entity parsing, risk classification, context resolution,
 * and pending confirmation expiry. (Authored; NOT executed in this phase.)
 */
class VoxCommandEngineTest {

    @Test
    fun session_stop_phrases_match_strictly_without_false_positives() {
        assertTrue(VoxLanguageNormalizer.isSessionStopPhrase("Off Vox"))
        assertTrue(VoxLanguageNormalizer.isSessionStopPhrase("vox off!"))
        assertTrue(VoxLanguageNormalizer.isSessionStopPhrase("please stop vox"))
        assertTrue(VoxLanguageNormalizer.isSessionStopPhrase("واکس بند کرو"))
        assertTrue(VoxLanguageNormalizer.isSessionStopPhrase("آف واکس"))

        assertFalse(VoxLanguageNormalizer.isSessionStopPhrase("turn off wifi"))
        assertFalse(VoxLanguageNormalizer.isSessionStopPhrase("turn off flashlight"))
        assertFalse(VoxLanguageNormalizer.isSessionStopPhrase("stop music"))
        assertFalse(VoxLanguageNormalizer.isSessionStopPhrase("turn off bluetooth"))
    }

    @Test
    fun urdu_and_arabic_normalization_folds_digits_and_letters() {
        val folded = VoxLanguageNormalizer.foldCharactersAndDigits("كلام يہ ۷:۳۰")
        assertTrue(folded.contains("7:30"))
        assertTrue(folded.contains('\u06A9'))
        assertTrue(folded.contains('\u06CC'))
        assertEquals("ur-en", OfflineLanguageOption.URDU_ENGLISH.localeTag)
        assertEquals(listOf("ur-PK", "en-US"), OfflineLanguageOption.URDU_ENGLISH.supportedLocaleTags)
    }

    @Test
    fun parser_handles_general_app_navigation_media_volume_and_ui_actions() {
        val openApp = VoxCommandParser.parse("open calculator")
        assertEquals(VoxActionType.OPEN_APP, openApp.actionType)
        assertEquals("calculator", openApp.appQuery)

        val click = VoxCommandParser.parse("tap Send Message button")
        assertEquals(VoxActionType.UI_CLICK, click.actionType)
        assertEquals("send message button", click.targetLabel)
        assertEquals(VoxActionRisk.SENSITIVE, click.risk)

        val destructive = VoxCommandParser.parse("click delete account")
        assertEquals(VoxActionType.UI_CLICK, destructive.actionType)
        assertEquals(VoxActionRisk.DESTRUCTIVE, destructive.risk)
        assertTrue(destructive.requiresExplicitConfirmation)

        val input = VoxCommandParser.parse("type Hello World in search")
        assertEquals(VoxActionType.UI_INPUT_TEXT, input.actionType)
        assertEquals("Hello World", input.textPayload)
        assertEquals("search", input.targetLabel)

        val passwordInput = VoxCommandParser.parse("type 1234 in password")
        assertEquals(VoxActionRisk.SENSITIVE, passwordInput.risk)

        val back = VoxCommandParser.parse("go back")
        assertEquals(VoxActionType.NAVIGATE_GLOBAL, back.actionType)
        assertEquals(VoxGlobalNavigation.BACK, back.globalNavigation)

        val media = VoxCommandParser.parse("next song")
        assertEquals(VoxActionType.MEDIA_CONTROL, media.actionType)
        assertEquals(VoxMediaAction.NEXT, media.mediaAction)

        val vol = VoxCommandParser.parse("set alarm volume to 40 percent")
        assertEquals(VoxActionType.VOLUME_ADJUST, vol.actionType)
        assertEquals(VoxVolumeStream.ALARM, vol.volumeStream)
        assertEquals(VoxVolumeAction.SET_PERCENT, vol.volumeAction)
        assertEquals(40, vol.numericValue)

        val wifi = VoxCommandParser.parse("open wifi")
        assertEquals(VoxActionType.SYSTEM_SETTINGS, wifi.actionType)
        assertEquals(VoxSystemSettingTarget.WIFI, wifi.settingTarget)
        assertEquals(VoxActionRisk.SENSITIVE, wifi.risk)

        val dial = VoxCommandParser.parse("call 0300 1234567")
        assertEquals(VoxActionType.DIAL_NUMBER, dial.actionType)
        assertEquals("03001234567", dial.phoneNumber)
        assertEquals(VoxActionRisk.SENSITIVE, dial.risk)

        val sms = VoxCommandParser.parse("text 03001234567 saying on my way")
        assertEquals(VoxActionType.COMPOSE_MESSAGE, sms.actionType)
        assertEquals("03001234567", sms.phoneNumber)
        assertEquals("on my way", sms.messageBody)
        assertEquals(VoxActionRisk.SENSITIVE, sms.risk)
    }

    @Test
    fun context_resolver_tracks_pronouns_clears_on_app_change_and_expires_confirmations() {
        var now = 1_000L
        val resolver = VoxContextResolver(confirmationTtlMs = 5_000L, clockMs = { now })

        val scrollDown = VoxCommandParser.parse("scroll down")
        resolver.recordExecutedCommand(scrollDown)
        val scrollMore = VoxCommandParser.parse("scroll more", context = resolver.snapshot())
        assertEquals(VoxScrollDirection.DOWN, scrollMore.scrollDirection)
        assertTrue(scrollMore.usedContextPronoun)

        val click = VoxCommandParser.parse("click Settings")
        resolver.recordExecutedCommand(click)
        assertEquals("settings", resolver.snapshot().lastTargetLabel)

        // Switching foreground apps must clear stale element target labels.
        resolver.updateForegroundApp("com.example.other")
        assertNull(resolver.snapshot().lastTargetLabel)

        // Single-use confirmation expires cleanly.
        val staged = resolver.stagePendingConfirmation(click, "Confirm action")
        assertNotNull(staged.nonce)
        assertTrue(resolver.snapshot().hasPendingConfirmation)
        now += 6_000L
        assertFalse(resolver.snapshot().hasPendingConfirmation)
        assertNull(resolver.consumePendingConfirmation())

        resolver.recordExecutedCommand(click)
        resolver.clear()
        assertNull(resolver.snapshot().lastCommand)
        assertNull(resolver.snapshot().activeForegroundPackage)
    }

    @Test
    fun parser_handles_expanded_urdu_and_roman_urdu_commands() {
        assertTrue(VoxLanguageNormalizer.isSessionStopPhrase("bas vox"))
        assertTrue(VoxLanguageNormalizer.isSessionStopPhrase("بس واکس"))
        assertTrue(VoxLanguageNormalizer.isSessionStopPhrase("ہو گیا واکس"))

        val volUp = VoxCommandParser.parse("آواز تیز کرو")
        assertEquals(VoxActionType.VOLUME_ADJUST, volUp.actionType)
        assertEquals(VoxVolumeAction.RAISE, volUp.volumeAction)

        val volDown = VoxCommandParser.parse("آواز آہستہ کرو")
        assertEquals(VoxActionType.VOLUME_ADJUST, volDown.actionType)
        assertEquals(VoxVolumeAction.LOWER, volDown.volumeAction)

        val back = VoxCommandParser.parse("واپس جاؤ")
        assertEquals(VoxActionType.NAVIGATE_GLOBAL, back.actionType)
        assertEquals(VoxGlobalNavigation.BACK, back.globalNavigation)

        val scrollDown = VoxCommandParser.parse("نیچے جاؤ")
        assertEquals(VoxActionType.UI_SCROLL, scrollDown.actionType)
        assertEquals(VoxScrollDirection.DOWN, scrollDown.scrollDirection)

        val readScreen = VoxCommandParser.parse("اسکرین سناؤ")
        assertEquals(VoxActionType.UI_READ_SCREEN, readScreen.actionType)

        val queryTime = VoxCommandParser.parse("کتنے بجے ہیں")
        assertEquals(VoxActionType.QUERY_TIME, queryTime.actionType)

        val dialUr = VoxCommandParser.parse("0300 1234567 پر کال ملاؤ")
        assertEquals(VoxActionType.DIAL_NUMBER, dialUr.actionType)
        assertEquals("03001234567", dialUr.phoneNumber)

        val msgUr = VoxCommandParser.parse("پیغام بھیجو 03001234567 سلام")
        assertEquals(VoxActionType.COMPOSE_MESSAGE, msgUr.actionType)
        assertEquals("03001234567", msgUr.phoneNumber)

        val openAppUr = VoxCommandParser.parse("یوٹیوب چلاؤ")
        assertEquals(VoxActionType.OPEN_APP, openAppUr.actionType)
        assertEquals("یوٹیوب", openAppUr.appQuery)

        val mediaPlay = VoxCommandParser.parse("چلاؤ")
        assertEquals(VoxActionType.MEDIA_CONTROL, mediaPlay.actionType)
        assertEquals(VoxMediaAction.PLAY, mediaPlay.mediaAction)
    }

    @Test
    fun parser_prevents_substring_hijacking_and_supports_urdu_field_markers() {
        // Explicit text input must never be hijacked by keyword-based intents.
        val typeTorch = VoxCommandParser.parse("type turn on torch")
        assertEquals(VoxActionType.UI_INPUT_TEXT, typeTorch.actionType)
        assertEquals("turn on torch", typeTorch.textPayload)

        val typeAlarm = VoxCommandParser.parse("type set alarm for 7")
        assertEquals(VoxActionType.UI_INPUT_TEXT, typeAlarm.actionType)
        assertEquals("set alarm for 7", typeAlarm.textPayload)

        val typeBattery = VoxCommandParser.parse("type battery is low")
        assertEquals(VoxActionType.UI_INPUT_TEXT, typeBattery.actionType)
        assertEquals("battery is low", typeBattery.textPayload)

        val typeTime = VoxCommandParser.parse("type what time is it")
        assertEquals(VoxActionType.UI_INPUT_TEXT, typeTime.actionType)
        assertEquals("what time is it", typeTime.textPayload)

        // Roman Urdu and Urdu script field markers.
        val romanUrduField = VoxCommandParser.parse("type Salam mein Search")
        assertEquals(VoxActionType.UI_INPUT_TEXT, romanUrduField.actionType)
        assertEquals("Salam", romanUrduField.textPayload)
        assertEquals("Search", romanUrduField.targetLabel)

        val urduField = VoxCommandParser.parse("لکھو سلام میں تلاش")
        assertEquals(VoxActionType.UI_INPUT_TEXT, urduField.actionType)
        assertEquals("سلام", urduField.textPayload)
        assertEquals("تلاش", urduField.targetLabel)

        // Explicit UI clicks must not be hijacked by system settings or device queries.
        val clickWifi = VoxCommandParser.parse("click wifi")
        assertEquals(VoxActionType.UI_CLICK, clickWifi.actionType)
        assertEquals("wifi", clickWifi.targetLabel)

        val tapBluetooth = VoxCommandParser.parse("tap bluetooth")
        assertEquals(VoxActionType.UI_CLICK, tapBluetooth.actionType)
        assertEquals("bluetooth", tapBluetooth.targetLabel)

        val clickStorage = VoxCommandParser.parse("click storage")
        assertEquals(VoxActionType.UI_CLICK, clickStorage.actionType)
        assertEquals("storage", clickStorage.targetLabel)

        val tapBattery = VoxCommandParser.parse("tap battery")
        assertEquals(VoxActionType.UI_CLICK, tapBattery.actionType)
        assertEquals("battery", tapBattery.targetLabel)

        val clickTime = VoxCommandParser.parse("click time")
        assertEquals(VoxActionType.UI_CLICK, clickTime.actionType)
        assertEquals("time", clickTime.targetLabel)

        // Word-boundary protection prevents "time" inside app names from triggering QUERY_TIME.
        val openBedtime = VoxCommandParser.parse("open bedtime")
        assertEquals(VoxActionType.OPEN_APP, openBedtime.actionType)
        assertEquals("bedtime", openBedtime.appQuery)

        val openTimeline = VoxCommandParser.parse("open timeline")
        assertEquals(VoxActionType.OPEN_APP, openTimeline.actionType)
        assertEquals("timeline", openTimeline.appQuery)
    }
}
