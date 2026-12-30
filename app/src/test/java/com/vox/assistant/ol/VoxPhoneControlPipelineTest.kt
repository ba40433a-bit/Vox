package com.vox.assistant.ol

import com.vox.assistant.ol.accessibility.VoxAccessibilityBridge
import com.vox.assistant.ol.auth.CommandSensitivity
import com.vox.assistant.ol.auth.OlUnprovisionedSpeakerEmbeddingProvider
import com.vox.assistant.ol.auth.VoxAntiSpoofing
import com.vox.assistant.ol.auth.VoxAuthenticationManager
import com.vox.assistant.ol.auth.VoxAuthorizationGate
import com.vox.assistant.ol.auth.VoxSpeakerVerifier
import com.vox.assistant.ol.auth.VoxVoiceEnrollment
import com.vox.assistant.ol.auth.VoxVoiceProfileStore
import com.vox.assistant.ol.command.VoxActionRisk
import com.vox.assistant.ol.command.VoxActionType
import com.vox.assistant.ol.command.VoxCommandParser
import com.vox.assistant.ol.command.VoxContextResolver
import com.vox.assistant.ol.command.VoxGlobalNavigation
import com.vox.assistant.ol.command.VoxLanguageNormalizer
import com.vox.assistant.ol.command.VoxScrollDirection
import com.vox.assistant.ol.command.VoxSystemSettingTarget
import com.vox.assistant.ol.service.ContinuousSessionState
import com.vox.assistant.ol.service.VoxActionExecutor
import com.vox.assistant.ol.service.VoxCommandService
import com.vox.assistant.ol.service.VoxForegroundServiceCoordinator
import com.vox.assistant.ol.service.VoxForegroundServiceHost
import com.vox.assistant.ol.service.VoxOneShotSpeechSessionOrchestrator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

/**
 * End-to-end JVM verification of the VOX offline phone-control command pipeline:
 * - Approved wake-word scope (Hey Vox only) and Off Vox close variants
 * - English, Roman Urdu, Urdu script, and mixed-language command parsing
 * - App/settings opening, UI click/long-press/focus, explicit text input, edit/select/scroll
 * - Continuous multi-command session after a single Hey Vox activation
 * - Off Vox cleanup, microphone stop, context clear, and audio/native buffer wiping
 * - Permission denial, unavailable accessibility targets, and fail-closed authorization
 */
class VoxPhoneControlPipelineTest {

    @Test
    fun wake_prefix_stripping_allows_only_hey_vox_and_variants_not_unapproved_phrases() {
        assertEquals("open calculator", VoxLanguageNormalizer.normalizeCommandText("Hey Vox open calculator"))
        assertEquals("open calculator", VoxLanguageNormalizer.normalizeCommandText("ہے واکس open calculator"))

        // Unapproved activation phrases must NOT be stripped as wake prefixes.
        assertTrue(VoxLanguageNormalizer.normalizeCommandText("Okay Vox open calculator").startsWith("okay vox"))
        assertTrue(VoxLanguageNormalizer.normalizeCommandText("Vox Listen open calculator").startsWith("vox listen"))

        // Off Vox close variants stop session strictly without hijacking device commands.
        val stopVariants = listOf(
            "Off Vox",
            "vox off",
            "turn off vox",
            "stop vox",
            "vox band karo",
            "bas vox",
            "آف واکس",
            "واکس بند کرو",
            "بس واکس",
            "ہو گیا واکس"
        )
        for (phrase in stopVariants) {
            assertTrue("Expected session stop for: $phrase", VoxLanguageNormalizer.isSessionStopPhrase(phrase))
        }
        assertFalse(VoxLanguageNormalizer.isSessionStopPhrase("turn off wifi"))
        assertFalse(VoxLanguageNormalizer.isSessionStopPhrase("turn off bluetooth"))
        assertFalse(VoxLanguageNormalizer.isSessionStopPhrase("stop music"))
    }

    @Test
    fun parses_apps_settings_clicks_typing_editing_and_scrolling_across_languages() {
        // Opening apps and screens
        val openCalc = VoxCommandParser.parse("open calculator")
        assertEquals(VoxActionType.OPEN_APP, openCalc.actionType)
        assertEquals("calculator", openCalc.appQuery)

        val openWifi = VoxCommandParser.parse("open wifi settings")
        assertEquals(VoxActionType.SYSTEM_SETTINGS, openWifi.actionType)
        assertEquals(VoxSystemSettingTarget.WIFI, openWifi.settingTarget)
        assertEquals(VoxActionRisk.SENSITIVE, openWifi.risk)

        val openYoutubeUr = VoxCommandParser.parse("یوٹیوب کھولو")
        assertEquals(VoxActionType.OPEN_APP, openYoutubeUr.actionType)
        assertEquals("یوٹیوب", openYoutubeUr.appQuery)

        // Clicking, long-pressing, and focusing named controls
        val tapSend = VoxCommandParser.parse("tap Send button")
        assertEquals(VoxActionType.UI_CLICK, tapSend.actionType)
        assertEquals("send button", tapSend.targetLabel)
        assertEquals(VoxActionRisk.SENSITIVE, tapSend.risk)

        val longPress = VoxCommandParser.parse("long press photo")
        assertEquals(VoxActionType.UI_LONG_PRESS, longPress.actionType)
        assertEquals("photo", longPress.targetLabel)

        val focusSearch = VoxCommandParser.parse("focus search bar")
        assertEquals(VoxActionType.UI_FOCUS, focusSearch.actionType)
        assertEquals("search bar", focusSearch.targetLabel)

        // Typing into explicitly requested fields (English, Roman Urdu, Urdu)
        val typeEn = VoxCommandParser.parse("type Lahore Weather in search")
        assertEquals(VoxActionType.UI_INPUT_TEXT, typeEn.actionType)
        assertEquals("Lahore Weather", typeEn.textPayload)
        assertEquals("search", typeEn.targetLabel)

        val typeRu = VoxCommandParser.parse("type Assalam o Alaikum mein Message")
        assertEquals(VoxActionType.UI_INPUT_TEXT, typeRu.actionType)
        assertEquals("Assalam o Alaikum", typeRu.textPayload)
        assertEquals("Message", typeRu.targetLabel)

        val typeUr = VoxCommandParser.parse("لکھو اسلام آباد میں تلاش")
        assertEquals(VoxActionType.UI_INPUT_TEXT, typeUr.actionType)
        assertEquals("اسلام آباد", typeUr.textPayload)
        assertEquals("تلاش", typeUr.targetLabel)

        val append = VoxCommandParser.parse("append please in note")
        assertEquals(VoxActionType.UI_APPEND_TEXT, append.actionType)
        assertEquals("please", append.textPayload)
        assertEquals("note", append.targetLabel)

        val clear = VoxCommandParser.parse("clear search field")
        assertEquals(VoxActionType.UI_CLEAR_TEXT, clear.actionType)
        assertEquals("search", clear.targetLabel)
        assertEquals(VoxActionRisk.SENSITIVE, clear.risk)

        // Editing, selecting, clipboard, scrolling, and swiping
        assertEquals(VoxActionType.UI_SELECT_TEXT, VoxCommandParser.parse("select all").actionType)
        assertEquals(VoxActionType.UI_COPY, VoxCommandParser.parse("copy").actionType)
        assertEquals(VoxActionType.UI_CUT, VoxCommandParser.parse("cut").actionType)
        assertEquals(VoxActionRisk.SENSITIVE, VoxCommandParser.parse("cut").risk)
        assertEquals(VoxActionType.UI_PASTE, VoxCommandParser.parse("paste").actionType)
        assertEquals(VoxActionRisk.SENSITIVE, VoxCommandParser.parse("paste").risk)

        val scrollDown = VoxCommandParser.parse("scroll down")
        assertEquals(VoxActionType.UI_SCROLL, scrollDown.actionType)
        assertEquals(VoxScrollDirection.DOWN, scrollDown.scrollDirection)

        val swipeLeft = VoxCommandParser.parse("swipe left")
        assertEquals(VoxActionType.UI_SWIPE, swipeLeft.actionType)
        assertEquals(VoxScrollDirection.LEFT, swipeLeft.scrollDirection)

        val back = VoxCommandParser.parse("go back")
        assertEquals(VoxActionType.NAVIGATE_GLOBAL, back.actionType)
        assertEquals(VoxGlobalNavigation.BACK, back.globalNavigation)
    }

    @Test
    fun single_hey_vox_wake_supports_multiple_continuous_commands_until_off_vox_cleanup() {
        val host = PipelineFakeServiceHost(
            alwaysListeningState = true,
            continuousModeEnabled = true,
            micPermission = true,
            speechRecognizerAvailable = true,
            wakeWordCalibrated = true
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        // Start always-listening mode and trigger a single Hey Vox activation.
        coordinator.onStartCommand(VoxCommandService.ACTION_START, startId = 10)
        assertTrue(coordinator.onWakeWordDetected())
        assertTrue(coordinator.isContinuousSessionActive())
        assertEquals(ContinuousSessionState.CONTINUOUS_ACTIVE, host.lastContinuousSessionState)
        assertEquals(1, host.beginOneShotCalls)

        // Command 1 finishes -> automatically re-arms without requiring another Hey Vox wake.
        val token1 = coordinator.currentAttemptTokenForTesting()
        assertTrue(coordinator.onSingleCommandRecognitionFinished(token1))
        assertTrue(coordinator.isContinuousSessionActive())
        assertEquals(2, host.beginOneShotCalls)

        // Benign silence timeout also re-arms continuously.
        val token2 = coordinator.currentAttemptTokenForTesting()
        assertTrue(
            coordinator.onSingleCommandRecognitionFinished(
                token2,
                errorMessage = VoxOneShotSpeechSessionOrchestrator.NO_SPEECH_TIMEOUT_MESSAGE
            )
        )
        assertTrue(coordinator.isContinuousSessionActive())
        assertEquals(3, host.beginOneShotCalls)

        // Command 3 resolves to "Off Vox" -> wipes native buffers, clears session context, and exits continuous mode.
        val token3 = coordinator.currentAttemptTokenForTesting()
        coordinator.requestStopContinuousSessionFromUtterance()
        assertEquals(1, host.wipeNativeBuffersCalls)
        assertEquals(1, host.clearSessionContextCalls)
        assertFalse(coordinator.isContinuousSessionActive())

        assertTrue(coordinator.onSingleCommandRecognitionFinished(token3))
        assertEquals(2, host.clearSessionContextCalls)
        assertEquals(3, host.beginOneShotCalls) // Must NOT re-arm after Off Vox
        assertEquals("Continuous voice session stopped.", host.statusBannerState)

        // Explicit ACTION_STOP_CONTINUOUS when always-listening is disabled shuts down mic and foreground cleanly.
        host.alwaysListeningState = false
        coordinator.onStartCommand(VoxCommandService.ACTION_STOP_CONTINUOUS, startId = 11)
        assertTrue(host.stopAudioCaptureCalls >= 1)
        assertTrue(host.wipeNativeBuffersCalls >= 2)
    }

    @Test
    fun mid_session_permission_denial_terminates_continuous_session_and_clears_context() {
        val host = PipelineFakeServiceHost(
            alwaysListeningState = false,
            continuousModeEnabled = true,
            micPermission = true,
            speechRecognizerAvailable = true,
            wakeWordCalibrated = false
        )
        val coordinator = VoxForegroundServiceCoordinator(host)

        coordinator.onStartCommand(VoxCommandService.ACTION_START_CONTINUOUS, startId = 20)
        assertTrue(coordinator.isContinuousSessionActive())
        val token = coordinator.currentAttemptTokenForTesting()

        // Revoke mic permission mid-session.
        host.micPermission = false
        assertTrue(coordinator.onSingleCommandRecognitionFinished(token))
        assertFalse(coordinator.isContinuousSessionActive())
        assertEquals(ContinuousSessionState.ERROR_STOPPED, host.lastContinuousSessionState)
        assertTrue(host.clearSessionContextCalls >= 1)
        assertTrue(host.stopAudioCaptureCalls >= 1)
    }

    @Test
    fun unavailable_accessibility_and_empty_targets_fail_closed_safely() {
        assertFalse(VoxAccessibilityBridge.isServiceConnected())
        val context = TestJvmContext(rootDir = Files.createTempDirectory("vox_exec_test").toFile())
        try {
            val resolver = VoxContextResolver()

            val clickRes = VoxActionExecutor.execute(context, VoxCommandParser.parse("click Settings"), resolver)
            assertFalse(clickRes.succeeded)
            assertEquals("Accessibility Required", clickRes.title)

            val typeRes = VoxActionExecutor.execute(context, VoxCommandParser.parse("type hello in search"), resolver)
            assertFalse(typeRes.succeeded)
            assertEquals("Accessibility Required", typeRes.title)

            val scrollRes = VoxActionExecutor.execute(context, VoxCommandParser.parse("scroll down"), resolver)
            assertFalse(scrollRes.succeeded)
            assertEquals("Accessibility Required", scrollRes.title)

            val emptyAppRes = VoxActionExecutor.execute(context, VoxCommandParser.parse("open ").copy(actionType = VoxActionType.OPEN_APP, appQuery = ""), resolver)
            assertFalse(emptyAppRes.succeeded)
            assertEquals("App Name Needed", emptyAppRes.title)
        } finally {
            context.filesDir.deleteRecursively()
        }
    }

    @Test
    fun sensitive_actions_and_unprovisioned_speaker_auth_always_fail_closed() {
        val tempDir: File = Files.createTempDirectory("vox_auth_test").toFile()
        val context = TestJvmContext(rootDir = tempDir)
        try {
            val provider = OlUnprovisionedSpeakerEmbeddingProvider(context)
            assertFalse(provider.isModelAvailable())
            val store = VoxVoiceProfileStore(context)
            val antiSpoof = VoxAntiSpoofing()
            val enrollment = VoxVoiceEnrollment(provider, store, antiSpoofing = antiSpoof)
            val verifier = VoxSpeakerVerifier(provider, store)
            val manager = VoxAuthenticationManager(enrollment, verifier, antiSpoof, store, provider)
            val gate = VoxAuthorizationGate(manager)

            assertEquals(CommandSensitivity.SENSITIVE, manager.classifyCommandSensitivity("delete account"))
            assertEquals(CommandSensitivity.SENSITIVE, manager.classifyCommandSensitivity("open wifi settings"))
            assertEquals(CommandSensitivity.SENSITIVE, manager.classifyCommandSensitivity("call 03001234567"))

            var executorInvoked = false
            // Transcript alone (pcm16 = null) and wake-phrase text must never authorize protected commands.
            val result = gate.authorizeAndExecute(
                context = context,
                rawPhrase = "Hey Vox delete account",
                pcm16 = null,
                additionalConfirmationGranted = true
            ) { _, _, _ ->
                executorInvoked = true
                error("Executor must never run without speaker verification")
            }
            assertFalse(result.succeeded)
            assertFalse(executorInvoked)
            assertNull(gate.latestPendingChallenge())

            // Forged/null token must always be rejected.
            assertFalse(gate.consumeToken(null, "Hey Vox delete account"))
            assertNotNull(result.title)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    private class PipelineFakeServiceHost(
        var alwaysListeningState: Boolean = false,
        var continuousModeEnabled: Boolean = false,
        var micPermission: Boolean = true,
        var speechRecognizerAvailable: Boolean = true,
        var wakeWordCalibrated: Boolean = false
    ) : VoxForegroundServiceHost {
        var beginOneShotCalls: Int = 0
        var stopAudioCaptureCalls: Int = 0
        var wipeNativeBuffersCalls: Int = 0
        var clearSessionContextCalls: Int = 0
        var statusBannerState: String? = null
        var lastContinuousSessionState: ContinuousSessionState = ContinuousSessionState.IDLE
        private var capturing: Boolean = false

        override fun promoteToForeground(): Boolean = true
        override fun isAlwaysListeningEnabled(): Boolean = alwaysListeningState
        override fun setAlwaysListeningEnabled(enabled: Boolean) { alwaysListeningState = enabled }
        override fun isContinuousModeEnabled(): Boolean = continuousModeEnabled
        override fun hasMicPermission(): Boolean = micPermission
        override fun isSpeechRecognizerAvailable(): Boolean = speechRecognizerAvailable
        override fun isAudioCapturing(): Boolean = capturing
        override fun startAudioLevelMonitoring(): Boolean {
            capturing = true
            return true
        }
        override fun stopAudioCapture() {
            capturing = false
            stopAudioCaptureCalls++
        }
        override fun cancelUtteranceSessions() {}
        override fun wipeNativeAudioAndSpeechBuffers() { wipeNativeBuffersCalls++ }
        override fun clearSessionContext() { clearSessionContextCalls++ }
        override fun beginOneShotSpeechSession(attemptToken: Long): Boolean {
            beginOneShotCalls++
            return true
        }
        override fun setServiceRunning(running: Boolean) {}
        override fun setCommandListening(listening: Boolean) {}
        override fun setStatusBanner(message: String?) { statusBannerState = message }
        override fun setContinuousSessionState(state: ContinuousSessionState) { lastContinuousSessionState = state }
        override fun stopForegroundNotification() {}
        override fun stopServiceSelf(startId: Int) {}
        override fun logWarning(message: String, error: Throwable?) {}
        override fun isWakeWordPaused(): Boolean = false
        override fun setWakeWordPausedState(paused: Boolean) {}
        override fun isWakeWordCalibrated(): Boolean = wakeWordCalibrated
    }
}
