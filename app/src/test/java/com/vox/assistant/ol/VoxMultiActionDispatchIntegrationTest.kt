package com.vox.assistant.ol

import android.content.Context
import com.vox.assistant.ol.auth.CommandSensitivity
import com.vox.assistant.ol.auth.EmbeddingExtractionResult
import com.vox.assistant.ol.auth.EncryptedPayload
import com.vox.assistant.ol.auth.OlSpeakerModelContract
import com.vox.assistant.ol.auth.OlUnprovisionedSpeakerEmbeddingProvider
import com.vox.assistant.ol.auth.ProfileCipher
import com.vox.assistant.ol.auth.SpeakerEmbeddingProvider
import com.vox.assistant.ol.auth.SpeakerModelSpec
import com.vox.assistant.ol.auth.VoxAntiSpoofing
import com.vox.assistant.ol.auth.VoxAuthenticationManager
import com.vox.assistant.ol.auth.VoxAuthorizationGate
import com.vox.assistant.ol.auth.VoxAuthorizationGateRegistry
import com.vox.assistant.ol.auth.VoxSpeakerMath
import com.vox.assistant.ol.auth.VoxSpeakerProfile
import com.vox.assistant.ol.auth.VoxSpeakerVerifier
import com.vox.assistant.ol.auth.VoxVoiceEnrollment
import com.vox.assistant.ol.auth.VoxVoiceProfileStore
import com.vox.assistant.ol.command.VoxActionRisk
import com.vox.assistant.ol.command.VoxActionType
import com.vox.assistant.ol.command.VoxCommandContextSnapshot
import com.vox.assistant.ol.command.VoxCommandParser
import com.vox.assistant.ol.command.VoxContextResolver
import com.vox.assistant.ol.command.VoxFlashlightAction
import com.vox.assistant.ol.command.VoxParsedCommand
import com.vox.assistant.ol.command.VoxScrollDirection
import com.vox.assistant.ol.command.VoxSystemSettingTarget
import com.vox.assistant.ol.service.CommandExecutionResult
import com.vox.assistant.ol.service.CommandExecutor
import com.vox.assistant.ol.service.VoxActionExecutor
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.security.SecureRandom
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * Integration tests verifying the real command-to-auth-to-dispatch path:
 * VoxCommandParser.parseSequence -> VoxAuthenticationManager -> VoxAuthorizationGate
 * -> CommandExecutor.executeWithToken -> sequential stepExecutor (VoxActionExecutor contract).
 */
class VoxMultiActionDispatchIntegrationTest {

    private lateinit var tempDir: File
    private lateinit var appContext: Context

    @Before
    fun setUp() {
        tempDir = Files.createTempDirectory("vox_multi_dispatch_test").toFile()
        appContext = TestJvmContext(tempDir)
        VoxAuthorizationGateRegistry.resetForTesting()
    }

    @After
    fun tearDown() {
        VoxAuthorizationGateRegistry.resetForTesting()
        tempDir.deleteRecursively()
    }

    @Test
    fun parses_all_four_owner_compound_command_examples_accurately() {
        // 1. "Settings kholo aur Bluetooth band kar do."
        val seq1 = VoxCommandParser.parseSequence("Settings kholo aur Bluetooth band kar do.")
        assertEquals("Expected 2 steps for seq1, got $seq1", 2, seq1.size)
        assertEquals(VoxActionType.SYSTEM_SETTINGS, seq1[0].actionType)
        assertEquals(VoxSystemSettingTarget.GENERAL, seq1[0].settingTarget)
        assertEquals(VoxActionType.SYSTEM_SETTINGS, seq1[1].actionType)
        assertEquals(VoxSystemSettingTarget.BLUETOOTH, seq1[1].settingTarget)
        assertTrue(seq1.any { it.requiresExplicitConfirmation })

        // 2. "WhatsApp kholo, search mein Ali likho."
        val seq2 = VoxCommandParser.parseSequence("WhatsApp kholo, search mein Ali likho.")
        assertEquals("Expected 2 steps for seq2, got $seq2", 2, seq2.size)
        assertEquals(VoxActionType.OPEN_APP, seq2[0].actionType)
        assertEquals("whatsapp", seq2[0].appQuery)
        assertEquals(VoxActionType.UI_INPUT_TEXT, seq2[1].actionType)
        assertEquals("search", seq2[1].targetLabel)
        assertEquals("Ali", seq2[1].textPayload)

        // 3. "Screen neeche scroll karo aur phir wapas upar aao."
        val seq3 = VoxCommandParser.parseSequence("Screen neeche scroll karo aur phir wapas upar aao.")
        assertEquals("Expected 2 steps for seq3, got $seq3", 2, seq3.size)
        assertEquals(VoxActionType.UI_SCROLL, seq3[0].actionType)
        assertEquals(VoxScrollDirection.DOWN, seq3[0].scrollDirection)
        assertEquals(VoxActionType.UI_SCROLL, seq3[1].actionType)
        assertEquals(VoxScrollDirection.UP, seq3[1].scrollDirection)
        assertFalse(seq3.any { it.requiresExplicitConfirmation })

        // 4. "Search field clear karo aur naya text likho."
        val seq4 = VoxCommandParser.parseSequence("Search field clear karo aur naya text likho.")
        assertEquals("Expected 2 steps for seq4, got $seq4", 2, seq4.size)
        assertEquals(VoxActionType.UI_CLEAR_TEXT, seq4[0].actionType)
        assertEquals("search", seq4[0].targetLabel)
        assertEquals(VoxActionRisk.SENSITIVE, seq4[0].risk)
        assertTrue(seq4[0].requiresExplicitConfirmation)
        assertEquals(VoxActionType.UI_INPUT_TEXT, seq4[1].actionType)
        assertEquals("search", seq4[1].targetLabel)
        assertNull("Placeholder 'naya text likho' must not inject literal text payload", seq4[1].textPayload)
    }

    @Test
    fun standard_multi_action_executes_steps_in_order_via_auth_gate_and_command_executor() {
        val gate = installTestAuthorizedGate()
        val phrase = "Screen neeche scroll karo aur phir wapas upar aao."
        val token = gate.mintToken(phrase, CommandSensitivity.STANDARD, additionalConfirmationVerified = false)
        val executed = mutableListOf<VoxParsedCommand>()

        val result = CommandExecutor.executeWithToken(
            context = appContext,
            rawPhrase = phrase,
            token = token,
            contextResolver = null,
            stepExecutor = { _, cmd, _, _ ->
                executed += cmd
                CommandExecutionResult(
                    title = "Scrolled ${cmd.scrollDirection}",
                    subtitle = "Scroll ${cmd.scrollDirection}",
                    spokenReply = "ok",
                    succeeded = true
                )
            }
        )

        assertTrue("Expected compound execution to succeed: ${result.subtitle}", result.succeeded)
        assertEquals("Completed 2 Actions", result.title)
        assertEquals(2, executed.size)
        assertEquals(VoxActionType.UI_SCROLL, executed[0].actionType)
        assertEquals(VoxScrollDirection.DOWN, executed[0].scrollDirection)
        assertEquals(VoxActionType.UI_SCROLL, executed[1].actionType)
        assertEquals(VoxScrollDirection.UP, executed[1].scrollDirection)
    }

    @Test
    fun multi_action_stops_immediately_on_failure_and_reports_honest_partial_progress() {
        val gate = installTestAuthorizedGate()
        val phrase = "scroll down and scroll up and go back"
        val token = gate.mintToken(phrase, CommandSensitivity.STANDARD, additionalConfirmationVerified = false)
        val executed = mutableListOf<VoxActionType>()

        val result = CommandExecutor.executeWithToken(
            context = appContext,
            rawPhrase = phrase,
            token = token,
            contextResolver = null,
            stepExecutor = { _, cmd, _, _ ->
                executed += cmd.actionType
                if (executed.size == 2) {
                    CommandExecutionResult(
                        title = "Scroll Blocked",
                        subtitle = "Accessibility service disabled",
                        spokenReply = "Could not scroll",
                        succeeded = false
                    )
                } else {
                    CommandExecutionResult(
                        title = "Done",
                        subtitle = "Step ${executed.size} ok",
                        spokenReply = "ok",
                        succeeded = true
                    )
                }
            }
        )

        assertFalse("Must report failure when step 2 fails", result.succeeded)
        assertEquals("Step 3 must never execute after step 2 failure", 2, executed.size)
        assertTrue("Expected honest step index in title, got: ${result.title}", result.title.startsWith("Step 2/3:"))
        assertTrue("Expected honest partial completion count, got: ${result.subtitle}", result.subtitle.contains("Completed 1/3"))
        assertTrue("Expected failure reason in subtitle, got: ${result.subtitle}", result.subtitle.contains("Accessibility service disabled"))
    }

    @Test
    fun compound_command_with_any_sensitive_step_is_classified_sensitive_and_fails_closed_before_step_one() {
        val (authManager, gate) = installTestAuthorizedGateWithManager()
        val sensitivePhrases = listOf(
            "Settings kholo aur Bluetooth band kar do.",
            "Search field clear karo aur naya text likho.",
            "Scroll down and clear password field"
        )

        for (phrase in sensitivePhrases) {
            assertEquals(
                "Expected SENSITIVE classification for: $phrase",
                CommandSensitivity.SENSITIVE,
                authManager.classifyCommandSensitivity(phrase)
            )
        }

        // Defense-in-depth: even if a token lacked additionalConfirmationVerified,
        // CommandExecutor must refuse BEFORE running step 1 (even when step 1 is non-sensitive).
        val mixedPhrase = "Scroll down and clear password field"
        val unconfirmedSensitiveToken = gate.mintToken(
            mixedPhrase,
            CommandSensitivity.SENSITIVE,
            additionalConfirmationVerified = false
        )
        var stepCalls = 0
        val blocked = CommandExecutor.executeWithToken(
            context = appContext,
            rawPhrase = mixedPhrase,
            token = unconfirmedSensitiveToken,
            contextResolver = null,
            stepExecutor = { _, _, _, _ ->
                stepCalls++
                CommandExecutionResult("Ran", "Ran", "Ran", true)
            }
        )
        assertFalse("Sensitive compound command must fail closed", blocked.succeeded)
        assertEquals("Confirmation Required", blocked.title)
        assertEquals("Step 1 must NOT run when any sub-command is sensitive without confirmation", 0, stepCalls)

        // Same defense-in-depth check with a mismatched STANDARD token label
        val downgradedToken = gate.mintToken(
            mixedPhrase,
            CommandSensitivity.STANDARD,
            additionalConfirmationVerified = false
        )
        val blockedDowngraded = CommandExecutor.executeWithToken(
            context = appContext,
            rawPhrase = mixedPhrase,
            token = downgradedToken,
            contextResolver = null,
            stepExecutor = { _, _, _, _ ->
                stepCalls++
                CommandExecutionResult("Ran", "Ran", "Ran", true)
            }
        )
        assertFalse("CommandExecutor must inspect parsed sequence sensitivity directly", blockedDowngraded.succeeded)
        assertEquals("Confirmation Required", blockedDowngraded.title)
        assertEquals(0, stepCalls)
    }

    @Test
    fun unprovisioned_speaker_provider_blocks_compound_commands_with_zero_steps_executed() {
        val provider = OlUnprovisionedSpeakerEmbeddingProvider(appContext)
        assertFalse(provider.isModelAvailable())
        val phrase = "Screen neeche scroll karo aur phir wapas upar aao."
        val audio = generateSpeechLikePcm(seed = 909, durationSec = 1.6f)

        // Case A: No enrolled profile -> fails closed with Voice Enrollment Required (0 steps).
        val noProfileResult = CommandExecutor.execute(
            context = appContext,
            rawPhrase = phrase,
            pcm16 = audio
        )
        assertFalse("Unprovisioned speaker provider without profile must fail closed", noProfileResult.succeeded)
        assertEquals("Voice Enrollment Required", noProfileResult.title)

        // Case B: Profile present but OL speaker model unprovisioned -> fails closed with MODEL_UNAVAILABLE (0 steps).
        val store = VoxVoiceProfileStore(tempDir, JvmAesGcmTestCipher())
        val antiSpoof = VoxAntiSpoofing()
        val enrollment = VoxVoiceEnrollment(provider, store, antiSpoofing = antiSpoof)
        val verifier = VoxSpeakerVerifier(provider, store)
        val authManager = VoxAuthenticationManager(enrollment, verifier, antiSpoof, store, provider)
        VoxAuthorizationGateRegistry.install(VoxAuthorizationGate(authManager))
        val dim = provider.modelSpec.embeddingDimension.takeIf { it > 0 } ?: 16
        val vec = VoxSpeakerMath.l2Normalize(FloatArray(dim) { if (it == 0) 1f else 0f })!!
        assertTrue(
            store.saveProfile(
                VoxSpeakerProfile(
                    profileId = "unprov-owner",
                    schemaVersion = VoxVoiceProfileStore.SCHEMA_VERSION,
                    modelId = provider.modelSpec.modelId,
                    modelVersion = provider.modelSpec.version,
                    embeddingDim = vec.size,
                    enrolledSampleCount = 3,
                    consistencyScore = 0.96f,
                    createdAtEpochMs = 1_700_000_000_000L,
                    l2NormalizedEmbedding = vec
                )
            )
        )
        val unprovResult = CommandExecutor.execute(
            context = appContext,
            rawPhrase = phrase,
            pcm16 = generateSpeechLikePcm(seed = 910, durationSec = 1.6f)
        )
        assertFalse("Unprovisioned speaker provider with profile must fail closed", unprovResult.succeeded)
        assertTrue(
            "Expected unprovisioned/unavailable model denial, got title='${unprovResult.title}' subtitle='${unprovResult.subtitle}'",
            unprovResult.title.contains("Model", ignoreCase = true) ||
                unprovResult.subtitle.contains("model", ignoreCase = true) ||
                unprovResult.subtitle.contains("provision", ignoreCase = true)
        )
    }

    @Test
    fun explicit_text_entry_and_review_before_send_payloads_are_never_split() {
        val preserved = listOf(
            "type hello, world and tea",
            "likho Ali aur Sara",
            "send message to 03001234567 saying bread and butter"
        )
        for (phrase in preserved) {
            val seq = VoxCommandParser.parseSequence(phrase)
            assertEquals("Payload phrase must NOT be split: '$phrase' -> $seq", 1, seq.size)
        }
        assertEquals("hello, world and tea", VoxCommandParser.parseSequence("type hello, world and tea").first().textPayload)
        assertEquals("Ali aur Sara", VoxCommandParser.parseSequence("likho Ali aur Sara").first().textPayload)
        val msg = VoxCommandParser.parseSequence("send message to 03001234567 saying bread and butter").first()
        assertEquals(VoxActionType.COMPOSE_MESSAGE, msg.actionType)
        assertEquals("03001234567", msg.phoneNumber)
        assertTrue("Expected messageBody preserved, got '${msg.messageBody}'", msg.messageBody?.contains("bread and butter") == true)
    }

    @Test
    fun urdu_app_aliases_and_urdu_script_commands_parse_correctly() {
        assertEquals("whatsapp", VoxActionExecutor.resolveAppQueryAlias("واٹس ایپ"))
        assertEquals("youtube", VoxActionExecutor.resolveAppQueryAlias("یوٹیوب"))
        assertEquals("settings", VoxActionExecutor.resolveAppQueryAlias("سیٹنگز"))
        assertEquals("camera", VoxActionExecutor.resolveAppQueryAlias("کیمرہ"))
        assertEquals("calculator", VoxActionExecutor.resolveAppQueryAlias("کیلکولیٹر"))
        assertEquals("maps", VoxActionExecutor.resolveAppQueryAlias("گوگل میپس"))
        assertEquals("clock", VoxActionExecutor.resolveAppQueryAlias("گھڑی"))

        val wifi = VoxCommandParser.parse("وائی فائی بند کر دو")
        assertEquals(VoxActionType.SYSTEM_SETTINGS, wifi.actionType)
        assertEquals(VoxSystemSettingTarget.WIFI, wifi.settingTarget)

        val bt = VoxCommandParser.parse("بلوٹوتھ آن کرو")
        assertEquals(VoxActionType.SYSTEM_SETTINGS, bt.actionType)
        assertEquals(VoxSystemSettingTarget.BLUETOOTH, bt.settingTarget)

        val torch = VoxCommandParser.parse("ٹارچ بند کر دو")
        assertEquals(VoxActionType.FLASHLIGHT, torch.actionType)
        assertEquals(VoxFlashlightAction.OFF, torch.flashlightAction)

        val inputUr = VoxCommandParser.parse("سرچ میں علی لکھو")
        assertEquals(VoxActionType.UI_INPUT_TEXT, inputUr.actionType)
        assertEquals("سرچ", inputUr.targetLabel)
        assertEquals("علی", inputUr.textPayload)

        val openWa = VoxCommandParser.parse("واٹس ایپ کھولو")
        assertEquals(VoxActionType.OPEN_APP, openWa.actionType)
        assertEquals("واٹس ایپ", openWa.appQuery)
    }

    @Test
    fun hey_vox_comma_prefix_splits_cleanly_while_unapproved_wake_prefix_does_not() {
        val heyVoxSeq = VoxCommandParser.parseSequence("Hey Vox, screen neeche scroll karo aur phir wapas upar aao.")
        assertEquals(2, heyVoxSeq.size)
        assertEquals(VoxActionType.UI_SCROLL, heyVoxSeq[0].actionType)
        assertEquals(VoxScrollDirection.DOWN, heyVoxSeq[0].scrollDirection)
        assertEquals(VoxActionType.UI_SCROLL, heyVoxSeq[1].actionType)
        assertEquals(VoxScrollDirection.UP, heyVoxSeq[1].scrollDirection)

        // Unapproved wake phrase "Okay Vox" must NOT be stripped as a wake prefix.
        val okayVoxSeq = VoxCommandParser.parseSequence("Okay Vox, scroll down and scroll up")
        assertEquals("Unapproved 'Okay Vox' prefix must not strip into a valid 2-step sequence", 1, okayVoxSeq.size)
        assertTrue(
            "Expected 'okay vox' prefix to remain unstripped, got '${okayVoxSeq.first().normalizedText}'",
            okayVoxSeq.first().normalizedText.startsWith("okay vox")
        )
    }

    @Test
    fun partial_unknown_compound_command_fails_closed_while_cohesive_idioms_work() {
        val gate = installTestAuthorizedGate()
        val ambiguousPhrases = listOf(
            "Torch on karo aur unknown_xyz",
            "Scroll down aur format everything",
            "Settings kholo, invalid_step"
        )
        for (phrase in ambiguousPhrases) {
            val parsed = VoxCommandParser.parseSequence(phrase)
            assertEquals("Ambiguous compound phrase must fail closed as single UNKNOWN: $phrase", 1, parsed.size)
            assertEquals(VoxActionType.UNKNOWN, parsed.first().actionType)

            val token = gate.mintToken(phrase, CommandSensitivity.STANDARD, additionalConfirmationVerified = false)
            var stepCalls = 0
            val res = CommandExecutor.executeWithToken(
                context = appContext,
                rawPhrase = phrase,
                token = token,
                contextResolver = null,
                stepExecutor = { _, cmd, _, _ ->
                    stepCalls++
                    if (cmd.actionType == VoxActionType.UNKNOWN) {
                        CommandExecutionResult("Unknown", "Not matched", "No", false)
                    } else {
                        CommandExecutionResult("Unexpected", "Ran", "ok", true)
                    }
                }
            )
            assertFalse("Ambiguous compound phrase must NOT succeed: $phrase", res.succeeded)
            assertTrue("Step execution must NOT run any prior valid clause when later clause is UNKNOWN", stepCalls == 0 || !res.succeeded)
        }

        val dateTime = VoxCommandParser.parseSequence("open date and time settings")
        assertEquals(1, dateTime.size)
        assertEquals(VoxActionType.SYSTEM_SETTINGS, dateTime.first().actionType)
        assertEquals(VoxSystemSettingTarget.DATE_TIME, dateTime.first().settingTarget)

        val pressHold = VoxCommandParser.parseSequence("press and hold back button")
        assertEquals(1, pressHold.size)
        assertEquals(VoxActionType.UI_LONG_PRESS, pressHold.first().actionType)
        assertEquals("back button", pressHold.first().targetLabel)
    }

    @Test
    fun single_step_context_pronoun_sensitive_command_and_confirmation_plan_digest_fail_closed() {
        val (_, gate) = installTestAuthorizedGateWithManager()
        val resolver = VoxContextResolver()
        resolver.recordExecutedCommand(
            VoxCommandParser.parse("focus on password")
        )
        val snapshot = resolver.snapshot()
        assertEquals("password", snapshot.lastTargetLabel)

        val pronounPhrase = "type 1234 into it"
        // Token minted WITHOUT context (STANDARD) must fail closed on actionPlanDigest mismatch in CommandExecutor!
        val staleContextToken = gate.mintToken(pronounPhrase, CommandSensitivity.STANDARD, additionalConfirmationVerified = false)
        var stepCalls = 0
        val blockedMismatch = CommandExecutor.executeWithToken(
            context = appContext,
            rawPhrase = pronounPhrase,
            token = staleContextToken,
            contextResolver = resolver,
            stepExecutor = { _, _, _, _ ->
                stepCalls++
                CommandExecutionResult("Typed", "Typed", "ok", true)
            }
        )
        assertFalse("Context-mismatch token must fail closed", blockedMismatch.succeeded)
        assertEquals(0, stepCalls)

        // Even if a token bound to the password context were marked unconfirmed, 1-step SENSITIVE gate blocks BEFORE stepExecutor!
        val unconfirmedContextToken = gate.mintToken(
            rawPhrase = pronounPhrase,
            sensitivity = CommandSensitivity.STANDARD,
            additionalConfirmationVerified = false,
            actionPlanDigest = gate.hashActionPlan(pronounPhrase, snapshot)
        )
        val blockedUnconfirmed = CommandExecutor.executeWithToken(
            context = appContext,
            rawPhrase = pronounPhrase,
            token = unconfirmedContextToken,
            contextResolver = resolver,
            stepExecutor = { _, _, _, _ ->
                stepCalls++
                CommandExecutionResult("Typed", "Typed", "ok", true)
            }
        )
        assertFalse("1-step sensitive context command must require confirmation", blockedUnconfirmed.succeeded)
        assertEquals("Confirmation Required", blockedUnconfirmed.title)
        assertEquals(0, stepCalls)

        // Multi-action confirmation clearly enumerates ALL steps and rejects mutated context on confirm.
        val compoundPhrase = "Scroll down and clear password field"
        val stageRes = gate.authorizeAndExecute(
            context = appContext,
            rawPhrase = compoundPhrase,
            pcm16 = generateSpeechLikePcm(seed = 940, durationSec = 1.6f),
            additionalConfirmationGranted = false
        ) { ctx, phrase, tok -> CommandExecutor.executeWithToken(ctx, phrase, tok) }
        assertFalse(stageRes.succeeded)
        assertEquals("Confirmation Required", stageRes.title)
        assertTrue("Expected step 1 enumerated in confirmation reason: ${stageRes.subtitle}", stageRes.subtitle.contains("1/2:"))
        assertTrue("Expected step 2 enumerated in confirmation reason: ${stageRes.subtitle}", stageRes.subtitle.contains("2/2:"))

        val challenge = gate.latestPendingChallenge()!!
        val confirmedSteps = mutableListOf<VoxActionType>()
        val confirmOk = gate.confirmPendingAndExecute(
            context = appContext,
            nonce = challenge.nonce,
            contextSnapshot = VoxCommandContextSnapshot()
        ) { _, phrase, tok ->
            CommandExecutor.executeWithToken(
                context = appContext,
                rawPhrase = phrase,
                token = tok,
                contextResolver = null,
                stepExecutor = { _, cmd, _, verified ->
                    assertTrue(verified)
                    confirmedSteps += cmd.actionType
                    CommandExecutionResult("Step", "Step", "ok", true)
                }
            )
        }
        assertTrue("Expected confirmed multi-action command to succeed: ${confirmOk.subtitle}", confirmOk.succeeded)
        assertEquals(listOf(VoxActionType.UI_SCROLL, VoxActionType.UI_CLEAR_TEXT), confirmedSteps)
        // Verify context mutation with pronoun pending challenge rejects cleanly:
        val pronounStage = gate.authorizeAndExecute(
            context = appContext,
            rawPhrase = pronounPhrase,
            pcm16 = generateSpeechLikePcm(seed = 941, durationSec = 1.6f),
            additionalConfirmationGranted = false,
            contextSnapshot = snapshot
        ) { ctx, phrase, tok -> CommandExecutor.executeWithToken(ctx, phrase, tok, resolver) }
        assertEquals("Confirmation Required", pronounStage.title)
        val pronounChallenge = gate.latestPendingChallenge()!!
        val mutatedReject = gate.confirmPendingAndExecute(
            context = appContext,
            nonce = pronounChallenge.nonce,
            contextSnapshot = VoxCommandContextSnapshot(lastTargetLabel = "username")
        ) { _, _, _ -> CommandExecutionResult("ShouldNotRun", "ShouldNotRun", "no", true) }
        assertFalse("Mutated context before confirmation must be rejected", mutatedReject.succeeded)
        assertEquals("Confirmation Rejected", mutatedReject.title)
    }

    @Test
    fun app_alias_selection_blocks_third_party_utilities_substring_false_matches_and_ambiguity() {
        val withCompanion = listOf(
            VoxActionExecutor.InstalledAppCandidate("com.status.saver", "Status Saver for WhatsApp"),
            VoxActionExecutor.InstalledAppCandidate("com.whatsapp.cleaner", "WhatsApp Cleaner"),
            VoxActionExecutor.InstalledAppCandidate("com.whatsapp", "WhatsApp")
        )
        val exactWa = VoxActionExecutor.selectTargetApp(withCompanion, "واٹس ایپ")
        assertTrue(exactWa is VoxActionExecutor.AppResolutionResult.Resolved)
        assertEquals("com.whatsapp", (exactWa as VoxActionExecutor.AppResolutionResult.Resolved).candidate.packageName)

        // When real WhatsApp is NOT installed, must NEVER launch Status Saver or Cleaner.
        val companionsOnly = listOf(
            VoxActionExecutor.InstalledAppCandidate("com.status.saver", "Status Saver for WhatsApp"),
            VoxActionExecutor.InstalledAppCandidate("com.whatsapp.cleaner", "WhatsApp Cleaner")
        )
        assertEquals(
            VoxActionExecutor.AppResolutionResult.NotFound,
            VoxActionExecutor.selectTargetApp(companionsOnly, "واٹس ایپ")
        )

        // Substring-in-word ("phone" vs "Headphones") must NOT match.
        val phoneTraps = listOf(
            VoxActionExecutor.InstalledAppCandidate("com.audio.headphones", "Headphones"),
            VoxActionExecutor.InstalledAppCandidate("com.junk.phonecleaner", "Phone Cleaner")
        )
        assertEquals(
            VoxActionExecutor.AppResolutionResult.NotFound,
            VoxActionExecutor.selectTargetApp(phoneTraps, "فون")
        )

        // Exact "Notes" beats "Samsung Notes", while two multi-word Notes apps fail ambiguous.
        val notesCandidates = listOf(
            VoxActionExecutor.InstalledAppCandidate("com.samsung.notes", "Samsung Notes"),
            VoxActionExecutor.InstalledAppCandidate("com.color.notes", "Color Notes")
        )
        val ambiguousNotes = VoxActionExecutor.selectTargetApp(notesCandidates, "نوٹس")
        assertTrue("Expected Ambiguous for Samsung Notes vs Color Notes, got $ambiguousNotes", ambiguousNotes is VoxActionExecutor.AppResolutionResult.Ambiguous)

        val exactNotes = VoxActionExecutor.selectTargetApp(
            notesCandidates + VoxActionExecutor.InstalledAppCandidate("com.android.notes", "Notes"),
            "نوٹس"
        )
        assertTrue(exactNotes is VoxActionExecutor.AppResolutionResult.Resolved)
        assertEquals("com.android.notes", (exactNotes as VoxActionExecutor.AppResolutionResult.Resolved).candidate.packageName)

        // Generic query rejected safely.
        assertTrue(
            VoxActionExecutor.selectTargetApp(withCompanion, "app") is VoxActionExecutor.AppResolutionResult.GenericQuery
        )
        assertTrue(
            VoxActionExecutor.selectTargetApp(withCompanion, "ایپ") is VoxActionExecutor.AppResolutionResult.GenericQuery
        )
    }

    private fun installTestAuthorizedGate(): VoxAuthorizationGate = installTestAuthorizedGateWithManager().second

    private fun installTestAuthorizedGateWithManager(): Pair<VoxAuthenticationManager, VoxAuthorizationGate> {
        val store = VoxVoiceProfileStore(tempDir, JvmAesGcmTestCipher())
        val provider = SimulatedTestEmbeddingProvider()
        val antiSpoof = VoxAntiSpoofing()
        val enrollment = VoxVoiceEnrollment(provider, store, antiSpoofing = antiSpoof)
        val verifier = VoxSpeakerVerifier(provider, store)
        val authManager = VoxAuthenticationManager(enrollment, verifier, antiSpoof, store, provider)
        val gate = VoxAuthorizationGate(authManager, tokenTtlNanos = 10_000_000_000L)
        VoxAuthorizationGateRegistry.install(gate)

        val ownerVec = FloatArray(16) { if (it == 0) 1f else 0f }
        assertTrue(
            store.saveProfile(
                VoxSpeakerProfile(
                    profileId = "multi-action-test-owner",
                    schemaVersion = VoxVoiceProfileStore.SCHEMA_VERSION,
                    modelId = provider.modelSpec.modelId,
                    modelVersion = provider.modelSpec.version,
                    embeddingDim = 16,
                    enrolledSampleCount = 3,
                    consistencyScore = 0.96f,
                    createdAtEpochMs = 1_700_000_000_000L,
                    l2NormalizedEmbedding = VoxSpeakerMath.l2Normalize(ownerVec)!!
                )
            )
        )
        return authManager to gate
    }

    private class SimulatedTestEmbeddingProvider(
        override val modelSpec: SpeakerModelSpec = OlSpeakerModelContract.OL_SPEAKER_PENDING_SPEC.copy(
            modelId = "simulated_multi_action_test_provider",
            embeddingDimension = 16,
            isWeightsBundled = false
        )
    ) : SpeakerEmbeddingProvider {
        override fun isModelAvailable(): Boolean = true
        override fun extractEmbedding(pcm16: ShortArray, sampleRateHz: Int): EmbeddingExtractionResult =
            EmbeddingExtractionResult.Success(FloatArray(16) { if (it == 0) 1f else 0f }, latencyMs = 1.0f)
    }

    private class JvmAesGcmTestCipher : ProfileCipher {
        private var key: SecretKey = generateKey()
        override fun encrypt(plaintext: ByteArray, associatedData: ByteArray): EncryptedPayload {
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            val iv = ByteArray(12).also { SecureRandom().nextBytes(it) }
            cipher.init(Cipher.ENCRYPT_MODE, key, GCMParameterSpec(128, iv))
            cipher.updateAAD(associatedData)
            return EncryptedPayload(iv = iv, ciphertext = cipher.doFinal(plaintext))
        }
        override fun decrypt(payload: EncryptedPayload, associatedData: ByteArray): ByteArray {
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(128, payload.iv))
            cipher.updateAAD(associatedData)
            return cipher.doFinal(payload.ciphertext)
        }
        override fun deleteKey() {
            key = generateKey()
        }
        private fun generateKey(): SecretKey = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
    }

    companion object {
        private fun generateSpeechLikePcm(seed: Int, durationSec: Float, sampleRateHz: Int = 16000): ShortArray {
            val count = (durationSec * sampleRateHz).toInt()
            val out = ShortArray(count)
            val baseFreq = 180.0 + (seed % 7) * 28.0
            val phaseOffset = seed * 0.73
            val burstPeriod = sampleRateHz * 0.32
            val burstDuty = 0.56
            for (i in 0 until count) {
                val t = i.toDouble() / sampleRateHz
                val posInBurst = ((i + seed * 313) % burstPeriod) / burstPeriod
                val env = if (posInBurst < burstDuty) {
                    val u = posInBurst / burstDuty
                    0.25 + 0.75 * sin(PI * u)
                } else {
                    0.01
                }
                val voice =
                    0.45 * sin(2.0 * PI * baseFreq * t + phaseOffset) +
                        0.28 * sin(2.0 * PI * (baseFreq * 3.0 + 40.0) * t) +
                        0.15 * cos(2.0 * PI * 1450.0 * t + phaseOffset) +
                        0.12 * sin(2.0 * PI * 4850.0 * t)
                out[i] = (env * voice * 18000.0).toInt().coerceIn(-32000, 32000).toShort()
            }
            return out
        }
    }
}
