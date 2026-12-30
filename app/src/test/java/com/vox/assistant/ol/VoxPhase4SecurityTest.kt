package com.vox.assistant.ol

import android.content.Context
import com.vox.assistant.ol.auth.AudioQualityConfig
import com.vox.assistant.ol.auth.CommandSensitivity
import com.vox.assistant.ol.auth.DenialCode
import com.vox.assistant.ol.auth.EmbeddingExtractionResult
import com.vox.assistant.ol.auth.EncryptedPayload
import com.vox.assistant.ol.auth.EnrollmentCompletionResult
import com.vox.assistant.ol.auth.EnrollmentConfig
import com.vox.assistant.ol.auth.EnrollmentSampleResult
import com.vox.assistant.ol.auth.EnrollmentState
import com.vox.assistant.ol.auth.OlSpeakerModelContract
import com.vox.assistant.ol.auth.OlUnprovisionedSpeakerEmbeddingProvider
import com.vox.assistant.ol.auth.ProfileCipher
import com.vox.assistant.ol.auth.ProfileLoadResult
import com.vox.assistant.ol.auth.QualityCheckResult
import com.vox.assistant.ol.auth.QualityRejectionReason
import com.vox.assistant.ol.auth.SpeakerEmbeddingProvider
import com.vox.assistant.ol.auth.SpeakerModelSpec
import com.vox.assistant.ol.auth.SpoofCheckStatus
import com.vox.assistant.ol.auth.VerificationDecision
import com.vox.assistant.ol.auth.VoxAntiSpoofing
import com.vox.assistant.ol.auth.VoxAudioQualityChecker
import com.vox.assistant.ol.auth.VoxAuthenticationManager
import com.vox.assistant.ol.auth.VoxAuthorizationGate
import com.vox.assistant.ol.auth.VoxAuthorizationGateRegistry
import com.vox.assistant.ol.auth.VoxSpeakerMath
import com.vox.assistant.ol.auth.VoxSpeakerProfile
import com.vox.assistant.ol.auth.VoxSpeakerVerifier
import com.vox.assistant.ol.auth.VoxVoiceEnrollment
import com.vox.assistant.ol.auth.VoxVoiceProfileStore
import com.vox.assistant.ol.service.CommandExecutionResult
import com.vox.assistant.ol.service.CommandExecutor
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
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
 * Security, cryptography, anti-spoofing, and authorization-gate test suite (pure JVM JUnit 4).
 */
class VoxPhase4SecurityTest {

    private lateinit var tempDir: File
    private lateinit var appContext: Context

    @Before
    fun setUp() {
        tempDir = Files.createTempDirectory("vox_phase4_test").toFile()
        appContext = TestJvmContext(tempDir)
        VoxAuthorizationGateRegistry.resetForTesting()
    }

    @After
    fun tearDown() {
        VoxAuthorizationGateRegistry.resetForTesting()
        tempDir.deleteRecursively()
    }

    @Test
    fun unprovisioned_ol_provider_fails_closed() {
        val provider = OlUnprovisionedSpeakerEmbeddingProvider(appContext)
        assertFalse(provider.modelSpec.isWeightsBundled)
        assertFalse(provider.isModelAvailable())
        val sample = generateSpeechLikePcm(seed = 1, durationSec = 1.5f)
        val result = provider.extractEmbedding(sample, 16000)
        assertTrue(result is EmbeddingExtractionResult.ModelNotProvisioned)
    }

    @Test
    fun quality_checker_rejects_short_silent_clipped_dc_noisy_and_bad_rate() {
        val checker = VoxAudioQualityChecker(AudioQualityConfig.ENROLLMENT_DEFAULT)

        val empty = checker.evaluate(ShortArray(0), 16000)
        assertEquals(QualityRejectionReason.EMPTY_OR_TOO_SHORT, (empty as QualityCheckResult.Rejected).reason)

        val tooShort = checker.evaluate(generateSpeechLikePcm(seed = 2, durationSec = 0.4f), 16000)
        assertEquals(QualityRejectionReason.EMPTY_OR_TOO_SHORT, (tooShort as QualityCheckResult.Rejected).reason)

        val badRate = checker.evaluate(generateSpeechLikePcm(seed = 3, durationSec = 1.5f), 44100)
        assertEquals(QualityRejectionReason.UNSUPPORTED_SAMPLE_RATE, (badRate as QualityCheckResult.Rejected).reason)

        val tooLong = checker.evaluate(ShortArray(16000 * 13), 16000)
        assertEquals(QualityRejectionReason.TOO_LONG, (tooLong as QualityCheckResult.Rejected).reason)

        val silent = checker.evaluate(ShortArray(16000 * 2) { 10 }, 16000)
        assertEquals(QualityRejectionReason.SILENT_OR_TOO_QUIET, (silent as QualityCheckResult.Rejected).reason)

        val clipped = ShortArray(16000 * 2) { i -> if (i % 2 == 0) 32700 else -32700 }
        val clipRes = checker.evaluate(clipped, 16000)
        assertEquals(QualityRejectionReason.EXCESSIVE_CLIPPING, (clipRes as QualityCheckResult.Rejected).reason)

        val dcOffset = ShortArray(16000 * 2) { i ->
            (8000 + (sin(2.0 * PI * 220.0 * i / 16000.0) * 3000)).toInt().toShort()
        }
        val dcRes = checker.evaluate(dcOffset, 16000)
        assertEquals(QualityRejectionReason.DC_OFFSET_CORRUPTED, (dcRes as QualityCheckResult.Rejected).reason)

        val constantNoise = generateConstantNoisePcm(seed = 42, durationSec = 2.0f, amplitude = 4000)
        val noiseRes = checker.evaluate(constantNoise, 16000)
        assertEquals(QualityRejectionReason.EXCESSIVE_NOISE, (noiseRes as QualityCheckResult.Rejected).reason)

        val clean = checker.evaluate(generateSpeechLikePcm(seed = 7, durationSec = 1.8f), 16000)
        assertTrue("Expected clean speech-like sample to pass quality check, got $clean", clean is QualityCheckResult.Accepted)
    }

    @Test
    fun enrollment_requires_consent_rejects_bad_and_inconsistent_samples_and_supports_cancel_reenroll() {
        val store = VoxVoiceProfileStore(tempDir, JvmAesGcmTestCipher())
        val antiSpoof = VoxAntiSpoofing()
        val provider = SimulatedTestEmbeddingProvider()
        val enrollment = VoxVoiceEnrollment(
            embeddingProvider = provider,
            profileStore = store,
            antiSpoofing = antiSpoof,
            config = EnrollmentConfig(requiredSamples = 3, minPairwiseConsistency = 0.60f, minMeanConsistency = 0.65f)
        )

        assertTrue(enrollment.startEnrollment(userConsent = false) is EnrollmentState.Failed)
        assertFalse(store.hasProfile())

        assertTrue(enrollment.startEnrollment(userConsent = true) is EnrollmentState.InProgress)

        val silentReject = enrollment.submitSample(ShortArray(16000 * 2), 16000)
        assertTrue(silentReject is EnrollmentSampleResult.Rejected)

        val ownerBase = basisVector(dim = 16, index = 0)
        val sample1 = generateSpeechLikePcm(seed = 10, durationSec = 1.6f)
        val sample2 = generateSpeechLikePcm(seed = 20, durationSec = 1.7f)
        val sample3 = generateSpeechLikePcm(seed = 30, durationSec = 1.8f)
        val impostorSample = generateSpeechLikePcm(seed = 99, durationSec = 1.6f)

        provider.nextEmbedding = perturbedVector(ownerBase, deltaIndex = 1, deltaAmount = 0.08f)
        assertTrue(enrollment.submitSample(sample1, 16000) is EnrollmentSampleResult.Accepted)

        val replayReject = enrollment.submitSample(sample1, 16000)
        assertTrue(replayReject is EnrollmentSampleResult.Rejected)

        provider.nextEmbedding = basisVector(dim = 16, index = 7)
        val inconsistentReject = enrollment.submitSample(impostorSample, 16000)
        assertTrue(inconsistentReject is EnrollmentSampleResult.Rejected)

        enrollment.cancelEnrollment()
        assertEquals(EnrollmentState.Cancelled, enrollment.getState())
        assertFalse(store.hasProfile())

        assertTrue(enrollment.resetAndReenroll(userConsent = true) is EnrollmentState.InProgress)

        provider.nextEmbedding = perturbedVector(ownerBase, deltaIndex = 1, deltaAmount = 0.05f)
        assertTrue(enrollment.submitSample(sample1, 16000) is EnrollmentSampleResult.Accepted)

        provider.nextEmbedding = perturbedVector(ownerBase, deltaIndex = 2, deltaAmount = 0.06f)
        assertTrue(enrollment.submitSample(sample2, 16000) is EnrollmentSampleResult.Accepted)

        provider.nextEmbedding = perturbedVector(ownerBase, deltaIndex = 3, deltaAmount = 0.04f)
        assertTrue(enrollment.submitSample(sample3, 16000) is EnrollmentSampleResult.Accepted)

        val completion = enrollment.finalizeEnrollment()
        assertTrue("Expected enrollment success, got $completion", completion is EnrollmentCompletionResult.Success)
        assertTrue(store.hasProfile())
    }

    @Test
    fun speaker_verification_distinguishes_owner_unknown_uncertain_missing_and_corrupted() {
        val cipher = JvmAesGcmTestCipher()
        val store = VoxVoiceProfileStore(tempDir, cipher)
        val provider = SimulatedTestEmbeddingProvider()
        val verifier = VoxSpeakerVerifier(
            embeddingProvider = provider,
            profileStore = store,
            similarityThreshold = 0.75f,
            ambiguityMargin = 0.05f
        )
        val audio = generateSpeechLikePcm(seed = 101, durationSec = 1.6f)

        assertEquals(VerificationDecision.ProfileMissing, verifier.verify(audio, 16000))

        val ownerVec = basisVector(dim = 16, index = 0)
        val profile = VoxSpeakerProfile(
            profileId = "owner-profile-1",
            schemaVersion = VoxVoiceProfileStore.SCHEMA_VERSION,
            modelId = provider.modelSpec.modelId,
            modelVersion = provider.modelSpec.version,
            embeddingDim = 16,
            enrolledSampleCount = 3,
            consistencyScore = 0.94f,
            createdAtEpochMs = 1_700_000_000_000L,
            l2NormalizedEmbedding = ownerVec.copyOf()
        )
        assertTrue(store.saveProfile(profile))
        val markerProfile = profile.copy(
            l2NormalizedEmbedding = VoxSpeakerMath.l2Normalize(FloatArray(16) { (it + 3.17f) })!!
        )
        val markerText = markerProfile.toString()
        assertFalse(markerText.contains("l2NormalizedEmbedding"))
        assertFalse(markerText.contains(markerProfile.l2NormalizedEmbedding[0].toString().take(6)))

        provider.nextEmbedding = perturbedVector(ownerVec, deltaIndex = 1, deltaAmount = 0.1f)
        val verified = verifier.verify(audio, 16000)
        assertTrue("Expected Verified, got $verified", verified is VerificationDecision.Verified)
        assertTrue((verified as VerificationDecision.Verified).latencyMs >= 0f)

        provider.nextEmbedding = basisVector(dim = 16, index = 5)
        val rejected = verifier.verify(audio, 16000)
        assertTrue("Expected Rejected, got $rejected", rejected is VerificationDecision.Rejected)

        provider.nextEmbedding = vectorWithCosine(dim = 16, targetCosine = 0.75f)
        val uncertain = verifier.verify(audio, 16000)
        assertTrue("Expected Uncertain, got $uncertain", uncertain is VerificationDecision.Uncertain)

        val noisy = generateConstantNoisePcm(seed = 55, durationSec = 1.5f, amplitude = 4000)
        provider.nextEmbedding = ownerVec.copyOf()
        val qualityRejected = verifier.verify(noisy, 16000)
        assertTrue(qualityRejected is VerificationDecision.QualityRejected)

        verifier.similarityThreshold = 0.10f
        assertEquals(VoxSpeakerVerifier.MIN_THRESHOLD, verifier.similarityThreshold, 0.0001f)
        verifier.similarityThreshold = 0.99f
        assertEquals(VoxSpeakerVerifier.MAX_THRESHOLD, verifier.similarityThreshold, 0.0001f)

        val otherModelProvider = SimulatedTestEmbeddingProvider(
            modelSpec = provider.modelSpec.copy(modelId = "different_model")
        )
        val mismatchedVerifier = VoxSpeakerVerifier(otherModelProvider, store)
        assertTrue(mismatchedVerifier.verify(audio, 16000) is VerificationDecision.ProfileCorrupted)
    }

    @Test
    fun antispoofing_blocks_exact_and_near_duplicate_replays_and_enforces_challenges() {
        var fakeTimeMs = 1_000_000L
        val antiSpoof = VoxAntiSpoofing(clockMs = { fakeTimeMs })

        val liveAudio = generateSpeechLikePcm(seed = 200, durationSec = 1.6f)
        val first = antiSpoof.evaluate(liveAudio, 16000)
        assertEquals("Expected live-like sample to pass: ${first.reason}", SpoofCheckStatus.PASS, first.status)

        val exactReplay = antiSpoof.evaluate(liveAudio, 16000)
        assertEquals(SpoofCheckStatus.REJECTED, exactReplay.status)

        val gainScaledReplay = ShortArray(liveAudio.size) { i ->
            (liveAudio[i] * 0.92f).toInt().toShort()
        }
        val nearDup = antiSpoof.evaluate(gainScaledReplay, 16000)
        assertEquals(SpoofCheckStatus.REJECTED, nearDup.status)

        val flatWave = ShortArray(16000 * 2) { i ->
            if ((i / 10) % 2 == 0) 12000 else -12000
        }
        val compressed = antiSpoof.evaluate(flatWave, 16000)
        assertEquals(SpoofCheckStatus.UNCERTAIN, compressed.status)

        val c1 = antiSpoof.issueChallenge()
        val c2 = antiSpoof.issueChallenge()
        assertNotEquals(c1.challengeId, c2.challengeId)
        assertNotEquals(c1.nonceHex, c2.nonceHex)

        assertFalse(antiSpoof.verifyAndConsumeChallenge(c1.challengeId, "wrong phrase here"))
        assertFalse(antiSpoof.verifyAndConsumeChallenge(c1.challengeId, c1.challengePhrase))

        val c3 = antiSpoof.issueChallenge()
        assertTrue(antiSpoof.verifyAndConsumeChallenge(c3.challengeId, c3.challengePhrase))
        assertFalse(antiSpoof.verifyAndConsumeChallenge(c3.challengeId, c3.challengePhrase))

        val c4 = antiSpoof.issueChallenge()
        fakeTimeMs += VoxAntiSpoofing.DEFAULT_CHALLENGE_TTL_MS + 1000L
        assertFalse(antiSpoof.verifyAndConsumeChallenge(c4.challengeId, c4.challengePhrase))
    }

    @Test
    fun encrypted_profile_store_roundtrip_tamper_detection_and_secure_delete() {
        val cipher = JvmAesGcmTestCipher()
        val store = VoxVoiceProfileStore(tempDir, cipher)

        val ownerVec = VoxSpeakerMath.l2Normalize(FloatArray(16) { (it + 1).toFloat() })!!
        val original = VoxSpeakerProfile(
            profileId = "secret-owner-uuid-1234",
            schemaVersion = VoxVoiceProfileStore.SCHEMA_VERSION,
            modelId = OlSpeakerModelContract.OL_SPEAKER_PENDING_SPEC.modelId,
            modelVersion = OlSpeakerModelContract.OL_SPEAKER_PENDING_SPEC.version,
            embeddingDim = ownerVec.size,
            enrolledSampleCount = 4,
            consistencyScore = 0.91f,
            createdAtEpochMs = 1_700_000_123_456L,
            l2NormalizedEmbedding = ownerVec.copyOf()
        )
        assertTrue(store.saveProfile(original))

        val encFile = File(tempDir, VoxVoiceProfileStore.PROFILE_FILE_NAME)
        assertTrue(encFile.exists())
        val rawDiskBytes = encFile.readBytes()
        val rawDiskString = String(rawDiskBytes, Charsets.ISO_8859_1)
        assertFalse("Profile ID must not appear in plaintext on disk", rawDiskString.contains("secret-owner-uuid-1234"))
        assertFalse(
            "Model ID must not appear in plaintext on disk",
            rawDiskString.contains(OlSpeakerModelContract.OL_SPEAKER_PENDING_SPEC.modelId)
        )

        val loaded = store.loadProfile()
        assertTrue(loaded is ProfileLoadResult.Loaded)
        val loadedProfile = (loaded as ProfileLoadResult.Loaded).profile
        assertEquals(original.profileId, loadedProfile.profileId)
        assertTrue(VoxSpeakerMath.cosineSimilarity(original.l2NormalizedEmbedding, loadedProfile.l2NormalizedEmbedding) > 0.9999f)

        val tampered = rawDiskBytes.copyOf()
        tampered[tampered.size - 1] = (tampered[tampered.size - 1].toInt() xor 0xFF).toByte()
        encFile.writeBytes(tampered)
        assertTrue(store.loadProfile() is ProfileLoadResult.Corrupted)

        encFile.writeBytes(byteArrayOf(0x00, 0x01, 0x02, 0x03))
        assertTrue(store.loadProfile() is ProfileLoadResult.Corrupted)

        assertTrue(store.saveProfile(original))
        cipher.rotateKey()
        assertTrue(store.loadProfile() is ProfileLoadResult.Corrupted)

        assertTrue(store.deleteProfile())
        assertFalse(encFile.exists())
        assertTrue(cipher.deleteKeyCalled)
        assertEquals(ProfileLoadResult.NotEnrolled, store.loadProfile())
    }

    @Test
    fun all_command_entry_points_block_execution_when_unauthenticated() {
        val directResult = CommandExecutor.execute(appContext, "flashlight on")
        assertFalse("Direct CommandExecutor.execute must fail closed", directResult.succeeded)

        val nullTokenResult = CommandExecutor.executeWithToken(appContext, "flashlight on", null)
        assertFalse("executeWithToken(null) must fail closed", nullTokenResult.succeeded)

        val audio = generateSpeechLikePcm(seed = 505, durationSec = 1.6f)
        val withAudioWhileUnprovisioned = CommandExecutor.execute(appContext, "what time is it", pcm16 = audio)
        assertFalse("Must fail closed when OL speaker engine is unprovisioned", withAudioWhileUnprovisioned.succeeded)
    }

    @Test
    fun authorization_gate_enforces_single_use_command_bound_expiring_tokens_and_sensitivity_policy() {
        var fakeNanos = 1_000_000_000L
        val cipher = JvmAesGcmTestCipher()
        val store = VoxVoiceProfileStore(tempDir, cipher)
        val provider = SimulatedTestEmbeddingProvider()
        val antiSpoof = VoxAntiSpoofing()
        val enrollment = VoxVoiceEnrollment(provider, store, antiSpoofing = antiSpoof)
        val verifier = VoxSpeakerVerifier(provider, store)
        val authManager = VoxAuthenticationManager(enrollment, verifier, antiSpoof, store, provider)
        val gate = VoxAuthorizationGate(authManager, tokenTtlNanos = 5_000_000_000L, nanoClock = { fakeNanos })
        VoxAuthorizationGateRegistry.install(gate)

        val ownerVec = basisVector(dim = 16, index = 0)
        assertTrue(
            store.saveProfile(
                VoxSpeakerProfile(
                    profileId = "gate-owner",
                    schemaVersion = VoxVoiceProfileStore.SCHEMA_VERSION,
                    modelId = provider.modelSpec.modelId,
                    modelVersion = provider.modelSpec.version,
                    embeddingDim = 16,
                    enrolledSampleCount = 3,
                    consistencyScore = 0.96f,
                    createdAtEpochMs = 1_700_000_000_000L,
                    l2NormalizedEmbedding = ownerVec.copyOf()
                )
            )
        )

        val tokenForTime = gate.mintToken("what time is it", CommandSensitivity.STANDARD, false)
        assertFalse(CommandExecutor.executeWithToken(appContext, "flashlight on", tokenForTime).succeeded)

        val oneTime = gate.mintToken("what time is it", CommandSensitivity.STANDARD, false)
        assertTrue(CommandExecutor.executeWithToken(appContext, "what time is it", oneTime).succeeded)
        assertFalse("Reused token must be rejected", CommandExecutor.executeWithToken(appContext, "what time is it", oneTime).succeeded)

        val expiring = gate.mintToken("what time is it", CommandSensitivity.STANDARD, false)
        fakeNanos += 6_000_000_000L
        assertFalse("Expired token must be rejected", CommandExecutor.executeWithToken(appContext, "what time is it", expiring).succeeded)

        provider.nextEmbedding = ownerVec.copyOf()
        val sensitiveAudio = generateSpeechLikePcm(seed = 301, durationSec = 1.6f)
        val sensitiveBlocked = CommandExecutor.execute(
            context = appContext,
            rawPhrase = "open settings",
            pcm16 = sensitiveAudio,
            additionalConfirmationGranted = false
        )
        assertFalse("Sensitive command must require extra confirmation", sensitiveBlocked.succeeded)
        assertEquals("Confirmation Required", sensitiveBlocked.title)

        provider.nextEmbedding = ownerVec.copyOf()
        val standardAudio = generateSpeechLikePcm(seed = 302, durationSec = 1.7f)
        val standardOk = CommandExecutor.execute(
            context = appContext,
            rawPhrase = "what time is it",
            pcm16 = standardAudio
        )
        assertTrue("Verified owner standard command should succeed: ${standardOk.subtitle}", standardOk.succeeded)

        provider.nextEmbedding = basisVector(dim = 16, index = 9)
        val impostorAudio = generateSpeechLikePcm(seed = 303, durationSec = 1.6f)
        val impostorBlocked = CommandExecutor.execute(
            context = appContext,
            rawPhrase = "what time is it",
            pcm16 = impostorAudio
        )
        assertFalse("Impostor must be blocked", impostorBlocked.succeeded)

        provider.nextEmbedding = ownerVec.copyOf()
        val replayBlocked = CommandExecutor.execute(
            context = appContext,
            rawPhrase = "what time is it",
            pcm16 = standardAudio
        )
        assertFalse("Replay must be blocked", replayBlocked.succeeded)
        assertEquals("Replay Blocked", replayBlocked.title)

        val missingOutcome = authManager.authenticateCommand("what time is it", pcm16 = null)
        assertEquals(DenialCode.AUDIO_MISSING, (missingOutcome as com.vox.assistant.ol.auth.AuthenticationOutcome.Denied).code)
    }

    @Test
    fun pending_confirmation_stages_only_after_verification_and_enforces_single_use_and_expiry() {
        // 1. Unprovisioned provider must NEVER stage a confirmation challenge.
        val unprovGate = VoxAuthorizationGateRegistry.get(appContext)
        val unprovRes = CommandExecutor.execute(
            context = appContext,
            rawPhrase = "open settings",
            pcm16 = generateSpeechLikePcm(seed = 810, durationSec = 1.6f)
        )
        assertFalse(unprovRes.succeeded)
        assertEquals(null, unprovGate.latestPendingChallenge())

        // 2. Provisioned & verified owner speaking a SENSITIVE command stages a single-use challenge.
        var fakeNanos = 10_000_000_000L
        val store = VoxVoiceProfileStore(tempDir, JvmAesGcmTestCipher())
        val provider = SimulatedTestEmbeddingProvider()
        val antiSpoof = VoxAntiSpoofing()
        val enrollment = VoxVoiceEnrollment(provider, store, antiSpoofing = antiSpoof)
        val verifier = VoxSpeakerVerifier(provider, store)
        val authManager = VoxAuthenticationManager(enrollment, verifier, antiSpoof, store, provider)
        val gate = VoxAuthorizationGate(
            authManager = authManager,
            tokenTtlNanos = 5_000_000_000L,
            pendingConfirmationTtlNanos = 15_000_000_000L,
            nanoClock = { fakeNanos }
        )
        VoxAuthorizationGateRegistry.install(gate)

        val ownerVec = basisVector(dim = 16, index = 0)
        assertTrue(
            store.saveProfile(
                VoxSpeakerProfile(
                    profileId = "confirm-owner",
                    schemaVersion = VoxVoiceProfileStore.SCHEMA_VERSION,
                    modelId = provider.modelSpec.modelId,
                    modelVersion = provider.modelSpec.version,
                    embeddingDim = 16,
                    enrolledSampleCount = 3,
                    consistencyScore = 0.95f,
                    createdAtEpochMs = 1_700_000_000_000L,
                    l2NormalizedEmbedding = ownerVec.copyOf()
                )
            )
        )

        provider.nextEmbedding = ownerVec.copyOf()
        val blocked = CommandExecutor.execute(
            context = appContext,
            rawPhrase = "what time is it", // actually let's test sensitive "delete account"
            pcm16 = generateSpeechLikePcm(seed = 811, durationSec = 1.6f)
        )
        assertTrue(blocked.succeeded)
        assertEquals(null, gate.latestPendingChallenge())

        provider.nextEmbedding = ownerVec.copyOf()
        val sensitive = CommandExecutor.execute(
            context = appContext,
            rawPhrase = "open settings",
            pcm16 = generateSpeechLikePcm(seed = 812, durationSec = 1.6f),
            additionalConfirmationGranted = false
        )
        assertEquals("Confirmation Required", sensitive.title)
        val challenge = gate.latestPendingChallenge()
        assertTrue(challenge != null)

        // Mismatched phrase consumes/blocks safely; single-use prevents replay.
        val wrongPhrase = gate.confirmPendingAndExecute(
            context = appContext,
            nonce = challenge!!.nonce,
            expectedPhrase = "what time is it",
            executor = CommandExecutor::executeWithToken
        )
        assertFalse(wrongPhrase.succeeded)
        assertEquals(null, gate.latestPendingChallenge())

        // Re-stage and confirm validly once.
        provider.nextEmbedding = ownerVec.copyOf()
        CommandExecutor.execute(
            context = appContext,
            rawPhrase = "set timer for 2 minutes",
            pcm16 = generateSpeechLikePcm(seed = 813, durationSec = 1.6f),
            additionalConfirmationGranted = false
        )
        val challenge2 = gate.latestPendingChallenge()!!
        var executedPhrase: String? = null
        val confirmed = gate.confirmPendingAndExecute(appContext, challenge2.nonce) { ctx, phrase, token ->
            executedPhrase = phrase
            CommandExecutionResult("Confirmed", phrase, "ok", gate.consumeToken(token, phrase))
        }
        assertTrue(confirmed.succeeded)
        assertEquals("set timer for 2 minutes", executedPhrase)
        // Reusing nonce fails closed.
        val replayConfirm = gate.confirmPendingAndExecute(appContext, challenge2.nonce, executor = CommandExecutor::executeWithToken)
        assertFalse(replayConfirm.succeeded)

        // Expiry rejects challenge safely.
        provider.nextEmbedding = ownerVec.copyOf()
        CommandExecutor.execute(
            context = appContext,
            rawPhrase = "open wifi",
            pcm16 = generateSpeechLikePcm(seed = 814, durationSec = 1.6f)
        )
        val challenge3 = gate.latestPendingChallenge()!!
        fakeNanos += 20_000_000_000L
        assertEquals(null, gate.latestPendingChallenge())
        val expiredConfirm = gate.confirmPendingAndExecute(appContext, challenge3.nonce, executor = CommandExecutor::executeWithToken)
        assertFalse(expiredConfirm.succeeded)
    }

    private class SimulatedTestEmbeddingProvider(
        override val modelSpec: SpeakerModelSpec = OlSpeakerModelContract.OL_SPEAKER_PENDING_SPEC.copy(
            modelId = "simulated_test_provider_not_real_model",
            embeddingDimension = 16,
            isWeightsBundled = false
        )
    ) : SpeakerEmbeddingProvider {
        var nextEmbedding: FloatArray = basisVector(16, 0)

        override fun isModelAvailable(): Boolean = true

        override fun extractEmbedding(pcm16: ShortArray, sampleRateHz: Int): EmbeddingExtractionResult {
            return EmbeddingExtractionResult.Success(nextEmbedding.copyOf(), latencyMs = 1.0f)
        }
    }

    private class JvmAesGcmTestCipher : ProfileCipher {
        private var key: SecretKey = generateKey()
        var deleteKeyCalled = false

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
            deleteKeyCalled = true
            key = generateKey()
        }

        fun rotateKey() {
            key = generateKey()
        }

        private fun generateKey(): SecretKey {
            val kg = KeyGenerator.getInstance("AES")
            kg.init(256)
            return kg.generateKey()
        }
    }

    @Test
    fun backup_and_data_extraction_rules_exclude_private_storage() {
        val backupCandidates = listOf(
            File("src/main/res/xml/backup_rules.xml"),
            File("app/src/main/res/xml/backup_rules.xml")
        )
        val extractionCandidates = listOf(
            File("src/main/res/xml/data_extraction_rules.xml"),
            File("app/src/main/res/xml/data_extraction_rules.xml")
        )
        val backupXml = backupCandidates.firstOrNull { it.isFile }?.readText()
            ?: error("Missing backup_rules.xml")
        val extractionXml = extractionCandidates.firstOrNull { it.isFile }?.readText()
            ?: error("Missing data_extraction_rules.xml")

        val requiredExclusions = listOf(
            """domain="file" path="vox_biometric/"""",
            """domain="file" path="wake_calibration/"""",
            """domain="file" path="models/"""",
            """domain="database" path="vox_command_offline.db""""
        )
        for (rule in requiredExclusions) {
            assertTrue("backup_rules.xml missing $rule", backupXml.contains(rule))
            assertTrue("data_extraction_rules.xml missing $rule", extractionXml.contains(rule))
        }
        assertFalse(backupXml.contains("vox_command_settings"))
        assertFalse(extractionXml.contains("vox_command_settings"))
    }

    companion object {
        private fun basisVector(dim: Int, index: Int): FloatArray =
            FloatArray(dim) { if (it == index) 1f else 0f }

        private fun perturbedVector(base: FloatArray, deltaIndex: Int, deltaAmount: Float): FloatArray {
            val out = base.copyOf()
            out[deltaIndex] += deltaAmount
            return VoxSpeakerMath.l2Normalize(out)!!
        }

        private fun vectorWithCosine(dim: Int, targetCosine: Float): FloatArray {
            val out = FloatArray(dim)
            out[0] = targetCosine
            out[1] = kotlin.math.sqrt((1.0 - targetCosine * targetCosine).coerceAtLeast(0.0)).toFloat()
            return VoxSpeakerMath.l2Normalize(out)!!
        }

        private fun generateSpeechLikePcm(seed: Int, durationSec: Float, sampleRateHz: Int = 16000): ShortArray {
            val count = (durationSec * sampleRateHz).toInt()
            val out = ShortArray(count)
            val baseFreq = 180.0 + (seed % 7) * 28.0
            val phaseOffset = seed * 0.73
            val burstPeriod = sampleRateHz * (0.28 + (seed % 5) * 0.06)
            val burstDuty = 0.52 + (seed % 3) * 0.08

            for (i in 0 until count) {
                val t = i.toDouble() / sampleRateHz
                val posInBurst = ((i + seed * 313) % burstPeriod) / burstPeriod
                val env = when {
                    posInBurst < burstDuty -> {
                        val u = posInBurst / burstDuty
                        0.25 + 0.75 * sin(PI * u) * (0.7 + 0.3 * sin(2.0 * PI * (3.0 + seed % 4) * t))
                    }
                    else -> 0.01
                }
                val voice =
                    0.45 * sin(2.0 * PI * baseFreq * t + phaseOffset) +
                        0.28 * sin(2.0 * PI * (baseFreq * 3.0 + 40.0) * t) +
                        0.15 * cos(2.0 * PI * 1450.0 * t + phaseOffset) +
                        0.12 * sin(2.0 * PI * 4850.0 * t)
                val sample = (env * voice * 18000.0).toInt().coerceIn(-32000, 32000)
                out[i] = sample.toShort()
            }
            return out
        }

        private fun generateConstantNoisePcm(seed: Int, durationSec: Float, amplitude: Int): ShortArray {
            val rng = java.util.Random(seed.toLong())
            return ShortArray((durationSec * 16000).toInt()) {
                ((rng.nextFloat() * 2f - 1f) * amplitude).toInt().toShort()
            }
        }
    }
}
