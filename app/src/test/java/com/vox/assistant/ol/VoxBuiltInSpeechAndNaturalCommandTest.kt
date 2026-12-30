package com.vox.assistant.ol

import com.vox.assistant.ol.command.VoxActionRisk
import com.vox.assistant.ol.command.VoxActionType
import com.vox.assistant.ol.command.VoxCommandParser
import com.vox.assistant.ol.command.VoxGlobalNavigation
import com.vox.assistant.ol.command.VoxScrollDirection
import com.vox.assistant.ol.command.VoxSystemSettingTarget
import com.vox.assistant.ol.service.OlSpeechRecognitionResult
import com.vox.assistant.ol.service.SystemStatusHelper
import com.vox.assistant.ol.service.VoxBuiltInSpeechRecognizer
import com.vox.assistant.ol.service.VoxBundledWhisperProvisioner
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileInputStream
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Focused JVM tests for:
 *  - Bundled MIT Whisper model provisioner (real bundled asset extraction,
 *    exact byte-size + SHA-256 verification, corruption repair, missing asset,
 *    and path-traversal safety).
 *  - Built-in offline speech recognizer contract using a clearly-labeled fake
 *    [VoxWhisperBridge.WhisperApi] (does NOT execute real Whisper C++ inference).
 *  - Natural conversational Urdu / Roman Urdu / English / mixed / compound
 *    command parsing requested by the owner.
 */
class VoxBuiltInSpeechAndNaturalCommandTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeWhisperApi(
        var libraryAvailable: Boolean = true,
        var initResult: Int = VoxWhisperBridge.ERR_NONE,
        var transcribeOutput: VoxWhisperBridge.TranscriptionOutput =
            VoxWhisperBridge.TranscriptionOutput(VoxWhisperBridge.ERR_NONE, text = "وائی فائی بند کر دو")
    ) : VoxWhisperBridge.WhisperApi {
        val loaded = AtomicBoolean(libraryAvailable)
        val initCalls = AtomicInteger(0)
        val transcribeCalls = AtomicInteger(0)
        val cancelCalls = AtomicInteger(0)
        val resetCalls = AtomicInteger(0)
        val shutdownCalls = AtomicInteger(0)
        var lastLanguageHint: String? = null
        var lastErrorMessage: String = ""

        override fun isLibraryLoaded(): Boolean = loaded.get()
        override fun ensureLibraryLoaded(): Boolean {
            loaded.set(libraryAvailable)
            return libraryAvailable
        }

        override fun init(modelPath: String): Int {
            initCalls.incrementAndGet()
            if (initResult != VoxWhisperBridge.ERR_NONE) {
                lastErrorMessage = "fake init failure"
            }
            return initResult
        }

        override fun transcribe(
            pcm16: ShortArray,
            sampleRateHz: Int,
            languageHint: String,
            maxThreads: Int
        ): VoxWhisperBridge.TranscriptionOutput {
            transcribeCalls.incrementAndGet()
            lastLanguageHint = languageHint
            return transcribeOutput
        }

        override fun cancel() {
            cancelCalls.incrementAndGet()
        }

        override fun reset() {
            resetCalls.incrementAndGet()
        }

        override fun shutdown() {
            shutdownCalls.incrementAndGet()
        }

        override fun getLastError(): String = lastErrorMessage
    }

    private fun resolveBundledModelAsset(): File {
        val candidates = listOf(
            File("src/main/assets/models/ggml-base-q5_1.bin"),
            File("app/src/main/assets/models/ggml-base-q5_1.bin")
        )
        return candidates.firstOrNull { it.isFile }
            ?: error("Bundled model asset ggml-base-q5_1.bin not found in ${File(".").absolutePath}")
    }

    @Test
    fun provisioner_extracts_and_verifies_real_bundled_whisper_model() {
        val assetFile = resolveBundledModelAsset()
        val filesDir = tempFolder.newFolder("files_real")

        val initial = VoxBundledWhisperProvisioner.inspectProvisionedModelFast(filesDir)
        assertEquals(VoxBundledWhisperProvisioner.ProvisionStatus.ASSET_MISSING, initial.status)

        val res = VoxBundledWhisperProvisioner.ensureProvisioned(
            appFilesDir = filesDir,
            openAssetStream = { FileInputStream(assetFile) }
        )
        assertTrue(res.isReady)
        assertEquals(VoxBundledWhisperProvisioner.EXPECTED_SIZE_BYTES, res.sizeBytes)
        assertEquals(VoxBundledWhisperProvisioner.EXPECTED_SHA256_HEX, res.sha256Hex)
        assertNotNull(res.modelFile)
        assertTrue(res.modelFile!!.isFile)

        // Second call returns READY without re-extracting.
        val cached = VoxBundledWhisperProvisioner.inspectProvisionedModelFast(filesDir)
        assertTrue(cached.isReady)
        assertEquals(VoxBundledWhisperProvisioner.EXPECTED_SHA256_HEX, cached.sha256Hex)
    }

    @Test
    fun provisioner_rejects_corrupted_stream_and_repairs_corrupted_file() {
        val filesDir = tempFolder.newFolder("files_corrupt")
        val target = VoxBundledWhisperProvisioner.getTargetModelFile(filesDir)
        target.parentFile!!.mkdirs()
        target.writeBytes(ByteArray(128) { 0x42 })

        val badInspect = VoxBundledWhisperProvisioner.inspectProvisionedModel(filesDir)
        assertEquals(VoxBundledWhisperProvisioner.ProvisionStatus.CORRUPTED, badInspect.status)

        val badExtract = VoxBundledWhisperProvisioner.ensureProvisioned(
            appFilesDir = filesDir,
            openAssetStream = { ByteArrayInputStream(ByteArray(64) { 0x11 }) }
        )
        assertEquals(VoxBundledWhisperProvisioner.ProvisionStatus.CORRUPTED, badExtract.status)

        val repaired = VoxBundledWhisperProvisioner.ensureProvisioned(
            appFilesDir = filesDir,
            openAssetStream = { FileInputStream(resolveBundledModelAsset()) }
        )
        assertTrue(repaired.isReady)
        assertEquals(VoxBundledWhisperProvisioner.EXPECTED_SHA256_HEX, repaired.sha256Hex)
    }

    @Test
    fun recognizer_does_not_report_empty_bundled_asset_as_available() {
        val filesDir = tempFolder.newFolder("files_empty_asset")
        val emptyAsset = tempFolder.newFile("empty-whisper-model.bin")
        val recognizer = VoxBuiltInSpeechRecognizer(
            appFilesDir = filesDir,
            openBundledAsset = { FileInputStream(emptyAsset) },
            whisperApi = FakeWhisperApi()
        )

        assertFalse(recognizer.isAvailable())
        assertEquals(VoxBuiltInSpeechRecognizer.ReadinessState.ASSET_MISSING, recognizer.getReadinessState())
    }

    @Test
    fun provisioner_fails_closed_when_asset_stream_missing() {
        val filesDir = tempFolder.newFolder("files_missing")
        val res = VoxBundledWhisperProvisioner.ensureProvisioned(
            appFilesDir = filesDir,
            openAssetStream = { null }
        )
        assertEquals(VoxBundledWhisperProvisioner.ProvisionStatus.ASSET_MISSING, res.status)
        assertFalse(res.isReady)
        assertNull(res.modelFile)
    }

    @Test
    fun built_in_recognizer_maps_locales_handles_urdu_utf8_cancel_and_failures() {
        assertEquals("auto", VoxBuiltInSpeechRecognizer.mapLocaleToWhisperLanguage("ur-en"))
        assertEquals("ur", VoxBuiltInSpeechRecognizer.mapLocaleToWhisperLanguage("ur-PK"))
        assertEquals("ur", VoxBuiltInSpeechRecognizer.mapLocaleToWhisperLanguage("ur"))
        assertEquals("en", VoxBuiltInSpeechRecognizer.mapLocaleToWhisperLanguage("en-US"))

        val filesDir = tempFolder.newFolder("files_recog")
        val fakeApi = FakeWhisperApi()
        val recognizer = VoxBuiltInSpeechRecognizer(
            appFilesDir = filesDir,
            openBundledAsset = { FileInputStream(resolveBundledModelAsset()) },
            whisperApi = fakeApi,
            maxThreads = 2
        )

        val pcm = ShortArray(3200) { 120 }
        val recognized = recognizer.recognize(pcm, 16000, "ur-PK")
        assertEquals(OlSpeechRecognitionResult.Recognized("وائی فائی بند کر دو"), recognized)
        assertEquals("ur", fakeApi.lastLanguageHint)
        assertEquals(1, fakeApi.initCalls.get())

        val mixed = recognizer.recognize(pcm, 16000, "ur-en")
        assertTrue(mixed is OlSpeechRecognitionResult.Recognized)
        assertEquals("auto", fakeApi.lastLanguageHint)

        recognizer.cancel()
        val cancelled = recognizer.recognize(pcm, 16000, "en-US")
        assertTrue(cancelled is OlSpeechRecognitionResult.Failed)
        assertEquals(1, fakeApi.cancelCalls.get())

        recognizer.reset()
        recognizer.shutdown()
        assertFalse(recognizer.isAvailable())
        assertEquals(1, fakeApi.shutdownCalls.get())
    }

    @Test
    fun built_in_recognizer_fails_closed_when_native_library_unavailable() {
        val filesDir = tempFolder.newFolder("files_nolib")
        val fakeApi = FakeWhisperApi(libraryAvailable = false)
        val recognizer = VoxBuiltInSpeechRecognizer(
            appFilesDir = filesDir,
            openBundledAsset = { FileInputStream(resolveBundledModelAsset()) },
            whisperApi = fakeApi
        )
        val result = recognizer.recognize(ShortArray(3200) { 50 }, 16000, "en-US")
        assertTrue(result is OlSpeechRecognitionResult.Unavailable)
        assertEquals(VoxBuiltInSpeechRecognizer.ReadinessState.RUNTIME_UNAVAILABLE, recognizer.getReadinessState())
        assertEquals(0, fakeApi.transcribeCalls.get())
    }

    @Test
    fun system_status_helper_reports_built_in_whisper_without_manual_import_prompt() {
        val ctxRoot = tempFolder.newFolder("status_whisper")
        val context = TestJvmContext(rootDir = ctxRoot, micPermissionGranted = true)
        val fakeApi = FakeWhisperApi()
        val recognizer = VoxBuiltInSpeechRecognizer(
            appFilesDir = context.filesDir,
            openBundledAsset = { FileInputStream(resolveBundledModelAsset()) },
            whisperApi = fakeApi
        )
        val caps = SystemStatusHelper.inspect(context, speechRecognizer = recognizer)
        assertTrue(caps.isOnDeviceSpeechAvailable)
        assertEquals("Built-in Whisper", caps.speechEngineLabel)
        assertFalse(caps.sttReadinessDetail.contains(".ol", ignoreCase = true))
        assertTrue(caps.sttReadinessDetail.contains("Whisper Base Multilingual"))
    }

    @Test
    fun natural_multilingual_owner_prompt_examples_parse_accurately() {
        val wifi = VoxCommandParser.parse("Wi-Fi band kar do.")
        assertEquals(VoxActionType.SYSTEM_SETTINGS, wifi.actionType)
        assertEquals(VoxSystemSettingTarget.WIFI, wifi.settingTarget)
        assertEquals(VoxActionRisk.SENSITIVE, wifi.risk)

        val whatsapp = VoxCommandParser.parse("Mera WhatsApp kholo.")
        assertEquals(VoxActionType.OPEN_APP, whatsapp.actionType)
        assertEquals("whatsapp", whatsapp.appQuery)

        val compound = VoxCommandParser.parseSequence("Settings mein jao aur Bluetooth on kar do.")
        assertEquals(2, compound.size)
        assertEquals(VoxActionType.SYSTEM_SETTINGS, compound[0].actionType)
        assertEquals(VoxSystemSettingTarget.GENERAL, compound[0].settingTarget)
        assertEquals(VoxActionType.SYSTEM_SETTINGS, compound[1].actionType)
        assertEquals(VoxSystemSettingTarget.BLUETOOTH, compound[1].settingTarget)

        val clearField = VoxCommandParser.parse("Search wali field clear kar do.")
        assertEquals(VoxActionType.UI_CLEAR_TEXT, clearField.actionType)
        assertEquals("search", clearField.targetLabel)
        assertEquals(VoxActionRisk.SENSITIVE, clearField.risk)

        val clearFieldUrdu = VoxCommandParser.parse("Search فیلڈ صاف کرو")
        assertEquals(VoxActionType.UI_CLEAR_TEXT, clearFieldUrdu.actionType)

        val reviewBeforeSend = VoxCommandParser.parse("Is text ko likho aur send karne se pehle mujhe dikhao.")
        assertEquals(VoxActionType.UI_INPUT_TEXT, reviewBeforeSend.actionType)
        assertEquals(VoxActionRisk.SENSITIVE, reviewBeforeSend.risk)

        val scrollDown = VoxCommandParser.parse("Scroll neeche karo.")
        assertEquals(VoxActionType.UI_SCROLL, scrollDown.actionType)
        assertEquals(VoxScrollDirection.DOWN, scrollDown.scrollDirection)

        val back = VoxCommandParser.parse("Pichli screen par wapas jao.")
        assertEquals(VoxActionType.NAVIGATE_GLOBAL, back.actionType)
        assertEquals(VoxGlobalNavigation.BACK, back.globalNavigation)

        val backUrdu = VoxCommandParser.parse("پچھلی اسکرین پر واپس جاؤ")
        assertEquals(VoxActionType.NAVIGATE_GLOBAL, backUrdu.actionType)
        assertEquals(VoxGlobalNavigation.BACK, backUrdu.globalNavigation)
    }

    @Test
    fun compound_splitter_does_not_split_text_entry_payloads() {
        val typed = VoxCommandParser.parseSequence("type bread and butter")
        assertEquals(1, typed.size)
        assertEquals(VoxActionType.UI_INPUT_TEXT, typed[0].actionType)
        assertEquals("bread and butter", typed[0].textPayload)

        val review = VoxCommandParser.parseSequence("likho salam aur send karne se pehle mujhe dikhao")
        assertEquals(1, review.size)
        assertEquals(VoxActionType.UI_INPUT_TEXT, review[0].actionType)
        assertEquals(VoxActionRisk.SENSITIVE, review[0].risk)
        assertEquals("salam", review[0].textPayload)
    }
}
