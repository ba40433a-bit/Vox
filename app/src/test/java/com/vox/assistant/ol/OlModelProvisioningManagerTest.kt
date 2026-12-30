package com.vox.assistant.ol

import com.vox.assistant.ol.service.OlModelContainerValidator
import com.vox.assistant.ol.service.OlModelProvisioningManager
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.security.MessageDigest

class OlModelProvisioningManagerTest {

    private lateinit var tempDir: File
    private lateinit var filesDir: File

    @Before
    fun setUp() {
        tempDir = Files.createTempDirectory("vox_provisioning_test").toFile()
        filesDir = File(tempDir, "files").apply { mkdirs() }
    }

    @After
    fun tearDown() {
        tempDir.deleteRecursively()
    }

    private fun buildValidMinimalContainer(): ByteArray {
        val sections = listOf(
            0x0001 to ByteArray(16) { 0x41 },
            0x0008 to ByteArray(16) { 0x00 }
        )
        val tableOffset = 128
        var cursor = 128 + sections.size * 32
        cursor = if (cursor % 64 == 0) cursor else cursor + (64 - cursor % 64)
        val offsets = IntArray(sections.size)
        for (i in sections.indices) {
            offsets[i] = cursor
            val next = cursor + sections[i].second.size
            cursor = if (next % 64 == 0) next else next + (64 - next % 64)
        }
        val out = ByteArray(cursor)
        val magic = byteArrayOf(
            'O'.code.toByte(), 'L'.code.toByte(), 'V'.code.toByte(), 'O'.code.toByte(),
            'I'.code.toByte(), 'C'.code.toByte(), 'E'.code.toByte(), 0
        )
        System.arraycopy(magic, 0, out, 0, magic.size)
        val buf = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(0x08, 1)
        buf.putInt(0x0C, 128)
        buf.putInt(0x10, 1)
        buf.putLong(0x18, out.size.toLong())
        buf.putInt(0x20, sections.size)
        buf.putInt(0x24, 32)
        buf.putLong(0x28, tableOffset.toLong())
        buf.putLong(0x50, 1700000000L)
        for (i in sections.indices) {
            val (type, payload) = sections[i]
            val off = offsets[i]
            System.arraycopy(payload, 0, out, off, payload.size)
            val crc = OlModelContainerValidator.computeCrc32c(payload, 0, payload.size)
            val ent = tableOffset + i * 32
            buf.putInt(ent + 0x00, type)
            buf.putInt(ent + 0x04, if (type == 0x0001) 1 else 0)
            buf.putLong(ent + 0x08, off.toLong())
            buf.putLong(ent + 0x10, payload.size.toLong())
            buf.putInt(ent + 0x18, crc)
        }
        val sha = MessageDigest.getInstance("SHA-256").run {
            update(out, 0x50, out.size - 0x50)
            digest()
        }
        System.arraycopy(sha, 0, out, 0x30, 32)
        return out
    }

    @Test
    fun missing_model_and_invalid_streams_fail_closed_without_leaving_artifacts() {
        val emptyState = OlModelProvisioningManager.inspectActiveModel(filesDir)
        assertFalse(emptyState.activeModelExists)
        assertEquals(0L, emptyState.activeModelBytes)
        assertEquals(
            OlModelContainerValidator.ValidationStatus.FILE_MISSING,
            emptyState.verification.status
        )

        val invalidBytes = "NOT_AN_OL_MODEL_FILE".toByteArray()
        val installResult = OlModelProvisioningManager.installModelFromStream(
            appFilesDir = filesDir,
            inputStream = ByteArrayInputStream(invalidBytes)
        )
        assertTrue(installResult is OlModelProvisioningManager.InstallResult.Rejected)

        val activeFile = OlModelProvisioningManager.getActiveModelFile(filesDir)
        assertFalse("Invalid model must not be promoted to active.ol", activeFile.exists())
        val tempFile = File(OlModelProvisioningManager.getApprovedModelDir(filesDir), "candidate.ol.tmp")
        assertFalse("Failed import must clean up candidate.ol.tmp", tempFile.exists())

        assertTrue(OlModelProvisioningManager.removeActiveModel(filesDir))
    }

    @Test
    fun structurally_valid_container_installs_atomically_without_signature() {
        val candidateBytes = buildValidMinimalContainer()
        val installResult = OlModelProvisioningManager.installModelFromStream(
            appFilesDir = filesDir,
            inputStream = ByteArrayInputStream(candidateBytes)
        )
        assertTrue(installResult is OlModelProvisioningManager.InstallResult.Installed)
        val installed = OlModelProvisioningManager.inspectActiveModel(filesDir)
        assertTrue(installed.activeModelExists)
        assertEquals(candidateBytes.size.toLong(), installed.activeModelBytes)
        assertEquals(
            OlModelContainerValidator.ValidationStatus.VALID_UNATTESTED,
            installed.verification.status
        )
        assertTrue(installed.verification.isContainerValid)
        assertTrue(OlModelProvisioningManager.removeActiveModel(filesDir))
        assertFalse(OlModelProvisioningManager.getActiveModelFile(filesDir).exists())
    }
}
