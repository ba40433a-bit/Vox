package com.vox.assistant.ol

import com.vox.assistant.ol.service.OlModelContainerValidator
import com.vox.assistant.ol.service.OlModelContainerValidator.ValidationStatus
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.security.MessageDigest

class OlModelContainerValidatorTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun buildContainer(
        includeWeights: Boolean = true,
        devNotesJson: String? = null,
        corruptLastByte: Boolean = false
    ): ByteArray {
        val sections = mutableListOf<Pair<Int, ByteArray>>()
        // METADATA (0x0001)
        sections += 0x0001 to ByteArray(16) { 0x41 }
        if (includeWeights) {
            // WEIGHTS_DATA (0x0008) — minimal non-empty payload for container validation tests
            sections += 0x0008 to ByteArray(16) { 0x00 }
        }
        if (devNotesJson != null) {
            sections += 0x000A to devNotesJson.toByteArray(StandardCharsets.UTF_8)
        }

        val tableOffset = 128
        val tableBytes = sections.size * 32
        var cursor = alignUp(tableOffset + tableBytes, 64)
        val offsets = IntArray(sections.size)
        for (i in sections.indices) {
            offsets[i] = cursor
            cursor = alignUp(cursor + sections[i].second.size, 64)
        }

        val out = ByteArray(cursor)
        val magic = byteArrayOf(
            'O'.code.toByte(), 'L'.code.toByte(), 'V'.code.toByte(), 'O'.code.toByte(),
            'I'.code.toByte(), 'C'.code.toByte(), 'E'.code.toByte(), 0
        )
        System.arraycopy(magic, 0, out, 0, magic.size)

        val buf = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(0x08, 1) // version
        buf.putInt(0x0C, 128) // headerSize
        buf.putInt(0x10, 1) // archId
        buf.putInt(0x14, 0) // modelFlags
        buf.putLong(0x18, out.size.toLong()) // totalFileSize
        buf.putInt(0x20, sections.size) // sectionCount
        buf.putInt(0x24, 32) // entrySize
        buf.putLong(0x28, tableOffset.toLong()) // tableOffset
        buf.putLong(0x50, 1700000000L) // timestamp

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
            buf.putInt(ent + 0x1C, 0)
        }

        val sha = MessageDigest.getInstance("SHA-256").run {
            update(out, 0x50, out.size - 0x50)
            digest()
        }
        System.arraycopy(sha, 0, out, 0x30, 32)

        if (corruptLastByte) {
            out[out.lastIndex] = (out.last().toInt() xor 0xFF).toByte()
        }
        return out
    }

    private fun alignUp(value: Int, align: Int): Int {
        val rem = value % align
        return if (rem == 0) value else value + (align - rem)
    }

    @Test
    fun missing_and_invalid_containers_are_rejected() {
        val missing = tempFolder.newFile("missing.ol").apply { delete() }
        val missingReport = OlModelContainerValidator.validateFile(missing)
        assertEquals(ValidationStatus.FILE_MISSING, missingReport.status)
        assertFalse(missingReport.isContainerValid)

        val badMagic = ByteArray(128) { 0x42 }
        val badMagicReport = OlModelContainerValidator.validateBytes(badMagic)
        assertEquals(ValidationStatus.CONTAINER_INVALID, badMagicReport.status)
        assertFalse(badMagicReport.isContainerValid)

        val tampered = buildContainer(includeWeights = true, corruptLastByte = true)
        val tamperedReport = OlModelContainerValidator.validateBytes(tampered)
        assertEquals(ValidationStatus.CONTAINER_INVALID, tamperedReport.status)
        assertFalse(tamperedReport.isContainerValid)

        val noWeights = buildContainer(includeWeights = false)
        val noWeightsReport = OlModelContainerValidator.validateBytes(noWeights)
        assertEquals(ValidationStatus.WEIGHTS_MISSING, noWeightsReport.status)
        assertFalse(noWeightsReport.isContainerValid)
    }

    @Test
    fun valid_crc_and_sha_containers_distinguish_advisory_metrics() {
        val unattestedBytes = buildContainer(
            includeWeights = true,
            devNotesJson = """{"genuineTrainingDeclared":true,"validationSpeakerCount":1,"valCer":0.80,"valWer":0.95}"""
        )
        val unattested = OlModelContainerValidator.validateBytes(unattestedBytes)
        assertEquals(ValidationStatus.VALID_UNATTESTED, unattested.status)
        assertTrue(unattested.weightsPresent)
        assertFalse(unattested.qualityAttestationPassed)
        assertTrue(unattested.isContainerValid)
        assertNotNull(unattested.headerSha256Hex)

        val attestedBytes = buildContainer(
            includeWeights = true,
            devNotesJson = """{"genuineTrainingDeclared":true,"validationSpeakerCount":3,"valCer":0.18,"valWer":0.35}"""
        )
        val attestedFile = tempFolder.newFile("valid_attested.ol").apply { writeBytes(attestedBytes) }
        val attested = OlModelContainerValidator.validateFile(attestedFile)
        assertEquals(ValidationStatus.VALID_AND_ATTESTED, attested.status)
        assertTrue(attested.weightsPresent)
        assertTrue(attested.qualityAttestationPassed)
        assertTrue(attested.isContainerValid)
    }

    @Test
    fun bad_section_crc32c_with_recomputed_sha256_is_rejected() {
        val bytes = buildContainer(includeWeights = true)
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        // Corrupt CRC32C of section 0 and recompute header SHA-256 to prove CRC32C is enforced independently.
        val badCrc = buf.getInt(128 + 0x18) xor 0x12345678
        buf.putInt(128 + 0x18, badCrc)
        val sha = MessageDigest.getInstance("SHA-256").run {
            update(bytes, 0x50, bytes.size - 0x50)
            digest()
        }
        System.arraycopy(sha, 0, bytes, 0x30, 32)

        val report = OlModelContainerValidator.validateBytes(bytes)
        assertEquals(ValidationStatus.CONTAINER_INVALID, report.status)
        assertFalse(report.isContainerValid)
        assertTrue(report.detail.contains("CRC32C"))
    }
}
