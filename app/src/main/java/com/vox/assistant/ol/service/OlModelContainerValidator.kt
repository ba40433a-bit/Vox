package com.vox.assistant.ol.service

import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.security.MessageDigest

/**
 * Non-cryptographic structural and checksum validator for OL `.ol` v1 model containers.
 *
 * Validates:
 * - File existence, regular-file check, and 128 MiB hard size ceiling.
 * - `OLVOICE\0` magic, format version 1, fixed 128-byte header, and 32-byte section entries.
 * - Section table bounds, payload bounds, and per-section Castagnoli CRC32C checksums.
 * - Header SHA-256 integrity digest over `[0x50, totalFileSize)`.
 * - Presence of a non-empty `WEIGHTS_DATA` section (0x0008).
 * - Optional advisory inspection of `DEV_NOTES_JSON` (0x000A) quality metrics.
 *
 * IMPORTANT: No model-signing or cryptographic authenticity system is used.
 * Header SHA-256, CRC32C checksums, and `DEV_NOTES_JSON` fields detect accidental
 * corruption only and never prove provenance or speech-recognition accuracy.
 */
object OlModelContainerValidator {

    private val OL_MAGIC = byteArrayOf(
        'O'.code.toByte(),
        'L'.code.toByte(),
        'V'.code.toByte(),
        'O'.code.toByte(),
        'I'.code.toByte(),
        'C'.code.toByte(),
        'E'.code.toByte(),
        0
    )

    private const val OL_FORMAT_VERSION_V1 = 1
    private const val OL_HEADER_SIZE = 128
    private const val OL_SECTION_ENTRY_SIZE = 32
    private const val OL_SECTION_TABLE_OFFSET = 128L
    private const val OL_SHA256_OFFSET = 0x30
    private const val OL_HASH_START_OFFSET = 0x50
    private const val MAX_MODEL_FILE_BYTES = 128L * 1024L * 1024L
    private const val MAX_SECTION_COUNT = 64
    private const val MAX_DEV_NOTES_BYTES = 256 * 1024

    private const val SECTION_WEIGHTS_DATA = 0x0008
    private const val SECTION_DEV_NOTES_JSON = 0x000A

    private const val CRC32C_POLY_REFLECTED = 0x82F63B78.toInt()
    private val CRC32C_TABLE: IntArray = IntArray(256) { i ->
        var crc = i
        repeat(8) {
            crc = if ((crc and 1) != 0) {
                (crc ushr 1) xor CRC32C_POLY_REFLECTED
            } else {
                crc ushr 1
            }
        }
        crc
    }

    const val MAX_EVAL_CER_THRESHOLD = 0.35
    const val MAX_EVAL_WER_THRESHOLD = 0.60
    const val MIN_VALIDATION_SPEAKERS = 2

    enum class ValidationStatus {
        FILE_MISSING,
        CONTAINER_INVALID,
        WEIGHTS_MISSING,
        VALID_UNATTESTED,
        VALID_AND_ATTESTED
    }

    data class ValidationReport(
        val status: ValidationStatus,
        val weightsPresent: Boolean = false,
        val qualityAttestationPassed: Boolean = false,
        val headerSha256Hex: String? = null,
        val detail: String = ""
    ) {
        val isContainerValid: Boolean
            get() = weightsPresent &&
                (status == ValidationStatus.VALID_UNATTESTED ||
                    status == ValidationStatus.VALID_AND_ATTESTED)
    }

    private data class SectionEntry(
        val type: Int,
        val flags: Int,
        val offset: Long,
        val size: Long,
        val crc32c: Int
    )

    fun validateFile(modelFile: File): ValidationReport {
        if (!modelFile.exists() || !modelFile.isFile) {
            return ValidationReport(
                status = ValidationStatus.FILE_MISSING,
                detail = "Model file is missing."
            )
        }
        val length = modelFile.length()
        if (length < OL_HEADER_SIZE.toLong() || length > MAX_MODEL_FILE_BYTES) {
            return ValidationReport(
                status = ValidationStatus.CONTAINER_INVALID,
                detail = "Model file size ($length bytes) is outside valid .ol v1 bounds."
            )
        }
        return try {
            val bytes = FileInputStream(modelFile).use { stream ->
                val out = ByteArray(length.toInt())
                var offset = 0
                while (offset < out.size) {
                    val read = stream.read(out, offset, out.size - offset)
                    if (read < 0) break
                    offset += read
                }
                if (offset != out.size) {
                    return ValidationReport(
                        status = ValidationStatus.CONTAINER_INVALID,
                        detail = "Truncated read while inspecting .ol container."
                    )
                }
                out
            }
            validateBytes(bytes)
        } catch (t: Throwable) {
            ValidationReport(
                status = ValidationStatus.CONTAINER_INVALID,
                detail = "Unable to read .ol container: ${t.message ?: t::class.java.simpleName}"
            )
        }
    }

    fun validateBytes(bytes: ByteArray): ValidationReport {
        if (bytes.size < OL_HEADER_SIZE || bytes.size.toLong() > MAX_MODEL_FILE_BYTES) {
            return ValidationReport(
                status = ValidationStatus.CONTAINER_INVALID,
                detail = "Container byte length (${bytes.size}) is outside valid .ol v1 bounds."
            )
        }

        // 1. Validate magic bytes.
        for (i in OL_MAGIC.indices) {
            if (bytes[i] != OL_MAGIC[i]) {
                return ValidationReport(
                    status = ValidationStatus.CONTAINER_INVALID,
                    detail = "Invalid .ol magic header."
                )
            }
        }

        val header = ByteBuffer.wrap(bytes, 0, OL_HEADER_SIZE).order(ByteOrder.LITTLE_ENDIAN)
        val version = header.getInt(0x08)
        val headerSize = header.getInt(0x0C)
        val totalFileSize = header.getLong(0x18)
        val sectionCount = header.getInt(0x20)
        val entrySize = header.getInt(0x24)
        val tableOffset = header.getLong(0x28)

        if (version != OL_FORMAT_VERSION_V1 ||
            headerSize != OL_HEADER_SIZE ||
            entrySize != OL_SECTION_ENTRY_SIZE ||
            tableOffset != OL_SECTION_TABLE_OFFSET ||
            totalFileSize != bytes.size.toLong() ||
            sectionCount <= 0 ||
            sectionCount > MAX_SECTION_COUNT
        ) {
            return ValidationReport(
                status = ValidationStatus.CONTAINER_INVALID,
                detail = "Invalid .ol v1 header fields or file size mismatch."
            )
        }

        val tableEndLong = tableOffset + sectionCount.toLong() * OL_SECTION_ENTRY_SIZE.toLong()
        if (tableEndLong > bytes.size.toLong()) {
            return ValidationReport(
                status = ValidationStatus.CONTAINER_INVALID,
                detail = "Section table exceeds file bounds."
            )
        }

        // 2. Verify header SHA-256 over [0x50, totalFileSize).
        val storedSha = bytes.copyOfRange(OL_SHA256_OFFSET, OL_SHA256_OFFSET + 32)
        val computedSha = sha256(bytes, OL_HASH_START_OFFSET, bytes.size - OL_HASH_START_OFFSET)
        val shaHex = bytesToLowerHex(computedSha)
        if (!MessageDigest.isEqual(storedSha, computedSha)) {
            return ValidationReport(
                status = ValidationStatus.CONTAINER_INVALID,
                headerSha256Hex = shaHex,
                detail = "Container header SHA-256 mismatch (file is corrupted or modified)."
            )
        }

        // 3. Parse and CRC32C-verify every section entry.
        var weightsDataPresent = false
        var devNotesJson: String? = null
        val tableBuf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until sectionCount) {
            val base = (tableOffset + i.toLong() * OL_SECTION_ENTRY_SIZE.toLong()).toInt()
            val entry = SectionEntry(
                type = tableBuf.getInt(base + 0x00),
                flags = tableBuf.getInt(base + 0x04),
                offset = tableBuf.getLong(base + 0x08),
                size = tableBuf.getLong(base + 0x10),
                crc32c = tableBuf.getInt(base + 0x18)
            )
            if (entry.offset < tableEndLong ||
                entry.size < 0L ||
                entry.offset > bytes.size.toLong() ||
                entry.size > bytes.size.toLong() - entry.offset
            ) {
                return ValidationReport(
                    status = ValidationStatus.CONTAINER_INVALID,
                    headerSha256Hex = shaHex,
                    detail = "Section 0x${entry.type.toString(16)} payload is out of bounds."
                )
            }
            val actualCrc = computeCrc32c(bytes, entry.offset.toInt(), entry.size.toInt())
            if (actualCrc != entry.crc32c) {
                return ValidationReport(
                    status = ValidationStatus.CONTAINER_INVALID,
                    headerSha256Hex = shaHex,
                    detail = "Section 0x${entry.type.toString(16)} CRC32C checksum mismatch."
                )
            }
            when (entry.type) {
                SECTION_WEIGHTS_DATA -> {
                    if (entry.size > 0L) {
                        weightsDataPresent = true
                    }
                }
                SECTION_DEV_NOTES_JSON -> {
                    if (entry.size in 1L..MAX_DEV_NOTES_BYTES.toLong()) {
                        devNotesJson = String(
                            bytes,
                            entry.offset.toInt(),
                            entry.size.toInt(),
                            StandardCharsets.UTF_8
                        )
                    }
                }
            }
        }

        if (!weightsDataPresent) {
            return ValidationReport(
                status = ValidationStatus.WEIGHTS_MISSING,
                weightsPresent = false,
                headerSha256Hex = shaHex,
                detail = "Container is structurally valid but missing WEIGHTS_DATA."
            )
        }

        val (attested, noteDetail) = inspectAdvisoryDevNotes(devNotesJson)
        return if (attested) {
            ValidationReport(
                status = ValidationStatus.VALID_AND_ATTESTED,
                weightsPresent = true,
                qualityAttestationPassed = true,
                headerSha256Hex = shaHex,
                detail = "Container structure and checksums valid; advisory training metrics meet thresholds."
            )
        } else {
            ValidationReport(
                status = ValidationStatus.VALID_UNATTESTED,
                weightsPresent = true,
                qualityAttestationPassed = false,
                headerSha256Hex = shaHex,
                detail = "Container structure and checksums valid ($noteDetail)."
            )
        }
    }

    private fun inspectAdvisoryDevNotes(json: String?): Pair<Boolean, String> {
        if (json.isNullOrBlank()) {
            return false to "no advisory DEV_NOTES_JSON metrics present"
        }
        val genuine = extractJsonBoolean(json, "genuineTrainingDeclared") == true
        val speakers = extractJsonDouble(json, "validationSpeakerCount")?.toInt() ?: 0
        val valCer = extractJsonDouble(json, "valCer")
        val valWer = extractJsonDouble(json, "valWer")

        if (!genuine) {
            return false to "genuineTrainingDeclared is missing or false"
        }
        if (speakers < MIN_VALIDATION_SPEAKERS) {
            return false to "validationSpeakerCount=$speakers (< $MIN_VALIDATION_SPEAKERS)"
        }
        if (valCer == null || !valCer.isFinite() || valCer > MAX_EVAL_CER_THRESHOLD) {
            return false to "valCer=${valCer ?: "missing"} (> $MAX_EVAL_CER_THRESHOLD)"
        }
        if (valWer == null || !valWer.isFinite() || valWer > MAX_EVAL_WER_THRESHOLD) {
            return false to "valWer=${valWer ?: "missing"} (> $MAX_EVAL_WER_THRESHOLD)"
        }
        return true to "advisory metrics passed"
    }

    private fun extractJsonBoolean(json: String, key: String): Boolean? {
        val pattern = Regex(""""${Regex.escape(key)}"\s*:\s*(true|false)""")
        return pattern.find(json)?.groupValues?.getOrNull(1)?.toBooleanStrictOrNull()
    }

    private fun extractJsonDouble(json: String, key: String): Double? {
        val pattern = Regex(""""${Regex.escape(key)}"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)""")
        return pattern.find(json)?.groupValues?.getOrNull(1)?.toDoubleOrNull()
    }

    internal fun computeCrc32c(data: ByteArray, offset: Int, length: Int): Int {
        var crc = -1
        val end = offset + length
        for (i in offset until end) {
            val idx = (crc xor (data[i].toInt() and 0xFF)) and 0xFF
            crc = (crc ushr 8) xor CRC32C_TABLE[idx]
        }
        return crc.inv()
    }

    private fun sha256(data: ByteArray, offset: Int, length: Int): ByteArray {
        val digest = MessageDigest.getInstance("SHA-256")
        digest.update(data, offset, length)
        return digest.digest()
    }

    private fun bytesToLowerHex(bytes: ByteArray): String {
        val digits = "0123456789abcdef"
        val out = CharArray(bytes.size * 2)
        for (i in bytes.indices) {
            val v = bytes[i].toInt() and 0xFF
            out[i * 2] = digits[v ushr 4]
            out[i * 2 + 1] = digits[v and 0x0F]
        }
        return String(out)
    }
}
