package com.vox.assistant.ol.service

import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.security.MessageDigest

/**
 * Automatically provisions the bundled MIT-licensed OpenAI Whisper multilingual
 * model (`assets/models/ggml-base-q5_1.bin`) into app-private storage on first
 * launch with zero user setup, zero manual import, and zero internet access.
 *
 * Uses exact byte-size + SHA-256 comparison purely to detect truncated or
 * corrupted asset extraction (NOT a cryptographic model-signing/ECDSA system).
 */
object VoxBundledWhisperProvisioner {

    const val BUNDLED_ASSET_PATH = "models/ggml-base-q5_1.bin"
    const val MODEL_RELATIVE_DIR = "models/whisper"
    const val MODEL_FILE_NAME = "ggml-base-q5_1.bin"
    const val EXPECTED_SIZE_BYTES = 59_707_625L
    const val EXPECTED_SHA256_HEX = "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898"
    const val MODEL_DISPLAY_NAME = "Whisper Base Multilingual (q5_1, MIT)"

    enum class ProvisionStatus {
        READY,
        ASSET_MISSING,
        CORRUPTED,
        IO_ERROR
    }

    data class ProvisionResult(
        val status: ProvisionStatus,
        val modelFile: File? = null,
        val sizeBytes: Long = 0L,
        val sha256Hex: String? = null,
        val detail: String
    ) {
        val isReady: Boolean get() = status == ProvisionStatus.READY && modelFile != null
    }

    fun getTargetModelFile(appFilesDir: File): File {
        val modelDir = File(appFilesDir, MODEL_RELATIVE_DIR).canonicalFile
        return File(modelDir, MODEL_FILE_NAME).canonicalFile
    }

    private val provisionLock = Any()

    @Volatile
    private var lastVerifiedEntry: Triple<String, Long, Long>? = null

    fun inspectProvisionedModelFast(appFilesDir: File): ProvisionResult {
        return try {
            val target = getTargetModelFile(appFilesDir)
            if (!target.exists() || !target.isFile) {
                lastVerifiedEntry = null
                return ProvisionResult(
                    status = ProvisionStatus.ASSET_MISSING,
                    detail = "Built-in speech model unpacks automatically on first use."
                )
            }
            val size = target.length()
            if (size != EXPECTED_SIZE_BYTES) {
                lastVerifiedEntry = null
                return ProvisionResult(
                    status = ProvisionStatus.CORRUPTED,
                    modelFile = target,
                    sizeBytes = size,
                    detail = "Extracted speech model size mismatch ($size vs $EXPECTED_SIZE_BYTES bytes)."
                )
            }
            val mtime = target.lastModified()
            val shaVerified = lastVerifiedEntry == Triple(target.path, size, mtime)
            ProvisionResult(
                status = ProvisionStatus.READY,
                modelFile = target,
                sizeBytes = size,
                sha256Hex = if (shaVerified) EXPECTED_SHA256_HEX else null,
                detail = if (shaVerified) {
                    "$MODEL_DISPLAY_NAME ready (${size / (1024 * 1024)} MiB, SHA-256 verified)."
                } else {
                    "$MODEL_DISPLAY_NAME unpacked (${size / (1024 * 1024)} MiB)."
                }
            )
        } catch (t: Throwable) {
            ProvisionResult(
                status = ProvisionStatus.IO_ERROR,
                detail = t.message ?: "Unable to inspect built-in speech model."
            )
        }
    }

    fun inspectProvisionedModel(appFilesDir: File): ProvisionResult {
        return try {
            val target = getTargetModelFile(appFilesDir)
            if (!target.exists() || !target.isFile) {
                lastVerifiedEntry = null
                return ProvisionResult(
                    status = ProvisionStatus.ASSET_MISSING,
                    detail = "Built-in speech model will be unpacked automatically on first use."
                )
            }
            val size = target.length()
            if (size != EXPECTED_SIZE_BYTES) {
                lastVerifiedEntry = null
                return ProvisionResult(
                    status = ProvisionStatus.CORRUPTED,
                    modelFile = target,
                    sizeBytes = size,
                    detail = "Extracted speech model size mismatch ($size vs $EXPECTED_SIZE_BYTES bytes)."
                )
            }
            val sha = computeSha256(target)
            if (!sha.equals(EXPECTED_SHA256_HEX, ignoreCase = true)) {
                lastVerifiedEntry = null
                return ProvisionResult(
                    status = ProvisionStatus.CORRUPTED,
                    modelFile = target,
                    sizeBytes = size,
                    sha256Hex = sha,
                    detail = "Extracted speech model checksum mismatch; automatic repair required."
                )
            }
            lastVerifiedEntry = Triple(target.path, size, target.lastModified())
            ProvisionResult(
                status = ProvisionStatus.READY,
                modelFile = target,
                sizeBytes = size,
                sha256Hex = sha,
                detail = "$MODEL_DISPLAY_NAME ready (${size / (1024 * 1024)} MiB)."
            )
        } catch (t: Throwable) {
            ProvisionResult(
                status = ProvisionStatus.IO_ERROR,
                detail = t.message ?: "Unable to inspect built-in speech model."
            )
        }
    }

    fun ensureProvisioned(
        appFilesDir: File,
        openAssetStream: () -> InputStream?
    ): ProvisionResult = synchronized(provisionLock) {
        val existing = inspectProvisionedModel(appFilesDir)
        if (existing.isReady) return@synchronized existing

        val modelDir = File(appFilesDir, MODEL_RELATIVE_DIR).canonicalFile
        if (!modelDir.exists() && !modelDir.mkdirs()) {
            return ProvisionResult(
                status = ProvisionStatus.IO_ERROR,
                detail = "Unable to create app-private speech model directory."
            )
        }
        val target = File(modelDir, MODEL_FILE_NAME).canonicalFile
        val temp = File(modelDir, "$MODEL_FILE_NAME.tmp").canonicalFile
        val prefix = modelDir.path + File.separator
        if (!target.path.startsWith(prefix) || !temp.path.startsWith(prefix)) {
            return ProvisionResult(
                status = ProvisionStatus.IO_ERROR,
                detail = "Resolved speech model path escaped app-private storage."
            )
        }

        val input = try {
            openAssetStream()
        } catch (_: Throwable) {
            null
        } ?: return ProvisionResult(
            status = ProvisionStatus.ASSET_MISSING,
            detail = "Bundled speech model asset ($BUNDLED_ASSET_PATH) is missing from app package."
        )

        return try {
            val digest = MessageDigest.getInstance("SHA-256")
            var totalBytes = 0L
            val buffer = ByteArray(64 * 1024)
            input.use { stream ->
                FileOutputStream(temp).use { out ->
                    while (true) {
                        val read = stream.read(buffer)
                        if (read < 0) break
                        totalBytes += read
                        if (totalBytes > EXPECTED_SIZE_BYTES + 1024L) {
                            throw IllegalStateException("Bundled speech model exceeded expected byte size.")
                        }
                        digest.update(buffer, 0, read)
                        out.write(buffer, 0, read)
                    }
                    out.flush()
                    out.fd.sync()
                }
            }
            val sha = digest.digest().joinToString("") { "%02x".format(it) }
            if (totalBytes != EXPECTED_SIZE_BYTES || !sha.equals(EXPECTED_SHA256_HEX, ignoreCase = true)) {
                lastVerifiedEntry = null
                temp.delete()
                return ProvisionResult(
                    status = ProvisionStatus.CORRUPTED,
                    sizeBytes = totalBytes,
                    sha256Hex = sha,
                    detail = "Bundled speech model integrity check failed ($totalBytes bytes)."
                )
            }
            if (!temp.renameTo(target)) {
                if (target.exists() && !target.delete()) {
                    lastVerifiedEntry = null
                    temp.delete()
                    return ProvisionResult(
                        status = ProvisionStatus.IO_ERROR,
                        detail = "Unable to replace previous extracted speech model."
                    )
                }
                if (!temp.renameTo(target)) {
                    lastVerifiedEntry = null
                    temp.delete()
                    return ProvisionResult(
                        status = ProvisionStatus.IO_ERROR,
                        detail = "Unable to finalize extracted speech model."
                    )
                }
            }
            lastVerifiedEntry = Triple(target.path, totalBytes, target.lastModified())
            ProvisionResult(
                status = ProvisionStatus.READY,
                modelFile = target,
                sizeBytes = totalBytes,
                sha256Hex = sha,
                detail = "$MODEL_DISPLAY_NAME unpacked and ready (${totalBytes / (1024 * 1024)} MiB)."
            )
        } catch (t: Throwable) {
            try {
                temp.delete()
            } catch (_: Throwable) {
            }
            ProvisionResult(
                status = ProvisionStatus.IO_ERROR,
                detail = t.message ?: "Failed extracting built-in speech model."
            )
        }
    }

    private fun computeSha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(64 * 1024)
        FileInputStream(file).use { stream ->
            while (true) {
                val read = stream.read(buffer)
                if (read < 0) break
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}
