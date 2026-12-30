package com.vox.assistant.ol.service

import java.io.File
import java.io.FileOutputStream
import java.io.InputStream

/**
 * Safe app-private provisioning manager for OL ".ol" v1 acoustic models.
 *
 * Strictly stores models under `filesDir/models/ol_stt/active.ol`:
 * - Enforces canonical path containment (blocks path traversal and symlinks).
 * - Enforces 128 MiB hard size limit matching native `kMaxModelFileSizeBytes`.
 * - Performs atomic temp-file write + fsync + structural/checksum validation before promotion.
 * - Rejects corrupted, truncated, or weightless containers before replacing `active.ol`.
 * - Zero internet access, zero cloud downloads, and no model-signing system.
 */
object OlModelProvisioningManager {

    const val MODEL_RELATIVE_DIR = OlNativeSpeechRecognizer.APPROVED_MODEL_RELATIVE_DIR
    const val ACTIVE_MODEL_FILE_NAME = OlNativeSpeechRecognizer.DEFAULT_MODEL_FILE_NAME
    const val MAX_MODEL_FILE_BYTES = 128L * 1024L * 1024L

    data class ProvisioningState(
        val activeModelExists: Boolean,
        val activeModelBytes: Long,
        val verification: OlModelContainerValidator.ValidationReport
    )

    sealed class InstallResult {
        data class Installed(val report: OlModelContainerValidator.ValidationReport) : InstallResult()
        data class Rejected(
            val reason: String,
            val report: OlModelContainerValidator.ValidationReport? = null
        ) : InstallResult()
    }

    fun getApprovedModelDir(appFilesDir: File): File {
        return File(appFilesDir, MODEL_RELATIVE_DIR).canonicalFile
    }

    fun getActiveModelFile(appFilesDir: File): File {
        return File(getApprovedModelDir(appFilesDir), ACTIVE_MODEL_FILE_NAME).canonicalFile
    }

    fun inspectActiveModel(appFilesDir: File): ProvisioningState {
        val activeFile = getActiveModelFile(appFilesDir)
        if (!activeFile.exists() || !activeFile.isFile) {
            return ProvisioningState(
                activeModelExists = false,
                activeModelBytes = 0L,
                verification = OlModelContainerValidator.ValidationReport(
                    status = OlModelContainerValidator.ValidationStatus.FILE_MISSING,
                    detail = "Model file is missing."
                )
            )
        }
        val report = OlModelContainerValidator.validateFile(activeFile)
        return ProvisioningState(
            activeModelExists = true,
            activeModelBytes = activeFile.length(),
            verification = report
        )
    }

    /**
     * Safely streams a candidate `.ol` package into an app-private temp file, validates
     * container structure, SHA-256 header digest, CRC32C section checksums, and `WEIGHTS_DATA`
     * presence, and promotes to `active.ol` only if validation succeeds.
     */
    fun installModelFromStream(
        appFilesDir: File,
        inputStream: InputStream
    ): InstallResult {
        val modelDir = getApprovedModelDir(appFilesDir)
        if (!modelDir.exists() && !modelDir.mkdirs()) {
            return InstallResult.Rejected("Unable to create app-private model directory.")
        }
        val tempFile = File(modelDir, "candidate.ol.tmp").canonicalFile
        val activeFile = File(modelDir, ACTIVE_MODEL_FILE_NAME).canonicalFile
        val rootPrefix = modelDir.path + File.separator
        if (!tempFile.path.startsWith(rootPrefix) || !activeFile.path.startsWith(rootPrefix)) {
            return InstallResult.Rejected("Resolved model destination escaped private storage.")
        }

        return try {
            var totalBytes = 0L
            val buffer = ByteArray(64 * 1024)
            FileOutputStream(tempFile).use { out ->
                while (true) {
                    val read = inputStream.read(buffer)
                    if (read < 0) break
                    totalBytes += read
                    if (totalBytes > MAX_MODEL_FILE_BYTES) {
                        throw IllegalArgumentException("Candidate model exceeds 128 MiB limit.")
                    }
                    out.write(buffer, 0, read)
                }
                out.flush()
                out.fd.sync()
            }

            val report = OlModelContainerValidator.validateFile(tempFile)
            if (!report.isContainerValid) {
                tempFile.delete()
                return InstallResult.Rejected(reason = report.detail, report = report)
            }

            if (!tempFile.renameTo(activeFile)) {
                if (activeFile.exists() && !activeFile.delete()) {
                    tempFile.delete()
                    return InstallResult.Rejected("Failed replacing existing active.ol.")
                }
                if (!tempFile.renameTo(activeFile)) {
                    tempFile.delete()
                    return InstallResult.Rejected("Failed promoting validated model to active.ol.")
                }
            }
            InstallResult.Installed(report)
        } catch (t: Throwable) {
            try {
                tempFile.delete()
            } catch (_: Throwable) {
                // Best-effort cleanup.
            }
            InstallResult.Rejected(t.message ?: "Model installation failed.")
        }
    }

    fun removeActiveModel(appFilesDir: File): Boolean {
        return try {
            val activeFile = getActiveModelFile(appFilesDir)
            if (!activeFile.exists()) true else activeFile.delete()
        } catch (_: Throwable) {
            false
        }
    }
}
