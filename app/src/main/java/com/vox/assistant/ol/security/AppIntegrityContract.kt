package com.vox.assistant.ol.security

import android.content.Context
import android.content.pm.PackageInfo
import android.content.pm.PackageManager
import android.os.Build
import com.vox.assistant.ol.BuildConfig
import java.security.MessageDigest
import java.util.Locale

/**
 * Identity and APK signing certificate verification contract for VOX.
 *
 * Strictly verifies the installed APK signing certificate SHA-256 against the
 * owner-supplied upload certificate fingerprint ([EXPECTED_UPLOAD_CERT_SHA256]).
 *
 * Never stores private keys, passwords, or `.ol` model signing keys here.
 */
object AppIdentity {
    const val APP_NAME: String = "Vox"
    const val APPLICATION_ID: String = "com.vox.assistant.ol"
    const val NAMESPACE: String = "com.vox.assistant.ol"

    const val RESERVED_NATIVE_ENGINE_NAME: String = "VoxEngine"
    const val RESERVED_JNI_BRIDGE_NAME: String = "VoxNativeBridge"
}

sealed interface SignatureVerificationResult {
    data class NotConfigured(val reason: String) : SignatureVerificationResult
    data object Verified : SignatureVerificationResult
    data class Rejected(val reason: String) : SignatureVerificationResult
}

data class ApkIntegrityReport(
    val packageName: String,
    val packageIdentityMatched: Boolean,
    val packageDiscrepancyNote: String?,
    val expectedCertSha256: String,
    val actualCertSha256s: List<String>,
    val verificationResult: SignatureVerificationResult,
    val detail: String
)

object AppIntegrityContract {
    /**
     * Owner-supplied SHA-256 fingerprint of the expected release upload certificate
     * (`my-upload-key.jks`, alias `upload`). Verifies Android APK signing identity only.
     */
    const val EXPECTED_UPLOAD_CERT_SHA256: String =
        "70FB86A7AC7E12A45E7D3C2F5E7CF3E4ABD57CFA5D91BEDAC57A1E4ED27604"

    val expectedCertSha256: String? = EXPECTED_UPLOAD_CERT_SHA256

    fun checkPackageAndConfiguration(context: Context): SignatureVerificationResult =
        inspectApkIntegrity(context).verificationResult

    fun inspectApkIntegrity(context: Context): ApkIntegrityReport {
        val pkg = context.packageName.orEmpty()
        val expectedNormalized = normalizeHexFingerprint(expectedCertSha256.orEmpty())
        val isExpectedPackage = pkg == AppIdentity.APPLICATION_ID || pkg == BuildConfig.APPLICATION_ID
        val discrepancyNote = if (pkg.isNotEmpty() && pkg != AppIdentity.APPLICATION_ID) {
            "Actual applicationId is '$pkg' (intended project ID: '${AppIdentity.APPLICATION_ID}')."
        } else {
            null
        }

        if (!isExpectedPackage) {
            val reason = "Package identity mismatch: expected ${AppIdentity.APPLICATION_ID}, got $pkg"
            return ApkIntegrityReport(
                packageName = pkg,
                packageIdentityMatched = false,
                packageDiscrepancyNote = discrepancyNote,
                expectedCertSha256 = expectedNormalized,
                actualCertSha256s = emptyList(),
                verificationResult = SignatureVerificationResult.Rejected(reason),
                detail = reason
            )
        }

        val pm = try {
            context.packageManager
        } catch (_: Throwable) {
            null
        }
        if (pm == null) {
            val reason = "PackageManager unavailable; APK signing certificate could not be verified."
            return ApkIntegrityReport(
                packageName = pkg,
                packageIdentityMatched = true,
                packageDiscrepancyNote = discrepancyNote,
                expectedCertSha256 = expectedNormalized,
                actualCertSha256s = emptyList(),
                verificationResult = SignatureVerificationResult.Rejected(reason),
                detail = reason
            )
        }

        val signatureBytes = try {
            val packageInfo = queryPackageInfoWithSignatures(pm, pkg)
            extractSignatureByteArrays(packageInfo)
        } catch (t: Throwable) {
            val reason = "Unable to inspect APK signing certificates: ${t.message ?: t::class.java.simpleName}"
            return ApkIntegrityReport(
                packageName = pkg,
                packageIdentityMatched = true,
                packageDiscrepancyNote = discrepancyNote,
                expectedCertSha256 = expectedNormalized,
                actualCertSha256s = emptyList(),
                verificationResult = SignatureVerificationResult.Rejected(reason),
                detail = reason
            )
        }

        val (result, actualDigests) = verifySignatureDigests(signatureBytes, expectedCertSha256)
        val detail = when (result) {
            is SignatureVerificationResult.Verified -> buildString {
                append("APK upload signing certificate SHA-256 verified")
                if (discrepancyNote != null) append(" (").append(discrepancyNote).append(")")
            }
            is SignatureVerificationResult.NotConfigured -> result.reason
            is SignatureVerificationResult.Rejected -> result.reason
        }
        return ApkIntegrityReport(
            packageName = pkg,
            packageIdentityMatched = true,
            packageDiscrepancyNote = discrepancyNote,
            expectedCertSha256 = expectedNormalized,
            actualCertSha256s = actualDigests,
            verificationResult = result,
            detail = detail
        )
    }

    internal fun verifySignatureDigests(
        signatureByteArrays: List<ByteArray>,
        expectedSha256: String? = expectedCertSha256
    ): Pair<SignatureVerificationResult, List<String>> {
        if (expectedSha256.isNullOrBlank()) {
            return SignatureVerificationResult.NotConfigured(
                reason = "Signing certificate SHA-256 fingerprint has not been configured."
            ) to emptyList()
        }
        val expectedNormalized = normalizeHexFingerprint(expectedSha256)
        val expectedBytes = decodeHexBytes(expectedNormalized)
            ?: return SignatureVerificationResult.Rejected(
                reason = "Invalid expected certificate SHA-256 configuration."
            ) to emptyList()
        if (expectedBytes.size != 32) {
            return SignatureVerificationResult.Rejected(
                reason = "Expected certificate SHA-256 must decode to 32 bytes."
            ) to emptyList()
        }

        val actualDigests = signatureByteArrays
            .filter { it.isNotEmpty() }
            .map { sha256Bytes(it) }
        val actualHexList = actualDigests.map { bytesToUpperHex(it) }

        if (actualDigests.isEmpty()) {
            return SignatureVerificationResult.Rejected(
                reason = "No APK signing certificates found on package."
            ) to emptyList()
        }

        val matched = actualDigests.any { digest -> MessageDigest.isEqual(digest, expectedBytes) }
        return if (matched) {
            SignatureVerificationResult.Verified to actualHexList
        } else {
            SignatureVerificationResult.Rejected(
                reason = "APK signing certificate SHA-256 mismatch (installed: ${actualHexList.first().take(16)}..., expected release upload cert: ${expectedNormalized.take(16)}...)."
            ) to actualHexList
        }
    }

    internal fun extractSignatureByteArrays(packageInfo: PackageInfo): List<ByteArray> {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val signingInfo = packageInfo.signingInfo
            if (signingInfo != null) {
                val signers = if (signingInfo.hasMultipleSigners()) {
                    signingInfo.apkContentsSigners
                } else {
                    signingInfo.signingCertificateHistory
                }
                if (!signers.isNullOrEmpty()) {
                    return signers.map { it.toByteArray() }
                }
            }
        }
        @Suppress("DEPRECATION")
        val legacy = packageInfo.signatures
        return legacy?.map { it.toByteArray() } ?: emptyList()
    }

    private fun queryPackageInfoWithSignatures(pm: PackageManager, pkg: String): PackageInfo {
        return when {
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU -> {
                pm.getPackageInfo(
                    pkg,
                    PackageManager.PackageInfoFlags.of(PackageManager.GET_SIGNING_CERTIFICATES.toLong())
                )
            }
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.P -> {
                @Suppress("DEPRECATION")
                pm.getPackageInfo(pkg, PackageManager.GET_SIGNING_CERTIFICATES)
            }
            else -> {
                @Suppress("DEPRECATION")
                pm.getPackageInfo(pkg, PackageManager.GET_SIGNATURES)
            }
        }
    }

    internal fun normalizeHexFingerprint(fingerprint: String): String {
        return fingerprint
            .trim()
            .replace(":", "")
            .replace(" ", "")
            .uppercase(Locale.ROOT)
    }

    internal fun sha256HexUpper(bytes: ByteArray): String = bytesToUpperHex(sha256Bytes(bytes))

    private fun sha256Bytes(bytes: ByteArray): ByteArray =
        MessageDigest.getInstance("SHA-256").digest(bytes)

    private fun bytesToUpperHex(bytes: ByteArray): String {
        val digits = "0123456789ABCDEF"
        val out = CharArray(bytes.size * 2)
        for (i in bytes.indices) {
            val v = bytes[i].toInt() and 0xFF
            out[i * 2] = digits[v ushr 4]
            out[i * 2 + 1] = digits[v and 0x0F]
        }
        return String(out)
    }

    private fun decodeHexBytes(hex: String): ByteArray? {
        if (hex.isEmpty() || hex.length % 2 != 0) return null
        val out = ByteArray(hex.length / 2)
        for (i in out.indices) {
            val hi = Character.digit(hex[i * 2], 16)
            val lo = Character.digit(hex[i * 2 + 1], 16)
            if (hi < 0 || lo < 0) return null
            out[i] = ((hi shl 4) or lo).toByte()
        }
        return out
    }
}

