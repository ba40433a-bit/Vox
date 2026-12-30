package com.vox.assistant.ol

import com.vox.assistant.ol.security.AppIntegrityContract
import com.vox.assistant.ol.security.SignatureVerificationResult
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest

class AppIntegrityContractTest {

    @Test
    fun expected_upload_cert_sha256_is_configured_correctly() {
        assertEquals(
            "70FB86A7AC7E12A45E7D3C2F5E7CF3E4ABD57CFA5D91BEDAC57A1E4ED27604",
            AppIntegrityContract.EXPECTED_UPLOAD_CERT_SHA256
        )
        assertEquals(
            AppIntegrityContract.EXPECTED_UPLOAD_CERT_SHA256,
            AppIntegrityContract.expectedCertSha256
        )
    }

    @Test
    fun verify_signature_digests_matches_sha256_and_rejects_mismatches() {
        val sampleCert = "sample-release-upload-cert-bytes".toByteArray(Charsets.UTF_8)
        val digestHex = AppIntegrityContract.sha256HexUpper(sampleCert)

        val (verified, digests) = AppIntegrityContract.verifySignatureDigests(
            signatureByteArrays = listOf(sampleCert),
            expectedSha256 = digestHex
        )
        assertTrue(verified is SignatureVerificationResult.Verified)
        assertEquals(listOf(digestHex), digests)

        val (mismatch, _) = AppIntegrityContract.verifySignatureDigests(
            signatureByteArrays = listOf("debug-cert-bytes".toByteArray()),
            expectedSha256 = AppIntegrityContract.EXPECTED_UPLOAD_CERT_SHA256
        )
        assertTrue(mismatch is SignatureVerificationResult.Rejected)

        val debugShaHex = "12E7294379BCAF2CB4D7A1E5546F0582C37FA46A2D6F42DE91A7E8F5D859CB5F"
        assertTrue(debugShaHex != AppIntegrityContract.EXPECTED_UPLOAD_CERT_SHA256)

        val (emptySig, _) = AppIntegrityContract.verifySignatureDigests(
            signatureByteArrays = emptyList(),
            expectedSha256 = AppIntegrityContract.EXPECTED_UPLOAD_CERT_SHA256
        )
        assertTrue(emptySig is SignatureVerificationResult.Rejected)
    }

    @Test
    fun inspect_apk_integrity_fails_closed_when_package_manager_unavailable() {
        val tempDir: File = Files.createTempDirectory("vox_integrity_test").toFile()
        try {
            val context = TestJvmContext(tempDir)
            val report = AppIntegrityContract.inspectApkIntegrity(context)
            assertTrue(report.packageIdentityMatched)
            assertFalse(report.verificationResult is SignatureVerificationResult.Verified)
            assertTrue(report.verificationResult is SignatureVerificationResult.Rejected)
            assertTrue(report.detail.contains("PackageManager unavailable"))
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
