package com.vox.assistant.ol

import com.vox.assistant.ol.security.AppIdentity
import com.vox.assistant.ol.security.AppIntegrityContract
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ExampleUnitTest {
    @Test
    fun final_identity_constants_match_phase_one() {
        assertEquals("Vox", AppIdentity.APP_NAME)
        assertEquals("com.vox.assistant.ol", AppIdentity.APPLICATION_ID)
        assertEquals("com.vox.assistant.ol", AppIdentity.NAMESPACE)
        assertEquals("VoxEngine", AppIdentity.RESERVED_NATIVE_ENGINE_NAME)
        assertEquals("VoxNativeBridge", AppIdentity.RESERVED_JNI_BRIDGE_NAME)
    }

    @Test
    fun certificate_fingerprint_matches_owner_upload_certificate() {
        assertEquals(
            "70FB86A7AC7E12A45E7D3C2F5E7CF3E4ABD57CFA5D91BEDAC57A1E4ED27604",
            AppIntegrityContract.expectedCertSha256
        )
    }
}
