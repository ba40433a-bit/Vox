package com.vox.assistant.ol

import com.vox.assistant.ol.VoxNativeBridge.NativeErrorCode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VoxNativeBridgeTest {

    @Test
    fun error_code_mapping_matches_native_contract() {
        assertEquals(NativeErrorCode.NONE, NativeErrorCode.fromNativeCode(0))
        assertEquals(NativeErrorCode.INVALID_CONFIG, NativeErrorCode.fromNativeCode(1))
        assertEquals(NativeErrorCode.ALREADY_INITIALIZED, NativeErrorCode.fromNativeCode(2))
        assertEquals(NativeErrorCode.NOT_INITIALIZED, NativeErrorCode.fromNativeCode(3))
        assertEquals(NativeErrorCode.INVALID_STATE_TRANSITION, NativeErrorCode.fromNativeCode(4))
        assertEquals(NativeErrorCode.INTERNAL_ERROR, NativeErrorCode.fromNativeCode(5))
        assertEquals(NativeErrorCode.INTERNAL_ERROR, NativeErrorCode.fromNativeCode(999))
    }

    @Test
    fun initialize_rejects_blank_identifiers_without_crashing() {
        assertEquals(
            NativeErrorCode.INVALID_CONFIG,
            VoxNativeBridge.initialize(appId = "", engineName = "VoxEngine")
        )
        assertEquals(
            NativeErrorCode.INVALID_CONFIG,
            VoxNativeBridge.initialize(appId = "com.vox.assistant.ol", engineName = "   ")
        )
    }

    @Test
    fun jvm_host_handles_missing_native_so_safely() {
        val loaded = VoxNativeBridge.ensureLibraryLoaded()
        assertFalse("Android .so should not load on host JVM test runtime", loaded)
        assertEquals(NativeErrorCode.LIBRARY_UNAVAILABLE, VoxNativeBridge.initialize())
        assertEquals(NativeErrorCode.LIBRARY_UNAVAILABLE, VoxNativeBridge.shutdown())
        assertFalse(VoxNativeBridge.isInitialized())
        assertEquals("LIBRARY_UNAVAILABLE", VoxNativeBridge.getState())
        val status = VoxNativeBridge.getStatus()
        assertFalse(status.libraryLoaded)
        assertFalse(status.initialized)
        assertNotNull(status.lastError)
        assertEquals(
            VoxNativeBridge.AudioErrorCode.LIBRARY_UNAVAILABLE,
            VoxNativeBridge.recordDroppedFrame()
        )
        val diagnostics = VoxNativeBridge.getAudioDiagnostics()
        assertTrue(diagnostics.contains("engineReady=false"))
        assertTrue(diagnostics.contains("LIBRARY_UNAVAILABLE"))
        assertEquals(0, VoxNativeBridge.AudioFrameOutcome(VoxNativeBridge.AudioErrorCode.NONE, VoxNativeBridge.VadState.SILENCE).denoisedSamples)
    }
}

