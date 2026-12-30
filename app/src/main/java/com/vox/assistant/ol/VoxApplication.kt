package com.vox.assistant.ol

import android.app.Application
import com.vox.assistant.ol.auth.OlUnprovisionedSpeakerEmbeddingProvider
import com.vox.assistant.ol.auth.SpeakerEmbeddingProvider
import com.vox.assistant.ol.auth.VoxAntiSpoofing
import com.vox.assistant.ol.auth.VoxAuthenticationManager
import com.vox.assistant.ol.auth.VoxAuthorizationGate
import com.vox.assistant.ol.auth.VoxAuthorizationGateRegistry
import com.vox.assistant.ol.auth.VoxSpeakerVerifier
import com.vox.assistant.ol.auth.VoxVoiceEnrollment
import com.vox.assistant.ol.auth.VoxVoiceProfileStore
import com.vox.assistant.ol.data.VoxRepository
import com.vox.assistant.ol.security.AppIdentity
import com.vox.assistant.ol.security.AppIntegrityContract
import com.vox.assistant.ol.security.SignatureVerificationResult

class VoxApplication : Application() {
    val repository: VoxRepository by lazy { VoxRepository(this) }

    val embeddingProvider: SpeakerEmbeddingProvider by lazy {
        OlUnprovisionedSpeakerEmbeddingProvider(this)
    }

    val voiceProfileStore: VoxVoiceProfileStore by lazy {
        VoxVoiceProfileStore(this)
    }

    val antiSpoofing: VoxAntiSpoofing by lazy {
        VoxAntiSpoofing()
    }

    val voiceEnrollment: VoxVoiceEnrollment by lazy {
        VoxVoiceEnrollment(
            embeddingProvider = embeddingProvider,
            profileStore = voiceProfileStore,
            antiSpoofing = antiSpoofing
        )
    }

    val speakerVerifier: VoxSpeakerVerifier by lazy {
        VoxSpeakerVerifier(
            embeddingProvider = embeddingProvider,
            profileStore = voiceProfileStore
        )
    }

    val authenticationManager: VoxAuthenticationManager by lazy {
        VoxAuthenticationManager(
            enrollment = voiceEnrollment,
            verifier = speakerVerifier,
            antiSpoofing = antiSpoofing,
            profileStore = voiceProfileStore,
            embeddingProvider = embeddingProvider
        )
    }

    val authorizationGate: VoxAuthorizationGate by lazy {
        VoxAuthorizationGate(authenticationManager)
    }

    @Volatile
    var integrityStatus: SignatureVerificationResult =
        SignatureVerificationResult.NotConfigured("Application not yet initialized.")
        private set

    val nativeEngineStatus: VoxNativeBridge.NativeEngineStatus
        get() = VoxNativeBridge.getStatus()

    override fun onCreate() {
        super.onCreate()
        integrityStatus = AppIntegrityContract.checkPackageAndConfiguration(this)
        VoxAuthorizationGateRegistry.install(authorizationGate)
        VoxNativeBridge.initialize(
            appId = AppIdentity.APPLICATION_ID,
            engineName = AppIdentity.RESERVED_NATIVE_ENGINE_NAME,
            enableDebugLogging = BuildConfig.DEBUG
        )
    }
}
