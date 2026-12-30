package com.vox.assistant.ol.auth

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.security.KeyStore
import java.security.SecureRandom
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * Abstraction for authenticated encryption of the local voice profile.
 * Production uses [AndroidKeystoreProfileCipher] (hardware-backed where available, AES-256-GCM).
 */
interface ProfileCipher {
    fun encrypt(plaintext: ByteArray, associatedData: ByteArray): EncryptedPayload
    fun decrypt(payload: EncryptedPayload, associatedData: ByteArray): ByteArray
    fun deleteKey()
}

data class EncryptedPayload(
    val iv: ByteArray,
    val ciphertext: ByteArray
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is EncryptedPayload) return false
        return iv.contentEquals(other.iv) && ciphertext.contentEquals(other.ciphertext)
    }

    override fun hashCode(): Int = 31 * iv.contentHashCode() + ciphertext.contentHashCode()
}

/**
 * Android Keystore-backed AES-256-GCM cipher.
 * Uses randomized encryption with a unique IV per write and a 128-bit authentication tag.
 */
class AndroidKeystoreProfileCipher(
    private val keyAlias: String = DEFAULT_KEY_ALIAS
) : ProfileCipher {

    override fun encrypt(plaintext: ByteArray, associatedData: ByteArray): EncryptedPayload {
        val secretKey = getOrCreateKey()
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.ENCRYPT_MODE, secretKey)
        cipher.updateAAD(associatedData)
        val ciphertext = cipher.doFinal(plaintext)
        return EncryptedPayload(iv = cipher.iv.copyOf(), ciphertext = ciphertext)
    }

    override fun decrypt(payload: EncryptedPayload, associatedData: ByteArray): ByteArray {
        val secretKey = loadExistingKey()
            ?: throw IllegalStateException("Voice profile encryption key is missing.")
        val cipher = Cipher.getInstance(TRANSFORMATION)
        val spec = GCMParameterSpec(GCM_TAG_LENGTH_BITS, payload.iv)
        cipher.init(Cipher.DECRYPT_MODE, secretKey, spec)
        cipher.updateAAD(associatedData)
        return cipher.doFinal(payload.ciphertext)
    }

    override fun deleteKey() {
        try {
            val keyStore = KeyStore.getInstance(KEYSTORE_PROVIDER).apply { load(null) }
            if (keyStore.containsAlias(keyAlias)) {
                keyStore.deleteEntry(keyAlias)
            }
        } catch (_: Exception) {
            // Safe best-effort cleanup when deleting local biometric state.
        }
    }

    private fun loadExistingKey(): SecretKey? {
        val keyStore = KeyStore.getInstance(KEYSTORE_PROVIDER).apply { load(null) }
        return keyStore.getKey(keyAlias, null) as? SecretKey
    }

    private fun getOrCreateKey(): SecretKey {
        loadExistingKey()?.let { return it }
        val keyGenerator = KeyGenerator.getInstance(
            KeyProperties.KEY_ALGORITHM_AES,
            KEYSTORE_PROVIDER
        )
        val spec = KeyGenParameterSpec.Builder(
            keyAlias,
            KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
        )
            .setKeySize(256)
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setRandomizedEncryptionRequired(true)
            .build()
        keyGenerator.init(spec)
        return keyGenerator.generateKey()
    }

    companion object {
        const val KEYSTORE_PROVIDER = "AndroidKeyStore"
        const val DEFAULT_KEY_ALIAS = "vox_owner_voice_profile_key_v1"
        const val TRANSFORMATION = "AES/GCM/NoPadding"
        const val GCM_TAG_LENGTH_BITS = 128
    }
}

/**
 * Local-only encrypted voice profile store.
 *
 * Guarantees:
 * - Stored strictly under `noBackupFilesDir/vox_biometric/` (excluded from Android backup).
 * - Encrypted with AES-256-GCM authenticated encryption (AAD binds magic + schema version).
 * - Never stores raw enrollment audio.
 * - Never logs biometric profiles or embeddings.
 * - Handles corrupted/tampered files safely by failing closed with [ProfileLoadResult.Corrupted].
 * - Supports secure deletion with key removal for safe re-enrollment.
 */
class VoxVoiceProfileStore(
    private val storageDir: File,
    private val cipher: ProfileCipher
) {
    private val profileFile = File(storageDir, PROFILE_FILE_NAME)
    private val tempFile = File(storageDir, "$PROFILE_FILE_NAME.tmp")
    private val lock = Any()

    constructor(context: Context) : this(
        storageDir = File(context.noBackupFilesDir, BIOMETRIC_DIR_NAME),
        cipher = AndroidKeystoreProfileCipher()
    )

    fun hasProfile(): Boolean = synchronized(lock) { profileFile.exists() }

    fun saveProfile(profile: VoxSpeakerProfile): Boolean {
        val normalized = VoxSpeakerMath.l2Normalize(profile.l2NormalizedEmbedding) ?: return false
        if (profile.embeddingDim != normalized.size || normalized.size > MAX_EMBEDDING_DIM) {
            return false
        }
        val plaintext = serializeProfile(profile.copy(l2NormalizedEmbedding = normalized))
        return synchronized(lock) {
            try {
                if (!storageDir.exists() && !storageDir.mkdirs()) {
                    return@synchronized false
                }
                val aad = buildAad(SCHEMA_VERSION)
                val encrypted = cipher.encrypt(plaintext, aad)
                writeEnvelopeAtomic(encrypted)
                true
            } catch (_: Exception) {
                if (tempFile.exists()) {
                    tempFile.delete()
                }
                false
            } finally {
                VoxSpeakerMath.wipe(plaintext)
                VoxSpeakerMath.wipe(normalized)
            }
        }
    }

    fun loadProfile(): ProfileLoadResult = synchronized(lock) {
        if (!profileFile.exists()) {
            return@synchronized ProfileLoadResult.NotEnrolled
        }
        var plaintext: ByteArray? = null
        try {
            val fileBytes = profileFile.readBytes()
            if (fileBytes.size > MAX_ENVELOPE_BYTES || fileBytes.size < HEADER_MIN_BYTES) {
                return@synchronized ProfileLoadResult.Corrupted("Encrypted voice profile size is invalid.")
            }
            val parsed = parseEnvelope(fileBytes)
                ?: return@synchronized ProfileLoadResult.Corrupted("Encrypted voice profile header is corrupted.")
            if (parsed.schemaVersion != SCHEMA_VERSION) {
                return@synchronized ProfileLoadResult.Corrupted("Unsupported voice profile schema version.")
            }
            val aad = buildAad(parsed.schemaVersion)
            plaintext = cipher.decrypt(parsed.payload, aad)
            val profile = deserializeProfile(plaintext)
                ?: return@synchronized ProfileLoadResult.Corrupted("Decrypted voice profile payload is invalid.")
            ProfileLoadResult.Loaded(profile)
        } catch (_: Exception) {
            // Includes AEADBadTagException for tampered ciphertext or missing/rotated key.
            ProfileLoadResult.Corrupted("Voice profile could not be decrypted or verified.")
        } finally {
            VoxSpeakerMath.wipe(plaintext)
        }
    }

    fun deleteProfile(): Boolean = synchronized(lock) {
        var ok = true
        try {
            if (tempFile.exists()) {
                overwriteFile(tempFile)
                ok = tempFile.delete() && ok
            }
            if (profileFile.exists()) {
                overwriteFile(profileFile)
                ok = profileFile.delete() && ok
            }
        } catch (_: Exception) {
            ok = false
        } finally {
            cipher.deleteKey()
        }
        ok
    }

    private fun overwriteFile(file: File) {
        try {
            val length = file.length().coerceAtMost(MAX_ENVELOPE_BYTES.toLong()).toInt()
            if (length <= 0) return
            val noise = ByteArray(length)
            SecureRandom().nextBytes(noise)
            FileOutputStream(file).use { out ->
                out.write(noise)
                out.fd.sync()
            }
            VoxSpeakerMath.wipe(noise)
        } catch (_: Exception) {
            // Best-effort overwrite before unlink.
        }
    }

    private fun writeEnvelopeAtomic(payload: EncryptedPayload) {
        require(payload.iv.size in 12..32) { "Invalid GCM IV length." }
        FileOutputStream(tempFile).use { fos ->
            val dos = DataOutputStream(fos)
            dos.write(MAGIC_BYTES)
            dos.writeByte(SCHEMA_VERSION)
            dos.writeByte(payload.iv.size)
            dos.write(payload.iv)
            dos.writeInt(payload.ciphertext.size)
            dos.write(payload.ciphertext)
            dos.flush()
            fos.fd.sync()
        }
        if (profileFile.exists() && !profileFile.delete()) {
            throw IllegalStateException("Unable to replace existing profile file.")
        }
        if (!tempFile.renameTo(profileFile)) {
            tempFile.copyTo(profileFile, overwrite = true)
            tempFile.delete()
        }
    }

    private fun parseEnvelope(bytes: ByteArray): ParsedEnvelope? {
        val dis = DataInputStream(ByteArrayInputStream(bytes))
        val magic = ByteArray(MAGIC_BYTES.size)
        dis.readFully(magic)
        if (!magic.contentEquals(MAGIC_BYTES)) return null
        val version = dis.readUnsignedByte()
        val ivLen = dis.readUnsignedByte()
        if (ivLen !in 12..32) return null
        val iv = ByteArray(ivLen)
        dis.readFully(iv)
        val cipherLen = dis.readInt()
        if (cipherLen <= 16 || cipherLen > MAX_ENVELOPE_BYTES) return null
        if (dis.available() != cipherLen) return null
        val ciphertext = ByteArray(cipherLen)
        dis.readFully(ciphertext)
        return ParsedEnvelope(version, EncryptedPayload(iv = iv, ciphertext = ciphertext))
    }

    private fun serializeProfile(profile: VoxSpeakerProfile): ByteArray {
        val baos = ByteArrayOutputStream(256 + profile.embeddingDim * 4)
        DataOutputStream(baos).use { dos ->
            dos.writeInt(profile.schemaVersion)
            dos.writeUTF(profile.profileId)
            dos.writeUTF(profile.modelId)
            dos.writeUTF(profile.modelVersion)
            dos.writeInt(profile.enrolledSampleCount)
            dos.writeFloat(profile.consistencyScore)
            dos.writeLong(profile.createdAtEpochMs)
            dos.writeInt(profile.l2NormalizedEmbedding.size)
            for (v in profile.l2NormalizedEmbedding) {
                dos.writeFloat(v)
            }
            dos.flush()
        }
        return baos.toByteArray()
    }

    private fun deserializeProfile(plaintext: ByteArray): VoxSpeakerProfile? {
        val dis = DataInputStream(ByteArrayInputStream(plaintext))
        val schema = dis.readInt()
        if (schema != SCHEMA_VERSION) return null
        val profileId = dis.readUTF()
        val modelId = dis.readUTF()
        val modelVersion = dis.readUTF()
        if (profileId.isBlank() || profileId.length > MAX_STRING_LEN) return null
        if (modelId.isBlank() || modelId.length > MAX_STRING_LEN) return null
        if (modelVersion.isBlank() || modelVersion.length > MAX_STRING_LEN) return null
        val sampleCount = dis.readInt()
        if (sampleCount !in 1..50) return null
        val consistency = dis.readFloat()
        if (!consistency.isFinite() || consistency !in -1f..1f) return null
        val createdAt = dis.readLong()
        val dim = dis.readInt()
        if (dim !in 1..MAX_EMBEDDING_DIM) return null
        val embedding = FloatArray(dim)
        for (i in 0 until dim) {
            val v = dis.readFloat()
            if (!v.isFinite()) return null
            embedding[i] = v
        }
        if (dis.available() != 0) return null
        val normalized = VoxSpeakerMath.l2Normalize(embedding) ?: return null
        VoxSpeakerMath.wipe(embedding)
        return VoxSpeakerProfile(
            profileId = profileId,
            schemaVersion = schema,
            modelId = modelId,
            modelVersion = modelVersion,
            embeddingDim = dim,
            enrolledSampleCount = sampleCount,
            consistencyScore = consistency,
            createdAtEpochMs = createdAt,
            l2NormalizedEmbedding = normalized
        )
    }

    private fun buildAad(version: Int): ByteArray =
        byteArrayOf(MAGIC_BYTES[0], MAGIC_BYTES[1], MAGIC_BYTES[2], MAGIC_BYTES[3], version.toByte())

    private data class ParsedEnvelope(
        val schemaVersion: Int,
        val payload: EncryptedPayload
    )

    companion object {
        const val BIOMETRIC_DIR_NAME = "vox_biometric"
        const val PROFILE_FILE_NAME = "owner_voice_profile.enc"
        const val SCHEMA_VERSION = 1
        private val MAGIC_BYTES = byteArrayOf('V'.code.toByte(), 'O'.code.toByte(), 'X'.code.toByte(), 'P'.code.toByte())
        private const val HEADER_MIN_BYTES = 4 + 1 + 1 + 12 + 4 + 16
        private const val MAX_ENVELOPE_BYTES = 64 * 1024
        private const val MAX_EMBEDDING_DIM = 4096
        private const val MAX_STRING_LEN = 128
    }
}
