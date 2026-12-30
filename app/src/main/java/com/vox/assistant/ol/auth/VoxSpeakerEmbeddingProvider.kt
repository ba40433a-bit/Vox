package com.vox.assistant.ol.auth

import android.content.Context
import java.util.Arrays
import kotlin.math.sqrt

/**
 * Project-owned OL contract for offline speaker-embedding extraction.
 *
 * Implementations MUST use an OL custom speaker-verification engine and MUST fail
 * closed with [EmbeddingExtractionResult.ModelNotProvisioned] when the engine
 * or weights are absent. Do NOT substitute RMS, pitch, or MFCC thresholds as
 * fake speaker verification.
 */
interface SpeakerEmbeddingProvider {
    val modelSpec: SpeakerModelSpec
    fun isModelAvailable(): Boolean
    fun extractEmbedding(pcm16: ShortArray, sampleRateHz: Int): EmbeddingExtractionResult
}

/**
 * OL-owned reference specification for the future OL custom speaker-verification engine.
 * No third-party models, runtimes, or external pretrained weights are present in this build.
 */
object OlSpeakerModelContract {
    val OL_SPEAKER_PENDING_SPEC = SpeakerModelSpec(
        modelId = "ol_speaker_engine_unprovisioned",
        displayName = "OL Custom Speaker Verification Engine (Pending)",
        version = "0.0-pending-ol",
        architecture = "OL Custom Architecture (Unprovisioned)",
        codeLicense = "Proprietary OL Custom Technology",
        checkpointLicenseNote = "Reserved strictly for future OL Custom Technology speaker verification weights.",
        sampleRateHz = 16000,
        featureType = "OL 16 kHz mono PCM16 acoustic pipeline",
        embeddingDimension = 0,
        approximateFp32SizeMb = 0f,
        approximateInt8SizeMb = 0f,
        expectedFileName = "ol_speaker_model.bin",
        expectedSha256 = null,
        isWeightsBundled = false
    )
}

/**
 * Default fail-closed provider while OL Custom Technology speaker-verification
 * weights and inference engine are not yet installed.
 */
class OlUnprovisionedSpeakerEmbeddingProvider(
    @Suppress("UNUSED_PARAMETER") context: Context? = null,
    override val modelSpec: SpeakerModelSpec = OlSpeakerModelContract.OL_SPEAKER_PENDING_SPEC
) : SpeakerEmbeddingProvider {

    override fun isModelAvailable(): Boolean = false

    override fun extractEmbedding(pcm16: ShortArray, sampleRateHz: Int): EmbeddingExtractionResult {
        if (sampleRateHz != modelSpec.sampleRateHz) {
            return EmbeddingExtractionResult.InvalidAudio(
                "Engine requires ${modelSpec.sampleRateHz} Hz mono PCM16 input."
            )
        }
        return EmbeddingExtractionResult.ModelNotProvisioned(
            "OL custom speaker verification engine is not yet installed."
        )
    }
}

/**
 * Pure mathematical utilities for L2-normalized speaker embeddings.
 */
object VoxSpeakerMath {

    fun l2Normalize(vector: FloatArray): FloatArray? {
        if (vector.isEmpty()) return null
        var sumSq = 0.0
        for (v in vector) {
            if (!v.isFinite()) return null
            sumSq += (v * v).toDouble()
        }
        val norm = sqrt(sumSq)
        if (!norm.isFinite() || norm <= 1e-8) return null
        val out = FloatArray(vector.size)
        for (i in vector.indices) {
            out[i] = (vector[i] / norm).toFloat()
        }
        return out
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        if (a.isEmpty() || a.size != b.size) return -1f
        var dot = 0.0
        var normASq = 0.0
        var normBSq = 0.0
        for (i in a.indices) {
            val av = a[i]
            val bv = b[i]
            if (!av.isFinite() || !bv.isFinite()) return -1f
            dot += (av * bv).toDouble()
            normASq += (av * av).toDouble()
            normBSq += (bv * bv).toDouble()
        }
        val denom = sqrt(normASq) * sqrt(normBSq)
        if (!denom.isFinite() || denom <= 1e-8) return -1f
        return (dot / denom).toFloat().coerceIn(-1f, 1f)
    }

    fun computeCentroid(embeddings: List<FloatArray>): FloatArray? {
        if (embeddings.isEmpty()) return null
        val dim = embeddings[0].size
        if (dim <= 0) return null
        val accumulator = DoubleArray(dim)
        for (emb in embeddings) {
            if (emb.size != dim) return null
            val normalized = l2Normalize(emb) ?: return null
            for (i in 0 until dim) {
                accumulator[i] += normalized[i].toDouble()
            }
        }
        val averaged = FloatArray(dim) { i -> (accumulator[i] / embeddings.size).toFloat() }
        return l2Normalize(averaged)
    }

    fun pairwiseMinAndMeanSimilarity(embeddings: List<FloatArray>): Pair<Float, Float>? {
        if (embeddings.size < 2) return null
        var minSim = 1f
        var sum = 0.0
        var pairs = 0
        for (i in embeddings.indices) {
            for (j in i + 1 until embeddings.size) {
                val sim = cosineSimilarity(embeddings[i], embeddings[j])
                if (sim < minSim) minSim = sim
                sum += sim
                pairs++
            }
        }
        if (pairs == 0) return null
        return Pair(minSim, (sum / pairs).toFloat())
    }

    fun wipe(array: FloatArray?) {
        if (array != null) Arrays.fill(array, 0f)
    }

    fun wipe(array: ByteArray?) {
        if (array != null) Arrays.fill(array, 0.toByte())
    }

    fun wipe(array: ShortArray?) {
        if (array != null) Arrays.fill(array, 0.toShort())
    }
}
