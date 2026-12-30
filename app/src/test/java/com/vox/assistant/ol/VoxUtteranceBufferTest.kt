package com.vox.assistant.ol

import com.vox.assistant.ol.service.VoxUtteranceRingBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VoxUtteranceBufferTest {

    @Test
    fun ring_buffer_preserves_latest_samples_and_wipes_on_snapshot() {
        val ring = VoxUtteranceRingBuffer(capacitySamples = 1600)
        val first = ShortArray(1000) { (it + 1).toShort() }
        val second = ShortArray(1000) { (it + 1001).toShort() }

        ring.append(first, first.size)
        ring.append(second, second.size)

        assertEquals(1600, ring.availableSamples())

        val snapshot = ring.snapshotAndClear(minSamples = 320)!!
        assertEquals(1600, snapshot.size)
        assertEquals(401.toShort(), snapshot[0])
        assertEquals(2000.toShort(), snapshot[snapshot.lastIndex])
        assertEquals(0, ring.availableSamples())

        assertNull(ring.snapshotAndClear(minSamples = 1))
    }

    @Test
    fun ring_buffer_rejects_snapshot_below_min_samples_and_still_wipes() {
        val ring = VoxUtteranceRingBuffer(capacitySamples = 1600)
        val shortFrame = ShortArray(200) { 77 }
        ring.append(shortFrame, shortFrame.size)
        assertEquals(200, ring.availableSamples())

        assertNull(ring.snapshotAndClear(minSamples = 320))
        assertEquals(0, ring.availableSamples())
        assertTrue(ring.snapshotAndClear(minSamples = 1) == null)

        val exact = ShortArray(320) { (it * 3).toShort() }
        ring.append(exact, exact.size)
        assertArrayEquals(exact, ring.snapshotAndClear(minSamples = 320))
    }
}
