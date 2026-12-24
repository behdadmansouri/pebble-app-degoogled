package com.anopticlabs.gravel.transcription

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class QuietSpeechTest {
    private fun tone(amplitude: Float, size: Int = 16_000) =
        FloatArray(size) { (amplitude * sin(2 * PI * 200 * it / 16_000)).toFloat() }

    private fun FloatArray.peak() = maxOf { abs(it) }

    @Test
    fun quietSpeechReachesTheTargetLevel() {
        // A sine at -20 dBFS RMS peaks at 0.1 * sqrt(2).
        assertEquals(0.1414f, raiseQuietSpeech(tone(0.002f)).peak(), 0.002f)
    }

    @Test
    fun loudEnoughAudioIsUntouched() {
        assertContentEquals(tone(0.5f), raiseQuietSpeech(tone(0.5f)))
    }

    @Test
    fun theGainIsCapped() {
        assertEquals(0.0001f * 178f, raiseQuietSpeech(tone(0.0001f)).peak(), 0.0005f)
    }

    @Test
    fun oneClickNeitherHoldsTheGainDownNorLeavesTheRange() {
        val raised = raiseQuietSpeech(tone(0.002f).also { it[8_000] = 0.9f })
        assertEquals(1f, raised.peak())
        assertTrue(abs(raised[20]) > 0.1f)
    }

    @Test
    fun silenceAndTinyBuffersPassThrough() {
        assertContentEquals(FloatArray(16_000), raiseQuietSpeech(FloatArray(16_000)))
        assertContentEquals(floatArrayOf(0.01f), raiseQuietSpeech(floatArrayOf(0.01f)))
    }
}
