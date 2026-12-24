package com.anopticlabs.gravel.transcription

import kotlin.math.abs
import kotlin.math.sqrt

private const val FRAME_SAMPLES = 320 // 20 ms at 16 kHz
private const val TARGET_RMS = 0.1f // -20 dBFS
private const val TARGET_PEAK = 0.9f
private const val MAX_GAIN = 178f // 45 dB

/**
 * Raises quiet dictation audio, in place, and returns it. Watch microphones can deliver speech
 * near -60 dBFS, where the recognizers' fixed floors start to cost words. The loudest tenth of
 * the 20 ms frames goes to -20 dBFS; one click does not hold the gain down, because the top
 * 0.1% of samples may clip. Audio that is loud enough is left alone, never turned down.
 */
fun raiseQuietSpeech(samples: FloatArray): FloatArray {
    val frames = samples.size / FRAME_SAMPLES
    if (frames == 0) return samples
    val rms = FloatArray(frames) { frame ->
        var energy = 0f
        for (i in frame * FRAME_SAMPLES until (frame + 1) * FRAME_SAMPLES) energy += samples[i] * samples[i]
        sqrt(energy / FRAME_SAMPLES)
    }
    rms.sort()
    val magnitudes = FloatArray(samples.size) { abs(samples[it]) }
    magnitudes.sort()
    val loud = rms[frames * 9 / 10]
    val peak = magnitudes[(samples.size * 999L / 1000).toInt()]
    if (loud <= 0f || peak <= 0f) return samples
    val gain = minOf(TARGET_RMS / loud, TARGET_PEAK / peak, MAX_GAIN)
    if (gain <= 1f) return samples
    for (i in samples.indices) samples[i] = (samples[i] * gain).coerceIn(-1f, 1f)
    return samples
}
