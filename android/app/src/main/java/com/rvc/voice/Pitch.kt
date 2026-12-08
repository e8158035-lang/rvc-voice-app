package com.rvc.voice
import kotlin.math.abs
import kotlin.math.sqrt

object Pitch {
    fun yin(x: FloatArray, frames: Int): FloatArray {
        val hop = 160; val w = 768; val tauMax = 330; val tauMin = 15; val thr = 0.15f
        val half = w / 2
        val raw = FloatArray(frames)
        val seg = FloatArray(w + tauMax)
        val d = FloatArray(tauMax + 2); val cm = FloatArray(tauMax + 2)
        for (i in 0 until frames) {
            val start = i * hop - half
            for (j in seg.indices) { val k = start + j; seg[j] = if (k >= 0 && k < x.size) x[k] else 0f }
            var e = 0.0
            for (j in 0 until w) e += (seg[j] * seg[j]).toDouble()
            if (sqrt(e / w) < 0.008) continue
            for (tau in 1..tauMax) { var s = 0f; for (j in 0 until w) { val v = seg[j] - seg[j + tau]; s += v * v }; d[tau] = s }
            var run = 0f; cm[0] = 1f
            for (tau in 1..tauMax) { run += d[tau]; cm[tau] = if (run > 0f) d[tau] * tau / run else 1f }
            var tau = tauMin; var found = -1
            while (tau < tauMax) {
                if (cm[tau] < thr) { while (tau + 1 < tauMax && cm[tau + 1] < cm[tau]) tau++; found = tau; break }
                tau++
            }
            if (found < 0) continue
            var tf = found.toFloat()
            if (found > 1 && found < tauMax) {
                val a = cm[found - 1]; val b = cm[found]; val c = cm[found + 1]; val den = 2 * (a - 2 * b + c)
                if (abs(den) > 1e-9f) tf += (a - c) / den
            }
            val f = 16000f / tf
            if (f in 50f..1100f) raw[i] = f
        }
        val out = FloatArray(frames); val win = FloatArray(5)
        for (i in 0 until frames) {
            for (k in -2..2) win[k + 2] = raw[(i + k).coerceIn(0, frames - 1)]
            win.sort(); out[i] = win[2]
        }
        return out
    }
}
