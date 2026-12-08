package com.rvc.voice
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

object WavIO {
    fun read(file: File): Pair<FloatArray, Int> {
        val b = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        var pos = 12; var sr = 16000; var ch = 1; var bits = 16
        while (pos + 8 <= b.limit()) {
            val id = String(ByteArray(4) { b.get(pos + it) }); val size = b.getInt(pos + 4)
            if (id == "fmt ") { ch = b.getShort(pos + 10).toInt(); sr = b.getInt(pos + 12); bits = b.getShort(pos + 22).toInt() }
            if (id == "data") {
                require(bits == 16) { "Only 16-bit WAV is supported" }
                val n = minOf(size, b.limit() - pos - 8) / 2 / ch
                val out = FloatArray(n)
                for (i in 0 until n) { var s = 0f; for (c in 0 until ch) s += b.getShort(pos + 8 + (i * ch + c) * 2) / 32768f; out[i] = s / ch }
                return Pair(out, sr)
            }
            pos += 8 + size + (size and 1)
        }
        error("No audio data in file")
    }

    fun resample(x: FloatArray, from: Int, to: Int): FloatArray {
        if (from == to) return x
        val ratio = from.toDouble() / to
        var src = x
        if (from > to) { // simple low-pass: moving average over the decimation window
            val w = maxOf(1, Math.round(ratio).toInt()); val y = FloatArray(x.size)
            var acc = 0f
            for (i in x.indices) { acc += x[i]; if (i >= w) acc -= x[i - w]; y[i] = acc / minOf(w, i + 1) }
            src = y
        }
        val n = (x.size / ratio).toInt(); val out = FloatArray(n)
        for (i in 0 until n) {
            val p = i * ratio; val i0 = p.toInt(); val fr = (p - i0).toFloat()
            val a = src[minOf(i0, src.size - 1)]; val c = src[minOf(i0 + 1, src.size - 1)]
            out[i] = a + (c - a) * fr
        }
        return out
    }

    fun write(pcm: ShortArray, sr: Int): ByteArray {
        val data = ByteBuffer.allocate(pcm.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        pcm.forEach { data.putShort(it) }
        val h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        h.put("RIFF".toByteArray()).putInt(36 + pcm.size * 2).put("WAVE".toByteArray()).put("fmt ".toByteArray())
            .putInt(16).putShort(1).putShort(1).putInt(sr).putInt(sr * 2).putShort(2).putShort(16)
            .put("data".toByteArray()).putInt(pcm.size * 2)
        return ByteArrayOutputStream().apply { write(h.array()); write(data.array()) }.toByteArray()
    }
}
