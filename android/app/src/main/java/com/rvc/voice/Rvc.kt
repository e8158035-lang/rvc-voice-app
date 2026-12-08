package com.rvc.voice
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Random
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt

class Rvc(ctx: Context, onStatus: (String) -> Unit) {
    private val env = OrtEnvironment.getEnvironment()
    private val hubert: OrtSession
    private val synth: OrtSession
    companion object { const val OUT_SR = 40000 }

    init {
        fun prep(name: String): String {
            val f = File(ctx.filesDir, name)
            val len = ctx.assets.openFd(name).use { it.length }
            if (!f.exists() || f.length() != len) {
                onStatus("Preparing $name ...")
                ctx.assets.open(name).use { i -> f.outputStream().use { o -> i.copyTo(o, 1 shl 20) } }
            }
            return f.absolutePath
        }
        val hp = prep("hubert.onnx"); val sp = prep("synth.onnx")
        onStatus("Loading models ...")
        val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }
        hubert = env.createSession(hp, opts)
        synth = env.createSession(sp, OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) })
    }

    fun convert(input: FloatArray, shift: Int = 0): ShortArray {
        var x = input
        var peak = 0f; for (v in x) if (abs(v) > peak) peak = abs(v)
        if (peak > 0.95f) { val k = 0.95f / peak; x = FloatArray(x.size) { input[it] * k } }

        val src = OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, 1, x.size.toLong()))
        val hr = hubert.run(mapOf(hubert.inputNames.first() to src))
        val ho = hr[0] as OnnxTensor
        val shape = ho.info.shape
        val t = shape[1].toInt(); val c = shape[2].toInt()
        val feats = FloatArray(t * c); ho.floatBuffer.get(feats)
        hr.close(); src.close()

        val frames = t * 2
        val phone = FloatArray(frames * c)
        for (i in 0 until t) {
            System.arraycopy(feats, i * c, phone, (2 * i) * c, c)
            System.arraycopy(feats, i * c, phone, (2 * i + 1) * c, c)
        }
        val f0 = Pitch.yin(x, frames)
        val k = 2.0.pow(shift / 12.0).toFloat()
        val mn = 1127.0 * ln(1 + 50.0 / 700); val mx = 1127.0 * ln(1 + 1100.0 / 700)
        val pitch = LongArray(frames); val pitchf = FloatArray(frames)
        for (i in 0 until frames) {
            val f = f0[i] * k; pitchf[i] = f
            var mel = 1127.0 * ln(1 + f / 700.0)
            if (mel > 0) mel = (mel - mn) * 254 / (mx - mn) + 1
            if (mel <= 1) mel = 1.0
            if (mel > 255) mel = 255.0
            pitch[i] = mel.roundToInt().toLong()
        }
        val rng = Random(42)
        val rnd = FloatArray(192 * frames) { rng.nextGaussian().toFloat() }

        val tensors = listOf(
            OnnxTensor.createTensor(env, FloatBuffer.wrap(phone), longArrayOf(1, frames.toLong(), c.toLong())),
            OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(frames.toLong())), longArrayOf(1)),
            OnnxTensor.createTensor(env, LongBuffer.wrap(pitch), longArrayOf(1, frames.toLong())),
            OnnxTensor.createTensor(env, FloatBuffer.wrap(pitchf), longArrayOf(1, frames.toLong())),
            OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(0L)), longArrayOf(1)),
            OnnxTensor.createTensor(env, FloatBuffer.wrap(rnd), longArrayOf(1, 192, frames.toLong()))
        )
        val names = listOf("phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd")
        val res = synth.run(names.zip(tensors).toMap())
        val fb = (res[0] as OnnxTensor).floatBuffer
        val audio = FloatArray(fb.remaining()); fb.get(audio)
        res.close(); tensors.forEach { it.close() }
        return ShortArray(audio.size) { (audio[it].coerceIn(-1f, 1f) * 32767f).toInt().toShort() }
    }
}
