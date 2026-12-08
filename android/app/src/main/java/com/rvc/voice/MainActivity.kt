package com.rvc.voice
import android.Manifest
import android.app.Activity
import android.content.ContentValues
import android.content.Intent
import android.content.pm.PackageManager
import android.media.*
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.view.Gravity
import android.view.View
import android.widget.*
import java.io.File
import java.util.Locale

class MainActivity : Activity() {
    private lateinit var status: TextView
    private lateinit var input: EditText
    private lateinit var btns: List<Button>
    private var rvc: Rvc? = null
    private var tts: TextToSpeech? = null
    private var last: ShortArray? = null
    private var recording = false
    private var recorder: AudioRecord? = null
    private val recBuf = ArrayList<Short>()
    private lateinit var recBtn: Button

    private fun ui(f: () -> Unit) = runOnUiThread(f)
    private fun say(s: String) = ui { status.text = s }
    private fun busy(b: Boolean) = ui { btns.forEach { it.isEnabled = !b || it === recBtn && recording } }

    override fun onCreate(s: Bundle?) {
        super.onCreate(s)
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(40, 80, 40, 40) }
        val title = TextView(this).apply { text = "RVC Voice"; textSize = 26f }
        input = EditText(this).apply { hint = "اكتب النص هنا / Type text here"; minLines = 3; gravity = Gravity.TOP }
        val bText = Button(this).apply { text = "نص ← صوت الموديل (Text → Voice)"; setOnClickListener { fromText() } }
        recBtn = Button(this).apply { text = "● سجّل صوتك (Record)"; setOnClickListener { toggleRecord() } }
        val bFile = Button(this).apply { text = "اختر ملف WAV (Pick WAV)"; setOnClickListener { pick() } }
        val bPlay = Button(this).apply { text = "▶ تشغيل النتيجة (Play)"; setOnClickListener { play() } }
        val bSave = Button(this).apply { text = "حفظ في Downloads (Save)"; setOnClickListener { save() } }
        btns = listOf(bText, recBtn, bFile, bPlay, bSave)
        status = TextView(this).apply { text = "Starting..."; textSize = 15f; setPadding(0, 30, 0, 0) }
        listOf(title, input, bText, recBtn, bFile, bPlay, bSave, status).forEach { root.addView(it) }
        setContentView(ScrollView(this).apply { addView(root) })
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED)
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1)
        busy(true)
        Thread {
            try { rvc = Rvc(this) { say(it) }; say("Ready ✔"); busy(false) }
            catch (e: Throwable) { say("Model load failed: ${e.message}") }
        }.start()
        tts = TextToSpeech(this) { }
    }

    private fun process(samples: FloatArray, sr: Int) {
        val r = rvc ?: return say("Model not ready")
        busy(true)
        Thread {
            try {
                say("Converting voice ... (may take a while)")
                val x = WavIO.resample(samples, sr, 16000)
                if (x.size > 16000 * 40) throw IllegalArgumentException("Audio too long (max 40 s)")
                val t0 = System.currentTimeMillis()
                last = r.convert(x)
                say("Done ✔ in ${(System.currentTimeMillis() - t0) / 1000.0}s — press Play")
                play()
            } catch (e: Throwable) { say("Error: ${e.message}") }
            busy(false)
        }.start()
    }

    private fun fromText() {
        val txt = input.text.toString().trim()
        if (txt.isEmpty()) return say("Type some text first")
        val t = tts ?: return say("TTS not available")
        t.language = if (txt.any { it in '\u0600'..'\u06FF' }) Locale("ar") else Locale.getDefault()
        val f = File(cacheDir, "tts.wav"); f.delete()
        t.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(id: String?) {}
            override fun onError(id: String?) { say("TTS error") }
            override fun onDone(id: String?) {
                try { val (x, sr) = WavIO.read(f); process(x, sr) } catch (e: Throwable) { say("TTS read error: ${e.message}") }
            }
        })
        say("Generating speech ...")
        t.synthesizeToFile(txt, null, f, "u1")
    }

    private fun toggleRecord() {
        if (!recording) {
            val min = AudioRecord.getMinBufferSize(16000, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
            recorder = AudioRecord(MediaRecorder.AudioSource.MIC, 16000, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, min * 2)
            recBuf.clear(); recording = true; recorder!!.startRecording()
            recBtn.text = "■ إيقاف (Stop)"; say("Recording ...")
            Thread {
                val b = ShortArray(2048)
                while (recording) { val n = recorder!!.read(b, 0, b.size); for (i in 0 until n) recBuf.add(b[i]) }
            }.start()
        } else {
            recording = false; recorder?.stop(); recorder?.release()
            recBtn.text = "● سجّل صوتك (Record)"
            val x = FloatArray(recBuf.size) { recBuf[it] / 32768f }
            process(x, 16000)
        }
    }

    private fun pick() {
        startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "audio/*" }, 7)
    }

    override fun onActivityResult(req: Int, res: Int, data: Intent?) {
        super.onActivityResult(req, res, data)
        if (req == 7 && res == RESULT_OK && data?.data != null) {
            try {
                val f = File(cacheDir, "pick.wav")
                contentResolver.openInputStream(data.data!!)!!.use { i -> f.outputStream().use { o -> i.copyTo(o) } }
                val (x, sr) = WavIO.read(f); process(x, sr)
            } catch (e: Throwable) { say("Could not read file (use 16-bit WAV): ${e.message}") }
        }
    }

    private fun play() {
        val pcm = last ?: return say("Nothing to play yet")
        val at = AudioTrack.Builder()
            .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).build())
            .setAudioFormat(AudioFormat.Builder().setSampleRate(Rvc.OUT_SR).setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
            .setBufferSizeInBytes(pcm.size * 2).setTransferMode(AudioTrack.MODE_STATIC).build()
        at.write(pcm, 0, pcm.size); at.play()
    }

    private fun save() {
        val pcm = last ?: return say("Nothing to save yet")
        val v = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, "rvc_${System.currentTimeMillis()}.wav")
            put(MediaStore.Downloads.MIME_TYPE, "audio/wav")
        }
        val uri: Uri? = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, v)
        if (uri == null) return say("Save failed")
        contentResolver.openOutputStream(uri)!!.use { it.write(WavIO.write(pcm, Rvc.OUT_SR)) }
        say("Saved to Downloads ✔")
    }
}
