package micmask.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * 文件变声 SVC 引擎（feat/file-vc 阶段 B1）：so-vits-svc 4.1 官方 onnx_export.py 导出的合成器，整段算特征、按块合成。
 *
 *  1. 段首尾各补 0.5 s 静音
 *  2. 内容特征：基础模型 hubert_dyn8.onnx 的 feat 输出（ContentVec 第 12 层，768 维，50 帧/秒）
 *  3. 音高：RMVPE（CPU 会话，或调用方给的 [npuF0]），100 帧/秒
 *  4. 对齐到 SVC 帧率（Rate / Hop，默认 44.1 kHz / 512 ≈ 86.1 帧/秒）：内容与音高按最近邻展开，无声帧 f0 线性插值，uv = 有声
 *     （[SvcModel.alignContent] / [SvcModel.alignF0]）；带音量嵌入时按帧算均方根音量
 *  5. 噪声 noise[1,192,T] = 标准正态 × 噪声比例（默认 0.4），每段用同一个种子生成一次再按块切
 *  6. 合成：T 不超过 [maxFrames] 时整段一次；更长时分块（两边各带 [ctxFrames] 帧上下文，相邻块 [xfFrames] 帧线性交叉淡化）
 *
 * 输出：模型采样率（Rate），长度 = 输入长度按采样率换算。不做归一化。
 * 推理代码为本项目自写，只按导出 ONNX 的输入输出约定使用模型。
 */
class SvcFilePipeline(
    private val env: OrtEnvironment,
    private val hubert: OrtSession,
    private val rmvpe: OrtSession,
    private val synth: OrtSession,
    val conf: SvcModel.Conf,
    private val layout: SvcModel.Layout,
) {
    var npuF0: ((FloatArray) -> FloatArray?)? = null
    @Volatile var f0Used = "RMVPE CPU"; private set

    /** 每块最多多少帧（≈ 11.6 s @ 86.1 帧/秒） */
    var maxFrames = 1000
    var ctxFrames = 32
    var xfFrames = 8

    val timings = LinkedHashMap<String, Long>()
    var chunks = 0; private set
    var frames = 0; private set

    class Params(val pitchShift: Float, val speaker: Int, val noiseScale: Float, val seed: Long)

    fun convert(x16: FloatArray, p: Params, progress: (String, Float) -> Unit = { _, _ -> }): FloatArray {
        timings.clear(); chunks = 0
        val pad = PAD16
        val x = FloatArray(x16.size + 2 * pad).also { System.arraycopy(x16, 0, it, pad, x16.size) }
        val rate = conf.rate; val hop = conf.hop
        val t = SvcModel.frames(x.size, rate, hop)
        frames = t
        require(t > 0) { "音频太短" }

        progress("HuBERT", 0.02f)
        var t0 = System.nanoTime()
        val feats = runHubert(x)
        val c = SvcModel.alignContent(feats, t)
        timings["hubert"] = ms(t0)

        progress("RMVPE", 0.25f)
        t0 = System.nanoTime()
        val f0raw = runF0(x)
        val (f0, uv) = SvcModel.alignF0(f0raw, t, p.pitchShift)
        timings["f0"] = ms(t0)
        val vol = if (layout.vol) SvcModel.volume(x, t, rate, hop) else null

        // 噪声 [192, T]
        val rnd = java.util.Random(p.seed)
        val ch = SvcModel.NOISE_CH
        val noise = FloatArray(ch * t) { (rnd.nextGaussian() * p.noiseScale).toFloat() }

        progress("合成", 0.35f)
        t0 = System.nanoTime()
        val out = FloatArray(t * hop)
        val plan = SvcModel.chunks(t, maxFrames, ctxFrames, xfFrames)
        for ((k, ck) in plan.withIndex()) {
            val y = runSynth(c, f0, uv, vol, noise, t, ck.a, ck.b, p.speaker)
            chunks++
            val keepB = if (k == plan.size - 1) ck.e else minOf(t, ck.e + xfFrames)
            val from = (ck.s - ck.a) * hop
            val n = (keepB - ck.s) * hop
            val xf = if (k == 0) 0 else xfFrames * hop
            val base = ck.s * hop
            for (i in 0 until n) {
                val src = from + i
                val v = if (src < y.size) y[src] else 0f
                val at = base + i
                if (at >= out.size) break
                out[at] = if (i < xf) { val w = (i + 0.5f) / xf; out[at] * (1f - w) + v * w } else v
            }
            progress("合成", 0.35f + 0.65f * (k + 1) / plan.size)
        }
        timings["synth"] = ms(t0)

        val padOut = FileSegments.mapPos(pad.toLong(), 16000, rate).toInt()
        val want = FileSegments.mapPos(x16.size.toLong(), 16000, rate).toInt()
        val y = if (padOut < out.size) out.copyOfRange(padOut, minOf(out.size, padOut + want)) else FloatArray(0)
        return FileSegments.fit(y, want)
    }

    private fun runSynth(c: FloatArray, f0: FloatArray, uv: FloatArray, vol: FloatArray?, noise: FloatArray, t: Int, a: Int, b: Int, spk: Int): FloatArray {
        val l = b - a
        val d = SvcModel.DIM
        val ch = SvcModel.NOISE_CH
        val cc = c.copyOfRange(a * d, b * d)
        val ff = f0.copyOfRange(a, b)
        val uu = uv.copyOfRange(a, b)
        val mel2ph = LongArray(l) { it + 1L }   // 模型里 c 前面补了一帧 0，下标从 1 开始取
        val nz = FloatArray(ch * l)
        for (k in 0 until ch) System.arraycopy(noise, k * t + a, nz, k * l, l)
        val ins = LinkedHashMap<String, OnnxTensor>()
        try {
            ins["c"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(cc), longArrayOf(1, l.toLong(), d.toLong()))
            ins["f0"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(ff), longArrayOf(1, l.toLong()))
            ins["mel2ph"] = OnnxTensor.createTensor(env, LongBuffer.wrap(mel2ph), longArrayOf(1, l.toLong()))
            ins["uv"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(uu), longArrayOf(1, l.toLong()))
            ins["noise"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(nz), longArrayOf(1, ch.toLong(), l.toLong()))
            ins["sid"] = if (layout.sid == SvcModel.Sid.MIX) {
                val n = conf.characters.size
                OnnxTensor.createTensor(env, FloatBuffer.wrap(SvcModel.mixRows(l, n, spk)), longArrayOf(l.toLong(), n.toLong()))
            } else OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(spk.coerceAtLeast(0).toLong())), longArrayOf(1))
            if (vol != null) ins["vol"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(vol.copyOfRange(a, b)), longArrayOf(1, l.toLong()))
            synth.run(ins).use { r ->
                val fb = (r.get(0) as OnnxTensor).floatBuffer
                return FloatArray(fb.remaining()).also { fb.get(it) }
            }
        } finally { ins.values.forEach { runCatching { it.close() } } }
    }

    private fun runHubert(x: FloatArray): Array<FloatArray> {
        val inName = hubert.inputNames.first()
        val want = "feat".takeIf { it in hubert.outputNames } ?: hubert.outputNames.first()
        OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, x.size.toLong())).use { tin ->
            hubert.run(mapOf(inName to tin), setOf(want)).use { res ->
                val o = res.get(0) as OnnxTensor
                val sh = (o.info as TensorInfo).shape
                val n = sh[1].toInt(); val d = sh[2].toInt()
                require(d == SvcModel.DIM) { "HuBERT 输出 $d 维，SVC 需要 768 维" }
                val flat = FloatArray(n * d); o.floatBuffer.get(flat)
                return Array(n) { i -> flat.copyOfRange(i * d, (i + 1) * d) }
            }
        }
    }

    private fun runF0(x: FloatArray): FloatArray {
        npuF0?.let { f ->
            val r = runCatching { f(x) }.getOrNull()
            if (r != null && r.size >= x.size / 160) { f0Used = "RMVPE NPU"; return r }
        }
        f0Used = "RMVPE CPU"
        val mel = Mel.logMel(x)
        val (flat, total) = Rmvpe.padMel(mel)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(flat), longArrayOf(1, mel.size.toLong(), total.toLong())).use { tin ->
            rmvpe.run(mapOf(rmvpe.inputNames.first() to tin)).use { res ->
                val o = res.get(0) as OnnxTensor
                val dd = (o.info as TensorInfo).shape[2].toInt()
                val all = FloatArray(o.floatBuffer.remaining()); o.floatBuffer.get(all)
                return Rmvpe.decode(all, mel[0].size, dd)
            }
        }
    }

    private fun ms(t: Long) = (System.nanoTime() - t) / 1_000_000

    companion object {
        /** 段首尾补的静音（16 kHz 样本，0.5 s） */
        const val PAD16 = 8000
        const val NOISE_DEFAULT = 0.4f
    }
}
