package com.taocrypt.micmask

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.ActivityManager
import android.content.Context
import micmask.core.FaissIvfIndex
import micmask.core.FileSegments
import micmask.core.FileVcMem
import micmask.core.FileVcOrt
import micmask.core.Mel
import micmask.core.Rmvpe
import micmask.core.RvcConfig
import micmask.core.RvcFilePipeline
import micmask.core.SvcFilePipeline
import micmask.core.SvcModel
import java.io.BufferedOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * 文件变声的执行（feat/file-vc）：引擎选择、按静音分段、逐段推理、段间交叉淡化、流式写盘、内存不足回退、日志。
 *
 * 引擎：
 *  - 跟随当前音色（默认）：[RvcFilePipeline] + 该音色的合成器。精度 fp32（文件模式 fp32 / 官方流式 fp32 / 兼容模式本身）
 *    或 int8（实时同款 QDQ）。fp32 开关关、没有 fp32 文件、低内存设备或内存估算不够时用 int8；fp32 加载或推理时内存不足，
 *    自动换 int8 重做这一段并提示。
 *  - 亚托莉句级（可选）：原来的句级三件套（[VcEngine]，int8 net_g），参数与以前相同。
 * 结果先逐段写进临时 f32 文件（内存里只有当前段），最后统一归一化写成 16 bit WAV。
 */
internal class FileVcRunner(private val ctx: Context) : java.io.Closeable {

    class Opts(
        val useVoice: Boolean, val pitch: Float, val indexRate: Float, val protect: Float,
        val maxSec: Float, val overlapSec: Float, val threads: Int, val fp32: Boolean, val npuF0: Boolean,
        val sentenceCfg: RvcConfig,
        /** 非空 = 用这个 SVC 模型（so-vits-svc 4.1，阶段 B1），优先于 [useVoice] */
        val svc: String? = null, val svcSpk: Int = 0, val svcNoise: Float = SvcFilePipeline.NOISE_DEFAULT,
    )

    class Out(val file: File, val display: String, val seconds: Float, val ms: Long, val sampleRate: Int,
              val engine: String, val precision: String, val segments: Int, val fallback: String?, val notice: String?)

    class Cancelled : RuntimeException("cancelled")

    private val env = OrtEnvironment.getEnvironment()

    /** 缓存的音色引擎（同音色、同文件、同设置时复用，省掉每次 3–10 s 加载） */
    private class VoiceEng(val key: String, val hubert: OrtSession, val rmvpe: OrtSession, val synth: OrtSession,
                           val pipe: RvcFilePipeline, val npu: NpuRmvpe?, private val opts: List<OrtSession.SessionOptions>) : java.io.Closeable {
        override fun close() {
            runCatching { npu?.close() }
            runCatching { synth.close() }; runCatching { hubert.close() }; runCatching { rmvpe.close() }
            opts.forEach { runCatching { it.close() } }
        }
    }
    private var eng: VoiceEng? = null

    /** 缓存的 SVC 引擎（同模型、同设置时复用） */
    private class SvcEng(val key: String, val hubert: OrtSession, val rmvpe: OrtSession, val synth: OrtSession,
                         val pipe: SvcFilePipeline, val npu: NpuRmvpe?, private val opts: List<OrtSession.SessionOptions>) : java.io.Closeable {
        override fun close() {
            runCatching { npu?.close() }
            runCatching { synth.close() }; runCatching { hubert.close() }; runCatching { rmvpe.close() }
            opts.forEach { runCatching { it.close() } }
        }
    }
    private var svcEng: SvcEng? = null
    val loaded get() = eng != null || svcEng != null

    override fun close() { eng?.close(); eng = null; closeSvc() }
    private fun closeVoice() { eng?.close(); eng = null }
    private fun closeSvc() { svcEng?.close(); svcEng = null }

    // ---------------------------------------------------------------- 内存采样

    /**
     * 原生堆 / Java 堆峰值：进度回调时采一次，另有后台线程每 100 ms 采一次（只读 mallinfo，开销很小）。
     * [beforeMb] = 本次开始前的原生堆，A/B 对比看「原生堆峰值 − 开始前原生堆」。
     */
    private class MemPeak : java.io.Closeable {
        val beforeMb: Long = heapMb()
        @Volatile var nativeMb: Long = beforeMb; @Volatile var javaMb: Long = 0L
        @Volatile private var on = true
        private val th = Thread({ while (on) { sample(); try { Thread.sleep(100) } catch (_: InterruptedException) { break } } }, "filevc-mem")
            .also { it.isDaemon = true; it.start() }
        fun sample() {
            nativeMb = maxOf(nativeMb, heapMb())
            val r = Runtime.getRuntime(); javaMb = maxOf(javaMb, (r.totalMemory() - r.freeMemory()) shr 20)
        }
        override fun close() { on = false; th.interrupt() }
        companion object { fun heapMb(): Long = android.os.Debug.getNativeHeapAllocatedSize() shr 20 }
    }

    /**
     * /proc/self/status 的 VmHWM（进程常驻内存峰值，MB）；读不到返回 -1。
     * 这是进程启动以来的峰值（含之前的实时变声、上一次转换），不是本次的：vivo 等机型写 /proc/self/clear_refs 清零会被拒，所以不再尝试清零。
     */
    private fun vmHwmMb(): Long = runCatching {
        File("/proc/self/status").readLines().firstOrNull { it.startsWith("VmHWM:") }
            ?.split(Regex("\\s+"))?.getOrNull(1)?.toLong()?.let { it shr 10 } ?: -1L
    }.getOrDefault(-1L)

    private fun availBytes(): Pair<Long, Boolean> = runCatching {
        val am = ctx.getSystemService(ActivityManager::class.java)
        val mi = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        (mi.availMem - mi.threshold) to am.isLowRamDevice
    }.getOrDefault(Long.MAX_VALUE to false)

    // ---------------------------------------------------------------- 主流程

    fun run(audio: FloatArray, srcName: String, o: Opts, sentence: () -> VcEngine?, stage: (String, Float) -> Unit, cancelled: () -> Boolean): Out {
        val t0 = System.currentTimeMillis()
        val mem = MemPeak()
        try { return runInner(audio, srcName, o, sentence, stage, cancelled, t0, mem) } finally { mem.close() }
    }

    private fun runInner(audio: FloatArray, srcName: String, o: Opts, sentence: () -> VcEngine?, stage: (String, Float) -> Unit, cancelled: () -> Boolean,
                         t0: Long, mem: MemPeak): Out {
        val svcName = o.svc?.takeIf { it.isNotBlank() }
        val svcConf = svcName?.let { n -> SvcModels.conf(ctx, n) ?: throw IllegalStateException(tr("SVC 模型 {0} 的文件不全或已损坏，请重新导入", n)) }
        val voice = ModelStore.currentVoice(ctx)
        var notice: String? = null
        var useVoice = svcName == null && o.useVoice && voice != null
        if (svcName == null && useVoice && ModelStore.isMv2(ctx, voice!!)) {
            useVoice = false
            notice = tr("当前是声纹音色（MeanVC2），文件变声暂不支持，已改用亚托莉句级")
            L.w("文件变声：当前音色 $voice 是声纹音色，改用亚托莉句级")
        }
        if (svcName == null && o.useVoice && voice == null) { useVoice = false; notice = tr("还没有音色，已改用亚托莉句级") }

        val sr = 16000
        val ov = (FileSegments.clampOverlap(o.overlapSec) * sr).toInt()
        val cuts = FileSegments.cuts(audio, sr, o.maxSec, o.overlapSec)
        val segs = FileSegments.plan(audio.size, cuts, ov)
        val outSr = when { svcConf != null -> svcConf.rate; useVoice -> 48000; else -> 40000 }
        val engineKey = when { svcName != null -> "svc:$svcName"; useVoice -> "voice:$voice"; else -> "sentence:atri" }
        val totalOut = FileSegments.mapPos(audio.size.toLong(), sr, outSr)
        val fadeOut = FileSegments.mapPos(ov.toLong(), sr, outSr).toInt()

        // ---- 引擎 ----
        var precision: String; var engineLabel: String; var fallback: String? = null
        var sent: VcEngine? = null
        if (svcName != null) {
            precision = "fp32"; engineLabel = tr("SVC {0}", svcName)
            // SVC 时不留着 RVC 音色引擎
            if (eng != null) { L.i("文件变声：改用 SVC，先释放音色引擎（原生堆 ${MemPeak.heapMb()}MB）"); closeVoice() }
            stage(tr("加载模型"), 0f)
            ensureSvc(svcName, svcConf!!, o)
        } else if (useVoice) {
            closeSvc()
            val v = voice!!
            val pick = pickSynth(v, o, stage)
            precision = pick.precision; fallback = pick.fallback
            if (pick.notice != null) notice = listOfNotNull(notice, pick.notice).joinToString("；")
            engineLabel = tr("音色 {0}", ModelStore.voiceLabel(ctx, v))
            stage(tr("加载模型"), 0f)
            try { ensureVoice(v, pick.file, o) } catch (t: Throwable) {
                if (pick.precision.startsWith("fp32") && !pick.compat && FileVcMem.isOom(t)) {
                    val i8 = FileVcModels.int8For(ctx, v) ?: throw t
                    L.w("文件变声：fp32 合成器加载时内存不足，改用 int8（${t.message}）")
                    close(); System.gc()
                    ensureVoice(v, i8, o); precision = "int8"; fallback = tr("加载 fp32 时内存不足")
                    notice = listOfNotNull(notice, tr("内存不足，已改用 int8 合成器")).joinToString("；")
                } else throw t
            }
        } else {
            precision = "int8"; engineLabel = tr("亚托莉句级")
            // 句级时不留着音色引擎（三个会话 + 权重），换回跟随音色时再加载（约 1–2 s）
            if (eng != null || svcEng != null) { L.i("文件变声：改用亚托莉句级，先释放音色 / SVC 引擎（原生堆 ${MemPeak.heapMb()}MB）"); close() }
            sent = sentence() ?: throw IllegalStateException(tr("亚托莉句级模型还没加载，先在上方「加载模型」"))
        }
        mem.sample()
        val e = eng
        val se = svcEng
        L.i("FILEVC_START 引擎=$engineKey 精度=$precision 合成器=${when { se != null -> svcName + SvcModels.ONNX_SUFFIX; useVoice -> synthName; else -> ModelStore.NET_G }} " +
            "输入=${"%.1f".format(audio.size / 16000f)}s 段数=${segs.size} 段长上限=${"%.0f".format(FileSegments.clampMaxSec(o.maxSec))}s 重叠=${"%.1f".format(FileSegments.clampOverlap(o.overlapSec))}s " +
            "切点(s)=${cuts.joinToString(",") { "%.1f".format(it / 16000f) }} 音高=${when { se != null -> if (se.npu != null) "RMVPE NPU 可用" else "RMVPE CPU"; useVoice -> if (e?.npu != null) "RMVPE NPU 可用" else "RMVPE CPU"; else -> "RMVPE CPU" }} " +
            "线程=${if (o.threads > 0) o.threads else "auto"} 检索=${"%.2f".format(o.indexRate)} 保护=${"%.2f".format(o.protect)} 变调=${o.pitch} 输出=${outSr}Hz" +
            (svcConf?.let { c -> " SVC采样率=${c.rate} Hop=${c.hop} 帧率=${"%.2f".format(c.fps)} 说话人=${o.svcSpk}/${c.characters.size}(${c.characters.getOrNull(o.svcSpk) ?: "?"}) " +
                "混合sid=${c.charaMix} 音量嵌入=${c.volume} 噪声=${"%.2f".format(o.svcNoise)} 每块上限=${se?.pipe?.maxFrames}帧" } ?: "") +
            (fallback?.let { " 回退=int8（$it）" } ?: ""))

        // ---- 逐段推理 + 流式写盘 ----
        val tmp = File(ctx.cacheDir, "filevc_${System.nanoTime()}.f32")
        var peak = 1e-9f
        val segMs = ArrayList<Long>()
        try {
            BufferedOutputStream(tmp.outputStream(), 1 shl 18).use { os ->
                val bb = ByteBuffer.allocate(1 shl 16).order(ByteOrder.LITTLE_ENDIAN)
                val st = FileSegments.Stitcher(totalOut, fadeOut) { buf, off, n ->
                    var i = off
                    while (i < off + n) {
                        bb.clear(); val k = minOf(off + n - i, bb.capacity() / 4)
                        for (j in 0 until k) { val v = buf[i + j]; if (kotlin.math.abs(v) > peak) peak = kotlin.math.abs(v); bb.putFloat(v) }
                        os.write(bb.array(), 0, k * 4); i += k
                    }
                }
                for (s in segs) {
                    if (cancelled()) throw Cancelled()
                    val ts = System.currentTimeMillis()
                    val x = audio.copyOfRange(s.ctxA, s.ctxB)
                    val label = if (segs.size > 1) tr("第 {0}/{1} 段", s.index + 1, segs.size) + " · " else ""
                    val prog: (String, Float) -> Unit = { name, pc ->
                        if (cancelled()) throw Cancelled()
                        mem.sample()
                        stage(label + name, (s.index + pc) / segs.size)
                    }
                    var y: FloatArray
                    var detail: String
                    if (svcName != null) {
                        val pp = svcEng!!.pipe
                        y = try { pp.convert(x, SvcFilePipeline.Params(o.pitch, o.svcSpk, o.svcNoise, System.nanoTime() + s.index)) { stg, pc -> prog(stg, pc) } }
                            catch (t: Throwable) { if (t !is Cancelled && micmask.core.FileVcMem.isOom(t)) throw IllegalStateException(tr("内存不足：把高级参数里的「分段长度上限」调短再试"), t) else throw t }
                        val tm = pp.timings
                        detail = "HuBERT=${tm["hubert"] ?: 0} 音高=${tm["f0"] ?: 0}(${pp.f0Used}) 合成=${tm["synth"] ?: 0} 帧=${pp.frames} 块=${pp.chunks}"
                    } else if (useVoice) {
                        val r = runVoiceSeg(x, o, prog, voice!!, precision)
                        y = r.first; detail = r.second
                        if (r.third != null) { precision = "int8"; fallback = r.third
                            notice = listOfNotNull(notice, tr("内存不足，已改用 int8 合成器")).joinToString("；") }
                    } else {
                        y = sent!!.convert(x, o.sentenceCfg.copy(normalize = false)) { stg, pc -> prog(stg, pc) }
                        detail = sent.timings().entries.joinToString(" ") { "${it.key}=${it.value}" }
                    }
                    mem.sample()
                    val start = FileSegments.mapPos(s.ctxA.toLong(), sr, outSr)
                    val want = (FileSegments.mapPos(s.ctxB.toLong(), sr, outSr) - start).toInt()
                    y = FileSegments.fit(y, want)
                    val lc = if (s.index == 0) -1L else FileSegments.mapPos(s.a.toLong(), sr, outSr)
                    val rc = if (s.index == segs.size - 1) -1L else FileSegments.mapPos(s.b.toLong(), sr, outSr)
                    st.push(y, start, lc, rc)
                    val ms = System.currentTimeMillis() - ts
                    segMs += ms
                    val sec = (s.ctxB - s.ctxA) / 16000f
                    L.i("FILEVC_SEG ${s.index + 1}/${segs.size} 长=${"%.1f".format((s.b - s.a) / 16000f)}s 推理=${"%.1f".format(sec)}s 耗时=${ms}ms RTF=${"%.3f".format(ms / 1000.0 / sec)} 精度=$precision $detail " +
                        "原生堆=${android.os.Debug.getNativeHeapAllocatedSize() shr 20}MB")
                }
                st.finish()
            }
            if (cancelled()) throw Cancelled()
            stage(tr("写入结果"), 0.99f)
            val stamp = java.text.SimpleDateFormat("MMdd_HHmmss", java.util.Locale.US).format(java.util.Date())
            val base = srcName.substringBeforeLast('.').ifBlank { "audio" } + "_micmask_$stamp"
            val saved = AudioIo.saveWavFromF32(ctx, tmp, totalOut, outSr, base, peak)
            val ms = System.currentTimeMillis() - t0
            mem.sample()
            val hwm = vmHwmMb()
            val endMb = MemPeak.heapMb()
            val srcSec = audio.size / 16000f
            L.i("FILEVC_DONE 引擎=$engineKey 精度=$precision 段数=${segs.size} 每段耗时(ms)=${segMs.joinToString(",")} " +
                "总耗时=${ms}ms 输入=${"%.1f".format(srcSec)}s RTF=${"%.3f".format(ms / 1000.0 / srcSec)} " +
                "本次开始前原生堆=${mem.beforeMb}MB 原生堆峰值=${mem.nativeMb}MB 本次原生堆增量=${mem.nativeMb - mem.beforeMb}MB 结束后原生堆=${endMb}MB Java堆峰值=${mem.javaMb}MB " +
                "进程峰值VmHWM(启动以来)=${hwm}MB " +
                "回退=${fallback?.let { "int8（$it）" } ?: "无"} 输出=${saved.file.name}")
            return Out(saved.file, saved.displayPath, totalOut.toFloat() / outSr, ms, outSr, engineLabel, precision, segs.size, fallback, notice)
        } finally { tmp.delete() }
    }

    // ---------------------------------------------------------------- 音色引擎

    private class Pick(val file: File, val precision: String, val compat: Boolean, val fallback: String?, val notice: String?)

    @Volatile private var synthName = ""

    /** 选合成器文件与精度（含老音色补生成 fp32、内存预估） */
    private fun pickSynth(v: String, o: Opts, stage: (String, Float) -> Unit): Pick {
        FileVcModels.compatFor(ctx, v)?.takeIf { FileVcModels.int8For(ctx, v) == null }?.let { return Pick(it, "fp32（兼容模式）", true, null, null) }
        val i8 = FileVcModels.int8For(ctx, v) ?: throw IllegalStateException(tr("音色 {0} 缺少合成器模型", ModelStore.voiceLabel(ctx, v)))
        if (!o.fp32) return Pick(i8, "int8", false, null, null)
        var f32 = FileVcModels.fp32For(ctx, v)
        var notice: String? = null
        if (f32 == null && FileVcModels.backfillFailedBefore(ctx, v)) {
            L.i("文件变声：音色 $v 之前补生成 fp32 失败过（int8 模型 ${FileVcModels.int8For(ctx, v)?.name} 没变），这次不再尝试，用 int8")
        } else if (f32 == null) {
            val n = FileVcModels.backfill(ctx, v) { s -> stage(s, 0f) }
            if (n.ok) { f32 = FileVcModels.fp32For(ctx, v); notice = tr("已为此音色补生成 fp32 模型（{0} MB，用时 {1} 秒）", n.bytes shr 20, "%.1f".format(n.ms / 1000.0)) }
            else {
                FileVcModels.markBackfillFailed(ctx, v); notice = tr("此音色没有 fp32 模型（{0}），用 int8", n.text)
                L.i("文件变声：音色 $v 补生成 fp32 未成功（${n.text}），已记下，同一份 int8 模型下次不再尝试")
            }
        }
        val (avail, lowRam) = availBytes()
        val why = FileVcMem.decide(true, f32 != null, lowRam, f32?.length() ?: 0, avail, FileSegments.clampMaxSec(o.maxSec) + 2 * FileSegments.clampOverlap(o.overlapSec) + 2, 768, 48000)
        L.i("文件变声：fp32 判断 $why（fp32 ${(f32?.length() ?: 0) shr 20}MB，可用内存 ${avail shr 20}MB，低内存设备=$lowRam，需要约 ${FileVcMem.fp32Need(f32?.length() ?: 0, FileSegments.clampMaxSec(o.maxSec) + 4, 768, 48000) shr 20}MB）")
        return when (why) {
            FileVcMem.Why.OK -> Pick(f32!!, "fp32", false, null, notice)
            FileVcMem.Why.NO_FP32_FILE -> Pick(i8, "int8", false, null, notice ?: tr("此音色没有 fp32 模型，用 int8"))
            FileVcMem.Why.LOW_RAM_DEVICE -> Pick(i8, "int8", false, tr("低内存设备"), tr("本机是低内存设备，已用 int8 合成器"))
            FileVcMem.Why.NOT_ENOUGH_MEMORY -> Pick(i8, "int8", false, tr("可用内存不够"), tr("可用内存不够跑 fp32，已用 int8 合成器"))
            FileVcMem.Why.SWITCH_OFF -> Pick(i8, "int8", false, null, null)
        }
    }

    private fun opts(threads: Int) = OrtSession.SessionOptions().apply {
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        if (threads > 0) setIntraOpNumThreads(threads)
        setInterOpNumThreads(1)
        // 关内存池 / 内存规划：中间内存每次 run 完就还，不在会话里越攒越多（见 FileVcOrt）
        FileVcOrt.applyFileMode(this)
    }

    private fun ensureVoice(v: String, synthF: File, o: Opts) {
        val idx = ModelStore.locate(ctx, ModelStore.voiceFile(v, ModelStore.LIVE_INDEX))
        val key = listOf(v, synthF.absolutePath, synthF.length(), synthF.lastModified(), idx?.length() ?: 0, o.threads, o.npuF0).joinToString("|")
        if (eng?.key == key) { synthName = synthF.name; return }
        close()
        val hubF = ModelStore.locate(ctx, ModelStore.HUBERT) ?: throw IllegalStateException(tr("缺模型 {0}，请先下载基础模型", ModelStore.HUBERT))
        val rmF = ModelStore.locate(ctx, ModelStore.RMVPE) ?: throw IllegalStateException(tr("缺模型 {0}，请先下载基础模型", ModelStore.RMVPE))
        val os = ArrayList<OrtSession.SessionOptions>()
        val sessions = ArrayList<OrtSession>()
        try {
            val t0 = System.currentTimeMillis()
            fun mk(f: File): OrtSession = env.createSession(f.absolutePath, opts(o.threads).also { os += it }).also { sessions += it }
            val syn = mk(synthF)
            val hub = mk(hubF)
            val rm = mk(rmF)
            val dim = RvcFilePipeline.embOf(syn)
            val index = idx?.let { f -> runCatching { FaissIvfIndex.load(f, dim) }.onFailure { L.w("文件变声：检索索引已跳过：${it.message}") }.getOrNull() }
            val pipe = RvcFilePipeline(env, hub, rm, syn, index)
            val npu = if (o.npuF0) runCatching { openNpuF0(rmF, rm) }.onFailure { L.w("文件变声：NPU 音高不可用：${it.message}") }.getOrNull() else null
            if (npu != null) pipe.npuF0 = npuF0Fn(npu)
            if (o.npuF0 && npu == null) L.i("文件变声：音高用 CPU（本机没有可用的 NPU 音高）")
            if (Prefs.main(ctx).getBoolean(FileVcModels.PREF_NPU_SYNTH, false)) L.i("文件变声：合成 NPU fp16 还没接入，按 CPU 跑")
            eng = VoiceEng(key, hub, rm, syn, pipe, npu, os)
            synthName = synthF.name
            L.i("文件变声：音色 $v 加载完成 ${System.currentTimeMillis() - t0}ms 合成器=${synthF.name} ${synthF.length() shr 20}MB ${if (pipe.compat) "兼容模式" else "流式图"} " +
                "特征 ${dim} 维 检索=${if (index != null) "有" else "无"} 音高=${npu?.desc?.let { "NPU $it" } ?: "CPU"}")
        } catch (t: Throwable) {
            sessions.forEach { runCatching { it.close() } }; os.forEach { runCatching { it.close() } }
            throw t
        }
    }

    private fun npuF0Fn(npu: NpuRmvpe): (FloatArray) -> FloatArray? = { x -> RvcFilePipeline.windowedF0(x, MtkHubert.N_IN, 12) { w ->
        val mel = Mel.logMel(w); val (flat, total) = Rmvpe.padMel(mel)
        require(total == npu.t) { "帧数不符" }
        Rmvpe.decode(npu.run(flat), mel[0].size, 360)
    } }

    /** SVC 引擎：HuBERT（feat 768 维）+ RMVPE + SVC 合成器（CPU fp32，关内存池） */
    private fun ensureSvc(name: String, conf: SvcModel.Conf, o: Opts) {
        val synF = SvcModels.onnx(ctx, name)
        val key = listOf(name, synF.length(), synF.lastModified(), o.threads, o.npuF0).joinToString("|")
        if (svcEng?.key == key) return
        closeSvc()
        val hubF = ModelStore.locate(ctx, ModelStore.HUBERT) ?: throw IllegalStateException(tr("缺模型 {0}，请先下载基础模型", ModelStore.HUBERT))
        val rmF = ModelStore.locate(ctx, ModelStore.RMVPE) ?: throw IllegalStateException(tr("缺模型 {0}，请先下载基础模型", ModelStore.RMVPE))
        val os = ArrayList<OrtSession.SessionOptions>()
        val sessions = ArrayList<OrtSession>()
        try {
            val t0 = System.currentTimeMillis()
            fun mk(f: File): OrtSession = env.createSession(f.absolutePath, opts(o.threads).also { os += it }).also { sessions += it }
            val syn = mk(synF)
            val lay = SvcModel.checkOnnx(SvcModels.ports(syn.inputInfo), SvcModels.ports(syn.outputInfo), conf)
            val hub = mk(hubF)
            if ("feat" !in hub.outputNames) throw IllegalStateException(tr("基础模型 {0} 没有 feat 输出，请更新基础模型", ModelStore.HUBERT))
            val rm = mk(rmF)
            val pipe = SvcFilePipeline(env, hub, rm, syn, conf, lay)
            val npu = if (o.npuF0) runCatching { openNpuF0(rmF, rm) }.onFailure { L.w("文件变声 SVC：NPU 音高不可用：${it.message}") }.getOrNull() else null
            if (npu != null) pipe.npuF0 = npuF0Fn(npu)
            svcEng = SvcEng(key, hub, rm, syn, pipe, npu, os)
            L.i("文件变声：SVC 模型 $name 加载完成 ${System.currentTimeMillis() - t0}ms 合成器=${synF.name} ${synF.length() shr 20}MB CPU fp32 " +
                "${conf.rate}Hz hop=${conf.hop} sid=${lay.sid} vol=${lay.vol} 说话人=${conf.characters.size} 音高=${npu?.desc?.let { "NPU $it" } ?: "CPU"}")
        } catch (t: Throwable) {
            sessions.forEach { runCatching { it.close() } }; os.forEach { runCatching { it.close() } }
            if (t is SvcModel.Problem) throw IllegalStateException(SvcModels.msg(t), t)
            throw t
        }
    }

    /** 跑一段；fp32 推理时内存不足 → 换 int8 重做这段，返回第三项 = 回退原因 */
    private fun runVoiceSeg(x: FloatArray, o: Opts, prog: (String, Float) -> Unit, v: String, precision: String): Triple<FloatArray, String, String?> {
        val p = RvcFilePipeline.Params(o.pitch, o.indexRate, o.protect)
        fun once(): Pair<FloatArray, String> {
            val e = eng!!
            val y = e.pipe.convert(x, p) { stg, pc -> prog(stg, pc) }
            val tm = e.pipe.timings
            return y to "HuBERT=${tm["hubert"] ?: 0} 检索=${tm["index"] ?: 0} 音高=${tm["f0"] ?: 0}(${e.pipe.f0Used}) 合成=${tm["synth"] ?: 0} 窗口=${e.pipe.windows}"
        }
        return try { once().let { Triple(it.first, it.second, null) } } catch (t: Throwable) {
            if (t is Cancelled || !precision.startsWith("fp32") || !FileVcMem.isOom(t)) throw t
            val i8 = FileVcModels.int8For(ctx, v) ?: throw t
            L.w("文件变声：fp32 推理时内存不足，这段改用 int8 重做（${t.message}）")
            close(); System.gc()
            ensureVoice(v, i8, o)
            once().let { Triple(it.first, it.second, tr("推理时内存不足")) }
        }
    }

    // ---------------------------------------------------------------- NPU 音高（复用实时的天玑 NPU RMVPE 图）

    private fun openNpuF0(rmF: File, cpu: OrtSession): NpuRmvpe? {
        if (!MtkVocoder.supported) return null
        val samples = npuSamples()
        val mels = samples.map { Rmvpe.padMel(Mel.logMel(it)) }
        val frames = Mel.logMel(samples[0])[0].size
        val t = mels[0].second
        val ref: (FloatArray) -> FloatArray = { flat ->
            OnnxTensor.createTensor(env, java.nio.FloatBuffer.wrap(flat), longArrayOf(1, 128, t.toLong())).use { tin ->
                cpu.run(mapOf(cpu.inputNames.first() to tin)).use { r -> (r.get(0) as OnnxTensor).floatBuffer.let { fb -> FloatArray(fb.remaining()).also { fb.get(it) } } }
            }
        }
        val tailOpts = ArrayList<OrtSession.SessionOptions>()
        val rm = MtkRmvpe.open(rmF, t, env, mels.map { it.first }, frames, ref,
            { tf -> env.createSession(tf.absolutePath, opts(0).also { tailOpts += it }) },
            { s -> runCatching { s.close() }; tailOpts.forEach { runCatching { it.close() } } })
        if (rm == null) tailOpts.forEach { runCatching { it.close() } }
        return rm
    }

    /** 与实时同一组校验样本（内置测速语音里取三段 1.02 s） */
    private fun npuSamples(): List<FloatArray> {
        val s = runCatching { micmask.core.BenchmarkSpeech.read48k() }.getOrNull()
        val n48 = MtkHubert.N_IN * 3
        if (s == null || s.size < n48) return listOf(java.util.Random(7).let { r -> FloatArray(MtkHubert.N_IN) { (r.nextFloat() - 0.5f) * 0.1f } })
        return listOf(1, 2, 3).map { q ->
            val off = (s.size - n48) * q / 4
            FloatArray(MtkHubert.N_IN) { i -> val j = off + 3 * i; (s[j].toInt() + s[j + 1] + s[j + 2]) / (3f * 32768) }
        }
    }
}
