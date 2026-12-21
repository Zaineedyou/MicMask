package com.taocrypt.micmask

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.net.Uri
import micmask.core.SvcModel
import java.io.File

/**
 * SVC（so-vits-svc 4.1）模型的存放与导入（feat/file-vc 阶段 B1，只给文件变声用）。
 *
 * 存放：files/models/svc/<名字>_SoVits.onnx + <名字>.json（官方 onnx_export.py 导出的原样文件），与 RVC 音色分开，
 * 不出现在实时变声的音色列表里。导入时：
 *  1. 读 json（MoeVS 配置）：只收 so-vits-svc 4、编码器 vec-768-layer-12；其它编码器给「暂不支持」；
 *  2. 一起选了训练用 config.json 时再看 speech_encoder，必须是 vec768l12；
 *  3. 建一次 ORT 会话核对 ONNX 输入（c、f0、mel2ph、uv、noise[1,192,T]、sid，可选 vol）与 json 的 Volume / CharaMix / 说话人数是否一致。
 * 都对才落盘；不对给出具体哪一项不对。
 */
object SvcModels {
    const val ONNX_SUFFIX = "_SoVits.onnx"
    const val PREF_SEL = "file_svc_sel"
    const val PREF_SPK = "file_svc_spk"
    const val PREF_NOISE = "file_svc_noise"

    fun dir(ctx: Context) = File(ModelStore.internalDir(ctx), "svc")
    fun onnx(ctx: Context, name: String) = File(dir(ctx), name + ONNX_SUFFIX)
    fun json(ctx: Context, name: String) = File(dir(ctx), "$name.json")

    /** 已导入的 SVC 模型（两个文件都在） */
    fun list(ctx: Context): List<String> = dir(ctx).listFiles()
        ?.filter { it.isFile && it.name.endsWith(ONNX_SUFFIX) && it.length() > 1024 }
        ?.map { it.name.removeSuffix(ONNX_SUFFIX) }
        ?.filter { json(ctx, it).isFile }
        ?.sorted() ?: emptyList()

    fun conf(ctx: Context, name: String): SvcModel.Conf? = runCatching { SvcModel.parseConf(json(ctx, name).readText(), name) }
        .onFailure { L.w("SVC 模型 $name 的 json 读不了：${it.message}") }.getOrNull()

    fun delete(ctx: Context, name: String): Boolean {
        val a = onnx(ctx, name).delete(); val b = json(ctx, name).delete()
        L.i("SVC 模型 $name 已删除（onnx=$a json=$b）")
        return a || b
    }

    fun size(ctx: Context, name: String): Long = onnx(ctx, name).length() + json(ctx, name).length()

    /** 界面用的一行说明：44.1 kHz · 3 个说话人 · 带音量嵌入 */
    fun describe(c: SvcModel.Conf): String = listOfNotNull(
        "%.1f kHz".format(c.rate / 1000.0),
        if (c.characters.size > 1) tr("{0} 个说话人", c.characters.size) else null,
        if (c.volume) tr("带音量嵌入") else null,
    ).joinToString(" · ")

    // ---------------------------------------------------------------- 认文件

    /** 文件名看起来是 SVC 导出的合成器（<名字>_SoVits.onnx） */
    fun isSvcOnnxName(n: String) = n.endsWith(ONNX_SUFFIX, ignoreCase = true)

    /** ORT 输入输出 → 核对用的描述 */
    fun ports(m: Map<String, ai.onnxruntime.NodeInfo>): List<SvcModel.Port> = m.map { (k, v) ->
        val ti = v.info as? TensorInfo
        val t = when (ti?.type) { OnnxJavaType.FLOAT -> "float"; OnnxJavaType.INT64 -> "int64"; null -> "?"; else -> ti.type.name.lowercase() }
        SvcModel.Port(k, t, ti?.shape ?: LongArray(0))
    }

    /** 打开 ONNX 核对输入；不对抛 [SvcModel.Problem] */
    fun checkOnnxFile(f: File, c: SvcModel.Conf): SvcModel.Layout {
        val env = OrtEnvironment.getEnvironment()
        OrtSession.SessionOptions().use { so ->
            so.setIntraOpNumThreads(1)
            so.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT)
            env.createSession(f.absolutePath, so).use { s -> return SvcModel.checkOnnx(ports(s.inputInfo), ports(s.outputInfo), c) }
        }
    }

    /** 核对问题 → 界面文字 */
    fun msg(p: SvcModel.Problem): String {
        val a = p.args
        return when (p.code) {
            SvcModel.Code.NOT_JSON -> tr("json 文件读不了（{0}）", a.getOrElse(0) { "" })
            SvcModel.Code.NOT_SOVITS -> tr("这个 json 不是 so-vits-svc 4 用 onnx_export.py 导出的配置")
            SvcModel.Code.MISSING_FIELD -> tr("json 里缺少 {0}", a.getOrElse(0) { "" })
            SvcModel.Code.BAD_RATE -> tr("json 里的采样率 Rate={0} 不对", a.getOrElse(0) { "" })
            SvcModel.Code.BAD_HOP -> tr("json 里的 Hop={0} 不对", a.getOrElse(0) { "" })
            SvcModel.Code.ENCODER -> tr("暂不支持编码器 {0}：目前只支持 vec768l12（json 里 Hubert 为 vec-768-layer-12）", a.getOrElse(0) { "" })
            SvcModel.Code.CONFIG_ENCODER -> tr("暂不支持编码器 {0}：config.json 里 speech_encoder 不是 vec768l12", a.getOrElse(0) { "" })
            SvcModel.Code.NO_CHARACTERS -> tr("json 里没有说话人（Characters 为空）")
            SvcModel.Code.MISSING_INPUT -> tr("模型缺少输入 {0}，不是 so-vits-svc 4.1 导出的 ONNX", a.getOrElse(0) { "" })
            SvcModel.Code.EXTRA_INPUT -> tr("模型多了不认识的输入 {0}，不是官方 onnx_export.py 导出的", a.getOrElse(0) { "" })
            SvcModel.Code.BAD_TYPE -> tr("模型输入 {0} 的类型应为 {1}，实际是 {2}", a.getOrElse(0) { "" }, a.getOrElse(1) { "" }, a.getOrElse(2) { "" })
            SvcModel.Code.BAD_SHAPE -> tr("模型输入 {0} 的形状应为 {1}，实际是 {2}", a.getOrElse(0) { "" }, a.getOrElse(1) { "" }, a.getOrElse(2) { "" })
            SvcModel.Code.VOL_MISMATCH -> tr("json 和模型对不上：json 的 Volume 是 {0}，而模型{1}。请用同一次导出的两个文件", a.getOrElse(0) { "" },
                if (a.getOrElse(1) { "" } == "true") tr("有音量输入 vol") else tr("没有音量输入 vol"))
            SvcModel.Code.MIX_MISMATCH -> tr("json 和模型对不上：json 的 CharaMix 是 {0}，模型的 sid 是 {1}。请用同一次导出的两个文件", a.getOrElse(0) { "" }, a.getOrElse(1) { "" })
            SvcModel.Code.NO_OUTPUT -> tr("模型没有音频输出")
        }
    }

    // ---------------------------------------------------------------- 导入

    class ImportResult(val ok: List<String>, val errs: List<String>)

    /**
     * 文件变声页「导入 SVC 模型」：一次可选多组 <名字>_SoVits.onnx + <名字>.json（可附带 config.json）。
     * json 按「<名字>.json」与「<名字>_SoVits.onnx」配对；只有一个 onnx 和一个 json 时不看名字直接配对。
     */
    fun import(ctx: Context, uris: List<Uri>, nameOf: (Uri) -> String, tick: (String) -> Unit): ImportResult {
        val cr = ctx.contentResolver
        val onnxs = ArrayList<Pair<Uri, String>>(); val jsons = ArrayList<Pair<String, String>>()   // json: 文件名, 内容
        var cfgText: String? = null
        val errs = ArrayList<String>(); val ok = ArrayList<String>()
        for (u in uris) {
            val n = nameOf(u)
            when {
                n.endsWith(".onnx", true) -> onnxs += u to n
                n.endsWith(".json", true) -> {
                    val t = runCatching { cr.openInputStream(u)!!.use { it.readBytes().let { b -> if (b.size > 1 shl 20) null else String(b, Charsets.UTF_8) } } }.getOrNull()
                    when {
                        t == null -> errs += tr("{0}：读不了或太大", n)
                        SvcModel.configEncoder(t) != null || n.equals("config.json", true) -> cfgText = t
                        else -> jsons += n to t
                    }
                }
                else -> errs += tr("{0}：不是 SVC 模型文件（要 <名字>_SoVits.onnx 和 <名字>.json）", n)
            }
        }
        if (onnxs.isEmpty() && jsons.isEmpty() && errs.isEmpty()) errs += tr("没选到文件")
        if (onnxs.isEmpty() && jsons.isNotEmpty()) errs += tr("还要选同一次导出的 <名字>_SoVits.onnx")
        cfgText?.let { t -> try { SvcModel.checkConfigEncoder(t) } catch (p: SvcModel.Problem) { return ImportResult(emptyList(), errs + msg(p)) } }
        val usedJson = HashSet<String>()
        for ((u, n) in onnxs) {
            val stem = n.substringBeforeLast('.').let { if (it.endsWith("_SoVits", true)) it.dropLast(7) else it }
            val js = jsons.firstOrNull { it.first.substringBeforeLast('.').equals(stem, true) }
                ?: jsons.singleOrNull()?.takeIf { onnxs.size == 1 }
            if (js == null) { errs += tr("{0}：还要选同一次导出的 {1}.json", n, stem); continue }
            usedJson += js.first
            val tmp = File(dir(ctx).also { it.mkdirs() }, "import_${System.nanoTime()}.part")
            try {
                val c = SvcModel.parseConf(js.second, stem)
                val name = safeName(c.name).ifEmpty { safeName(stem) }.ifEmpty { "svc" }
                tick(n)
                cr.openInputStream(u)!!.use { i -> tmp.outputStream().use { i.copyTo(it, 1 shl 20) } }
                ModelCheck.onnxProblem(tmp)?.let { why -> throw IllegalStateException(tr("{0} 文件不完整或已损坏（{1}）", n, why)) }
                tick(tr("{0} · 核对输入", n))
                val lay = checkOnnxFile(tmp, c)
                val dst = onnx(ctx, name)
                dst.delete()
                if (!tmp.renameTo(dst)) throw java.io.IOException(tr("改名失败：{0}", dst.name))
                json(ctx, name).writeText(js.second)
                ok += name
                L.i("SVC 导入 $n + ${js.first} → $name：${c.rate}Hz hop=${c.hop} 编码器=${c.hubert} 说话人=${c.characters.size}（${c.characters.joinToString(",").take(80)}） " +
                    "CharaMix=${c.charaMix}/sid=${lay.sid} 音量=${c.volume} ${dst.length() shr 20}MB")
            } catch (p: SvcModel.Problem) {
                L.w("SVC 导入 $n 失败：${p.code} ${p.args.joinToString(",")}")
                errs += "$n：" + msg(p)
            } catch (t: Throwable) {
                L.e("SVC 导入 $n 失败", t)
                errs += "$n：" + (if (t is OutOfMemoryError) tr("内存不足") else (t.message ?: t.javaClass.simpleName))
            } finally { tmp.delete() }
        }
        for ((jn, _) in jsons) if (jn !in usedJson && onnxs.isNotEmpty()) errs += tr("{0}：没有对应的 _SoVits.onnx", jn)
        return ImportResult(ok, errs)
    }

    fun safeName(s: String) = s.replace(Regex("[^\\p{L}\\p{N}_.-]+"), "_").trim('_', '.').take(60)
}
