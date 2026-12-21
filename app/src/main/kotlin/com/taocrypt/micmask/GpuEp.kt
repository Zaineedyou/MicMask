package com.taocrypt.micmask

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.util.Collections
import java.util.WeakHashMap

/**
 * 合成器用 GPU（ORT WebGPU EP，Android 上由 Dawn 走 Vulkan），实验功能，默认关。
 * 只给合成器（非特征侧）会话挂 WebGPU；挂不上 / 建会话失败一律退回 CPU，不影响出声。
 * 需要带 WebGPU EP 的通用 onnxruntime-android（gradle 加 -PmicmaskWebgpu=true）；
 * 默认的 -qnn 包没有 WebGPU EP，开了也只会记一行日志然后继续用 CPU。
 */
object GpuEp {
    @Volatile var enabled = false
        private set
    @Volatile private var unavailable: String? = null
    private val marked: MutableSet<OrtSession.SessionOptions> =
        Collections.synchronizedSet(Collections.newSetFromMap(WeakHashMap<OrtSession.SessionOptions, Boolean>()))
    private val cpuOnlyDepth = ThreadLocal<Int>()

    /** 开 / 关；每次重新开启都清掉「不可用」记录，允许再试一次 */
    fun set(on: Boolean) { if (on && !enabled) unavailable = null; enabled = on }

    /** 给这份 SessionOptions 挂上 WebGPU EP；成功返回 true */
    fun apply(so: OrtSession.SessionOptions): Boolean {
        if (!enabled || (cpuOnlyDepth.get() ?: 0) > 0 || unavailable != null) return false
        return try {
            OrtEnvironment.getEnvironment().version   // 先建 OrtEnvironment，否则 addWebGPU 报「DefaultLogger 未注册」
            so.addWebGPU(HashMap<String, String>())
            marked.add(so)
            true
        } catch (t: Throwable) {
            unavailable = t.message ?: t.javaClass.simpleName
            L.e("GPU(Vulkan)：这个 onnxruntime 包没有 WebGPU EP 或设备不支持，合成器改用 CPU", t)
            false
        }
    }

    fun isGpu(so: OrtSession.SessionOptions) = marked.contains(so)

    /** 块内新建的 SessionOptions 不再挂 GPU（GPU 建会话失败后的 CPU 回退用） */
    fun <T> cpuOnly(block: () -> T): T {
        cpuOnlyDepth.set((cpuOnlyDepth.get() ?: 0) + 1)
        try { return block() } finally { cpuOnlyDepth.set((cpuOnlyDepth.get() ?: 1) - 1) }
    }
}
