package r3.quorum.core.util

import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import kotlin.math.min

/**
 * Lightweight daemon thread pool for accelerating data-parallel optical DSP, alignment,
 * color calibration, soft demapping, and QC-LDPC decoding on both ART and JVM.
 */
object Parallel {

    val workerCount: Int = Runtime.getRuntime().availableProcessors().coerceIn(2, 8)

    private val executor: ExecutorService = Executors.newFixedThreadPool(workerCount) { runnable ->
        Thread(runnable, "quorum-worker").apply {
            isDaemon = true
        }
    }

    private val inWorker = ThreadLocal.withInitial { false }

    fun parallelRange(
        start: Int,
        endExclusive: Int,
        minChunkSize: Int = 1,
        action: (chunkStart: Int, chunkEnd: Int) -> Unit
    ) {
        val total = endExclusive - start
        if (total <= 0) return
        val effMin = minChunkSize.coerceAtLeast(1)
        if (inWorker.get() == true || total <= effMin || workerCount <= 1) {
            action(start, endExclusive)
            return
        }

        val maxChunks = (total + effMin - 1) / effMin
        val numChunks = min(workerCount, maxChunks)
        if (numChunks <= 1) {
            action(start, endExclusive)
            return
        }

        val chunkSize = (total + numChunks - 1) / numChunks
        val futures = ArrayList<Future<Unit>>(numChunks - 1)
        val firstEnd = min(endExclusive, start + chunkSize)

        var s = firstEnd
        while (s < endExclusive) {
            val cs = s
            val ce = min(endExclusive, s + chunkSize)
            futures.add(
                executor.submit(
                    Callable {
                        val prev = inWorker.get()
                        inWorker.set(true)
                        try {
                            action(cs, ce)
                        } finally {
                            inWorker.set(prev)
                        }
                    }
                )
            )
            s = ce
        }

        val prev = inWorker.get()
        inWorker.set(true)
        try {
            action(start, firstEnd)
        } finally {
            inWorker.set(prev)
        }

        for (f in futures) {
            try {
                f.get()
            } catch (e: ExecutionException) {
                throw e.cause ?: e
            }
        }
    }

    fun parallelFor(
        count: Int,
        minChunkSize: Int = 1,
        action: (Int) -> Unit
    ) {
        parallelRange(0, count, minChunkSize) { s, e ->
            for (i in s until e) {
                action(i)
            }
        }
    }
}
