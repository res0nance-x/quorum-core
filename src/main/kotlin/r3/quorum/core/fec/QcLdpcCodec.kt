package r3.quorum.core.fec

import java.util.EnumMap
import kotlin.math.abs
import kotlin.random.Random

enum class FecRate(
    val id: Int,
    val label: String,
    val kb: Int,
    val mb: Int
) {
    RATE_1_2(0, "1/2", kb = 12, mb = 12),
    RATE_2_3(1, "2/3", kb = 16, mb = 8),
    RATE_3_4(2, "3/4", kb = 18, mb = 6),
    RATE_5_6(3, "5/6", kb = 20, mb = 4),
    RATE_7_8(4, "7/8", kb = 21, mb = 3);

    val kBits: Int get() = kb * QcLdpcCodec.Z
    val mBits: Int get() = mb * QcLdpcCodec.Z
    val dataBytes: Int get() = kBits / 8

    companion object {
        fun fromId(id: Int): FecRate? = entries.firstOrNull { it.id == id }
    }
}

data class LdpcBlockResult(
    val dataBits: BooleanArray,
    val converged: Boolean,
    val iterations: Int,
    val flippedBits: Int
)

/**
 * Layer 2 — Structured Quasi-Cyclic LDPC (QC-LDPC) codec with dual-diagonal exact O(N) systematic
 * encoding, deterministic girth >= 6 (4-cycle-free) base graph construction, and fast CSR Layered
 * Normalized Min-Sum soft-decision belief propagation.
 *
 * Sign convention: LLR > 0f favors bit 0 (false); LLR < 0f favors bit 1 (true).
 */
object QcLdpcCodec {

    const val NB = 24
    const val Z = 128
    const val N = NB * Z // 3072 bits (384 bytes)
    const val CODEWORD_BYTES = N / 8

    private class RateGraph(
        val rate: FecRate,
        val baseMatrix: Array<IntArray>,
        val checkRowPtr: IntArray,
        val edgeVar: IntArray
    ) {
        val kb: Int get() = rate.kb
        val mb: Int get() = rate.mb
        val kBits: Int get() = rate.kBits
        val mBits: Int get() = rate.mBits
    }

    private val graphs: EnumMap<FecRate, RateGraph> by lazy {
        EnumMap<FecRate, RateGraph>(FecRate::class.java).apply {
            for (rate in FecRate.entries) {
                put(rate, buildRateGraph(rate))
            }
        }
    }

    fun encodeBlock(
        rate: FecRate,
        dataBits: BooleanArray,
        dataBitOffset: Int = 0,
        outCodeword: BooleanArray = BooleanArray(N),
        outOffset: Int = 0
    ): BooleanArray {
        val g = graphs[rate]!!
        val kb = g.kb
        val mb = g.mb
        val kBits = g.kBits
        val h = mb / 2
        val base = g.baseMatrix

        for (i in 0 until kBits) {
            outCodeword[outOffset + i] = if (dataBitOffset + i < dataBits.size) {
                dataBits[dataBitOffset + i]
            } else {
                false
            }
        }

        // Accumulate lambda[row][z] = XOR of data variable bits participating in macro-row `row`.
        val lambda = Array(mb) { BooleanArray(Z) }
        for (r in 0 until mb) {
            val lamR = lambda[r]
            val hRow = base[r]
            for (c in 0 until kb) {
                val shift = hRow[c]
                if (shift < 0) continue
                val colBase = outOffset + c * Z
                for (z in 0 until Z) {
                    val vBit = outCodeword[colBase + ((z + shift) and 127)]
                    if (vBit) lamR[z] = !lamR[z]
                }
            }
        }

        // Dual-diagonal parity recursion:
        // p0[z] = XOR_{i=0..mb-1} lambda[i][z]
        val p = Array(mb) { BooleanArray(Z) }
        val p0 = p[0]
        for (z in 0 until Z) {
            var acc = false
            for (r in 0 until mb) {
                acc = acc xor lambda[r][z]
            }
            p0[z] = acc
        }

        // p1[z] = lambda[0][z] xor p0[(z + 1) mod Z]
        val p1 = p[1]
        for (z in 0 until Z) {
            p1[z] = lambda[0][z] xor p0[(z + 1) and 127]
        }

        for (r in 1 until mb - 1) {
            val prev = p[r]
            val next = p[r + 1]
            val lamR = lambda[r]
            if (r == h) {
                for (z in 0 until Z) {
                    next[z] = lamR[z] xor p0[z] xor prev[z]
                }
            } else {
                for (z in 0 until Z) {
                    next[z] = lamR[z] xor prev[z]
                }
            }
        }

        for (r in 0 until mb) {
            val dstBase = outOffset + (kb + r) * Z
            val src = p[r]
            for (z in 0 until Z) {
                outCodeword[dstBase + z] = src[z]
            }
        }
        return outCodeword
    }

    fun decodeBlock(
        rate: FecRate,
        llrs: FloatArray,
        llrOffset: Int = 0,
        maxIterations: Int = 40,
        normFactor: Float = 0.75f
    ): LdpcBlockResult {
        val g = graphs[rate]!!
        val mBits = g.mBits
        val kBits = g.kBits
        val rowPtr = g.checkRowPtr
        val edgeVar = g.edgeVar

        val q = FloatArray(N) { v -> llrs[llrOffset + v].coerceIn(-30f, 30f) }
        val rMsg = FloatArray(edgeVar.size)

        fun isZeroSyndrome(): Boolean {
            for (row in 0 until mBits) {
                var parity = false
                for (e in rowPtr[row] until rowPtr[row + 1]) {
                    if (q[edgeVar[e]] < 0f) parity = !parity
                }
                if (parity) return false
            }
            return true
        }

        var converged = isZeroSyndrome()
        var iterations = 0

        if (!converged) {
            val maxDeg = 32
            val v2cBuf = FloatArray(maxDeg)
            val signBuf = BooleanArray(maxDeg)

            for (iter in 1..maxIterations) {
                iterations = iter
                for (row in 0 until mBits) {
                    val start = rowPtr[row]
                    val end = rowPtr[row + 1]
                    val deg = end - start

                    var totalSignNeg = false
                    var min1 = Float.POSITIVE_INFINITY
                    var min2 = Float.POSITIVE_INFINITY
                    var min1Idx = 0

                    for (d in 0 until deg) {
                        val e = start + d
                        val v2c = q[edgeVar[e]] - rMsg[e]
                        v2cBuf[d] = v2c
                        val isNeg = v2c < 0f
                        signBuf[d] = isNeg
                        if (isNeg) totalSignNeg = !totalSignNeg
                        val mag = abs(v2c)
                        if (mag < min1) {
                            min2 = min1
                            min1 = mag
                            min1Idx = d
                        } else if (mag < min2) {
                            min2 = mag
                        }
                    }

                    for (d in 0 until deg) {
                        val e = start + d
                        val minMag = if (d == min1Idx) min2 else min1
                        val outSignNeg = totalSignNeg xor signBuf[d]
                        val scaled = normFactor * minMag
                        val newR = (if (outSignNeg) -scaled else scaled).coerceIn(-25f, 25f)
                        rMsg[e] = newR
                        q[edgeVar[e]] = (v2cBuf[d] + newR).coerceIn(-50f, 50f)
                    }
                }

                if (isZeroSyndrome()) {
                    converged = true
                    break
                }
            }
        }

        var flipped = 0
        for (v in 0 until N) {
            val hard = q[v] < 0f
            val initHard = llrs[llrOffset + v] < 0f
            if (hard != initHard) flipped++
        }
        val dataOut = BooleanArray(kBits) { v -> q[v] < 0f }
        return LdpcBlockResult(
            dataBits = dataOut,
            converged = converged,
            iterations = iterations,
            flippedBits = flipped
        )
    }

    fun verifyZeroSyndrome(rate: FecRate, codeword: BooleanArray, offset: Int = 0): Boolean {
        val g = graphs[rate]!!
        val mBits = g.mBits
        val rowPtr = g.checkRowPtr
        val edgeVar = g.edgeVar
        for (row in 0 until mBits) {
            var parity = false
            for (e in rowPtr[row] until rowPtr[row + 1]) {
                if (codeword[offset + edgeVar[e]]) parity = !parity
            }
            if (parity) return false
        }
        return true
    }

    fun hasFourCycles(rate: FecRate): Boolean {
        val g = graphs[rate]!!
        val h = g.baseMatrix
        val mb = g.mb
        for (r1 in 0 until mb) {
            for (r2 in (r1 + 1) until mb) {
                for (c1 in 0 until NB) {
                    val s11 = h[r1][c1]
                    val s21 = h[r2][c1]
                    if (s11 < 0 || s21 < 0) continue
                    for (c2 in (c1 + 1) until NB) {
                        val s12 = h[r1][c2]
                        val s22 = h[r2][c2]
                        if (s12 < 0 || s22 < 0) continue
                        if (((s11 - s12 + s22 - s21) and 127) == 0) {
                            return true
                        }
                    }
                }
            }
        }
        return false
    }

    private fun buildRateGraph(rate: FecRate): RateGraph {
        val kb = rate.kb
        val mb = rate.mb
        val h = Array(mb) { IntArray(NB) { -1 } }

        // 1. Fixed dual-diagonal parity submatrix Hp in columns kb .. NB-1.
        val halfRow = mb / 2
        h[0][kb] = 1
        h[halfRow][kb] = 0
        h[mb - 1][kb] = 1
        for (c in 1 until mb) {
            h[c - 1][kb + c] = 0
            h[c][kb + c] = 0
        }

        // 2. Deterministic girth >= 6 data submatrix Hd in columns 0 .. kb-1.
        val rng = Random(0x4C445043_0000L + rate.id)
        val rowDeg = IntArray(mb) { r ->
            var cnt = 0
            for (c in kb until NB) if (h[r][c] >= 0) cnt++
            cnt
        }

        for (c in 0 until kb) {
            val colWeight = if (rate == FecRate.RATE_1_2 && (c and 1) == 0) 4.coerceAtMost(mb) else 3.coerceAtMost(mb)
            // Select `colWeight` distinct rows prioritizing lowest current row degree (tie-break shuffled).
            val tieNoise = IntArray(mb) { rng.nextInt(1000) }
            val orderedRows = (0 until mb).sortedWith(compareBy({ rowDeg[it] }, { tieNoise[it] }))
            val chosenRows = orderedRows.take(colWeight)

            for (r in chosenRows) {
                val startShift = rng.nextInt(Z)
                var chosenShift = startShift
                for (delta in 0 until Z) {
                    val s = (startShift + delta) and 127
                    h[r][c] = s
                    if (!createsFourCycleAt(h, mb, r, c)) {
                        chosenShift = s
                        break
                    }
                }
                h[r][c] = chosenShift
                rowDeg[r]++
            }
        }

        // 3. Build CSR adjacency over all M = mb * Z parity checks.
        val mBits = mb * Z
        val checkRowPtr = IntArray(mBits + 1)
        val totalMacroEdges = rowDeg.sum()
        val edgeVar = IntArray(totalMacroEdges * Z)

        var edgePos = 0
        for (mr in 0 until mb) {
            val activeCols = ArrayList<Int>()
            for (c in 0 until NB) {
                if (h[mr][c] >= 0) activeCols.add(c)
            }
            for (z in 0 until Z) {
                val rowIdx = mr * Z + z
                checkRowPtr[rowIdx] = edgePos
                for (c in activeCols) {
                    val shift = h[mr][c]
                    edgeVar[edgePos++] = c * Z + ((z + shift) and 127)
                }
            }
        }
        checkRowPtr[mBits] = edgePos

        return RateGraph(rate, h, checkRowPtr, edgeVar)
    }

    private fun createsFourCycleAt(h: Array<IntArray>, mb: Int, row: Int, col: Int): Boolean {
        val s11 = h[row][col]
        if (s11 < 0) return false
        for (r2 in 0 until mb) {
            if (r2 == row) continue
            val s21 = h[r2][col]
            if (s21 < 0) continue
            for (c2 in 0 until NB) {
                if (c2 == col) continue
                val s12 = h[row][c2]
                val s22 = h[r2][c2]
                if (s12 >= 0 && s22 >= 0) {
                    if (((s11 - s12 + s22 - s21) and 127) == 0) {
                        return true
                    }
                }
            }
        }
        return false
    }
}
