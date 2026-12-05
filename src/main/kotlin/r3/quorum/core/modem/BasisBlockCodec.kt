package r3.quorum.core.modem

import r3.quorum.core.grid.GridSpec
import r3.quorum.core.grid.MicroAnchorPattern
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlin.random.Random

interface BlockModem {
    val name: String
    val cellsPerBlock: Int
    val netBitsPerBlock: Int
    val netBitsPerCell: Double get() = netBitsPerBlock.toDouble() / cellsPerBlock.toDouble()

    fun encodeBlock(bits: BooleanArray, bitOffset: Int, outRgb: FloatArray, cellOffset: Int)
    fun decodeBlock(inRgb: FloatArray, cellOffset: Int, outBits: BooleanArray, bitOffset: Int)
}

/**
 * Uncoded RGB-8 cube corners: 3 bits per cell (1 bit per R, G, B channel).
 */
object UncodedRgb8Modem : BlockModem {
    override val name: String = "UncodedRgb8"
    override val cellsPerBlock: Int = 1
    override val netBitsPerBlock: Int = 3

    override fun encodeBlock(bits: BooleanArray, bitOffset: Int, outRgb: FloatArray, cellOffset: Int) {
        val base = cellOffset * 3
        outRgb[base] = if (bits[bitOffset]) 1f else 0f
        outRgb[base + 1] = if (bits[bitOffset + 1]) 1f else 0f
        outRgb[base + 2] = if (bits[bitOffset + 2]) 1f else 0f
    }

    override fun decodeBlock(inRgb: FloatArray, cellOffset: Int, outBits: BooleanArray, bitOffset: Int) {
        val base = cellOffset * 3
        outBits[bitOffset] = inRgb[base] >= 0.5f
        outBits[bitOffset + 1] = inRgb[base + 1] >= 0.5f
        outBits[bitOffset + 2] = inRgb[base + 2] >= 0.5f
    }
}

/**
 * D4 single-parity-check lattice over 4 cells per channel (3 data + 1 parity bit per channel -> 9 bits / 4 cells = 2.25 bpc).
 * Decodes continuously via exact ML Wagner soft-flipping.
 */
object D4LatticeRgbModem : BlockModem {
    override val name: String = "D4LatticeRgb"
    override val cellsPerBlock: Int = 4
    override val netBitsPerBlock: Int = 9

    override fun encodeBlock(bits: BooleanArray, bitOffset: Int, outRgb: FloatArray, cellOffset: Int) {
        for (ch in 0 until 3) {
            val b0 = bits[bitOffset + ch * 3]
            val b1 = bits[bitOffset + ch * 3 + 1]
            val b2 = bits[bitOffset + ch * 3 + 2]
            val b3 = b0 xor b1 xor b2
            outRgb[(cellOffset + 0) * 3 + ch] = if (b0) 1f else 0f
            outRgb[(cellOffset + 1) * 3 + ch] = if (b1) 1f else 0f
            outRgb[(cellOffset + 2) * 3 + ch] = if (b2) 1f else 0f
            outRgb[(cellOffset + 3) * 3 + ch] = if (b3) 1f else 0f
        }
    }

    override fun decodeBlock(inRgb: FloatArray, cellOffset: Int, outBits: BooleanArray, bitOffset: Int) {
        val b = BooleanArray(4)
        for (ch in 0 until 3) {
            var parity = false
            var minAbs = Float.POSITIVE_INFINITY
            var minIdx = 0
            for (i in 0 until 4) {
                val y = 2f * inRgb[(cellOffset + i) * 3 + ch] - 1f
                val bit = y >= 0f
                b[i] = bit
                parity = parity xor bit
                val ay = abs(y)
                if (ay < minAbs) {
                    minAbs = ay
                    minIdx = i
                }
            }
            if (parity) {
                b[minIdx] = !b[minIdx]
            }
            outBits[bitOffset + ch * 3] = b[0]
            outBits[bitOffset + ch * 3 + 1] = b[1]
            outBits[bitOffset + ch * 3 + 2] = b[2]
        }
    }
}

/**
 * 3-level D4 lattice over 4 cells per channel: 32 even-sum codewords from {0, 0.5, 1}^4
 * (5 bits/channel -> 15 bits / 4 cells = 3.75 bpc, d_min = sqrt(2)/2).
 */
object D4Lattice3LevelModem : BlockModem {
    override val name: String = "D4Lattice3Level"
    override val cellsPerBlock: Int = 4
    override val netBitsPerBlock: Int = 15

    private val codewords: Array<FloatArray> by lazy {
        val levels = floatArrayOf(0f, 0.5f, 1f)
        val candidates = ArrayList<Pair<FloatArray, Float>>(41)
        for (i0 in 0 until 3) {
            for (i1 in 0 until 3) {
                for (i2 in 0 until 3) {
                    for (i3 in 0 until 3) {
                        if (((i0 + i1 + i2 + i3) and 1) == 0) {
                            val pt = floatArrayOf(levels[i0], levels[i1], levels[i2], levels[i3])
                            var energy = 0f
                            for (v in pt) {
                                val d = v - 0.5f
                                energy += d * d
                            }
                            candidates.add(pt to energy)
                        }
                    }
                }
            }
        }
        // Prioritize outer/corner energy points for maximum separation & print robustness.
        val selected = candidates.sortedByDescending { it.second }.take(32).map { it.first }.toTypedArray()
        optimizeGray4D(selected)
    }

    override fun encodeBlock(bits: BooleanArray, bitOffset: Int, outRgb: FloatArray, cellOffset: Int) {
        for (ch in 0 until 3) {
            var sym = 0
            for (k in 0 until 5) {
                if (bits[bitOffset + ch * 5 + k]) sym = sym or (1 shl k)
            }
            val cw = codewords[sym]
            for (i in 0 until 4) {
                outRgb[(cellOffset + i) * 3 + ch] = cw[i]
            }
        }
    }

    override fun decodeBlock(inRgb: FloatArray, cellOffset: Int, outBits: BooleanArray, bitOffset: Int) {
        val cwList = codewords
        for (ch in 0 until 3) {
            val x0 = inRgb[(cellOffset + 0) * 3 + ch]
            val x1 = inRgb[(cellOffset + 1) * 3 + ch]
            val x2 = inRgb[(cellOffset + 2) * 3 + ch]
            val x3 = inRgb[(cellOffset + 3) * 3 + ch]

            var bestSym = 0
            var bestDist = Float.POSITIVE_INFINITY
            for (s in 0 until 32) {
                val cw = cwList[s]
                val d0 = x0 - cw[0]
                val d1 = x1 - cw[1]
                val d2 = x2 - cw[2]
                val d3 = x3 - cw[3]
                val dSq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                if (dSq < bestDist) {
                    bestDist = dSq
                    bestSym = s
                }
            }
            for (k in 0 until 5) {
                outBits[bitOffset + ch * 5 + k] = (bestSym and (1 shl k)) != 0
            }
        }
    }

    private fun optimizeGray4D(pts: Array<FloatArray>): Array<FloatArray> {
        val n = pts.size
        val dSq = Array(n) { i ->
            DoubleArray(n) { j ->
                var s = 0.0
                for (k in 0 until 4) {
                    val d = (pts[i][k] - pts[j][k]).toDouble()
                    s += d * d
                }
                s.coerceAtLeast(1e-6)
            }
        }
        val perm = IntArray(n) { it }
        fun cost(): Double {
            var sum = 0.0
            for (i in 0 until n) {
                for (j in (i + 1) until n) {
                    val w = 1.0 / (dSq[perm[i]][perm[j]] * dSq[perm[i]][perm[j]])
                    sum += w * Integer.bitCount(i xor j)
                }
            }
            return sum
        }
        var cur = cost()
        var improved = true
        var passes = 0
        while (improved && passes < 8) {
            improved = false
            passes++
            for (i in 0 until n) {
                for (j in (i + 1) until n) {
                    val t = perm[i]; perm[i] = perm[j]; perm[j] = t
                    val next = cost()
                    if (next < cur - 1e-9) {
                        cur = next
                        improved = true
                    } else {
                        perm[j] = perm[i]; perm[i] = t
                    }
                }
            }
        }
        return Array(n) { i -> pts[perm[i]] }
    }
}

/**
 * Bi-orthogonal Walsh-Hadamard RM(1,3) basis correlation modem: 8 cells per block,
 * 4 bits/channel -> 12 bits / 8 cells = 1.50 bpc (+6 dB continuous correlation gain).
 */
object HadamardRm13RgbModem : BlockModem {
    override val name: String = "HadamardRm13Rgb"
    override val cellsPerBlock: Int = 8
    override val netBitsPerBlock: Int = 12

    override fun encodeBlock(bits: BooleanArray, bitOffset: Int, outRgb: FloatArray, cellOffset: Int) {
        for (ch in 0 until 3) {
            val baseBit = bitOffset + ch * 4
            val signNeg = bits[baseBit]
            var k = 0
            if (bits[baseBit + 1]) k = k or 1
            if (bits[baseBit + 2]) k = k or 2
            if (bits[baseBit + 3]) k = k or 4

            for (i in 0 until 8) {
                val hBit = (Integer.bitCount(k and i) and 1) == 0 // +1 when even popcount
                val positive = if (signNeg) !hBit else hBit
                outRgb[(cellOffset + i) * 3 + ch] = if (positive) 1f else 0f
            }
        }
    }

    override fun decodeBlock(inRgb: FloatArray, cellOffset: Int, outBits: BooleanArray, bitOffset: Int) {
        val h = DoubleArray(8)
        for (ch in 0 until 3) {
            for (i in 0 until 8) {
                h[i] = 2.0 * inRgb[(cellOffset + i) * 3 + ch] - 1.0
            }
            fwht8(h)
            var bestK = 0
            var bestAbs = -1.0
            for (k in 0 until 8) {
                val a = abs(h[k])
                if (a > bestAbs) {
                    bestAbs = a
                    bestK = k
                }
            }
            val signNeg = h[bestK] < 0.0
            val baseBit = bitOffset + ch * 4
            outBits[baseBit] = signNeg
            outBits[baseBit + 1] = (bestK and 1) != 0
            outBits[baseBit + 2] = (bestK and 2) != 0
            outBits[baseBit + 3] = (bestK and 4) != 0
        }
    }
}

/**
 * Pure complex chromatic-phase Walsh-Hadamard modem: 8 cells, 5 net bits (0.625 bpc).
 * Completely ignores luminance and neutral additive glare via zero-sum RGB->complex projection.
 */
object ComplexHadamardChromaModem : BlockModem {
    override val name: String = "ComplexHadamardChroma"
    override val cellsPerBlock: Int = 8
    override val netBitsPerBlock: Int = 5

    private val SQRT3_OVER_2 = sqrt(3.0) / 2.0

    // Orthogonal QPSK colors at 0, 90, 180, 270 deg in complex chromatic space.
    private val qpskColors = arrayOf(
        floatArrayOf(1.0f, 0.0f, 0.0f),   // 0 deg
        floatArrayOf(0.5f, 1.0f, 0.0f),   // 90 deg
        floatArrayOf(0.0f, 1.0f, 1.0f),   // 180 deg
        floatArrayOf(0.5f, 0.0f, 1.0f)    // 270 deg
    )

    override fun encodeBlock(bits: BooleanArray, bitOffset: Int, outRgb: FloatArray, cellOffset: Int) {
        var k = 0
        if (bits[bitOffset]) k = k or 1
        if (bits[bitOffset + 1]) k = k or 2
        if (bits[bitOffset + 2]) k = k or 4

        val g0 = bits[bitOffset + 3]
        val g1 = bits[bitOffset + 4]
        val qIdx = when {
            !g0 && !g1 -> 0
            !g0 && g1 -> 1
            g0 && g1 -> 2
            else -> 3
        }

        for (i in 0 until 8) {
            val hPos = (Integer.bitCount(k and i) and 1) == 0
            val phaseIdx = if (hPos) qIdx else ((qIdx + 2) and 3)
            val c = qpskColors[phaseIdx]
            val base = (cellOffset + i) * 3
            outRgb[base] = c[0]
            outRgb[base + 1] = c[1]
            outRgb[base + 2] = c[2]
        }
    }

    override fun decodeBlock(inRgb: FloatArray, cellOffset: Int, outBits: BooleanArray, bitOffset: Int) {
        val hx = DoubleArray(8)
        val hy = DoubleArray(8)
        for (i in 0 until 8) {
            val base = (cellOffset + i) * 3
            val r = inRgb[base].toDouble()
            val g = inRgb[base + 1].toDouble()
            val b = inRgb[base + 2].toDouble()
            hx[i] = r - 0.5 * (g + b)
            hy[i] = SQRT3_OVER_2 * (g - b)
        }
        fwht8(hx)
        fwht8(hy)

        var bestK = 0
        var bestMag = -1.0
        for (k in 0 until 8) {
            val m = hypot(hx[k], hy[k])
            if (m > bestMag) {
                bestMag = m
                bestK = k
            }
        }

        val angle = atan2(hy[bestK], hx[bestK])
        val qIdx = ((angle / (PI / 2.0)).roundToInt() % 4 + 4) and 3

        outBits[bitOffset] = (bestK and 1) != 0
        outBits[bitOffset + 1] = (bestK and 2) != 0
        outBits[bitOffset + 2] = (bestK and 4) != 0
        outBits[bitOffset + 3] = (qIdx == 2 || qIdx == 3)
        outBits[bitOffset + 4] = (qIdx == 1 || qIdx == 2)
    }
}

private fun fwht8(a: DoubleArray) {
    var len = 1
    while (len < 8) {
        var i = 0
        while (i < 8) {
            for (j in 0 until len) {
                val u = a[i + j]
                val v = a[i + j + len]
                a[i + j] = u + v
                a[i + j + len] = u - v
            }
            i += len shl 1
        }
        len = len shl 1
    }
}

object DataGridPacker {

    private val CUBE_COLORS = arrayOf(
        floatArrayOf(0f, 0f, 0f),
        floatArrayOf(1f, 0f, 0f),
        floatArrayOf(0f, 1f, 0f),
        floatArrayOf(0f, 0f, 1f),
        floatArrayOf(1f, 1f, 0f),
        floatArrayOf(1f, 0f, 1f),
        floatArrayOf(0f, 1f, 1f),
        floatArrayOf(1f, 1f, 1f)
    )

    fun dataCellIndices(spec: GridSpec): IntArray {
        val list = ArrayList<Int>(spec.totalCells)
        for (row in 0 until spec.rows) {
            for (col in 0 until spec.cols) {
                if (!spec.isAnchorFootprint(col, row)) {
                    list.add(row * spec.cols + col)
                }
            }
        }
        return list.toIntArray()
    }

    fun packConstellation(
        spec: GridSpec,
        constellation: ColorConstellation,
        symbols: IntArray
    ): FloatArray {
        val indices = dataCellIndices(spec)
        val out = FloatArray(spec.totalCells * 3)
        val rng = Random(0xBEEFL)

        for (i in indices.indices) {
            val cellIdx = indices[i]
            val base = cellIdx * 3
            if (i < symbols.size) {
                constellation.encodeSymbol(symbols[i], out, base)
            } else {
                val c = CUBE_COLORS[rng.nextInt(CUBE_COLORS.size)]
                out[base] = c[0]; out[base + 1] = c[1]; out[base + 2] = c[2]
            }
        }
        stampAnchors(spec, out)
        return out
    }

    fun packBlockModem(
        spec: GridSpec,
        modem: BlockModem,
        bits: BooleanArray
    ): FloatArray {
        val indices = dataCellIndices(spec)
        val numBlocks = indices.size / modem.cellsPerBlock
        val out = FloatArray(spec.totalCells * 3)
        val blockRgb = FloatArray(modem.cellsPerBlock * 3)
        val blockBits = BooleanArray(modem.netBitsPerBlock)

        for (b in 0 until numBlocks) {
            val bitBase = b * modem.netBitsPerBlock
            for (k in 0 until modem.netBitsPerBlock) {
                blockBits[k] = if (bitBase + k < bits.size) bits[bitBase + k] else false
            }
            modem.encodeBlock(blockBits, 0, blockRgb, 0)
            val cellBase = b * modem.cellsPerBlock
            for (i in 0 until modem.cellsPerBlock) {
                val dst = indices[cellBase + i] * 3
                val src = i * 3
                out[dst] = blockRgb[src]
                out[dst + 1] = blockRgb[src + 1]
                out[dst + 2] = blockRgb[src + 2]
            }
        }

        val rng = Random(0xBEEFL)
        for (i in (numBlocks * modem.cellsPerBlock) until indices.size) {
            val dst = indices[i] * 3
            val c = CUBE_COLORS[rng.nextInt(CUBE_COLORS.size)]
            out[dst] = c[0]; out[dst + 1] = c[1]; out[dst + 2] = c[2]
        }

        stampAnchors(spec, out)
        return out
    }

    fun unpackBlockModem(
        spec: GridSpec,
        modem: BlockModem,
        cellRgb: FloatArray,
        numBlocks: Int
    ): BooleanArray {
        val indices = dataCellIndices(spec)
        val outBits = BooleanArray(numBlocks * modem.netBitsPerBlock)
        val blockRgb = FloatArray(modem.cellsPerBlock * 3)

        for (b in 0 until numBlocks) {
            val cellBase = b * modem.cellsPerBlock
            for (i in 0 until modem.cellsPerBlock) {
                val src = indices[cellBase + i] * 3
                val dst = i * 3
                blockRgb[dst] = cellRgb[src]
                blockRgb[dst + 1] = cellRgb[src + 1]
                blockRgb[dst + 2] = cellRgb[src + 2]
            }
            modem.decodeBlock(blockRgb, 0, outBits, b * modem.netBitsPerBlock)
        }
        return outBits
    }

    private fun stampAnchors(spec: GridSpec, out: FloatArray) {
        for (aj in 0 until spec.anchorRows) {
            for (ai in 0 until spec.anchorCols) {
                val (ac, ar) = spec.anchorGridCell(ai, aj)
                val pol = spec.anchorPolarity(ai, aj)
                val cells = MicroAnchorPattern.cellsForAnchor(spec.type, pol)
                for (o in cells) {
                    val c = ac + o.dCol
                    val r = ar + o.dRow
                    if (c in 0 until spec.cols && r in 0 until spec.rows) {
                        val base = (r * spec.cols + c) * 3
                        out[base] = o.r
                        out[base + 1] = o.g
                        out[base + 2] = o.b
                    }
                }
            }
        }
    }
}
