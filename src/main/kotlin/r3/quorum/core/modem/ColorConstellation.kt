package r3.quorum.core.modem

import r3.quorum.core.image.RgbImage
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

class ColorConstellation(
    val name: String,
    val points: Array<FloatArray>,
    val bitsPerSymbol: Double,
    val chromaOnly: Boolean = false,
    val perceptualSrgb: Boolean = false,
    val srgbPoints: Array<FloatArray> = Array(points.size) { i ->
        floatArrayOf(
            RgbImage.linearToSrgb(points[i][0]),
            RgbImage.linearToSrgb(points[i][1]),
            RgbImage.linearToSrgb(points[i][2])
        )
    },
    val packingPoints: Array<FloatArray> = points
) {
    val size: Int get() = points.size

    private val isPowerOfTwo: Boolean = size > 0 && (size and (size - 1)) == 0
    private val phasorX: DoubleArray
    private val phasorY: DoubleArray

    init {
        val k = sqrt(3.0) / 2.0
        phasorX = DoubleArray(size)
        phasorY = DoubleArray(size)
        for (i in 0 until size) {
            val r = points[i][0].toDouble()
            val g = points[i][1].toDouble()
            val b = points[i][2].toDouble()
            val zx = r - 0.5 * (g + b)
            val zy = k * (g - b)
            val mag = hypot(zx, zy).coerceAtLeast(1e-9)
            phasorX[i] = zx / mag
            phasorY[i] = zy / mag
        }
    }

    fun hasIntermediateLevels(): Boolean {
        for (p in srgbPoints) {
            for (ch in 0 until 3) {
                if (p[ch] in 0.05f..0.95f) return true
            }
        }
        return false
    }

    fun minPairwiseDistance(): Double {
        val refPts = if (perceptualSrgb && !chromaOnly) packingPoints else points
        var minD = Double.POSITIVE_INFINITY
        for (i in 0 until size) {
            for (j in (i + 1) until size) {
                val d = if (chromaOnly) {
                    val dot = (phasorX[i] * phasorX[j] + phasorY[i] * phasorY[j]).coerceIn(-1.0, 1.0)
                    kotlin.math.acos(dot)
                } else {
                    val dr = (refPts[i][0] - refPts[j][0]).toDouble()
                    val dg = (refPts[i][1] - refPts[j][1]).toDouble()
                    val db = (refPts[i][2] - refPts[j][2]).toDouble()
                    sqrt(dr * dr + dg * dg + db * db)
                }
                if (d < minD) minD = d
            }
        }
        return minD
    }

    fun encodeSymbol(symbolIdx: Int, outRgb: FloatArray, offset: Int) {
        val p = points[symbolIdx]
        outRgb[offset] = p[0]
        outRgb[offset + 1] = p[1]
        outRgb[offset + 2] = p[2]
    }

    fun decodeNearest(r: Float, g: Float, b: Float): Int {
        if (chromaOnly) {
            val zx = r.toDouble() - 0.5 * (g.toDouble() + b.toDouble())
            val zy = SQRT3_OVER_2 * (g.toDouble() - b.toDouble())
            var bestIdx = 0
            var bestDot = Double.NEGATIVE_INFINITY
            for (i in 0 until size) {
                val dot = zx * phasorX[i] + zy * phasorY[i]
                if (dot > bestDot) {
                    bestDot = dot
                    bestIdx = i
                }
            }
            return bestIdx
        }

        if (perceptualSrgb) {
            return decodeNearestInTable(
                RgbImage.linearToSrgbExtended(r),
                RgbImage.linearToSrgbExtended(g),
                RgbImage.linearToSrgbExtended(b),
                srgbPoints
            )
        }
        return decodeNearestInTable(r, g, b, points)
    }

    fun decodeNearestSrgb(sr: Float, sg: Float, sb: Float): Int {
        val table = if (perceptualSrgb) srgbPoints else srgbPoints
        return decodeNearestInTable(sr, sg, sb, table)
    }

    private fun decodeNearestInTable(r: Float, g: Float, b: Float, table: Array<FloatArray>): Int {
        var bestIdx = 0
        var bestDistSq = Double.POSITIVE_INFINITY
        val dr0 = r.toDouble()
        val dg0 = g.toDouble()
        val db0 = b.toDouble()
        for (i in 0 until size) {
            val p = table[i]
            val dr = dr0 - p[0]
            val dg = dg0 - p[1]
            val db = db0 - p[2]
            val dSq = dr * dr + dg * dg + db * db
            if (dSq < bestDistSq) {
                bestDistSq = dSq
                bestIdx = i
            }
        }
        return bestIdx
    }

    fun bitErrors(expectedSym: Int, actualSym: Int): Int {
        return if (isPowerOfTwo) {
            Integer.bitCount(expectedSym xor actualSym)
        } else {
            if (expectedSym == actualSym) 0 else 1
        }
    }

    companion object {
        private val SQRT3_OVER_2 = sqrt(3.0) / 2.0

        private fun buildColor16Seed(): List<DoubleArray> {
            val init = ArrayList<DoubleArray>(16)
            for (i in 0 until 8) {
                init.add(
                    doubleArrayOf(
                        if ((i and 1) != 0) 1.0 else 0.0,
                        if ((i and 2) != 0) 1.0 else 0.0,
                        if ((i and 4) != 0) 1.0 else 0.0
                    )
                )
            }
            init.add(doubleArrayOf(0.5, 0.5, 0.0))
            init.add(doubleArrayOf(0.5, 0.5, 1.0))
            init.add(doubleArrayOf(0.5, 0.0, 0.5))
            init.add(doubleArrayOf(0.5, 1.0, 0.5))
            init.add(doubleArrayOf(0.0, 0.5, 0.5))
            init.add(doubleArrayOf(1.0, 0.5, 0.5))
            init.add(doubleArrayOf(0.33, 0.33, 0.33))
            init.add(doubleArrayOf(0.67, 0.67, 0.67))
            return init
        }

        private fun buildColor32Seed(): List<DoubleArray> {
            val init = ArrayList<DoubleArray>(32)
            val levels = doubleArrayOf(0.0, 0.5, 1.0)
            for (r in levels) {
                for (g in levels) {
                    for (b in levels) {
                        init.add(doubleArrayOf(r, g, b))
                    }
                }
            }
            init.add(doubleArrayOf(0.25, 0.25, 0.25))
            init.add(doubleArrayOf(0.75, 0.75, 0.25))
            init.add(doubleArrayOf(0.75, 0.25, 0.75))
            init.add(doubleArrayOf(0.25, 0.75, 0.75))
            init.add(doubleArrayOf(0.25, 0.75, 0.25))
            return init
        }

        private fun buildPerceptualPackedConstellation(
            name: String,
            seed: List<DoubleArray>,
            bitsPerSymbol: Double,
            linearGamma: Double = 1.60
        ): ColorConstellation {
            val packedW = repelPointsInUnitCube(seed, iterations = 350)
            val orderedW = optimizeGrayLabeling(packedW)
            val linearPts = Array(orderedW.size) { i ->
                floatArrayOf(
                    orderedW[i][0].toDouble().coerceIn(0.0, 1.0).pow(linearGamma).toFloat(),
                    orderedW[i][1].toDouble().coerceIn(0.0, 1.0).pow(linearGamma).toFloat(),
                    orderedW[i][2].toDouble().coerceIn(0.0, 1.0).pow(linearGamma).toFloat()
                )
            }
            val srgbPts = Array(orderedW.size) { i ->
                floatArrayOf(
                    RgbImage.linearToSrgb(linearPts[i][0]),
                    RgbImage.linearToSrgb(linearPts[i][1]),
                    RgbImage.linearToSrgb(linearPts[i][2])
                )
            }
            return ColorConstellation(
                name = name,
                points = linearPts,
                bitsPerSymbol = bitsPerSymbol,
                chromaOnly = false,
                perceptualSrgb = true,
                srgbPoints = srgbPts,
                packingPoints = orderedW
            )
        }

        val CHROMA_6: ColorConstellation by lazy {
            ColorConstellation(
                name = "CHROMA_6",
                points = arrayOf(
                    floatArrayOf(1f, 0f, 0f),
                    floatArrayOf(1f, 1f, 0f),
                    floatArrayOf(0f, 1f, 0f),
                    floatArrayOf(0f, 1f, 1f),
                    floatArrayOf(0f, 0f, 1f),
                    floatArrayOf(1f, 0f, 1f)
                ),
                bitsPerSymbol = ln(6.0) / ln(2.0),
                chromaOnly = true
            )
        }

        val CHROMA_8: ColorConstellation by lazy {
            // 8 hues at exact 45 deg steps around the complex chromatic circle, Gray-ordered.
            val pts = Array(8) { FloatArray(3) }
            for (k in 0 until 8) {
                val theta = k * (2.0 * PI / 8.0)
                val zx = cos(theta)
                val zy = sin(theta)
                var r = (2.0 / 3.0) * zx
                var g = -(1.0 / 3.0) * zx + (1.0 / sqrt(3.0)) * zy
                var b = -(1.0 / 3.0) * zx - (1.0 / sqrt(3.0)) * zy
                val minC = min(r, min(g, b))
                r -= minC; g -= minC; b -= minC
                val maxC = max(r, max(g, b)).coerceAtLeast(1e-9)
                val grayIdx = k xor (k ushr 1)
                pts[grayIdx] = floatArrayOf((r / maxC).toFloat(), (g / maxC).toFloat(), (b / maxC).toFloat())
            }
            ColorConstellation("CHROMA_8", pts, bitsPerSymbol = 3.0, chromaOnly = true)
        }

        val RGB_8: ColorConstellation by lazy {
            val pts = Array(8) { sym ->
                floatArrayOf(
                    if ((sym and 1) != 0) 1f else 0f,
                    if ((sym and 2) != 0) 1f else 0f,
                    if ((sym and 4) != 0) 1f else 0f
                )
            }
            ColorConstellation("RGB_8", pts, bitsPerSymbol = 3.0, chromaOnly = false)
        }

        /** Legacy BootstrapHeader v1 linear-packed 16-color constellation. */
        val COLOR_16_LINEAR: ColorConstellation by lazy {
            val packed = repelPointsInUnitCube(buildColor16Seed(), iterations = 350)
            val ordered = optimizeGrayLabeling(packed)
            ColorConstellation("COLOR_16_LINEAR", ordered, bitsPerSymbol = 4.0, chromaOnly = false, perceptualSrgb = false)
        }

        /** Legacy BootstrapHeader v1 linear-packed 32-color constellation. */
        val COLOR_32_LINEAR: ColorConstellation by lazy {
            val packed = repelPointsInUnitCube(buildColor32Seed(), iterations = 350)
            val ordered = optimizeGrayLabeling(packed)
            ColorConstellation("COLOR_32_LINEAR", ordered, bitsPerSymbol = 5.0, chromaOnly = false, perceptualSrgb = false)
        }

        val COLOR_16: ColorConstellation by lazy {
            buildPerceptualPackedConstellation("COLOR_16", buildColor16Seed(), bitsPerSymbol = 4.0)
        }

        val COLOR_32: ColorConstellation by lazy {
            buildPerceptualPackedConstellation("COLOR_32", buildColor32Seed(), bitsPerSymbol = 5.0)
        }

        private fun repelPointsInUnitCube(init: List<DoubleArray>, iterations: Int): Array<FloatArray> {
            val n = init.size
            val pts = Array(n) { i -> init[i].copyOf() }
            val forces = Array(n) { DoubleArray(3) }
            val wSums = DoubleArray(n)
            var bestPts = Array(n) { i -> pts[i].copyOf() }
            var bestMinDist = -1.0

            for (iter in 0 until iterations) {
                var dMin = Double.POSITIVE_INFINITY
                for (i in 0 until n) {
                    forces[i][0] = 0.0; forces[i][1] = 0.0; forces[i][2] = 0.0
                    wSums[i] = 0.0
                    for (j in (i + 1) until n) {
                        val dx = pts[i][0] - pts[j][0]
                        val dy = pts[i][1] - pts[j][1]
                        val dz = pts[i][2] - pts[j][2]
                        val d = sqrt(dx * dx + dy * dy + dz * dz)
                        if (d < dMin) dMin = d
                    }
                }
                if (dMin > bestMinDist) {
                    bestMinDist = dMin
                    for (i in 0 until n) bestPts[i] = pts[i].copyOf()
                }

                val temp = 0.14 * Math.pow(0.10, iter.toDouble() / iterations)
                for (i in 0 until n) {
                    for (j in (i + 1) until n) {
                        val dx = pts[i][0] - pts[j][0]
                        val dy = pts[i][1] - pts[j][1]
                        val dz = pts[i][2] - pts[j][2]
                        val d = sqrt(dx * dx + dy * dy + dz * dz).coerceAtLeast(1e-6)
                        val w = kotlin.math.exp(-(d - dMin) / temp)
                        val fx = w * dx / d
                        val fy = w * dy / d
                        val fz = w * dz / d
                        forces[i][0] += fx; forces[i][1] += fy; forces[i][2] += fz
                        forces[j][0] -= fx; forces[j][1] -= fy; forces[j][2] -= fz
                        wSums[i] += w
                        wSums[j] += w
                    }
                }
                val step = 0.16 * (1.0 - 0.90 * iter / iterations.toDouble())
                for (i in 0 until n) {
                    val denom = wSums[i].coerceAtLeast(1e-9)
                    pts[i][0] = (pts[i][0] + step * forces[i][0] / denom).coerceIn(0.0, 1.0)
                    pts[i][1] = (pts[i][1] + step * forces[i][1] / denom).coerceIn(0.0, 1.0)
                    pts[i][2] = (pts[i][2] + step * forces[i][2] / denom).coerceIn(0.0, 1.0)
                }
            }
            return Array(n) { i ->
                floatArrayOf(bestPts[i][0].toFloat(), bestPts[i][1].toFloat(), bestPts[i][2].toFloat())
            }
        }

        private fun optimizeGrayLabeling(pts: Array<FloatArray>): Array<FloatArray> {
            val n = pts.size
            val distSq = Array(n) { i ->
                DoubleArray(n) { j ->
                    val dr = (pts[i][0] - pts[j][0]).toDouble()
                    val dg = (pts[i][1] - pts[j][1]).toDouble()
                    val db = (pts[i][2] - pts[j][2]).toDouble()
                    (dr * dr + dg * dg + db * db).coerceAtLeast(1e-6)
                }
            }
            val perm = IntArray(n) { it }
            fun cost(): Double {
                var sum = 0.0
                for (i in 0 until n) {
                    for (j in (i + 1) until n) {
                        val w = 1.0 / (distSq[perm[i]][perm[j]] * distSq[perm[i]][perm[j]])
                        sum += w * Integer.bitCount(i xor j)
                    }
                }
                return sum
            }

            var curCost = cost()
            var improved = true
            var passes = 0
            while (improved && passes < 12) {
                improved = false
                passes++
                for (i in 0 until n) {
                    for (j in (i + 1) until n) {
                        val tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp
                        val nextCost = cost()
                        if (nextCost < curCost - 1e-9) {
                            curCost = nextCost
                            improved = true
                        } else {
                            perm[j] = perm[i]; perm[i] = tmp
                        }
                    }
                }
            }
            return Array(n) { i -> pts[perm[i]] }
        }
    }
}
