package r3.quorum.core.grid

import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlin.random.Random

enum class LatticeType { SQUARE, HEX }

data class Point2D(val x: Double, val y: Double)

data class Rect2D(val minX: Double, val minY: Double, val maxX: Double, val maxY: Double) {
    val width: Double get() = maxX - minX
    val height: Double get() = maxY - minY
    val centerX: Double get() = 0.5 * (minX + maxX)
    val centerY: Double get() = 0.5 * (minY + maxY)
}

data class GridSpec(
    val type: LatticeType,
    val cols: Int,
    val rows: Int,
    val tileStepCols: Int = 16,
    val tileStepRows: Int = 16,
    val anchorMarginCols: Int = 4,
    val anchorMarginRows: Int = 4,
    val quietZoneCells: Double = 4.0,
    val polaritySeed: Long = 0x51A7C0DE_12345678L
) {
    init {
        require(cols > 0 && rows > 0) { "Grid dimensions must be positive" }
        require(tileStepCols >= 4 && tileStepRows >= 4) { "Tile steps must be >= 4" }
        require(anchorMarginCols >= 1 && anchorMarginRows >= 1) { "Anchor margins must be >= 1" }
        if (type == LatticeType.HEX) {
            require((tileStepRows and 1) == 0) { "HEX tileStepRows must be even so anchors sit on even rows" }
            require((anchorMarginRows and 1) == 0) { "HEX anchorMarginRows must be even so anchors sit on even rows" }
        }
        require(cols - 1 - 2 * anchorMarginCols >= tileStepCols) {
            "Grid cols ($cols) too small for margins ($anchorMarginCols) and step ($tileStepCols)"
        }
        require(rows - 1 - 2 * anchorMarginRows >= tileStepRows) {
            "Grid rows ($rows) too small for margins ($anchorMarginRows) and step ($tileStepRows)"
        }
    }

    val rowScale: Double
        get() = if (type == LatticeType.HEX) HEX_ROW_SCALE else 1.0

    val anchorCols: Int = (cols - 1 - 2 * anchorMarginCols) / tileStepCols + 1
    val anchorRows: Int = (rows - 1 - 2 * anchorMarginRows) / tileStepRows + 1

    val totalCells: Int get() = cols * rows
    val totalAnchors: Int get() = anchorCols * anchorRows

    fun cellCenterCanonical(col: Int, row: Int): Point2D {
        return if (type == LatticeType.HEX) {
            val u = col.toDouble() + if ((row and 1) == 1) 0.5 else 0.0
            val v = row.toDouble() * HEX_ROW_SCALE
            Point2D(u, v)
        } else {
            Point2D(col.toDouble(), row.toDouble())
        }
    }

    fun anchorGridCell(ai: Int, aj: Int): Pair<Int, Int> {
        require(ai in 0 until anchorCols && aj in 0 until anchorRows) {
            "Anchor index ($ai, $aj) out of bounds ($anchorCols x $anchorRows)"
        }
        return (anchorMarginCols + ai * tileStepCols) to (anchorMarginRows + aj * tileStepRows)
    }

    fun anchorCanonical(ai: Int, aj: Int): Point2D {
        val (c, r) = anchorGridCell(ai, aj)
        return cellCenterCanonical(c, r)
    }

    fun canonicalBounds(): Rect2D {
        return if (type == LatticeType.HEX) {
            val maxU = (cols - 1).toDouble() + (if (rows > 1) 0.5 else 0.0) + 0.5
            val minV = -HEX_CIRCUMRADIUS
            val maxV = (rows - 1).toDouble() * HEX_ROW_SCALE + HEX_CIRCUMRADIUS
            Rect2D(-0.5, minV, maxU, maxV)
        } else {
            Rect2D(-0.5, -0.5, cols - 0.5, rows - 0.5)
        }
    }

    /**
     * Deterministic +1 (white center) / -1 (black center) polarity for anchor (ai, aj).
     * Uses SplitMix64 mixing so the polarity grid is strongly asymmetric under 90/180/270
     * rotations and translations.
     */
    fun anchorPolarity(ai: Int, aj: Int): Int = anchorPolarityFor(ai, aj, polaritySeed)

    private val anchorFootprintSet: HashSet<Long> by lazy {
        val set = HashSet<Long>(totalAnchors * 10)
        val offsets = MicroAnchorPattern.offsetsFor(type)
        for (aj in 0 until anchorRows) {
            for (ai in 0 until anchorCols) {
                val (ac, ar) = anchorGridCell(ai, aj)
                for (o in offsets) {
                    val c = ac + o.dCol
                    val r = ar + o.dRow
                    if (c in 0 until cols && r in 0 until rows) {
                        set.add(packCell(c, r))
                    }
                }
            }
        }
        set
    }

    fun isAnchorFootprint(col: Int, row: Int): Boolean {
        return anchorFootprintSet.contains(packCell(col, row))
    }

    companion object {
        const val DEFAULT_POLARITY_SEED: Long = 0x51A7C0DE_12345678L
        val HEX_ROW_SCALE: Double = sqrt(3.0) / 2.0
        val HEX_CIRCUMRADIUS: Double = 1.0 / sqrt(3.0)

        /**
         * Deterministic +1 (white center) / -1 (black center) polarity for anchor (ai, aj).
         * Uses SplitMix64 mixing so the polarity grid is strongly asymmetric under 90/180/270
         * rotations and translations.
         */
        fun anchorPolarityFor(ai: Int, aj: Int, polaritySeed: Long = DEFAULT_POLARITY_SEED): Int {
            var z = polaritySeed xor (ai.toLong() * 0x9E3779B97F4A7C15UL.toLong())
            z = splitMix64(z)
            z = z xor (aj.toLong() * 0xBF58476D1CE4E5B9UL.toLong())
            z = splitMix64(z)
            return if ((z ushr 63) == 0L) 1 else -1
        }

        private fun packCell(col: Int, row: Int): Long {
            return (col.toLong() shl 32) or (row.toLong() and 0xFFFFFFFFL)
        }

        private fun splitMix64(input: Long): Long {
            var z = input + 0x9E3779B97F4A7C15UL.toLong()
            z = (z xor (z ushr 30)) * 0xBF58476D1CE4E5B9UL.toLong()
            z = (z xor (z ushr 27)) * 0x94D049BB133111EBUL.toLong()
            return z xor (z ushr 31)
        }
    }
}

object MicroAnchorPattern {

    data class CellOffset(
        val dCol: Int,
        val dRow: Int,
        val r: Float,
        val g: Float,
        val b: Float
    )

    private val hexRing: List<CellOffset> = listOf(
        CellOffset(+1, 0, 1.0f, 0.0f, 0.0f),   // 0 deg -> R
        CellOffset(0, +1, 1.0f, 1.0f, 0.0f),   // +60 deg -> Y
        CellOffset(-1, +1, 0.0f, 1.0f, 0.0f),  // +120 deg -> G
        CellOffset(-1, 0, 0.0f, 1.0f, 1.0f),   // 180 deg -> C
        CellOffset(-1, -1, 0.0f, 0.0f, 1.0f),  // -120 deg -> B
        CellOffset(0, -1, 1.0f, 0.0f, 1.0f)    // -60 deg -> M
    )

    private val squareRing: List<CellOffset> = listOf(
        CellOffset(+1, 0, 1.0f, 0.0f, 0.0f),    // 0 deg
        CellOffset(+1, +1, 1.0f, 0.75f, 0.0f),  // 45 deg
        CellOffset(0, +1, 0.5f, 1.0f, 0.0f),    // 90 deg
        CellOffset(-1, +1, 0.0f, 1.0f, 0.25f),  // 135 deg
        CellOffset(-1, 0, 0.0f, 1.0f, 1.0f),    // 180 deg
        CellOffset(-1, -1, 0.0f, 0.25f, 1.0f),  // 225 deg
        CellOffset(0, -1, 0.5f, 0.0f, 1.0f),    // 270 deg
        CellOffset(+1, -1, 1.0f, 0.0f, 0.75f)   // 315 deg
    )

    fun ringOffsets(type: LatticeType): List<CellOffset> {
        return if (type == LatticeType.HEX) hexRing else squareRing
    }

    fun offsetsFor(type: LatticeType): List<CellOffset> = cellsForAnchor(type, 1)

    fun cellsForAnchor(type: LatticeType, polarity: Int): List<CellOffset> {
        val cVal = if (polarity >= 0) 1.0f else 0.0f
        val ring = ringOffsets(type)
        val out = ArrayList<CellOffset>(ring.size + 1)
        out.add(CellOffset(0, 0, cVal, cVal, cVal))
        out.addAll(ring)
        return out
    }
}

object GridRenderer {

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

    /**
     * Generates a dense linear-RGB cell buffer (cols * rows * 3) where every data cell
     * carries whitened 8-color symbols and every micro-anchor is stamped in place.
     */
    fun createTestPatternCells(spec: GridSpec, seed: Long = 42L): FloatArray {
        val rng = Random(seed)
        val out = FloatArray(spec.totalCells * 3)
        for (row in 0 until spec.rows) {
            for (col in 0 until spec.cols) {
                val c = CUBE_COLORS[rng.nextInt(CUBE_COLORS.size)]
                val base = (row * spec.cols + col) * 3
                out[base] = c[0]
                out[base + 1] = c[1]
                out[base + 2] = c[2]
            }
        }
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
        return out
    }

    /**
     * Exact nearest-cell Voronoi lookup in canonical coordinates (u, v).
     * Returns [quietZoneColor] outside the grid footprint.
     */
    fun sampleCanonical(
        spec: GridSpec,
        cellRgb: FloatArray,
        u: Double,
        v: Double,
        quietZoneColor: FloatArray,
        out: FloatArray
    ) {
        if (spec.type == LatticeType.SQUARE) {
            val col = u.roundToInt()
            val row = v.roundToInt()
            if (col in 0 until spec.cols && row in 0 until spec.rows) {
                val base = (row * spec.cols + col) * 3
                out[0] = cellRgb[base]
                out[1] = cellRgb[base + 1]
                out[2] = cellRgb[base + 2]
            } else {
                out[0] = quietZoneColor[0]
                out[1] = quietZoneColor[1]
                out[2] = quietZoneColor[2]
            }
            return
        }

        // Hex Voronoi lookup on the infinite lattice first, then bounds-check [0..cols) x [0..rows).
        val approxRow = (v / GridSpec.HEX_ROW_SCALE).roundToInt()
        var bestCol = 0
        var bestRow = 0
        var bestDistSq = Double.POSITIVE_INFINITY

        for (r in (approxRow - 1)..(approxRow + 1)) {
            val shift = if ((r and 1) == 1) 0.5 else 0.0
            val cy = r.toDouble() * GridSpec.HEX_ROW_SCALE
            val dy = v - cy
            val dySq = dy * dy
            val approxCol = (u - shift).roundToInt()
            for (c in (approxCol - 1)..(approxCol + 1)) {
                val cx = c.toDouble() + shift
                val dx = u - cx
                val dSq = dx * dx + dySq
                if (dSq < bestDistSq) {
                    bestDistSq = dSq
                    bestCol = c
                    bestRow = r
                }
            }
        }

        if (bestCol in 0 until spec.cols && bestRow in 0 until spec.rows) {
            val base = (bestRow * spec.cols + bestCol) * 3
            out[0] = cellRgb[base]
            out[1] = cellRgb[base + 1]
            out[2] = cellRgb[base + 2]
        } else {
            out[0] = quietZoneColor[0]
            out[1] = quietZoneColor[1]
            out[2] = quietZoneColor[2]
        }
    }

    fun renderedDimensions(spec: GridSpec, renderPitchPx: Int): Pair<Int, Int> {
        val bounds = spec.canonicalBounds()
        val qz = spec.quietZoneCells
        val w = kotlin.math.ceil((bounds.width + 2.0 * qz) * renderPitchPx).toInt().coerceAtLeast(16)
        val h = kotlin.math.ceil((bounds.height + 2.0 * qz) * renderPitchPx).toInt().coerceAtLeast(16)
        return w to h
    }

    fun renderLinearImage(
        spec: GridSpec,
        cellRgb: FloatArray,
        renderPitchPx: Int,
        quietZoneWhite: Boolean = true
    ): r3.quorum.core.image.RgbImage {
        val bounds = spec.canonicalBounds()
        val qz = spec.quietZoneCells
        val uMin = bounds.minX - qz
        val vMin = bounds.minY - qz
        val (w, h) = renderedDimensions(spec, renderPitchPx)

        val r = FloatArray(w * h)
        val g = FloatArray(w * h)
        val b = FloatArray(w * h)
        val quiet = if (quietZoneWhite) floatArrayOf(1f, 1f, 1f) else floatArrayOf(0.02f, 0.02f, 0.02f)
        val buf = FloatArray(3)
        val invPitch = 1.0 / renderPitchPx.toDouble()

        for (py in 0 until h) {
            val v = vMin + (py + 0.5) * invPitch
            val rowOff = py * w
            for (px in 0 until w) {
                val u = uMin + (px + 0.5) * invPitch
                sampleCanonical(spec, cellRgb, u, v, quiet, buf)
                val idx = rowOff + px
                r[idx] = buf[0]
                g[idx] = buf[1]
                b[idx] = buf[2]
            }
        }
        return r3.quorum.core.image.RgbImage(w, h, r, g, b)
    }
}
