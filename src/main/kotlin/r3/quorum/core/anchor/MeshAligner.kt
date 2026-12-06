package r3.quorum.core.anchor

import r3.quorum.core.grid.GridSpec
import r3.quorum.core.grid.LatticeType
import r3.quorum.core.grid.Point2D
import r3.quorum.core.image.ChromaticField
import r3.quorum.core.image.RgbImage
import r3.quorum.core.util.Parallel
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

data class MeshNode(
    val ai: Int,
    val aj: Int,
    val x: Double,
    val y: Double,
    val detected: Boolean,
    val score: Double,
    val polarity: Int
)

class AlignedMesh(
    val spec: GridSpec,
    val nodes: Array<Array<MeshNode>>,
    val rotationQuarterTurns: Int,
    val detectedCount: Int,
    val totalCount: Int
) {
    private val anchorCols = spec.anchorCols
    private val anchorRows = spec.anchorRows
    private val invStepU = 1.0 / spec.tileStepCols.toDouble()
    private val invStepV = 1.0 / (spec.tileStepRows.toDouble() * spec.rowScale)
    private val originU = spec.anchorMarginCols.toDouble()
    private val originV = spec.anchorMarginRows.toDouble() * spec.rowScale

    // Padded flat lookup table of anchor node image coordinates covering (-2 .. anchorCols + 1, -2 .. anchorRows + 1)
    // so every interior/border cell's 4x4 Catmull-Rom stencil hits contiguous flat memory with zero allocations.
    private val padMargin = 2
    private val padCols = anchorCols + 2 * padMargin
    private val padRows = anchorRows + 2 * padMargin
    private val padX = DoubleArray(padCols * padRows)
    private val padY = DoubleArray(padCols * padRows)

    init {
        for (ai in -padMargin until anchorCols + padMargin) {
            val rowOff = (ai + padMargin) * padRows
            for (aj in -padMargin until anchorRows + padMargin) {
                val p = getNodeExtrapolated(ai, aj)
                val idx = rowOff + (aj + padMargin)
                padX[idx] = p.x
                padY[idx] = p.y
            }
        }
    }

    /**
     * Maps canonical grid coordinates (u, v) to image pixel coordinates (x, y) using
     * Catmull-Rom bicubic interpolation over the 4x4 surrounding anchor nodes (with linear
     * tangent continuation outside the anchor bounding box).
     */
    fun canonicalToImage(u: Double, v: Double): Point2D {
        val fi = (u - originU) * invStepU
        val fj = (v - originV) * invStepV

        val i1 = floor(fi).toInt()
        val j1 = floor(fj).toInt()
        val tx = fi - i1
        val ty = fj - j1

        val tx2 = tx * tx
        val tx3 = tx2 * tx
        val wx0 = -0.5 * tx + tx2 - 0.5 * tx3
        val wx1 = 1.0 - 2.5 * tx2 + 1.5 * tx3
        val wx2 = 0.5 * tx + 2.0 * tx2 - 1.5 * tx3
        val wx3 = -0.5 * tx2 + 0.5 * tx3

        val ty2 = ty * ty
        val ty3 = ty2 * ty
        val wy0 = -0.5 * ty + ty2 - 0.5 * ty3
        val wy1 = 1.0 - 2.5 * ty2 + 1.5 * ty3
        val wy2 = 0.5 * ty + 2.0 * ty2 - 1.5 * ty3
        val wy3 = -0.5 * ty2 + 0.5 * ty3

        var sx = 0.0
        var sy = 0.0
        if (i1 - 1 >= -padMargin && i1 + 2 < anchorCols + padMargin &&
            j1 - 1 >= -padMargin && j1 + 2 < anchorRows + padMargin
        ) {
            val baseCol = i1 - 1 + padMargin
            val baseRow = j1 - 1 + padMargin
            val c0 = baseCol * padRows + baseRow
            val c1 = c0 + padRows
            val c2 = c1 + padRows
            val c3 = c2 + padRows

            val rx0 = wx0 * padX[c0] + wx1 * padX[c1] + wx2 * padX[c2] + wx3 * padX[c3]
            val rx1 = wx0 * padX[c0 + 1] + wx1 * padX[c1 + 1] + wx2 * padX[c2 + 1] + wx3 * padX[c3 + 1]
            val rx2 = wx0 * padX[c0 + 2] + wx1 * padX[c1 + 2] + wx2 * padX[c2 + 2] + wx3 * padX[c3 + 2]
            val rx3 = wx0 * padX[c0 + 3] + wx1 * padX[c1 + 3] + wx2 * padX[c2 + 3] + wx3 * padX[c3 + 3]
            sx = wy0 * rx0 + wy1 * rx1 + wy2 * rx2 + wy3 * rx3

            val ry0 = wx0 * padY[c0] + wx1 * padY[c1] + wx2 * padY[c2] + wx3 * padY[c3]
            val ry1 = wx0 * padY[c0 + 1] + wx1 * padY[c1 + 1] + wx2 * padY[c2 + 1] + wx3 * padY[c3 + 1]
            val ry2 = wx0 * padY[c0 + 2] + wx1 * padY[c1 + 2] + wx2 * padY[c2 + 2] + wx3 * padY[c3 + 2]
            val ry3 = wx0 * padY[c0 + 3] + wx1 * padY[c1 + 3] + wx2 * padY[c2 + 3] + wx3 * padY[c3 + 3]
            sy = wy0 * ry0 + wy1 * ry1 + wy2 * ry2 + wy3 * ry3
        } else {
            val wx = doubleArrayOf(wx0, wx1, wx2, wx3)
            val wy = doubleArrayOf(wy0, wy1, wy2, wy3)
            for (mj in 0 until 4) {
                val aj = j1 - 1 + mj
                val wj = wy[mj]
                for (mi in 0 until 4) {
                    val ai = i1 - 1 + mi
                    val w = wx[mi] * wj
                    val p = getNodeExtrapolated(ai, aj)
                    sx += p.x * w
                    sy += p.y * w
                }
            }
        }
        return Point2D(sx, sy)
    }

    private fun getNodeExtrapolated(ai: Int, aj: Int): Point2D {
        val ci = ai.coerceIn(0, anchorCols - 1)
        val cj = aj.coerceIn(0, anchorRows - 1)
        val base = nodes[ci][cj]
        var x = base.x
        var y = base.y

        if (ai != ci && anchorCols >= 2) {
            val di = ai - ci
            if (ci == 0) {
                val n1 = nodes[1][cj]
                x += di * (n1.x - base.x)
                y += di * (n1.y - base.y)
            } else {
                val p1 = nodes[anchorCols - 2][cj]
                x += di * (base.x - p1.x)
                y += di * (base.y - p1.y)
            }
        }
        if (aj != cj && anchorRows >= 2) {
            val dj = aj - cj
            if (cj == 0) {
                val n1 = nodes[ci][1]
                x = base.x + dj * (n1.x - base.x)
                y = base.y + dj * (n1.y - base.y)
                if (ai != ci && anchorCols >= 2) {
                    val di = ai - ci
                    val edgeDx = if (ci == 0) nodes[1][0].x - nodes[0][0].x else nodes[anchorCols - 1][0].x - nodes[anchorCols - 2][0].x
                    val edgeDy = if (ci == 0) nodes[1][0].y - nodes[0][0].y else nodes[anchorCols - 1][0].y - nodes[anchorCols - 2][0].y
                    x += di * edgeDx
                    y += di * edgeDy
                }
            } else {
                val p1 = nodes[ci][anchorRows - 2]
                x = base.x + dj * (base.x - p1.x)
                y = base.y + dj * (base.y - p1.y)
                if (ai != ci && anchorCols >= 2) {
                    val di = ai - ci
                    val rIdx = anchorRows - 1
                    val edgeDx = if (ci == 0) nodes[1][rIdx].x - nodes[0][rIdx].x else nodes[anchorCols - 1][rIdx].x - nodes[anchorCols - 2][rIdx].x
                    val edgeDy = if (ci == 0) nodes[1][rIdx].y - nodes[0][rIdx].y else nodes[anchorCols - 1][rIdx].y - nodes[anchorCols - 2][rIdx].y
                    x += di * edgeDx
                    y += di * edgeDy
                }
            }
        }
        return Point2D(x, y)
    }

    fun cellCenterImage(col: Int, row: Int): Point2D {
        val c = spec.cellCenterCanonical(col, row)
        return canonicalToImage(c.x, c.y)
    }

    /**
     * Zero-allocation single-cell 5-point inner-core sample around (col, row) (±0.14 canonical pitch)
     * computed via one Catmull-Rom pass plus analytical surface derivatives.
     */
    fun sampleCellCore(
        linearImage: RgbImage,
        col: Int,
        row: Int,
        outRgb: FloatArray,
        outOffset: Int
    ) {
        val isHex = spec.type == LatticeType.HEX
        val rArr = linearImage.r
        val gArr = linearImage.g
        val bArr = linearImage.b
        val imgW = linearImage.width
        val imgH = linearImage.height
        val rowScale = spec.rowScale

        val u = col.toDouble() + if (isHex && (row and 1) == 1) 0.5 else 0.0
        val v = row.toDouble() * rowScale
        val fi = (u - originU) * invStepU
        val fj = (v - originV) * invStepV
        val i1 = floor(fi).toInt()
        val j1 = floor(fj).toInt()
        val tx = fi - i1
        val ty = fj - j1

        if (i1 - 1 >= -padMargin && i1 + 2 < anchorCols + padMargin &&
            j1 - 1 >= -padMargin && j1 + 2 < anchorRows + padMargin &&
            imgW > 1 && imgH > 1
        ) {
            val tx2 = tx * tx
            val tx3 = tx2 * tx
            val wx0 = -0.5 * tx + tx2 - 0.5 * tx3
            val wx1 = 1.0 - 2.5 * tx2 + 1.5 * tx3
            val wx2 = 0.5 * tx + 2.0 * tx2 - 1.5 * tx3
            val wx3 = -0.5 * tx2 + 0.5 * tx3
            val dwx0 = -0.5 + 2.0 * tx - 1.5 * tx2
            val dwx1 = -5.0 * tx + 4.5 * tx2
            val dwx2 = 0.5 + 4.0 * tx - 4.5 * tx2
            val dwx3 = -tx + 1.5 * tx2

            val ty2 = ty * ty
            val ty3 = ty2 * ty
            val wy0 = -0.5 * ty + ty2 - 0.5 * ty3
            val wy1 = 1.0 - 2.5 * ty2 + 1.5 * ty3
            val wy2 = 0.5 * ty + 2.0 * ty2 - 1.5 * ty3
            val wy3 = -0.5 * ty2 + 0.5 * ty3
            val dwy0 = -0.5 + 2.0 * ty - 1.5 * ty2
            val dwy1 = -5.0 * ty + 4.5 * ty2
            val dwy2 = 0.5 + 4.0 * ty - 4.5 * ty2
            val dwy3 = -ty + 1.5 * ty2

            val baseCol = i1 - 1 + padMargin
            val baseRow = j1 - 1 + padMargin
            val c0 = baseCol * padRows + baseRow
            val c1 = c0 + padRows
            val c2 = c1 + padRows
            val c3 = c2 + padRows

            val px00 = padX[c0]; val px10 = padX[c1]; val px20 = padX[c2]; val px30 = padX[c3]
            val px01 = padX[c0 + 1]; val px11 = padX[c1 + 1]; val px21 = padX[c2 + 1]; val px31 = padX[c3 + 1]
            val px02 = padX[c0 + 2]; val px12 = padX[c1 + 2]; val px22 = padX[c2 + 2]; val px32 = padX[c3 + 2]
            val px03 = padX[c0 + 3]; val px13 = padX[c1 + 3]; val px23 = padX[c2 + 3]; val px33 = padX[c3 + 3]

            val rx0 = wx0 * px00 + wx1 * px10 + wx2 * px20 + wx3 * px30
            val rx1 = wx0 * px01 + wx1 * px11 + wx2 * px21 + wx3 * px31
            val rx2 = wx0 * px02 + wx1 * px12 + wx2 * px22 + wx3 * px32
            val rx3 = wx0 * px03 + wx1 * px13 + wx2 * px23 + wx3 * px33

            val drx0 = dwx0 * px00 + dwx1 * px10 + dwx2 * px20 + dwx3 * px30
            val drx1 = dwx0 * px01 + dwx1 * px11 + dwx2 * px21 + dwx3 * px31
            val drx2 = dwx0 * px02 + dwx1 * px12 + dwx2 * px22 + dwx3 * px32
            val drx3 = dwx0 * px03 + dwx1 * px13 + dwx2 * px23 + dwx3 * px33

            val cx = wy0 * rx0 + wy1 * rx1 + wy2 * rx2 + wy3 * rx3
            val dXdfi = wy0 * drx0 + wy1 * drx1 + wy2 * drx2 + wy3 * drx3
            val dXdfj = dwy0 * rx0 + dwy1 * rx1 + dwy2 * rx2 + dwy3 * rx3

            val py00 = padY[c0]; val py10 = padY[c1]; val py20 = padY[c2]; val py30 = padY[c3]
            val py01 = padY[c0 + 1]; val py11 = padY[c1 + 1]; val py21 = padY[c2 + 1]; val py31 = padY[c3 + 1]
            val py02 = padY[c0 + 2]; val py12 = padY[c1 + 2]; val py22 = padY[c2 + 2]; val py32 = padY[c3 + 2]
            val py03 = padY[c0 + 3]; val py13 = padY[c1 + 3]; val py23 = padY[c2 + 3]; val py33 = padY[c3 + 3]

            val ry0 = wx0 * py00 + wx1 * py10 + wx2 * py20 + wx3 * py30
            val ry1 = wx0 * py01 + wx1 * py11 + wx2 * py21 + wx3 * py31
            val ry2 = wx0 * py02 + wx1 * py12 + wx2 * py22 + wx3 * py32
            val ry3 = wx0 * py03 + wx1 * py13 + wx2 * py23 + wx3 * py33

            val dry0 = dwx0 * py00 + dwx1 * py10 + dwx2 * py20 + dwx3 * py30
            val dry1 = dwx0 * py01 + dwx1 * py11 + dwx2 * py21 + dwx3 * py31
            val dry2 = dwx0 * py02 + dwx1 * py12 + dwx2 * py22 + dwx3 * py32
            val dry3 = dwx0 * py03 + dwx1 * py13 + dwx2 * py23 + dwx3 * py33

            val cy = wy0 * ry0 + wy1 * ry1 + wy2 * ry2 + wy3 * ry3
            val dYdfi = wy0 * dry0 + wy1 * dry1 + wy2 * dry2 + wy3 * dry3
            val dYdfj = dwy0 * ry0 + dwy1 * ry1 + dwy2 * ry2 + dwy3 * ry3

            val stepUx = 0.14 * invStepU * dXdfi
            val stepUy = 0.14 * invStepU * dYdfi
            val stepVx = 0.14 * invStepV * dXdfj
            val stepVy = 0.14 * invStepV * dYdfj

            sample5CoreFast(
                rArr, gArr, bArr, imgW, imgH,
                cx, cy, stepUx, stepUy, stepVx, stepVy,
                outRgb, outOffset
            )
        } else {
            val delta = 0.14
            val offsetsU = doubleArrayOf(0.0, delta, -delta, 0.0, 0.0)
            val offsetsV = doubleArrayOf(0.0, 0.0, 0.0, delta, -delta)
            val buf = FloatArray(3)
            var sr = 0f
            var sg = 0f
            var sb = 0f
            for (k in 0 until 5) {
                val imgPt = canonicalToImage(u + offsetsU[k], v + offsetsV[k])
                linearImage.sampleBilinear(imgPt.x, imgPt.y, buf)
                sr += buf[0]
                sg += buf[1]
                sb += buf[2]
            }
            outRgb[outOffset] = sr * 0.2f
            outRgb[outOffset + 1] = sg * 0.2f
            outRgb[outOffset + 2] = sb * 0.2f
        }
    }

    private fun sample5CoreFast(
        rArr: FloatArray,
        gArr: FloatArray,
        bArr: FloatArray,
        imgW: Int,
        imgH: Int,
        cx: Double,
        cy: Double,
        stepUx: Double,
        stepUy: Double,
        stepVx: Double,
        stepVy: Double,
        outRgb: FloatArray,
        outOffset: Int
    ) {
        val maxX = (imgW - 1).toDouble()
        val maxY = (imgH - 1).toDouble()
        val maxX0 = imgW - 2
        val maxY0 = imgH - 2
        var sr = 0f
        var sg = 0f
        var sb = 0f

        for (k in 0 until 5) {
            val sx0 = when (k) {
                0 -> cx
                1 -> cx + stepUx
                2 -> cx - stepUx
                3 -> cx + stepVx
                else -> cx - stepVx
            }
            val sy0 = when (k) {
                0 -> cy
                1 -> cy + stepUy
                2 -> cy - stepUy
                3 -> cy + stepVy
                else -> cy - stepVy
            }
            val sx = sx0.coerceIn(0.0, maxX)
            val sy = sy0.coerceIn(0.0, maxY)
            val x0 = sx.toInt().coerceIn(0, maxX0)
            val y0 = sy.toInt().coerceIn(0, maxY0)
            val fx = (sx - x0).toFloat()
            val fy = (sy - y0).toFloat()
            val omFx = 1f - fx
            val omFy = 1f - fy
            val w00 = omFx * omFy
            val w10 = fx * omFy
            val w01 = omFx * fy
            val w11 = fx * fy
            val i00 = y0 * imgW + x0
            val i10 = i00 + 1
            val i01 = i00 + imgW
            val i11 = i01 + 1

            sr += rArr[i00] * w00 + rArr[i10] * w10 + rArr[i01] * w01 + rArr[i11] * w11
            sg += gArr[i00] * w00 + gArr[i10] * w10 + gArr[i01] * w01 + gArr[i11] * w11
            sb += bArr[i00] * w00 + bArr[i10] * w10 + bArr[i01] * w01 + bArr[i11] * w11
        }
        outRgb[outOffset] = sr * 0.2f
        outRgb[outOffset + 1] = sg * 0.2f
        outRgb[outOffset + 2] = sb * 0.2f
    }

    /**
     * Samples every cell in the grid in parallel using a 5-point inner-core average around the
     * cell center (±0.14 canonical pitch) to suppress pixel noise without bleeding across neighbors.
     */
    fun sampleCells(linearImage: RgbImage): FloatArray {
        val out = FloatArray(spec.totalCells * 3)
        val rows = spec.rows
        val cols = spec.cols
        Parallel.parallelRange(0, rows, minChunkSize = 16) { rStart, rEnd ->
            for (row in rStart until rEnd) {
                val rowBase = row * cols
                for (col in 0 until cols) {
                    sampleCellCore(linearImage, col, row, out, (rowBase + col) * 3)
                }
            }
        }
        return out
    }

    fun tileDetectedReliability(col: Int, row: Int): Double {
        val cc = spec.cellCenterCanonical(col, row)
        val fi = ((cc.x - originU) * invStepU).coerceIn(0.0, (anchorCols - 1).toDouble())
        val fj = ((cc.y - originV) * invStepV).coerceIn(0.0, (anchorRows - 1).toDouble())
        val i0 = floor(fi).toInt().coerceIn(0, anchorCols - 2)
        val j0 = floor(fj).toInt().coerceIn(0, anchorRows - 2)
        var det = 0
        if (nodes[i0][j0].detected) det++
        if (nodes[i0 + 1][j0].detected) det++
        if (nodes[i0][j0 + 1].detected) det++
        if (nodes[i0 + 1][j0 + 1].detected) det++
        return when (det) {
            4 -> 1.0
            3 -> 0.85
            2 -> 0.60
            1 -> 0.35
            else -> 0.20
        }
    }

    companion object {
        private fun catmullRomWeights(t: Double): DoubleArray {
            val t2 = t * t
            val t3 = t2 * t
            return doubleArrayOf(
                -0.5 * t + t2 - 0.5 * t3,
                1.0 - 2.5 * t2 + 1.5 * t3,
                0.5 * t + 2.0 * t2 - 1.5 * t3,
                -0.5 * t2 + 0.5 * t3
            )
        }
    }
}

data class AlignmentAttempt(
    val mesh: AlignedMesh?,
    val failureStage: String?,
    val rawCandidateCount: Int,
    val clusteredCandidateCount: Int,
    val dominantPhaseDeg: Double?,
    val medianRadiusPx: Double?,
    val placedNodeCount: Int,
    val elapsedMs: Long
)

data class AutoAlignmentResult(
    val provisionalMesh: AlignedMesh?,
    val attempt: AlignmentAttempt,
    val baseField: ChromaticField
)

object MeshAligner {

    private data class BasisSeed(
        val seedIdx: Int,
        val vxX: Double,
        val vxY: Double,
        val vyX: Double,
        val vyY: Double,
        val score: Double
    )

    private data class ClusterResult(
        val candidates: List<AnchorCandidate>,
        val dominantPhaseDeg: Double?,
        val medianRadiusPx: Double?,
        val phaseFiltered: List<AnchorCandidate> = emptyList()
    )

    fun align(linearImage: RgbImage, spec: GridSpec): AlignedMesh? {
        return alignWithDiagnostics(linearImage, spec).mesh
    }

    fun alignWithDiagnostics(linearImage: RgbImage, spec: GridSpec): AlignmentAttempt {
        val t0 = System.nanoTime()
        fun elapsedMs(): Long = (System.nanoTime() - t0) / 1_000_000L

        val baseField = ChromaticField.fromLinear(linearImage)
        val levels = MicroAnchorDetector.buildPyramid(baseField)
        val minFastLevel = if (levels.size > 1 && linearImage.width * linearImage.height > 800_000) 1 else 0

        // Pass 1: Coarse-to-fine fast path starting at Level 1 (skips expensive full-res Level 0).
        val pass1Candidates = MicroAnchorDetector.detectFromPyramid(levels, minLevel = minFastLevel)
        val pass1Attempt = tryAlignFromCandidates(
            baseField = baseField,
            rawCandidates = pass1Candidates,
            spec = spec,
            imgWidth = linearImage.width,
            imgHeight = linearImage.height,
            elapsedMsFn = ::elapsedMs
        )

        val minSatisfactory = (spec.totalAnchors * 0.60).toInt().coerceAtLeast(4)
        val pass1Det = pass1Attempt.mesh?.detectedCount ?: 0
        if (pass1Attempt.mesh != null && pass1Det >= minSatisfactory) {
            return pass1Attempt
        }
        if (minFastLevel == 0) {
            return pass1Attempt
        }

        // Pass 2: Level-0 fallback for ultra-dense / small-pitch captures where anchors are too tiny at Level 1.
        val lvl0Candidates = MicroAnchorDetector.detectFromPyramid(levels, minLevel = 0, maxLevel = 0)
        val mergedCandidates = MicroAnchorDetector.nmsCandidates(pass1Candidates + lvl0Candidates)
        val pass2Attempt = tryAlignFromCandidates(
            baseField = baseField,
            rawCandidates = mergedCandidates,
            spec = spec,
            imgWidth = linearImage.width,
            imgHeight = linearImage.height,
            elapsedMsFn = ::elapsedMs
        )

        val pass2Det = pass2Attempt.mesh?.detectedCount ?: -1
        return if (pass2Attempt.mesh != null && pass2Det >= pass1Det) {
            pass2Attempt
        } else if (pass1Attempt.mesh != null) {
            pass1Attempt.copy(elapsedMs = elapsedMs())
        } else {
            pass2Attempt
        }
    }

    /**
     * Blind alignment that discovers lattice orientation, step spacing, and provisional grid bounds
     * directly from micro-anchor geometry + polarity without knowing [GridSpec] in advance.
     * Uses a 3-stage coarse-to-fine pyramid ladder (Levels 2+ -> Level 1 -> Level 0).
     */
    fun alignAuto(
        linearImage: RgbImage,
        polaritySeed: Long = GridSpec.DEFAULT_POLARITY_SEED,
        onProgress: ((Float, String) -> Unit)? = null
    ): AutoAlignmentResult {
        val t0 = System.nanoTime()
        fun elapsedMs(): Long = (System.nanoTime() - t0) / 1_000_000L

        onProgress?.invoke(0.10f, "Building chromatic pyramid...")
        val baseField = ChromaticField.fromLinear(linearImage)
        val levels = MicroAnchorDetector.buildPyramid(baseField)

        fun isGoodAuto(res: AutoAlignmentResult): Boolean {
            val m = res.provisionalMesh ?: return false
            val minFrac = if (m.totalCount >= 80) 0.85 else 0.90
            val minPlaced = min(12, m.totalCount)
            return res.attempt.placedNodeCount >= minPlaced &&
                m.detectedCount >= (m.totalCount * minFrac).toInt()
        }

        fun meshQuality(m: AlignedMesh): Double =
            m.detectedCount.toDouble() * (m.detectedCount.toDouble() / m.totalCount.coerceAtLeast(1).toDouble())

        fun pickBest(a: AutoAlignmentResult?, b: AutoAlignmentResult): AutoAlignmentResult {
            if (a == null) return b
            val ma = a.provisionalMesh
            val mb = b.provisionalMesh
            if (mb != null && (ma == null || meshQuality(mb) >= meshQuality(ma))) return b
            if (ma != null) return a.copy(attempt = a.attempt.copy(elapsedMs = elapsedMs()))
            return if (b.attempt.placedNodeCount >= a.attempt.placedNodeCount &&
                b.attempt.clusteredCandidateCount >= a.attempt.clusteredCandidateCount
            ) b else a.copy(attempt = a.attempt.copy(elapsedMs = elapsedMs()))
        }

        var best: AutoAlignmentResult? = null

        // Stage 0: Ultra-fast coarse search on Levels 2+ (ideal for close-ups / large cell pitches).
        if (levels.size >= 3) {
            onProgress?.invoke(0.14f, "Scanning anchors (Level 2+)...")
            val lvl2Plus = MicroAnchorDetector.detectFromPyramid(levels, minLevel = 2)
            val s0 = tryAlignAutoFromCandidates(
                baseField = baseField,
                rawCandidates = lvl2Plus,
                imgWidth = linearImage.width,
                imgHeight = linearImage.height,
                polaritySeed = polaritySeed,
                elapsedMsFn = ::elapsedMs,
                onRefineProgress = { onProgress?.invoke(0.18f, "Refining anchor mesh...") }
            )
            best = pickBest(best, s0)
            if (isGoodAuto(s0)) return s0
        }

        // Stage 1: Medium resolution (Level 1 cleanly, without coarser-level NMS suppression).
        if (levels.size >= 2) {
            onProgress?.invoke(0.22f, "Scanning anchors (Level 1)...")
            val lvl1 = MicroAnchorDetector.detectFromPyramid(levels, minLevel = 1, maxLevel = 1)
            val s1 = tryAlignAutoFromCandidates(
                baseField = baseField,
                rawCandidates = lvl1,
                imgWidth = linearImage.width,
                imgHeight = linearImage.height,
                polaritySeed = polaritySeed,
                elapsedMsFn = ::elapsedMs,
                onRefineProgress = { onProgress?.invoke(0.32f, "Refining anchor mesh...") }
            )
            best = pickBest(best, s1)
            if (isGoodAuto(s1)) return s1
        }

        // Stage 2: Fine full-resolution fallback (Level 0 cleanly for dense/small-pitch captures).
        onProgress?.invoke(0.36f, "Scanning anchors (Level 0)...")
        val lvl0 = MicroAnchorDetector.detectFromPyramid(levels, minLevel = 0, maxLevel = 0)
        val s2 = tryAlignAutoFromCandidates(
            baseField = baseField,
            rawCandidates = lvl0,
            imgWidth = linearImage.width,
            imgHeight = linearImage.height,
            polaritySeed = polaritySeed,
            elapsedMsFn = ::elapsedMs,
            onRefineProgress = { onProgress?.invoke(0.45f, "Refining anchor mesh...") }
        )
        return pickBest(best, s2)
    }

    /**
     * Projects already-detected and Stage-2-refined nodes from [auto] onto [exactSpec] without
     * re-running anchor detection, interpolating any nodes missing inside the exact grid bounds.
     */
    fun finalizeMeshForSpec(auto: AutoAlignmentResult, exactSpec: GridSpec): AlignedMesh {
        val prov = requireNotNull(auto.provisionalMesh) { "Cannot finalize failed AutoAlignmentResult" }
        val aCols = exactSpec.anchorCols
        val aRows = exactSpec.anchorRows
        val nodes = Array(aCols) { ai ->
            Array(aRows) { aj ->
                if (ai < prov.spec.anchorCols && aj < prov.spec.anchorRows && prov.nodes[ai][aj].detected) {
                    prov.nodes[ai][aj]
                } else {
                    MeshNode(ai, aj, 0.0, 0.0, detected = false, score = 0.0, polarity = 1)
                }
            }
        }
        val detectedFlags = Array(aCols) { ai ->
            BooleanArray(aRows) { aj -> nodes[ai][aj].detected }
        }
        interpolateMissingNodes(nodes, detectedFlags, aCols, aRows)

        if (prov.spec.type != exactSpec.type) {
            refineDetectedNodesStage2(auto.baseField, exactSpec, nodes, detectedFlags)
            interpolateMissingNodes(nodes, detectedFlags, aCols, aRows)
        }

        var detectedCount = 0
        for (ai in 0 until aCols) {
            for (aj in 0 until aRows) {
                if (detectedFlags[ai][aj]) detectedCount++
            }
        }
        return AlignedMesh(
            spec = exactSpec,
            nodes = nodes,
            rotationQuarterTurns = prov.rotationQuarterTurns,
            detectedCount = detectedCount,
            totalCount = exactSpec.totalAnchors
        )
    }

    private fun tryAlignFromCandidates(
        baseField: ChromaticField,
        rawCandidates: List<AnchorCandidate>,
        spec: GridSpec,
        imgWidth: Int,
        imgHeight: Int,
        elapsedMsFn: () -> Long
    ): AlignmentAttempt {
        if (rawCandidates.size < 4) {
            return AlignmentAttempt(
                mesh = null,
                failureStage = "TOO_FEW_CANDIDATES",
                rawCandidateCount = rawCandidates.size,
                clusteredCandidateCount = 0,
                dominantPhaseDeg = null,
                medianRadiusPx = null,
                placedNodeCount = 0,
                elapsedMs = elapsedMsFn()
            )
        }

        val clusterRes = clusterByPhaseAndScale(rawCandidates, targetAnchorHint = spec.totalAnchors)
        val clustered = clusterRes.candidates
        if (clustered.size < 4) {
            return AlignmentAttempt(
                mesh = null,
                failureStage = "PHASE_CLUSTERING_FAILED",
                rawCandidateCount = rawCandidates.size,
                clusteredCandidateCount = clustered.size,
                dominantPhaseDeg = clusterRes.dominantPhaseDeg,
                medianRadiusPx = clusterRes.medianRadiusPx,
                placedNodeCount = 0,
                elapsedMs = elapsedMsFn()
            )
        }

        val minDim = min(imgWidth, imgHeight).toDouble()
        val maxDim = max(imgWidth, imgHeight).toDouble()
        val minLen = max(12.0, minDim / (max(spec.anchorCols, spec.anchorRows) * 3.2))
        val maxLen = max(minLen * 3.0, maxDim / (min(spec.anchorCols, spec.anchorRows) * 0.65))
        val expectedAspect = (spec.tileStepRows * spec.rowScale) / spec.tileStepCols.toDouble()

        val basis = discoverBasis(
            candidates = clustered,
            limitHint = max(24, (spec.totalAnchors * 1.3).toInt()),
            minLen = minLen,
            maxLen = maxLen,
            expectedAspect = expectedAspect,
            dominantPhaseDeg = clusterRes.dominantPhaseDeg
        )
        if (basis == null) {
            return AlignmentAttempt(
                mesh = null,
                failureStage = "BASIS_DISCOVERY_FAILED",
                rawCandidateCount = rawCandidates.size,
                clusteredCandidateCount = clustered.size,
                dominantPhaseDeg = clusterRes.dominantPhaseDeg,
                medianRadiusPx = clusterRes.medianRadiusPx,
                placedNodeCount = 0,
                elapsedMs = elapsedMsFn()
            )
        }

        val maxSpan = max(spec.anchorCols, spec.anchorRows) + 2
        val placed = growMeshWavefront(clustered, basis, maxSpan)
        if (placed.size < 4) {
            return AlignmentAttempt(
                mesh = null,
                failureStage = "WAVEFRONT_TOO_SMALL",
                rawCandidateCount = rawCandidates.size,
                clusteredCandidateCount = clustered.size,
                dominantPhaseDeg = clusterRes.dominantPhaseDeg,
                medianRadiusPx = clusterRes.medianRadiusPx,
                placedNodeCount = placed.size,
                elapsedMs = elapsedMsFn()
            )
        }

        val locked = lockOrientationAndOrigin(placed, clustered, spec)
        if (locked == null) {
            return AlignmentAttempt(
                mesh = null,
                failureStage = "ORIENTATION_LOCK_FAILED",
                rawCandidateCount = rawCandidates.size,
                clusteredCandidateCount = clustered.size,
                dominantPhaseDeg = clusterRes.dominantPhaseDeg,
                medianRadiusPx = clusterRes.medianRadiusPx,
                placedNodeCount = placed.size,
                elapsedMs = elapsedMsFn()
            )
        }

        val mesh = buildRefinedMesh(baseField, spec, locked.rot, locked.grid)
        return AlignmentAttempt(
            mesh = mesh,
            failureStage = null,
            rawCandidateCount = rawCandidates.size,
            clusteredCandidateCount = clustered.size,
            dominantPhaseDeg = clusterRes.dominantPhaseDeg,
            medianRadiusPx = clusterRes.medianRadiusPx,
            placedNodeCount = placed.size,
            elapsedMs = elapsedMsFn()
        )
    }

    private fun tryAlignAutoFromCandidates(
        baseField: ChromaticField,
        rawCandidates: List<AnchorCandidate>,
        imgWidth: Int,
        imgHeight: Int,
        polaritySeed: Long,
        elapsedMsFn: () -> Long,
        onRefineProgress: (() -> Unit)? = null
    ): AutoAlignmentResult {
        fun failedAuto(
            stage: String,
            clusteredCount: Int = 0,
            phaseDeg: Double? = null,
            radiusPx: Double? = null,
            placedCount: Int = 0
        ) = AutoAlignmentResult(
            provisionalMesh = null,
            attempt = AlignmentAttempt(
                mesh = null,
                failureStage = stage,
                rawCandidateCount = rawCandidates.size,
                clusteredCandidateCount = clusteredCount,
                dominantPhaseDeg = phaseDeg,
                medianRadiusPx = radiusPx,
                placedNodeCount = placedCount,
                elapsedMs = elapsedMsFn()
            ),
            baseField = baseField
        )

        if (rawCandidates.size < 6) {
            return failedAuto("TOO_FEW_CANDIDATES")
        }

        val primaryCluster = clusterByPhaseAndScale(rawCandidates, targetAnchorHint = 96)
        if (primaryCluster.candidates.size < 6) {
            return failedAuto(
                "PHASE_CLUSTERING_FAILED",
                clusteredCount = primaryCluster.candidates.size,
                phaseDeg = primaryCluster.dominantPhaseDeg,
                radiusPx = primaryCluster.medianRadiusPx
            )
        }

        // Build primary + optional secondary scale cluster (handles close-ups with competing scale peaks).
        val scaleClusters = ArrayList<ClusterResult>(2)
        scaleClusters.add(primaryCluster)
        val r1 = primaryCluster.medianRadiusPx
        if (r1 != null && primaryCluster.phaseFiltered.size >= 8) {
            val remaining = primaryCluster.phaseFiltered.filter {
                it.radiusPx < r1 * 0.45 || it.radiusPx > r1 * 2.4
            }
            if (remaining.size >= 8) {
                scaleClusters.add(clusterScaleFromPhaseFiltered(remaining, primaryCluster.dominantPhaseDeg, targetAnchorHint = 96))
            }
        }

        val minDim = min(imgWidth, imgHeight).toDouble()
        val maxDim = max(imgWidth, imgHeight).toDouble()
        var lastFailure: AutoAlignmentResult? = null

        for (clusterRes in scaleClusters) {
            val clustered = clusterRes.candidates
            if (clustered.size < 6) continue

            val rPx = clusterRes.medianRadiusPx
            val minLen = if (rPx != null) max(12.0, rPx * 7.5) else max(12.0, minDim / 80.0)
            val maxLen = if (rPx != null) min(maxDim * 0.65, max(minLen * 3.0, rPx * 36.0)) else max(minLen * 3.0, maxDim / 2.0)

            val basis = discoverBasis(
                candidates = clustered,
                limitHint = 160,
                minLen = minLen,
                maxLen = maxLen,
                expectedAspect = 1.0,
                dominantPhaseDeg = clusterRes.dominantPhaseDeg
            )
            if (basis == null) {
                if (lastFailure == null) {
                    lastFailure = failedAuto("BASIS_DISCOVERY_FAILED", clustered.size, clusterRes.dominantPhaseDeg, rPx)
                }
                continue
            }

            val placed = growMeshWavefront(clustered, basis, maxSpan = 48)
            if (placed.size < 6) {
                lastFailure = failedAuto("WAVEFRONT_TOO_SMALL", clustered.size, clusterRes.dominantPhaseDeg, rPx, placed.size)
                continue
            }

            val locked = lockOrientationAndOriginAuto(placed, clustered, polaritySeed)
            if (locked == null) {
                lastFailure = failedAuto("ORIENTATION_LOCK_FAILED", clustered.size, clusterRes.dominantPhaseDeg, rPx, placed.size)
                continue
            }

            val provGrid = locked.grid
            val aCols = provGrid.size
            val aRows = provGrid[0].size

            val stepURatios = ArrayList<Double>()
            val stepVRatios = ArrayList<Double>()
            for (ai in 0 until aCols) {
                for (aj in 0 until aRows) {
                    val n0 = provGrid[ai][aj] ?: continue
                    if (ai + 1 < aCols) {
                        val nR = provGrid[ai + 1][aj]
                        if (nR != null) stepURatios.add(hypot(nR.x - n0.x, nR.y - n0.y))
                    }
                    if (aj + 1 < aRows) {
                        val nD = provGrid[ai][aj + 1]
                        if (nD != null) stepVRatios.add(hypot(nD.x - n0.x, nD.y - n0.y))
                    }
                }
            }
            val medU = if (stepURatios.isNotEmpty()) stepURatios.sorted()[stepURatios.size / 2] else 1.0
            val medV = if (stepVRatios.isNotEmpty()) stepVRatios.sorted()[stepVRatios.size / 2] else 0.866
            val estType = if (medV / max(medU, 1e-6) < 0.935) LatticeType.HEX else LatticeType.SQUARE

            val provSpec = GridSpec(
                type = estType,
                cols = 9 + (aCols - 1) * 16,
                rows = (if (estType == LatticeType.HEX) 10 else 9) + (aRows - 1) * 16,
                polaritySeed = polaritySeed
            )

            onRefineProgress?.invoke()
            val mesh = buildRefinedMesh(baseField, provSpec, locked.rot, provGrid)
            val attempt = AlignmentAttempt(
                mesh = mesh,
                failureStage = null,
                rawCandidateCount = rawCandidates.size,
                clusteredCandidateCount = clustered.size,
                dominantPhaseDeg = clusterRes.dominantPhaseDeg,
                medianRadiusPx = clusterRes.medianRadiusPx,
                placedNodeCount = placed.size,
                elapsedMs = elapsedMsFn()
            )
            return AutoAlignmentResult(provisionalMesh = mesh, attempt = attempt, baseField = baseField)
        }

        return lastFailure ?: failedAuto(
            "BASIS_DISCOVERY_FAILED",
            primaryCluster.candidates.size,
            primaryCluster.dominantPhaseDeg,
            primaryCluster.medianRadiusPx
        )
    }

    private fun buildRefinedMesh(
        baseField: ChromaticField,
        spec: GridSpec,
        rot: Int,
        rawGrid: Array<Array<MeshNode?>>
    ): AlignedMesh {
        val nodes = Array(spec.anchorCols) { ai ->
            Array(spec.anchorRows) { aj ->
                rawGrid[ai][aj] ?: MeshNode(ai, aj, 0.0, 0.0, detected = false, score = 0.0, polarity = 1)
            }
        }
        val detectedFlags = Array(spec.anchorCols) { ai ->
            BooleanArray(spec.anchorRows) { aj -> rawGrid[ai][aj] != null }
        }

        interpolateMissingNodes(nodes, detectedFlags, spec.anchorCols, spec.anchorRows)
        refineDetectedNodesStage2(baseField, spec, nodes, detectedFlags)
        interpolateMissingNodes(nodes, detectedFlags, spec.anchorCols, spec.anchorRows)

        var detectedCount = 0
        for (ai in 0 until spec.anchorCols) {
            for (aj in 0 until spec.anchorRows) {
                if (detectedFlags[ai][aj]) detectedCount++
            }
        }

        return AlignedMesh(
            spec = spec,
            nodes = nodes,
            rotationQuarterTurns = rot,
            detectedCount = detectedCount,
            totalCount = spec.totalAnchors
        )
    }

    private fun localNodeJacobian(
        nodes: Array<Array<MeshNode>>,
        ai: Int,
        aj: Int,
        anchorCols: Int,
        anchorRows: Int,
        stepU: Double,
        stepV: Double
    ): DoubleArray? {
        val cur = nodes[ai][aj]
        val (jux, juy) = when {
            ai > 0 && ai + 1 < anchorCols ->
                ((nodes[ai + 1][aj].x - nodes[ai - 1][aj].x) / (2.0 * stepU)) to
                    ((nodes[ai + 1][aj].y - nodes[ai - 1][aj].y) / (2.0 * stepU))
            ai + 1 < anchorCols ->
                ((nodes[ai + 1][aj].x - cur.x) / stepU) to ((nodes[ai + 1][aj].y - cur.y) / stepU)
            ai > 0 ->
                ((cur.x - nodes[ai - 1][aj].x) / stepU) to ((cur.y - nodes[ai - 1][aj].y) / stepU)
            else -> return null
        }
        val (jvx, jvy) = when {
            aj > 0 && aj + 1 < anchorRows ->
                ((nodes[ai][aj + 1].x - nodes[ai][aj - 1].x) / (2.0 * stepV)) to
                    ((nodes[ai][aj + 1].y - nodes[ai][aj - 1].y) / (2.0 * stepV))
            aj + 1 < anchorRows ->
                ((nodes[ai][aj + 1].x - cur.x) / stepV) to ((nodes[ai][aj + 1].y - cur.y) / stepV)
            aj > 0 ->
                ((cur.x - nodes[ai][aj - 1].x) / stepV) to ((cur.y - nodes[ai][aj - 1].y) / stepV)
            else -> return null
        }
        return doubleArrayOf(jux, juy, jvx, jvy)
    }

    /**
     * Fast reference-tracked alignment for subsequent frames in a handheld burst.
     * Searches a coarse +/-40px translation drift on ~20 well-spaced probe anchors, fits a global
     * 6-DOF affine drift correction (absorbing hand translation + slight roll/zoom), and directly
     * refines all [refMesh] anchors without re-running full-frame pyramid detection.
     */
    fun alignTrackedFromReference(linearImage: RgbImage, refMesh: AlignedMesh): AlignmentAttempt? {
        val t0 = System.nanoTime()
        val spec = refMesh.spec
        val aCols = spec.anchorCols
        val aRows = spec.anchorRows
        if (aCols < 2 || aRows < 2) return null

        val baseField = ChromaticField.fromLinear(linearImage)
        val stepU = spec.tileStepCols.toDouble()
        val stepV = spec.tileStepRows.toDouble() * spec.rowScale

        val spacings = ArrayList<Double>(aCols * aRows)
        for (ai in 0 until aCols - 1) {
            for (aj in 0 until aRows) {
                val a = refMesh.nodes[ai][aj]
                val b = refMesh.nodes[ai + 1][aj]
                if (a.detected && b.detected) {
                    spacings.add(hypot(b.x - a.x, b.y - a.y) / stepU)
                }
            }
        }
        if (spacings.isEmpty()) return null
        spacings.sort()
        val estPitchPx = spacings[spacings.size / 2].coerceAtLeast(2.0)

        // Filter any geometric outlier node in refMesh (e.g. a false glare-edge peak in frame 0)
        // by replacing its prediction with the midpoint of opposing neighbors.
        val refNodes = Array(aCols) { ai ->
            Array(aRows) { aj ->
                val cur = refMesh.nodes[ai][aj]
                var px = cur.x
                var py = cur.y
                var outlier = false
                if (ai - 1 >= 0 && ai + 1 < aCols) {
                    val mx = 0.5 * (refMesh.nodes[ai - 1][aj].x + refMesh.nodes[ai + 1][aj].x)
                    val my = 0.5 * (refMesh.nodes[ai - 1][aj].y + refMesh.nodes[ai + 1][aj].y)
                    if (hypot(px - mx, py - my) > 2.0 * estPitchPx) {
                        px = mx; py = my; outlier = true
                    }
                }
                if (!outlier && aj - 1 >= 0 && aj + 1 < aRows) {
                    val mx = 0.5 * (refMesh.nodes[ai][aj - 1].x + refMesh.nodes[ai][aj + 1].x)
                    val my = 0.5 * (refMesh.nodes[ai][aj - 1].y + refMesh.nodes[ai][aj + 1].y)
                    if (hypot(px - mx, py - my) > 2.0 * estPitchPx) {
                        px = mx; py = my; outlier = true
                    }
                }
                if (outlier) {
                    cur.copy(x = px, y = py, detected = false)
                } else {
                    cur
                }
            }
        }

        // Pick up to ~20 well-spaced clean anchor probes across the lattice.
        val probeCoords = ArrayList<Pair<Int, Int>>(25)
        val colStep = max(1, (aCols - 1) / 4)
        val rowStep = max(1, (aRows - 1) / 4)
        val colIndices = ((0 until aCols step colStep).toList() + (aCols - 1)).distinct()
        val rowIndices = ((0 until aRows step rowStep).toList() + (aRows - 1)).distinct()
        for (aj in rowIndices) {
            for (ai in colIndices) {
                if (refNodes[ai][aj].detected) {
                    probeCoords.add(ai to aj)
                }
            }
        }
        if (probeCoords.size < 6) {
            for (aj in 0 until aRows) {
                for (ai in 0 until aCols) {
                    if (refNodes[ai][aj].detected && probeCoords.size < 20) {
                        probeCoords.add(ai to aj)
                    }
                }
            }
        }
        if (probeCoords.size < 6) return null

        val useDownsampled = baseField.width * baseField.height > 800_000
        // Downsampling 2x already box-averages 4 pixels; skip extra smoothing at small pitches (< 5.2 px/cell).
        val coarseField = if (useDownsampled) {
            val downField = baseField.downsample2x()
            if (estPitchPx < 5.2) downField else downField.smoothSeparable3()
        } else {
            baseField.smoothSeparable3()
        }
        val coarseScale = if (useDownsampled) 2.0 else 1.0
        val invScale = 1.0 / coarseScale
        val coarseRadius = ((estPitchPx * 0.88) * invScale).coerceIn(1.5, 8.0)

        // 1. Parallel coarse +/-40px translation search (step 4px) using trimmed top 50% of probe scores.
        val topK = (probeCoords.size / 2).coerceAtLeast(4)
        val dyValues = IntArray(21) { i -> -40 + i * 4 }
        val rowBestObj = DoubleArray(dyValues.size) { Double.NEGATIVE_INFINITY }
        val rowBestDx = DoubleArray(dyValues.size)

        Parallel.parallelRange(0, dyValues.size, minChunkSize = 1) { s, e ->
            val probeScores = DoubleArray(probeCoords.size)
            val sZx = FloatArray(12)
            val sZy = FloatArray(12)
            for (dyIdx in s until e) {
                val dy = dyValues[dyIdx]
                var localBestObj = Double.NEGATIVE_INFINITY
                var localBestDx = 0.0
                for (dx in -40..40 step 4) {
                    for (p in probeCoords.indices) {
                        val (ai, aj) = probeCoords[p]
                        val rn = refNodes[ai][aj]
                        val expPol = spec.anchorPolarity(ai, aj)
                        val cx = (rn.x + dx) * invScale
                        val cy = (rn.y + dy) * invScale
                        val signedSc = MicroAnchorDetector.evalAnchorScoreFast(coarseField, cx, cy, coarseRadius, sZx, sZy)
                        probeScores[p] = if ((expPol >= 0 && signedSc > 0f) || (expPol < 0 && signedSc < 0f)) {
                            abs(signedSc).toDouble()
                        } else {
                            0.0
                        }
                    }
                    probeScores.sort()
                    var sumTop = 0.0
                    for (k in (probeScores.size - topK) until probeScores.size) sumTop += probeScores[k]
                    if (sumTop > localBestObj) {
                        localBestObj = sumTop
                        localBestDx = dx.toDouble()
                    }
                }
                rowBestObj[dyIdx] = localBestObj
                rowBestDx[dyIdx] = localBestDx
            }
        }

        var bestDx = 0.0
        var bestDy = 0.0
        var bestCoarseObj = Double.NEGATIVE_INFINITY
        for (dyIdx in dyValues.indices) {
            if (rowBestObj[dyIdx] > bestCoarseObj) {
                bestCoarseObj = rowBestObj[dyIdx]
                bestDx = rowBestDx[dyIdx]
                bestDy = dyValues[dyIdx].toDouble()
            }
        }
        if (bestCoarseObj < topK * 0.08) return null

        // 2. Parallel per-probe local search (+/-22px, step 2px) around (bestDx, bestDy) to absorb hand roll & zoom,
        //    followed by subpixel refinement + outlier-trimmed 6-DOF affine fit.
        val probeSteps = doubleArrayOf(0.55, 0.18, 0.05)
        val probeMatches = arrayOfNulls<DoubleArray>(probeCoords.size)
        Parallel.parallelRange(0, probeCoords.size, minChunkSize = 2) { s, e ->
            val sZx = FloatArray(12)
            val sZy = FloatArray(12)
            for (pIdx in s until e) {
                val (ai, aj) = probeCoords[pIdx]
                val jac = localNodeJacobian(refNodes, ai, aj, aCols, aRows, stepU, stepV) ?: continue
                val rn = refNodes[ai][aj]
                val expPol = spec.anchorPolarity(ai, aj)

                var bestOx = 0.0
                var bestOy = 0.0
                var bestProbeSc = -1f
                for (oy in -22..22 step 2) {
                    val cy = (rn.y + bestDy + oy) * invScale
                    for (ox in -22..22 step 2) {
                        val cx = (rn.x + bestDx + ox) * invScale
                        val signedSc = MicroAnchorDetector.evalAnchorScoreFast(coarseField, cx, cy, coarseRadius, sZx, sZy)
                        if ((expPol >= 0 && signedSc > 0f) || (expPol < 0 && signedSc < 0f)) {
                            val sc = abs(signedSc)
                            if (sc > bestProbeSc) {
                                bestProbeSc = sc
                                bestOx = ox.toDouble()
                                bestOy = oy.toDouble()
                            }
                        }
                    }
                }
                if (bestProbeSc < 0.30f) continue

                val initX = rn.x + bestDx + bestOx
                val initY = rn.y + bestDy + bestOy
                val ref = MicroAnchorDetector.refineSubpixel(
                    field = baseField,
                    initialX = initX,
                    initialY = initY,
                    jux = jac[0],
                    juy = jac[1],
                    jvx = jac[2],
                    jvy = jac[3],
                    type = spec.type,
                    steps = probeSteps
                )
                val dispX = ref.x - initX
                val dispY = ref.y - initY
                if (ref.score >= 0.40 && ref.polarity == expPol &&
                    sqrt(dispX * dispX + dispY * dispY) <= 1.8 * estPitchPx
                ) {
                    probeMatches[pIdx] = doubleArrayOf(rn.x, rn.y, ref.x, ref.y)
                }
            }
        }
        val matchedPairs = ArrayList<DoubleArray>(probeCoords.size)
        for (m in probeMatches) if (m != null) matchedPairs.add(m)

        var affine = fit2DAffineFromPairs(matchedPairs, defaultDx = bestDx, defaultDy = bestDy)
        if (matchedPairs.size >= 6) {
            val inlierTolSq = max(2.5, 0.6 * estPitchPx).let { it * it }
            val inliers = matchedPairs.filter { p ->
                val dx = affine[0] * p[0] + affine[1] * p[1] + affine[2] - p[2]
                val dy = affine[3] * p[0] + affine[4] * p[1] + affine[5] - p[3]
                dx * dx + dy * dy <= inlierTolSq
            }
            if (inliers.size >= 4 && inliers.size < matchedPairs.size) {
                affine = fit2DAffineFromPairs(inliers, defaultDx = bestDx, defaultDy = bestDy)
            }
        }

        // 4. Directly refine all lattice anchors around affine-warped reference positions in parallel.
        val nodes = Array(aCols) { ai ->
            Array(aRows) { aj ->
                MeshNode(ai, aj, 0.0, 0.0, detected = false, score = 0.0, polarity = spec.anchorPolarity(ai, aj))
            }
        }
        val detectedFlags = Array(aCols) { BooleanArray(aRows) }
        val maxLocalDispSq = (1.5 * estPitchPx).let { it * it }
        val totalAnchors = aCols * aRows
        val imgMaxX = linearImage.width - 2.0
        val imgMaxY = linearImage.height - 2.0
        val a0 = affine[0]; val a1 = affine[1]; val a2 = affine[2]
        val a3 = affine[3]; val a4 = affine[4]; val a5 = affine[5]

        Parallel.parallelFor(totalAnchors, minChunkSize = 16) { flatIdx ->
            val ai = flatIdx / aRows
            val aj = flatIdx % aRows
            val jac = localNodeJacobian(refNodes, ai, aj, aCols, aRows, stepU, stepV) ?: return@parallelFor
            val rn = refNodes[ai][aj]
            val expPol = spec.anchorPolarity(ai, aj)
            val predX = a0 * rn.x + a1 * rn.y + a2
            val predY = a3 * rn.x + a4 * rn.y + a5
            if (predX < 1.0 || predY < 1.0 || predX > imgMaxX || predY > imgMaxY) {
                return@parallelFor
            }
            val ref = MicroAnchorDetector.refineSubpixel(
                field = baseField,
                initialX = predX,
                initialY = predY,
                jux = jac[0],
                juy = jac[1],
                jvx = jac[2],
                jvy = jac[3],
                type = spec.type
            )
            val dx = ref.x - predX
            val dy = ref.y - predY
            if (ref.score >= 0.30 && ref.polarity == expPol && dx * dx + dy * dy <= maxLocalDispSq) {
                nodes[ai][aj] = MeshNode(ai, aj, ref.x, ref.y, detected = true, score = ref.score, polarity = ref.polarity)
                detectedFlags[ai][aj] = true
            }
        }

        var detectedCount = 0
        for (ai in 0 until aCols) {
            for (aj in 0 until aRows) {
                if (detectedFlags[ai][aj]) detectedCount++
            }
        }

        val minTracked = max(6, (refMesh.detectedCount * 0.70).toInt())
        if (detectedCount < minTracked) return null

        interpolateMissingNodes(nodes, detectedFlags, aCols, aRows)
        val mesh = AlignedMesh(
            spec = spec,
            nodes = nodes,
            rotationQuarterTurns = refMesh.rotationQuarterTurns,
            detectedCount = detectedCount,
            totalCount = spec.totalAnchors
        )
        return AlignmentAttempt(
            mesh = mesh,
            failureStage = null,
            rawCandidateCount = probeCoords.size,
            clusteredCandidateCount = matchedPairs.size,
            dominantPhaseDeg = null,
            medianRadiusPx = estPitchPx * 0.88,
            placedNodeCount = detectedCount,
            elapsedMs = (System.nanoTime() - t0) / 1_000_000L
        )
    }

    private fun fit2DAffineFromPairs(
        pairs: List<DoubleArray>,
        defaultDx: Double,
        defaultDy: Double
    ): DoubleArray {
        val identity = doubleArrayOf(1.0, 0.0, defaultDx, 0.0, 1.0, defaultDy)
        if (pairs.size < 4) return identity
        val a = Array(3) { DoubleArray(3) }
        val rhsX = DoubleArray(3)
        val rhsY = DoubleArray(3)
        for (p in pairs) {
            val x0 = p[0]; val y0 = p[1]; val x1 = p[2]; val y1 = p[3]
            val v = doubleArrayOf(x0, y0, 1.0)
            for (r in 0 until 3) {
                for (c in 0 until 3) a[r][c] += v[r] * v[c]
                rhsX[r] += v[r] * x1
                rhsY[r] += v[r] * y1
            }
        }
        val lam = 1e-4
        a[0][0] += lam; a[1][1] += lam; a[2][2] += lam
        rhsX[0] += lam; rhsX[2] += lam * defaultDx
        rhsY[1] += lam; rhsY[2] += lam * defaultDy

        val aug = Array(3) { r -> doubleArrayOf(a[r][0], a[r][1], a[r][2], rhsX[r], rhsY[r]) }
        for (col in 0 until 3) {
            var piv = col
            for (r in col + 1 until 3) if (abs(aug[r][col]) > abs(aug[piv][col])) piv = r
            val tmp = aug[col]; aug[col] = aug[piv]; aug[piv] = tmp
            val diag = aug[col][col]
            if (abs(diag) < 1e-12) return identity
            val inv = 1.0 / diag
            for (c in col until 5) aug[col][c] *= inv
            for (r in 0 until 3) {
                if (r == col) continue
                val f = aug[r][col]
                for (c in col until 5) aug[r][c] -= f * aug[col][c]
            }
        }
        return doubleArrayOf(aug[0][3], aug[1][3], aug[2][3], aug[0][4], aug[1][4], aug[2][4])
    }

    private fun refineDetectedNodesStage2(
        field: ChromaticField,
        spec: GridSpec,
        nodes: Array<Array<MeshNode>>,
        detectedFlags: Array<BooleanArray>
    ) {
        val stepU = spec.tileStepCols.toDouble()
        val stepV = spec.tileStepRows.toDouble() * spec.rowScale
        val aCols = spec.anchorCols
        val aRows = spec.anchorRows
        val origNodes = Array(aCols) { ai -> nodes[ai].copyOf() }

        Parallel.parallelFor(aCols * aRows, minChunkSize = 16) { flatIdx ->
            val ai = flatIdx / aRows
            val aj = flatIdx % aRows
            if (!detectedFlags[ai][aj]) return@parallelFor
            val cur = origNodes[ai][aj]
            val jac = localNodeJacobian(origNodes, ai, aj, aCols, aRows, stepU, stepV)
                ?: return@parallelFor

            val refined = MicroAnchorDetector.refineSubpixel(
                field = field,
                initialX = cur.x,
                initialY = cur.y,
                jux = jac[0],
                juy = jac[1],
                jvx = jac[2],
                jvy = jac[3],
                type = spec.type
            )
            if (refined.score >= 0.30) {
                nodes[ai][aj] = MeshNode(
                    ai = ai,
                    aj = aj,
                    x = refined.x,
                    y = refined.y,
                    detected = true,
                    score = refined.score,
                    polarity = refined.polarity
                )
            }
        }
    }

    private fun candidateWeight(score: Double): Double {
        val margin = (score - 0.35).coerceAtLeast(0.01)
        return margin * margin * margin
    }

    private fun clusterByPhaseAndScale(
        candidates: List<AnchorCandidate>,
        targetAnchorHint: Int
    ): ClusterResult {
        val kSeed = min(candidates.size, max(16, targetAnchorHint))
        val strong = candidates.take(kSeed)

        val bins = 24
        val hist = DoubleArray(bins)
        for (c in strong) {
            val normPhase = ((c.vortexPhase % (2.0 * PI)) + 2.0 * PI) % (2.0 * PI)
            val b = ((normPhase / (2.0 * PI)) * bins).toInt().coerceIn(0, bins - 1)
            hist[b] += candidateWeight(c.score)
        }
        val smoothHist = DoubleArray(bins) { b ->
            0.25 * hist[(b - 1 + bins) % bins] + 0.5 * hist[b] + 0.25 * hist[(b + 1) % bins]
        }
        var bestBin = 0
        for (b in 1 until bins) {
            if (smoothHist[b] > smoothHist[bestBin]) bestBin = b
        }
        val approxPhase = (bestBin + 0.5) * (2.0 * PI / bins)

        // Weighted circular mean around approxPhase using strong anchors.
        var sumC = 0.0
        var sumS = 0.0
        val phaseTol = Math.toRadians(35.0)
        for (c in strong) {
            if (abs(angleDiff(c.vortexPhase, approxPhase)) <= phaseTol) {
                val w = candidateWeight(c.score)
                sumC += w * cos(c.vortexPhase)
                sumS += w * sin(c.vortexPhase)
            }
        }
        val dominantPhase = if (sumC != 0.0 || sumS != 0.0) atan2(sumS, sumC) else approxPhase
        val dominantPhaseDeg = Math.toDegrees(dominantPhase)

        val phaseFiltered = candidates.filter { abs(angleDiff(it.vortexPhase, dominantPhase)) <= phaseTol }
        if (phaseFiltered.size < 4) {
            return ClusterResult(candidates, dominantPhaseDeg, null, phaseFiltered)
        }

        return clusterScaleFromPhaseFiltered(phaseFiltered, dominantPhaseDeg, targetAnchorHint)
    }

    private fun clusterScaleFromPhaseFiltered(
        phaseFiltered: List<AnchorCandidate>,
        dominantPhaseDeg: Double?,
        targetAnchorHint: Int
    ): ClusterResult {
        val scaleCount = min(phaseFiltered.size, max(20, targetAnchorHint))
        val logMin = ln(1.2)
        val binWidth = 0.25
        val numBins = 18
        val logHist = DoubleArray(numBins)

        for (i in 0 until scaleCount) {
            val c = phaseFiltered[i]
            val lr = ln(c.radiusPx.coerceAtLeast(1.2))
            val b = ((lr - logMin) / binWidth).toInt().coerceIn(0, numBins - 1)
            logHist[b] += candidateWeight(c.score)
        }

        val smoothLog = DoubleArray(numBins) { b ->
            val left = if (b > 0) logHist[b - 1] else 0.0
            val right = if (b + 1 < numBins) logHist[b + 1] else 0.0
            0.25 * left + 0.5 * logHist[b] + 0.25 * right
        }
        var bestLogBin = 0
        for (b in 1 until numBins) {
            if (smoothLog[b] > smoothLog[bestLogBin]) bestLogBin = b
        }
        val approxLogR = logMin + (bestLogBin + 0.5) * binWidth

        var logSum = 0.0
        var wSum = 0.0
        for (i in 0 until scaleCount) {
            val c = phaseFiltered[i]
            val lr = ln(c.radiusPx.coerceAtLeast(1.2))
            if (abs(lr - approxLogR) <= 0.65) {
                val w = candidateWeight(c.score)
                logSum += w * lr
                wSum += w
            }
        }
        val dominantRadius = kotlin.math.exp(if (wSum > 0.0) logSum / wSum else approxLogR)

        val phaseAndScale = phaseFiltered.filter {
            it.radiusPx >= dominantRadius * 0.45 && it.radiusPx <= dominantRadius * 2.4
        }
        val chosen = if (phaseAndScale.size >= 4) phaseAndScale else phaseFiltered
        return ClusterResult(chosen, dominantPhaseDeg, dominantRadius, phaseFiltered)
    }

    private fun discoverBasis(
        candidates: List<AnchorCandidate>,
        limitHint: Int,
        minLen: Double,
        maxLen: Double,
        expectedAspect: Double,
        dominantPhaseDeg: Double? = null
    ): BasisSeed? {
        val n = candidates.size
        val maxScore = candidates.maxOf { it.score }
        val limit = min(n, limitHint)
        val strongIndices = (0 until limit).filter { candidates[it].score >= maxScore * 0.55 }.let {
            if (it.size >= 8) it else (0 until min(30, n)).toList()
        }
        val strongCount = strongIndices.size
        val strongX = DoubleArray(strongCount) { k -> candidates[strongIndices[k]].x }
        val strongY = DoubleArray(strongCount) { k -> candidates[strongIndices[k]].y }
        val strongScore = DoubleArray(strongCount) { k -> candidates[strongIndices[k]].score }

        var bestSeed: BasisSeed? = null
        val seedLimit = min(25, strongCount)

        for (si in 0 until seedLimit) {
            val i = strongIndices[si]
            val c = candidates[i]
            val neighbors = strongIndices.asSequence()
                .filter { it != i }
                .map { j ->
                    val dx = candidates[j].x - c.x
                    val dy = candidates[j].y - c.y
                    j to sqrt(dx * dx + dy * dy)
                }
                .filter { it.second in minLen..maxLen }
                .sortedBy { it.second }
                .take(20)
                .map { it.first }
                .toList()
            if (neighbors.size < 2) continue

            for (idxA in neighbors) {
                val ax = candidates[idxA].x - c.x
                val ay = candidates[idxA].y - c.y
                val lenA = sqrt(ax * ax + ay * ay)
                for (idxB in neighbors) {
                    if (idxB == idxA) continue
                    val bx = candidates[idxB].x - c.x
                    val by = candidates[idxB].y - c.y
                    val cross = ax * by - ay * bx
                    if (cross <= 0.0) continue // Enforce right-handed basis

                    val lenB = sqrt(bx * bx + by * by)
                    val cosTheta = (ax * bx + ay * by) / (lenA * lenB + 1e-9)
                    val angle = kotlin.math.acos(cosTheta.coerceIn(-1.0, 1.0))
                    if (angle < Math.toRadians(55.0) || angle > Math.toRadians(125.0)) continue

                    val ratio = lenB / (lenA + 1e-9)
                    val minRatio = if (abs(expectedAspect - 1.0) < 1e-3) 0.63 else min(expectedAspect, 1.0 / expectedAspect) * 0.65
                    val maxRatio = if (abs(expectedAspect - 1.0) < 1e-3) 1.59 else max(expectedAspect, 1.0 / expectedAspect) * 1.54
                    if (ratio < minRatio || ratio > maxRatio) continue

                    // Score over a 5x5 local lattice (-2..2, -2..2) against strong anchors.
                    var matches = 0
                    var scoreSum = 0.0
                    var errSum = 0.0
                    val tol = 0.26 * min(lenA, lenB)
                    val tolSq = tol * tol
                    for (oi in -2..2) {
                        for (oj in -2..2) {
                            if (oi == 0 && oj == 0) continue
                            val px = c.x + oi * ax + oj * bx
                            val py = c.y + oi * ay + oj * by
                            var minDistSq = Double.POSITIVE_INFINITY
                            var bestMatchScore = 0.0
                            for (k in 0 until strongCount) {
                                val dx = strongX[k] - px
                                if (abs(dx) > tol) continue
                                val dy = strongY[k] - py
                                if (abs(dy) > tol) continue
                                val dSq = dx * dx + dy * dy
                                if (dSq < minDistSq) {
                                    minDistSq = dSq
                                    bestMatchScore = strongScore[k]
                                }
                            }
                            if (minDistSq <= tolSq) {
                                matches++
                                scoreSum += bestMatchScore
                                errSum += sqrt(minDistSq) / (tol + 1e-9)
                            }
                        }
                    }

                    if (matches < 3) continue

                    // Reject 2x multiples and diagonal bases: true fundamental tile basis
                    // has no strong anchors at half-integer offsets. Single weak noise hits
                    // on small grids are only lightly penalized so they cannot override the true basis.
                    val halfOffsets = arrayOf(
                        doubleArrayOf(0.5, 0.0),
                        doubleArrayOf(-0.5, 0.0),
                        doubleArrayOf(0.0, 0.5),
                        doubleArrayOf(0.0, -0.5),
                        doubleArrayOf(0.5, 0.5),
                        doubleArrayOf(0.5, -0.5)
                    )
                    var halfHits = 0
                    var halfHitScoreSum = 0.0
                    val halfTol = 0.18 * min(lenA, lenB)
                    val halfTolSq = halfTol * halfTol
                    for (ho in halfOffsets) {
                        val hx = c.x + ho[0] * ax + ho[1] * bx
                        val hy = c.y + ho[0] * ay + ho[1] * by
                        var bestHalfScore = -1.0
                        for (k in 0 until strongCount) {
                            val dx = strongX[k] - hx
                            if (abs(dx) > halfTol) continue
                            val dy = strongY[k] - hy
                            if (abs(dy) > halfTol) continue
                            if (dx * dx + dy * dy <= halfTolSq && strongScore[k] > bestHalfScore) {
                                bestHalfScore = strongScore[k]
                            }
                        }
                        if (bestHalfScore >= 0.0) {
                            halfHits++
                            halfHitScoreSum += bestHalfScore
                        }
                    }
                    val halfPenalty = if (halfHits >= 2) 6.0 * halfHits else 0.8 * halfHitScoreSum

                    val phasePenalty = if (dominantPhaseDeg != null) {
                        val expectedAxis = -Math.toRadians(dominantPhaseDeg)
                        val rawA = abs(angleDiff(atan2(ay, ax), expectedAxis)) % (PI / 2.0)
                        val modA = min(rawA, (PI / 2.0) - rawA)
                        val rawB = abs(angleDiff(atan2(by, bx), expectedAxis)) % (PI / 2.0)
                        val modB = min(rawB, (PI / 2.0) - rawB)
                        0.75 * ((modA + modB) / (PI / 4.0))
                    } else {
                        0.0
                    }

                    val excessAspect = (abs(ln(ratio)) - 0.16).coerceAtLeast(0.0)
                    val basisScore = scoreSum + c.score - 0.12 * errSum - 0.18 * (lenA + lenB) / minLen - halfPenalty - phasePenalty - 1.2 * excessAspect
                    if (bestSeed == null || basisScore > bestSeed.score) {
                        bestSeed = BasisSeed(i, ax, ay, bx, by, basisScore)
                    }
                }
            }
        }
        return bestSeed
    }

    private data class NodePrediction(val point: Point2D, val spacing: Double, val strong: Boolean)

    private fun growMeshWavefront(
        candidates: List<AnchorCandidate>,
        basis: BasisSeed,
        maxSpan: Int
    ): Map<Pair<Int, Int>, Int> {
        val placed = HashMap<Pair<Int, Int>, Int>()
        val used = BooleanArray(candidates.size)
        val maxScore = candidates.maxOf { it.score }
        val minGrowthScore = max(0.38, maxScore * 0.42)

        var minI = 0
        var maxI = 0
        var minJ = 0
        var maxJ = 0

        fun withinSpan(ti: Int, tj: Int): Boolean {
            val nMinI = min(minI, ti)
            val nMaxI = max(maxI, ti)
            val nMinJ = min(minJ, tj)
            val nMaxJ = max(maxJ, tj)
            return (nMaxI - nMinI + 1) <= maxSpan && (nMaxJ - nMinJ + 1) <= maxSpan
        }

        fun placeNode(coord: Pair<Int, Int>, candIdx: Int) {
            placed[coord] = candIdx
            used[candIdx] = true
            minI = min(minI, coord.first)
            maxI = max(maxI, coord.first)
            minJ = min(minJ, coord.second)
            maxJ = max(maxJ, coord.second)
        }

        placeNode(0 to 0, basis.seedIdx)

        // Seed immediate 3x3 neighborhood first using initial basis.
        val seedCand = candidates[basis.seedIdx]
        val initTol = 0.28 * min(hypot(basis.vxX, basis.vxY), hypot(basis.vyX, basis.vyY))
        for (oi in -1..1) {
            for (oj in -1..1) {
                if (oi == 0 && oj == 0) continue
                val px = seedCand.x + oi * basis.vxX + oj * basis.vyX
                val py = seedCand.y + oi * basis.vxY + oj * basis.vyY
                val match = findBestCandidate(candidates, used, px, py, initTol, minGrowthScore)
                if (match >= 0) {
                    placeNode(oi to oj, match)
                }
            }
        }

        fun predictNode(ti: Int, tj: Int): NodePrediction? {
            // 1. 3-corner parallelogram predictions.
            var sumX = 0.0
            var sumY = 0.0
            var count = 0
            val corners = arrayOf(
                intArrayOf(-1, -1),
                intArrayOf(+1, -1),
                intArrayOf(-1, +1),
                intArrayOf(+1, +1)
            )
            for (c in corners) {
                val di = c[0]
                val dj = c[1]
                val a = placed[(ti + di) to tj]
                val b = placed[ti to (tj + dj)]
                val d = placed[(ti + di) to (tj + dj)]
                if (a != null && b != null && d != null) {
                    sumX += candidates[a].x + candidates[b].x - candidates[d].x
                    sumY += candidates[a].y + candidates[b].y - candidates[d].y
                    count++
                }
            }
            if (count > 0) {
                val locS = estimateLocalSpacing(placed, candidates, ti, tj, basis)
                return NodePrediction(Point2D(sumX / count, sumY / count), locS, strong = true)
            }

            // 2. 2-point linear extrapolation along i or j.
            val dirs = arrayOf(
                intArrayOf(-1, 0),
                intArrayOf(+1, 0),
                intArrayOf(0, -1),
                intArrayOf(0, +1)
            )
            for (dir in dirs) {
                val n1 = placed[(ti + dir[0]) to (tj + dir[1])]
                val n2 = placed[(ti + 2 * dir[0]) to (tj + 2 * dir[1])]
                if (n1 != null && n2 != null) {
                    sumX += 2.0 * candidates[n1].x - candidates[n2].x
                    sumY += 2.0 * candidates[n1].y - candidates[n2].y
                    count++
                }
            }
            if (count > 0) {
                val locS = estimateLocalSpacing(placed, candidates, ti, tj, basis)
                return NodePrediction(Point2D(sumX / count, sumY / count), locS, strong = true)
            }

            // 3. 1-neighbor step using local average step vector.
            val (stepIx, stepIy, stepJx, stepJy) = estimateLocalBasisVectors(placed, candidates, ti, tj, basis)
            for (dir in dirs) {
                val nb = placed[(ti + dir[0]) to (tj + dir[1])] ?: continue
                val stepX = if (dir[0] != 0) -dir[0] * stepIx else -dir[1] * stepJx
                val stepY = if (dir[0] != 0) -dir[0] * stepIy else -dir[1] * stepJy
                sumX += candidates[nb].x + stepX
                sumY += candidates[nb].y + stepY
                count++
            }
            if (count > 0) {
                val locS = min(hypot(stepIx, stepIy), hypot(stepJx, stepJy))
                return NodePrediction(Point2D(sumX / count, sumY / count), locS, strong = false)
            }
            return null
        }

        // Wavefront expansion + 2-step gap bridging passes.
        val dirs4 = arrayOf(intArrayOf(1, 0), intArrayOf(-1, 0), intArrayOf(0, 1), intArrayOf(0, -1))
        for (pass in 0 until 3) {
            var changed = true
            while (changed) {
                changed = false
                // Collect all frontier coords adjacent to placed nodes, ranked by support count.
                val frontierCounts = HashMap<Pair<Int, Int>, Int>()
                for ((coord, _) in placed) {
                    for (d in dirs4) {
                        val nb = (coord.first + d[0]) to (coord.second + d[1])
                        if (!placed.containsKey(nb) && withinSpan(nb.first, nb.second)) {
                            frontierCounts[nb] = (frontierCounts[nb] ?: 0) + 1
                        }
                    }
                }
                val sortedFrontier = frontierCounts.entries.sortedByDescending { it.value }
                for (entry in sortedFrontier) {
                    val target = entry.key
                    if (placed.containsKey(target) || !withinSpan(target.first, target.second)) continue
                    val pred = predictNode(target.first, target.second) ?: continue
                    val tol = (if (pred.strong) 0.28 else 0.34) * pred.spacing
                    val match = findBestCandidate(candidates, used, pred.point.x, pred.point.y, tol, minGrowthScore)
                    if (match >= 0) {
                        placeNode(target, match)
                        changed = true
                    }
                }
            }

            // 2-step gap bridging across 1-missing-anchor holes (e.g. glare).
            val gapTargets = HashSet<Pair<Int, Int>>()
            for ((coord, _) in placed) {
                for (d in dirs4) {
                    val mid = (coord.first + d[0]) to (coord.second + d[1])
                    val far = (coord.first + 2 * d[0]) to (coord.second + 2 * d[1])
                    if (!placed.containsKey(mid) && !placed.containsKey(far) && withinSpan(far.first, far.second)) {
                        gapTargets.add(far)
                    }
                }
            }
            var bridged = false
            for (target in gapTargets) {
                if (placed.containsKey(target) || !withinSpan(target.first, target.second)) continue
                val ti = target.first
                val tj = target.second
                val (stepIx, stepIy, stepJx, stepJy) = estimateLocalBasisVectors(placed, candidates, ti, tj, basis)
                var sx = 0.0
                var sy = 0.0
                var cnt = 0
                for (d in dirs4) {
                    val src = placed[(ti + 2 * d[0]) to (tj + 2 * d[1])] ?: continue
                    val prev = placed[(ti + 3 * d[0]) to (tj + 3 * d[1])]
                    if (prev != null) {
                        sx += 3.0 * candidates[src].x - 2.0 * candidates[prev].x
                        sy += 3.0 * candidates[src].y - 2.0 * candidates[prev].y
                    } else {
                        val stepX = if (d[0] != 0) -2.0 * d[0] * stepIx else -2.0 * d[1] * stepJx
                        val stepY = if (d[0] != 0) -2.0 * d[0] * stepIy else -2.0 * d[1] * stepJy
                        sx += candidates[src].x + stepX
                        sy += candidates[src].y + stepY
                    }
                    cnt++
                }
                if (cnt == 0) continue
                val locS = min(hypot(stepIx, stepIy), hypot(stepJx, stepJy))
                val match = findBestCandidate(candidates, used, sx / cnt, sy / cnt, 0.34 * locS, minGrowthScore)
                if (match >= 0) {
                    placeNode(target, match)
                    bridged = true
                }
            }
            if (!bridged) break
        }
        return placed
    }

    private fun estimateLocalSpacing(
        placed: Map<Pair<Int, Int>, Int>,
        candidates: List<AnchorCandidate>,
        ti: Int,
        tj: Int,
        basis: BasisSeed
    ): Double {
        val (ix, iy, jx, jy) = estimateLocalBasisVectors(placed, candidates, ti, tj, basis)
        return min(hypot(ix, iy), hypot(jx, jy))
    }

    private data class BasisVecs(val ix: Double, val iy: Double, val jx: Double, val jy: Double)

    private fun estimateLocalBasisVectors(
        placed: Map<Pair<Int, Int>, Int>,
        candidates: List<AnchorCandidate>,
        ti: Int,
        tj: Int,
        basis: BasisSeed
    ): BasisVecs {
        var sumIx = 0.0
        var sumIy = 0.0
        var cntI = 0
        var sumJx = 0.0
        var sumJy = 0.0
        var cntJ = 0

        for (dj in -2..2) {
            for (di in -2..2) {
                val ci = ti + di
                val cj = tj + dj
                val p0 = placed[ci to cj] ?: continue
                val pRight = placed[(ci + 1) to cj]
                if (pRight != null) {
                    sumIx += candidates[pRight].x - candidates[p0].x
                    sumIy += candidates[pRight].y - candidates[p0].y
                    cntI++
                }
                val pDown = placed[ci to (cj + 1)]
                if (pDown != null) {
                    sumJx += candidates[pDown].x - candidates[p0].x
                    sumJy += candidates[pDown].y - candidates[p0].y
                    cntJ++
                }
            }
        }
        val ix = if (cntI > 0) sumIx / cntI else basis.vxX
        val iy = if (cntI > 0) sumIy / cntI else basis.vxY
        val jx = if (cntJ > 0) sumJx / cntJ else basis.vyX
        val jy = if (cntJ > 0) sumJy / cntJ else basis.vyY
        return BasisVecs(ix, iy, jx, jy)
    }

    private fun findBestCandidate(
        candidates: List<AnchorCandidate>,
        used: BooleanArray,
        px: Double,
        py: Double,
        tol: Double,
        minScore: Double
    ): Int {
        var bestIdx = -1
        var bestObj = Double.NEGATIVE_INFINITY
        val tolSq = tol * tol
        val invTol = 1.0 / (tol + 1e-9)
        for (k in candidates.indices) {
            if (used[k]) continue
            val c = candidates[k]
            if (c.score < minScore) continue
            val dx = c.x - px
            if (abs(dx) > tol) continue
            val dy = c.y - py
            if (abs(dy) > tol) continue
            val dSq = dx * dx + dy * dy
            if (dSq <= tolSq) {
                val distNorm = sqrt(dSq) * invTol
                val obj = c.score - 0.65 * distNorm
                if (obj > bestObj) {
                    bestObj = obj
                    bestIdx = k
                }
            }
        }
        return bestIdx
    }

    private data class LockResult(
        val rot: Int,
        val grid: Array<Array<MeshNode?>>
    )

    private fun lockOrientationAndOrigin(
        placed: Map<Pair<Int, Int>, Int>,
        candidates: List<AnchorCandidate>,
        spec: GridSpec
    ): LockResult? {
        var bestScore = Double.NEGATIVE_INFINITY
        var bestInBounds = -1
        var bestRot = 0
        var bestOffI = 0
        var bestOffJ = 0

        for (rot in 0 until 4) {
            var minRi = Int.MAX_VALUE
            var maxRi = Int.MIN_VALUE
            var minRj = Int.MAX_VALUE
            var maxRj = Int.MIN_VALUE

            val rotated = ArrayList<Triple<Int, Int, AnchorCandidate>>(placed.size)
            for ((coord, candIdx) in placed) {
                val pi = coord.first
                val pj = coord.second
                val (ri, rj) = rotateCoord(pi, pj, rot)
                if (ri < minRi) minRi = ri
                if (ri > maxRi) maxRi = ri
                if (rj < minRj) minRj = rj
                if (rj > maxRj) maxRj = rj
                rotated.add(Triple(ri, rj, candidates[candIdx]))
            }

            val offIMin = -minRi - 2
            val offIMax = spec.anchorCols - 1 - maxRi + 2
            val offJMin = -minRj - 2
            val offJMax = spec.anchorRows - 1 - maxRj + 2

            for (offI in offIMin..offIMax) {
                for (offJ in offJMin..offJMax) {
                    var score = 0.0
                    var inBounds = 0
                    for ((ri, rj, cand) in rotated) {
                        val ai = ri + offI
                        val aj = rj + offJ
                        if (ai in 0 until spec.anchorCols && aj in 0 until spec.anchorRows) {
                            inBounds++
                            score += if (cand.polarity == spec.anchorPolarity(ai, aj)) 1.0 else -1.0
                        } else {
                            score -= 0.5
                        }
                    }
                    if (score > bestScore || (score == bestScore && inBounds > bestInBounds)) {
                        bestScore = score
                        bestInBounds = inBounds
                        bestRot = rot
                        bestOffI = offI
                        bestOffJ = offJ
                    }
                }
            }
        }

        if (bestInBounds < 4) return null

        val grid = Array(spec.anchorCols) { arrayOfNulls<MeshNode>(spec.anchorRows) }
        for ((coord, candIdx) in placed) {
            val (ri, rj) = rotateCoord(coord.first, coord.second, bestRot)
            val ai = ri + bestOffI
            val aj = rj + bestOffJ
            if (ai in 0 until spec.anchorCols && aj in 0 until spec.anchorRows) {
                val c = candidates[candIdx]
                val existing = grid[ai][aj]
                if (existing == null || c.score > existing.score) {
                    grid[ai][aj] = MeshNode(
                        ai = ai,
                        aj = aj,
                        x = c.x,
                        y = c.y,
                        detected = true,
                        score = c.score,
                        polarity = c.polarity
                    )
                }
            }
        }
        return LockResult(bestRot, grid)
    }

    private fun lockOrientationAndOriginAuto(
        placed: Map<Pair<Int, Int>, Int>,
        candidates: List<AnchorCandidate>,
        polaritySeed: Long
    ): LockResult? {
        var bestScore = Double.NEGATIVE_INFINITY
        var bestMatches = 0
        var bestInBounds = -1
        var bestRot = 0
        var bestOffI = 0
        var bestOffJ = 0
        var bestMaxAi = 0
        var bestMaxAj = 0

        for (rot in 0 until 4) {
            var minRi = Int.MAX_VALUE
            var maxRi = Int.MIN_VALUE
            var minRj = Int.MAX_VALUE
            var maxRj = Int.MIN_VALUE

            val rotated = ArrayList<Triple<Int, Int, AnchorCandidate>>(placed.size)
            for ((coord, candIdx) in placed) {
                val (ri, rj) = rotateCoord(coord.first, coord.second, rot)
                if (ri < minRi) minRi = ri
                if (ri > maxRi) maxRi = ri
                if (rj < minRj) minRj = rj
                if (rj > maxRj) maxRj = rj
                rotated.add(Triple(ri, rj, candidates[candIdx]))
            }

            // Since QR-style corner outliers may be missed under heavy glare, test shifts 0..2 from min.
            for (dOffI in 0..2) {
                val offI = -minRi + dOffI
                for (dOffJ in 0..2) {
                    val offJ = -minRj + dOffJ
                    var score = 0.0
                    var matches = 0
                    var inBounds = 0
                    for ((ri, rj, cand) in rotated) {
                        val ai = ri + offI
                        val aj = rj + offJ
                        if (ai >= 0 && aj >= 0) {
                            inBounds++
                            if (cand.polarity == GridSpec.anchorPolarityFor(ai, aj, polaritySeed)) {
                                matches++
                                score += 1.0
                            } else {
                                score -= 1.0
                            }
                        } else {
                            score -= 0.5
                        }
                    }
                    // Prefer minimal shift when score is tied so intact grids anchor at (0,0).
                    val tieScore = score - 0.05 * (dOffI + dOffJ)
                    if (tieScore > bestScore || (tieScore == bestScore && inBounds > bestInBounds)) {
                        bestScore = tieScore
                        bestMatches = matches
                        bestInBounds = inBounds
                        bestRot = rot
                        bestOffI = offI
                        bestOffJ = offJ
                        bestMaxAi = maxRi + offI
                        bestMaxAj = maxRj + offJ
                    }
                }
            }
        }

        if (bestInBounds < 6) return null
        val matchRate = bestMatches.toDouble() / bestInBounds.toDouble()
        if (matchRate < 0.85) return null

        val estCols = max(bestMaxAi + 1, 3)
        val estRows = max(bestMaxAj + 1, 3)
        val grid = Array(estCols) { arrayOfNulls<MeshNode>(estRows) }
        for ((coord, candIdx) in placed) {
            val (ri, rj) = rotateCoord(coord.first, coord.second, bestRot)
            val ai = ri + bestOffI
            val aj = rj + bestOffJ
            if (ai in 0 until estCols && aj in 0 until estRows) {
                val c = candidates[candIdx]
                val existing = grid[ai][aj]
                if (existing == null || c.score > existing.score) {
                    grid[ai][aj] = MeshNode(
                        ai = ai,
                        aj = aj,
                        x = c.x,
                        y = c.y,
                        detected = true,
                        score = c.score,
                        polarity = c.polarity
                    )
                }
            }
        }
        return LockResult(bestRot, grid)
    }

    private fun interpolateMissingNodes(
        nodes: Array<Array<MeshNode>>,
        detected: Array<BooleanArray>,
        cols: Int,
        rows: Int
    ) {
        val filled = Array(cols) { ai -> BooleanArray(rows) { aj -> detected[ai][aj] } }
        val corners = arrayOf(intArrayOf(-1, -1), intArrayOf(+1, -1), intArrayOf(-1, +1), intArrayOf(+1, +1))

        while (true) {
            var remaining = 0
            var anyFilled = false

            // Pass A: Parallelogram and symmetric midpoint interpolation.
            val updates = ArrayList<MeshNode>()
            for (ai in 0 until cols) {
                for (aj in 0 until rows) {
                    if (filled[ai][aj]) continue
                    remaining++
                    var sx = 0.0
                    var sy = 0.0
                    var cnt = 0

                    for (c in corners) {
                        val ni = ai + c[0]
                        val nj = aj + c[1]
                        if (ni in 0 until cols && nj in 0 until rows &&
                            filled[ni][aj] && filled[ai][nj] && filled[ni][nj]
                        ) {
                            sx += nodes[ni][aj].x + nodes[ai][nj].x - nodes[ni][nj].x
                            sy += nodes[ni][aj].y + nodes[ai][nj].y - nodes[ni][nj].y
                            cnt++
                        }
                    }

                    if (cnt == 0) {
                        if (ai - 1 >= 0 && ai + 1 < cols && filled[ai - 1][aj] && filled[ai + 1][aj]) {
                            sx += 0.5 * (nodes[ai - 1][aj].x + nodes[ai + 1][aj].x)
                            sy += 0.5 * (nodes[ai - 1][aj].y + nodes[ai + 1][aj].y)
                            cnt++
                        }
                        if (aj - 1 >= 0 && aj + 1 < rows && filled[ai][aj - 1] && filled[ai][aj + 1]) {
                            sx += 0.5 * (nodes[ai][aj - 1].x + nodes[ai][aj + 1].x)
                            sy += 0.5 * (nodes[ai][aj - 1].y + nodes[ai][aj + 1].y)
                            cnt++
                        }
                    }

                    if (cnt > 0) {
                        updates.add(
                            MeshNode(
                                ai = ai,
                                aj = aj,
                                x = sx / cnt,
                                y = sy / cnt,
                                detected = detected[ai][aj],
                                score = nodes[ai][aj].score,
                                polarity = nodes[ai][aj].polarity
                            )
                        )
                    }
                }
            }

            if (remaining == 0) break

            if (updates.isNotEmpty()) {
                for (u in updates) {
                    nodes[u.ai][u.aj] = u
                    filled[u.ai][u.aj] = true
                }
                anyFilled = true
            }

            if (!anyFilled) {
                // Pass B: 2-point linear extrapolation along row/col for missing border/corner nodes.
                val extrap = ArrayList<MeshNode>()
                val dirs = arrayOf(intArrayOf(-1, 0), intArrayOf(+1, 0), intArrayOf(0, -1), intArrayOf(0, +1))
                for (ai in 0 until cols) {
                    for (aj in 0 until rows) {
                        if (filled[ai][aj]) continue
                        var sx = 0.0
                        var sy = 0.0
                        var cnt = 0
                        for (d in dirs) {
                            val i1 = ai + d[0]
                            val j1 = aj + d[1]
                            val i2 = ai + 2 * d[0]
                            val j2 = aj + 2 * d[1]
                            if (i1 in 0 until cols && j1 in 0 until rows &&
                                i2 in 0 until cols && j2 in 0 until rows &&
                                filled[i1][j1] && filled[i2][j2]
                            ) {
                                sx += 2.0 * nodes[i1][j1].x - nodes[i2][j2].x
                                sy += 2.0 * nodes[i1][j1].y - nodes[i2][j2].y
                                cnt++
                            }
                        }
                        if (cnt > 0) {
                            extrap.add(
                                MeshNode(
                                    ai = ai,
                                    aj = aj,
                                    x = sx / cnt,
                                    y = sy / cnt,
                                    detected = detected[ai][aj],
                                    score = nodes[ai][aj].score,
                                    polarity = nodes[ai][aj].polarity
                                )
                            )
                        }
                    }
                }
                if (extrap.isEmpty()) break
                for (u in extrap) {
                    nodes[u.ai][u.aj] = u
                    filled[u.ai][u.aj] = true
                }
            }
        }
    }

    private fun rotateCoord(i: Int, j: Int, rot: Int): Pair<Int, Int> {
        return when (rot and 3) {
            0 -> i to j
            1 -> (-j) to i
            2 -> (-i) to (-j)
            else -> j to (-i)
        }
    }

    private fun angleDiff(a: Double, b: Double): Double {
        var d = (a - b) % (2.0 * PI)
        if (d > PI) d -= 2.0 * PI
        if (d < -PI) d += 2.0 * PI
        return d
    }
}
