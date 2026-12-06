package r3.quorum.core.calib

import r3.quorum.core.anchor.AlignedMesh
import r3.quorum.core.codec.BootstrapHeaderCodec
import r3.quorum.core.grid.MicroAnchorPattern
import r3.quorum.core.image.RgbImage
import r3.quorum.core.util.Parallel
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.sqrt

data class AffineColorTransform(
    val m: DoubleArray,
    val residualRmse: Double
) {
    init {
        require(m.size == 12 || m.size == 24) {
            "AffineColorTransform requires 12 (affine) or 24 (trilinear) elements, got ${m.size}"
        }
    }

    fun apply(r: Float, g: Float, b: Float, out: FloatArray) {
        val dr = r.toDouble()
        val dg = g.toDouble()
        val db = b.toDouble()
        if (m.size == 12) {
            out[0] = (m[0] * dr + m[1] * dg + m[2] * db + m[3]).toFloat()
            out[1] = (m[4] * dr + m[5] * dg + m[6] * db + m[7]).toFloat()
            out[2] = (m[8] * dr + m[9] * dg + m[10] * db + m[11]).toFloat()
        } else {
            val rg = dr * dg
            val rb = dr * db
            val gb = dg * db
            val rgb = rg * db
            for (ch in 0 until 3) {
                val off = ch * 8
                out[ch] = (
                    m[off] * dr + m[off + 1] * dg + m[off + 2] * db + m[off + 3] +
                        m[off + 4] * rg + m[off + 5] * rb + m[off + 6] * gb + m[off + 7] * rgb
                    ).toFloat()
            }
        }
    }
}

data class CalibratedGrid(
    val rgb: FloatArray,
    val meanAnchorRmse: Double,
    val estimatedSnrDb: Double,
    val transforms: Array<Array<AffineColorTransform>>,
    val affineBleedAlpha: Double = 0.0
)

object LocalColorCalibrator {

    private data class ColorPair(
        val obsR: Double,
        val obsG: Double,
        val obsB: Double,
        val trueR: Double,
        val trueG: Double,
        val trueB: Double
    )

    fun calibrate(
        linearImage: RgbImage,
        mesh: AlignedMesh,
        preSampledRgb: FloatArray? = null,
        inSrgbSpace: Boolean = false,
        useTrilinear: Boolean = true
    ): CalibratedGrid {
        val spec = mesh.spec
        val sampledLin = preSampledRgb ?: mesh.sampleCells(linearImage)
        val work = if (inSrgbSpace) {
            FloatArray(sampledLin.size) { i -> RgbImage.linearToSrgbExtended(sampledLin[i]) }
        } else {
            sampledLin
        }

        val anchorPairs = Array(spec.anchorCols) { ai ->
            Array(spec.anchorRows) { aj ->
                val list = ArrayList<ColorPair>(9)
                if (mesh.nodes[ai][aj].detected) {
                    val (ac, ar) = spec.anchorGridCell(ai, aj)
                    val pol = spec.anchorPolarity(ai, aj)
                    val pattern = MicroAnchorPattern.cellsForAnchor(spec.type, pol)
                    for (o in pattern) {
                        val c = ac + o.dCol
                        val r = ar + o.dRow
                        if (c !in 0 until spec.cols || r !in 0 until spec.rows) continue
                        val base = (r * spec.cols + c) * 3
                        val linR = sampledLin[base]
                        val linG = sampledLin[base + 1]
                        val linB = sampledLin[base + 2]
                        // Exclude glare-clipped cells (evaluated in linear space) unless true color itself is white.
                        val clipped = linR > 0.985f && linG > 0.985f && linB > 0.985f &&
                            (o.r + o.g + o.b) < 2.5f
                        if (!clipped) {
                            list.add(
                                ColorPair(
                                    work[base].toDouble(), work[base + 1].toDouble(), work[base + 2].toDouble(),
                                    o.r.toDouble(), o.g.toDouble(), o.b.toDouble()
                                )
                            )
                        }
                    }
                }
                list
            }
        }

        val allPairs = ArrayList<ColorPair>(spec.totalAnchors * 9)
        for (ai in 0 until spec.anchorCols) {
            for (aj in 0 until spec.anchorRows) {
                allPairs.addAll(anchorPairs[ai][aj])
            }
        }

        val identityAffine = doubleArrayOf(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0
        )
        val termCount = if (useTrilinear) 8 else 4
        val globalAffine = if (allPairs.size >= 6) {
            fitWeightedPoly(
                pairs = allPairs,
                weights = DoubleArray(allPairs.size) { 1.0 },
                termCount = 4,
                lambdaAffine = 1e-4,
                lambdaNonlin = 0.0,
                priorM = identityAffine
            )
        } else {
            AffineColorTransform(identityAffine, 0.5)
        }

        // Measure symmetric optical PSF bleed on anchor centers after linear 3x4 affine
        // before the 8-term trilinear fit absorbs center-vs-ring tone nonlinearity.
        val posBleed = ArrayList<Double>(spec.totalAnchors)
        val negBleed = ArrayList<Double>(spec.totalAnchors)
        val tmpCenter = FloatArray(3)
        for (ai in 0 until spec.anchorCols) {
            for (aj in 0 until spec.anchorRows) {
                if (!mesh.nodes[ai][aj].detected) continue
                val (ac, ar) = spec.anchorGridCell(ai, aj)
                if (ac !in 0 until spec.cols || ar !in 0 until spec.rows) continue
                val pol = spec.anchorPolarity(ai, aj)
                val base = (ar * spec.cols + ac) * 3
                val linR = sampledLin[base]
                val linG = sampledLin[base + 1]
                val linB = sampledLin[base + 2]
                if (pol <= 0 && linR > 0.985f && linG > 0.985f && linB > 0.985f) continue
                globalAffine.apply(work[base], work[base + 1], work[base + 2], tmpCenter)
                val rLin = if (inSrgbSpace) RgbImage.srgbToLinearExtended(tmpCenter[0]) else tmpCenter[0]
                val gLin = if (inSrgbSpace) RgbImage.srgbToLinearExtended(tmpCenter[1]) else tmpCenter[1]
                val bLin = if (inSrgbSpace) RgbImage.srgbToLinearExtended(tmpCenter[2]) else tmpCenter[2]
                val cObsLin = (rLin + gLin + bLin) / 3.0
                val cTrue = if (pol > 0) 1.0 else 0.0
                val est = (cObsLin - cTrue) / (0.5 - cTrue)
                if (pol > 0) posBleed.add(est) else negBleed.add(est)
            }
        }
        val affineBleedAlpha = when {
            posBleed.isNotEmpty() && negBleed.isNotEmpty() -> {
                posBleed.sort()
                negBleed.sort()
                kotlin.math.min(posBleed[posBleed.size / 2], negBleed[negBleed.size / 2]).coerceIn(0.0, 0.42)
            }
            posBleed.isNotEmpty() -> {
                posBleed.sort()
                posBleed[posBleed.size / 2].coerceIn(0.0, 0.42)
            }
            negBleed.isNotEmpty() -> {
                negBleed.sort()
                negBleed[negBleed.size / 2].coerceIn(0.0, 0.42)
            }
            else -> 0.0
        }

        val globalTransform = if (!useTrilinear) {
            globalAffine
        } else {
            val liftedPrior = DoubleArray(24)
            for (ch in 0 until 3) {
                for (k in 0 until 4) liftedPrior[ch * 8 + k] = globalAffine.m[ch * 4 + k]
            }
            if (allPairs.size >= 8) {
                fitWeightedPoly(
                    pairs = allPairs,
                    weights = DoubleArray(allPairs.size) { 1.0 },
                    termCount = 8,
                    lambdaAffine = 1e-4,
                    lambdaNonlin = 3e-3,
                    priorM = liftedPrior
                )
            } else {
                AffineColorTransform(liftedPrior, globalAffine.residualRmse)
            }
        }

        val minLocalPairs = 12
        val transforms = Array(spec.anchorCols) { Array(spec.anchorRows) { globalTransform } }
        Parallel.parallelFor(spec.anchorCols * spec.anchorRows, minChunkSize = 16) { flatIdx ->
            val ai = flatIdx / spec.anchorRows
            val aj = flatIdx % spec.anchorRows
            val localPairs = ArrayList<ColorPair>(64)
            val localWeights = ArrayList<Double>(64)

            fun gather(radius: Int) {
                localPairs.clear()
                localWeights.clear()
                val i0 = (ai - radius).coerceAtLeast(0)
                val i1 = (ai + radius).coerceAtMost(spec.anchorCols - 1)
                val j0 = (aj - radius).coerceAtLeast(0)
                val j1 = (aj + radius).coerceAtMost(spec.anchorRows - 1)
                for (ni in i0..i1) {
                    for (nj in j0..j1) {
                        val pairs = anchorPairs[ni][nj]
                        if (pairs.isEmpty()) continue
                        val di = ni - ai
                        val dj = nj - aj
                        val w = exp(-(di * di + dj * dj) / 1.6)
                        for (p in pairs) {
                            localPairs.add(p)
                            localWeights.add(w)
                        }
                    }
                }
            }

            gather(1)
            if (localPairs.size < minLocalPairs) gather(2)

            if (localPairs.size >= minLocalPairs) {
                transforms[ai][aj] = fitWeightedPoly(
                    pairs = localPairs,
                    weights = localWeights.toDoubleArray(),
                    termCount = termCount,
                    lambdaAffine = if (useTrilinear) 4e-4 else 2e-4,
                    lambdaNonlin = if (useTrilinear) 6e-3 else 0.0,
                    priorM = globalTransform.m
                )
            }
        }

        // Bilinearly interpolate local transforms across every cell in parallel.
        val outRgb = FloatArray(spec.totalCells * 3)
        val originU = spec.anchorMarginCols.toDouble()
        val originV = spec.anchorMarginRows.toDouble() * spec.rowScale
        val invStepU = 1.0 / spec.tileStepCols.toDouble()
        val invStepV = 1.0 / (spec.tileStepRows.toDouble() * spec.rowScale)
        val maxFi = (spec.anchorCols - 1).toDouble()
        val maxFj = (spec.anchorRows - 1).toDouble()
        val maxA = (spec.anchorCols - 2).coerceAtLeast(0)
        val maxB = (spec.anchorRows - 2).coerceAtLeast(0)

        Parallel.parallelRange(0, spec.rows, minChunkSize = 16) { rStart, rEnd ->
            val x = DoubleArray(8)
            for (row in rStart until rEnd) {
                for (col in 0 until spec.cols) {
                    val cc = spec.cellCenterCanonical(col, row)
                    val fi = ((cc.x - originU) * invStepU).coerceIn(0.0, maxFi)
                    val fj = ((cc.y - originV) * invStepV).coerceIn(0.0, maxFj)

                    val i0 = floor(fi).toInt().coerceIn(0, maxA)
                    val j0 = floor(fj).toInt().coerceIn(0, maxB)
                    val i1 = (i0 + 1).coerceAtMost(spec.anchorCols - 1)
                    val j1 = (j0 + 1).coerceAtMost(spec.anchorRows - 1)
                    val fx = (fi - i0).coerceIn(0.0, 1.0)
                    val fy = (fj - j0).coerceIn(0.0, 1.0)

                    val w00 = (1.0 - fx) * (1.0 - fy)
                    val w10 = fx * (1.0 - fy)
                    val w01 = (1.0 - fx) * fy
                    val w11 = fx * fy

                    val m00 = transforms[i0][j0].m
                    val m10 = transforms[i1][j0].m
                    val m01 = transforms[i0][j1].m
                    val m11 = transforms[i1][j1].m

                    val base = (row * spec.cols + col) * 3
                    val rIn = work[base].toDouble()
                    val gIn = work[base + 1].toDouble()
                    val bIn = work[base + 2].toDouble()
                    x[0] = rIn; x[1] = gIn; x[2] = bIn; x[3] = 1.0
                    if (termCount == 8) {
                        val rg = rIn * gIn
                        x[4] = rg
                        x[5] = rIn * bIn
                        x[6] = gIn * bIn
                        x[7] = rg * bIn
                    }

                    for (ch in 0 until 3) {
                        val off = ch * termCount
                        var valCal = 0.0
                        for (k in 0 until termCount) {
                            val c = m00[off + k] * w00 + m10[off + k] * w10 + m01[off + k] * w01 + m11[off + k] * w11
                            valCal += c * x[k]
                        }
                        outRgb[base + ch] = valCal.toFloat().coerceIn(-0.25f, 1.25f)
                    }
                }
            }
        }

        // Compute mean calibrated RMSE across all valid anchor reference cells.
        var errSqSum = 0.0
        var errCount = 0
        for (ai in 0 until spec.anchorCols) {
            for (aj in 0 until spec.anchorRows) {
                if (!mesh.nodes[ai][aj].detected) continue
                val (ac, ar) = spec.anchorGridCell(ai, aj)
                val pol = spec.anchorPolarity(ai, aj)
                val pattern = MicroAnchorPattern.cellsForAnchor(spec.type, pol)
                for (o in pattern) {
                    val c = ac + o.dCol
                    val r = ar + o.dRow
                    if (c !in 0 until spec.cols || r !in 0 until spec.rows) continue
                    val base = (r * spec.cols + c) * 3
                    val linR = sampledLin[base]
                    val linG = sampledLin[base + 1]
                    val linB = sampledLin[base + 2]
                    val clipped = linR > 0.985f && linG > 0.985f && linB > 0.985f &&
                        (o.r + o.g + o.b) < 2.5f
                    if (clipped) continue
                    val dr = outRgb[base] - o.r
                    val dg = outRgb[base + 1] - o.g
                    val db = outRgb[base + 2] - o.b
                    errSqSum += (dr * dr + dg * dg + db * db).toDouble()
                    errCount += 3
                }
            }
        }

        val meanRmse = if (errCount > 0) sqrt(errSqSum / errCount) else globalTransform.residualRmse
        val snrDb = 20.0 * log10(0.5 / max(meanRmse, 1e-4))

        return CalibratedGrid(
            rgb = outRgb,
            meanAnchorRmse = meanRmse,
            estimatedSnrDb = snrDb,
            transforms = transforms,
            affineBleedAlpha = affineBleedAlpha
        )
    }

    /**
     * Ultra-fast partial color calibration for the top-left tile used by [BootstrapHeaderCodec].
     * Samples only the header cells and the top-left 3x3 anchor footprints instead of the full grid.
     */
    fun calibrateCornerForHeader(
        linearImage: RgbImage,
        mesh: AlignedMesh,
        inSrgbSpace: Boolean = true,
        useTrilinear: Boolean = true
    ): FloatArray? {
        val spec = mesh.spec
        val outRgb = FloatArray(spec.totalCells * 3)
        val sampledBuf = FloatArray(3)

        val cornerPairs = ArrayList<ColorPair>(81)
        val cornerWeights = ArrayList<Double>(81)
        val aMaxCols = kotlin.math.min(spec.anchorCols, 3)
        val aMaxRows = kotlin.math.min(spec.anchorRows, 3)

        for (ai in 0 until aMaxCols) {
            for (aj in 0 until aMaxRows) {
                if (!mesh.nodes[ai][aj].detected) continue
                val (ac, ar) = spec.anchorGridCell(ai, aj)
                val pol = spec.anchorPolarity(ai, aj)
                val pattern = MicroAnchorPattern.cellsForAnchor(spec.type, pol)
                val distSq = ai * ai + aj * aj
                val w = exp(-distSq / 2.2)
                for (o in pattern) {
                    val c = ac + o.dCol
                    val r = ar + o.dRow
                    if (c !in 0 until spec.cols || r !in 0 until spec.rows) continue
                    mesh.sampleCellCore(linearImage, c, r, sampledBuf, 0)
                    val linR = sampledBuf[0]
                    val linG = sampledBuf[1]
                    val linB = sampledBuf[2]
                    val clipped = linR > 0.985f && linG > 0.985f && linB > 0.985f &&
                        (o.r + o.g + o.b) < 2.5f
                    if (clipped) continue
                    val wr = if (inSrgbSpace) RgbImage.linearToSrgbExtended(linR) else linR
                    val wg = if (inSrgbSpace) RgbImage.linearToSrgbExtended(linG) else linG
                    val wb = if (inSrgbSpace) RgbImage.linearToSrgbExtended(linB) else linB
                    cornerPairs.add(
                        ColorPair(
                            wr.toDouble(), wg.toDouble(), wb.toDouble(),
                            o.r.toDouble(), o.g.toDouble(), o.b.toDouble()
                        )
                    )
                    cornerWeights.add(w)
                }
            }
        }
        if (cornerPairs.size < 6) return null

        val identityAffine = doubleArrayOf(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0
        )
        val weightsArr = cornerWeights.toDoubleArray()
        val affine = fitWeightedPoly(
            pairs = cornerPairs,
            weights = weightsArr,
            termCount = 4,
            lambdaAffine = 1e-4,
            lambdaNonlin = 0.0,
            priorM = identityAffine
        )
        val transform = if (!useTrilinear || cornerPairs.size < 10) {
            affine
        } else {
            val liftedPrior = DoubleArray(24)
            for (ch in 0 until 3) {
                for (k in 0 until 4) liftedPrior[ch * 8 + k] = affine.m[ch * 4 + k]
            }
            fitWeightedPoly(
                pairs = cornerPairs,
                weights = weightsArr,
                termCount = 8,
                lambdaAffine = 4e-4,
                lambdaNonlin = 6e-3,
                priorM = liftedPrior
            )
        }

        val calBuf = FloatArray(3)
        for (copy in BootstrapHeaderCodec.copyCoords()) {
            for ((col, row) in copy) {
                if (col !in 0 until spec.cols || row !in 0 until spec.rows) continue
                mesh.sampleCellCore(linearImage, col, row, sampledBuf, 0)
                val wr = if (inSrgbSpace) RgbImage.linearToSrgbExtended(sampledBuf[0]) else sampledBuf[0]
                val wg = if (inSrgbSpace) RgbImage.linearToSrgbExtended(sampledBuf[1]) else sampledBuf[1]
                val wb = if (inSrgbSpace) RgbImage.linearToSrgbExtended(sampledBuf[2]) else sampledBuf[2]
                transform.apply(wr, wg, wb, calBuf)
                val base = (row * spec.cols + col) * 3
                outRgb[base] = calBuf[0].coerceIn(-0.25f, 1.25f)
                outRgb[base + 1] = calBuf[1].coerceIn(-0.25f, 1.25f)
                outRgb[base + 2] = calBuf[2].coerceIn(-0.25f, 1.25f)
            }
        }
        return outRgb
    }

    private fun fillBasis(r: Double, g: Double, b: Double, termCount: Int, out: DoubleArray) {
        out[0] = r; out[1] = g; out[2] = b; out[3] = 1.0
        if (termCount == 8) {
            val rg = r * g
            out[4] = rg
            out[5] = r * b
            out[6] = g * b
            out[7] = rg * b
        }
    }

    private fun fitWeightedPoly(
        pairs: List<ColorPair>,
        weights: DoubleArray,
        termCount: Int,
        lambdaAffine: Double,
        lambdaNonlin: Double,
        priorM: DoubleArray
    ): AffineColorTransform {
        val xtx = Array(termCount) { DoubleArray(termCount) }
        val rhs = Array(termCount) { DoubleArray(3) }
        val x = DoubleArray(termCount)

        for (idx in pairs.indices) {
            val p = pairs[idx]
            val w = weights[idx]
            fillBasis(p.obsR, p.obsG, p.obsB, termCount, x)
            for (r in 0 until termCount) {
                val wxr = w * x[r]
                for (c in 0 until termCount) {
                    xtx[r][c] += wxr * x[c]
                }
                rhs[r][0] += wxr * p.trueR
                rhs[r][1] += wxr * p.trueG
                rhs[r][2] += wxr * p.trueB
            }
        }

        for (r in 0 until termCount) {
            val lam = if (r < 4) lambdaAffine else lambdaNonlin
            xtx[r][r] += lam
            rhs[r][0] += lam * priorM[r]
            rhs[r][1] += lam * priorM[termCount + r]
            rhs[r][2] += lam * priorM[2 * termCount + r]
        }

        val solved = solveNxNMultiRhs(xtx, rhs, termCount, 3)
        val m = DoubleArray(3 * termCount)
        for (ch in 0 until 3) {
            for (c in 0 until termCount) {
                m[ch * termCount + c] = solved[c][ch]
            }
        }

        var wErrSq = 0.0
        var wSum = 0.0
        var wSumObs = 0.0
        var wSqSumObs = 0.0
        for (idx in pairs.indices) {
            val p = pairs[idx]
            val w = weights[idx]
            fillBasis(p.obsR, p.obsG, p.obsB, termCount, x)
            var pr = 0.0; var pg = 0.0; var pb = 0.0
            for (k in 0 until termCount) {
                pr += m[k] * x[k]
                pg += m[termCount + k] * x[k]
                pb += m[2 * termCount + k] * x[k]
            }
            val dr = pr - p.trueR
            val dg = pg - p.trueG
            val db = pb - p.trueB
            wErrSq += w * (dr * dr + dg * dg + db * db)
            wSum += w * 3.0
            wSumObs += w
            wSqSumObs += w * w
        }

        val nEff = if (wSqSumObs > 1e-12) (wSumObs * wSumObs) / wSqSumObs else pairs.size.toDouble()
        val effDof = if (termCount == 8) 6.5 else 4.0
        val dofScale = if (nEff > 1.0) nEff / max(nEff - effDof, nEff * 0.35) else 1.0

        return AffineColorTransform(m, if (wSum > 0.0) sqrt((wErrSq / wSum) * dofScale) else 0.0)
    }

    private fun solveNxNMultiRhs(
        aIn: Array<DoubleArray>,
        bIn: Array<DoubleArray>,
        n: Int,
        numRhs: Int
    ): Array<DoubleArray> {
        val a = Array(n) { r -> aIn[r].copyOf() }
        val b = Array(n) { r -> bIn[r].copyOf() }

        for (col in 0 until n) {
            var pivotRow = col
            var bestVal = abs(a[col][col])
            for (r in (col + 1) until n) {
                val v = abs(a[r][col])
                if (v > bestVal) {
                    bestVal = v
                    pivotRow = r
                }
            }
            if (pivotRow != col) {
                val tmpA = a[col]; a[col] = a[pivotRow]; a[pivotRow] = tmpA
                val tmpB = b[col]; b[col] = b[pivotRow]; b[pivotRow] = tmpB
            }
            val diag = if (abs(a[col][col]) < 1e-12) 1e-12 else a[col][col]
            val invDiag = 1.0 / diag
            for (c in col until n) a[col][c] *= invDiag
            for (k in 0 until numRhs) b[col][k] *= invDiag

            for (r in 0 until n) {
                if (r == col) continue
                val factor = a[r][col]
                if (factor == 0.0) continue
                for (c in col until n) a[r][c] -= factor * a[col][c]
                for (k in 0 until numRhs) b[r][k] -= factor * b[col][k]
            }
        }
        return b
    }
}
