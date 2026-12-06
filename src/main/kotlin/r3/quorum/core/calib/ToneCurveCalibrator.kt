package r3.quorum.core.calib

import r3.quorum.core.anchor.AlignedMesh
import r3.quorum.core.grid.GridSpec
import r3.quorum.core.modem.ColorConstellation
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

data class ToneCalibrationResult(
    val adaptedConstellation: ColorConstellation,
    val gammaR: Double,
    val gammaG: Double,
    val gammaB: Double,
    val usedEm: Boolean,
    val empiricalPayloadRmse: Double? = null
)

/**
 * Monitor- and camera-agnostic mid-tone and centroid adaptation across constellations (RGB-8 / Color-16 / Color-32).
 *
 * Stage 2a estimates a per-channel monotonic power gamma via marginal quantile matching against
 * nominal sRGB symbol coordinates for constellations with intermediate levels. Stage 2b refines
 * cluster centroids with MAP-regularized Soft-EM to absorb ISP S-curves, local tone-mapping shifts,
 * and print gamut distortions (e.g., CMYK Red/Magenta convergence).
 */
object ToneCurveCalibrator {

    fun adapt(
        calibratedSrgb: FloatArray,
        spec: GridSpec,
        payloadCellIndices: IntArray,
        baseConstellation: ColorConstellation,
        cal: CalibratedGrid,
        mesh: AlignedMesh,
        anyFrameDetected: Array<BooleanArray>? = null
    ): ToneCalibrationResult {
        if (baseConstellation.chromaOnly) {
            return ToneCalibrationResult(baseConstellation, 1.0, 1.0, 1.0, usedEm = false, empiricalPayloadRmse = null)
        }

        val hasIntermediate = baseConstellation.hasIntermediateLevels()
        val mSize = baseConstellation.size
        val basePts = baseConstellation.srgbPoints
        val reliable = collectReliableCells(
            calibratedSrgb = calibratedSrgb,
            spec = spec,
            payloadCellIndices = payloadCellIndices,
            mesh = mesh,
            anyFrameDetected = anyFrameDetected
        )

        if (reliable.size < 128) {
            if (!hasIntermediate) {
                return ToneCalibrationResult(
                    baseConstellation,
                    1.0,
                    1.0,
                    1.0,
                    usedEm = false,
                    empiricalPayloadRmse = null
                )
            }
            val nominalPts = Array(mSize) { i -> basePts[i].copyOf() }
            val fallback = ColorConstellation(
                name = "${baseConstellation.name}_SRGB",
                points = nominalPts,
                bitsPerSymbol = baseConstellation.bitsPerSymbol,
                chromaOnly = false,
                perceptualSrgb = false,
                srgbPoints = nominalPts
            )
            return ToneCalibrationResult(fallback, 1.0, 1.0, 1.0, usedEm = false, empiricalPayloadRmse = null)
        }

        val gammaR: Double
        val gammaG: Double
        val gammaB: Double
        val mu0: Array<DoubleArray>
        if (hasIntermediate) {
            gammaR = estimateChannelGamma(calibratedSrgb, reliable, 0, basePts)
            gammaG = estimateChannelGamma(calibratedSrgb, reliable, 1, basePts)
            gammaB = estimateChannelGamma(calibratedSrgb, reliable, 2, basePts)
            val gammas = doubleArrayOf(gammaR, gammaG, gammaB)
            mu0 = Array(mSize) { s ->
                DoubleArray(3) { ch ->
                    basePts[s][ch].toDouble().coerceIn(0.0, 1.0).pow(gammas[ch])
                }
            }
        } else {
            gammaR = 1.0
            gammaG = 1.0
            gammaB = 1.0
            mu0 = Array(mSize) { s ->
                DoubleArray(3) { ch ->
                    basePts[s][ch].toDouble().coerceIn(0.0, 1.0)
                }
            }
        }
        val mu = Array(mSize) { s -> mu0[s].copyOf() }
        val isCorner = BooleanArray(mSize) { s ->
            val p = basePts[s]
            (p[0] <= 0.02f || p[0] >= 0.98f) &&
                (p[1] <= 0.02f || p[1] >= 0.98f) &&
                (p[2] <= 0.02f || p[2] >= 0.98f)
        }

        val emSample = if (reliable.size > 6000) {
            val maxSamples = 6000
            IntArray(maxSamples) { k -> reliable[(k.toLong() * reliable.size / maxSamples).toInt()] }
        } else {
            reliable
        }

        val sigma = if (hasIntermediate) cal.meanAnchorRmse.coerceIn(0.035, 0.11) else cal.meanAnchorRmse.coerceIn(0.05, 0.18)
        val invTwoSigmaSq = 1.0 / (2.0 * sigma * sigma)
        val priorW = (if (hasIntermediate) 0.12 else 0.08) * (emSample.size.toDouble() / mSize)
        val num = Array(mSize) { DoubleArray(3) }
        val den = DoubleArray(mSize)
        val d2 = DoubleArray(mSize)
        val resp = DoubleArray(mSize)

        for (iter in 0 until 5) {
            for (s in 0 until mSize) {
                num[s][0] = 0.0; num[s][1] = 0.0; num[s][2] = 0.0
                den[s] = 0.0
            }
            for (cellIdx in emSample) {
                val base = cellIdx * 3
                val rv = calibratedSrgb[base].toDouble()
                val gv = calibratedSrgb[base + 1].toDouble()
                val bv = calibratedSrgb[base + 2].toDouble()
                var minD = Double.POSITIVE_INFINITY
                for (s in 0 until mSize) {
                    val dr = rv - mu[s][0]
                    val dg = gv - mu[s][1]
                    val db = bv - mu[s][2]
                    val dSq = dr * dr + dg * dg + db * db
                    d2[s] = dSq
                    if (dSq < minD) minD = dSq
                }
                var sumP = 0.0
                for (s in 0 until mSize) {
                    val p = exp(-(d2[s] - minD) * invTwoSigmaSq)
                    resp[s] = p
                    sumP += p
                }
                val invSumP = if (sumP > 1e-12) 1.0 / sumP else 1.0 / mSize
                for (s in 0 until mSize) {
                    val w = resp[s] * invSumP
                    den[s] += w
                    num[s][0] += w * rv
                    num[s][1] += w * gv
                    num[s][2] += w * bv
                }
            }

            for (s in 0 until mSize) {
                val maxShift = if (!hasIntermediate) 0.28 else if (isCorner[s]) 0.10 else 0.18
                for (ch in 0 until 3) {
                    val updated = (num[s][ch] + priorW * mu0[s][ch]) / (den[s] + priorW)
                    mu[s][ch] = updated
                        .coerceIn(mu0[s][ch] - maxShift, mu0[s][ch] + maxShift)
                        .coerceIn(-0.08, 1.08)
                }
            }
        }

        val minSep = if (hasIntermediate) 0.08 else 0.35
        val emHealthy = minPairwiseDistance(mu) >= minSep
        val chosen = if (emHealthy) mu else mu0

        var sqErrSum = 0.0
        var wTotal = 0.0
        for (cellIdx in emSample) {
            val base = cellIdx * 3
            val rv = calibratedSrgb[base].toDouble()
            val gv = calibratedSrgb[base + 1].toDouble()
            val bv = calibratedSrgb[base + 2].toDouble()
            var minD = Double.POSITIVE_INFINITY
            for (s in 0 until mSize) {
                val dr = rv - chosen[s][0]
                val dg = gv - chosen[s][1]
                val db = bv - chosen[s][2]
                val dSq = dr * dr + dg * dg + db * db
                d2[s] = dSq
                if (dSq < minD) minD = dSq
            }
            var sumP = 0.0
            for (s in 0 until mSize) {
                val p = exp(-(d2[s] - minD) * invTwoSigmaSq)
                resp[s] = p
                sumP += p
            }
            val invSumP = if (sumP > 1e-12) 1.0 / sumP else 1.0 / mSize
            for (s in 0 until mSize) {
                val w = resp[s] * invSumP
                sqErrSum += w * d2[s]
                wTotal += w
            }
        }
        val empiricalPayloadRmse = if (wTotal > 1e-6) sqrt(sqErrSum / (3.0 * wTotal)) else null

        val finalPts = Array(mSize) { s ->
            floatArrayOf(chosen[s][0].toFloat(), chosen[s][1].toFloat(), chosen[s][2].toFloat())
        }
        val adapted = ColorConstellation(
            name = "${baseConstellation.name}_ADAPTED",
            points = finalPts,
            bitsPerSymbol = baseConstellation.bitsPerSymbol,
            chromaOnly = false,
            perceptualSrgb = false,
            srgbPoints = Array(mSize) { s -> finalPts[s].copyOf() }
        )

        return ToneCalibrationResult(
            adaptedConstellation = adapted,
            gammaR = gammaR,
            gammaG = gammaG,
            gammaB = gammaB,
            usedEm = emHealthy,
            empiricalPayloadRmse = empiricalPayloadRmse
        )
    }

    private fun collectReliableCells(
        calibratedSrgb: FloatArray,
        spec: GridSpec,
        payloadCellIndices: IntArray,
        mesh: AlignedMesh,
        anyFrameDetected: Array<BooleanArray>?
    ): IntArray {
        val originU = spec.anchorMarginCols.toDouble()
        val originV = spec.anchorMarginRows.toDouble() * spec.rowScale
        val invStepU = 1.0 / spec.tileStepCols.toDouble()
        val invStepV = 1.0 / (spec.tileStepRows.toDouble() * spec.rowScale)
        val maxFi = (spec.anchorCols - 1).toDouble()
        val maxFj = (spec.anchorRows - 1).toDouble()
        val maxA = (spec.anchorCols - 2).coerceAtLeast(0)
        val maxB = (spec.anchorRows - 2).coerceAtLeast(0)

        val minAnchorCol = spec.anchorMarginCols
        val maxAnchorCol = spec.anchorMarginCols + (spec.anchorCols - 1) * spec.tileStepCols
        val minAnchorRow = spec.anchorMarginRows
        val maxAnchorRow = spec.anchorMarginRows + (spec.anchorRows - 1) * spec.tileStepRows

        val interior = IntArray(payloadCellIndices.size)
        var interiorCount = 0
        val border = IntArray(payloadCellIndices.size)
        var borderCount = 0
        for (cellIdx in payloadCellIndices) {
            val base = cellIdx * 3
            val r = calibratedSrgb[base]
            val g = calibratedSrgb[base + 1]
            val b = calibratedSrgb[base + 2]
            if (r < -0.12f || r > 1.12f || g < -0.12f || g > 1.12f || b < -0.12f || b > 1.12f) continue

            val row = cellIdx / spec.cols
            val col = cellIdx % spec.cols
            val rel: Double = if (anyFrameDetected != null) {
                val cc = spec.cellCenterCanonical(col, row)
                val fi = ((cc.x - originU) * invStepU).coerceIn(0.0, maxFi)
                val fj = ((cc.y - originV) * invStepV).coerceIn(0.0, maxFj)
                val i0 = floor(fi).toInt().coerceIn(0, maxA)
                val j0 = floor(fj).toInt().coerceIn(0, maxB)
                val i1 = (i0 + 1).coerceAtMost(spec.anchorCols - 1)
                val j1 = (j0 + 1).coerceAtMost(spec.anchorRows - 1)
                var det = 0
                if (anyFrameDetected[i0][j0]) det++
                if (anyFrameDetected[i1][j0]) det++
                if (anyFrameDetected[i0][j1]) det++
                if (anyFrameDetected[i1][j1]) det++
                det / 4.0
            } else {
                mesh.tileDetectedReliability(col, row)
            }

            if (rel >= 0.75) {
                val insideHull = col in minAnchorCol..maxAnchorCol && row in minAnchorRow..maxAnchorRow
                if (insideHull) {
                    interior[interiorCount++] = cellIdx
                } else {
                    border[borderCount++] = cellIdx
                }
            }
        }
        return if (interiorCount >= 128) {
            interior.copyOf(interiorCount)
        } else {
            val combined = IntArray(interiorCount + borderCount)
            System.arraycopy(interior, 0, combined, 0, interiorCount)
            System.arraycopy(border, 0, combined, interiorCount, borderCount)
            combined
        }
    }

    private fun estimateChannelGamma(
        calibratedSrgb: FloatArray,
        reliableIndices: IntArray,
        ch: Int,
        basePts: Array<FloatArray>
    ): Double {
        val n = reliableIndices.size
        val obs = DoubleArray(n) { i -> calibratedSrgb[reliableIndices[i] * 3 + ch].toDouble().coerceIn(0.0, 1.0) }
        obs.sort()

        val mSize = basePts.size
        val theo = DoubleArray(mSize) { s -> basePts[s][ch].toDouble().coerceIn(0.0, 1.0) }
        theo.sort()

        val obsQuantiles = DoubleArray(mSize) { s ->
            val q = (s + 0.5) / mSize
            val idx = (q * n).toInt().coerceIn(0, n - 1)
            obs[idx]
        }

        fun objective(gamma: Double): Double {
            var err = 0.0
            for (s in 0 until mSize) {
                val pred = theo[s].pow(gamma)
                val d = obsQuantiles[s] - pred
                err += d * d
            }
            val dg = gamma - 1.0
            return err + 0.002 * dg * dg
        }

        var bestG = 1.0
        var bestErr = Double.POSITIVE_INFINITY
        var g = 0.25
        while (g <= 2.5001) {
            val e = objective(g)
            if (e < bestErr) {
                bestErr = e
                bestG = g
            }
            g += 0.05
        }

        val fineStart = max(0.20, bestG - 0.05)
        val fineEnd = (bestG + 0.05).coerceAtMost(2.55)
        var fg = fineStart
        while (fg <= fineEnd + 1e-6) {
            val e = objective(fg)
            if (e < bestErr) {
                bestErr = e
                bestG = fg
            }
            fg += 0.01
        }
        return bestG
    }

    private fun minPairwiseDistance(pts: Array<DoubleArray>): Double {
        var minD = Double.POSITIVE_INFINITY
        for (i in pts.indices) {
            for (j in (i + 1) until pts.size) {
                val dr = pts[i][0] - pts[j][0]
                val dg = pts[i][1] - pts[j][1]
                val db = pts[i][2] - pts[j][2]
                val d = sqrt(dr * dr + dg * dg + db * db)
                if (d < minD) minD = d
            }
        }
        return minD
    }
}
