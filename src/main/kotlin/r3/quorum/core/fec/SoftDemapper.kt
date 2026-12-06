package r3.quorum.core.fec

import r3.quorum.core.anchor.AlignedMesh
import r3.quorum.core.calib.CalibratedGrid
import r3.quorum.core.grid.GridSpec
import r3.quorum.core.modem.ColorConstellation
import r3.quorum.core.util.Parallel
import kotlin.math.floor

/**
 * Layer 2 — Max-Log-MAP soft LLR demapper converting calibrated continuous RGB cell measurements
 * into reliability-weighted per-bit Log-Likelihood Ratios (LLR > 0 => bit 0, LLR < 0 => bit 1).
 *
 * Regions with missing surrounding anchors, glare clipping outside [0, 1]^3, or low multi-frame
 * fusion weight automatically attenuate LLR magnitudes toward 0.0 (erasure).
 */
object SoftDemapper {

    fun demapConstellationToLlrs(
        spec: GridSpec,
        constellation: ColorConstellation,
        payloadCellIndices: IntArray,
        calibratedRgb: FloatArray,
        cal: CalibratedGrid,
        mesh: AlignedMesh,
        anyFrameDetected: Array<BooleanArray>? = null,
        perCellWeightSum: FloatArray? = null,
        empiricalPayloadRmse: Double? = null,
        llrScale: Float = 1.0f
    ): FloatArray {
        val pts = constellation.points
        val cSize = pts.size
        require(cSize > 0 && (cSize and (cSize - 1)) == 0 && !constellation.chromaOnly) {
            "SoftDemapper requires a 3D power-of-2 constellation (got ${constellation.name})"
        }
        val bitsPerCell = constellation.bitsPerSymbol.toInt()
        val out = FloatArray(payloadCellIndices.size * bitsPerCell)

        val originU = spec.anchorMarginCols.toDouble()
        val originV = spec.anchorMarginRows.toDouble() * spec.rowScale
        val invStepU = 1.0 / spec.tileStepCols.toDouble()
        val invStepV = 1.0 / (spec.tileStepRows.toDouble() * spec.rowScale)
        val maxFi = (spec.anchorCols - 1).toDouble()
        val maxFj = (spec.anchorRows - 1).toDouble()
        val maxA = (spec.anchorCols - 2).coerceAtLeast(0)
        val maxB = (spec.anchorRows - 2).coerceAtLeast(0)
        val minAnchorU = originU
        val maxAnchorU = originU + maxFi * spec.tileStepCols
        val minAnchorV = originV
        val maxAnchorV = originV + maxFj * spec.tileStepRows * spec.rowScale

        val medianWeight: Float = if (perCellWeightSum != null && payloadCellIndices.isNotEmpty()) {
            val weights = FloatArray(payloadCellIndices.size) { perCellWeightSum[payloadCellIndices[it]] }
            weights.sort()
            weights[weights.size / 2].coerceAtLeast(1e-4f)
        } else {
            1f
        }

        val transforms = cal.transforms

        Parallel.parallelRange(0, payloadCellIndices.size, minChunkSize = 2048) { sIdx, eIdx ->
            val dSq = FloatArray(cSize)
            for (i in sIdx until eIdx) {
                val cellIdx = payloadCellIndices[i]
                val row = cellIdx / spec.cols
                val col = cellIdx % spec.cols

                val cc = spec.cellCenterCanonical(col, row)
                val fi = ((cc.x - originU) * invStepU).coerceIn(0.0, maxFi)
                val fj = ((cc.y - originV) * invStepV).coerceIn(0.0, maxFj)

                val i0 = floor(fi).toInt().coerceIn(0, maxA)
                val j0 = floor(fj).toInt().coerceIn(0, maxB)
                val i1 = (i0 + 1).coerceAtMost(spec.anchorCols - 1)
                val j1 = (j0 + 1).coerceAtMost(spec.anchorRows - 1)
                val fx = (fi - i0).coerceIn(0.0, 1.0)
                val fy = (fj - j0).coerceIn(0.0, 1.0)

                val r00 = transforms[i0][j0].residualRmse
                val r10 = transforms[i1][j0].residualRmse
                val r01 = transforms[i0][j1].residualRmse
                val r11 = transforms[i1][j1].residualRmse
                val rmseTile = ((1.0 - fx) * (1.0 - fy) * r00 +
                    fx * (1.0 - fy) * r10 +
                    (1.0 - fx) * fy * r01 +
                    fx * fy * r11).coerceIn(0.04, 0.45)

                val baseRmse = if (empiricalPayloadRmse != null && empiricalPayloadRmse > 0.0) {
                    kotlin.math.max(rmseTile, empiricalPayloadRmse.coerceIn(0.04, 0.45))
                } else {
                    rmseTile
                }
                val twoSigmaSq = (2.0 * baseRmse * baseRmse).toFloat()

                var rel: Float = if (anyFrameDetected != null) {
                    var det = 0
                    if (anyFrameDetected[i0][j0]) det++
                    if (anyFrameDetected[i1][j0]) det++
                    if (anyFrameDetected[i0][j1]) det++
                    if (anyFrameDetected[i1][j1]) det++
                    when (det) {
                        4 -> 1.0f
                        3 -> 0.85f
                        2 -> 0.60f
                        1 -> 0.35f
                        else -> 0.20f
                    }
                } else {
                    mesh.tileDetectedReliability(col, row).toFloat()
                }

                val base = cellIdx * 3
                val rv = calibratedRgb[base]
                val gv = calibratedRgb[base + 1]
                val bv = calibratedRgb[base + 2]

                // Attenuate reliability smoothly for cells pushed outside the [0, 1]^3 gamut by glare.
                var excessSq = 0f
                if (rv < 0f) excessSq += rv * rv else if (rv > 1f) excessSq += (rv - 1f) * (rv - 1f)
                if (gv < 0f) excessSq += gv * gv else if (gv > 1f) excessSq += (gv - 1f) * (gv - 1f)
                if (bv < 0f) excessSq += bv * bv else if (bv > 1f) excessSq += (bv - 1f) * (bv - 1f)
                if (excessSq > 0.01f) {
                    rel /= (1f + 10f * excessSq)
                }

                if (perCellWeightSum != null) {
                    val ratio = perCellWeightSum[cellIdx] / medianWeight
                    if (ratio < 0.25f) {
                        rel *= (ratio / 0.25f).coerceIn(0.15f, 1.0f)
                    }
                }

                // Attenuate extrapolated cells outside the outermost anchor hull (e.g., curled paper edges drifting toward white quiet zone).
                val outU = when {
                    cc.x < minAnchorU -> minAnchorU - cc.x
                    cc.x > maxAnchorU -> cc.x - maxAnchorU
                    else -> 0.0
                }
                val outV = when {
                    cc.y < minAnchorV -> minAnchorV - cc.y
                    cc.y > maxAnchorV -> cc.y - maxAnchorV
                    else -> 0.0
                }
                val outDist = kotlin.math.hypot(outU, outV)
                if (outDist > 1.0) {
                    val excess = (outDist - 1.0).toFloat()
                    rel /= (1f + 0.14f * excess * excess)
                    if (outDist >= 2.5 && rv > 0.72f && gv > 0.72f && bv > 0.72f) {
                        rel *= 0.65f
                    }
                }

                rel = rel.coerceIn(0.05f, 1.0f)

                for (s in 0 until cSize) {
                    val p = pts[s]
                    val dr = rv - p[0]
                    val dg = gv - p[1]
                    val db = bv - p[2]
                    dSq[s] = dr * dr + dg * dg + db * db
                }

                val bitOutBase = i * bitsPerCell
                for (bit in 0 until bitsPerCell) {
                    val mask = 1 shl bit
                    var minD0 = Float.POSITIVE_INFINITY
                    var minD1 = Float.POSITIVE_INFINITY
                    for (s in 0 until cSize) {
                        val d = dSq[s]
                        if ((s and mask) == 0) {
                            if (d < minD0) minD0 = d
                        } else {
                            if (d < minD1) minD1 = d
                        }
                    }
                    val llr = (((minD1 - minD0) / twoSigmaSq) * rel * llrScale).coerceIn(-16f, 16f)
                    out[bitOutBase + bit] = llr
                }
            }
        }

        return out
    }
}
