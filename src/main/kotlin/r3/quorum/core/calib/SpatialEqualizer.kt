package r3.quorum.core.calib

import r3.quorum.core.grid.GridSpec
import r3.quorum.core.grid.LatticeType
import r3.quorum.core.image.RgbImage
import kotlin.math.min

data class EqualizedGrid(
    val rgb: FloatArray,
    val estimatedBleedAlpha: Double
)

object SpatialEqualizer {

    private val HEX_EVEN_OFFSETS = arrayOf(
        intArrayOf(+1, 0), intArrayOf(-1, 0),
        intArrayOf(0, +1), intArrayOf(-1, +1),
        intArrayOf(0, -1), intArrayOf(-1, -1)
    )

    private val HEX_ODD_OFFSETS = arrayOf(
        intArrayOf(+1, 0), intArrayOf(-1, 0),
        intArrayOf(+1, +1), intArrayOf(0, +1),
        intArrayOf(+1, -1), intArrayOf(0, -1)
    )

    private val SQUARE_OFFSETS = arrayOf(
        intArrayOf(+1, 0), intArrayOf(-1, 0), intArrayOf(0, +1), intArrayOf(0, -1),
        intArrayOf(+1, +1), intArrayOf(-1, +1), intArrayOf(+1, -1), intArrayOf(-1, -1)
    )
    private val SQUARE_WEIGHTS = doubleArrayOf(
        0.20, 0.20, 0.20, 0.20,
        0.05, 0.05, 0.05, 0.05
    )

    fun equalize(
        calibratedRgb: FloatArray,
        spec: GridSpec,
        detectedAnchors: Array<BooleanArray>? = null,
        isSrgbSpace: Boolean = false,
        overrideBleedAlpha: Double? = null
    ): EqualizedGrid {
        val alpha = if (overrideBleedAlpha != null) {
            overrideBleedAlpha.coerceIn(0.0, 0.42)
        } else {
            val posEstimates = ArrayList<Double>(spec.totalAnchors)
            val negEstimates = ArrayList<Double>(spec.totalAnchors)
            for (ai in 0 until spec.anchorCols) {
                for (aj in 0 until spec.anchorRows) {
                    if (detectedAnchors != null && !detectedAnchors[ai][aj]) continue
                    val (ac, ar) = spec.anchorGridCell(ai, aj)
                    val pol = spec.anchorPolarity(ai, aj)
                    val cTrue = if (pol > 0) 1.0 else 0.0
                    val base = (ar * spec.cols + ac) * 3
                    val rLin = if (isSrgbSpace) RgbImage.srgbToLinearExtended(calibratedRgb[base]) else calibratedRgb[base]
                    val gLin = if (isSrgbSpace) RgbImage.srgbToLinearExtended(calibratedRgb[base + 1]) else calibratedRgb[base + 1]
                    val bLin = if (isSrgbSpace) RgbImage.srgbToLinearExtended(calibratedRgb[base + 2]) else calibratedRgb[base + 2]
                    val cObsLin = (rLin + gLin + bLin) / 3.0
                    val est = (cObsLin - cTrue) / (0.5 - cTrue)
                    if (pol > 0) posEstimates.add(est) else negEstimates.add(est)
                }
            }

            when {
                posEstimates.isNotEmpty() && negEstimates.isNotEmpty() -> {
                    posEstimates.sort()
                    negEstimates.sort()
                    min(posEstimates[posEstimates.size / 2], negEstimates[negEstimates.size / 2]).coerceIn(0.0, 0.42)
                }
                posEstimates.isNotEmpty() -> {
                    posEstimates.sort()
                    posEstimates[posEstimates.size / 2].coerceIn(0.0, 0.42)
                }
                negEstimates.isNotEmpty() -> {
                    negEstimates.sort()
                    negEstimates[negEstimates.size / 2].coerceIn(0.0, 0.42)
                }
                else -> 0.0
            }
        }

        val beta = if (alpha < 0.13) {
            0.0
        } else {
            (((alpha - 0.05) / (1.0 - alpha)) * 0.80).coerceIn(0.0, 0.45)
        }
        if (beta < 0.01) {
            return EqualizedGrid(calibratedRgb.copyOf(), alpha)
        }

        // Physical optical PSF blur is linear in photon intensity; deconvolve in linear light.
        val linInput = if (isSrgbSpace) {
            FloatArray(calibratedRgb.size) { i -> RgbImage.srgbToLinearExtended(calibratedRgb[i]) }
        } else {
            calibratedRgb
        }

        val betaF = beta.toFloat()
        val out = FloatArray(calibratedRgb.size)
        val cols = spec.cols
        val rows = spec.rows

        for (row in 0 until rows) {
            val hexOffsets = if ((row and 1) == 0) HEX_EVEN_OFFSETS else HEX_ODD_OFFSETS
            for (col in 0 until cols) {
                var meanR = 0.0
                var meanG = 0.0
                var meanB = 0.0
                var wSum = 0.0

                if (spec.type == LatticeType.HEX) {
                    for (o in hexOffsets) {
                        val nc = col + o[0]
                        val nr = row + o[1]
                        if (nc in 0 until cols && nr in 0 until rows) {
                            val nBase = (nr * cols + nc) * 3
                            meanR += linInput[nBase]
                            meanG += linInput[nBase + 1]
                            meanB += linInput[nBase + 2]
                            wSum += 1.0
                        }
                    }
                } else {
                    for (k in SQUARE_OFFSETS.indices) {
                        val nc = col + SQUARE_OFFSETS[k][0]
                        val nr = row + SQUARE_OFFSETS[k][1]
                        if (nc in 0 until cols && nr in 0 until rows) {
                            val w = SQUARE_WEIGHTS[k]
                            val nBase = (nr * cols + nc) * 3
                            meanR += linInput[nBase] * w
                            meanG += linInput[nBase + 1] * w
                            meanB += linInput[nBase + 2] * w
                            wSum += w
                        }
                    }
                }

                val base = (row * cols + col) * 3
                val cr = linInput[base]
                val cg = linInput[base + 1]
                val cb = linInput[base + 2]
                val eqR: Float
                val eqG: Float
                val eqB: Float
                if (wSum > 0.0) {
                    val mr = (meanR / wSum).toFloat()
                    val mg = (meanG / wSum).toFloat()
                    val mb = (meanB / wSum).toFloat()
                    eqR = cr + betaF * (cr - mr)
                    eqG = cg + betaF * (cg - mg)
                    eqB = cb + betaF * (cb - mb)
                } else {
                    eqR = cr
                    eqG = cg
                    eqB = cb
                }

                if (isSrgbSpace) {
                    out[base] = RgbImage.linearToSrgbExtended(eqR).coerceIn(-0.25f, 1.25f)
                    out[base + 1] = RgbImage.linearToSrgbExtended(eqG).coerceIn(-0.25f, 1.25f)
                    out[base + 2] = RgbImage.linearToSrgbExtended(eqB).coerceIn(-0.25f, 1.25f)
                } else {
                    out[base] = eqR.coerceIn(-0.25f, 1.25f)
                    out[base + 1] = eqG.coerceIn(-0.25f, 1.25f)
                    out[base + 2] = eqB.coerceIn(-0.25f, 1.25f)
                }
            }
        }

        return EqualizedGrid(out, alpha)
    }
}
