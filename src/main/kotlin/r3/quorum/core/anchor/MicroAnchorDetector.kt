package r3.quorum.core.anchor

import r3.quorum.core.grid.GridSpec
import r3.quorum.core.grid.LatticeType
import r3.quorum.core.grid.MicroAnchorPattern
import r3.quorum.core.image.ChromaticField
import r3.quorum.core.image.RgbImage
import r3.quorum.core.util.Parallel
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

data class AnchorCandidate(
    val x: Double,
    val y: Double,
    val radiusPx: Double,
    val score: Double,
    val vortexMag: Double,
    val vortexPhase: Double,
    val polarity: Int,
    val centerContrast: Double
)

data class RefinedAnchor(
    val x: Double,
    val y: Double,
    val score: Double,
    val polarity: Int,
    val vortexPhase: Double
)

object MicroAnchorDetector {

    private const val RING_SAMPLES = 12
    private val COS_12 = DoubleArray(RING_SAMPLES) { k -> cos(k * (2.0 * PI / RING_SAMPLES)) }
    private val SIN_12 = DoubleArray(RING_SAMPLES) { k -> sin(k * (2.0 * PI / RING_SAMPLES)) }
    private val COS_12F = FloatArray(RING_SAMPLES) { k -> COS_12[k].toFloat() }
    private val SIN_12F = FloatArray(RING_SAMPLES) { k -> SIN_12[k].toFloat() }
    private val RADII_FINE = doubleArrayOf(2.0, 2.83)
    private val RADII_LEVEL1 = doubleArrayOf(2.0, 2.75, 3.55)
    private val DEFAULT_REFINE_STEPS = doubleArrayOf(0.25, 0.09, 0.03)

    private val HEX_RING_UV: Array<DoubleArray> = run {
        val offsets = MicroAnchorPattern.ringOffsets(LatticeType.HEX)
        Array(offsets.size) { k ->
            val o = offsets[k]
            val du = o.dCol.toDouble() + if ((o.dRow and 1) != 0) 0.5 else 0.0
            val dv = o.dRow.toDouble() * GridSpec.HEX_ROW_SCALE
            val theta = atan2(dv, du)
            doubleArrayOf(du, dv, cos(theta), sin(theta))
        }
    }

    private val SQUARE_RING_UV: Array<DoubleArray> = run {
        val offsets = MicroAnchorPattern.ringOffsets(LatticeType.SQUARE)
        Array(offsets.size) { k ->
            val o = offsets[k]
            val du = o.dCol.toDouble()
            val dv = o.dRow.toDouble()
            val theta = atan2(dv, du)
            doubleArrayOf(du, dv, cos(theta), sin(theta))
        }
    }

    fun detect(
        linearImage: RgbImage,
        minRingChroma: Float = 0.06f,
        minScore: Double = 0.42
    ): List<AnchorCandidate> {
        val baseField = ChromaticField.fromLinear(linearImage)
        val levels = buildPyramid(baseField)
        return detectFromPyramid(levels, minLevel = 0, maxLevel = levels.lastIndex, minRingChroma = minRingChroma, minScore = minScore)
    }

    fun buildPyramid(baseField: ChromaticField, maxLevels: Int = 5): List<ChromaticField> {
        val levels = ArrayList<ChromaticField>(maxLevels)
        levels.add(baseField)
        var cur = baseField
        for (lvl in 1 until maxLevels) {
            if (cur.width / 2 < 40 || cur.height / 2 < 40) break
            cur = cur.downsample2x()
            levels.add(cur)
        }
        return levels
    }

    fun detectFromPyramid(
        levels: List<ChromaticField>,
        minLevel: Int = 0,
        maxLevel: Int = levels.lastIndex,
        minRingChroma: Float = 0.06f,
        minScore: Double = 0.42
    ): List<AnchorCandidate> {
        if (levels.isEmpty()) return emptyList()
        val lo = minLevel.coerceIn(0, levels.lastIndex)
        val hi = maxLevel.coerceIn(lo, levels.lastIndex)
        val allCandidates = ArrayList<AnchorCandidate>()
        var scaleFactor = (1 shl lo).toDouble()

        for (levelIdx in lo..hi) {
            val level = levels[levelIdx]
            val smoothed = level.smoothSeparable3()
            val levelPeaks = ArrayList<AnchorCandidate>()
            val radii = if (levelIdx == 1) RADII_LEVEL1 else RADII_FINE
            for (r in radii) {
                detectAtScale(
                    centerField = level,
                    ringField = smoothed,
                    radius = r,
                    scaleFactor = scaleFactor,
                    minRingChroma = minRingChroma,
                    minScore = minScore,
                    out = levelPeaks
                )
            }
            allCandidates.addAll(nmsCandidates(levelPeaks, maxCandidates = 3000))
            scaleFactor *= 2.0
        }

        return nmsCandidates(allCandidates, maxCandidates = 5000)
    }

    fun nmsCandidates(
        candidates: List<AnchorCandidate>,
        maxCandidates: Int = 4000
    ): List<AnchorCandidate> {
        if (candidates.isEmpty()) return emptyList()
        val sorted = if (candidates.size > maxCandidates) {
            candidates.sortedByDescending { it.score }.subList(0, maxCandidates)
        } else {
            candidates.sortedByDescending { it.score }
        }
        val kept = ArrayList<AnchorCandidate>()
        for (cand in sorted) {
            var suppressed = false
            for (k in kept) {
                val minSep = max(cand.radiusPx, k.radiusPx) * 1.35
                val dx = cand.x - k.x
                val dy = cand.y - k.y
                if (dx * dx + dy * dy < minSep * minSep) {
                    suppressed = true
                    break
                }
            }
            if (!suppressed) {
                kept.add(cand)
            }
        }
        return kept
    }

    private fun detectAtScale(
        centerField: ChromaticField,
        ringField: ChromaticField,
        radius: Double,
        scaleFactor: Double,
        minRingChroma: Float,
        minScore: Double,
        out: MutableList<AnchorCandidate>
    ) {
        val w = centerField.width
        val h = centerField.height
        val margin = ceil(radius).toInt() + 1
        if (w <= 2 * margin + 2 || h <= 2 * margin + 2) return

        val cZx = centerField.zx
        val cZy = centerField.zy
        val cLum = centerField.y
        val rZx = ringField.zx
        val rZy = ringField.zy
        val rLum = ringField.y

        // Precompute flat pixel offsets and bilinear weights for the 12 ring points.
        val useNearest = radius >= 2.6 && scaleFactor >= 2.0
        val offNearest = IntArray(RING_SAMPLES)
        val off00 = IntArray(RING_SAMPLES)
        val w00 = FloatArray(RING_SAMPLES)
        val w10 = FloatArray(RING_SAMPLES)
        val w01 = FloatArray(RING_SAMPLES)
        val w11 = FloatArray(RING_SAMPLES)

        for (k in 0 until RING_SAMPLES) {
            val ox = radius * COS_12[k]
            val oy = radius * SIN_12[k]
            val ix = kotlin.math.floor(ox).toInt()
            val iy = kotlin.math.floor(oy).toInt()
            val fx = (ox - ix).toFloat()
            val fy = (oy - iy).toFloat()
            off00[k] = iy * w + ix
            offNearest[k] = kotlin.math.round(oy).toInt() * w + kotlin.math.round(ox).toInt()
            w00[k] = (1f - fx) * (1f - fy)
            w10[k] = fx * (1f - fy)
            w01[k] = (1f - fx) * fy
            w11[k] = fx * fy
        }

        val scores = FloatArray(w * h)
        val invN = 1f / RING_SAMPLES
        val minChromaF = minRingChroma
        val minScoreF = minScore.toFloat()
        val rInt = kotlin.math.round(radius).toInt()
        val rStepY = rInt * w
        val cardinalThresh = minRingChroma * 0.9f

        Parallel.parallelRange(margin, h - margin, minChunkSize = 32) { yStart, yEnd ->
            val sZx = FloatArray(RING_SAMPLES)
            val sZy = FloatArray(RING_SAMPLES)
            for (py in yStart until yEnd) {
                val rowOff = py * w
                for (px in margin until w - margin) {
                    val cIdx = rowOff + px
                    // Fast 4-point cardinal + vortex coherence pre-filter: skips ~90%+ of background pixels.
                    val eZx = rZx[cIdx + rInt]; val wZx = rZx[cIdx - rInt]
                    val sZx4 = rZx[cIdx + rStepY]; val nZx4 = rZx[cIdx - rStepY]
                    val eZy = rZy[cIdx + rInt]; val wZy = rZy[cIdx - rInt]
                    val sZy4 = rZy[cIdx + rStepY]; val nZy4 = rZy[cIdx - rStepY]

                    val dEWx = eZx - wZx
                    val dEWy = eZy - wZy
                    val dSNx = sZx4 - nZx4
                    val dSNy = sZy4 - nZy4
                    val cDiff = abs(dEWx) + abs(dEWy) + abs(dSNx) + abs(dSNy)
                    if (cDiff < cardinalThresh) continue

                    val vx4 = dEWx + dSNy
                    val vy4 = dEWy - dSNx
                    val e4 = dEWx * dEWx + dEWy * dEWy + dSNx * dSNx + dSNy * dSNy
                    if (vx4 * vx4 + vy4 * vy4 < 0.28f * e4) continue

                    var sumZx = 0f
                    var sumZy = 0f
                    var sumLum = 0f

                    if (useNearest) {
                        for (k in 0 until RING_SAMPLES) {
                            val idx = cIdx + offNearest[k]
                            val vzx = rZx[idx]
                            val vzy = rZy[idx]
                            val vl = rLum[idx]
                            sZx[k] = vzx
                            sZy[k] = vzy
                            sumZx += vzx
                            sumZy += vzy
                            sumLum += vl
                        }
                    } else {
                        for (k in 0 until RING_SAMPLES) {
                            val i00 = cIdx + off00[k]
                            val i10 = i00 + 1
                            val i01 = i00 + w
                            val i11 = i01 + 1

                            val k00 = w00[k]
                            val k10 = w10[k]
                            val k01 = w01[k]
                            val k11 = w11[k]

                            val vzx = rZx[i00] * k00 + rZx[i10] * k10 + rZx[i01] * k01 + rZx[i11] * k11
                            val vzy = rZy[i00] * k00 + rZy[i10] * k10 + rZy[i01] * k01 + rZy[i11] * k11
                            val vl = rLum[i00] * k00 + rLum[i10] * k10 + rLum[i01] * k01 + rLum[i11] * k11

                            sZx[k] = vzx
                            sZy[k] = vzy
                            sumZx += vzx
                            sumZy += vzy
                            sumLum += vl
                        }
                    }

                    val meanZx = sumZx * invN
                    val meanZy = sumZy * invN
                    val meanLum = sumLum * invN

                    var vx = 0f
                    var vy = 0f
                    var energySqSum = 0f
                    for (k in 0 until RING_SAMPLES) {
                        val dzx = sZx[k] - meanZx
                        val dzy = sZy[k] - meanZy
                        energySqSum += dzx * dzx + dzy * dzy
                        val c = COS_12F[k]
                        val s = SIN_12F[k]
                        vx += dzx * c + dzy * s
                        vy += dzy * c - dzx * s
                    }

                    val rmsEnergy = sqrt(energySqSum * invN)
                    if (rmsEnergy < minChromaF) continue

                    vx *= invN
                    vy *= invN
                    val vMagSq = vx * vx + vy * vy
                    val vMag = sqrt(vMagSq)
                    val vortexNorm = vMag / (rmsEnergy + 1e-5f)
                    if (vortexNorm < 0.62f) continue

                    // Ring chromatic completeness + 4-quadrant vortex consistency.
                    val minChromaThreshSq = (0.28f * rmsEnergy) * (0.28f * rmsEnergy)
                    var chromaticSamples = 0
                    var q0 = 0f; var q1 = 0f; var q2 = 0f; var q3 = 0f
                    for (k in 0 until RING_SAMPLES) {
                        val dzx = sZx[k] - meanZx
                        val dzy = sZy[k] - meanZy
                        if (dzx * dzx + dzy * dzy >= minChromaThreshSq) {
                            chromaticSamples++
                        }
                        val c = COS_12F[k]
                        val s = SIN_12F[k]
                        val proj = dzx * (vx * c - vy * s) + dzy * (vx * s + vy * c)
                        when (k / 3) {
                            0 -> q0 += proj
                            1 -> q1 += proj
                            2 -> q2 += proj
                            else -> q3 += proj
                        }
                    }
                    if (chromaticSamples < 10) continue
                    val minQuadNorm = minOf(q0, q1, q2, q3) / (3f * vMagSq + 1e-9f)
                    if (minQuadNorm < 0.20f) continue

                    val cdx = cZx[cIdx] - meanZx
                    val cdy = cZy[cIdx] - meanZy
                    val cChromaDist = sqrt(cdx * cdx + cdy * cdy)
                    val neutralScore = (1f - cChromaDist / (rmsEnergy + 1e-5f)).coerceIn(0f, 1f)
                    val cY = cLum[cIdx] - meanLum
                    val contrastScore = (abs(cY) / 0.16f).coerceIn(0f, 1f)
                    val quadScore = (minQuadNorm / 0.65f).coerceIn(0f, 1f)
                    val r2 = vortexNorm * vortexNorm

                    val score = r2 *
                        (0.30f + 0.70f * neutralScore) *
                        (0.25f + 0.75f * contrastScore) *
                        (0.50f + 0.50f * quadScore)
                    if (score >= minScoreF) {
                        scores[cIdx] = score
                    }
                }
            }
        }

        // Extract 3x3 local maxima with quadratic sub-pixel interpolation in parallel across row strips.
        val chunkLists = arrayOfNulls<ArrayList<AnchorCandidate>>(h)
        Parallel.parallelRange(margin + 1, h - margin - 1, minChunkSize = 64) { yStart, yEnd ->
            val chunkPeaks = ArrayList<AnchorCandidate>()
            for (py in yStart until yEnd) {
                val rowOff = py * w
                for (px in (margin + 1) until (w - margin - 1)) {
                    val cIdx = rowOff + px
                    val sc = scores[cIdx]
                    if (sc < minScoreF) continue

                    val sL = scores[cIdx - 1]
                    val sR = scores[cIdx + 1]
                    val sU = scores[cIdx - w]
                    val sD = scores[cIdx + w]
                    if (sc < sL || sc < sR || sc < sU || sc < sD) continue
                    if (sc < scores[cIdx - w - 1] || sc < scores[cIdx - w + 1] ||
                        sc < scores[cIdx + w - 1] || sc < scores[cIdx + w + 1]
                    ) continue

                    val denomX = (sL - 2f * sc + sR).toDouble()
                    val denomY = (sU - 2f * sc + sD).toDouble()
                    val subX = if (denomX < -1e-9) (0.5 * (sL - sR) / denomX).coerceIn(-0.5, 0.5) else 0.0
                    val subY = if (denomY < -1e-9) (0.5 * (sU - sD) / denomY).coerceIn(-0.5, 0.5) else 0.0

                    val refinedLx = px + subX
                    val refinedLy = py + subY

                    val metrics = evaluateRing12(centerField, ringField, refinedLx, refinedLy, radius)
                    val fullX = (refinedLx + 0.5) * scaleFactor - 0.5
                    val fullY = (refinedLy + 0.5) * scaleFactor - 0.5

                    chunkPeaks.add(
                        AnchorCandidate(
                            x = fullX,
                            y = fullY,
                            radiusPx = radius * scaleFactor,
                            score = sc.toDouble(),
                            vortexMag = metrics.vortexMag,
                            vortexPhase = metrics.vortexPhase,
                            polarity = metrics.polarity,
                            centerContrast = metrics.centerContrast
                        )
                    )
                }
            }
            if (chunkPeaks.isNotEmpty()) {
                chunkLists[yStart] = chunkPeaks
            }
        }

        val localPeaks = ArrayList<AnchorCandidate>()
        for (list in chunkLists) {
            if (list != null) localPeaks.addAll(list)
        }

        if (localPeaks.size > 1600) {
            localPeaks.sortByDescending { it.score }
            out.addAll(localPeaks.subList(0, 1600))
        } else {
            out.addAll(localPeaks)
        }
    }

    private data class RingEval(
        val vortexMag: Double,
        val vortexPhase: Double,
        val polarity: Int,
        val centerContrast: Double
    )

    private fun evaluateRing12(
        centerField: ChromaticField,
        ringField: ChromaticField,
        lx: Double,
        ly: Double,
        radius: Double
    ): RingEval {
        val buf = FloatArray(3)
        var sumZx = 0.0
        var sumZy = 0.0
        var sumLum = 0.0
        val sZx = DoubleArray(RING_SAMPLES)
        val sZy = DoubleArray(RING_SAMPLES)

        for (k in 0 until RING_SAMPLES) {
            ringField.sampleBilinear(lx + radius * COS_12[k], ly + radius * SIN_12[k], buf)
            sZx[k] = buf[0].toDouble()
            sZy[k] = buf[1].toDouble()
            sumZx += buf[0]
            sumZy += buf[1]
            sumLum += buf[2]
        }

        val invN = 1.0 / RING_SAMPLES
        val meanZx = sumZx * invN
        val meanZy = sumZy * invN
        val meanLum = sumLum * invN

        var vx = 0.0
        var vy = 0.0
        for (k in 0 until RING_SAMPLES) {
            val dzx = sZx[k] - meanZx
            val dzy = sZy[k] - meanZy
            vx += dzx * COS_12[k] + dzy * SIN_12[k]
            vy += dzy * COS_12[k] - dzx * SIN_12[k]
        }
        vx *= invN
        vy *= invN

        centerField.sampleBilinear(lx, ly, buf)
        val cY = buf[2].toDouble() - meanLum
        return RingEval(
            vortexMag = hypot(vx, vy),
            vortexPhase = atan2(vy, vx),
            polarity = if (cY >= 0.0) 1 else -1,
            centerContrast = cY
        )
    }

    /**
     * Zero-allocation Float-only circular vortex score + center polarity sign (+score for pol=+1,
     * -score for pol=-1, 0f if rejected). Safe to call concurrently from worker threads when each
     * caller passes its own [sZx]/[sZy] scratch arrays of size >= [RING_SAMPLES].
     */
    fun evalAnchorScoreFast(
        field: ChromaticField,
        cx: Double,
        cy: Double,
        radiusPx: Double,
        sZx: FloatArray,
        sZy: FloatArray
    ): Float {
        val w = field.width
        val h = field.height
        val margin = radiusPx + 1.0
        if (cx < margin || cy < margin || cx > w - 1.0 - margin || cy > h - 1.0 - margin) {
            return 0f
        }
        val fZx = field.zx
        val fZy = field.zy
        val fLum = field.y
        val maxX = (w - 1).toDouble()
        val maxY = (h - 1).toDouble()
        val maxX0 = w - 2
        val maxY0 = h - 2

        var sumZx = 0f
        var sumZy = 0f
        var sumLum = 0f

        for (k in 0 until RING_SAMPLES) {
            val sx = (cx + radiusPx * COS_12[k]).coerceIn(0.0, maxX)
            val sy = (cy + radiusPx * SIN_12[k]).coerceIn(0.0, maxY)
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
            val i00 = y0 * w + x0
            val i10 = i00 + 1
            val i01 = i00 + w
            val i11 = i01 + 1

            val vzx = fZx[i00] * w00 + fZx[i10] * w10 + fZx[i01] * w01 + fZx[i11] * w11
            val vzy = fZy[i00] * w00 + fZy[i10] * w10 + fZy[i01] * w01 + fZy[i11] * w11
            val vl = fLum[i00] * w00 + fLum[i10] * w10 + fLum[i01] * w01 + fLum[i11] * w11
            sZx[k] = vzx
            sZy[k] = vzy
            sumZx += vzx
            sumZy += vzy
            sumLum += vl
        }

        val invN = 1f / RING_SAMPLES
        val meanZx = sumZx * invN
        val meanZy = sumZy * invN
        val meanLum = sumLum * invN
        var vx = 0f
        var vy = 0f
        var energySq = 0f
        for (k in 0 until RING_SAMPLES) {
            val dzx = sZx[k] - meanZx
            val dzy = sZy[k] - meanZy
            energySq += dzx * dzx + dzy * dzy
            val c = COS_12F[k]
            val s = SIN_12F[k]
            vx += dzx * c + dzy * s
            vy += dzy * c - dzx * s
        }
        val rmsEnergy = sqrt(energySq * invN)
        if (rmsEnergy < 0.04f) return 0f
        vx *= invN
        vy *= invN
        val vortexNorm = sqrt(vx * vx + vy * vy) / (rmsEnergy + 1e-5f)
        if (vortexNorm < 0.50f) return 0f

        val ccx = cx.coerceIn(0.0, maxX)
        val ccy = cy.coerceIn(0.0, maxY)
        val cx0 = ccx.toInt().coerceIn(0, maxX0)
        val cy0 = ccy.toInt().coerceIn(0, maxY0)
        val cfx = (ccx - cx0).toFloat()
        val cfy = (ccy - cy0).toFloat()
        val comFx = 1f - cfx
        val comFy = 1f - cfy
        val cw00 = comFx * comFy
        val cw10 = cfx * comFy
        val cw01 = comFx * cfy
        val cw11 = cfx * cfy
        val ci00 = cy0 * w + cx0
        val ci10 = ci00 + 1
        val ci01 = ci00 + w
        val ci11 = ci01 + 1

        val cZx = fZx[ci00] * cw00 + fZx[ci10] * cw10 + fZx[ci01] * cw01 + fZx[ci11] * cw11
        val cZy = fZy[ci00] * cw00 + fZy[ci10] * cw10 + fZy[ci01] * cw01 + fZy[ci11] * cw11
        val cLum = fLum[ci00] * cw00 + fLum[ci10] * cw10 + fLum[ci01] * cw01 + fLum[ci11] * cw11

        val cdx = cZx - meanZx
        val cdy = cZy - meanZy
        val cDist = sqrt(cdx * cdx + cdy * cdy)
        val neutralScore = (1f - cDist / (rmsEnergy + 1e-5f)).coerceIn(0f, 1f)
        val cY = cLum - meanLum
        val contrastScore = (abs(cY) / 0.16f).coerceIn(0f, 1f)
        val score = (vortexNorm * vortexNorm) * (0.30f + 0.70f * neutralScore) * (0.25f + 0.75f * contrastScore)
        return if (cY >= 0f) score else -score
    }

    /**
     * Fast single-point circular vortex score + center polarity check for coarse tracked burst search.
     */
    fun evalAnchorScore(
        field: ChromaticField,
        cx: Double,
        cy: Double,
        radiusPx: Double
    ): Pair<Double, Int> {
        val sZx = FloatArray(RING_SAMPLES)
        val sZy = FloatArray(RING_SAMPLES)
        val signed = evalAnchorScoreFast(field, cx, cy, radiusPx, sZx, sZy)
        return if (signed == 0f) {
            0.0 to 1
        } else if (signed > 0f) {
            signed.toDouble() to 1
        } else {
            (-signed).toDouble() to -1
        }
    }

    /**
     * Sub-pixel refinement in the anchor's unwarped local coordinate frame using the
     * estimated local 2x2 canonical-to-image Jacobian (jux, juy, jvx, jvy).
     */
    fun refineSubpixel(
        field: ChromaticField,
        initialX: Double,
        initialY: Double,
        jux: Double,
        juy: Double,
        jvx: Double,
        jvy: Double,
        type: LatticeType,
        steps: DoubleArray = DEFAULT_REFINE_STEPS
    ): RefinedAnchor {
        val ringR = 0.88
        val centerOffsetsU = doubleArrayOf(0.0, 0.26, -0.26, 0.0, 0.0)
        val centerOffsetsV = doubleArrayOf(0.0, 0.0, 0.0, 0.26, -0.26)
        val centerWeights = floatArrayOf(0.40f, 0.15f, 0.15f, 0.15f, 0.15f)
        val sZx = FloatArray(RING_SAMPLES)
        val sZy = FloatArray(RING_SAMPLES)
        val w = field.width
        val h = field.height
        val fZx = field.zx
        val fZy = field.zy
        val fLum = field.y
        val maxX = (w - 1).toDouble()
        val maxY = (h - 1).toDouble()
        val maxX0 = (w - 2).coerceAtLeast(0)
        val maxY0 = (h - 2).coerceAtLeast(0)
        val singlePx = w == 1 || h == 1
        val invN = 1f / RING_SAMPLES

        val ringDx = DoubleArray(RING_SAMPLES)
        val ringDy = DoubleArray(RING_SAMPLES)
        for (k in 0 until RING_SAMPLES) {
            val du = ringR * COS_12[k]
            val dv = ringR * SIN_12[k]
            ringDx[k] = jux * du + jvx * dv
            ringDy[k] = juy * du + jvy * dv
        }
        val ctrDx = DoubleArray(5) { m -> jux * centerOffsetsU[m] + jvx * centerOffsetsV[m] }
        val ctrDy = DoubleArray(5) { m -> juy * centerOffsetsU[m] + jvy * centerOffsetsV[m] }

        fun evalRingAndCenter(cx: Double, cy: Double): Triple<Float, Int, Double> {
            var sumZx = 0f
            var sumZy = 0f
            var sumLum = 0f

            if (singlePx) {
                for (k in 0 until RING_SAMPLES) {
                    val ix = (cx + ringDx[k]).toInt().coerceIn(0, w - 1)
                    val iy = (cy + ringDy[k]).toInt().coerceIn(0, h - 1)
                    val idx = iy * w + ix
                    val vzx = fZx[idx]
                    val vzy = fZy[idx]
                    val vl = fLum[idx]
                    sZx[k] = vzx
                    sZy[k] = vzy
                    sumZx += vzx
                    sumZy += vzy
                    sumLum += vl
                }
            } else {
                for (k in 0 until RING_SAMPLES) {
                    val px = (cx + ringDx[k]).coerceIn(0.0, maxX)
                    val py = (cy + ringDy[k]).coerceIn(0.0, maxY)
                    val x0 = px.toInt().coerceIn(0, maxX0)
                    val y0 = py.toInt().coerceIn(0, maxY0)
                    val fx = (px - x0).toFloat()
                    val fy = (py - y0).toFloat()
                    val omFx = 1f - fx
                    val omFy = 1f - fy
                    val w00 = omFx * omFy
                    val w10 = fx * omFy
                    val w01 = omFx * fy
                    val w11 = fx * fy
                    val i00 = y0 * w + x0
                    val i10 = i00 + 1
                    val i01 = i00 + w
                    val i11 = i01 + 1

                    val vzx = fZx[i00] * w00 + fZx[i10] * w10 + fZx[i01] * w01 + fZx[i11] * w11
                    val vzy = fZy[i00] * w00 + fZy[i10] * w10 + fZy[i01] * w01 + fZy[i11] * w11
                    val vl = fLum[i00] * w00 + fLum[i10] * w10 + fLum[i01] * w01 + fLum[i11] * w11
                    sZx[k] = vzx
                    sZy[k] = vzy
                    sumZx += vzx
                    sumZy += vzy
                    sumLum += vl
                }
            }

            val meanZx = sumZx * invN
            val meanZy = sumZy * invN
            val meanLum = sumLum * invN

            var vx = 0f
            var vy = 0f
            var energySq = 0f
            for (k in 0 until RING_SAMPLES) {
                val dzx = sZx[k] - meanZx
                val dzy = sZy[k] - meanZy
                energySq += dzx * dzx + dzy * dzy
                val c = COS_12F[k]
                val s = SIN_12F[k]
                vx += dzx * c + dzy * s
                vy += dzy * c - dzx * s
            }
            vx *= invN
            vy *= invN

            val vMagSq = vx * vx + vy * vy
            val rmsEnergy = sqrt(energySq * invN)
            if (rmsEnergy < 0.02f) return Triple(0f, 1, 0.0)

            val vortexNorm = sqrt(vMagSq) / (rmsEnergy + 1e-5f)

            var q0 = 0f; var q1 = 0f; var q2 = 0f; var q3 = 0f
            for (k in 0 until RING_SAMPLES) {
                val dzx = sZx[k] - meanZx
                val dzy = sZy[k] - meanZy
                val c = COS_12F[k]
                val s = SIN_12F[k]
                val proj = dzx * (vx * c - vy * s) + dzy * (vx * s + vy * c)
                when (k / 3) {
                    0 -> q0 += proj
                    1 -> q1 += proj
                    2 -> q2 += proj
                    else -> q3 += proj
                }
            }
            val minQuadNorm = minOf(q0, q1, q2, q3) / (3f * vMagSq + 1e-9f)
            val quadScore = (minQuadNorm / 0.65f).coerceIn(0f, 1f)

            var cNeutralSum = 0f
            var cLumSum = 0f
            var cCenterContrastSum = 0f
            val invRms = 1f / (rmsEnergy + 1e-5f)
            if (singlePx) {
                for (m in 0 until 5) {
                    val ix = (cx + ctrDx[m]).toInt().coerceIn(0, w - 1)
                    val iy = (cy + ctrDy[m]).toInt().coerceIn(0, h - 1)
                    val idx = iy * w + ix
                    val cw = centerWeights[m]
                    val dx = fZx[idx] - meanZx
                    val dy = fZy[idx] - meanZy
                    val dist = sqrt(dx * dx + dy * dy)
                    cNeutralSum += cw * (1f - dist * invRms).coerceIn(0f, 1f)
                    val lumDiff = fLum[idx] - meanLum
                    cLumSum += cw * lumDiff
                    cCenterContrastSum += cw * (abs(lumDiff) / 0.16f).coerceIn(0f, 1f)
                }
            } else {
                for (m in 0 until 5) {
                    val px = (cx + ctrDx[m]).coerceIn(0.0, maxX)
                    val py = (cy + ctrDy[m]).coerceIn(0.0, maxY)
                    val x0 = px.toInt().coerceIn(0, maxX0)
                    val y0 = py.toInt().coerceIn(0, maxY0)
                    val fx = (px - x0).toFloat()
                    val fy = (py - y0).toFloat()
                    val omFx = 1f - fx
                    val omFy = 1f - fy
                    val w00 = omFx * omFy
                    val w10 = fx * omFy
                    val w01 = omFx * fy
                    val w11 = fx * fy
                    val i00 = y0 * w + x0
                    val i10 = i00 + 1
                    val i01 = i00 + w
                    val i11 = i01 + 1

                    val czx = fZx[i00] * w00 + fZx[i10] * w10 + fZx[i01] * w01 + fZx[i11] * w11
                    val czy = fZy[i00] * w00 + fZy[i10] * w10 + fZy[i01] * w01 + fZy[i11] * w11
                    val clum = fLum[i00] * w00 + fLum[i10] * w10 + fLum[i01] * w01 + fLum[i11] * w11

                    val cw = centerWeights[m]
                    val dx = czx - meanZx
                    val dy = czy - meanZy
                    val dist = sqrt(dx * dx + dy * dy)
                    cNeutralSum += cw * (1f - dist * invRms).coerceIn(0f, 1f)
                    val lumDiff = clum - meanLum
                    cLumSum += cw * lumDiff
                    cCenterContrastSum += cw * (abs(lumDiff) / 0.16f).coerceIn(0f, 1f)
                }
            }

            val r2 = vortexNorm * vortexNorm
            val score = r2 *
                (0.30f + 0.70f * cNeutralSum) *
                (0.25f + 0.75f * cCenterContrastSum) *
                (0.50f + 0.50f * quadScore)
            val pol = if (cLumSum >= 0f) 1 else -1
            return Triple(score, pol, atan2(vy.toDouble(), vx.toDouble()))
        }

        fun evalScoreOnly(cx: Double, cy: Double): Double {
            return evalRingAndCenter(cx, cy).first.toDouble()
        }

        var bestU = 0.0
        var bestV = 0.0
        val gridScores = DoubleArray(25)

        for (step in steps) {
            var curBestScore = -1.0
            var idx = 0
            for (dvIdx in -2..2) {
                for (duIdx in -2..2) {
                    val u = bestU + duIdx * step
                    val v = bestV + dvIdx * step
                    val px = initialX + jux * u + jvx * v
                    val py = initialY + juy * u + jvy * v
                    val sc = evalScoreOnly(px, py)
                    gridScores[idx++] = sc
                    if (sc > curBestScore) curBestScore = sc
                }
            }
            var sumU = 0.0
            var sumV = 0.0
            var wSum = 0.0
            idx = 0
            val tieThresh = curBestScore - 1e-4
            for (dvIdx in -2..2) {
                for (duIdx in -2..2) {
                    val sc = gridScores[idx++]
                    if (sc >= tieThresh) {
                        val u = bestU + duIdx * step
                        val v = bestV + dvIdx * step
                        sumU += u * sc
                        sumV += v * sc
                        wSum += sc
                    }
                }
            }
            if (wSum > 0.0) {
                bestU = sumU / wSum
                bestV = sumV / wSum
            }
        }

        // Final 2D quadratic fit around (bestU, bestV) with step = 0.025 canonical cells.
        val hStep = 0.025
        val s00 = evalScoreOnly(initialX + jux * bestU + jvx * bestV, initialY + juy * bestU + jvy * bestV)
        val sL = evalScoreOnly(initialX + jux * (bestU - hStep) + jvx * bestV, initialY + juy * (bestU - hStep) + jvy * bestV)
        val sR = evalScoreOnly(initialX + jux * (bestU + hStep) + jvx * bestV, initialY + juy * (bestU + hStep) + jvy * bestV)
        val sU = evalScoreOnly(initialX + jux * bestU + jvx * (bestV - hStep), initialY + juy * bestU + jvy * (bestV - hStep))
        val sD = evalScoreOnly(initialX + jux * bestU + jvx * (bestV + hStep), initialY + juy * bestU + jvy * (bestV + hStep))

        val denomU = sL - 2.0 * s00 + sR
        val denomV = sU - 2.0 * s00 + sD
        if (denomU < -1e-9) {
            bestU += (0.5 * (sL - sR) / denomU).coerceIn(-0.5, 0.5) * hStep
        }
        if (denomV < -1e-9) {
            bestV += (0.5 * (sU - sD) / denomV).coerceIn(-0.5, 0.5) * hStep
        }

        val finalX = initialX + jux * bestU + jvx * bestV
        val finalY = initialY + juy * bestU + jvy * bestV
        val (finalScore, finalPol, finalPhase) = evalRingAndCenter(finalX, finalY)

        return RefinedAnchor(
            x = finalX,
            y = finalY,
            score = finalScore.toDouble(),
            polarity = finalPol,
            vortexPhase = finalPhase
        )
    }
}
