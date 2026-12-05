package r3.quorum.sim

import r3.quorum.core.grid.GridRenderer
import r3.quorum.core.grid.GridSpec
import r3.quorum.core.grid.Point2D
import r3.quorum.core.image.RgbImage
import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.random.Random

data class GlareSpot(
    val cxFrac: Double,
    val cyFrac: Double,
    val radiusFrac: Double,
    val intensity: Float
)

data class DistortionConfig(
    val outputWidth: Int = 800,
    val outputHeight: Int = 600,
    val scalePxPerCell: Double = 5.0,
    val rotationDeg: Double = 0.0,
    val tiltXDeg: Double = 0.0,
    val tiltYDeg: Double = 0.0,
    val radialK1: Double = 0.0,
    val radialK2: Double = 0.0,
    val curlAmpCells: Double = 0.0,
    val curlCyclesX: Double = 1.0,
    val curlCyclesY: Double = 0.5,
    val shiftXpx: Double = 0.0,
    val shiftYpx: Double = 0.0,
    val blurSigmaPx: Double = 0.0,
    val simulateCmykPrint: Boolean = false,
    val simulateBayerDemosaic: Boolean = false,
    val vignetteStrength: Double = 0.0,
    val illuminationGradX: Double = 0.0,
    val illuminationGradY: Double = 0.0,
    val wbR: Float = 1.0f,
    val wbG: Float = 1.0f,
    val wbB: Float = 1.0f,
    val glareSpots: List<GlareSpot> = emptyList(),
    val noiseSigma: Float = 0.0f,
    val quantize8BitSrgb: Boolean = false,
    val backgroundClutter: Boolean = false,
    val quietZoneWhite: Boolean = true,
    val seed: Long = 1001L
)

data class SimulatedCapture(
    val linearImage: RgbImage,
    val groundTruthCanonicalToImage: (Double, Double) -> Point2D
)

object OpticalChannelSimulator {

    fun simulate(
        spec: GridSpec,
        cellRgb: FloatArray,
        config: DistortionConfig
    ): SimulatedCapture {
        val w = config.outputWidth
        val h = config.outputHeight
        val bounds = spec.canonicalBounds()
        val uc = bounds.centerX
        val vc = bounds.centerY
        val bw = max(1.0, bounds.width)
        val bh = max(1.0, bounds.height)

        val rz = Math.toRadians(config.rotationDeg)
        val rx = Math.toRadians(config.tiltXDeg)
        val ry = Math.toRadians(config.tiltYDeg)

        val cz = cos(rz); val sz = sin(rz)
        val cx = cos(rx); val sx = sin(rx)
        val cy = cos(ry); val sy = sin(ry)

        // Combined 3D rotation matrix R = Ry * Rx * Rz applied to (x3, y3, 0).
        // First Rz: (x1, y1, 0) = (cz*x - sz*y, sz*x + cz*y, 0)
        // Then Rx: (x2, y2, z2) = (x1, cx*y1, sx*y1)
        // Then Ry: (x3, y3, z3) = (cy*x2 + sy*z2, y2, -sy*x2 + cy*z2)
        val m00 = cy * cz + sy * sx * sz
        val m01 = -cy * sz + sy * sx * cz
        val m10 = cx * sz
        val m11 = cx * cz
        val m20 = -sy * cz + cy * sx * sz
        val m21 = sy * sz + cy * sx * cz

        val focal = max(w, h) * 1.45
        val centerPxX = w * 0.5
        val centerPxY = h * 0.5
        val halfDiag = 0.5 * hypot(w.toDouble(), h.toDouble())
        val scale = config.scalePxPerCell

        // Precompute exact 2D planar homography H (without curl or radial distortion) and its inverse
        // for rock-solid Newton initialization.
        val shiftX = centerPxX + config.shiftXpx
        val shiftY = centerPxY + config.shiftYpx
        // H maps (du * scale, dv * scale, 1) -> (hx, hy, hw):
        // hx = focal * (m00*X + m01*Y) + shiftX * (m20*X + m21*Y + focal)
        // hy = focal * (m10*X + m11*Y) + shiftY * (m20*X + m21*Y + focal)
        // hw = m20*X + m21*Y + focal
        val h00 = focal * m00 + shiftX * m20
        val h01 = focal * m01 + shiftX * m21
        val h02 = shiftX * focal
        val h10 = focal * m10 + shiftY * m20
        val h11 = focal * m11 + shiftY * m21
        val h12 = shiftY * focal
        val h20 = m20
        val h21 = m21
        val h22 = focal
        val invH = invert3x3(h00, h01, h02, h10, h11, h12, h20, h21, h22)

        val curlAmp = config.curlAmpCells
        val curlKx = 2.0 * PI * config.curlCyclesX / bw
        val curlKy = 2.0 * PI * config.curlCyclesY / bh
        val curlHx = PI * config.curlCyclesX / bw
        val curlHy = PI * config.curlCyclesY / bh
        val k1 = config.radialK1
        val k2 = config.radialK2

        fun forwardInto(u: Double, v: Double, outXy: DoubleArray) {
            val du = u - uc
            val dv = v - vc
            val uCurled = if (curlAmp != 0.0) {
                du + curlAmp * sin(curlKx * du + 0.4) * cos(curlHy * dv)
            } else du
            val vCurled = if (curlAmp != 0.0) {
                dv + curlAmp * cos(curlKy * dv - 0.3) * sin(curlHx * du)
            } else dv

            val px3 = uCurled * scale
            val py3 = vCurled * scale

            val rx3 = m00 * px3 + m01 * py3
            val ry3 = m10 * px3 + m11 * py3
            val rz3 = m20 * px3 + m21 * py3
            val denom = max(focal * 0.2, focal + rz3)
            val persp = focal / denom

            val ix0 = centerPxX + config.shiftXpx + rx3 * persp
            val iy0 = centerPxY + config.shiftYpx + ry3 * persp

            if (k1 == 0.0 && k2 == 0.0) {
                outXy[0] = ix0
                outXy[1] = iy0
            } else {
                val dx = ix0 - centerPxX
                val dy = iy0 - centerPxY
                val nx = dx / halfDiag
                val ny = dy / halfDiag
                val r2 = nx * nx + ny * ny
                val rf = 1.0 + k1 * r2 + k2 * r2 * r2
                outXy[0] = centerPxX + dx * rf
                outXy[1] = centerPxY + dy * rf
            }
        }

        val groundTruthFn: (Double, Double) -> Point2D = { u, v ->
            val xy = DoubleArray(2)
            forwardInto(u, v, xy)
            Point2D(xy[0], xy[1])
        }

        val imgR = FloatArray(w * h)
        val imgG = FloatArray(w * h)
        val imgB = FloatArray(w * h)
        val quietColor = if (config.quietZoneWhite) floatArrayOf(1f, 1f, 1f) else floatArrayOf(0.02f, 0.02f, 0.02f)

        val qMinU = bounds.minX - spec.quietZoneCells
        val qMaxU = bounds.maxX + spec.quietZoneCells
        val qMinV = bounds.minY - spec.quietZoneCells
        val qMaxV = bounds.maxY + spec.quietZoneCells

        val rgbBuf = FloatArray(3)
        val p0 = DoubleArray(2)
        val pU = DoubleArray(2)
        val pV = DoubleArray(2)
        val eps = 1e-3

        for (py in 0 until h) {
            val rowOff = py * w
            for (px in 0 until w) {
                // Undo radial distortion approximately for clean Newton initial guess.
                var ixApprox = px.toDouble()
                var iyApprox = py.toDouble()
                if (k1 != 0.0 || k2 != 0.0) {
                    val dx = px - centerPxX
                    val dy = py - centerPxY
                    val r2 = (dx * dx + dy * dy) / (halfDiag * halfDiag)
                    val rf = (1.0 + k1 * r2 + k2 * r2 * r2).coerceAtLeast(0.35)
                    ixApprox = centerPxX + dx / rf
                    iyApprox = centerPxY + dy / rf
                }

                val hw = invH[6] * ixApprox + invH[7] * iyApprox + invH[8]
                val safeHw = if (kotlin.math.abs(hw) < 1e-9) 1e-9 else hw
                var u = uc + (invH[0] * ixApprox + invH[1] * iyApprox + invH[2]) / (safeHw * scale)
                var v = vc + (invH[3] * ixApprox + invH[4] * iyApprox + invH[5]) / (safeHw * scale)

                // 6 Newton-Raphson iterations to invert curl + perspective + radial distortion exactly.
                for (iter in 0 until 6) {
                    forwardInto(u, v, p0)
                    val errX = px - p0[0]
                    val errY = py - p0[1]
                    if (errX * errX + errY * errY < 1e-10) break

                    forwardInto(u + eps, v, pU)
                    forwardInto(u, v + eps, pV)
                    val j00 = (pU[0] - p0[0]) / eps
                    val j10 = (pU[1] - p0[1]) / eps
                    val j01 = (pV[0] - p0[0]) / eps
                    val j11 = (pV[1] - p0[1]) / eps
                    val det = j00 * j11 - j01 * j10
                    if (kotlin.math.abs(det) < 1e-9) break
                    val duStep = (j11 * errX - j01 * errY) / det
                    val dvStep = (-j10 * errX + j00 * errY) / det
                    u += duStep.coerceIn(-10.0, 10.0)
                    v += dvStep.coerceIn(-10.0, 10.0)
                }

                if (config.backgroundClutter && (u < qMinU || u > qMaxU || v < qMinV || v > qMaxV)) {
                    // Colorful textured clutter outside the quiet zone.
                    val bx = kotlin.math.floor(u * 0.45).toInt()
                    val by = kotlin.math.floor(v * 0.45).toInt()
                    val checker = ((bx + by) and 1) == 0
                    val waveR = 0.5 + 0.45 * sin(u * 0.7 + v * 0.3)
                    val waveG = 0.5 + 0.45 * cos(u * 0.4 - v * 0.8)
                    val waveB = if (checker) 0.85 else 0.15
                    rgbBuf[0] = waveR.toFloat()
                    rgbBuf[1] = waveG.toFloat()
                    rgbBuf[2] = waveB.toFloat()
                } else {
                    GridRenderer.sampleCanonical(spec, cellRgb, u, v, quietColor, rgbBuf)
                }

                val idx = rowOff + px
                imgR[idx] = rgbBuf[0]
                imgG[idx] = rgbBuf[1]
                imgB[idx] = rgbBuf[2]
            }
        }

        // 1. Optional CMYK print gamut compression + crosstalk + paper base tint.
        if (config.simulateCmykPrint) {
            val n = w * h
            for (i in 0 until n) {
                val r0 = imgR[i]
                val g0 = imgG[i]
                val b0 = imgB[i]
                imgR[i] = (0.04f + 0.88f * (0.86f * r0 + 0.10f * g0 + 0.04f * b0)).coerceIn(0f, 1f)
                imgG[i] = (0.04f + 0.86f * (0.08f * r0 + 0.80f * g0 + 0.12f * b0)).coerceIn(0f, 1f)
                imgB[i] = (0.04f + 0.84f * (0.06f * r0 + 0.14f * g0 + 0.74f * b0)).coerceIn(0f, 1f)
            }
        }

        var image = RgbImage(w, h, imgR, imgG, imgB)

        // 2. Optical PSF blur.
        if (config.blurSigmaPx > 0.05) {
            image = applyGaussianBlur(image, config.blurSigmaPx)
        }

        // 3. Optional Bayer RGGB mosaic + bilinear demosaicing.
        if (config.simulateBayerDemosaic) {
            image = applyBayerDemosaic(image)
        }

        // 4. Illumination gradient, vignetting, white balance, glare clipping, and noise.
        val outR = image.r
        val outG = image.g
        val outB = image.b
        val rng = Random(config.seed)
        val hasGlare = config.glareSpots.isNotEmpty()
        val hasNoise = config.noiseSigma > 0f

        for (py in 0 until h) {
            val ny = py.toDouble() / h - 0.5
            val fy = py.toDouble() / h
            val rowOff = py * w
            for (px in 0 until w) {
                val nx = px.toDouble() / w - 0.5
                val fx = px.toDouble() / w
                val r2 = nx * nx + ny * ny
                val grad = (1.0 + config.illuminationGradX * nx + config.illuminationGradY * ny).coerceAtLeast(0.15)
                val vig = (1.0 - config.vignetteStrength * r2 * 2.0).coerceAtLeast(0.15)
                val illum = (grad * vig).toFloat()

                val idx = rowOff + px
                var rVal = outR[idx] * illum * config.wbR
                var gVal = outG[idx] * illum * config.wbG
                var bVal = outB[idx] * illum * config.wbB

                if (hasGlare) {
                    var gAdd = 0f
                    for (spot in config.glareSpots) {
                        val dx = fx - spot.cxFrac
                        val dy = fy - spot.cyFrac
                        val sig = spot.radiusFrac
                        gAdd += (spot.intensity * exp(-(dx * dx + dy * dy) / (2.0 * sig * sig))).toFloat()
                    }
                    rVal += gAdd
                    gVal += gAdd
                    bVal += gAdd
                }

                if (hasNoise) {
                    rVal += (nextGaussian(rng) * config.noiseSigma).toFloat()
                    gVal += (nextGaussian(rng) * config.noiseSigma).toFloat()
                    bVal += (nextGaussian(rng) * config.noiseSigma).toFloat()
                }

                outR[idx] = rVal.coerceIn(0f, 1f)
                outG[idx] = gVal.coerceIn(0f, 1f)
                outB[idx] = bVal.coerceIn(0f, 1f)
            }
        }

        // 5. Optional 8-bit sRGB round-trip quantization.
        if (config.quantize8BitSrgb) {
            val srgb = image.toSrgb()
            val n = w * h
            for (i in 0 until n) {
                srgb.r[i] = ((srgb.r[i].coerceIn(0f, 1f) * 255f).roundToInt() / 255f)
                srgb.g[i] = ((srgb.g[i].coerceIn(0f, 1f) * 255f).roundToInt() / 255f)
                srgb.b[i] = ((srgb.b[i].coerceIn(0f, 1f) * 255f).roundToInt() / 255f)
            }
            image = srgb.toLinear()
        }

        return SimulatedCapture(image, groundTruthFn)
    }

    private fun applyGaussianBlur(img: RgbImage, sigma: Double): RgbImage {
        val w = img.width
        val h = img.height
        val radius = ceil(3.0 * sigma).toInt().coerceAtLeast(1)
        val kernel = FloatArray(2 * radius + 1)
        var kSum = 0.0
        for (i in -radius..radius) {
            val v = exp(-(i * i) / (2.0 * sigma * sigma))
            kernel[i + radius] = v.toFloat()
            kSum += v
        }
        val invSum = (1.0 / kSum).toFloat()
        for (i in kernel.indices) kernel[i] *= invSum

        val n = w * h
        val tmpR = FloatArray(n)
        val tmpG = FloatArray(n)
        val tmpB = FloatArray(n)

        for (y in 0 until h) {
            val off = y * w
            for (x in 0 until w) {
                var sr = 0f; var sg = 0f; var sb = 0f
                for (k in -radius..radius) {
                    val sx = (x + k).coerceIn(0, w - 1)
                    val kw = kernel[k + radius]
                    val idx = off + sx
                    sr += img.r[idx] * kw
                    sg += img.g[idx] * kw
                    sb += img.b[idx] * kw
                }
                val dst = off + x
                tmpR[dst] = sr
                tmpG[dst] = sg
                tmpB[dst] = sb
            }
        }

        val outR = FloatArray(n)
        val outG = FloatArray(n)
        val outB = FloatArray(n)
        for (y in 0 until h) {
            val off = y * w
            for (x in 0 until w) {
                var sr = 0f; var sg = 0f; var sb = 0f
                for (k in -radius..radius) {
                    val sy = (y + k).coerceIn(0, h - 1)
                    val kw = kernel[k + radius]
                    val idx = sy * w + x
                    sr += tmpR[idx] * kw
                    sg += tmpG[idx] * kw
                    sb += tmpB[idx] * kw
                }
                val dst = off + x
                outR[dst] = sr
                outG[dst] = sg
                outB[dst] = sb
            }
        }
        return RgbImage(w, h, outR, outG, outB)
    }

    private fun applyBayerDemosaic(img: RgbImage): RgbImage {
        val w = img.width
        val h = img.height
        val n = w * h
        val cfa = FloatArray(n)
        for (y in 0 until h) {
            val rowOff = y * w
            val yOdd = (y and 1) == 1
            for (x in 0 until w) {
                val xOdd = (x and 1) == 1
                val idx = rowOff + x
                cfa[idx] = when {
                    !xOdd && !yOdd -> img.r[idx]
                    xOdd && yOdd -> img.b[idx]
                    else -> img.g[idx]
                }
            }
        }

        val outR = FloatArray(n)
        val outG = FloatArray(n)
        val outB = FloatArray(n)

        fun at(x: Int, y: Int): Float = cfa[y.coerceIn(0, h - 1) * w + x.coerceIn(0, w - 1)]

        for (y in 0 until h) {
            val rowOff = y * w
            val yOdd = (y and 1) == 1
            for (x in 0 until w) {
                val xOdd = (x and 1) == 1
                val idx = rowOff + x
                val c = cfa[idx]
                when {
                    !xOdd && !yOdd -> { // R pixel
                        outR[idx] = c
                        outG[idx] = 0.25f * (at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1))
                        outB[idx] = 0.25f * (at(x - 1, y - 1) + at(x + 1, y - 1) + at(x - 1, y + 1) + at(x + 1, y + 1))
                    }
                    xOdd && !yOdd -> { // G on R row
                        outR[idx] = 0.5f * (at(x - 1, y) + at(x + 1, y))
                        outG[idx] = c
                        outB[idx] = 0.5f * (at(x, y - 1) + at(x, y + 1))
                    }
                    !xOdd && yOdd -> { // G on B row
                        outR[idx] = 0.5f * (at(x, y - 1) + at(x, y + 1))
                        outG[idx] = c
                        outB[idx] = 0.5f * (at(x - 1, y) + at(x + 1, y))
                    }
                    else -> { // B pixel
                        outR[idx] = 0.25f * (at(x - 1, y - 1) + at(x + 1, y - 1) + at(x - 1, y + 1) + at(x + 1, y + 1))
                        outG[idx] = 0.25f * (at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1))
                        outB[idx] = c
                    }
                }
            }
        }
        return RgbImage(w, h, outR, outG, outB)
    }

    private fun invert3x3(
        a00: Double, a01: Double, a02: Double,
        a10: Double, a11: Double, a12: Double,
        a20: Double, a21: Double, a22: Double
    ): DoubleArray {
        val c00 = a11 * a22 - a12 * a21
        val c01 = -(a10 * a22 - a12 * a20)
        val c02 = a10 * a21 - a11 * a20
        val c10 = -(a01 * a22 - a02 * a21)
        val c11 = a00 * a22 - a02 * a20
        val c12 = -(a00 * a21 - a01 * a20)
        val c20 = a01 * a12 - a02 * a11
        val c21 = -(a00 * a12 - a02 * a10)
        val c22 = a00 * a11 - a01 * a10
        val det = a00 * c00 + a01 * c01 + a02 * c02
        val invDet = if (kotlin.math.abs(det) < 1e-12) 1.0 else 1.0 / det
        return doubleArrayOf(
            c00 * invDet, c10 * invDet, c20 * invDet,
            c01 * invDet, c11 * invDet, c21 * invDet,
            c02 * invDet, c12 * invDet, c22 * invDet
        )
    }

    private fun nextGaussian(rng: Random): Double {
        val u1 = rng.nextDouble().coerceAtLeast(1e-12)
        val u2 = rng.nextDouble()
        return kotlin.math.sqrt(-2.0 * kotlin.math.ln(u1)) * cos(2.0 * PI * u2)
    }
}
