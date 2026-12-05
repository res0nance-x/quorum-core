package r3.quorum.core.image

import r3.quorum.core.util.Parallel
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Lightweight linear/sRGB planar float image buffer for platform-independent optical DSP.
 */
class RgbImage(
    val width: Int,
    val height: Int,
    val r: FloatArray = FloatArray(width * height),
    val g: FloatArray = FloatArray(width * height),
    val b: FloatArray = FloatArray(width * height)
) {
    init {
        require(width > 0 && height > 0) { "Image dimensions must be positive: ${width}x$height" }
        val expected = width * height
        require(r.size == expected && g.size == expected && b.size == expected) {
            "Channel buffer size mismatch for ${width}x$height"
        }
    }

    fun sampleBilinear(x: Double, y: Double, out: FloatArray) {
        if (width == 1 || height == 1) {
            val ix = x.toInt().coerceIn(0, width - 1)
            val iy = y.toInt().coerceIn(0, height - 1)
            val idx = iy * width + ix
            out[0] = r[idx]
            out[1] = g[idx]
            out[2] = b[idx]
            return
        }
        val cx = x.coerceIn(0.0, (width - 1).toDouble())
        val cy = y.coerceIn(0.0, (height - 1).toDouble())
        val x0 = cx.toInt().coerceIn(0, width - 2)
        val y0 = cy.toInt().coerceIn(0, height - 2)
        val fx = (cx - x0).toFloat()
        val fy = (cy - y0).toFloat()

        val i00 = y0 * width + x0
        val i10 = i00 + 1
        val i01 = i00 + width
        val i11 = i01 + 1

        val oneMinusFx = 1f - fx
        val oneMinusFy = 1f - fy
        val w00 = oneMinusFx * oneMinusFy
        val w10 = fx * oneMinusFy
        val w01 = oneMinusFx * fy
        val w11 = fx * fy

        out[0] = r[i00] * w00 + r[i10] * w10 + r[i01] * w01 + r[i11] * w11
        out[1] = g[i00] * w00 + g[i10] * w10 + g[i01] * w01 + g[i11] * w11
        out[2] = b[i00] * w00 + b[i10] * w10 + b[i01] * w01 + b[i11] * w11
    }

    fun toLinear(): RgbImage {
        val n = width * height
        val lr = FloatArray(n)
        val lg = FloatArray(n)
        val lb = FloatArray(n)
        val lut = SRGB_FLOAT_TO_LINEAR_LUT
        val scale = LUT_SIZE.toFloat()
        for (i in 0 until n) {
            lr[i] = lutSample(lut, r[i], scale)
            lg[i] = lutSample(lut, g[i], scale)
            lb[i] = lutSample(lut, b[i], scale)
        }
        return RgbImage(width, height, lr, lg, lb)
    }

    fun toSrgb(): RgbImage {
        val n = width * height
        val sr = FloatArray(n)
        val sg = FloatArray(n)
        val sb = FloatArray(n)
        val lut = LINEAR_TO_SRGB_LUT
        val scale = LUT_SIZE.toFloat()
        for (i in 0 until n) {
            sr[i] = lutSample(lut, r[i], scale)
            sg[i] = lutSample(lut, g[i], scale)
            sb[i] = lutSample(lut, b[i], scale)
        }
        return RgbImage(width, height, sr, sg, sb)
    }

    /**
     * Converts this linear-light image to packed 0xAARRGGBB sRGB pixel integers.
     */
    fun toSrgbArgbPixels(): IntArray {
        val srgb = toSrgb()
        val n = width * height
        val pixels = IntArray(n)
        for (i in 0 until n) {
            val rv = (srgb.r[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt()
            val gv = (srgb.g[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt()
            val bv = (srgb.b[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt()
            pixels[i] = (0xFF shl 24) or (rv shl 16) or (gv shl 8) or bv
        }
        return pixels
    }

    fun copy(): RgbImage = RgbImage(width, height, r.copyOf(), g.copyOf(), b.copyOf())

    companion object {
        private const val LUT_SIZE = 4096

        private val SRGB_BYTE_TO_LINEAR = FloatArray(256) { i -> srgbToLinear(i / 255f) }
        private val SRGB_FLOAT_TO_LINEAR_LUT = FloatArray(LUT_SIZE + 1) { i ->
            srgbToLinear(i.toFloat() / LUT_SIZE.toFloat())
        }
        private val LINEAR_TO_SRGB_LUT = FloatArray(LUT_SIZE + 1) { i ->
            linearToSrgb(i.toFloat() / LUT_SIZE.toFloat())
        }

        private fun lutSample(lut: FloatArray, v: Float, scale: Float): Float {
            if (v <= 0f) return lut[0]
            if (v >= 1f) return lut[LUT_SIZE]
            val pos = v * scale
            val idx = pos.toInt()
            val frac = pos - idx
            val a = lut[idx]
            return a + (lut[idx + 1] - a) * frac
        }

        fun fromArgbPixelsToLinear(width: Int, height: Int, pixels: IntArray): RgbImage {
            val n = width * height
            require(pixels.size >= n) { "Pixel buffer smaller than ${width}x$height" }
            val lr = FloatArray(n)
            val lg = FloatArray(n)
            val lb = FloatArray(n)
            val lut = SRGB_BYTE_TO_LINEAR
            Parallel.parallelRange(0, n, minChunkSize = 65536) { s, e ->
                for (i in s until e) {
                    val p = pixels[i]
                    lr[i] = lut[(p ushr 16) and 0xFF]
                    lg[i] = lut[(p ushr 8) and 0xFF]
                    lb[i] = lut[p and 0xFF]
                }
            }
            return RgbImage(width, height, lr, lg, lb)
        }

        fun srgbToLinear(c: Float): Float {
            val v = c.coerceIn(0f, 1f)
            return if (v <= 0.04045f) {
                v / 12.92f
            } else {
                ((v + 0.055f) / 1.055f).toDouble().pow(2.4).toFloat()
            }
        }

        fun linearToSrgb(c: Float): Float {
            val v = c.coerceIn(0f, 1f)
            return if (v <= 0.0031308f) {
                v * 12.92f
            } else {
                (1.055 * v.toDouble().pow(1.0 / 2.4) - 0.055).toFloat()
            }
        }

        /**
         * Fast LUT-backed linear -> sRGB conversion that preserves negative values and
         * highlights > 1.0 smoothly rather than clipping at [0, 1].
         */
        fun linearToSrgbExtended(c: Float): Float {
            return when {
                c < 0f -> c * 2.5f
                c <= 1f -> lutSample(LINEAR_TO_SRGB_LUT, c, LUT_SIZE.toFloat())
                else -> 1f + (c - 1f) * 0.45f
            }
        }

        /**
         * Fast LUT-backed sRGB -> linear conversion matching [linearToSrgbExtended] outside [0, 1].
         */
        fun srgbToLinearExtended(c: Float): Float {
            return when {
                c < 0f -> c * 0.4f
                c <= 1f -> lutSample(SRGB_FLOAT_TO_LINEAR_LUT, c, LUT_SIZE.toFloat())
                else -> 1f + (c - 1f) / 0.45f
            }
        }
    }
}

/**
 * Zero-sum complex chromatic phasor field z = zx + i*zy plus linear luminance y.
 * Additive neutral glare (beta, beta, beta) cancels identically in (zx, zy).
 */
class ChromaticField(
    val width: Int,
    val height: Int,
    val zx: FloatArray,
    val zy: FloatArray,
    val y: FloatArray
) {
    fun sampleBilinear(x: Double, yPos: Double, out: FloatArray) {
        if (width == 1 || height == 1) {
            val ix = x.toInt().coerceIn(0, width - 1)
            val iy = yPos.toInt().coerceIn(0, height - 1)
            val idx = iy * width + ix
            out[0] = zx[idx]
            out[1] = zy[idx]
            out[2] = y[idx]
            return
        }
        val cx = x.coerceIn(0.0, (width - 1).toDouble())
        val cy = yPos.coerceIn(0.0, (height - 1).toDouble())
        val x0 = cx.toInt().coerceIn(0, width - 2)
        val y0 = cy.toInt().coerceIn(0, height - 2)
        val fx = (cx - x0).toFloat()
        val fy = (cy - y0).toFloat()

        val i00 = y0 * width + x0
        val i10 = i00 + 1
        val i01 = i00 + width
        val i11 = i01 + 1

        val oneMinusFx = 1f - fx
        val oneMinusFy = 1f - fy
        val w00 = oneMinusFx * oneMinusFy
        val w10 = fx * oneMinusFy
        val w01 = oneMinusFx * fy
        val w11 = fx * fy

        out[0] = zx[i00] * w00 + zx[i10] * w10 + zx[i01] * w01 + zx[i11] * w11
        out[1] = zy[i00] * w00 + zy[i10] * w10 + zy[i01] * w01 + zy[i11] * w11
        out[2] = y[i00] * w00 + y[i10] * w10 + y[i01] * w01 + y[i11] * w11
    }

    /**
     * Applies separable [0.25, 0.5, 0.25] smoothing horizontally then vertically.
     */
    fun smoothSeparable3(): ChromaticField {
        val n = width * height
        val tzX = FloatArray(n)
        val tzY = FloatArray(n)
        val tLum = FloatArray(n)

        Parallel.parallelRange(0, height, minChunkSize = 64) { rStart, rEnd ->
            for (row in rStart until rEnd) {
                val rowOff = row * width
                for (col in 0 until width) {
                    val cL = if (col > 0) col - 1 else 0
                    val cR = if (col + 1 < width) col + 1 else width - 1
                    val iL = rowOff + cL
                    val iC = rowOff + col
                    val iR = rowOff + cR
                    tzX[iC] = 0.25f * zx[iL] + 0.5f * zx[iC] + 0.25f * zx[iR]
                    tzY[iC] = 0.25f * zy[iL] + 0.5f * zy[iC] + 0.25f * zy[iR]
                    tLum[iC] = 0.25f * y[iL] + 0.5f * y[iC] + 0.25f * y[iR]
                }
            }
        }

        val outZx = FloatArray(n)
        val outZy = FloatArray(n)
        val outY = FloatArray(n)
        Parallel.parallelRange(0, height, minChunkSize = 64) { rStart, rEnd ->
            for (row in rStart until rEnd) {
                val rU = if (row > 0) row - 1 else 0
                val rD = if (row + 1 < height) row + 1 else height - 1
                val offU = rU * width
                val offC = row * width
                val offD = rD * width
                for (col in 0 until width) {
                    val iU = offU + col
                    val iC = offC + col
                    val iD = offD + col
                    outZx[iC] = 0.25f * tzX[iU] + 0.5f * tzX[iC] + 0.25f * tzX[iD]
                    outZy[iC] = 0.25f * tzY[iU] + 0.5f * tzY[iC] + 0.25f * tzY[iD]
                    outY[iC] = 0.25f * tLum[iU] + 0.5f * tLum[iC] + 0.25f * tLum[iD]
                }
            }
        }
        return ChromaticField(width, height, outZx, outZy, outY)
    }

    /**
     * 2x2 box downsample into (width / 2, height / 2).
     */
    fun downsample2x(): ChromaticField {
        val nw = width / 2
        val nh = height / 2
        require(nw > 0 && nh > 0) { "Cannot downsample ${width}x$height below 1x1" }
        val n = nw * nh
        val outZx = FloatArray(n)
        val outZy = FloatArray(n)
        val outY = FloatArray(n)
        Parallel.parallelRange(0, nh, minChunkSize = 64) { yStart, yEnd ->
            for (ny in yStart until yEnd) {
                val sy = ny * 2
                val row0 = sy * width
                val row1 = (sy + 1) * width
                val dstRow = ny * nw
                for (nx in 0 until nw) {
                    val sx = nx * 2
                    val i00 = row0 + sx
                    val i10 = i00 + 1
                    val i01 = row1 + sx
                    val i11 = i01 + 1
                    val dst = dstRow + nx
                    outZx[dst] = 0.25f * (zx[i00] + zx[i10] + zx[i01] + zx[i11])
                    outZy[dst] = 0.25f * (zy[i00] + zy[i10] + zy[i01] + zy[i11])
                    outY[dst] = 0.25f * (y[i00] + y[i10] + y[i01] + y[i11])
                }
            }
        }
        return ChromaticField(nw, nh, outZx, outZy, outY)
    }

    companion object {
        private val SQRT3_OVER_2 = (sqrt(3.0) / 2.0).toFloat()

        fun fromLinear(img: RgbImage): ChromaticField {
            val n = img.width * img.height
            val zx = FloatArray(n)
            val zy = FloatArray(n)
            val lum = FloatArray(n)
            val r = img.r
            val g = img.g
            val b = img.b
            val k = SQRT3_OVER_2
            Parallel.parallelRange(0, n, minChunkSize = 65536) { s, e ->
                for (i in s until e) {
                    val rv = r[i]
                    val gv = g[i]
                    val bv = b[i]
                    zx[i] = rv - 0.5f * gv - 0.5f * bv
                    zy[i] = k * (gv - bv)
                    lum[i] = 0.2126f * rv + 0.7152f * gv + 0.0722f * bv
                }
            }
            return ChromaticField(img.width, img.height, zx, zy, lum)
        }
    }
}
