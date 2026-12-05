package r3.quorum.core.diag

import r3.quorum.core.grid.GridRenderer
import r3.quorum.core.grid.GridSpec
import r3.quorum.core.grid.LatticeType
import r3.quorum.core.image.RgbImage
import r3.quorum.core.modem.BlockModem
import r3.quorum.core.modem.ColorConstellation
import r3.quorum.core.modem.D4Lattice3LevelModem
import r3.quorum.core.modem.DataGridPacker
import kotlin.math.ceil
import kotlin.random.Random

enum class TargetMedium { SCREEN, PRINT }

data class TestProfile(
    val id: String,
    val label: String,
    val medium: TargetMedium,
    val spec: GridSpec,
    val constellation: ColorConstellation? = null,
    val blockModem: BlockModem? = null,
    val renderPitchPx: Int,
    val seed: Long
) {
    init {
        require((constellation != null) xor (blockModem != null)) {
            "TestProfile $id must specify exactly one of constellation or blockModem"
        }
    }

    val dataIndices: IntArray by lazy { DataGridPacker.dataCellIndices(spec) }
    val dataCellCount: Int get() = dataIndices.size

    val rawBits: Int
        get() = if (constellation != null) {
            (dataCellCount * constellation.bitsPerSymbol).toInt()
        } else {
            (dataCellCount / blockModem!!.cellsPerBlock) * blockModem.netBitsPerBlock
        }

    fun expectedSymbols(): IntArray? {
        val cst = constellation ?: return null
        val rng = Random(seed)
        return IntArray(dataCellCount) { rng.nextInt(cst.size) }
    }

    fun expectedBits(): BooleanArray? {
        val modem = blockModem ?: return null
        val numBlocks = dataCellCount / modem.cellsPerBlock
        val rng = Random(seed)
        return BooleanArray(numBlocks * modem.netBitsPerBlock) { rng.nextBoolean() }
    }

    fun expectedCellRgb(): FloatArray {
        val cst = constellation
        return if (cst != null) {
            DataGridPacker.packConstellation(spec, cst, expectedSymbols()!!)
        } else {
            DataGridPacker.packBlockModem(spec, blockModem!!, expectedBits()!!)
        }
    }

    fun renderLinearImage(quietZoneWhite: Boolean = true): RgbImage {
        val cellRgb = expectedCellRgb()
        val bounds = spec.canonicalBounds()
        val qz = spec.quietZoneCells
        val uMin = bounds.minX - qz
        val vMin = bounds.minY - qz
        val w = ceil((bounds.width + 2.0 * qz) * renderPitchPx).toInt().coerceAtLeast(16)
        val h = ceil((bounds.height + 2.0 * qz) * renderPitchPx).toInt().coerceAtLeast(16)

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
                GridRenderer.sampleCanonical(spec, cellRgb, u, v, quiet, buf)
                val idx = rowOff + px
                r[idx] = buf[0]
                g[idx] = buf[1]
                b[idx] = buf[2]
            }
        }
        return RgbImage(w, h, r, g, b)
    }
}

object TestProfiles {

    val SCREEN_HEX_RGB8_MED = TestProfile(
        id = "screen_hex_rgb8_med",
        label = "Screen · Hex RGB-8 (121×106)",
        medium = TargetMedium.SCREEN,
        spec = GridSpec(LatticeType.HEX, cols = 121, rows = 106),
        constellation = ColorConstellation.RGB_8,
        renderPitchPx = 8,
        seed = 10001L
    )

    val SCREEN_HEX_COLOR16_MED = TestProfile(
        id = "screen_hex_color16_med",
        label = "Screen · Hex Color-16 (121×106)",
        medium = TargetMedium.SCREEN,
        spec = GridSpec(LatticeType.HEX, cols = 121, rows = 106),
        constellation = ColorConstellation.COLOR_16,
        renderPitchPx = 8,
        seed = 10002L
    )

    val SCREEN_HEX_D4_3LEVEL_MED = TestProfile(
        id = "screen_hex_d4_3level_med",
        label = "Screen · Hex D4-3Level (121×106)",
        medium = TargetMedium.SCREEN,
        spec = GridSpec(LatticeType.HEX, cols = 121, rows = 106),
        blockModem = D4Lattice3LevelModem,
        renderPitchPx = 8,
        seed = 10003L
    )

    val SCREEN_HEX_RGB8_DENSE = TestProfile(
        id = "screen_hex_rgb8_dense",
        label = "Screen · Hex RGB-8 Dense (185×154)",
        medium = TargetMedium.SCREEN,
        spec = GridSpec(LatticeType.HEX, cols = 185, rows = 154),
        constellation = ColorConstellation.RGB_8,
        renderPitchPx = 6,
        seed = 10004L
    )

    val SCREEN_SQUARE_RGB8_MED = TestProfile(
        id = "screen_square_rgb8_med",
        label = "Screen · Square RGB-8 (121×105)",
        medium = TargetMedium.SCREEN,
        spec = GridSpec(LatticeType.SQUARE, cols = 121, rows = 105),
        constellation = ColorConstellation.RGB_8,
        renderPitchPx = 8,
        seed = 10005L
    )

    val PRINT_HEX_RGB8_MED = TestProfile(
        id = "print_hex_rgb8_med",
        label = "Print · Hex RGB-8 (121×106)",
        medium = TargetMedium.PRINT,
        spec = GridSpec(LatticeType.HEX, cols = 121, rows = 106),
        constellation = ColorConstellation.RGB_8,
        renderPitchPx = 12,
        seed = 10006L
    )

    val all: List<TestProfile> = listOf(
        SCREEN_HEX_RGB8_MED,
        SCREEN_HEX_COLOR16_MED,
        SCREEN_HEX_D4_3LEVEL_MED,
        SCREEN_HEX_RGB8_DENSE,
        SCREEN_SQUARE_RGB8_MED,
        PRINT_HEX_RGB8_MED
    )
}
