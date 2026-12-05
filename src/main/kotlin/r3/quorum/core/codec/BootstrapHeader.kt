package r3.quorum.core.codec

import r3.quorum.core.anchor.AlignedMesh
import r3.quorum.core.diag.TargetMedium
import r3.quorum.core.fec.FecRate
import r3.quorum.core.grid.GridSpec
import r3.quorum.core.grid.LatticeType
import r3.quorum.core.modem.ColorConstellation
import r3.quorum.core.modem.HadamardRm13RgbModem

enum class ConstellationId(
    val id: Int,
    val label: String,
    val constellation: ColorConstellation
) {
    RGB_8(0, "RGB-8 (3b)", ColorConstellation.RGB_8),
    COLOR_16(1, "Color-16 (4b)", ColorConstellation.COLOR_16),
    COLOR_32(2, "Color-32 (5b)", ColorConstellation.COLOR_32);

    val bitsPerCell: Int get() = constellation.bitsPerSymbol.toInt()

    companion object {
        fun fromId(id: Int): ConstellationId? = entries.firstOrNull { it.id == id }
    }
}

data class BootstrapHeader(
    val version: Int = 2,
    val latticeType: LatticeType,
    val cols: Int,
    val rows: Int,
    val constellation: ConstellationId,
    val fecRate: FecRate,
    val medium: TargetMedium,
    val containerByteLen: Int,
    val tileStep: Int = 16,
    val anchorMargin: Int = 4
) {
    fun toGridSpec(): GridSpec = GridSpec(
        type = latticeType,
        cols = cols,
        rows = rows,
        tileStepCols = tileStep,
        tileStepRows = tileStep,
        anchorMarginCols = anchorMargin,
        anchorMarginRows = anchorMargin
    )

    fun resolvedConstellation(): ColorConstellation {
        if (version == 1) {
            return when (constellation) {
                ConstellationId.COLOR_16 -> ColorConstellation.COLOR_16_LINEAR
                ConstellationId.COLOR_32 -> ColorConstellation.COLOR_32_LINEAR
                else -> constellation.constellation
            }
        }
        return constellation.constellation
    }
}

/**
 * Self-describing 84-bit bootstrap header (68 payload bits + CRC-16/CCITT-FALSE),
 * encoded using 7 blocks of [HadamardRm13RgbModem] (56 cells) and replicated across
 * 3 spatially separated copies inside tile (0,0)-(1,1) with zero anchor overlap.
 */
object BootstrapHeaderCodec {

    const val HEADER_BITS = 84
    const val HEADER_BLOCKS = 7
    const val HEADER_CELLS_PER_COPY = HEADER_BLOCKS * 8 // 56 cells

    private val COPIES: Array<List<Pair<Int, Int>>> = arrayOf(
        // Copy 0: 7 rows x 8 cols = 56 cells between anchor (0,0) and (1,0)
        buildList(56) {
            for (r in 1..7) for (c in 7..14) add(c to r)
        },
        // Copy 1: 8 rows x 7 cols = 56 cells between anchor (0,0) and (0,1)
        buildList(56) {
            for (r in 8..15) for (c in 1..7) add(c to r)
        },
        // Copy 2: 7 rows x 8 cols = 56 cells in interior of tile (0,0)-(1,1)
        buildList(56) {
            for (r in 9..15) for (c in 9..16) add(c to r)
        }
    )

    private val HEADER_PACKED_SET: HashSet<Long> = HashSet<Long>(168).apply {
        for (copy in COPIES) {
            for ((c, r) in copy) {
                add((c.toLong() shl 32) or (r.toLong() and 0xFFFFFFFFL))
            }
        }
    }

    fun copyCoords(): Array<List<Pair<Int, Int>>> = COPIES

    fun isHeaderCell(col: Int, row: Int): Boolean {
        return HEADER_PACKED_SET.contains((col.toLong() shl 32) or (row.toLong() and 0xFFFFFFFFL))
    }

    fun payloadCellIndices(spec: GridSpec): IntArray {
        val list = ArrayList<Int>(spec.totalCells)
        for (row in 0 until spec.rows) {
            for (col in 0 until spec.cols) {
                if (!spec.isAnchorFootprint(col, row) && !isHeaderCell(col, row)) {
                    list.add(row * spec.cols + col)
                }
            }
        }
        return list.toIntArray()
    }

    fun encodeBits(header: BootstrapHeader): BooleanArray {
        require(header.version in 0..15)
        require(header.cols in 40..2047)
        require(header.rows in 40..2047)
        require(header.containerByteLen in 1..((1 shl 20) - 1))
        require(header.tileStep in 4..63)
        require(header.anchorMargin in 1..15)

        val bits = BooleanArray(HEADER_BITS)
        writeField(bits, 0, 4, header.version)
        writeField(bits, 4, 1, if (header.latticeType == LatticeType.HEX) 0 else 1)
        writeField(bits, 5, 11, header.cols)
        writeField(bits, 16, 11, header.rows)
        writeField(bits, 27, 3, header.constellation.id)
        writeField(bits, 30, 3, header.fecRate.id)
        writeField(bits, 33, 2, if (header.medium == TargetMedium.SCREEN) 0 else 1)
        writeField(bits, 35, 20, header.containerByteLen)
        writeField(bits, 55, 6, header.tileStep)
        writeField(bits, 61, 4, header.anchorMargin)
        writeField(bits, 65, 3, 0)

        val crc = crc16Ccitt(bits, 68)
        writeField(bits, 68, 16, crc)
        return bits
    }

    fun decodeBits(bits: BooleanArray): BootstrapHeader? {
        if (bits.size < HEADER_BITS) return null
        val version = readField(bits, 0, 4)
        if (version !in 1..2) return null

        val expectedCrc = readField(bits, 68, 16)
        if (crc16Ccitt(bits, 68) != expectedCrc) return null

        val latticeType = if (readField(bits, 4, 1) == 0) LatticeType.HEX else LatticeType.SQUARE
        val cols = readField(bits, 5, 11)
        val rows = readField(bits, 16, 11)
        val cst = ConstellationId.fromId(readField(bits, 27, 3)) ?: return null
        val fec = FecRate.fromId(readField(bits, 30, 3)) ?: return null
        val medId = readField(bits, 33, 2)
        if (medId > 1) return null
        val medium = if (medId == 0) TargetMedium.SCREEN else TargetMedium.PRINT
        val byteLen = readField(bits, 35, 20)
        val tileStep = readField(bits, 55, 6)
        val anchorMargin = readField(bits, 61, 4)

        if (cols !in 40..2047 || rows !in 40..2047 || byteLen <= 0) return null
        if (tileStep < 4 || anchorMargin < 1) return null
        if (latticeType == LatticeType.HEX && ((tileStep and 1) != 0 || (anchorMargin and 1) != 0)) return null
        if (cols - 1 - 2 * anchorMargin < tileStep || rows - 1 - 2 * anchorMargin < tileStep) return null

        return BootstrapHeader(
            version = version,
            latticeType = latticeType,
            cols = cols,
            rows = rows,
            constellation = cst,
            fecRate = fec,
            medium = medium,
            containerByteLen = byteLen,
            tileStep = tileStep,
            anchorMargin = anchorMargin
        )
    }

    fun stampIntoCells(header: BootstrapHeader, spec: GridSpec, cellRgb: FloatArray) {
        val bits = encodeBits(header)
        val blockRgb = FloatArray(HEADER_CELLS_PER_COPY * 3)
        for (b in 0 until HEADER_BLOCKS) {
            HadamardRm13RgbModem.encodeBlock(bits, b * 12, blockRgb, b * 8)
        }
        for (copy in COPIES) {
            for (i in 0 until HEADER_CELLS_PER_COPY) {
                val (c, r) = copy[i]
                if (c < spec.cols && r < spec.rows) {
                    val dst = (r * spec.cols + c) * 3
                    val src = i * 3
                    cellRgb[dst] = blockRgb[src]
                    cellRgb[dst + 1] = blockRgb[src + 1]
                    cellRgb[dst + 2] = blockRgb[src + 2]
                }
            }
        }
    }

    fun decodeFromCells(
        spec: GridSpec,
        calibratedRgb: FloatArray,
        mesh: AlignedMesh
    ): BootstrapHeader? {
        val copyBuffers = Array(COPIES.size) { FloatArray(HEADER_CELLS_PER_COPY * 3) }
        val copyWeights = FloatArray(COPIES.size)
        val copyValid = BooleanArray(COPIES.size)

        for (cIdx in COPIES.indices) {
            val coords = COPIES[cIdx]
            var inBounds = true
            var relSum = 0.0
            var clippedExcess = 0.0
            val buf = copyBuffers[cIdx]
            for (i in 0 until HEADER_CELLS_PER_COPY) {
                val (col, row) = coords[i]
                if (col >= spec.cols || row >= spec.rows) {
                    inBounds = false
                    break
                }
                val base = (row * spec.cols + col) * 3
                val rv = calibratedRgb[base]
                val gv = calibratedRgb[base + 1]
                val bv = calibratedRgb[base + 2]
                buf[i * 3] = rv
                buf[i * 3 + 1] = gv
                buf[i * 3 + 2] = bv
                relSum += mesh.tileDetectedReliability(col, row)
                if (rv > 1.05f) clippedExcess += rv - 1f else if (rv < -0.05f) clippedExcess += -rv
                if (gv > 1.05f) clippedExcess += gv - 1f else if (gv < -0.05f) clippedExcess += -gv
                if (bv > 1.05f) clippedExcess += bv - 1f else if (bv < -0.05f) clippedExcess += -bv
            }
            if (inBounds) {
                copyValid[cIdx] = true
                val avgRel = relSum / HEADER_CELLS_PER_COPY
                copyWeights[cIdx] = (avgRel / (1.0 + clippedExcess * 0.4)).toFloat().coerceAtLeast(0.05f)
            }
        }

        // 1. Weighted soft combination of all in-bounds copies (coherent Hadamard combining).
        val combinedRgb = FloatArray(HEADER_CELLS_PER_COPY * 3)
        var weightTotal = 0f
        for (cIdx in COPIES.indices) {
            if (!copyValid[cIdx]) continue
            val w = copyWeights[cIdx]
            weightTotal += w
            val src = copyBuffers[cIdx]
            for (k in combinedRgb.indices) {
                combinedRgb[k] += src[k] * w
            }
        }
        if (weightTotal > 0f) {
            for (k in combinedRgb.indices) combinedRgb[k] /= weightTotal
            decodeSingleCopyBuffer(combinedRgb)?.let { return it }
        }

        // 2. Fallback: test each copy individually (ordered best weight first) in case one copy was blown by glare.
        val order = COPIES.indices.filter { copyValid[it] }.sortedByDescending { copyWeights[it] }
        for (cIdx in order) {
            decodeSingleCopyBuffer(copyBuffers[cIdx])?.let { return it }
        }
        return null
    }

    private fun decodeSingleCopyBuffer(buf: FloatArray): BootstrapHeader? {
        val bits = BooleanArray(HEADER_BITS)
        for (b in 0 until HEADER_BLOCKS) {
            HadamardRm13RgbModem.decodeBlock(buf, b * 8, bits, b * 12)
        }
        return decodeBits(bits)
    }

    private fun writeField(bits: BooleanArray, offset: Int, width: Int, value: Int) {
        for (k in 0 until width) {
            bits[offset + k] = ((value ushr k) and 1) != 0
        }
    }

    private fun readField(bits: BooleanArray, offset: Int, width: Int): Int {
        var v = 0
        for (k in 0 until width) {
            if (bits[offset + k]) v = v or (1 shl k)
        }
        return v
    }

    private fun crc16Ccitt(bits: BooleanArray, bitLen: Int): Int {
        val byteLen = (bitLen + 7) / 8
        val bytes = ByteArray(byteLen)
        for (i in 0 until bitLen) {
            if (bits[i]) {
                bytes[i ushr 3] = (bytes[i ushr 3].toInt() or (1 shl (i and 7))).toByte()
            }
        }
        var crc = 0xFFFF
        for (b in bytes) {
            crc = crc xor ((b.toInt() and 0xFF) shl 8)
            for (j in 0 until 8) {
                crc = if ((crc and 0x8000) != 0) {
                    ((crc shl 1) xor 0x1021) and 0xFFFF
                } else {
                    (crc shl 1) and 0xFFFF
                }
            }
        }
        return crc and 0xFFFF
    }
}
