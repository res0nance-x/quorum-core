package r3.quorum

import r3.quorum.core.codec.BootstrapHeader
import r3.quorum.core.codec.BootstrapHeaderCodec
import r3.quorum.core.codec.ConstellationId
import r3.quorum.core.container.CompressionMode
import r3.quorum.core.container.MultiPartInfo
import r3.quorum.core.container.QuorumContainer
import r3.quorum.core.container.QuorumMetadata
import r3.quorum.core.diag.TargetMedium
import r3.quorum.core.fec.FecRate
import r3.quorum.core.fec.QcLdpcCodec
import r3.quorum.core.grid.GridSpec
import r3.quorum.core.grid.LatticeType
import r3.quorum.core.modem.DataGridPacker
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

class QcLdpcAndContainerTest {

    @Test
    fun `qcf container compresses text preserves metadata skips deflate on random bytes and rejects bit flips`() {
        val text = ("# Quorum Field Report\nHigh-density baseband optical channel verified at 20.4 dB SNR.\n").repeat(30)
        val rawText = text.toByteArray(Charsets.UTF_8)
        val metaText = QuorumMetadata(
            mimeType = "text/markdown",
            filename = "report.md",
            title = "Optical Test",
            createdAtEpochMs = 1_735_000_000_000L
        )
        val packedText = QuorumContainer.pack(rawText, metaText, CompressionMode.AUTO)
        assertTrue("Expected AUTO compression to shrink repetitive markdown (${packedText.size} < ${rawText.size})", packedText.size < rawText.size / 2)

        val unpackedText = QuorumContainer.unpack(packedText)
        assertNotNull(unpackedText)
        assertTrue(unpackedText!!.compressedOnWire)
        assertArrayEquals(rawText, unpackedText.data)
        assertEquals("text/markdown", unpackedText.metadata.mimeType)
        assertEquals("report.md", unpackedText.metadata.filename)
        assertEquals("Optical Test", unpackedText.metadata.title)
        assertEquals(1_735_000_000_000L, unpackedText.metadata.createdAtEpochMs)

        // Single-bit flip must be rejected by SHA-256.
        val corrupted = packedText.copyOf()
        corrupted[corrupted.size / 2] = (corrupted[corrupted.size / 2].toInt() xor 0x01).toByte()
        assertNull("Corrupted QCF container must fail SHA-256", QuorumContainer.unpack(corrupted))

        // Incompressible random bytes should stay CompressionMode NONE + support custom MIME and MultiPart.
        val rng = Random(77L)
        val randBytes = rng.nextBytes(1024)
        val metaBin = QuorumMetadata(
            mimeType = "application/x-custom-telemetry",
            multiPart = MultiPartInfo(transferId = 0x123456, partIndex = 2, totalParts = 5)
        )
        val packedBin = QuorumContainer.pack(randBytes, metaBin, CompressionMode.AUTO)
        val unpackedBin = QuorumContainer.unpack(packedBin)!!
        assertFalse("Expected random binary to skip Deflate", unpackedBin.compressedOnWire)
        assertArrayEquals(randBytes, unpackedBin.data)
        assertEquals("application/x-custom-telemetry", unpackedBin.metadata.mimeType)
        assertEquals(MultiPartInfo(0x123456, 2, 5), unpackedBin.metadata.multiPart)
    }

    @Test
    fun `qc ldpc graphs have zero 4 cycles and exact zero syndrome across all rates`() {
        val rng = Random(991L)
        for (rate in FecRate.entries) {
            assertFalse("Rate ${rate.label} base matrix must have zero 4-cycles", QcLdpcCodec.hasFourCycles(rate))
            repeat(5) {
                val dataBits = BooleanArray(rate.kBits) { rng.nextBoolean() }
                val cw = QcLdpcCodec.encodeBlock(rate, dataBits)
                assertTrue("Rate ${rate.label} failed exact zero syndrome", QcLdpcCodec.verifyZeroSyndrome(rate, cw))
            }
        }
    }

    @Test
    fun `qc ldpc recovers heavy channel errors and 18 percent hard erasures`() {
        val rng = Random(2025L)

        // 1. Rate 3/4 at 3.5% raw bit flips
        run {
            val rate = FecRate.RATE_3_4
            val tx = BooleanArray(rate.kBits) { rng.nextBoolean() }
            val cw = QcLdpcCodec.encodeBlock(rate, tx)
            val flipPositions = (0 until QcLdpcCodec.N).shuffled(rng).take((QcLdpcCodec.N * 0.035).toInt()).toSet()
            val llrs = FloatArray(QcLdpcCodec.N) { idx ->
                val bit = if (idx in flipPositions) !cw[idx] else cw[idx]
                val baseMag = if (idx in flipPositions) 2.2f else 6.0f
                if (bit) -baseMag else baseMag
            }
            val res = QcLdpcCodec.decodeBlock(rate, llrs)
            assertTrue("Expected Rate 3/4 to converge at 3.5% raw BER", res.converged)
            assertArrayEquals(tx, res.dataBits)
        }

        // 2. Rate 1/2 at 8.0% raw bit flips
        run {
            val rate = FecRate.RATE_1_2
            val tx = BooleanArray(rate.kBits) { rng.nextBoolean() }
            val cw = QcLdpcCodec.encodeBlock(rate, tx)
            val flipPositions = (0 until QcLdpcCodec.N).shuffled(rng).take((QcLdpcCodec.N * 0.080).toInt()).toSet()
            val llrs = FloatArray(QcLdpcCodec.N) { idx ->
                val bit = if (idx in flipPositions) !cw[idx] else cw[idx]
                val baseMag = if (idx in flipPositions) 2.4f else 5.8f
                if (bit) -baseMag else baseMag
            }
            val res = QcLdpcCodec.decodeBlock(rate, llrs)
            assertTrue("Expected Rate 1/2 to converge at 8.0% raw BER", res.converged)
            assertArrayEquals(tx, res.dataBits)
        }

        // 3. Rate 3/4 with 18% completely erased positions (LLR = 0.0f, simulating severe specular glare)
        run {
            val rate = FecRate.RATE_3_4
            val tx = BooleanArray(rate.kBits) { rng.nextBoolean() }
            val cw = QcLdpcCodec.encodeBlock(rate, tx)
            val erasures = (0 until QcLdpcCodec.N).shuffled(rng).take((QcLdpcCodec.N * 0.18).toInt()).toSet()
            val llrs = FloatArray(QcLdpcCodec.N) { idx ->
                if (idx in erasures) 0.0f else if (cw[idx]) -8.0f else 8.0f
            }
            val res = QcLdpcCodec.decodeBlock(rate, llrs)
            assertTrue("Expected Rate 3/4 to converge with 18% soft erasures", res.converged)
            assertArrayEquals(tx, res.dataBits)
        }
    }

    @Test
    fun `bootstrap header has zero anchor overlap and survives 2 of 3 copies wiped`() {
        for (type in listOf(LatticeType.HEX, LatticeType.SQUARE)) {
            val spec = GridSpec(type, cols = 121, rows = if (type == LatticeType.HEX) 106 else 105)
            val dataSet = DataGridPacker.dataCellIndices(spec).toHashSet()
            val seen = HashSet<Pair<Int, Int>>()
            for (copy in BootstrapHeaderCodec.copyCoords()) {
                assertEquals(BootstrapHeaderCodec.HEADER_CELLS_PER_COPY, copy.size)
                for ((c, r) in copy) {
                    assertTrue("Header cell ($c,$r) must not overlap $type anchors", dataSet.contains(r * spec.cols + c))
                    assertTrue("Header cell ($c,$r) must be unique across all 3 copies", seen.add(c to r))
                }
            }
        }

        val header = BootstrapHeader(
            latticeType = LatticeType.HEX,
            cols = 185,
            rows = 154,
            constellation = ConstellationId.COLOR_16,
            fecRate = FecRate.RATE_3_4,
            medium = TargetMedium.PRINT,
            containerByteLen = 28_419
        )
        val bits = BootstrapHeaderCodec.encodeBits(header)
        assertEquals(header, BootstrapHeaderCodec.decodeBits(bits))

        // Bit flip caught by CRC-16.
        val badBits = bits.copyOf()
        badBits[19] = !badBits[19]
        assertNull(BootstrapHeaderCodec.decodeBits(badBits))

        // Wipe 2 of 3 copies with clipped white glare in cell RGB buffer, verify 3rd copy recovers header.
        val spec = header.toGridSpec()
        val cellRgb = FloatArray(spec.totalCells * 3)
        BootstrapHeaderCodec.stampIntoCells(header, spec, cellRgb)
        val copies = BootstrapHeaderCodec.copyCoords()
        for (cIdx in 0..1) {
            for ((col, row) in copies[cIdx]) {
                val base = (row * spec.cols + col) * 3
                cellRgb[base] = 1.2f
                cellRgb[base + 1] = 1.2f
                cellRgb[base + 2] = 1.2f
            }
        }
        val mesh = r3.quorum.core.anchor.AlignedMesh(
            spec = spec,
            nodes = Array(spec.anchorCols) { ai ->
                Array(spec.anchorRows) { aj ->
                    r3.quorum.core.anchor.MeshNode(ai, aj, 0.0, 0.0, detected = true, score = 0.9, polarity = 1)
                }
            },
            rotationQuarterTurns = 0,
            detectedCount = spec.totalAnchors,
            totalCount = spec.totalAnchors
        )
        val decoded = BootstrapHeaderCodec.decodeFromCells(spec, cellRgb, mesh)
        assertEquals(header, decoded)
    }
}
