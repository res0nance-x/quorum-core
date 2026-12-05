package r3.quorum

import r3.quorum.core.anchor.MeshAligner
import r3.quorum.core.anchor.MultiFrameAligner
import r3.quorum.core.calib.LocalColorCalibrator
import r3.quorum.core.calib.SpatialEqualizer
import r3.quorum.core.calib.ToneCurveCalibrator
import r3.quorum.core.grid.GridRenderer
import r3.quorum.core.grid.GridSpec
import r3.quorum.core.grid.LatticeType
import r3.quorum.core.modem.BlockModem
import r3.quorum.core.modem.ColorConstellation
import r3.quorum.core.modem.ComplexHadamardChromaModem
import r3.quorum.core.modem.D4Lattice3LevelModem
import r3.quorum.core.modem.D4LatticeRgbModem
import r3.quorum.core.modem.DataGridPacker
import r3.quorum.core.modem.HadamardRm13RgbModem
import r3.quorum.core.modem.UncodedRgb8Modem
import r3.quorum.sim.DistortionConfig
import r3.quorum.sim.GlareSpot
import r3.quorum.sim.OpticalChannelSimulator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sqrt
import kotlin.random.Random

class ChannelCapacityBenchmarkTest {

    private fun binaryEntropy(p: Double): Double {
        if (p <= 0.0 || p >= 1.0) return 0.0
        return -(p * (ln(p) / ln(2.0)) + (1.0 - p) * (ln(1.0 - p) / ln(2.0)))
    }

    private fun effectiveNetKbPerMp(
        dataCellCount: Int,
        rawBpc: Double,
        ber: Double,
        activeAreaPx: Double
    ): Double {
        val cap = if (ber >= 0.5) 0.0 else (1.0 - binaryEntropy(ber)).coerceAtLeast(0.0)
        val effectiveBytes = (dataCellCount * rawBpc * cap * 0.80) / 8.0
        val activeMp = activeAreaPx / 1_000_000.0
        return (effectiveBytes / 1024.0) / activeMp
    }

    private fun dataRgbRmse(spec: GridSpec, expectedRgb: FloatArray, actualRgb: FloatArray): Double {
        val indices = DataGridPacker.dataCellIndices(spec)
        var sumSq = 0.0
        for (idx in indices) {
            val base = idx * 3
            for (ch in 0 until 3) {
                val d = (actualRgb[base + ch] - expectedRgb[base + ch]).toDouble()
                sumSq += d * d
            }
        }
        return sqrt(sumSq / (indices.size * 3.0))
    }

    private fun detectedFlagsOf(mesh: r3.quorum.core.anchor.AlignedMesh): Array<BooleanArray> {
        return Array(mesh.spec.anchorCols) { ai ->
            BooleanArray(mesh.spec.anchorRows) { aj ->
                mesh.nodes[ai][aj].detected
            }
        }
    }

    @Test
    fun `local color calibration and 2D equalizer recover print channel SNR`() {
        val spec = GridSpec(LatticeType.HEX, cols = 121, rows = 106)
        val cells = GridRenderer.createTestPatternCells(spec, seed = 111L)
        val sim = OpticalChannelSimulator.simulate(
            spec,
            cells,
            DistortionConfig(
                outputWidth = 900,
                outputHeight = 720,
                scalePxPerCell = 5.0,
                rotationDeg = 17.0,
                tiltXDeg = 10.0,
                tiltYDeg = -8.0,
                radialK1 = -0.08,
                curlAmpCells = 1.2,
                blurSigmaPx = 0.85,
                simulateCmykPrint = true,
                simulateBayerDemosaic = true,
                vignetteStrength = 0.20,
                illuminationGradX = 0.15,
                illuminationGradY = -0.10,
                wbR = 1.22f,
                wbG = 1.00f,
                wbB = 0.74f,
                glareSpots = listOf(GlareSpot(0.42, 0.45, 0.06, 0.35f)),
                noiseSigma = 0.02f,
                quantize8BitSrgb = true,
                seed = 112L
            )
        )

        val mesh = MeshAligner.align(sim.linearImage, spec)
        assertNotNull("Expected hex mesh alignment to succeed", mesh)

        val rawSampled = mesh!!.sampleCells(sim.linearImage)
        val uncalRmse = dataRgbRmse(spec, cells, rawSampled)

        val cal = LocalColorCalibrator.calibrate(sim.linearImage, mesh, rawSampled)
        val calRmse = dataRgbRmse(spec, cells, cal.rgb)

        val eq = SpatialEqualizer.equalize(
            cal.rgb, spec, detectedFlagsOf(mesh),
            overrideBleedAlpha = cal.affineBleedAlpha
        )
        val eqRmse = dataRgbRmse(spec, cells, eq.rgb)
        val eqSnrDb = 20.0 * kotlin.math.log10(0.5 / max(eqRmse, 1e-4))

        println(
            String.format(
                "[Calib+Eq Print Hex] uncalRmse=%.4f -> calRmse=%.4f (anchorSNR=%.1f dB) -> eqRmse=%.4f (bleed=%.3f, dataSNR=%.1f dB)",
                uncalRmse, calRmse, cal.estimatedSnrDb, eqRmse, eq.estimatedBleedAlpha, eqSnrDb
            )
        )

        assertTrue("Expected calRmse ($calRmse) < 50% of uncalRmse ($uncalRmse)", calRmse < uncalRmse * 0.50)
        assertTrue("Expected calRmse ($calRmse) < 0.16", calRmse < 0.16)
        assertTrue("Expected eqRmse ($eqRmse) <= calRmse + 0.01 ($calRmse)", eqRmse <= calRmse + 0.01)
    }

    @Test
    fun `square vs hex apples to apples channel capacity sweep`() {
        val c16Dist = ColorConstellation.COLOR_16.minPairwiseDistance()
        val c32Dist = ColorConstellation.COLOR_32.minPairwiseDistance()
        println(String.format("[Constellation Packing] COLOR_16 d_min=%.4f | COLOR_32 d_min=%.4f", c16Dist, c32Dist))
        assertTrue("COLOR_16 d_min >= 0.53, was $c16Dist", c16Dist >= 0.53)
        assertTrue("COLOR_32 d_min >= 0.39, was $c32Dist", c32Dist >= 0.39)

        val constellations = listOf(
            ColorConstellation.CHROMA_6,
            ColorConstellation.CHROMA_8,
            ColorConstellation.RGB_8,
            ColorConstellation.COLOR_16,
            ColorConstellation.COLOR_32
        )

        data class PitchCase(val pitch: Double, val sqCols: Int, val sqRows: Int, val hexCols: Int, val hexRows: Int)
        val pitches = listOf(
            PitchCase(5.0, 137, 105, 137, 122),
            PitchCase(4.2, 153, 121, 153, 138),
            PitchCase(3.6, 185, 137, 185, 154)
        )

        data class ChannelProfile(val name: String, val makeConfig: (Double, Long) -> DistortionConfig)
        val channels = listOf(
            ChannelProfile("Monitor") { pitch, seed ->
                DistortionConfig(
                    outputWidth = 840,
                    outputHeight = 640,
                    scalePxPerCell = pitch,
                    rotationDeg = 14.0,
                    tiltXDeg = 16.0,
                    tiltYDeg = -10.0,
                    radialK1 = -0.10,
                    blurSigmaPx = 0.55,
                    simulateCmykPrint = false,
                    simulateBayerDemosaic = true,
                    noiseSigma = 0.015f,
                    quantize8BitSrgb = true,
                    seed = seed
                )
            },
            ChannelProfile("Print") { pitch, seed ->
                DistortionConfig(
                    outputWidth = 840,
                    outputHeight = 640,
                    scalePxPerCell = pitch,
                    rotationDeg = -18.0,
                    tiltXDeg = 12.0,
                    tiltYDeg = -8.0,
                    radialK1 = -0.06,
                    curlAmpCells = 0.8,
                    blurSigmaPx = 0.80,
                    simulateCmykPrint = true,
                    simulateBayerDemosaic = true,
                    vignetteStrength = 0.14,
                    wbR = 1.22f,
                    wbG = 1.00f,
                    wbB = 0.74f,
                    noiseSigma = 0.02f,
                    quantize8BitSrgb = true,
                    seed = seed
                )
            }
        )

        println("=== Square vs. Hex Channel Capacity Sweep (Active Code Footprint ~660x500 px) ===")
        var printRgb8At5Ber = 0.0
        var bestMonitorPracticalKbPerMp = 0.0

        for (channel in channels) {
            for (pc in pitches) {
                for (type in listOf(LatticeType.SQUARE, LatticeType.HEX)) {
                    val cols = if (type == LatticeType.SQUARE) pc.sqCols else pc.hexCols
                    val rows = if (type == LatticeType.SQUARE) pc.sqRows else pc.hexRows
                    val spec = GridSpec(type, cols = cols, rows = rows)
                    val dataIndices = DataGridPacker.dataCellIndices(spec)
                    val bounds = spec.canonicalBounds()
                    val activeAreaPx = bounds.width * bounds.height * pc.pitch * pc.pitch

                    // Cache aligned+equalized runs? Actually each constellation generates its own symbol colors,
                    // so we pack, simulate, align, calibrate, equalize, and decode per constellation.
                    val sb = StringBuilder()
                    sb.append(String.format("%-7s | pitch=%.1f | %-6s (%3dx%3d, %5d data): ", channel.name, pc.pitch, type.name, cols, rows, dataIndices.size))

                    for ((cIdx, cst) in constellations.withIndex()) {
                        val rng = Random(8000L + cIdx * 37L + cols)
                        val syms = IntArray(dataIndices.size) { rng.nextInt(cst.size) }
                        val cellRgb = DataGridPacker.packConstellation(spec, cst, syms)
                        val sim = OpticalChannelSimulator.simulate(spec, cellRgb, channel.makeConfig(pc.pitch, 9000L + cIdx))
                        val mesh = MeshAligner.align(sim.linearImage, spec)
                        assertNotNull("Align failed for ${channel.name} ${type.name} pitch=${pc.pitch} ${cst.name}", mesh)

                        val useSrgb = cst.perceptualSrgb
                        val cal = LocalColorCalibrator.calibrate(sim.linearImage, mesh!!, inSrgbSpace = useSrgb)
                        val eq = SpatialEqualizer.equalize(
                            cal.rgb, spec, detectedFlagsOf(mesh),
                            isSrgbSpace = useSrgb,
                            overrideBleedAlpha = cal.affineBleedAlpha
                        )
                        val decCst = if (useSrgb) {
                            ToneCurveCalibrator.adapt(eq.rgb, spec, dataIndices, cst, cal, mesh).adaptedConstellation
                        } else {
                            cst
                        }

                        var bitErrs = 0
                        var symErrs = 0
                        val bitsPerSymEst = if ((cst.size and (cst.size - 1)) == 0) cst.bitsPerSymbol.toInt() else 1
                        for (i in dataIndices.indices) {
                            val base = dataIndices[i] * 3
                            val dec = decCst.decodeNearest(eq.rgb[base], eq.rgb[base + 1], eq.rgb[base + 2])
                            if (dec != syms[i]) symErrs++
                            bitErrs += cst.bitErrors(syms[i], dec)
                        }
                        val totalBits = dataIndices.size * bitsPerSymEst
                        val ber = bitErrs.toDouble() / totalBits.toDouble()
                        val kbPerMp = effectiveNetKbPerMp(dataIndices.size, cst.bitsPerSymbol, ber, activeAreaPx)

                        if (channel.name == "Print" && pc.pitch == 5.0 && cst === ColorConstellation.RGB_8) {
                            printRgb8At5Ber = max(printRgb8At5Ber, ber)
                        }
                        if (channel.name == "Monitor" && (pc.pitch == 3.6 || pc.pitch == 4.2)) {
                            if (kbPerMp > bestMonitorPracticalKbPerMp) bestMonitorPracticalKbPerMp = kbPerMp
                        }

                        sb.append(String.format("%s(BER=%.4f,%.1fKB/MP) ", cst.name, ber, kbPerMp))
                    }
                    println(sb.toString())
                }
            }
        }

        assertTrue("Expected Print RGB_8 BER at 5.0px < 0.03, was $printRgb8At5Ber", printRgb8At5Ber < 0.03)
        assertTrue("Expected Monitor practical capacity > 30 KB/MP, was $bestMonitorPracticalKbPerMp", bestMonitorPracticalKbPerMp > 30.0)
    }

    @Test
    fun `continuous basis correlation modems vs hard slicing under moderate and severe channels`() {
        val spec = GridSpec(LatticeType.HEX, cols = 121, rows = 106)
        val dataIndices = DataGridPacker.dataCellIndices(spec)
        val bounds = spec.canonicalBounds()
        val activeAreaPx = bounds.width * bounds.height * 5.0 * 5.0

        val modems: List<BlockModem> = listOf(
            UncodedRgb8Modem,
            D4LatticeRgbModem,
            D4Lattice3LevelModem,
            HadamardRm13RgbModem,
            ComplexHadamardChromaModem
        )

        val modConfig = DistortionConfig(
            outputWidth = 900,
            outputHeight = 720,
            scalePxPerCell = 5.0,
            rotationDeg = 23.0,
            tiltXDeg = 10.0,
            tiltYDeg = -6.0,
            curlAmpCells = 0.8,
            blurSigmaPx = 0.80,
            simulateCmykPrint = true,
            simulateBayerDemosaic = true,
            vignetteStrength = 0.15,
            wbR = 1.22f,
            wbG = 1.00f,
            wbB = 0.74f,
            noiseSigma = 0.025f,
            quantize8BitSrgb = true,
            seed = 3301L
        )

        val severeConfig = modConfig.copy(
            blurSigmaPx = 1.55,
            noiseSigma = 0.085f,
            vignetteStrength = 0.35,
            seed = 3302L
        )

        val modBers = HashMap<String, Double>()
        val sevBers = HashMap<String, Double>()

        println("=== Basis Correlation & Lattice Modems (HEX 120x104, Print Moderate vs Severe) ===")
        for (modem in modems) {
            val numBlocks = dataIndices.size / modem.cellsPerBlock
            val totalBits = numBlocks * modem.netBitsPerBlock
            val rng = Random(4400L + modem.name.hashCode())
            val txBits = BooleanArray(totalBits) { rng.nextBoolean() }
            val cellRgb = DataGridPacker.packBlockModem(spec, modem, txBits)

            fun evalChannel(cfg: DistortionConfig): Double {
                val sim = OpticalChannelSimulator.simulate(spec, cellRgb, cfg)
                val mesh = MeshAligner.align(sim.linearImage, spec)
                assertNotNull("Alignment failed for ${modem.name}", mesh)
                val cal = LocalColorCalibrator.calibrate(sim.linearImage, mesh!!)
                val eq = SpatialEqualizer.equalize(
            cal.rgb, spec, detectedFlagsOf(mesh),
            overrideBleedAlpha = cal.affineBleedAlpha
        )
                val rxBits = DataGridPacker.unpackBlockModem(spec, modem, eq.rgb, numBlocks)
                var errs = 0
                for (i in 0 until totalBits) {
                    if (txBits[i] != rxBits[i]) errs++
                }
                return errs.toDouble() / totalBits.toDouble()
            }

            val mBer = evalChannel(modConfig)
            val sBer = evalChannel(severeConfig)
            modBers[modem.name] = mBer
            sevBers[modem.name] = sBer

            val modKb = effectiveNetKbPerMp(dataIndices.size, modem.netBitsPerCell, mBer, activeAreaPx)
            val sevKb = effectiveNetKbPerMp(dataIndices.size, modem.netBitsPerCell, sBer, activeAreaPx)
            println(
                String.format(
                    "%-22s | net=%.3f bpc | modBER=%.5f (%.1f KB/MP) | sevBER=%.5f (%.1f KB/MP)",
                    modem.name, modem.netBitsPerCell, mBer, modKb, sBer, sevKb
                )
            )
        }

        val uncodedSev = sevBers[UncodedRgb8Modem.name]!!
        val d4Sev = sevBers[D4LatticeRgbModem.name]!!
        val hadSev = sevBers[HadamardRm13RgbModem.name]!!
        val chromaSev = sevBers[ComplexHadamardChromaModem.name]!!

        assertTrue("Expected D4LatticeRgb Severe BER ($d4Sev) < UncodedRgb8 ($uncodedSev)", d4Sev < uncodedSev)
        assertTrue("Expected HadamardRm13Rgb Severe BER ($hadSev) < 0.25 * UncodedRgb8 ($uncodedSev)", hadSev < uncodedSev * 0.25)
        assertTrue("Expected ComplexHadamardChroma Severe BER ($chromaSev) < 0.01", chromaSev < 0.01)
    }

    @Test
    fun `multi frame burst fusion boosts high density COLOR_16 and D4Lattice3Level`() {
        val spec = GridSpec(LatticeType.HEX, cols = 121, rows = 106)
        val dataIndices = DataGridPacker.dataCellIndices(spec)

        val glareList = listOf(
            listOf(GlareSpot(0.35, 0.38, 0.095, 1.35f)),
            listOf(GlareSpot(0.65, 0.42, 0.095, 1.35f)),
            listOf(GlareSpot(0.48, 0.66, 0.095, 1.35f))
        )
        val jitters = listOf(0.0 to 0.0, 2.2 to -1.6, -1.7 to 2.1)

        fun makeBurst(cellRgb: FloatArray): List<r3.quorum.core.image.RgbImage> {
            val blurry = OpticalChannelSimulator.simulate(
                spec,
                cellRgb,
                DistortionConfig(
                    outputWidth = 900,
                    outputHeight = 720,
                    scalePxPerCell = 5.0,
                    rotationDeg = 15.0,
                    blurSigmaPx = 4.5,
                    simulateCmykPrint = true,
                    wbR = 1.22f,
                    wbG = 1.00f,
                    wbB = 0.74f,
                    noiseSigma = 0.015f,
                    seed = 5100L
                )
            ).linearImage

            val sharps = (0 until 3).map { k ->
                OpticalChannelSimulator.simulate(
                    spec,
                    cellRgb,
                    DistortionConfig(
                        outputWidth = 900,
                        outputHeight = 720,
                        scalePxPerCell = 5.0,
                        rotationDeg = 15.0,
                        shiftXpx = jitters[k].first,
                        shiftYpx = jitters[k].second,
                        blurSigmaPx = 0.75,
                        simulateCmykPrint = true,
                        simulateBayerDemosaic = true,
                        wbR = 1.22f,
                        wbG = 1.00f,
                        wbB = 0.74f,
                        glareSpots = glareList[k],
                        noiseSigma = 0.025f,
                        quantize8BitSrgb = true,
                        seed = 5101L + k
                    )
                ).linearImage
            }
            return listOf(blurry) + sharps
        }

        // 1. COLOR_16 (4.0 bpc)
        val rng16 = Random(6001L)
        val syms16 = IntArray(dataIndices.size) { rng16.nextInt(16) }
        val rgb16 = DataGridPacker.packConstellation(spec, ColorConstellation.COLOR_16, syms16)
        val burst16 = makeBurst(rgb16)
        val sharp16 = burst16.drop(1)

        val singleBers16 = sharp16.map { frame ->
            val mesh = MeshAligner.align(frame, spec)!!
            val cal = LocalColorCalibrator.calibrate(frame, mesh, inSrgbSpace = true)
            val eq = SpatialEqualizer.equalize(
                cal.rgb, spec, detectedFlagsOf(mesh),
                isSrgbSpace = true,
                overrideBleedAlpha = cal.affineBleedAlpha
            )
            val decCst = ToneCurveCalibrator.adapt(
                eq.rgb, spec, dataIndices, ColorConstellation.COLOR_16, cal, mesh
            ).adaptedConstellation
            var errs = 0
            for (i in dataIndices.indices) {
                val base = dataIndices[i] * 3
                val dec = decCst.decodeNearest(eq.rgb[base], eq.rgb[base + 1], eq.rgb[base + 2])
                errs += ColorConstellation.COLOR_16.bitErrors(syms16[i], dec)
            }
            errs.toDouble() / (dataIndices.size * 4.0)
        }

        val fused16 = MultiFrameAligner.fuseFrames(burst16, spec)
        assertNotNull("Expected COLOR_16 multi-frame fusion to succeed", fused16)
        assertEquals(1, fused16!!.rejectedBlurryFrames)
        assertEquals(3, fused16.usedFrames)

        val refMesh16 = sharp16.mapNotNull { MeshAligner.align(it, spec) }.maxByOrNull { it.detectedCount }!!
        val calFused16 = LocalColorCalibrator.calibrate(
            sharp16[0], refMesh16, preSampledRgb = fused16.fusedCellRgb, inSrgbSpace = true
        )
        val eqFused16 = SpatialEqualizer.equalize(
            calFused16.rgb, spec, detectedFlagsOf(refMesh16),
            isSrgbSpace = true,
            overrideBleedAlpha = calFused16.affineBleedAlpha
        )
        val decFusedCst16 = ToneCurveCalibrator.adapt(
            eqFused16.rgb, spec, dataIndices, ColorConstellation.COLOR_16, calFused16, refMesh16
        ).adaptedConstellation
        var fusedErrs16 = 0
        for (i in dataIndices.indices) {
            val base = dataIndices[i] * 3
            val dec = decFusedCst16.decodeNearest(eqFused16.rgb[base], eqFused16.rgb[base + 1], eqFused16.rgb[base + 2])
            fusedErrs16 += ColorConstellation.COLOR_16.bitErrors(syms16[i], dec)
        }
        val fusedBer16 = fusedErrs16.toDouble() / (dataIndices.size * 4.0)
        val avgSingleBer16 = singleBers16.average()

        // 2. D4Lattice3Level (3.75 bpc)
        val numBlocks = dataIndices.size / D4Lattice3LevelModem.cellsPerBlock
        val totalBits = numBlocks * D4Lattice3LevelModem.netBitsPerBlock
        val rngD4 = Random(6002L)
        val txBits = BooleanArray(totalBits) { rngD4.nextBoolean() }
        val rgbD4 = DataGridPacker.packBlockModem(spec, D4Lattice3LevelModem, txBits)
        val burstD4 = makeBurst(rgbD4)
        val sharpD4 = burstD4.drop(1)

        val singleBersD4 = sharpD4.map { frame ->
            val mesh = MeshAligner.align(frame, spec)!!
            val cal = LocalColorCalibrator.calibrate(frame, mesh)
            val eq = SpatialEqualizer.equalize(
                cal.rgb, spec, detectedFlagsOf(mesh),
                overrideBleedAlpha = cal.affineBleedAlpha
            )
            val rx = DataGridPacker.unpackBlockModem(spec, D4Lattice3LevelModem, eq.rgb, numBlocks)
            var errs = 0
            for (i in 0 until totalBits) if (txBits[i] != rx[i]) errs++
            errs.toDouble() / totalBits.toDouble()
        }

        val fusedD4 = MultiFrameAligner.fuseFrames(burstD4, spec)
        assertNotNull("Expected D4Lattice3Level multi-frame fusion to succeed", fusedD4)
        val refMeshD4 = sharpD4.mapNotNull { MeshAligner.align(it, spec) }.maxByOrNull { it.detectedCount }!!
        val calFusedD4 = LocalColorCalibrator.calibrate(sharpD4[0], refMeshD4, preSampledRgb = fusedD4!!.fusedCellRgb)
        val eqFusedD4 = SpatialEqualizer.equalize(
            calFusedD4.rgb, spec, detectedFlagsOf(refMeshD4),
            overrideBleedAlpha = calFusedD4.affineBleedAlpha
        )
        val rxFusedD4 = DataGridPacker.unpackBlockModem(spec, D4Lattice3LevelModem, eqFusedD4.rgb, numBlocks)
        var fusedErrsD4 = 0
        for (i in 0 until totalBits) if (txBits[i] != rxFusedD4[i]) fusedErrsD4++
        val fusedBerD4 = fusedErrsD4.toDouble() / totalBits.toDouble()
        val avgSingleBerD4 = singleBersD4.average()

        println(
            String.format(
                "[Burst Fusion High-Density] COLOR_16: singleBER=%.4f -> fusedBER=%.4f | D4_3Level: singleBER=%.4f -> fusedBER=%.4f",
                avgSingleBer16, fusedBer16, avgSingleBerD4, fusedBerD4
            )
        )

        assertTrue("Expected fused COLOR_16 BER ($fusedBer16) < 0.40 * single ($avgSingleBer16)", fusedBer16 < avgSingleBer16 * 0.40)
        assertTrue("Expected fused D4_3Level BER ($fusedBerD4) < 0.40 * single ($avgSingleBerD4)", fusedBerD4 < avgSingleBerD4 * 0.40)
    }
}
