package r3.quorum

import r3.quorum.core.anchor.AlignedMesh
import r3.quorum.core.anchor.MeshAligner
import r3.quorum.core.anchor.MultiFrameAligner
import r3.quorum.core.grid.GridRenderer
import r3.quorum.core.grid.GridSpec
import r3.quorum.core.grid.LatticeType
import r3.quorum.sim.DistortionConfig
import r3.quorum.sim.GlareSpot
import r3.quorum.sim.OpticalChannelSimulator
import r3.quorum.sim.SimulatedCapture
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.hypot
import kotlin.math.sqrt

class MicroAnchorMeshTest {

    private data class AlignmentMetrics(
        val recall: Double,
        val detected: Int,
        val totalAnchors: Int,
        val polarityMatchRate: Double,
        val rmsCellError: Double,
        val maxCellError: Double
    )

    private fun evaluateAlignment(
        mesh: AlignedMesh,
        sim: SimulatedCapture,
        excludePredicate: ((Int, Int) -> Boolean)? = null
    ): AlignmentMetrics {
        val spec = mesh.spec
        var sumSq = 0.0
        var maxErr = 0.0
        var count = 0

        for (row in 0 until spec.rows) {
            for (col in 0 until spec.cols) {
                if (excludePredicate != null && excludePredicate(col, row)) continue
                val cc = spec.cellCenterCanonical(col, row)
                val est = mesh.canonicalToImage(cc.x, cc.y)
                val gt = sim.groundTruthCanonicalToImage(cc.x, cc.y)
                val gtNext = sim.groundTruthCanonicalToImage(cc.x + 1.0, cc.y)
                val localPitchPx = hypot(gtNext.x - gt.x, gtNext.y - gt.y).coerceAtLeast(1e-6)
                val errCells = hypot(est.x - gt.x, est.y - gt.y) / localPitchPx
                sumSq += errCells * errCells
                if (errCells > maxErr) maxErr = errCells
                count++
            }
        }

        var polMatch = 0
        var polTotal = 0
        for (ai in 0 until spec.anchorCols) {
            for (aj in 0 until spec.anchorRows) {
                val node = mesh.nodes[ai][aj]
                if (node.detected) {
                    polTotal++
                    if (node.polarity == spec.anchorPolarity(ai, aj)) {
                        polMatch++
                    }
                }
            }
        }

        return AlignmentMetrics(
            recall = mesh.detectedCount.toDouble() / mesh.totalCount.toDouble(),
            detected = mesh.detectedCount,
            totalAnchors = mesh.totalCount,
            polarityMatchRate = if (polTotal > 0) polMatch.toDouble() / polTotal else 0.0,
            rmsCellError = sqrt(sumSq / count.coerceAtLeast(1)),
            maxCellError = maxErr
        )
    }

    private fun report(name: String, m: AlignmentMetrics, elapsedMs: Long) {
        println(
            String.format(
                "[%-46s] anchors=%2d/%2d (%5.1f%%) | pol=%5.1f%% | rms=%.4f cells | max=%.4f cells | %d ms",
                name, m.detected, m.totalAnchors, m.recall * 100.0,
                m.polarityMatchRate * 100.0, m.rmsCellError, m.maxCellError, elapsedMs
            )
        )
    }

    @Test
    fun `square grid clean rotation and scale`() {
        val spec = GridSpec(LatticeType.SQUARE, cols = 120, rows = 90)
        val cells = GridRenderer.createTestPatternCells(spec, seed = 101L)
        val sim = OpticalChannelSimulator.simulate(
            spec,
            cells,
            DistortionConfig(
                outputWidth = 900,
                outputHeight = 720,
                scalePxPerCell = 5.0,
                rotationDeg = 37.0
            )
        )

        val t0 = System.nanoTime()
        val mesh = MeshAligner.align(sim.linearImage, spec)
        val dtMs = (System.nanoTime() - t0) / 1_000_000L

        assertNotNull("Expected square mesh alignment to succeed", mesh)
        val m = evaluateAlignment(mesh!!, sim)
        report("Square Clean 37 deg", m, dtMs)

        assertEquals(1.0, m.recall, 1e-6)
        assertEquals(1.0, m.polarityMatchRate, 1e-6)
        assertTrue("Expected RMS < 0.12 cells, was ${m.rmsCellError}", m.rmsCellError < 0.12)
    }

    @Test
    fun `hexagonal grid clean rotation and scale`() {
        val spec = GridSpec(LatticeType.HEX, cols = 120, rows = 104)
        val cells = GridRenderer.createTestPatternCells(spec, seed = 202L)
        val sim = OpticalChannelSimulator.simulate(
            spec,
            cells,
            DistortionConfig(
                outputWidth = 960,
                outputHeight = 780,
                scalePxPerCell = 5.0,
                rotationDeg = 143.0
            )
        )

        val t0 = System.nanoTime()
        val mesh = MeshAligner.align(sim.linearImage, spec)
        val dtMs = (System.nanoTime() - t0) / 1_000_000L

        assertNotNull("Expected hex mesh alignment to succeed", mesh)
        val m = evaluateAlignment(mesh!!, sim)
        report("Hex Clean 143 deg", m, dtMs)

        assertEquals(1.0, m.recall, 1e-6)
        assertEquals(1.0, m.polarityMatchRate, 1e-6)
        assertTrue("Expected RMS < 0.12 cells, was ${m.rmsCellError}", m.rmsCellError < 0.12)
    }

    @Test
    fun `perspective tilt and strong radial barrel distortion on square and hex`() {
        val sqSpec = GridSpec(LatticeType.SQUARE, cols = 120, rows = 90)
        val sqCells = GridRenderer.createTestPatternCells(sqSpec, seed = 303L)
        val sqSim = OpticalChannelSimulator.simulate(
            sqSpec,
            sqCells,
            DistortionConfig(
                outputWidth = 960,
                outputHeight = 760,
                scalePxPerCell = 5.0,
                rotationDeg = 212.0,
                tiltXDeg = 24.0,
                tiltYDeg = -16.0,
                radialK1 = -0.18
            )
        )

        val t0 = System.nanoTime()
        val sqMesh = MeshAligner.align(sqSim.linearImage, sqSpec)
        val dtSq = (System.nanoTime() - t0) / 1_000_000L
        assertNotNull("Expected perspective+barrel square mesh to succeed", sqMesh)
        val mSq = evaluateAlignment(sqMesh!!, sqSim)
        report("Square Persp 24/-16 + Barrel -0.18", mSq, dtSq)

        assertTrue("Expected >= 95% recall, was ${mSq.recall}", mSq.recall >= 0.95)
        assertTrue("Expected >= 98% polarity agreement, was ${mSq.polarityMatchRate}", mSq.polarityMatchRate >= 0.98)
        assertTrue("Expected RMS < 0.20 cells, was ${mSq.rmsCellError}", mSq.rmsCellError < 0.20)

        val hexSpec = GridSpec(LatticeType.HEX, cols = 120, rows = 104)
        val hexCells = GridRenderer.createTestPatternCells(hexSpec, seed = 304L)
        val hexSim = OpticalChannelSimulator.simulate(
            hexSpec,
            hexCells,
            DistortionConfig(
                outputWidth = 960,
                outputHeight = 760,
                scalePxPerCell = 5.0,
                rotationDeg = 212.0,
                tiltXDeg = 24.0,
                tiltYDeg = -16.0,
                radialK1 = -0.18
            )
        )

        val t1 = System.nanoTime()
        val hexMesh = MeshAligner.align(hexSim.linearImage, hexSpec)
        val dtHex = (System.nanoTime() - t1) / 1_000_000L
        assertNotNull("Expected perspective+barrel hex mesh to succeed", hexMesh)
        val mHex = evaluateAlignment(hexMesh!!, hexSim)
        report("Hex Persp 24/-16 + Barrel -0.18", mHex, dtHex)

        assertTrue("Expected >= 95% recall, was ${mHex.recall}", mHex.recall >= 0.95)
        assertTrue("Expected >= 98% polarity agreement, was ${mHex.polarityMatchRate}", mHex.polarityMatchRate >= 0.98)
        assertTrue("Expected RMS < 0.20 cells, was ${mHex.rmsCellError}", mHex.rmsCellError < 0.20)
    }

    @Test
    fun `printed paper simulation with curl cmyk warm light bayer blur noise and clutter`() {
        val spec = GridSpec(LatticeType.HEX, cols = 120, rows = 104)
        val cells = GridRenderer.createTestPatternCells(spec, seed = 404L)
        val sim = OpticalChannelSimulator.simulate(
            spec,
            cells,
            DistortionConfig(
                outputWidth = 960,
                outputHeight = 760,
                scalePxPerCell = 5.2,
                rotationDeg = -28.0,
                tiltXDeg = 12.0,
                tiltYDeg = 8.0,
                radialK1 = -0.08,
                curlAmpCells = 1.5,
                blurSigmaPx = 0.9,
                simulateCmykPrint = true,
                simulateBayerDemosaic = true,
                vignetteStrength = 0.18,
                illuminationGradX = 0.15,
                illuminationGradY = -0.10,
                wbR = 1.22f,
                wbG = 1.00f,
                wbB = 0.74f,
                noiseSigma = 0.025f,
                quantize8BitSrgb = true,
                backgroundClutter = true,
                quietZoneWhite = true,
                seed = 405L
            )
        )

        val t0 = System.nanoTime()
        val mesh = MeshAligner.align(sim.linearImage, spec)
        val dtMs = (System.nanoTime() - t0) / 1_000_000L

        assertNotNull("Expected printed paper mesh alignment to succeed", mesh)
        val m = evaluateAlignment(mesh!!, sim)
        report("Print Hex Curl+CMYK+Warm+Bayer+Blur", m, dtMs)

        assertTrue("Expected >= 90% recall, was ${m.recall}", m.recall >= 0.90)
        assertTrue("Expected >= 95% polarity agreement, was ${m.polarityMatchRate}", m.polarityMatchRate >= 0.95)
        assertTrue("Expected RMS < 0.25 cells, was ${m.rmsCellError}", m.rmsCellError < 0.25)
    }

    @Test
    fun `localized specular glare occluding multiple anchors`() {
        val spec = GridSpec(LatticeType.SQUARE, cols = 120, rows = 90)
        val cells = GridRenderer.createTestPatternCells(spec, seed = 505L)
        val glare = listOf(
            GlareSpot(cxFrac = 0.36, cyFrac = 0.42, radiusFrac = 0.085, intensity = 1.35f),
            GlareSpot(cxFrac = 0.65, cyFrac = 0.58, radiusFrac = 0.085, intensity = 1.35f)
        )
        val sim = OpticalChannelSimulator.simulate(
            spec,
            cells,
            DistortionConfig(
                outputWidth = 960,
                outputHeight = 760,
                scalePxPerCell = 5.2,
                rotationDeg = 14.0,
                tiltXDeg = 10.0,
                radialK1 = -0.06,
                blurSigmaPx = 0.5,
                glareSpots = glare,
                noiseSigma = 0.01f,
                seed = 506L
            )
        )

        val t0 = System.nanoTime()
        val mesh = MeshAligner.align(sim.linearImage, spec)
        val dtMs = (System.nanoTime() - t0) / 1_000_000L

        assertNotNull("Expected mesh alignment across glare holes to succeed", mesh)
        assertTrue(
            "Expected glare to actually occlude some anchors (${mesh!!.detectedCount}/${mesh.totalCount})",
            mesh.detectedCount < mesh.totalCount
        )

        // Evaluate RMS outside saturated glare cores (distance > 12% of image from spot centers).
        val m = evaluateAlignment(mesh, sim) { col, row ->
            val cc = spec.cellCenterCanonical(col, row)
            val gt = sim.groundTruthCanonicalToImage(cc.x, cc.y)
            val fx = gt.x / 960.0
            val fy = gt.y / 760.0
            glare.any { hypot(fx - it.cxFrac, fy - it.cyFrac) < 0.11 }
        }
        report("Square Harsh Glare Holes", m, dtMs)

        assertEquals(spec.totalAnchors, mesh.totalCount)
        assertTrue("Expected >= 95% polarity agreement, was ${m.polarityMatchRate}", m.polarityMatchRate >= 0.95)
        assertTrue("Expected RMS < 0.22 cells, was ${m.rmsCellError}", m.rmsCellError < 0.22)
    }

    @Test
    fun `dense 1MP grid alignment stress test`() {
        val spec = GridSpec(LatticeType.SQUARE, cols = 240, rows = 180)
        val cells = GridRenderer.createTestPatternCells(spec, seed = 606L)
        val sim = OpticalChannelSimulator.simulate(
            spec,
            cells,
            DistortionConfig(
                outputWidth = 1200,
                outputHeight = 900,
                scalePxPerCell = 4.0,
                rotationDeg = 19.0,
                tiltXDeg = 15.0,
                tiltYDeg = -10.0,
                radialK1 = -0.12,
                blurSigmaPx = 0.55,
                noiseSigma = 0.015f,
                seed = 607L
            )
        )

        val t0 = System.nanoTime()
        val mesh = MeshAligner.align(sim.linearImage, spec)
        val dtMs = (System.nanoTime() - t0) / 1_000_000L

        assertNotNull("Expected 1MP 240x180 alignment to succeed", mesh)
        val m = evaluateAlignment(mesh!!, sim)
        report("Dense 1MP 240x180 (43.2k cells)", m, dtMs)

        assertTrue("Expected >= 95% recall, was ${m.recall}", m.recall >= 0.95)
        assertTrue("Expected >= 98% polarity agreement, was ${m.polarityMatchRate}", m.polarityMatchRate >= 0.98)
        assertTrue("Expected RMS < 0.20 cells, was ${m.rmsCellError}", m.rmsCellError < 0.20)
        assertTrue("Expected runtime < 15000 ms, was $dtMs ms", dtMs < 15000L)
    }

    @Test
    fun `multi frame burst fusion rejects blur and eliminates shifting glare`() {
        val spec = GridSpec(LatticeType.SQUARE, cols = 120, rows = 90)
        val cells = GridRenderer.createTestPatternCells(spec, seed = 707L)

        val blurryFrame = OpticalChannelSimulator.simulate(
            spec,
            cells,
            DistortionConfig(
                outputWidth = 840,
                outputHeight = 640,
                scalePxPerCell = 5.0,
                rotationDeg = 18.0,
                blurSigmaPx = 4.5,
                noiseSigma = 0.015f,
                seed = 708L
            )
        ).linearImage

        val sharpConfigs = listOf(
            DistortionConfig(
                outputWidth = 840, outputHeight = 640, scalePxPerCell = 5.0, rotationDeg = 18.0,
                shiftXpx = 0.0, shiftYpx = 0.0, blurSigmaPx = 0.5, noiseSigma = 0.02f,
                glareSpots = listOf(GlareSpot(0.35, 0.38, 0.09, 1.35f)), seed = 709L
            ),
            DistortionConfig(
                outputWidth = 840, outputHeight = 640, scalePxPerCell = 5.0, rotationDeg = 18.0,
                shiftXpx = 2.4, shiftYpx = -1.7, blurSigmaPx = 0.5, noiseSigma = 0.02f,
                glareSpots = listOf(GlareSpot(0.66, 0.42, 0.09, 1.35f)), seed = 710L
            ),
            DistortionConfig(
                outputWidth = 840, outputHeight = 640, scalePxPerCell = 5.0, rotationDeg = 18.0,
                shiftXpx = -1.9, shiftYpx = 2.3, blurSigmaPx = 0.5, noiseSigma = 0.02f,
                glareSpots = listOf(GlareSpot(0.48, 0.66, 0.09, 1.35f)), seed = 711L
            )
        )
        val sharpFrames = sharpConfigs.map { OpticalChannelSimulator.simulate(spec, cells, it).linearImage }

        val t0 = System.nanoTime()
        val fused = MultiFrameAligner.fuseFrames(listOf(blurryFrame) + sharpFrames, spec)
        val dtMs = (System.nanoTime() - t0) / 1_000_000L

        assertNotNull("Expected multi-frame fusion to succeed", fused)
        assertEquals(1, fused!!.rejectedBlurryFrames)
        assertEquals(3, fused.usedFrames)

        fun rgbRmse(est: FloatArray): Double {
            var sumSq = 0.0
            for (i in cells.indices) {
                val d = est[i] - cells[i]
                sumSq += d * d
            }
            return sqrt(sumSq / cells.size)
        }

        val singleFrameRmses = sharpFrames.map { f ->
            val mesh = MeshAligner.align(f, spec)!!
            rgbRmse(mesh.sampleCells(f))
        }
        val avgSingleRmse = singleFrameRmses.average()
        val fusedRmse = rgbRmse(fused.fusedCellRgb)

        println(
            String.format(
                "[Multi-Frame Glare Fusion                     ] rejected=%d | used=%d | singleRmse=%.4f | fusedRmse=%.4f | %d ms",
                fused.rejectedBlurryFrames, fused.usedFrames, avgSingleRmse, fusedRmse, dtMs
            )
        )

        assertTrue(
            "Expected fused RMSE ($fusedRmse) to be < 55% of average single glare frame RMSE ($avgSingleRmse)",
            fusedRmse < avgSingleRmse * 0.55
        )
    }

    @Test
    fun `reference tracked burst alignment handles hand drift and shifting glare accurately and fast`() {
        val spec = GridSpec(LatticeType.HEX, cols = 185, rows = 154)
        val cells = GridRenderer.createTestPatternCells(spec, seed = 808L)
        val refSim = OpticalChannelSimulator.simulate(
            spec,
            cells,
            DistortionConfig(
                outputWidth = 1400,
                outputHeight = 1050,
                scalePxPerCell = 6.2,
                rotationDeg = -2.0,
                tiltXDeg = 6.0,
                tiltYDeg = -4.0,
                blurSigmaPx = 0.45,
                noiseSigma = 0.015f,
                quantize8BitSrgb = true,
                seed = 809L
            )
        )
        val refMesh = MeshAligner.align(refSim.linearImage, spec)
        assertNotNull("Expected reference 185x154 mesh to lock cleanly", refMesh)

        val driftedSim = OpticalChannelSimulator.simulate(
            spec,
            cells,
            DistortionConfig(
                outputWidth = 1400,
                outputHeight = 1050,
                scalePxPerCell = 6.2,
                rotationDeg = -0.8, // 1.2 deg hand roll relative to ref
                shiftXpx = 18.0,
                shiftYpx = -14.0,
                tiltXDeg = 6.0,
                tiltYDeg = -4.0,
                blurSigmaPx = 0.45,
                glareSpots = listOf(GlareSpot(0.55, 0.48, 0.11, 1.35f)),
                noiseSigma = 0.018f,
                quantize8BitSrgb = true,
                seed = 810L
            )
        )

        val t0 = System.nanoTime()
        val trackedAttempt = MeshAligner.alignTrackedFromReference(driftedSim.linearImage, refMesh!!)
        val dtMs = (System.nanoTime() - t0) / 1_000_000L

        assertNotNull("Expected reference-tracked alignment to succeed", trackedAttempt?.mesh)
        val m = evaluateAlignment(trackedAttempt!!.mesh!!, driftedSim)
        report("Tracked Burst 185x154 (+18/-14px, 1.2d, glare)", m, dtMs)

        assertTrue("Expected >= 90% recall, was ${m.recall}", m.recall >= 0.90)
        assertTrue("Expected >= 99% polarity match, was ${m.polarityMatchRate}", m.polarityMatchRate >= 0.99)
        assertTrue("Expected RMS < 0.15 cells, was ${m.rmsCellError}", m.rmsCellError < 0.15)
    }
}
