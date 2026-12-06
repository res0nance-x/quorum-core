package r3.quorum

import r3.quorum.core.codec.CapacityTier
import r3.quorum.core.codec.ConstellationId
import r3.quorum.core.codec.QuorumCodec
import r3.quorum.core.codec.QuorumEncodeOptions
import r3.quorum.core.container.CompressionMode
import r3.quorum.core.container.QuorumMetadata
import r3.quorum.core.diag.RealWorldDiagnostics
import r3.quorum.core.diag.TargetMedium
import r3.quorum.core.diag.TestProfiles
import r3.quorum.core.fec.FecRate
import r3.quorum.core.grid.LatticeType
import r3.quorum.core.image.RgbImage
import r3.quorum.sim.DistortionConfig
import r3.quorum.sim.GlareSpot
import r3.quorum.sim.OpticalChannelSimulator
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.io.File
import java.util.zip.CRC32
import java.util.zip.Deflater
import kotlin.random.Random

class QuorumEndToEndTest {

    @Test
    fun `markdown print and html screen payloads auto decode bit exact without profile hints`() {
        // 1. Markdown payload over Print CMYK + curl + warm lighting channel (RGB-8, Rate 3/4)
        val mdText = (
            "# Quorum Specification Notes\n\n" +
                "Baseband hexagonal lattices preserve +15.5% density over square grids under circular PSF blur.\n" +
                "- Micro-anchor overhead stays below 3% while tracking non-rigid paper curl.\n" +
                "- Continuous LLR demapping + QC-LDPC eliminates bit errors at 14-20 dB optical SNR.\n\n"
            ).repeat(6)
        val mdBytes = mdText.toByteArray(Charsets.UTF_8)
        val mdMeta = QuorumMetadata(mimeType = "text/markdown", filename = "notes.md", title = "Quorum Print Note")
        val mdEnc = QuorumCodec.encode(
            mdBytes,
            mdMeta,
            QuorumEncodeOptions(
                constellation = ConstellationId.RGB_8,
                fecRate = FecRate.RATE_3_4,
                latticeType = LatticeType.HEX,
                medium = TargetMedium.PRINT
            )
        )
        val mdSim = OpticalChannelSimulator.simulate(
            mdEnc.spec,
            mdEnc.cellRgb,
            DistortionConfig(
                outputWidth = 960,
                outputHeight = 760,
                scalePxPerCell = 6.2,
                rotationDeg = -19.0,
                tiltXDeg = 12.0,
                tiltYDeg = -8.0,
                radialK1 = -0.07,
                curlAmpCells = 1.0,
                blurSigmaPx = 0.80,
                simulateCmykPrint = true,
                simulateBayerDemosaic = true,
                vignetteStrength = 0.16,
                wbR = 1.22f,
                wbG = 1.00f,
                wbB = 0.74f,
                noiseSigma = 0.02f,
                quantize8BitSrgb = true,
                seed = 7101L
            )
        )
        val mdRes = QuorumCodec.decode(listOf(mdSim.linearImage))
        println(mdRes.formatLogReport())
        assertTrue("Expected Print Markdown decode to succeed", mdRes.succeeded)
        assertArrayEquals(mdBytes, mdRes.payload!!.data)
        assertEquals("text/markdown", mdRes.payload!!.metadata.mimeType)
        assertEquals("notes.md", mdRes.payload!!.metadata.filename)

        // 2. HTML payload over Monitor channel (Color-16, Rate 3/4)
        val html = (
            "<!doctype html><html><body style='font-family:sans-serif'>" +
                "<h1>Quorum Rich Media Payload</h1>" +
                "<p>This document was encoded in 4-bit sphere-packed color constellations on a hexagonal grid.</p>" +
                "<ul><li>Container: QCF v1 + SHA-256</li><li>FEC: QC-LDPC Rate 3/4</li></ul>" +
                "</body></html>"
            ).repeat(5)
        val htmlBytes = html.toByteArray(Charsets.UTF_8)
        val htmlMeta = QuorumMetadata(mimeType = "text/html", filename = "index.html", title = "Quorum HTML")
        val htmlEnc = QuorumCodec.encode(
            htmlBytes,
            htmlMeta,
            QuorumEncodeOptions(
                constellation = ConstellationId.COLOR_16,
                fecRate = FecRate.RATE_3_4,
                latticeType = LatticeType.HEX,
                medium = TargetMedium.SCREEN
            )
        )
        val htmlSim = OpticalChannelSimulator.simulate(
            htmlEnc.spec,
            htmlEnc.cellRgb,
            DistortionConfig(
                outputWidth = 960,
                outputHeight = 760,
                scalePxPerCell = 6.0,
                rotationDeg = 94.0,
                tiltXDeg = 14.0,
                tiltYDeg = -9.0,
                radialK1 = -0.09,
                blurSigmaPx = 0.55,
                simulateBayerDemosaic = true,
                noiseSigma = 0.015f,
                quantize8BitSrgb = true,
                seed = 7102L
            )
        )
        val htmlRes = QuorumCodec.decode(listOf(htmlSim.linearImage))
        println(htmlRes.formatLogReport())
        assertTrue("Expected Screen HTML decode to succeed", htmlRes.succeeded)
        assertArrayEquals(htmlBytes, htmlRes.payload!!.data)
        assertEquals("text/html", htmlRes.payload!!.metadata.mimeType)
    }

    @Test
    fun `harsh localized glare recovered via soft erasures spatial interleaving and qc ldpc`() {
        val rng = Random(8201L)
        val binaryPayload = rng.nextBytes(4096)
        val enc = QuorumCodec.encode(
            binaryPayload,
            QuorumMetadata(mimeType = "application/octet-stream", filename = "glare_test.bin"),
            QuorumEncodeOptions(
                constellation = ConstellationId.RGB_8,
                fecRate = FecRate.RATE_2_3,
                latticeType = LatticeType.HEX,
                medium = TargetMedium.SCREEN
            )
        )
        val sim = OpticalChannelSimulator.simulate(
            enc.spec,
            enc.cellRgb,
            DistortionConfig(
                outputWidth = 1040,
                outputHeight = 820,
                scalePxPerCell = 5.4,
                rotationDeg = 11.0,
                tiltXDeg = 12.0,
                blurSigmaPx = 0.55,
                simulateBayerDemosaic = true,
                glareSpots = listOf(
                    GlareSpot(cxFrac = 0.66, cyFrac = 0.64, radiusFrac = 0.11, intensity = 1.45f)
                ),
                noiseSigma = 0.015f,
                quantize8BitSrgb = true,
                seed = 8202L
            )
        )
        val res = QuorumCodec.decode(listOf(sim.linearImage))
        println(res.formatLogReport())
        assertTrue("Expected harsh localized glare decode to recover cleanly", res.succeeded)
        assertArrayEquals(binaryPayload, res.payload!!.data)
        assertTrue("Expected LDPC to actively correct glare-corrupted bits", res.fecCorrectedBits > 0)
    }

    @Test
    fun `multi frame burst fusion rejects blurry frame and merges shifting glare end to end`() {
        val rng = Random(8301L)
        val payload = rng.nextBytes(6000)
        val enc = QuorumCodec.encode(
            payload,
            QuorumMetadata(mimeType = "application/octet-stream", filename = "burst.bin"),
            QuorumEncodeOptions(
                constellation = ConstellationId.COLOR_16,
                fecRate = FecRate.RATE_3_4,
                latticeType = LatticeType.HEX,
                medium = TargetMedium.PRINT
            )
        )
        val blurry = OpticalChannelSimulator.simulate(
            enc.spec,
            enc.cellRgb,
            DistortionConfig(
                outputWidth = 1040,
                outputHeight = 820,
                scalePxPerCell = 5.2,
                rotationDeg = 8.0,
                blurSigmaPx = 4.6,
                simulateCmykPrint = true,
                wbR = 1.22f, wbG = 1.0f, wbB = 0.74f,
                seed = 8302L
            )
        ).linearImage

        val glares = listOf(
            listOf(GlareSpot(0.36, 0.40, 0.09, 1.35f)),
            listOf(GlareSpot(0.64, 0.44, 0.09, 1.35f)),
            listOf(GlareSpot(0.50, 0.68, 0.09, 1.35f))
        )
        val jitters = listOf(0.0 to 0.0, 2.1 to -1.5, -1.8 to 2.2)
        val sharps = (0 until 3).map { k ->
            OpticalChannelSimulator.simulate(
                enc.spec,
                enc.cellRgb,
                DistortionConfig(
                    outputWidth = 1040,
                    outputHeight = 820,
                    scalePxPerCell = 5.2,
                    rotationDeg = 8.0,
                    shiftXpx = jitters[k].first,
                    shiftYpx = jitters[k].second,
                    blurSigmaPx = 0.72,
                    simulateCmykPrint = true,
                    simulateBayerDemosaic = true,
                    wbR = 1.22f, wbG = 1.0f, wbB = 0.74f,
                    glareSpots = glares[k],
                    noiseSigma = 0.02f,
                    quantize8BitSrgb = true,
                    seed = 8303L + k
                )
            ).linearImage
        }

        val res = QuorumCodec.decode(listOf(blurry) + sharps)
        println(res.formatLogReport())
        assertTrue("Expected multi-frame end-to-end burst decode to succeed", res.succeeded)
        assertEquals(1, res.rejectedBlurryFrames)
        assertEquals(3, res.usedFrames)
        assertArrayEquals(payload, res.payload!!.data)
    }

    @Test
    fun `megapixel high capacity above 50 KB html and incompressible binary end to end`() {
        // 1. > 60 KB uncompressed HTML document (Deflate-compressed inside QCF)
        val sections = buildString {
            append("<!doctype html><html><head><title>Quorum 64KB Document</title></head><body>")
            for (i in 0 until 340) {
                append(
                    "<article id='sec-$i'><h2>Telemetry Section #$i</h2>" +
                        "<p>Channel frame check=$i snr=20.4dB carrier=baseband-hex lattice=voronoi " +
                        "constellation=COLOR_16 fec=QC-LDPC-3/4 checksum=SHA256 value=${i * 137 % 997}</p></article>\n"
                )
            }
            append("</body></html>")
        }
        val htmlBytes = sections.toByteArray(Charsets.UTF_8)
        assertTrue("Expected raw HTML > 60 KB (was ${htmlBytes.size})", htmlBytes.size > 60 * 1024)

        val htmlEnc = QuorumCodec.encode(
            htmlBytes,
            QuorumMetadata(mimeType = "text/html", filename = "telemetry_64kb.html"),
            QuorumEncodeOptions(
                constellation = ConstellationId.COLOR_16,
                fecRate = FecRate.RATE_3_4,
                latticeType = LatticeType.HEX,
                medium = TargetMedium.SCREEN,
                renderPitchPx = 5
            )
        )
        val htmlSim = OpticalChannelSimulator.simulate(
            htmlEnc.spec,
            htmlEnc.cellRgb,
            DistortionConfig(
                outputWidth = 980,
                outputHeight = 760,
                scalePxPerCell = 4.2,
                rotationDeg = 14.0,
                tiltXDeg = 12.0,
                blurSigmaPx = 0.50,
                simulateBayerDemosaic = true,
                noiseSigma = 0.014f,
                quantize8BitSrgb = true,
                seed = 8401L
            )
        )
        val htmlRes = QuorumCodec.decode(listOf(htmlSim.linearImage))
        println(htmlRes.formatLogReport())
        assertTrue("Expected 60+ KB HTML decode to succeed", htmlRes.succeeded)
        assertArrayEquals(htmlBytes, htmlRes.payload!!.data)

        // 2. 52 KB incompressible binary (no Deflate savings) using COLOR_16 + Rate 5/6 in a 4:3 megapixel capture
        val rng = Random(8501L)
        val binBytes = rng.nextBytes(52 * 1024)
        val binEnc = QuorumCodec.encode(
            binBytes,
            QuorumMetadata(mimeType = "application/octet-stream", filename = "payload_52kb.bin"),
            QuorumEncodeOptions(
                constellation = ConstellationId.COLOR_16,
                fecRate = FecRate.RATE_5_6,
                latticeType = LatticeType.HEX,
                medium = TargetMedium.SCREEN,
                renderPitchPx = 4
            )
        )
        val binSim = OpticalChannelSimulator.simulate(
            binEnc.spec,
            binEnc.cellRgb,
            DistortionConfig(
                outputWidth = 1880,
                outputHeight = 1410,
                scalePxPerCell = 4.1,
                rotationDeg = 7.0,
                tiltXDeg = 10.0,
                tiltYDeg = -6.0,
                radialK1 = -0.06,
                blurSigmaPx = 0.45,
                simulateBayerDemosaic = true,
                noiseSigma = 0.012f,
                quantize8BitSrgb = true,
                seed = 8502L
            )
        )
        val binRes = QuorumCodec.decode(listOf(binSim.linearImage))
        println(binRes.formatLogReport())
        assertTrue("Expected 52 KB incompressible binary decode to succeed", binRes.succeeded)
        assertArrayEquals(binBytes, binRes.payload!!.data)
    }

    @Test
    fun `dense 185x154 hex diagnostic pattern locks cleanly at 5px pitch in under 1500ms`() {
        val profile = TestProfiles.SCREEN_HEX_RGB8_DENSE
        val sim = OpticalChannelSimulator.simulate(
            profile.spec,
            profile.expectedCellRgb(),
            DistortionConfig(
                outputWidth = 1200,
                outputHeight = 960,
                scalePxPerCell = 5.07,
                rotationDeg = -4.0,
                tiltXDeg = 8.0,
                tiltYDeg = -5.0,
                blurSigmaPx = 0.50,
                simulateBayerDemosaic = true,
                noiseSigma = 0.015f,
                quantize8BitSrgb = true,
                seed = 8601L
            )
        )
        val report = RealWorldDiagnostics.analyzeSingle(sim.linearImage, profile)
        println(report.formatLogReport())
        assertTrue("Expected SCREEN_HEX_RGB8_DENSE to succeed", report.succeeded)
        assertEquals(profile.spec.totalAnchors, report.geometry!!.detectedAnchors)
        assertEquals(100.0, report.geometry!!.polarityMatchPct, 1e-6)
        assertEquals(0.0, report.decode!!.berEqualized, 1e-9)
        assertTrue("Expected dense 185x154 runtime < 1500ms, was ${report.totalElapsedMs}ms", report.totalElapsedMs < 1500L)
    }

    @Test
    fun `cross monitor and camera profile stress test for RGB8 and perceptual Color16`() {
        data class CameraMonitorProfile(
            val name: String,
            val gamma: Double,
            val highlightShoulder: Double,
            val blueShadowPull: Double,
            val wbR: Float,
            val wbG: Float,
            val wbB: Float,
            val vignette: Double
        )

        val profiles = listOf(
            CameraMonitorProfile("Smartphone HDR+", gamma = 0.56, highlightShoulder = 0.85, blueShadowPull = 0.65, wbR = 1.04f, wbG = 1.00f, wbB = 0.92f, vignette = 0.14),
            CameraMonitorProfile("Dark OLED/VA Warm", gamma = 1.45, highlightShoulder = 0.96, blueShadowPull = 0.92, wbR = 1.18f, wbG = 1.00f, wbB = 0.78f, vignette = 0.12),
            CameraMonitorProfile("Cool Wide-Gamut IPS", gamma = 0.75, highlightShoulder = 0.92, blueShadowPull = 0.88, wbR = 0.86f, wbG = 1.00f, wbB = 1.18f, vignette = 0.22)
        )

        fun distortDisplayAndCameraTone(linearImg: RgbImage, p: CameraMonitorProfile): RgbImage {
            val srgb = linearImg.toSrgb()
            val n = srgb.width * srgb.height
            val outR = FloatArray(n)
            val outG = FloatArray(n)
            val outB = FloatArray(n)
            for (i in 0 until n) {
                val sr = Math.pow(srgb.r[i].toDouble().coerceIn(0.0, 1.0), p.gamma)
                val sg = Math.pow(srgb.g[i].toDouble().coerceIn(0.0, 1.0), p.gamma * 0.95)
                val sb0 = Math.pow(srgb.b[i].toDouble().coerceIn(0.0, 1.0), p.gamma * 1.10)
                // Cross-channel HDR highlight compression + isolated-blue shadow pull
                val neutralMin = kotlin.math.min(sr, kotlin.math.min(sg, sb0))
                val shoulder = p.highlightShoulder
                val rMod = (sr - (1.0 - shoulder) * neutralMin * neutralMin).coerceIn(0.0, 1.0)
                val gMod = (sg - (1.0 - shoulder) * neutralMin * neutralMin).coerceIn(0.0, 1.0)
                val chromaBlueBoost = if (sr < 0.2 && sg < 0.25) p.blueShadowPull else 1.0
                val bMod = (sb0 * chromaBlueBoost - (1.0 - shoulder) * neutralMin * neutralMin).coerceIn(0.0, 1.0)
                outR[i] = RgbImage.srgbToLinear(rMod.toFloat())
                outG[i] = RgbImage.srgbToLinear(gMod.toFloat())
                outB[i] = RgbImage.srgbToLinear(bMod.toFloat())
            }
            return RgbImage(srgb.width, srgb.height, outR, outG, outB)
        }

        val samplePayload = (
            "Quorum cross-display/camera verification payload · UTF-8 JSON-like block: " +
                "{id:42, mode:\"hex-lattice\", fec:\"QC-LDPC-3/4\", sha256:true}\n"
            ).repeat(12).toByteArray(Charsets.UTF_8)

        for (cst in listOf(ConstellationId.RGB_8, ConstellationId.COLOR_16)) {
            val enc = QuorumCodec.encode(
                samplePayload,
                QuorumMetadata(mimeType = "text/plain", filename = "stress.txt"),
                QuorumEncodeOptions(
                    constellation = cst,
                    fecRate = FecRate.RATE_3_4,
                    latticeType = LatticeType.HEX,
                    medium = TargetMedium.SCREEN
                )
            )
            for ((idx, prof) in profiles.withIndex()) {
                val sim = OpticalChannelSimulator.simulate(
                    enc.spec,
                    enc.cellRgb,
                    DistortionConfig(
                        outputWidth = 1120,
                        outputHeight = 840,
                        scalePxPerCell = 8.0,
                        rotationDeg = -5.0 + idx * 4.0,
                        tiltXDeg = 10.0,
                        tiltYDeg = -6.0,
                        radialK1 = -0.05,
                        blurSigmaPx = 0.45,
                        vignetteStrength = prof.vignette,
                        wbR = prof.wbR,
                        wbG = prof.wbG,
                        wbB = prof.wbB,
                        simulateBayerDemosaic = true,
                        noiseSigma = 0.015f,
                        quantize8BitSrgb = true,
                        seed = 9100L + idx * 17L + cst.id
                    )
                )
                val distorted = distortDisplayAndCameraTone(sim.linearImage, prof)
                val dec = QuorumCodec.decode(listOf(distorted))
                println("[Cross-Profile ${cst.label} | ${prof.name}] succeeded=${dec.succeeded} | ${dec.insights.firstOrNull()}")
                assertTrue("Expected ${cst.label} on ${prof.name} to decode SHA-256 verified", dec.succeeded)
                assertArrayEquals(samplePayload, dec.payload!!.data)
            }
        }
    }

    @Test
    fun `export clean resolution sweep ladder PNGs to workspace`() {
        val cwd = File(".").canonicalFile
        val outDir = File(cwd, "build/tmp/test_patterns")
        outDir.mkdirs()

        // Clear any stale PNGs so only the current numbered resolution ladder remains.
        outDir.listFiles { _, name -> name.lowercase().endsWith(".png") }?.forEach { it.delete() }

        fun makePayload(tierLabel: String, targetBytes: Int): ByteArray {
            val header = "# Quorum Resolution Test — $tierLabel\n" +
                "Verify full grid + quiet white border fit inside the 4:3 viewfinder.\n\n"
            val unit = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_\n"
            val sb = StringBuilder(targetBytes + 64)
            sb.append(header)
            var lineIdx = 0
            while (sb.length < targetBytes) {
                sb.append(String.format("%04d: %s", lineIdx++, unit))
            }
            return sb.toString().substring(0, targetBytes).toByteArray(Charsets.UTF_8)
        }

        data class SweepTier(
            val index: Int,
            val fecRate: FecRate,
            val targetBytes: Int,
            val pitchPx: Int
        )

        val tiers = listOf(
            SweepTier(1, FecRate.RATE_3_4, 22200, 5), // 313x266 baseline (~21.7 KB)
            SweepTier(2, FecRate.RATE_3_4, 29000, 4), // 361x298 (~28.3 KB)
            SweepTier(3, FecRate.RATE_5_6, 32200, 4), // 361x298 Rate 5/6 (~31.4 KB)
            SweepTier(4, FecRate.RATE_3_4, 38500, 4), // 409x346 (~37.6 KB)
            SweepTier(5, FecRate.RATE_3_4, 46800, 4), // 457x378 (~45.7 KB)
            SweepTier(6, FecRate.RATE_5_6, 52000, 4), // 457x378 Rate 5/6 (~50.8 KB)
            SweepTier(7, FecRate.RATE_3_4, 58600, 4)  // 505x426 (~57.2 KB)
        )

        println("=== RGB-8 HIGH-DENSITY CEILING SWEEP (test_patterns/) ===")
        var tier5Enc: r3.quorum.core.codec.EncodedQuorum? = null
        var tier5Bytes: ByteArray? = null

        for (t in tiers) {
            val fecTag = if (t.fecRate == FecRate.RATE_5_6) "r56" else "r34"
            val label = "RGB-8 | FEC=${t.fecRate.label} | target=${t.targetBytes}B"
            val payload = makePayload(label, t.targetBytes)
            val enc = QuorumCodec.encode(
                payload,
                QuorumMetadata(mimeType = "text/markdown", filename = "tier_${t.index}_rgb8_$fecTag.md", title = "Tier ${t.index} RGB-8"),
                QuorumEncodeOptions(
                    constellation = ConstellationId.RGB_8,
                    fecRate = t.fecRate,
                    latticeType = LatticeType.HEX,
                    medium = TargetMedium.SCREEN,
                    compression = CompressionMode.NONE,
                    renderPitchPx = t.pitchPx
                )
            )
            val sizeTag = String.format("%.1fkb", payload.size / 1024.0)
            val fileName = String.format("%02d_rgb8_%dx%d_%s_%s.png", t.index, enc.spec.cols, enc.spec.rows, sizeTag, fecTag)
            val outFile = File(outDir, fileName)
            writePng24(enc.linearImage.toSrgb(), outFile)

            val check = QuorumCodec.decode(listOf(enc.linearImage))
            if (!check.succeeded) println(check.formatLogReport())
            assertTrue("Expected ideal $fileName to auto-decode", check.succeeded)
            assertArrayEquals(payload, check.payload!!.data)

            val imgW = enc.linearImage.width
            val imgH = enc.linearImage.height
            val estCamPitch = 2250.0 / (enc.spec.cols + 4)
            println(
                String.format(
                    "  %-36s | grid=%3dx%-3d (%3d anc) | FEC=%s | img=%4dx%-4d (%dp/cell) | net=%5d B | blocks=%3d | cam2400~%.2f px/cell",
                    fileName, enc.spec.cols, enc.spec.rows, enc.spec.totalAnchors, t.fecRate.label,
                    imgW, imgH, t.pitchPx, payload.size, enc.fecBlockCount, estCamPitch
                )
            )
            if (t.index == 5) {
                tier5Enc = enc
                tier5Bytes = payload
            }
        }

        // Smoke-test simulated 2400x1808 3-frame drifted burst decode on Tier 5 (457x378, 46.8 KB raw).
        val tEnc = tier5Enc!!
        val burstFrames = listOf(0.0 to 0.0, 14.0 to -11.0, -9.0 to 13.0).mapIndexed { k, (sx, sy) ->
            OpticalChannelSimulator.simulate(
                tEnc.spec,
                tEnc.cellRgb,
                DistortionConfig(
                    outputWidth = 2400,
                    outputHeight = 1808,
                    scalePxPerCell = 4.9,
                    rotationDeg = -2.0 + k * 0.6,
                    shiftXpx = sx,
                    shiftYpx = sy,
                    tiltXDeg = 5.0,
                    tiltYDeg = -3.0,
                    blurSigmaPx = 0.42,
                    simulateBayerDemosaic = true,
                    noiseSigma = 0.015f,
                    quantize8BitSrgb = true,
                    seed = 9300L + k
                )
            ).linearImage
        }
        val burstDec = QuorumCodec.decode(burstFrames)
        println("[Tier 5 Simulated 2400x1808 3-Burst] ${burstDec.formatLogReport()}")
        assertTrue("Expected Tier 5 457x378 3-frame burst decode to succeed", burstDec.succeeded)
        assertArrayEquals(tier5Bytes!!, burstDec.payload!!.data)
    }

    @Test
    fun `close up sharp landscape 1600x1205 small 73x58 code decodes fast and exact`() {
        val textPayload = (
            "# Quorum Demo Code\n" +
                "This self-describing hexagonal optical code embeds its own geometry, constellation, FEC rate, " +
                "and SHA-256 checksum inside 3 redundant Hadamard bootstrap copies.\n" +
                "Simply point Scan & Diagnose (Auto) at your monitor!"
            ).toByteArray(Charsets.UTF_8)
        val enc = QuorumCodec.encode(
            textPayload,
            QuorumMetadata(mimeType = "text/markdown", filename = "quorum_demo.md", title = "Quorum Demo"),
            QuorumEncodeOptions(
                constellation = ConstellationId.RGB_8,
                fecRate = FecRate.RATE_3_4,
                latticeType = LatticeType.HEX,
                medium = TargetMedium.SCREEN,
                renderPitchPx = 8,
                minAnchorCols = 5,
                minAnchorRows = 4
            )
        )
        assertEquals(73, enc.spec.cols)
        assertEquals(58, enc.spec.rows)

        // 1. Razor-sharp close-up landscape capture matching 1600x1205 framing
        val sharpCloseUp = OpticalChannelSimulator.simulate(
            enc.spec,
            enc.cellRgb,
            DistortionConfig(
                outputWidth = 1600,
                outputHeight = 1205,
                scalePxPerCell = 18.5,
                rotationDeg = 2.5,
                tiltXDeg = 5.0,
                blurSigmaPx = 0.25,
                illuminationGradX = 0.08,
                vignetteStrength = 0.15,
                simulateBayerDemosaic = true,
                noiseSigma = 0.015f,
                quantize8BitSrgb = true,
                seed = 8701L
            )
        )
        val resSharp = QuorumCodec.decode(listOf(sharpCloseUp.linearImage))
        println(resSharp.formatLogReport())
        assertTrue("Expected sharp close-up 1600x1205 decode to succeed", resSharp.succeeded)
        assertEquals(20, resSharp.geometry!!.detectedAnchors)
        assertEquals(100.0, resSharp.geometry!!.polarityMatchPct, 1e-6)
        assertArrayEquals(textPayload, resSharp.payload!!.data)
        assertTrue("Expected fast close-up decode < 500ms on JVM, was ${resSharp.totalElapsedMs}ms", resSharp.totalElapsedMs < 500L)

        // 2. Dim close-up matching meanLum ~ 0.17 under low monitor brightness
        val dimCloseUp = OpticalChannelSimulator.simulate(
            enc.spec,
            enc.cellRgb,
            DistortionConfig(
                outputWidth = 1600,
                outputHeight = 1205,
                scalePxPerCell = 15.0,
                rotationDeg = -3.0,
                blurSigmaPx = 0.30,
                wbR = 0.55f,
                wbG = 0.55f,
                wbB = 0.55f,
                vignetteStrength = 0.15,
                simulateBayerDemosaic = true,
                noiseSigma = 0.012f,
                quantize8BitSrgb = true,
                seed = 8702L
            )
        )
        val resDim = QuorumCodec.decode(listOf(dimCloseUp.linearImage))
        println(resDim.formatLogReport())
        assertTrue("Expected dim close-up 1600x1205 decode to succeed", resDim.succeeded)
        assertArrayEquals(textPayload, resDim.payload!!.data)
    }

    @Test
    fun `conservative monitor preflight estimate and file extension metadata round trip`() {
        // 1. Small text -> COMPACT, dimensions match actual encode() pixel-for-pixel
        val noteBytes = "Hello conservative monitor defaults!".toByteArray(Charsets.UTF_8)
        val noteMeta = QuorumMetadata(mimeType = "text/plain", filename = "note.txt")
        val noteEst = QuorumCodec.estimate(noteBytes, noteMeta)
        assertTrue(noteEst.fits)
        assertEquals(CapacityTier.COMPACT, noteEst.tier)
        val noteEnc = QuorumCodec.encode(noteBytes, noteMeta, QuorumCodec.MONITOR_CONSERVATIVE_OPTIONS)
        assertEquals(noteEst.spec, noteEnc.spec)
        assertEquals(noteEst.imageWidthPx, noteEnc.linearImage.width)
        assertEquals(noteEst.imageHeightPx, noteEnc.linearImage.height)

        // 2. Large compressible ~90 KB HTML -> Deflate fits comfortably under reliable limit
        val htmlText = buildString {
            append("<!doctype html><html><body>")
            repeat(1500) { idx -> append("<p>Row $idx: Quorum adaptive optical container data.</p>\n") }
            append("</body></html>")
        }.toByteArray(Charsets.UTF_8)
        assertTrue(htmlText.size > 50_000)
        val htmlEst = QuorumCodec.estimate(htmlText, QuorumMetadata(mimeType = "text/html", filename = "report.html"))
        assertTrue("Expected compressed 90KB HTML to fit", htmlEst.fits)
        assertTrue(htmlEst.compressedOnWire)
        assertEquals(CapacityTier.COMPACT, htmlEst.tier)

        // 3. 30 KB random binary -> COMFORTABLE tier, matches rendered image dimensions
        val bin30k = Random(9911L).nextBytes(30_000)
        val mp3Meta = QuorumMetadata(mimeType = "audio/mpeg", filename = "voice_memo_01.mp3")
        val mp3Est = QuorumCodec.estimate(bin30k, mp3Meta)
        assertTrue(mp3Est.fits)
        assertEquals(CapacityTier.COMFORTABLE, mp3Est.tier)
        val mp3Enc = QuorumCodec.encode(bin30k, mp3Meta, QuorumCodec.MONITOR_CONSERVATIVE_OPTIONS)
        assertEquals(mp3Est.imageWidthPx, mp3Enc.linearImage.width)
        assertEquals(mp3Est.imageHeightPx, mp3Enc.linearImage.height)

        // 4. 50 KB random incompressible -> exceeds conservative 409x346 monitor cap -> TOO_LARGE
        val tooBig = Random(9922L).nextBytes(50_000)
        val bigEst = QuorumCodec.estimate(tooBig, QuorumMetadata(mimeType = "application/octet-stream", filename = "huge.bin"))
        assertFalse("Expected 50 KB incompressible binary to exceed conservative monitor limit", bigEst.fits)
        assertEquals(CapacityTier.TOO_LARGE, bigEst.tier)

        // 5. File metadata round-trip (.mp3 / .docx / .gif) through decode
        val samples = listOf(
            Triple("clip.mp3", "audio/mpeg", Random(11L).nextBytes(2400)),
            Triple("contract.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", Random(22L).nextBytes(2400)),
            Triple("anim.gif", "image/gif", Random(33L).nextBytes(2400))
        )
        for ((fname, mime, bytes) in samples) {
            val enc = QuorumCodec.encode(bytes, QuorumMetadata(mimeType = mime, filename = fname), QuorumCodec.MONITOR_CONSERVATIVE_OPTIONS)
            val dec = QuorumCodec.decode(listOf(enc.linearImage))
            assertTrue("Expected decode to succeed for $fname", dec.succeeded)
            assertEquals(fname, dec.payload!!.metadata.filename)
            assertEquals(mime, dec.payload!!.metadata.mimeType)
            assertArrayEquals(bytes, dec.payload!!.data)
        }
    }

    @Test
    fun `compact 41x42 url code decodes across all four rotations and handheld blur`() {
        val urlBytes = "https://quorum.example/card/ian".toByteArray(Charsets.UTF_8)
        val meta = QuorumMetadata(mimeType = "text/plain")
        val est = QuorumCodec.estimate(urlBytes, meta)
        assertTrue(est.fits)
        assertEquals(CapacityTier.COMPACT, est.tier)

        val enc = QuorumCodec.encode(urlBytes, meta, QuorumCodec.MONITOR_CONSERVATIVE_OPTIONS)
        assertEquals(41, enc.spec.cols)
        assertEquals(42, enc.spec.rows)
        assertEquals(9, enc.spec.totalAnchors)
        assertEquals(1, enc.fecBlockCount)
        assertEquals(est.spec, enc.spec)

        // 1. Clean rendered linear image
        val cleanDec = QuorumCodec.decode(listOf(enc.linearImage))
        assertTrue("Expected clean 41x42 decode to succeed", cleanDec.succeeded)
        assertEquals(9, cleanDec.geometry!!.detectedAnchors)
        assertEquals(100.0, cleanDec.geometry!!.polarityMatchPct, 1e-6)
        assertArrayEquals(urlBytes, cleanDec.payload!!.data)

        // 2. All four cardinal rotations (0, 90, 180, 270 deg)
        for (deg in listOf(0.0, 90.0, 180.0, 270.0)) {
            val sim = OpticalChannelSimulator.simulate(
                enc.spec,
                enc.cellRgb,
                DistortionConfig(
                    outputWidth = 960,
                    outputHeight = 960,
                    scalePxPerCell = 14.0,
                    rotationDeg = deg,
                    blurSigmaPx = 0.5,
                    noiseSigma = 0.015f,
                    quantize8BitSrgb = true,
                    seed = 9100L + deg.toLong()
                )
            )
            val rotDec = QuorumCodec.decode(listOf(sim.linearImage))
            assertTrue("Expected 41x42 decode at ${deg}deg to succeed (${rotDec.failureStage})", rotDec.succeeded)
            assertEquals(9, rotDec.geometry!!.detectedAnchors)
            assertEquals(100.0, rotDec.geometry!!.polarityMatchPct, 1e-6)
            assertArrayEquals(urlBytes, rotDec.payload!!.data)
        }

        // 3. Handheld tilted, Bayer-demosaiced business-card shot
        val cardShot = OpticalChannelSimulator.simulate(
            enc.spec,
            enc.cellRgb,
            DistortionConfig(
                outputWidth = 1000,
                outputHeight = 900,
                scalePxPerCell = 15.0,
                rotationDeg = 4.0,
                tiltXDeg = 7.0,
                tiltYDeg = -5.0,
                blurSigmaPx = 0.8,
                vignetteStrength = 0.15,
                simulateBayerDemosaic = true,
                noiseSigma = 0.02f,
                quantize8BitSrgb = true,
                seed = 9201L
            )
        )
        val cardDec = QuorumCodec.decode(listOf(cardShot.linearImage))
        assertTrue("Expected tilted handheld 41x42 decode to succeed (${cardDec.failureStage})", cardDec.succeeded)
        assertEquals(9, cardDec.geometry!!.detectedAnchors)
        assertEquals(100.0, cardDec.geometry!!.polarityMatchPct, 1e-6)
        assertArrayEquals(urlBytes, cardDec.payload!!.data)
    }

    private fun writePng24(srgb: RgbImage, file: File) {
        val w = srgb.width
        val h = srgb.height
        val rawRows = ByteArray(h * (1 + w * 3))
        var pos = 0
        for (y in 0 until h) {
            rawRows[pos++] = 0
            val rowOff = y * w
            for (x in 0 until w) {
                val idx = rowOff + x
                rawRows[pos++] = (srgb.r[idx].coerceIn(0f, 1f) * 255f + 0.5f).toInt().toByte()
                rawRows[pos++] = (srgb.g[idx].coerceIn(0f, 1f) * 255f + 0.5f).toInt().toByte()
                rawRows[pos++] = (srgb.b[idx].coerceIn(0f, 1f) * 255f + 0.5f).toInt().toByte()
            }
        }
        val deflater = Deflater(Deflater.DEFAULT_COMPRESSION)
        deflater.setInput(rawRows)
        deflater.finish()
        val idatOut = ByteArrayOutputStream()
        val buf = ByteArray(16384)
        while (!deflater.finished()) {
            val count = deflater.deflate(buf)
            if (count > 0) idatOut.write(buf, 0, count)
        }
        deflater.end()

        val png = ByteArrayOutputStream()
        val dos = DataOutputStream(png)
        dos.write(byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A))
        val ihdr = ByteArrayOutputStream()
        val ihdrDos = DataOutputStream(ihdr)
        ihdrDos.writeInt(w); ihdrDos.writeInt(h)
        ihdrDos.writeByte(8); ihdrDos.writeByte(2)
        ihdrDos.writeByte(0); ihdrDos.writeByte(0); ihdrDos.writeByte(0)
        writeChunk(dos, "IHDR", ihdr.toByteArray())
        writeChunk(dos, "IDAT", idatOut.toByteArray())
        writeChunk(dos, "IEND", ByteArray(0))
        dos.flush()
        file.writeBytes(png.toByteArray())
    }

    private fun writeChunk(dos: DataOutputStream, type: String, data: ByteArray) {
        val typeBytes = type.toByteArray(Charsets.US_ASCII)
        dos.writeInt(data.size)
        dos.write(typeBytes)
        dos.write(data)
        val crc = CRC32()
        crc.update(typeBytes)
        crc.update(data)
        dos.writeInt(crc.value.toInt())
    }
}
