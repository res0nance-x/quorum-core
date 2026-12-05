package r3.quorum

import r3.quorum.core.diag.RealWorldDiagnostics
import r3.quorum.core.diag.TestProfiles
import r3.quorum.core.image.RgbImage
import r3.quorum.sim.DistortionConfig
import r3.quorum.sim.GlareSpot
import r3.quorum.sim.OpticalChannelSimulator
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
import kotlin.math.abs

class RealWorldDiagnosticsTest {

    @Test
    fun `diagnostics pinpoint bottom right glare and perspective keystone`() {
        val profile = TestProfiles.SCREEN_HEX_RGB8_MED
        val sim = OpticalChannelSimulator.simulate(
            profile.spec,
            profile.expectedCellRgb(),
            DistortionConfig(
                outputWidth = 960,
                outputHeight = 760,
                scalePxPerCell = 5.0,
                rotationDeg = 6.0,
                tiltXDeg = 22.0,
                tiltYDeg = -12.0,
                radialK1 = -0.06,
                blurSigmaPx = 0.55,
                simulateBayerDemosaic = true,
                glareSpots = listOf(
                    GlareSpot(cxFrac = 0.70, cyFrac = 0.72, radiusFrac = 0.11, intensity = 1.45f)
                ),
                noiseSigma = 0.015f,
                quantize8BitSrgb = true,
                seed = 8101L
            )
        )

        val report = RealWorldDiagnostics.analyzeSingle(sim.linearImage, profile)
        println(report.formatLogReport())

        assertTrue("Expected alignment+decode to succeed", report.succeeded)
        val dec = report.decode!!
        val geom = report.geometry!!

        assertEquals("Expected BR to be worst zone under bottom-right glare", "BR", dec.worstZoneName)
        assertTrue(
            "Expected worstZoneSer (${dec.worstZoneSer}) > 3 * center MC SER (${dec.zoneSer3x3[1][1]})",
            dec.worstZoneSer > dec.zoneSer3x3[1][1] * 3.0
        )
        assertTrue(
            "Expected keystone geometry detection (topBot=${geom.topBottomEdgeRatio}, leftRight=${geom.leftRightEdgeRatio}, skew=${geom.maxCornerSkewDeg})",
            abs(geom.topBottomEdgeRatio - 1.0) > 0.08 ||
                abs(geom.leftRightEdgeRatio - 1.0) > 0.08 ||
                geom.maxCornerSkewDeg > 5.0
        )
        assertTrue("Expected actionable insights", report.insights.isNotEmpty())
    }

    @Test
    fun `diagnostics report clean failure stage on blank image`() {
        val n = 400 * 300
        val gray = RgbImage(
            400,
            300,
            FloatArray(n) { 0.5f },
            FloatArray(n) { 0.5f },
            FloatArray(n) { 0.5f }
        )
        val report = RealWorldDiagnostics.analyzeSingle(gray, TestProfiles.SCREEN_HEX_RGB8_MED)
        val text = report.formatLogReport()
        println(text)

        assertFalse("Expected blank image to fail alignment", report.succeeded)
        assertEquals("TOO_FEW_CANDIDATES", report.alignmentAttempt.failureStage)
        assertTrue(text.contains("TOO_FEW_CANDIDATES"))
        assertTrue(report.insights.isNotEmpty())
    }

    @Test
    fun `export ready to display test pattern PNGs to workspace`() {
        val cwd = File(".").canonicalFile
        val outDir = File(cwd, "build/tmp/pattern_smoke_pngs")
        outDir.mkdirs()

        for (profile in TestProfiles.all) {
            val linear = profile.renderLinearImage(quietZoneWhite = true)
            val srgb = linear.toSrgb()
            val outFile = File(outDir, "${profile.id}.png")
            writePng24(srgb, outFile)

            assertTrue("Expected PNG file to exist: ${outFile.absolutePath}", outFile.exists())
            assertTrue("Expected non-empty PNG: ${outFile.absolutePath}", outFile.length() > 1000L)
            println("Exported ${outFile.absolutePath} (${srgb.width}x${srgb.height}, ${outFile.length()} bytes)")

            // Smoke check: verify exported ideal linear pattern decodes with 0 errors.
            val check = RealWorldDiagnostics.analyzeSingle(linear, profile)
            if (check.decode == null || check.decode!!.berEqualized > 0.0) {
                println(check.formatLogReport())
            }
            assertNotNull("Expected rendered profile ${profile.id} to align", check.alignmentAttempt.mesh)
            assertEquals("Expected 0 BER on ideal rendered ${profile.id}", 0.0, check.decode!!.berEqualized, 1e-9)
        }
    }

    private fun writePng24(srgb: RgbImage, file: File) {
        val w = srgb.width
        val h = srgb.height
        val rawRows = ByteArray(h * (1 + w * 3))
        var pos = 0
        for (y in 0 until h) {
            rawRows[pos++] = 0 // Filter type None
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
        ihdrDos.writeInt(w)
        ihdrDos.writeInt(h)
        ihdrDos.writeByte(8) // bit depth
        ihdrDos.writeByte(2) // RGB
        ihdrDos.writeByte(0) // compression
        ihdrDos.writeByte(0) // filter
        ihdrDos.writeByte(0) // interlace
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
