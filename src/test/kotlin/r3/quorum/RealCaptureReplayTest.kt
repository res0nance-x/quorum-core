package r3.quorum

import r3.quorum.core.anchor.MicroAnchorDetector
import r3.quorum.core.codec.QuorumCodec
import r3.quorum.core.diag.RealWorldDiagnostics
import r3.quorum.core.diag.TestProfiles
import r3.quorum.core.image.ChromaticField
import r3.quorum.core.image.RgbImage
import org.junit.Test
import java.io.File
import javax.imageio.ImageIO

/**
 * PC-side replay harness for inspecting real phone captures pulled via:
 * `adb pull /sdcard/Android/data/r3.quorum/files/captures real_captures`
 */
class RealCaptureReplayTest {

    @Test
    fun `replay any pulled phone capture bundles from real_captures`() {
        val cwd = File(".").canonicalFile
        val rootDir = if (cwd.name.equals("app", ignoreCase = true) || cwd.name.equals("quorum-core", ignoreCase = true)) {
            cwd.parentFile
        } else {
            cwd
        }
        val capturesRoot = File(rootDir, "real_captures")
        val bundles = capturesRoot.listFiles()
            ?.filter { it.isDirectory && !it.listFiles { _, name -> name.startsWith("frame_") && name.endsWith(".png") }.isNullOrEmpty() }
            ?.sortedBy { it.name }
            .orEmpty()

        if (bundles.isEmpty()) {
            println("[RealCaptureReplay] No bundles found in ${capturesRoot.absolutePath}.")
            println("To inspect phone captures locally, run: adb pull /sdcard/Android/data/r3.quorum/files/captures real_captures")
            return
        }

        for (bundle in bundles) {
            println("==========================================")
            println("Replaying bundle: ${bundle.name}")
            val frameFiles = bundle.listFiles { _, name ->
                name.startsWith("frame_") && name.endsWith(".png")
            }?.sortedBy { it.name }.orEmpty()

            val frames = frameFiles.map { file -> loadPngToLinear(file) }
            val meta = parseMeta(File(bundle, "meta.txt"))
            val mode = meta["mode"] ?: "auto"
            val profileId = meta["profileId"]
            println("Loaded ${frames.size} frame(s) [${frames.first().width}x${frames.first().height}], meta=$meta")

            // Print pyramid breakdown on frame 0 to pinpoint scale/candidate behavior.
            val baseField = ChromaticField.fromLinear(frames.first())
            val pyramid = MicroAnchorDetector.buildPyramid(baseField)
            for (lvl in pyramid.indices) {
                val cands = MicroAnchorDetector.detectFromPyramid(pyramid, minLevel = lvl, maxLevel = lvl)
                val topScores = cands.take(5).joinToString(", ") {
                    String.format("(sc=%.2f,r=%.1f,ph=%.0fd)", it.score, it.radiusPx, Math.toDegrees(it.vortexPhase))
                }
                println("  Pyramid L$lvl (${pyramid[lvl].width}x${pyramid[lvl].height}): ${cands.size} cands | top=[$topScores]")
            }

            if (mode == "pattern" && !profileId.isNullOrBlank()) {
                val profile = TestProfiles.all.firstOrNull { it.id == profileId }
                if (profile != null) {
                    val diag = RealWorldDiagnostics.analyzeBurst(frames, profile)
                    println(diag.formatLogReport())
                    continue
                }
            }

            val decoded = QuorumCodec.decode(frames)
            println(decoded.formatLogReport())
            if (bundle.name == "20261203_125326_auto_ok" ||
                bundle.name == "20261203_125447_auto_fec_uncorrectable"
            ) {
                org.junit.Assert.assertTrue(
                    "Expected real phone capture ${bundle.name} to decode SHA-256 verified",
                    decoded.succeeded
                )
            }
        }
    }

    private fun loadPngToLinear(file: File): RgbImage {
        val img = ImageIO.read(file) ?: error("Could not decode PNG: ${file.absolutePath}")
        val w = img.width
        val h = img.height
        val pixels = IntArray(w * h)
        img.getRGB(0, 0, w, h, pixels, 0, w)
        return RgbImage.fromArgbPixelsToLinear(w, h, pixels)
    }

    private fun parseMeta(file: File): Map<String, String> {
        if (!file.exists()) return emptyMap()
        val map = LinkedHashMap<String, String>()
        for (line in file.readLines()) {
            val idx = line.indexOf('=')
            if (idx > 0) {
                map[line.substring(0, idx).trim()] = line.substring(idx + 1).trim()
            }
        }
        return map
    }
}
