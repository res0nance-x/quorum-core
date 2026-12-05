package r3.quorum.core.diag

import r3.quorum.core.anchor.AlignedMesh
import r3.quorum.core.anchor.AlignmentAttempt
import r3.quorum.core.anchor.MeshAligner
import r3.quorum.core.anchor.MultiFrameAligner
import r3.quorum.core.calib.CalibratedGrid
import r3.quorum.core.calib.LocalColorCalibrator
import r3.quorum.core.calib.SpatialEqualizer
import r3.quorum.core.calib.ToneCurveCalibrator
import r3.quorum.core.grid.GridSpec
import r3.quorum.core.grid.Point2D
import r3.quorum.core.image.RgbImage
import r3.quorum.core.modem.DataGridPacker
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sqrt

data class ImageHealthStats(
    val width: Int,
    val height: Int,
    val sharpness: Double,
    val meanLuminance: Double,
    val clippedWhitePct: Double,
    val crushedBlackPct: Double
)

data class GeometryDiag(
    val detectedAnchors: Int,
    val totalAnchors: Int,
    val polarityMatchPct: Double,
    val missingAnchorCoords: List<Pair<Int, Int>>,
    val topBottomEdgeRatio: Double,
    val leftRightEdgeRatio: Double,
    val maxCornerSkewDeg: Double,
    val estimatedCellPitchPx: Double
)

data class CalibrationDiag(
    val anchorRmse: Double,
    val anchorSnrDb: Double,
    val worstTileCoord: Pair<Int, Int>,
    val worstTileRmse: Double,
    val estimatedBleedAlpha: Double,
    val preCalDataRmse: Double,
    val postCalDataRmse: Double,
    val postEqDataRmse: Double
)

data class ConfusionEntry(
    val expectedSym: Int,
    val actualSym: Int,
    val count: Int
)

data class DecodeDiag(
    val totalDataCells: Int,
    val correctCells: Int,
    val serRaw: Double,
    val serEqualized: Double,
    val berRaw: Double,
    val berEqualized: Double,
    val zoneSer3x3: Array<DoubleArray>,
    val borderSer: Double,
    val interiorSer: Double,
    val worstZoneName: String,
    val worstZoneSer: Double,
    val topConfusions: List<ConfusionEntry>,
    val errorCellPositionsPx: List<Point2D>,
    val estimatedNetKbPerMp: Double
)

data class RealWorldDiagnosticReport(
    val profile: TestProfile,
    val frameCount: Int,
    val usedFrames: Int,
    val rejectedBlurryFrames: Int,
    val imageStats: ImageHealthStats,
    val alignmentAttempt: AlignmentAttempt,
    val geometry: GeometryDiag?,
    val calibration: CalibrationDiag?,
    val decode: DecodeDiag?,
    val insights: List<String>,
    val totalElapsedMs: Long
) {
    val succeeded: Boolean get() = alignmentAttempt.mesh != null && decode != null

    fun formatLogReport(): String {
        val sb = StringBuilder()
        sb.appendLine("=== QUORUM DIAGNOSTIC REPORT ===")
        sb.appendLine("Profile: ${profile.label} [${profile.medium}] | grid=${profile.spec.cols}x${profile.spec.rows} (${profile.spec.type})")
        sb.appendLine("Frames: captured=$frameCount, used=$usedFrames, rejectedBlurry=$rejectedBlurryFrames | totalTime=${totalElapsedMs}ms")
        sb.appendLine(
            String.format(
                "Image: %dx%d | sharpness=%.3f | meanLum=%.3f | clippedWhite=%.1f%% | crushedBlack=%.1f%%",
                imageStats.width, imageStats.height, imageStats.sharpness,
                imageStats.meanLuminance, imageStats.clippedWhitePct, imageStats.crushedBlackPct
            )
        )
        sb.appendLine(
            String.format(
                "Alignment: status=%s | rawCands=%d | clustered=%d | placed=%d | phase=%s | radius=%s | alignTime=%dms",
                alignmentAttempt.failureStage ?: "LOCKED",
                alignmentAttempt.rawCandidateCount,
                alignmentAttempt.clusteredCandidateCount,
                alignmentAttempt.placedNodeCount,
                alignmentAttempt.dominantPhaseDeg?.let { String.format("%.1fdeg", it) } ?: "n/a",
                alignmentAttempt.medianRadiusPx?.let { String.format("%.1fpx", it) } ?: "n/a",
                alignmentAttempt.elapsedMs
            )
        )

        if (geometry != null) {
            sb.appendLine(
                String.format(
                    "Geometry: anchors=%d/%d (%.1f%%) | polMatch=%.1f%% | pitch=%.2fpx | top/bot=%.3f | left/right=%.3f | cornerSkew=%.1fdeg",
                    geometry.detectedAnchors, geometry.totalAnchors,
                    geometry.detectedAnchors * 100.0 / geometry.totalAnchors,
                    geometry.polarityMatchPct, geometry.estimatedCellPitchPx,
                    geometry.topBottomEdgeRatio, geometry.leftRightEdgeRatio, geometry.maxCornerSkewDeg
                )
            )
            if (geometry.missingAnchorCoords.isNotEmpty()) {
                val preview = geometry.missingAnchorCoords.take(12).joinToString(", ") { "(${it.first},${it.second})" }
                val suffix = if (geometry.missingAnchorCoords.size > 12) " ...+${geometry.missingAnchorCoords.size - 12}" else ""
                sb.appendLine("Missing Anchors (${geometry.missingAnchorCoords.size}): $preview$suffix")
            }
        }

        if (calibration != null) {
            sb.appendLine(
                String.format(
                    "Calibration: anchorRMSE=%.4f (SNR=%.1fdB) | worstTile=(%d,%d) rmse=%.4f | bleedAlpha=%.3f | dataRMSE pre=%.4f -> cal=%.4f -> eq=%.4f",
                    calibration.anchorRmse, calibration.anchorSnrDb,
                    calibration.worstTileCoord.first, calibration.worstTileCoord.second, calibration.worstTileRmse,
                    calibration.estimatedBleedAlpha,
                    calibration.preCalDataRmse, calibration.postCalDataRmse, calibration.postEqDataRmse
                )
            )
        }

        if (decode != null) {
            sb.appendLine(
                String.format(
                    "Decode: correct=%d/%d (%.2f%%) | SER raw=%.4f eq=%.4f | BER raw=%.5f eq=%.5f | estNet=%.1f KB/MP",
                    decode.correctCells, decode.totalDataCells,
                    decode.correctCells * 100.0 / max(1, decode.totalDataCells),
                    decode.serRaw, decode.serEqualized,
                    decode.berRaw, decode.berEqualized,
                    decode.estimatedNetKbPerMp
                )
            )
            sb.appendLine(
                String.format(
                    "Spatial SER: border=%.4f | interior=%.4f | worstZone=%s (%.4f)",
                    decode.borderSer, decode.interiorSer, decode.worstZoneName, decode.worstZoneSer
                )
            )
            sb.appendLine("3x3 Error Map (SER %):")
            val zNames = arrayOf(
                arrayOf("TL", "TC", "TR"),
                arrayOf("ML", "MC", "MR"),
                arrayOf("BL", "BC", "BR")
            )
            for (zy in 0 until 3) {
                val rowStr = (0 until 3).joinToString(" | ") { zx ->
                    String.format("%s %5.2f%%", zNames[zy][zx], decode.zoneSer3x3[zy][zx] * 100.0)
                }
                sb.appendLine("  [$rowStr]")
            }
            if (decode.topConfusions.isNotEmpty()) {
                val confStr = decode.topConfusions.joinToString(", ") {
                    "${it.expectedSym}->${it.actualSym} (${it.count}x)"
                }
                sb.appendLine("Top Confusions: $confStr")
            }
        }

        if (insights.isNotEmpty()) {
            sb.appendLine("Insights:")
            for (ins in insights) {
                sb.appendLine("  - $ins")
            }
        }
        sb.appendLine("================================")
        return sb.toString()
    }
}

object RealWorldDiagnostics {

    private val ZONE_NAMES = arrayOf(
        arrayOf("TL", "TC", "TR"),
        arrayOf("ML", "MC", "MR"),
        arrayOf("BL", "BC", "BR")
    )

    fun computeImageStats(linearImage: RgbImage): ImageHealthStats {
        val n = linearImage.width * linearImage.height
        val r = linearImage.r
        val g = linearImage.g
        val b = linearImage.b
        var sumLum = 0.0
        var clipped = 0
        var crushed = 0
        for (i in 0 until n) {
            val rv = r[i]; val gv = g[i]; val bv = b[i]
            sumLum += 0.2126 * rv + 0.7152 * gv + 0.0722 * bv
            if (rv > 0.985f && gv > 0.985f && bv > 0.985f) clipped++
            if (rv < 0.015f && gv < 0.015f && bv < 0.015f) crushed++
        }
        val sharpness = MultiFrameAligner.sharpnessScore(linearImage)
        return ImageHealthStats(
            width = linearImage.width,
            height = linearImage.height,
            sharpness = sharpness,
            meanLuminance = sumLum / max(1, n),
            clippedWhitePct = clipped * 100.0 / max(1, n),
            crushedBlackPct = crushed * 100.0 / max(1, n)
        )
    }

    fun analyzeSingle(linearImage: RgbImage, profile: TestProfile): RealWorldDiagnosticReport {
        val t0 = System.nanoTime()
        val imgStats = computeImageStats(linearImage)
        val attempt = MeshAligner.alignWithDiagnostics(linearImage, profile.spec)
        val mesh = attempt.mesh
        if (mesh == null) {
            val insights = buildInsights(imgStats, attempt, null, null, null)
            return RealWorldDiagnosticReport(
                profile = profile,
                frameCount = 1,
                usedFrames = 0,
                rejectedBlurryFrames = 0,
                imageStats = imgStats,
                alignmentAttempt = attempt,
                geometry = null,
                calibration = null,
                decode = null,
                insights = insights,
                totalElapsedMs = (System.nanoTime() - t0) / 1_000_000L
            )
        }

        val rawSampled = mesh.sampleCells(linearImage)
        val report = evaluateSampledPipeline(
            profile = profile,
            refImage = linearImage,
            mesh = mesh,
            sampledCells = rawSampled,
            imgStats = imgStats,
            attempt = attempt,
            frameCount = 1,
            usedFrames = 1,
            rejectedBlurryFrames = 0,
            startTimeNs = t0
        )
        return report
    }

    fun analyzeBurst(linearFrames: List<RgbImage>, profile: TestProfile): RealWorldDiagnosticReport {
        require(linearFrames.isNotEmpty()) { "linearFrames must not be empty" }
        if (linearFrames.size == 1) return analyzeSingle(linearFrames[0], profile)

        val t0 = System.nanoTime()
        val sharpnessList = linearFrames.map { MultiFrameAligner.sharpnessScore(it) }
        val sharpestIdx = sharpnessList.indices.maxByOrNull { sharpnessList[it] } ?: 0
        val imgStats = computeImageStats(linearFrames[sharpestIdx])

        val fused = MultiFrameAligner.fuseFrames(
            frames = linearFrames,
            spec = profile.spec,
            precomputedSharpness = sharpnessList
        )
        if (fused == null) {
            val attempt = MeshAligner.alignWithDiagnostics(linearFrames[sharpestIdx], profile.spec)
            val insights = buildInsights(imgStats, attempt, null, null, null) +
                "Multi-frame fusion failed across all ${linearFrames.size} burst frames."
            return RealWorldDiagnosticReport(
                profile = profile,
                frameCount = linearFrames.size,
                usedFrames = 0,
                rejectedBlurryFrames = linearFrames.size,
                imageStats = imgStats,
                alignmentAttempt = attempt,
                geometry = null,
                calibration = null,
                decode = null,
                insights = insights,
                totalElapsedMs = (System.nanoTime() - t0) / 1_000_000L
            )
        }

        return evaluateSampledPipeline(
            profile = profile,
            refImage = linearFrames[fused.referenceFrameIndex],
            mesh = fused.referenceMesh,
            sampledCells = fused.fusedCellRgb,
            imgStats = imgStats,
            attempt = fused.referenceAttempt,
            frameCount = linearFrames.size,
            usedFrames = fused.usedFrames,
            rejectedBlurryFrames = fused.rejectedBlurryFrames,
            startTimeNs = t0
        )
    }

    private fun evaluateSampledPipeline(
        profile: TestProfile,
        refImage: RgbImage,
        mesh: AlignedMesh,
        sampledCells: FloatArray,
        imgStats: ImageHealthStats,
        attempt: AlignmentAttempt,
        frameCount: Int,
        usedFrames: Int,
        rejectedBlurryFrames: Int,
        startTimeNs: Long
    ): RealWorldDiagnosticReport {
        val spec = profile.spec
        val geomDiag = computeGeometryDiag(mesh)

        val useSrgbCst = profile.constellation?.perceptualSrgb == true
        val cal = LocalColorCalibrator.calibrate(
            linearImage = refImage,
            mesh = mesh,
            preSampledRgb = sampledCells,
            inSrgbSpace = useSrgbCst
        )
        val detectedFlags = Array(spec.anchorCols) { ai ->
            BooleanArray(spec.anchorRows) { aj -> mesh.nodes[ai][aj].detected }
        }
        val eq = SpatialEqualizer.equalize(
            cal.rgb, spec, detectedFlags,
            isSrgbSpace = useSrgbCst,
            overrideBleedAlpha = cal.affineBleedAlpha
        )

        val expectedRgb = profile.expectedCellRgb()
        val dataIndices = profile.dataIndices
        val preCalRmse = computeDataRmse(dataIndices, expectedRgb, sampledCells)
        val expectedCalRef = if (useSrgbCst) {
            FloatArray(expectedRgb.size) { i -> RgbImage.linearToSrgbExtended(expectedRgb[i]) }
        } else {
            expectedRgb
        }
        val postCalRmse = computeDataRmse(dataIndices, expectedCalRef, cal.rgb)
        val postEqRmse = computeDataRmse(dataIndices, expectedCalRef, eq.rgb)

        var worstTile = 0 to 0
        var worstTileRmse = -1.0
        for (ai in 0 until spec.anchorCols) {
            for (aj in 0 until spec.anchorRows) {
                val r = cal.transforms[ai][aj].residualRmse
                if (r > worstTileRmse) {
                    worstTileRmse = r
                    worstTile = ai to aj
                }
            }
        }

        val calDiag = CalibrationDiag(
            anchorRmse = cal.meanAnchorRmse,
            anchorSnrDb = cal.estimatedSnrDb,
            worstTileCoord = worstTile,
            worstTileRmse = worstTileRmse,
            estimatedBleedAlpha = eq.estimatedBleedAlpha,
            preCalDataRmse = preCalRmse,
            postCalDataRmse = postCalRmse,
            postEqDataRmse = postEqRmse
        )

        val decodeDiag = evaluateDecode(profile, mesh, cal, eq.rgb, geomDiag.estimatedCellPitchPx)
        val insights = buildInsights(imgStats, attempt, geomDiag, calDiag, decodeDiag)

        return RealWorldDiagnosticReport(
            profile = profile,
            frameCount = frameCount,
            usedFrames = usedFrames,
            rejectedBlurryFrames = rejectedBlurryFrames,
            imageStats = imgStats,
            alignmentAttempt = attempt,
            geometry = geomDiag,
            calibration = calDiag,
            decode = decodeDiag,
            insights = insights,
            totalElapsedMs = (System.nanoTime() - startTimeNs) / 1_000_000L
        )
    }

    fun computeGeometryDiag(mesh: AlignedMesh): GeometryDiag {
        val spec = mesh.spec
        val missing = ArrayList<Pair<Int, Int>>()
        var polMatch = 0
        var polTotal = 0

        for (aj in 0 until spec.anchorRows) {
            for (ai in 0 until spec.anchorCols) {
                val n = mesh.nodes[ai][aj]
                if (n.detected) {
                    polTotal++
                    if (n.polarity == spec.anchorPolarity(ai, aj)) polMatch++
                } else {
                    missing.add(ai to aj)
                }
            }
        }

        val tl = mesh.nodes[0][0]
        val tr = mesh.nodes[spec.anchorCols - 1][0]
        val bl = mesh.nodes[0][spec.anchorRows - 1]
        val br = mesh.nodes[spec.anchorCols - 1][spec.anchorRows - 1]

        val topLen = hypot(tr.x - tl.x, tr.y - tl.y)
        val botLen = hypot(br.x - bl.x, br.y - bl.y)
        val leftLen = hypot(bl.x - tl.x, bl.y - tl.y)
        val rightLen = hypot(br.x - tr.x, br.y - tr.y)

        fun cornerSkew(ax: Double, ay: Double, bx: Double, by: Double, cx: Double, cy: Double): Double {
            val v1x = ax - bx; val v1y = ay - by
            val v2x = cx - bx; val v2y = cy - by
            val mag = hypot(v1x, v1y) * hypot(v2x, v2y)
            if (mag < 1e-6) return 0.0
            val cosA = ((v1x * v2x + v1y * v2y) / mag).coerceIn(-1.0, 1.0)
            return abs(Math.toDegrees(acos(cosA)) - 90.0)
        }

        val maxSkew = maxOf(
            cornerSkew(tr.x, tr.y, tl.x, tl.y, bl.x, bl.y),
            cornerSkew(tl.x, tl.y, tr.x, tr.y, br.x, br.y),
            cornerSkew(tl.x, tl.y, bl.x, bl.y, br.x, br.y),
            cornerSkew(tr.x, tr.y, br.x, br.y, bl.x, bl.y)
        )

        val canonicalSpanU = (spec.anchorCols - 1) * spec.tileStepCols.toDouble()
        val canonicalSpanV = (spec.anchorRows - 1) * spec.tileStepRows.toDouble() * spec.rowScale
        val pitchH = (topLen + botLen) * 0.5 / max(1.0, canonicalSpanU)
        val pitchV = (leftLen + rightLen) * 0.5 / max(1.0, canonicalSpanV)

        return GeometryDiag(
            detectedAnchors = mesh.detectedCount,
            totalAnchors = mesh.totalCount,
            polarityMatchPct = if (polTotal > 0) polMatch * 100.0 / polTotal else 0.0,
            missingAnchorCoords = missing,
            topBottomEdgeRatio = topLen / max(botLen, 1e-6),
            leftRightEdgeRatio = leftLen / max(rightLen, 1e-6),
            maxCornerSkewDeg = maxSkew,
            estimatedCellPitchPx = 0.5 * (pitchH + pitchV)
        )
    }

    private fun evaluateDecode(
        profile: TestProfile,
        mesh: AlignedMesh,
        cal: CalibratedGrid,
        eqRgb: FloatArray,
        estimatedPitchPx: Double
    ): DecodeDiag {
        val spec = profile.spec
        val dataIndices = profile.dataIndices
        val totalCells = dataIndices.size

        val zoneErrs = Array(3) { IntArray(3) }
        val zoneTotals = Array(3) { IntArray(3) }
        var borderErrs = 0; var borderTotal = 0
        var interiorErrs = 0; var interiorTotal = 0
        val errPositions = ArrayList<Point2D>()

        fun recordCellSpatial(cellIdx: Int, hasError: Boolean) {
            val row = cellIdx / spec.cols
            val col = cellIdx % spec.cols
            val zx = (col * 3 / spec.cols).coerceIn(0, 2)
            val zy = (row * 3 / spec.rows).coerceIn(0, 2)
            zoneTotals[zy][zx]++
            if (hasError) {
                zoneErrs[zy][zx]++
                errPositions.add(mesh.cellCenterImage(col, row))
            }
            val isBorder = col < 6 || col >= spec.cols - 6 || row < 6 || row >= spec.rows - 6
            if (isBorder) {
                borderTotal++
                if (hasError) borderErrs++
            } else {
                interiorTotal++
                if (hasError) interiorErrs++
            }
        }

        val cst = profile.constellation
        val serRaw: Double
        val serEq: Double
        val berRaw: Double
        val berEq: Double
        val correctCells: Int
        val confusions = ArrayList<ConfusionEntry>()

        if (cst != null) {
            val syms = profile.expectedSymbols()!!
            val bitsPerSym = if ((cst.size and (cst.size - 1)) == 0) cst.bitsPerSymbol.toInt() else 1
            var symErrRaw = 0; var bitErrRaw = 0
            var symErrEq = 0; var bitErrEq = 0
            val confMap = HashMap<Int, Int>()

            val decodeCalCst = if (cst.perceptualSrgb) {
                ToneCurveCalibrator.adapt(cal.rgb, spec, dataIndices, cst, cal, mesh).adaptedConstellation
            } else {
                cst
            }
            val decodeEqCst = if (cst.perceptualSrgb) {
                ToneCurveCalibrator.adapt(eqRgb, spec, dataIndices, cst, cal, mesh).adaptedConstellation
            } else {
                cst
            }

            for (i in dataIndices.indices) {
                val cellIdx = dataIndices[i]
                val base = cellIdx * 3
                val decRaw = decodeCalCst.decodeNearest(cal.rgb[base], cal.rgb[base + 1], cal.rgb[base + 2])
                if (decRaw != syms[i]) symErrRaw++
                bitErrRaw += decodeCalCst.bitErrors(syms[i], decRaw)

                val decEq = decodeEqCst.decodeNearest(eqRgb[base], eqRgb[base + 1], eqRgb[base + 2])
                val isErr = decEq != syms[i]
                if (isErr) {
                    symErrEq++
                    val key = (syms[i] shl 16) or (decEq and 0xFFFF)
                    confMap[key] = (confMap[key] ?: 0) + 1
                }
                bitErrEq += decodeEqCst.bitErrors(syms[i], decEq)
                recordCellSpatial(cellIdx, isErr)
            }

            serRaw = symErrRaw.toDouble() / max(1, totalCells)
            serEq = symErrEq.toDouble() / max(1, totalCells)
            berRaw = bitErrRaw.toDouble() / max(1, totalCells * bitsPerSym)
            berEq = bitErrEq.toDouble() / max(1, totalCells * bitsPerSym)
            correctCells = totalCells - symErrEq

            confMap.entries.sortedByDescending { it.value }.take(5).forEach { e ->
                confusions.add(ConfusionEntry(e.key ushr 16, e.key and 0xFFFF, e.value))
            }
        } else {
            val modem = profile.blockModem!!
            val expectedBits = profile.expectedBits()!!
            val numBlocks = totalCells / modem.cellsPerBlock
            val rxRaw = DataGridPacker.unpackBlockModem(spec, modem, cal.rgb, numBlocks)
            val rxEq = DataGridPacker.unpackBlockModem(spec, modem, eqRgb, numBlocks)

            var bitErrRaw = 0; var blkErrRaw = 0
            var bitErrEq = 0; var blkErrEq = 0
            var errCellCount = 0

            for (b in 0 until numBlocks) {
                var rawBad = false
                var eqBad = false
                val bitBase = b * modem.netBitsPerBlock
                for (k in 0 until modem.netBitsPerBlock) {
                    if (rxRaw[bitBase + k] != expectedBits[bitBase + k]) {
                        bitErrRaw++; rawBad = true
                    }
                    if (rxEq[bitBase + k] != expectedBits[bitBase + k]) {
                        bitErrEq++; eqBad = true
                    }
                }
                if (rawBad) blkErrRaw++
                if (eqBad) {
                    blkErrEq++
                    errCellCount += modem.cellsPerBlock
                }
                val cellBase = b * modem.cellsPerBlock
                for (i in 0 until modem.cellsPerBlock) {
                    recordCellSpatial(dataIndices[cellBase + i], eqBad)
                }
            }
            val totalBits = max(1, expectedBits.size)
            serRaw = blkErrRaw.toDouble() / max(1, numBlocks)
            serEq = blkErrEq.toDouble() / max(1, numBlocks)
            berRaw = bitErrRaw.toDouble() / totalBits
            berEq = bitErrEq.toDouble() / totalBits
            correctCells = (numBlocks - blkErrEq) * modem.cellsPerBlock
        }

        val zoneSer = Array(3) { zy ->
            DoubleArray(3) { zx ->
                if (zoneTotals[zy][zx] > 0) zoneErrs[zy][zx].toDouble() / zoneTotals[zy][zx] else 0.0
            }
        }
        var worstZoneName = "MC"
        var worstZoneSer = -1.0
        for (zy in 0 until 3) {
            for (zx in 0 until 3) {
                if (zoneSer[zy][zx] > worstZoneSer) {
                    worstZoneSer = zoneSer[zy][zx]
                    worstZoneName = ZONE_NAMES[zy][zx]
                }
            }
        }

        val borderSer = if (borderTotal > 0) borderErrs.toDouble() / borderTotal else 0.0
        val interiorSer = if (interiorTotal > 0) interiorErrs.toDouble() / interiorTotal else 0.0

        val bounds = spec.canonicalBounds()
        val activeMp = (bounds.width * bounds.height * estimatedPitchPx * estimatedPitchPx) / 1_000_000.0
        val cap = if (berEq >= 0.5) 0.0 else (1.0 - binaryEntropy(berEq)).coerceAtLeast(0.0)
        val netKbPerMp = if (activeMp > 0.0) {
            ((profile.rawBits * cap * 0.80) / 8.0 / 1024.0) / activeMp
        } else 0.0

        return DecodeDiag(
            totalDataCells = totalCells,
            correctCells = correctCells,
            serRaw = serRaw,
            serEqualized = serEq,
            berRaw = berRaw,
            berEqualized = berEq,
            zoneSer3x3 = zoneSer,
            borderSer = borderSer,
            interiorSer = interiorSer,
            worstZoneName = worstZoneName,
            worstZoneSer = worstZoneSer,
            topConfusions = confusions,
            errorCellPositionsPx = errPositions,
            estimatedNetKbPerMp = netKbPerMp
        )
    }

    private fun buildInsights(
        img: ImageHealthStats,
        attempt: AlignmentAttempt,
        geom: GeometryDiag?,
        cal: CalibrationDiag?,
        dec: DecodeDiag?
    ): List<String> {
        val out = ArrayList<String>()
        if (img.sharpness < 0.08) {
            out.add(String.format("Low focus sharpness (%.3f): hold camera steadier or move slightly back for sharper focus.", img.sharpness))
        }
        if (img.clippedWhitePct > 8.0) {
            out.add(String.format("High white clipping (%.1f%%): specular glare or overexposure detected; tilt slightly or dim screen.", img.clippedWhitePct))
        }
        if (img.crushedBlackPct > 10.0) {
            out.add(String.format("High black crush (%.1f%%): underexposed shadows; increase illumination or exposure.", img.crushedBlackPct))
        }

        if (attempt.mesh == null) {
            val advice = when (attempt.failureStage) {
                "TOO_FEW_CANDIDATES" -> "Almost no micro-anchors detected (${attempt.rawCandidateCount}). Ensure the whole code + quiet border fits in frame and matches the selected profile."
                "PHASE_CLUSTERING_FAILED" -> "Candidates lacked a coherent chromatic vortex angle. Reduce screen glare or color cast."
                "BASIS_DISCOVERY_FAILED" -> "Anchors found (${attempt.clusteredCandidateCount}) but regular tile spacing failed. Check if selected GridSpec matches the displayed code."
                "WAVEFRONT_TOO_SMALL" -> "Mesh stopped growing after ${attempt.placedNodeCount} anchors. Likely heavy blur, extreme tilt, or severe glare splitting the grid."
                "ORIENTATION_LOCK_FAILED" -> "Grid lattice grew (${attempt.placedNodeCount} nodes) but polarity orientation lock failed. Verify matching profile seed/dimensions."
                else -> "Alignment failed at ${attempt.failureStage}."
            }
            out.add(advice)
            return out
        }

        if (geom != null) {
            if (attempt.placedNodeCount > (attempt.mesh.spec.totalAnchors * 1.15).toInt() || geom.polarityMatchPct < 88.0) {
                out.add(
                    "Likely wrong test profile selected: placed ${attempt.placedNodeCount} anchors (profile expects ${attempt.mesh.spec.totalAnchors}), polarity match only ${String.format("%.1f%%", geom.polarityMatchPct)}. Switch to the profile matching the displayed code."
                )
            }
            if (geom.missingAnchorCoords.isNotEmpty()) {
                val spec = attempt.mesh.spec
                val missingZones = geom.missingAnchorCoords.map { (ai, aj) ->
                    val zx = (ai * 3 / spec.anchorCols).coerceIn(0, 2)
                    val zy = (aj * 3 / spec.anchorRows).coerceIn(0, 2)
                    ZONE_NAMES[zy][zx]
                }.distinct().joinToString("/")
                out.add("Missed ${geom.missingAnchorCoords.size}/${geom.totalAnchors} anchors in zone(s): $missingZones (interpolated from neighbors).")
            }
            if (abs(geom.topBottomEdgeRatio - 1.0) > 0.12 ||
                abs(geom.leftRightEdgeRatio - 1.0) > 0.12 ||
                geom.maxCornerSkewDeg > 8.0
            ) {
                out.add(
                    String.format(
                        "Perspective keystone detected (top/bot=%.2f, left/right=%.2f, cornerSkew=%.1f°): squaring the camera should cut edge errors.",
                        geom.topBottomEdgeRatio, geom.leftRightEdgeRatio, geom.maxCornerSkewDeg
                    )
                )
            }
            if (geom.estimatedCellPitchPx < 3.5) {
                out.add(String.format("Small camera cell pitch (%.2f px/cell): move camera closer for more pixels per cell.", geom.estimatedCellPitchPx))
            }
        }

        if (dec != null) {
            if (dec.worstZoneSer > max(0.03, dec.interiorSer * 2.5)) {
                out.add(
                    String.format(
                        "Localized failure in %s zone (SER %.1f%% vs interior %.1f%%): check glare, focus falloff, or tilt in that corner.",
                        dec.worstZoneName, dec.worstZoneSer * 100.0, dec.interiorSer * 100.0
                    )
                )
            }
            if (dec.borderSer > max(0.03, dec.interiorSer * 2.5)) {
                out.add(
                    String.format(
                        "Outer border cells degraded (border SER %.1f%% vs interior %.1f%%): quiet zone may be clipped or perspective warp steep at edges.",
                        dec.borderSer * 100.0, dec.interiorSer * 100.0
                    )
                )
            }
            if (cal != null && dec.berEqualized < dec.berRaw * 0.85) {
                out.add(String.format("2D spatial equalizer helped (BER %.4f -> %.4f, bleed=%.3f).", dec.berRaw, dec.berEqualized, cal.estimatedBleedAlpha))
            } else if (cal != null && dec.berEqualized > dec.berRaw * 1.15 && dec.berEqualized > 0.002) {
                out.add(String.format("2D spatial equalizer amplified noise slightly (BER %.4f -> %.4f).", dec.berRaw, dec.berEqualized))
            }
            if (dec.topConfusions.isNotEmpty() && dec.serEqualized > 0.005) {
                val top = dec.topConfusions.first()
                out.add("Most frequent color confusion: symbol ${top.expectedSym} decoded as ${top.actualSym} (${top.count} times).")
            }
            if (dec.berEqualized == 0.0) {
                out.add("Perfect bit-exact decode (0 errors across ${dec.totalDataCells} cells)!")
            }
        }
        return out
    }

    private fun computeDataRmse(indices: IntArray, expected: FloatArray, actual: FloatArray): Double {
        var sumSq = 0.0
        for (idx in indices) {
            val base = idx * 3
            for (ch in 0 until 3) {
                val d = (actual[base + ch] - expected[base + ch]).toDouble()
                sumSq += d * d
            }
        }
        return sqrt(sumSq / max(1, indices.size * 3))
    }

    private fun binaryEntropy(p: Double): Double {
        if (p <= 0.0 || p >= 1.0) return 0.0
        return -(p * (ln(p) / ln(2.0)) + (1.0 - p) * (ln(1.0 - p) / ln(2.0)))
    }
}
