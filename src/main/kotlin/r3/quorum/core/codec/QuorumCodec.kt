package r3.quorum.core.codec

import r3.quorum.core.anchor.AlignedMesh
import r3.quorum.core.anchor.AlignmentAttempt
import r3.quorum.core.anchor.AutoAlignmentResult
import r3.quorum.core.anchor.MeshAligner
import r3.quorum.core.anchor.MultiFrameAligner
import r3.quorum.core.calib.LocalColorCalibrator
import r3.quorum.core.calib.SpatialEqualizer
import r3.quorum.core.calib.ToneCurveCalibrator
import r3.quorum.core.container.CompressionMode
import r3.quorum.core.container.QuorumContainer
import r3.quorum.core.container.QuorumMetadata
import r3.quorum.core.container.QuorumPayload
import r3.quorum.core.diag.GeometryDiag
import r3.quorum.core.diag.ImageHealthStats
import r3.quorum.core.diag.RealWorldDiagnostics
import r3.quorum.core.diag.TargetMedium
import r3.quorum.core.fec.FecRate
import r3.quorum.core.fec.LdpcBlockResult
import r3.quorum.core.fec.QcLdpcCodec
import r3.quorum.core.fec.SoftDemapper
import r3.quorum.core.fec.SpatialInterleaver
import r3.quorum.core.grid.GridRenderer
import r3.quorum.core.grid.GridSpec
import r3.quorum.core.grid.LatticeType
import r3.quorum.core.grid.MicroAnchorPattern
import r3.quorum.core.image.RgbImage
import r3.quorum.core.util.Parallel
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

data class QuorumEncodeOptions(
    val constellation: ConstellationId = ConstellationId.RGB_8,
    val fecRate: FecRate = FecRate.RATE_3_4,
    val latticeType: LatticeType = LatticeType.HEX,
    val medium: TargetMedium = TargetMedium.SCREEN,
    val compression: CompressionMode = CompressionMode.AUTO,
    val targetAspectRatio: Double = 4.0 / 3.0,
    val renderPitchPx: Int? = null,
    val minAnchorCols: Int = 3,
    val minAnchorRows: Int = 3
)

data class EncodedQuorum(
    val header: BootstrapHeader,
    val spec: GridSpec,
    val cellRgb: FloatArray,
    val linearImage: RgbImage,
    val containerBytes: ByteArray,
    val compressedOnWire: Boolean,
    val fecBlockCount: Int,
    val payloadCellCount: Int,
    val renderPitchPx: Int
)

data class DecodeProgress(
    val fraction: Float,
    val stage: String
)

enum class CapacityTier {
    COMPACT,
    COMFORTABLE,
    TOO_LARGE
}

data class QuorumEncodeEstimate(
    val rawByteSize: Int,
    val containerByteSize: Int,
    val compressedOnWire: Boolean,
    val maxContainerBytes: Int,
    val options: QuorumEncodeOptions,
    val spec: GridSpec?,
    val fecBlockCount: Int,
    val imageWidthPx: Int,
    val imageHeightPx: Int,
    val tier: CapacityTier,
    val fits: Boolean,
    val summary: String
)

data class QuorumDecodeResult(
    val payload: QuorumPayload?,
    val header: BootstrapHeader?,
    val failureStage: String?,
    val failureDetail: String?,
    val mesh: AlignedMesh?,
    val alignmentAttempt: AlignmentAttempt?,
    val frameCount: Int,
    val usedFrames: Int,
    val rejectedBlurryFrames: Int,
    val imageStats: ImageHealthStats,
    val geometry: GeometryDiag?,
    val anchorSnrDb: Double?,
    val estimatedBleedAlpha: Double?,
    val estimatedGammas: Triple<Double, Double, Double>? = null,
    val fecBlocksTotal: Int,
    val fecBlocksConverged: Int,
    val fecTotalIterations: Int,
    val fecCorrectedBits: Int,
    val alignElapsedMs: Long,
    val fecElapsedMs: Long,
    val totalElapsedMs: Long,
    val insights: List<String>
) {
    val succeeded: Boolean get() = payload != null

    fun formatLogReport(): String {
        val sb = StringBuilder()
        sb.appendLine("=== QUORUM AUTO-DECODE REPORT ===")
        if (header != null) {
            sb.appendLine(
                "Header: ${header.constellation.label} | FEC=${header.fecRate.label} | " +
                    "grid=${header.cols}x${header.rows} (${header.latticeType}) | " +
                    "medium=${header.medium} | container=${header.containerByteLen}B"
            )
        } else {
            sb.appendLine("Header: NOT DECODED")
        }
        sb.appendLine(
            "Frames: captured=$frameCount, used=$usedFrames, rejectedBlurry=$rejectedBlurryFrames | " +
                "total=${totalElapsedMs}ms (align=${alignElapsedMs}ms, fec=${fecElapsedMs}ms)"
        )
        sb.appendLine(
            String.format(
                "Image: %dx%d | sharpness=%.3f | meanLum=%.3f | clippedWhite=%.1f%% | crushedBlack=%.1f%%",
                imageStats.width, imageStats.height, imageStats.sharpness,
                imageStats.meanLuminance, imageStats.clippedWhitePct, imageStats.crushedBlackPct
            )
        )
        if (alignmentAttempt != null) {
            sb.appendLine(
                String.format(
                    "Alignment: %s | rawCands=%d | clustered=%d | placed=%d | phase=%s | radius=%s",
                    alignmentAttempt.failureStage ?: "LOCKED",
                    alignmentAttempt.rawCandidateCount,
                    alignmentAttempt.clusteredCandidateCount,
                    alignmentAttempt.placedNodeCount,
                    alignmentAttempt.dominantPhaseDeg?.let { String.format("%.1fdeg", it) } ?: "n/a",
                    alignmentAttempt.medianRadiusPx?.let { String.format("%.1fpx", it) } ?: "n/a"
                )
            )
        }
        if (geometry != null) {
            sb.appendLine(
                String.format(
                    "Geometry: anchors=%d/%d (%.1f%%) | polMatch=%.1f%% | pitch=%.2fpx | top/bot=%.3f | left/right=%.3f | cornerSkew=%.1fdeg",
                    geometry.detectedAnchors, geometry.totalAnchors,
                    geometry.detectedAnchors * 100.0 / max(1, geometry.totalAnchors),
                    geometry.polarityMatchPct, geometry.estimatedCellPitchPx,
                    geometry.topBottomEdgeRatio, geometry.leftRightEdgeRatio, geometry.maxCornerSkewDeg
                )
            )
        }
        if (anchorSnrDb != null && estimatedBleedAlpha != null) {
            val gammaTag = estimatedGammas?.let {
                String.format(" | gamma=(%.2f,%.2f,%.2f)", it.first, it.second, it.third)
            } ?: ""
            sb.appendLine(
                String.format(
                    "Calibration: anchorSNR=%.1fdB | bleedAlpha=%.3f%s",
                    anchorSnrDb, estimatedBleedAlpha, gammaTag
                )
            )
        }
        if (fecBlocksTotal > 0) {
            sb.appendLine(
                "LDPC FEC: converged=$fecBlocksConverged/$fecBlocksTotal | totalIters=$fecTotalIterations | correctedBits=$fecCorrectedBits"
            )
        }
        if (payload != null) {
            val compTag = if (payload.compressedOnWire) "DEFLATE" else "RAW"
            sb.appendLine(
                "Payload: VERIFIED (SHA-256) | mime=${payload.metadata.mimeType} | " +
                    "raw=${payload.data.size}B ($compTag wire=${payload.wireByteSize}B)"
            )
        } else {
            sb.appendLine("Status: FAILED at ${failureStage ?: "UNKNOWN"} (${failureDetail ?: "n/a"})")
        }
        if (insights.isNotEmpty()) {
            sb.appendLine("Insights:")
            for (ins in insights) {
                sb.appendLine("  - $ins")
            }
        }
        sb.appendLine("==================================")
        return sb.toString()
    }
}

/**
 * End-to-end Layer 1..4 Quorum encoder & blind multi-frame soft-decision decoder.
 */
object QuorumCodec {

    val MONITOR_CONSERVATIVE_OPTIONS = QuorumEncodeOptions(
        constellation = ConstellationId.RGB_8,
        fecRate = FecRate.RATE_3_4,
        latticeType = LatticeType.HEX,
        medium = TargetMedium.SCREEN,
        compression = CompressionMode.AUTO
    )

    // Verified 10/10 on real handheld monitor captures at 11.4–14.4 dB without a tripod:
    // Compact tier: <= 313x266 (~22.2 KB wire, >= 6.4 px/cell on 2400px capture)
    // Comfortable conservative cap: 409x346 (~38.5 KB wire, >= 5.1 px/cell on 2400px capture)
    val MONITOR_COMPACT_MAX_SPEC = GridSpec(LatticeType.HEX, cols = 313, rows = 266)
    val MONITOR_CONSERVATIVE_MAX_SPEC = GridSpec(LatticeType.HEX, cols = 409, rows = 346)

    fun maxContainerBytesFor(
        spec: GridSpec,
        constellation: ConstellationId,
        fecRate: FecRate
    ): Int {
        val payloadCells = BootstrapHeaderCodec.payloadCellIndices(spec).size
        val blocks = (payloadCells * constellation.bitsPerCell) / QcLdpcCodec.N
        return blocks * fecRate.dataBytes
    }

    val MONITOR_COMPACT_MAX_CONTAINER_BYTES: Int by lazy {
        maxContainerBytesFor(MONITOR_COMPACT_MAX_SPEC, ConstellationId.RGB_8, FecRate.RATE_3_4)
    }

    val MONITOR_MAX_CONTAINER_BYTES: Int by lazy {
        maxContainerBytesFor(MONITOR_CONSERVATIVE_MAX_SPEC, ConstellationId.RGB_8, FecRate.RATE_3_4)
    }

    fun defaultRenderPitchPx(spec: GridSpec, options: QuorumEncodeOptions): Int {
        return options.renderPitchPx ?: if (options.medium == TargetMedium.PRINT) {
            when {
                spec.totalCells > 50_000 -> 6
                spec.totalCells > 5_000 -> 10
                else -> 16
            }
        } else {
            when {
                spec.totalCells > 50_000 -> 4
                spec.totalCells > 5_000 -> 6
                else -> 12
            }
        }
    }

    fun estimate(
        data: ByteArray,
        metadata: QuorumMetadata,
        options: QuorumEncodeOptions = MONITOR_CONSERVATIVE_OPTIONS,
        maxContainerBytes: Int = MONITOR_MAX_CONTAINER_BYTES
    ): QuorumEncodeEstimate {
        val containerBytes = QuorumContainer.pack(data, metadata, options.compression)
        val compressedOnWire = (containerBytes[5].toInt() and 0x03) == 1
        val dataBytesPerBlock = options.fecRate.dataBytes
        val numBlocks = max(1, (containerBytes.size + dataBytesPerBlock - 1) / dataBytesPerBlock)
        val bitsPerCell = options.constellation.bitsPerCell
        val requiredCells = (numBlocks * QcLdpcCodec.N + bitsPerCell - 1) / bitsPerCell
        val fits = containerBytes.size <= maxContainerBytes

        if (!fits) {
            val overBytes = containerBytes.size - maxContainerBytes
            val summary = "Too large: QCF wire ${containerBytes.size} B exceeds ${maxContainerBytes} B reliable limit by $overBytes B."
            return QuorumEncodeEstimate(
                rawByteSize = data.size,
                containerByteSize = containerBytes.size,
                compressedOnWire = compressedOnWire,
                maxContainerBytes = maxContainerBytes,
                options = options,
                spec = null,
                fecBlockCount = numBlocks,
                imageWidthPx = 0,
                imageHeightPx = 0,
                tier = CapacityTier.TOO_LARGE,
                fits = false,
                summary = summary
            )
        }

        val spec = chooseGridSpec(
            requiredPayloadCells = requiredCells,
            latticeType = options.latticeType,
            targetAspectRatio = options.targetAspectRatio,
            minAnchorCols = options.minAnchorCols,
            minAnchorRows = options.minAnchorRows
        )
        val pitch = defaultRenderPitchPx(spec, options)
        val (imgW, imgH) = GridRenderer.renderedDimensions(spec, pitch)
        val tier = if (containerBytes.size <= MONITOR_COMPACT_MAX_CONTAINER_BYTES) {
            CapacityTier.COMPACT
        } else {
            CapacityTier.COMFORTABLE
        }
        val tierLabel = if (tier == CapacityTier.COMPACT) "Compact · Easy Handheld" else "Reliable Handheld"
        val summary = "$tierLabel: ${spec.cols}×${spec.rows} HEX (${spec.totalAnchors} anchors) · ${imgW}×${imgH} px"
        return QuorumEncodeEstimate(
            rawByteSize = data.size,
            containerByteSize = containerBytes.size,
            compressedOnWire = compressedOnWire,
            maxContainerBytes = maxContainerBytes,
            options = options,
            spec = spec,
            fecBlockCount = numBlocks,
            imageWidthPx = imgW,
            imageHeightPx = imgH,
            tier = tier,
            fits = true,
            summary = summary
        )
    }

    fun chooseGridSpec(
        requiredPayloadCells: Int,
        latticeType: LatticeType,
        targetAspectRatio: Double = 4.0 / 3.0,
        minAnchorCols: Int = 3,
        minAnchorRows: Int = 3
    ): GridSpec {
        val tileStep = 16
        val margin = 4
        var bestSpec: GridSpec? = null
        var bestScore = Double.POSITIVE_INFINITY

        for (ac in minAnchorCols..42) {
            val cols = 2 * margin + (ac - 1) * tileStep + 1
            for (ar in minAnchorRows..42) {
                val rows = (if (latticeType == LatticeType.HEX) 2 * margin + 2 else 2 * margin + 1) + (ar - 1) * tileStep
                if (cols > 2047 || rows > 2047) continue
                val spec = GridSpec(
                    type = latticeType,
                    cols = cols,
                    rows = rows,
                    tileStepCols = tileStep,
                    tileStepRows = tileStep,
                    anchorMarginCols = margin,
                    anchorMarginRows = margin
                )
                val payloadCells = spec.totalCells - spec.totalAnchors * (if (latticeType == LatticeType.HEX) 7 else 9) -
                    3 * BootstrapHeaderCodec.HEADER_CELLS_PER_COPY
                if (payloadCells < requiredPayloadCells) continue

                val bounds = spec.canonicalBounds()
                val aspect = bounds.width / max(bounds.height, 1e-6)
                val aspectPenalty = abs(kotlin.math.ln(aspect / targetAspectRatio)) * spec.totalCells.toDouble() * 0.45
                val obj = spec.totalCells.toDouble() + aspectPenalty
                if (obj < bestScore) {
                    // Verify exact payload index count once as a sanity check.
                    if (BootstrapHeaderCodec.payloadCellIndices(spec).size >= requiredPayloadCells) {
                        bestScore = obj
                        bestSpec = spec
                    }
                }
            }
        }

        return bestSpec ?: error("Payload requires $requiredPayloadCells cells which exceeds maximum 2047x2047 grid")
    }

    fun encode(
        data: ByteArray,
        metadata: QuorumMetadata,
        options: QuorumEncodeOptions = QuorumEncodeOptions()
    ): EncodedQuorum {
        val containerBytes = QuorumContainer.pack(data, metadata, options.compression)
        val unpacked = QuorumContainer.unpack(containerBytes)!!
        val dataBytesPerBlock = options.fecRate.dataBytes
        val numBlocks = max(1, (containerBytes.size + dataBytesPerBlock - 1) / dataBytesPerBlock)

        val rawDataBits = BooleanArray(numBlocks * options.fecRate.kBits)
        for (byteIdx in containerBytes.indices) {
            val v = containerBytes[byteIdx].toInt() and 0xFF
            val base = byteIdx * 8
            for (k in 0 until 8) {
                rawDataBits[base + k] = ((v ushr k) and 1) != 0
            }
        }

        val codedBits = BooleanArray(numBlocks * QcLdpcCodec.N)
        for (b in 0 until numBlocks) {
            QcLdpcCodec.encodeBlock(
                rate = options.fecRate,
                dataBits = rawDataBits,
                dataBitOffset = b * options.fecRate.kBits,
                outCodeword = codedBits,
                outOffset = b * QcLdpcCodec.N
            )
        }

        val bitsPerCell = options.constellation.bitsPerCell
        val requiredCells = (codedBits.size + bitsPerCell - 1) / bitsPerCell
        val spec = chooseGridSpec(
            requiredPayloadCells = requiredCells,
            latticeType = options.latticeType,
            targetAspectRatio = options.targetAspectRatio,
            minAnchorCols = options.minAnchorCols,
            minAnchorRows = options.minAnchorRows
        )

        val payloadIndices = BootstrapHeaderCodec.payloadCellIndices(spec)
        val totalSlots = payloadIndices.size * bitsPerCell
        val interleavedBits = SpatialInterleaver.interleaveAndScramble(codedBits, totalSlots)

        val cellRgb = FloatArray(spec.totalCells * 3)
        val cst = options.constellation.constellation
        for (i in payloadIndices.indices) {
            val bitBase = i * bitsPerCell
            var sym = 0
            for (k in 0 until bitsPerCell) {
                if (interleavedBits[bitBase + k]) sym = sym or (1 shl k)
            }
            cst.encodeSymbol(sym, cellRgb, payloadIndices[i] * 3)
        }

        val header = BootstrapHeader(
            version = 2,
            latticeType = spec.type,
            cols = spec.cols,
            rows = spec.rows,
            constellation = options.constellation,
            fecRate = options.fecRate,
            medium = options.medium,
            containerByteLen = containerBytes.size,
            tileStep = spec.tileStepCols,
            anchorMargin = spec.anchorMarginCols
        )
        BootstrapHeaderCodec.stampIntoCells(header, spec, cellRgb)
        stampAnchors(spec, cellRgb)

        val pitch = defaultRenderPitchPx(spec, options)
        val linear = GridRenderer.renderLinearImage(spec, cellRgb, renderPitchPx = pitch, quietZoneWhite = true)

        return EncodedQuorum(
            header = header,
            spec = spec,
            cellRgb = cellRgb,
            linearImage = linear,
            containerBytes = containerBytes,
            compressedOnWire = unpacked.compressedOnWire,
            fecBlockCount = numBlocks,
            payloadCellCount = payloadIndices.size,
            renderPitchPx = pitch
        )
    }

    fun decode(
        linearFrames: List<RgbImage>,
        onProgress: ((DecodeProgress) -> Unit)? = null
    ): QuorumDecodeResult {
        require(linearFrames.isNotEmpty()) { "linearFrames must not be empty" }
        val t0 = System.nanoTime()
        fun totalMs(): Long = (System.nanoTime() - t0) / 1_000_000L

        onProgress?.invoke(DecodeProgress(0.05f, "Scoring frame sharpness..."))
        val sharpnessList = linearFrames.map { MultiFrameAligner.sharpnessScore(it) }
        val bestSharpness = sharpnessList.maxOrNull() ?: 0.0
        val sharpestIdx = sharpnessList.indices.maxByOrNull { sharpnessList[it] } ?: 0
        val imgStats = RealWorldDiagnostics.computeImageStats(linearFrames[sharpestIdx])

        val sharpOrder = linearFrames.indices
            .filter { sharpnessList[it] >= bestSharpness * 0.45 && bestSharpness > 0.0 }
            .sortedByDescending { sharpnessList[it] }

        if (sharpOrder.isEmpty()) {
            return QuorumDecodeResult(
                payload = null,
                header = null,
                failureStage = "ALL_FRAMES_BLURRY",
                failureDetail = "Best sharpness=$bestSharpness",
                mesh = null,
                alignmentAttempt = null,
                frameCount = linearFrames.size,
                usedFrames = 0,
                rejectedBlurryFrames = linearFrames.size,
                imageStats = imgStats,
                geometry = null,
                anchorSnrDb = null,
                estimatedBleedAlpha = null,
                fecBlocksTotal = 0,
                fecBlocksConverged = 0,
                fecTotalIterations = 0,
                fecCorrectedBits = 0,
                alignElapsedMs = totalMs(),
                fecElapsedMs = 0L,
                totalElapsedMs = totalMs(),
                insights = listOf("All captured frames lacked sharp detail. Hold camera steadier.")
            )
        }

        // Step 1: Blind alignment on sharpest frame (falling back across sharp frames).
        val tAlign0 = System.nanoTime()
        var refAuto: AutoAlignmentResult? = null
        var refFrameIdx = -1
        var bestFailedAuto: AutoAlignmentResult? = null
        for (idx in sharpOrder) {
            val auto = MeshAligner.alignAuto(linearFrames[idx]) { frac, stage ->
                onProgress?.invoke(DecodeProgress(frac, stage))
            }
            if (auto.provisionalMesh != null) {
                refAuto = auto
                refFrameIdx = idx
                break
            } else if (bestFailedAuto == null ||
                auto.attempt.placedNodeCount > bestFailedAuto.attempt.placedNodeCount ||
                auto.attempt.rawCandidateCount > bestFailedAuto.attempt.rawCandidateCount
            ) {
                bestFailedAuto = auto
            }
        }
        if (refAuto == null || refAuto.provisionalMesh == null) {
            val alignMs = (System.nanoTime() - tAlign0) / 1_000_000L
            val failedAttempt = bestFailedAuto?.attempt
            val stageDetail = failedAttempt?.failureStage ?: "ALIGNMENT_FAILED"
            return QuorumDecodeResult(
                payload = null,
                header = null,
                failureStage = "ALIGNMENT_FAILED",
                failureDetail = "Stage=$stageDetail across ${sharpOrder.size} sharp frames (cands=${failedAttempt?.rawCandidateCount ?: 0}, clustered=${failedAttempt?.clusteredCandidateCount ?: 0})",
                mesh = null,
                alignmentAttempt = failedAttempt,
                frameCount = linearFrames.size,
                usedFrames = 0,
                rejectedBlurryFrames = linearFrames.size - sharpOrder.size,
                imageStats = imgStats,
                geometry = null,
                anchorSnrDb = null,
                estimatedBleedAlpha = null,
                fecBlocksTotal = 0,
                fecBlocksConverged = 0,
                fecTotalIterations = 0,
                fecCorrectedBits = 0,
                alignElapsedMs = alignMs,
                fecElapsedMs = 0L,
                totalElapsedMs = totalMs(),
                insights = listOf("Micro-anchor alignment failed at $stageDetail. Ensure full code + white border fits cleanly in frame.")
            )
        }

        // Step 2: Fast corner-only BootstrapHeader decode, falling back to full-grid calibration only if needed.
        onProgress?.invoke(DecodeProgress(0.50f, "Decoding bootstrap header..."))
        var header: BootstrapHeader? = null
        val provMesh = refAuto.provisionalMesh!!
        val refFrame = linearFrames[refFrameIdx]
        val candidateSpecs = listOf(
            provMesh.spec,
            provMesh.spec.copy(type = if (provMesh.spec.type == LatticeType.HEX) LatticeType.SQUARE else LatticeType.HEX)
        )
        for (candSpec in candidateSpecs) {
            val m = if (candSpec === provMesh.spec) provMesh else MeshAligner.finalizeMeshForSpec(refAuto, candSpec)
            val cornerRgb = LocalColorCalibrator.calibrateCornerForHeader(refFrame, m, inSrgbSpace = true)
            if (cornerRgb != null) {
                header = BootstrapHeaderCodec.decodeFromCells(candSpec, cornerRgb, m)
                if (header != null) break
            }
            val sampled = m.sampleCells(refFrame)
            val cal = LocalColorCalibrator.calibrate(refFrame, m, sampled, inSrgbSpace = true)
            header = BootstrapHeaderCodec.decodeFromCells(candSpec, cal.rgb, m)
            if (header != null) break
            val detFlags = Array(candSpec.anchorCols) { ai -> BooleanArray(candSpec.anchorRows) { aj -> m.nodes[ai][aj].detected } }
            val eq = SpatialEqualizer.equalize(
                cal.rgb, candSpec, detFlags,
                isSrgbSpace = true,
                overrideBleedAlpha = cal.affineBleedAlpha
            )
            header = BootstrapHeaderCodec.decodeFromCells(candSpec, eq.rgb, m)
            if (header != null) break
        }

        if (header == null) {
            val alignMs = (System.nanoTime() - tAlign0) / 1_000_000L
            val geom = RealWorldDiagnostics.computeGeometryDiag(provMesh)
            return QuorumDecodeResult(
                payload = null,
                header = null,
                failureStage = "HEADER_DECODE_FAILED",
                failureDetail = "Locked ${provMesh.detectedCount}/${provMesh.totalCount} provisional anchors, but bootstrap CRC-16 failed",
                mesh = provMesh,
                alignmentAttempt = refAuto.attempt,
                frameCount = linearFrames.size,
                usedFrames = 1,
                rejectedBlurryFrames = linearFrames.size - sharpOrder.size,
                imageStats = imgStats,
                geometry = geom,
                anchorSnrDb = null,
                estimatedBleedAlpha = null,
                fecBlocksTotal = 0,
                fecBlocksConverged = 0,
                fecTotalIterations = 0,
                fecCorrectedBits = 0,
                alignElapsedMs = alignMs,
                fecElapsedMs = 0L,
                totalElapsedMs = totalMs(),
                insights = listOf("Anchor lattice locked, but all 3 bootstrap header copies failed CRC-16. Try steadier shot or less top-left glare.")
            )
        }

        // Step 3: Finalize exact mesh and fuse across all sharp burst frames if multiple.
        val exactSpec = header.toGridSpec()
        val exactRefMesh = MeshAligner.finalizeMeshForSpec(refAuto, exactSpec)
        val exactRefAttempt = refAuto.attempt.copy(mesh = exactRefMesh)

        val finalMesh: AlignedMesh
        val finalAttempt: AlignmentAttempt
        val finalRefImage: RgbImage
        val finalSampled: FloatArray
        val anyFrameDetected: Array<BooleanArray>?
        val perCellWeightSum: FloatArray?
        val usedFrames: Int
        val rejectedBlurry: Int

        if (linearFrames.size > 1) {
            val fused = MultiFrameAligner.fuseFrames(
                frames = linearFrames,
                spec = exactSpec,
                precomputedSharpness = sharpnessList,
                preAlignedRefIndex = refFrameIdx,
                preAlignedRefAttempt = exactRefAttempt,
                onFrameProgress = { done, total ->
                    val frac = 0.55f + 0.17f * done.toFloat() / total.coerceAtLeast(1)
                    onProgress?.invoke(DecodeProgress(frac, "Aligning & fusing frame $done/$total..."))
                }
            )
            if (fused != null) {
                finalMesh = fused.referenceMesh
                finalAttempt = fused.referenceAttempt
                finalRefImage = linearFrames[fused.referenceFrameIndex]
                finalSampled = fused.fusedCellRgb
                anyFrameDetected = fused.anyFrameDetectedAnchors
                perCellWeightSum = fused.perCellWeightSum
                usedFrames = fused.usedFrames
                rejectedBlurry = fused.rejectedBlurryFrames
            } else {
                onProgress?.invoke(DecodeProgress(0.60f, "Sampling grid cells..."))
                finalMesh = exactRefMesh
                finalAttempt = exactRefAttempt
                finalRefImage = refFrame
                finalSampled = exactRefMesh.sampleCells(refFrame)
                anyFrameDetected = null
                perCellWeightSum = null
                usedFrames = 1
                rejectedBlurry = linearFrames.size - sharpOrder.size
            }
        } else {
            onProgress?.invoke(DecodeProgress(0.60f, "Sampling grid cells..."))
            finalMesh = exactRefMesh
            finalAttempt = exactRefAttempt
            finalRefImage = refFrame
            finalSampled = exactRefMesh.sampleCells(refFrame)
            anyFrameDetected = null
            perCellWeightSum = null
            usedFrames = 1
            rejectedBlurry = 0
        }

        val alignMs = (System.nanoTime() - tAlign0) / 1_000_000L
        val geomDiag = RealWorldDiagnostics.computeGeometryDiag(finalMesh)

        // Step 4: Local color calibration, adaptive equalization, tone-curve adaptation, soft demapping, deinterleaving & parallel QC-LDPC.
        val tFec0 = System.nanoTime()
        onProgress?.invoke(DecodeProgress(0.75f, "Calibrating local color & equalizing..."))
        val cal = LocalColorCalibrator.calibrate(finalRefImage, finalMesh, preSampledRgb = finalSampled, inSrgbSpace = true)
        val detFlags = anyFrameDetected ?: Array(exactSpec.anchorCols) { ai ->
            BooleanArray(exactSpec.anchorRows) { aj -> finalMesh.nodes[ai][aj].detected }
        }
        val eq = SpatialEqualizer.equalize(
            cal.rgb, exactSpec, detFlags,
            isSrgbSpace = true,
            overrideBleedAlpha = cal.affineBleedAlpha
        )

        val payloadIndices = BootstrapHeaderCodec.payloadCellIndices(exactSpec)
        val baseCst = header.resolvedConstellation()
        val toneEq = ToneCurveCalibrator.adapt(
            calibratedSrgb = eq.rgb,
            spec = exactSpec,
            payloadCellIndices = payloadIndices,
            baseConstellation = baseCst,
            cal = cal,
            mesh = finalMesh,
            anyFrameDetected = anyFrameDetected
        )
        val fecRate = header.fecRate
        val dataBytesPerBlock = fecRate.dataBytes
        val numBlocks = max(1, (header.containerByteLen + dataBytesPerBlock - 1) / dataBytesPerBlock)
        val activeCodedBits = numBlocks * QcLdpcCodec.N

        onProgress?.invoke(DecodeProgress(0.80f, "Demapping soft bits..."))
        val eqSlotLlrs = SoftDemapper.demapConstellationToLlrs(
            spec = exactSpec,
            constellation = toneEq.adaptedConstellation,
            payloadCellIndices = payloadIndices,
            calibratedRgb = eq.rgb,
            cal = cal,
            mesh = finalMesh,
            anyFrameDetected = anyFrameDetected,
            perCellWeightSum = perCellWeightSum,
            empiricalPayloadRmse = toneEq.empiricalPayloadRmse
        )
        val eqBlockLlrs = SpatialInterleaver.deinterleaveAndDescrambleLlrs(eqSlotLlrs, activeCodedBits)

        onProgress?.invoke(DecodeProgress(0.82f, "Decoding LDPC (0/$numBlocks)..."))
        val blockResults = arrayOfNulls<LdpcBlockResult>(numBlocks)
        val blocksDone = AtomicInteger(0)
        Parallel.parallelFor(numBlocks, minChunkSize = 1) { b ->
            blockResults[b] = QcLdpcCodec.decodeBlock(fecRate, eqBlockLlrs, b * QcLdpcCodec.N)
            val done = blocksDone.incrementAndGet()
            if (done == numBlocks || (done and 7) == 0) {
                val frac = 0.82f + 0.16f * done.toFloat() / numBlocks
                onProgress?.invoke(DecodeProgress(frac, "Decoding LDPC ($done/$numBlocks)..."))
            }
        }

        if (eq.estimatedBleedAlpha >= 0.13) {
            val failedBlocks = (0 until numBlocks).filter { blockResults[it]?.converged != true }
            if (failedBlocks.isNotEmpty()) {
                val toneCal = ToneCurveCalibrator.adapt(
                    calibratedSrgb = cal.rgb,
                    spec = exactSpec,
                    payloadCellIndices = payloadIndices,
                    baseConstellation = baseCst,
                    cal = cal,
                    mesh = finalMesh,
                    anyFrameDetected = anyFrameDetected
                )
                val calSlotLlrs = SoftDemapper.demapConstellationToLlrs(
                    spec = exactSpec,
                    constellation = toneCal.adaptedConstellation,
                    payloadCellIndices = payloadIndices,
                    calibratedRgb = cal.rgb,
                    cal = cal,
                    mesh = finalMesh,
                    anyFrameDetected = anyFrameDetected,
                    perCellWeightSum = perCellWeightSum,
                    empiricalPayloadRmse = toneCal.empiricalPayloadRmse
                )
                val calBlockLlrs = SpatialInterleaver.deinterleaveAndDescrambleLlrs(calSlotLlrs, activeCodedBits)
                Parallel.parallelFor(failedBlocks.size, minChunkSize = 1) { idx ->
                    val b = failedBlocks[idx]
                    val retry = QcLdpcCodec.decodeBlock(fecRate, calBlockLlrs, b * QcLdpcCodec.N)
                    if (retry.converged) blockResults[b] = retry
                }
            }
        }

        var remainingFailed = (0 until numBlocks).filter { blockResults[it]?.converged != true }
        if (remainingFailed.isNotEmpty()) {
            // Fallback A: softer LLR temperature on existing eqBlockLlrs for overconfident blocks.
            Parallel.parallelFor(remainingFailed.size, minChunkSize = 1) { idx ->
                val b = remainingFailed[idx]
                val off = b * QcLdpcCodec.N
                val scaled = FloatArray(QcLdpcCodec.N) { k -> eqBlockLlrs[off + k] * 0.55f }
                val retry = QcLdpcCodec.decodeBlock(fecRate, scaled, 0)
                if (retry.converged) blockResults[b] = retry
            }

            remainingFailed = (0 until numBlocks).filter { blockResults[it]?.converged != true }
            if (remainingFailed.isNotEmpty()) {
                // Fallback B: 3x4 affine calibration (linear for RGB-8, sRGB for multi-level) + Soft-EM.
                val affineSrgb = baseCst.hasIntermediateLevels()
                val affineCal = LocalColorCalibrator.calibrate(
                    finalRefImage,
                    finalMesh,
                    preSampledRgb = finalSampled,
                    inSrgbSpace = affineSrgb,
                    useTrilinear = false
                )
                val affineTone = ToneCurveCalibrator.adapt(
                    calibratedSrgb = affineCal.rgb,
                    spec = exactSpec,
                    payloadCellIndices = payloadIndices,
                    baseConstellation = baseCst,
                    cal = affineCal,
                    mesh = finalMesh,
                    anyFrameDetected = anyFrameDetected
                )
                val affineSlotLlrs = SoftDemapper.demapConstellationToLlrs(
                    spec = exactSpec,
                    constellation = affineTone.adaptedConstellation,
                    payloadCellIndices = payloadIndices,
                    calibratedRgb = affineCal.rgb,
                    cal = affineCal,
                    mesh = finalMesh,
                    anyFrameDetected = anyFrameDetected,
                    perCellWeightSum = perCellWeightSum,
                    empiricalPayloadRmse = affineTone.empiricalPayloadRmse
                )
                val affineBlockLlrs = SpatialInterleaver.deinterleaveAndDescrambleLlrs(affineSlotLlrs, activeCodedBits)
                Parallel.parallelFor(remainingFailed.size, minChunkSize = 1) { idx ->
                    val b = remainingFailed[idx]
                    val retry = QcLdpcCodec.decodeBlock(fecRate, affineBlockLlrs, b * QcLdpcCodec.N)
                    if (retry.converged) blockResults[b] = retry
                }

                // Fallback C: averaged trilinear + affine LLRs for any blocks still failing.
                remainingFailed = (0 until numBlocks).filter { blockResults[it]?.converged != true }
                if (remainingFailed.isNotEmpty()) {
                    Parallel.parallelFor(remainingFailed.size, minChunkSize = 1) { idx ->
                        val b = remainingFailed[idx]
                        val off = b * QcLdpcCodec.N
                        val combined = FloatArray(QcLdpcCodec.N) { k ->
                            0.5f * (eqBlockLlrs[off + k] + affineBlockLlrs[off + k])
                        }
                        val retry = QcLdpcCodec.decodeBlock(fecRate, combined, 0)
                        if (retry.converged) blockResults[b] = retry
                    }
                }
            }
        }

        val decodedDataBits = BooleanArray(numBlocks * fecRate.kBits)
        var convergedBlocks = 0
        var totalIters = 0
        var correctedBits = 0
        for (b in 0 until numBlocks) {
            val res = blockResults[b]!!
            if (res.converged) convergedBlocks++
            totalIters += res.iterations
            correctedBits += res.flippedBits
            System.arraycopy(res.dataBits, 0, decodedDataBits, b * fecRate.kBits, fecRate.kBits)
        }

        onProgress?.invoke(DecodeProgress(0.99f, "Verifying SHA-256..."))
        val containerBytes = ByteArray(header.containerByteLen)
        for (byteIdx in containerBytes.indices) {
            val base = byteIdx * 8
            var v = 0
            for (k in 0 until 8) {
                if (decodedDataBits[base + k]) v = v or (1 shl k)
            }
            containerBytes[byteIdx] = v.toByte()
        }

        val (payload, containerErr) = QuorumContainer.unpackWithError(containerBytes)
        val fecMs = (System.nanoTime() - tFec0) / 1_000_000L

        val insights = buildAutoInsights(
            imgStats = imgStats,
            geom = geomDiag,
            snrDb = cal.estimatedSnrDb,
            bleedAlpha = eq.estimatedBleedAlpha,
            fecTotal = numBlocks,
            fecConverged = convergedBlocks,
            correctedBits = correctedBits,
            containerErr = containerErr,
            payload = payload
        )

        return QuorumDecodeResult(
            payload = payload,
            header = header,
            failureStage = if (payload == null) {
                if (convergedBlocks < numBlocks) "FEC_UNCORRECTABLE" else "CONTAINER_INTEGRITY_FAILED"
            } else null,
            failureDetail = containerErr,
            mesh = finalMesh,
            alignmentAttempt = finalAttempt,
            frameCount = linearFrames.size,
            usedFrames = usedFrames,
            rejectedBlurryFrames = rejectedBlurry,
            imageStats = imgStats,
            geometry = geomDiag,
            anchorSnrDb = cal.estimatedSnrDb,
            estimatedBleedAlpha = eq.estimatedBleedAlpha,
            estimatedGammas = if (baseCst.hasIntermediateLevels()) {
                Triple(toneEq.gammaR, toneEq.gammaG, toneEq.gammaB)
            } else null,
            fecBlocksTotal = numBlocks,
            fecBlocksConverged = convergedBlocks,
            fecTotalIterations = totalIters,
            fecCorrectedBits = correctedBits,
            alignElapsedMs = alignMs,
            fecElapsedMs = fecMs,
            totalElapsedMs = totalMs(),
            insights = insights
        )
    }

    private fun buildAutoInsights(
        imgStats: ImageHealthStats,
        geom: GeometryDiag,
        snrDb: Double,
        bleedAlpha: Double,
        fecTotal: Int,
        fecConverged: Int,
        correctedBits: Int,
        containerErr: String?,
        payload: QuorumPayload?
    ): List<String> {
        val out = ArrayList<String>()
        if (imgStats.sharpness < 0.08) {
            out.add(String.format("Low focus sharpness (%.3f): hold camera steadier.", imgStats.sharpness))
        }
        if (geom.missingAnchorCoords.isNotEmpty()) {
            out.add("Interpolated ${geom.missingAnchorCoords.size}/${geom.totalAnchors} occluded/glare anchors.")
        }
        if (payload != null) {
            if (correctedBits == 0) {
                out.add("Clean channel decode: 0 bit errors across $fecTotal LDPC blocks (SHA-256 verified).")
            } else {
                out.add("Recovered $correctedBits bit errors cleanly across $fecTotal QC-LDPC blocks (SHA-256 verified).")
            }
        } else {
            if (fecConverged < fecTotal) {
                out.add("LDPC converged on $fecConverged/$fecTotal blocks (anchor SNR=${String.format("%.1fdB", snrDb)}, bleed=${String.format("%.3f", bleedAlpha)}). Try burst capture or lower glare.")
            }
            if (containerErr != null) {
                out.add("Container check failed: $containerErr")
            }
        }
        return out
    }

    private fun stampAnchors(spec: GridSpec, out: FloatArray) {
        for (aj in 0 until spec.anchorRows) {
            for (ai in 0 until spec.anchorCols) {
                val (ac, ar) = spec.anchorGridCell(ai, aj)
                val pol = spec.anchorPolarity(ai, aj)
                val cells = MicroAnchorPattern.cellsForAnchor(spec.type, pol)
                for (o in cells) {
                    val c = ac + o.dCol
                    val r = ar + o.dRow
                    if (c in 0 until spec.cols && r in 0 until spec.rows) {
                        val base = (r * spec.cols + c) * 3
                        out[base] = o.r
                        out[base + 1] = o.g
                        out[base + 2] = o.b
                    }
                }
            }
        }
    }
}
