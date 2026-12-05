package r3.quorum.core.anchor

import r3.quorum.core.grid.GridSpec
import r3.quorum.core.image.RgbImage
import r3.quorum.core.util.Parallel

data class FusedCaptureResult(
    val fusedCellRgb: FloatArray,
    val usedFrames: Int,
    val rejectedBlurryFrames: Int,
    val perFrameDetectedAnchors: List<Int>,
    val perCellWeightSum: FloatArray,
    val referenceMesh: AlignedMesh,
    val referenceAttempt: AlignmentAttempt,
    val referenceFrameIndex: Int,
    val anyFrameDetectedAnchors: Array<BooleanArray>
)

object MultiFrameAligner {

    /**
     * Mean squared 2D discrete Laplacian of linear luminance, normalized by luminance variance
     * so exposure differences do not skew focus estimation.
     */
    fun sharpnessScore(linearImage: RgbImage): Double {
        val w = linearImage.width
        val h = linearImage.height
        if (w < 3 || h < 3) return 0.0

        val n = w * h
        val lum = FloatArray(n)
        val r = linearImage.r
        val g = linearImage.g
        val b = linearImage.b

        val chunkLumSums = DoubleArray(h)
        Parallel.parallelRange(0, h, minChunkSize = 64) { rStart, rEnd ->
            var localSum = 0.0
            for (py in rStart until rEnd) {
                val off = py * w
                for (px in 0 until w) {
                    val i = off + px
                    val y = 0.2126f * r[i] + 0.7152f * g[i] + 0.0722f * b[i]
                    lum[i] = y
                    localSum += y
                }
            }
            chunkLumSums[rStart] = localSum
        }
        var sumLum = 0.0
        for (v in chunkLumSums) sumLum += v
        val meanLum = sumLum / n

        val chunkVarSums = DoubleArray(h)
        Parallel.parallelRange(0, h, minChunkSize = 64) { rStart, rEnd ->
            var localVar = 0.0
            for (py in rStart until rEnd) {
                val off = py * w
                for (px in 0 until w) {
                    val d = lum[off + px] - meanLum
                    localVar += d * d
                }
            }
            chunkVarSums[rStart] = localVar
        }
        var varSum = 0.0
        for (v in chunkVarSums) varSum += v
        val variance = varSum / n
        if (variance < 1e-8) return 0.0

        val chunkLapSums = DoubleArray(h)
        Parallel.parallelRange(1, h - 1, minChunkSize = 64) { rStart, rEnd ->
            var localLap = 0.0
            for (py in rStart until rEnd) {
                val rowOff = py * w
                for (px in 1 until w - 1) {
                    val idx = rowOff + px
                    val lap = -4.0 * lum[idx] + lum[idx - 1] + lum[idx + 1] + lum[idx - w] + lum[idx + w]
                    localLap += lap * lap
                }
            }
            chunkLapSums[rStart] = localLap
        }
        var lapSqSum = 0.0
        for (v in chunkLapSums) lapSqSum += v
        val count = (w - 2).toDouble() * (h - 2).toDouble()
        return (lapSqSum / count) / (variance + 1e-6)
    }

    fun fuseFrames(
        frames: List<RgbImage>,
        spec: GridSpec,
        minRelativeSharpness: Double = 0.45,
        precomputedSharpness: List<Double>? = null,
        preAlignedRefIndex: Int? = null,
        preAlignedRefAttempt: AlignmentAttempt? = null,
        onFrameProgress: ((Int, Int) -> Unit)? = null
    ): FusedCaptureResult? {
        if (frames.isEmpty()) return null

        val sharpnessList = precomputedSharpness ?: frames.map { sharpnessScore(it) }
        val bestSharpness = sharpnessList.maxOrNull() ?: return null
        if (bestSharpness <= 0.0) return null

        val threshold = bestSharpness * minRelativeSharpness
        var rejectedBlurry = 0
        val sharpIndices = ArrayList<Int>(frames.size)
        for (i in frames.indices) {
            if (sharpnessList[i] >= threshold) {
                sharpIndices.add(i)
            } else {
                rejectedBlurry++
            }
        }

        val totalCells = spec.totalCells
        val accRgb = FloatArray(totalCells * 3)
        val weightSum = FloatArray(totalCells)
        val detectedCounts = ArrayList<Int>()
        val anyFrameDetected = Array(spec.anchorCols) { BooleanArray(spec.anchorRows) }
        var usedFrames = 0

        var refAttempt: AlignmentAttempt? = null
        var refFrameIdx = -1
        var refSharpness = -1.0

        // Order sharp frames with pre-aligned or sharpest reference first so remaining frames track from it.
        val orderedSharpIndices = sharpIndices.sortedWith { a, b ->
            when {
                a == preAlignedRefIndex && preAlignedRefAttempt?.mesh != null -> -1
                b == preAlignedRefIndex && preAlignedRefAttempt?.mesh != null -> 1
                else -> sharpnessList[b].compareTo(sharpnessList[a])
            }
        }

        for (stepIdx in orderedSharpIndices.indices) {
            val idx = orderedSharpIndices[stepIdx]
            onFrameProgress?.invoke(stepIdx + 1, orderedSharpIndices.size)
            val frame = frames[idx]
            val currentRefMesh = refAttempt?.mesh
            val attempt = if (preAlignedRefIndex == idx && preAlignedRefAttempt?.mesh != null) {
                preAlignedRefAttempt
            } else if (currentRefMesh != null) {
                MeshAligner.alignTrackedFromReference(frame, currentRefMesh)
                    ?: MeshAligner.alignWithDiagnostics(frame, spec)
            } else {
                MeshAligner.alignWithDiagnostics(frame, spec)
            }
            val mesh = attempt.mesh ?: continue
            usedFrames++
            detectedCounts.add(mesh.detectedCount)

            val sharp = sharpnessList[idx]
            if (refAttempt == null || sharp > refSharpness ||
                (sharp == refSharpness && mesh.detectedCount > (refAttempt.mesh?.detectedCount ?: -1))
            ) {
                refAttempt = attempt
                refFrameIdx = idx
                refSharpness = sharp
            }

            for (ai in 0 until spec.anchorCols) {
                for (aj in 0 until spec.anchorRows) {
                    if (mesh.nodes[ai][aj].detected) {
                        anyFrameDetected[ai][aj] = true
                    }
                }
            }

            val sharpnessWeight = (sharp / bestSharpness).toFloat()
            val sampled = mesh.sampleCells(frame)

            for (row in 0 until spec.rows) {
                for (col in 0 until spec.cols) {
                    val cellIdx = row * spec.cols + col
                    val base = cellIdx * 3
                    val cr = sampled[base]
                    val cg = sampled[base + 1]
                    val cb = sampled[base + 2]

                    val tileRel = mesh.tileDetectedReliability(col, row).toFloat()
                    val minCh = minOf(cr, cg, cb)
                    val glareWeight = if (minCh > 0.70f) {
                        ((1f - minCh) / 0.30f).coerceIn(0.02f, 1f)
                    } else {
                        1f
                    }
                    val w = sharpnessWeight * tileRel * glareWeight * glareWeight

                    accRgb[base] += cr * w
                    accRgb[base + 1] += cg * w
                    accRgb[base + 2] += cb * w
                    weightSum[cellIdx] += w
                }
            }
        }

        val finalRefAttempt = refAttempt
        val finalRefMesh = finalRefAttempt?.mesh
        if (usedFrames == 0 || finalRefMesh == null || refFrameIdx < 0) return null

        for (cellIdx in 0 until totalCells) {
            val w = weightSum[cellIdx]
            if (w > 0f) {
                val base = cellIdx * 3
                accRgb[base] /= w
                accRgb[base + 1] /= w
                accRgb[base + 2] /= w
            }
        }

        return FusedCaptureResult(
            fusedCellRgb = accRgb,
            usedFrames = usedFrames,
            rejectedBlurryFrames = rejectedBlurry,
            perFrameDetectedAnchors = detectedCounts,
            perCellWeightSum = weightSum,
            referenceMesh = finalRefMesh,
            referenceAttempt = finalRefAttempt,
            referenceFrameIndex = refFrameIdx,
            anyFrameDetectedAnchors = anyFrameDetected
        )
    }
}
