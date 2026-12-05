package r3.quorum.core.fec

/**
 * Layer 2 — Deterministic Fisher-Yates bit interleaver and bit whitener.
 * Spreads localized specular glare or defocused corners uniformly across all QC-LDPC codewords
 * and keeps color-symbol frequencies balanced for camera AWB/AE stability.
 */
object SpatialInterleaver {

    private const val PERM_SEED = 0x51A7_147E_9981_2B4DL
    private const val SCRAMBLE_SEED = 0x5C8A_B1E0_7731_9D23L

    fun buildBitPermutation(totalBitSlots: Int, seed: Long = PERM_SEED): IntArray {
        val perm = IntArray(totalBitSlots) { it }
        var state = seed
        for (i in totalBitSlots - 1 downTo 1) {
            state = splitMix64(state + 0x9E3779B97F4A7C15UL.toLong())
            val j = ((state ushr 1) % (i + 1).toLong()).toInt()
            val tmp = perm[i]
            perm[i] = perm[j]
            perm[j] = tmp
        }
        return perm
    }

    fun scrambleBit(index: Int, seed: Long = SCRAMBLE_SEED): Boolean {
        val h = splitMix64(seed xor (index.toLong() * 0x9E3779B97F4A7C15UL.toLong()))
        return (h ushr 63) != 0L
    }

    fun interleaveAndScramble(codedBits: BooleanArray, totalBitSlots: Int): BooleanArray {
        require(codedBits.size <= totalBitSlots) {
            "Coded bit count (${codedBits.size}) exceeds available bit slots ($totalBitSlots)"
        }
        val perm = buildBitPermutation(totalBitSlots)
        val out = BooleanArray(totalBitSlots) { idx ->
            scrambleBit(idx, SCRAMBLE_SEED xor 0x13579BDF2468ACE0L)
        }
        for (i in codedBits.indices) {
            out[perm[i]] = codedBits[i] xor scrambleBit(i)
        }
        return out
    }

    fun deinterleaveAndDescrambleLlrs(
        slotLlrs: FloatArray,
        activeCodedBits: Int
    ): FloatArray {
        require(activeCodedBits <= slotLlrs.size) {
            "Active coded bits ($activeCodedBits) exceeds demapped LLR slots (${slotLlrs.size})"
        }
        val perm = buildBitPermutation(slotLlrs.size)
        val out = FloatArray(activeCodedBits)
        for (i in 0 until activeCodedBits) {
            val llr = slotLlrs[perm[i]]
            out[i] = if (scrambleBit(i)) -llr else llr
        }
        return out
    }

    private fun splitMix64(input: Long): Long {
        var z = input + 0x9E3779B97F4A7C15UL.toLong()
        z = (z xor (z ushr 30)) * 0xBF58476D1CE4E5B9UL.toLong()
        z = (z xor (z ushr 27)) * 0x94D049BB133111EBUL.toLong()
        return z xor (z ushr 31)
    }
}
