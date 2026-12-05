package r3.quorum.core.container

import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.ByteArrayInputStream
import java.security.MessageDigest
import java.util.zip.DataFormatException
import java.util.zip.Deflater
import java.util.zip.Inflater

enum class QuorumMimeType(val id: Int, val mime: String) {
    CUSTOM(0, "application/octet-stream"),
    TEXT_PLAIN(1, "text/plain"),
    TEXT_MARKDOWN(2, "text/markdown"),
    TEXT_HTML(3, "text/html"),
    APPLICATION_JSON(4, "application/json"),
    IMAGE_WEBP(5, "image/webp"),
    IMAGE_PNG(6, "image/png"),
    IMAGE_JPEG(7, "image/jpeg"),
    AUDIO_OPUS(8, "audio/opus"),
    APPLICATION_OCTET_STREAM(9, "application/octet-stream");

    companion object {
        fun fromMime(mime: String): QuorumMimeType {
            val normalized = mime.trim().lowercase()
            return entries.firstOrNull { it != CUSTOM && it.mime == normalized } ?: CUSTOM
        }

        fun fromId(id: Int): QuorumMimeType? = entries.firstOrNull { it.id == id }
    }
}

enum class CompressionMode { AUTO, NONE, DEFLATE }

data class MultiPartInfo(
    val transferId: Int,
    val partIndex: Int,
    val totalParts: Int
)

data class QuorumMetadata(
    val mimeType: String,
    val filename: String? = null,
    val title: String? = null,
    val createdAtEpochMs: Long? = null,
    val multiPart: MultiPartInfo? = null
)

data class QuorumPayload(
    val metadata: QuorumMetadata,
    val data: ByteArray,
    val compressedOnWire: Boolean,
    val wireByteSize: Int
)

/**
 * Layer 1 — Quorum Container Format (QCF v1):
 * Fixed 18-byte preamble + compact TLV metadata + raw/Deflate payload + 32-byte SHA-256 integrity digest.
 */
object QuorumContainer {

    private val MAGIC = byteArrayOf(0x51, 0x52, 0x4D, 0x31) // "QRM1"
    private const val VERSION: Byte = 1
    private const val COMP_NONE = 0
    private const val COMP_DEFLATE = 1
    private const val FLAG_MULTIPART = 0x04

    private const val TAG_CUSTOM_MIME = 0x01
    private const val TAG_FILENAME = 0x02
    private const val TAG_TITLE = 0x03
    private const val TAG_CREATED_AT = 0x04
    private const val TAG_MULTIPART = 0x05

    private const val MIN_SIZE = 18 + 32

    fun pack(
        payload: ByteArray,
        metadata: QuorumMetadata,
        compression: CompressionMode = CompressionMode.AUTO
    ): ByteArray {
        val knownMime = QuorumMimeType.fromMime(metadata.mimeType)
        val tlvOut = ByteArrayOutputStream()
        val tlvDos = DataOutputStream(tlvOut)

        if (knownMime == QuorumMimeType.CUSTOM) {
            writeTlvString(tlvDos, TAG_CUSTOM_MIME, metadata.mimeType.trim())
        }
        if (!metadata.filename.isNullOrEmpty()) {
            writeTlvString(tlvDos, TAG_FILENAME, metadata.filename)
        }
        if (!metadata.title.isNullOrEmpty()) {
            writeTlvString(tlvDos, TAG_TITLE, metadata.title)
        }
        if (metadata.createdAtEpochMs != null) {
            tlvDos.writeByte(TAG_CREATED_AT)
            tlvDos.writeShort(8)
            tlvDos.writeLong(metadata.createdAtEpochMs)
        }
        if (metadata.multiPart != null) {
            tlvDos.writeByte(TAG_MULTIPART)
            tlvDos.writeShort(8)
            tlvDos.writeInt(metadata.multiPart.transferId)
            tlvDos.writeShort(metadata.multiPart.partIndex and 0xFFFF)
            tlvDos.writeShort(metadata.multiPart.totalParts and 0xFFFF)
        }
        tlvDos.flush()
        val tlvBytes = tlvOut.toByteArray()
        require(tlvBytes.size <= 65535) { "Metadata TLV exceeds 64 KB limit" }

        val (storedPayload, compCode) = when (compression) {
            CompressionMode.NONE -> payload to COMP_NONE
            CompressionMode.DEFLATE -> deflateBytes(payload) to COMP_DEFLATE
            CompressionMode.AUTO -> {
                val compressed = deflateBytes(payload)
                if (compressed.size < payload.size) {
                    compressed to COMP_DEFLATE
                } else {
                    payload to COMP_NONE
                }
            }
        }

        val flags = (compCode and 0x03) or (if (metadata.multiPart != null) FLAG_MULTIPART else 0)
        val bodyOut = ByteArrayOutputStream(18 + tlvBytes.size + storedPayload.size + 32)
        val dos = DataOutputStream(bodyOut)
        dos.write(MAGIC)
        dos.writeByte(VERSION.toInt())
        dos.writeByte(flags)
        dos.writeByte(knownMime.id)
        dos.writeByte(0) // reserved
        dos.writeInt(payload.size)
        dos.writeInt(storedPayload.size)
        dos.writeShort(tlvBytes.size)
        dos.write(tlvBytes)
        dos.write(storedPayload)
        dos.flush()

        val body = bodyOut.toByteArray()
        val digest = MessageDigest.getInstance("SHA-256").digest(body)
        val full = ByteArray(body.size + digest.size)
        System.arraycopy(body, 0, full, 0, body.size)
        System.arraycopy(digest, 0, full, body.size, digest.size)
        return full
    }

    fun unpack(bytes: ByteArray): QuorumPayload? = unpackWithError(bytes).first

    fun unpackWithError(bytes: ByteArray): Pair<QuorumPayload?, String?> {
        if (bytes.size < MIN_SIZE) {
            return null to "Container too short (${bytes.size} bytes < $MIN_SIZE)"
        }
        for (i in 0 until 4) {
            if (bytes[i] != MAGIC[i]) {
                return null to "Invalid QCF magic header"
            }
        }
        if (bytes[4] != VERSION) {
            return null to "Unsupported QCF version ${bytes[4].toInt() and 0xFF}"
        }

        val dataLen = bytes.size - 32
        val expectedHash = MessageDigest.getInstance("SHA-256").digest(bytes.copyOfRange(0, dataLen))
        for (i in 0 until 32) {
            if (expectedHash[i] != bytes[dataLen + i]) {
                return null to "QCF SHA-256 integrity mismatch"
            }
        }

        return try {
            val dis = DataInputStream(ByteArrayInputStream(bytes, 0, dataLen))
            dis.skipBytes(5)
            val flags = dis.readUnsignedByte()
            val compCode = flags and 0x03
            val mimeId = dis.readUnsignedByte()
            dis.readUnsignedByte() // reserved
            val uncompressedLen = dis.readInt()
            val storedLen = dis.readInt()
            val metadataLen = dis.readUnsignedShort()

            if (uncompressedLen < 0 || storedLen < 0 || 18 + metadataLen + storedLen != dataLen) {
                return null to "Invalid QCF section lengths (meta=$metadataLen, stored=$storedLen, data=$dataLen)"
            }

            val metaBytes = ByteArray(metadataLen)
            dis.readFully(metaBytes)
            val storedBytes = ByteArray(storedLen)
            dis.readFully(storedBytes)

            var customMime: String? = null
            var filename: String? = null
            var title: String? = null
            var createdAt: Long? = null
            var multiPart: MultiPartInfo? = null

            val mDis = DataInputStream(ByteArrayInputStream(metaBytes))
            var remaining = metadataLen
            while (remaining >= 3) {
                val tag = mDis.readUnsignedByte()
                val tLen = mDis.readUnsignedShort()
                remaining -= 3
                if (tLen > remaining) {
                    return null to "Corrupt QCF TLV entry (tag=$tag, len=$tLen)"
                }
                val valBytes = ByteArray(tLen)
                mDis.readFully(valBytes)
                remaining -= tLen
                when (tag) {
                    TAG_CUSTOM_MIME -> customMime = valBytes.toString(Charsets.UTF_8)
                    TAG_FILENAME -> filename = valBytes.toString(Charsets.UTF_8)
                    TAG_TITLE -> title = valBytes.toString(Charsets.UTF_8)
                    TAG_CREATED_AT -> if (tLen == 8) {
                        createdAt = DataInputStream(ByteArrayInputStream(valBytes)).readLong()
                    }
                    TAG_MULTIPART -> if (tLen == 8) {
                        val mpDis = DataInputStream(ByteArrayInputStream(valBytes))
                        val tid = mpDis.readInt()
                        val idx = mpDis.readUnsignedShort()
                        val tot = mpDis.readUnsignedShort()
                        multiPart = MultiPartInfo(tid, idx, tot)
                    }
                }
            }

            val mimeStr = customMime ?: QuorumMimeType.fromId(mimeId)?.mime ?: "application/octet-stream"
            val rawData = when (compCode) {
                COMP_NONE -> {
                    if (storedBytes.size != uncompressedLen) {
                        return null to "Uncompressed length mismatch (${storedBytes.size} != $uncompressedLen)"
                    }
                    storedBytes
                }
                COMP_DEFLATE -> inflateBytes(storedBytes, uncompressedLen)
                    ?: return null to "Deflate decompression failed"
                else -> return null to "Unsupported compression mode $compCode"
            }

            QuorumPayload(
                metadata = QuorumMetadata(
                    mimeType = mimeStr,
                    filename = filename,
                    title = title,
                    createdAtEpochMs = createdAt,
                    multiPart = multiPart
                ),
                data = rawData,
                compressedOnWire = compCode == COMP_DEFLATE,
                wireByteSize = bytes.size
            ) to null
        } catch (e: Exception) {
            null to "Malformed QCF container: ${e.message}"
        }
    }

    private fun writeTlvString(dos: DataOutputStream, tag: Int, text: String) {
        val bytes = text.toByteArray(Charsets.UTF_8)
        require(bytes.size <= 65535) { "TLV string too long (${bytes.size} bytes)" }
        dos.writeByte(tag)
        dos.writeShort(bytes.size)
        dos.write(bytes)
    }

    private fun deflateBytes(input: ByteArray): ByteArray {
        val deflater = Deflater(6)
        deflater.setInput(input)
        deflater.finish()
        val out = ByteArrayOutputStream(input.size)
        val buf = ByteArray(4096)
        while (!deflater.finished()) {
            val count = deflater.deflate(buf)
            if (count > 0) out.write(buf, 0, count)
        }
        deflater.end()
        return out.toByteArray()
    }

    private fun inflateBytes(input: ByteArray, expectedLen: Int): ByteArray? {
        val inflater = Inflater()
        return try {
            inflater.setInput(input)
            val out = ByteArrayOutputStream(expectedLen.coerceAtLeast(16))
            val buf = ByteArray(4096)
            var total = 0
            while (!inflater.finished()) {
                val count = inflater.inflate(buf)
                if (count == 0) {
                    if (inflater.needsInput() || inflater.needsDictionary()) break
                } else {
                    total += count
                    if (total > expectedLen + 65536) return null
                    out.write(buf, 0, count)
                }
            }
            val result = out.toByteArray()
            if (result.size == expectedLen) result else null
        } catch (_: DataFormatException) {
            null
        } finally {
            inflater.end()
        }
    }
}
