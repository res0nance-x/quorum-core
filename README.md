# Quorum

**Quorum** (`r3.quorum`) is an Android app and high-density 2D optical data format built to transfer self-contained files across screens and printed media — without giant QR corner finder squares.

While a standard Version 40-L QR code tops out at ~2.95 KB, Quorum encodes **~38 KB reliably handheld** (and **58.6 KB+ raw** at the ceiling, or **100+ KB** of Deflate-compressible text, Markdown, JSON, HTML, or source code) using a hexagonal RGB color lattice, distributed chromatic vortex micro-anchors, and soft-decision QC-LDPC error correction.

> Ideal for air-gapped or zero-network transfers of Markdown documents, Kotlin/source files, PKE/SSH/GPG public keys, configs, small GIFs, audio clips, and documents — with original filename, extension, MIME type, and SHA-256 verification preserved.

---

## Features

- **Self-Contained File Payloads:** Preserves filename (with extension), MIME type, Deflate compression, and a 32-byte SHA-256 integrity digest.
- **No Giant Finder Squares:** Uses a periodic lattice of tiny 7-cell chromatic vortex micro-anchors for blind rotation, scale, perspective, and paper-curl tracking.
- **Pre-Flight Size Estimator:** Attach any file or note to see its compressed QCF wire size, capacity tier, and exact required grid dimensions before generating.
- **Handheld-First Smart Defaults:** Defaults to `RGB-8` (3 bits/cell) on a `HEX` lattice with `LDPC 3/4` and automatic Deflate compression — tuned for reliable single-shot handheld monitor scans without a tripod.
- **Multi-Frame Burst Fusion:** Optional 3-shot burst rejects blurry frames, tracks hand drift with a 6-DOF affine fit, and averages out localized specular glare.
- **Direct Save & Open:** Save decoded files straight to `Downloads/Quorum`, pick any folder via Android's document saver, or open directly in a viewer app.

---

## Usage

### Generate a Quorum Code
1. Open the **Generate** tab.
2. Tap **Attach File** (any file type — `.md`, `.kt`, `.pub`, `.gif`, `.jpg`, `.mp3`, `.docx`, etc.) or switch to **Text Note** with a custom filename/extension.
3. Review the pre-flight sizing card (original size → compressed wire size, capacity bar, and required grid/PNG dimensions).
4. Tap **Generate Quorum Code**, then **Save to Gallery** or **Share PNG** to display on a monitor or print.

### Scan & Decode
1. Open **Scan & Diagnose** (launches the full-screen 4:3 CameraX viewfinder; tap anywhere to focus).
2. Frame the entire code including its white quiet-zone border and tap **SNAP** (or **3× Burst** for glare/lower light, or **Gallery** to decode an existing photo).
3. Watch live stage progress (`Alignment` → `Header` → `Calibration` → `LDPC`).
4. On success, inspect the SHA-256 verified preview and tap **Save to Downloads**, **Save As...**, or **Open / View**.

*(Toggle **Test Patterns** / **Diagnose Pattern** in the UI to render and benchmark raw channel SNR, BER, and 3×3 spatial error maps.)*

---

## How Encoding & Decoding Works

Quorum is structured as a 4-layer optical modem pipeline in `app/src/main/java/r3/quorum/core/`:

### 1. Container Layer (`container/QuorumContainer.kt`)
Payloads are wrapped in **QCF v1** (`Quorum Container Format`):
- **18-byte preamble:** Magic `"QRM1"`, version, compression flags (`AUTO` selects Deflate vs. raw), MIME enum ID, uncompressed length, stored length, and metadata length.
- **Compact TLV metadata:** Filename (with extension), custom MIME string if not in the built-in table, optional title/timestamp/multi-part tags.
- **32-byte SHA-256 digest:** Computed over the header, metadata, and stored payload for strict end-to-end verification.

### 2. Forward Error Correction & Modulation (`fec/`, `modem/`)
- **QC-LDPC (`QcLdpcCodec.kt`):** Structured Quasi-Cyclic LDPC with codeword length `N = 3072` bits (`Z = 128`, `NB = 24`), girth ≥ 6 (4-cycle-free) base graphs, exact linear-time dual-diagonal systematic encoding, and CSR Layered Normalized Min-Sum soft-decision belief propagation across rates `1/2`, `2/3`, `3/4`, `5/6`, and `7/8`.
- **Spatial Interleaving (`SpatialInterleaver.kt`):** Deterministically permutes and scrambles coded bits across the grid so localized glare or focus falloff spreads uniformly across LDPC codewords instead of wiping out a single block.
- **Color Constellations (`ColorConstellation.kt`):**
  - `RGB_8` (default, 3 bits/cell): The 8 corners of the RGB cube — maximum Euclidean separation and immunity to monitor/camera tone-curve shifts.
  - `COLOR_16` (4 bits/cell) & `COLOR_32` (5 bits/cell): Perceptually packed 3D constellations (`w^1.60`) for higher-SNR channels.
- **Max-Log-MAP Soft Demapper (`SoftDemapper.kt`):** Converts calibrated RGB cell measurements into per-bit Log-Likelihood Ratios (LLRs) weighted by local tile anchor RMSE, anchor detection reliability, multi-frame fusion weights, and out-of-gamut glare attenuation.

### 3. Hexagonal Lattice & Micro-Anchors (`grid/Lattice.kt`, `codec/BootstrapHeader.kt`)
- **Hexagonal Grid (`HEX`):** Cells are packed on a staggered hexagonal lattice (`rowScale = √3 / 2`) with ~15.5% tighter packing efficiency than square grids and isotropic Voronoi sampling (`GridRenderer`).
- **Chromatic Vortex Micro-Anchors:** Placed every `16` cells (`tileStep = 16`). Each anchor is a 7-cell hexagon:
  - A high-contrast **white (`+1`) or black (`-1`) center cell**, whose polarity follows a deterministic SplitMix64 pattern that uniquely locks 90°/180°/270° orientation and origin without corner finder squares.
  - A **6-cell chromatic ring** cycling around the zero-sum color plane. Because additive white glare `(β, β, β)` cancels out in chromatic difference space, the vortex ring stays detectable even under heavy specular glare.
- **Self-Describing Bootstrap Header:** An 84-bit header (version, lattice type, grid dimensions, constellation, FEC rate, medium, container length, tile step, margin + **CRC-16/CCITT-FALSE**) encoded with 7 blocks of Hadamard `RM(1,3)` RGB modulation and replicated 3 times inside the top-left tile.

### 4. Blind Alignment & Channel Calibration (`anchor/`, `calib/`)
1. **Multi-Scale Chromatic Pyramid (`MicroAnchorDetector.kt`):** Transforms linear RGB into zero-sum chromatic phasor space `zx = r - 0.5g - 0.5b`, `zy = (√3/2)(g - b)` and scans a coarse-to-fine pyramid using a 4-point cardinal + vortex coherence pre-filter and 12-point ring correlation.
2. **Wavefront Mesh & Subpixel Refinement (`MeshAligner.kt`):** Clusters candidates by vortex phase and scale, discovers a fundamental lattice basis, grows the anchor grid via wavefront prediction + 2-step gap bridging, locks orientation via polarity matching, and refines every anchor to subpixel precision in its local unwarped Jacobian frame.
3. **Catmull-Rom Bicubic Resampling:** Samples each cell using a 5-point inner-core average (`±0.14` canonical pitch) over a padded 4×4 Catmull-Rom bicubic surface with analytical surface derivatives.
4. **Multi-Frame Tracked Burst (`MultiFrameAligner.kt`):** Rejects blurry frames via normalized Laplacian variance, aligns subsequent frames in milliseconds using a coarse-to-fine 6-DOF affine drift fit from the reference mesh, and fuses cell RGB weighted by sharpness, tile reliability, and glare clipping.
5. **Local Color & Tone Calibration (`LocalColorCalibrator.kt`, `SpatialEqualizer.kt`, `ToneCurveCalibrator.kt`):** Fits per-tile regularized 8-term trilinear color transforms in extended sRGB space from known anchor reference cells, estimates and deconvolves symmetric optical PSF bleed, and runs blind quantile + MAP-EM tone-curve adaptation for multi-level constellations.

---

## Building & Testing

**Requirements:** Android Studio / Gradle (JDK 17+ / Android SDK API 36, `minSdk = 26`).

```powershell
# Run all JVM unit tests (codec, LDPC, mesh alignment, optical channel simulator, replay tests)
.\gradlew.bat :app:testDebugUnitTest

# Build and install the AOT-compiled release APK onto a connected Android device
.\gradlew.bat :app:installRelease
```

### Project Layout
```text
app/src/main/java/r3/quorum/
├── MainActivity.kt               # Navigation shell (Scan & Diagnose / Generate)
├── android/
│   ├── BitmapBridge.kt           # CameraX/Bitmap <-> linear RgbImage & mesh overlays
│   ├── CaptureArchive.kt         # Optional ADB capture bundle archiving
│   └── PayloadFileHelper.kt      # File picker, MediaStore Downloads, SAF Save As, FileProvider
├── core/
│   ├── anchor/                   # MicroAnchorDetector, MeshAligner, MultiFrameAligner
│   ├── calib/                    # LocalColorCalibrator, SpatialEqualizer, ToneCurveCalibrator
│   ├── codec/                    # QuorumCodec, BootstrapHeader
│   ├── container/                # QuorumContainer (QCF v1 + Deflate + SHA-256)
│   ├── diag/                     # RealWorldDiagnostics, TestProfiles
│   ├── fec/                      # QcLdpcCodec, SoftDemapper, SpatialInterleaver
│   ├── grid/                     # GridSpec, GridRenderer, MicroAnchorPattern
│   ├── image/                    # RgbImage, ChromaticField
│   ├── modem/                    # ColorConstellation, HadamardRm13RgbModem
│   └── util/                     # Bounded thread-pool Parallel helpers
└── ui/
    ├── GenerateScreen.kt         # Attach file/note -> pre-flight estimate -> Generate/Share
    └── ScanDiagnoseScreen.kt     # 4:3 CameraX viewfinder, progress HUD, Save/Open results
```
