# RART AR

Cross-platform 3D spatial audio listening room & AR renderer built on **Bevy 0.20 (`wgpu 30`)**, **`avian3d`**, **`bevy_egui`**, **`rart-core`**, and **`rart-spatial`**.

## Highlights

- **Real-Time Multi-Source Concert Hall Auralization**: Lock-free, zero-allocation binaural spatial audio (`rart-spatial`) with 3-stage continuous movement (live direct sound tracking + shared 16-line orthogonal FDN + clickless early-reflection crossfade). Internal 48 kHz DSP automatically upsamples via zero-alloc 16-tap Blackman sinc resampling for high-rate DACs (e.g. 192 kHz).
- **Measured Loudspeakers & Concert PA Stage Rig**: Switch live between **JBL VTX A8×6 + B18×2 Line Array Rig** (4-source LR4 crossover, HF air PEQ, Cardioid/Standard sub modes, live trim height 3.25–7.00 m & automatic sub delay alignment), **JBL 4367**, **JBL L100 Classic MKII** (with Quadrex grilles), and **Omni Sphere**—complete with 1:1 PBR 3D models and real power/sensitivity preamp calibration (`VTX 0.0 dB` / `4367 -7.5 dB` / `L100 -13.5 dB` / `Omni -10.0 dB`).
- **Royalty-Free Lossless FLAC Tracks**: Native Rust FLAC decoding (`claxon`) with clickless live switching between *Beethoven Op.18 No.6 String Quartet* (HF/air, Public Domain) and *Protofunk* (LF kick/bass groove, CC BY 4.0).
- **Architectural CC0 PBR Materials & Wall Supergraphics**: Scanned Poly Haven CC0 1K PBR textures (fluted concrete walls, European oak stage, crimson velour velvet seating, dark walnut paneling, acoustic plaster canopies, seamless terrazzo floor) plus SIL OFL architectural typography murals on the auditorium's left and right side walls. See [assets/ATTRIBUTION.md](assets/ATTRIBUTION.md).
- **Single-Window AR Glasses SBS 3D & Bilingual HUD**: Off-axis asymmetric frustum stereo (`Mono`, `SBS 3D Full 3840×1080`, `SBS 3D Half 1920×1080`), `--monitor <idx>` multi-display borderless fullscreen, and a top-bar **`EN | 中文`** HUD toggle (defaults to English).
- **4-Platform Compatibility Branches (macOS / Linux / Windows / WASM)**:
  - Native desktop (macOS / Linux X11+Wayland + ALSA `I32` / Windows path normalization & `COM` serial) runs full per-reflection HRIR;
  - `wasm32` automatically activates **Sub-LF Woodworth ITD Fast Path (`1(2)`)** and **First-Order Ambisonics Shared Early Bus (`1(3)`)** (`1.91×` speedup, `260.6 µs/blk` on CR4 4-source line array, `ΔE = 0.36 dB`).

## Quick Start

```bash
# Launch the bundled BRAS CR4 Auditorium (default gain: -1.0 dB)
cargo run --release -- --room rooms/cr4_auditorium/room_pack.json

# Select a specific audio output device, SBS 3D mode, or external FLAC/WAV track
cargo run --release -- \
  --device "VfdPEQ 2ch" \
  --gain-db -1.0 \
  --sbs --fullscreen --monitor 1
```

## Controls

- **`W / A / S / D`**: Walk (`Shift` for fine slow positioning)
- **Arrow Keys / Right-click drag**: Look around (camera pose drives binaural HRTF in real time)
- **`F`**: Sit down in the nearest seat / stand up
- **`Space`**: Play / Pause audio
- **`R`**: Recenter view toward the stage
- **`F10`**: Cycle Mono / SBS 3D Full / SBS 3D Half
- **`F11`**: Toggle borderless fullscreen
- **`H`**: Toggle HUD overlay

## License

Code licensed under **GNU GPL-3.0-or-later**. See [LICENSE](LICENSE) and [assets/ATTRIBUTION.md](assets/ATTRIBUTION.md).
