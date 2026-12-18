# RART AR

Cross-platform 3D spatial audio listening room & AR renderer built on **Bevy 0.20 (`wgpu 30`)**, **`avian3d`**, **`bevy_egui`**, and **`rart-spatial`**.

## Features (Phase 1 MVP)

- **Room Pack v1 (`rooms/<id>/room_pack.json`)**: Decouples acoustic geometry (`.sabundle`) from high-detail visual meshes (`.glb`), with automatic material-colored fallback rendering and `Avian3D` trimesh collision directly from any `.sabundle`.
- **First-Person Room Walking & Seating**: `WASD` + `Shift` capsule movement with collision, right-drag / Tab look-around, and press **`F`** near any seat marker to smoothly sit down / stand up.
- **Lock-Free Real-Time Spatial Audio**: Connects to `rart-spatial::SpatialSession` (zero-allocation CoreAudio/WASAPI/ALSA callback, 30 ms equal-power crossfade hot-swap whenever the listener moves or changes seats).
- **Exact RART Z-up ↔ Bevy Y-up Coordinate Mapping**: Unit-tested $SO(3)$ basis transform ensuring visual source positions and binaural HRTF localization coincide strictly.

## Quick Start

```bash
# Run the bundled CR4 Auditorium Room Pack (default audio device)
cargo run --release -- --room rooms/cr4_auditorium/room_pack.json

# Select a specific audio output device and WAV track
cargo run --release -- \
  --room rooms/cr4_auditorium/room_pack.json \
  --device "VfdPEQ 2ch" \
  --audio /path/to/dry_mono.wav \
  --gain-db -6.0
```

## Controls

- **`W / A / S / D`**: Walk (`Shift` for slow fine positioning)
- **Right-click drag**: Look around (camera orientation drives binaural HRTF in real time)
- **`F`**: Sit down in the nearest seat / stand up
- **`Space`**: Play / Pause audio
- **`R`**: Reset yaw toward the stage
- **`H`**: Toggle HUD overlay

## License

Licensed under **GNU GPL-3.0-or-later**. See [LICENSE](LICENSE).
