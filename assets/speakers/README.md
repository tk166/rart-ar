# Measured Loudspeaker Directivity Library (`assets/speakers/`)

Drop any measured loudspeaker dataset into this directory and `rart-ar` will automatically discover it in the HUD **Speaker Directivity** switcher (or specify it via `room_pack.json` → `default_sources[].directivity` or `--speaker <path>`).

## Supported Formats (`rart_core::render::directivity::Directivity::from_path`)

1. **Klippel NFS H/V Folder** *(recommended — full asymmetric 3D balloon)*
   - A subdirectory containing `SPL Horizontal.txt` and `SPL Vertical.txt` (standard Spinorama / Erin's Audio Corner / AudioScienceReview Klippel NFS export format).
2. **CTA-2034 6-Curve Spinorama CSV / TXT** *(compact single file)*
   - Standard CSV (`Freq, On Axis, Listening Window, Early Reflections, Sound Power, ERDI, SPDI`) or Klippel `CEA2034.txt`.
   - Preserves exact on-axis SPL balance (normalized to 500–2000 Hz) and exact 4π spherical `Sound Power` (`diffuse_power_ratio = 1/Q`).
3. **RART Native Directivity JSON** (`.json`)
   - Arbitrary `(az, el)` 6-band polar balloon.

## Included Measurements & 3D Models

| Folder | Loudspeaker | Measurement Source | 6-Band DI (125–4k Hz) | 3D Model |
|---|---|---|---|---|
| `jbl_l100_classic_mkii/` | **JBL L100 Classic MKII** (12" 3-way) | Erin's Audio Corner (Klippel NFS, via public Spinorama dataset) | `1.8 / 3.9 / 5.2 / 2.6 / 3.1 / 6.8 dB` | Built-in 1:1 PBR + JS-120 stand & Quadrex grille toggle (override with `model.glb`) |
| `jbl_4367/` | **JBL 4367** (15" + D2 horn 2-way) | Erin's Audio Corner (Klippel NFS, via public Spinorama dataset) | `3.1 / 5.3 / 6.6 / 7.6 / 7.6 / 8.4 dB` | Built-in 1:1 PBR + HDI horn & plinth (override with `model.glb`) |

> **Optional Custom 3D Mesh**: Drop a `model.glb` (floor at `y = 0`, front baffle facing `-Z`, meters) into any speaker folder above and `rart-ar` will automatically load it in place of the procedural cabinet.
