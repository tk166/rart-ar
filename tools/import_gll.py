#!/usr/bin/env python3
"""
JBL / AFMG EASE `.gll` -> RART 3D Line Array & Subwoofer Directivity Importer.

Invokes `CWBudde/gll-tools` (`gllinfo`) to decode an official EASE `.gll` file's
complex 3D spherical balloons (1/24-octave magnitude + phase), performs exact
3D coherent wave-field superposition for a curved J-line-array and standard /
cardioid subwoofer stacks, and writes open RART `Directivity` JSON files
(`10° az × 5° el` spherical grid) directly consumable by `rart-core` and `rart-ar`.

Usage:
    python3 tools/import_gll.py \
        --gll "/path/to/VTX A8_B18 EASE GLL V1.1.gll" \
        --gllinfo "/path/to/gllinfo-darwin-arm64" \
        --out assets/speakers/jbl_vtx_a8_b18_array
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np

OCTAVE_CENTERS_HZ = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0]
C_SOUND = 343.0


def parse_gll_balloon_csv(
    csv_path: Path,
    step_deg: float,
    quarter_symmetry: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Decode `gllinfo acoustic --export-csv` using exact EASE GLL response indexing:
      - Meridian 0 (`m = 0°`, horizontal plane): `n_p = 180/step + 1` entries (`p = 0..180°`).
      - Meridians `1..n_m-1`: each has `n_p - 2` interior parallels (`p = step..180-step`).
        For Quarter symmetry: `m in 0..90°` (`n_m = 90/step + 1`).
        For None (full): `m in 0..360-step` (`n_m = 360/step`).

    Returns:
        freqs: [F] float64 Hz
        meridians_deg: [M] float64
        parallels_deg: [P] float64
        grid: [M, P, F] complex128 response
    """
    n_p = int(round(180.0 / step_deg)) + 1
    n_m = int(round(90.0 / step_deg)) + 1 if quarter_symmetry else int(round(360.0 / step_deg))
    expected_responses = n_p + (n_m - 1) * (n_p - 2)

    meridians = np.arange(n_m, dtype=np.float64) * step_deg
    parallels = np.arange(n_p, dtype=np.float64) * step_deg

    # First pass: collect frequencies from response 0
    freqs_list: list[float] = []
    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header[0] == "response_index", f"unexpected CSV header: {header}"
        for row in reader:
            if int(row[0]) == 0:
                freqs_list.append(float(row[3]))
            else:
                break
    freqs = np.array(freqs_list, dtype=np.float64)
    n_f = len(freqs)
    raw = np.zeros((expected_responses, n_f), dtype=np.complex128)

    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        fi = 0
        last_idx = -1
        for row in reader:
            idx = int(row[0])
            if idx != last_idx:
                last_idx = idx
                fi = 0
            if idx < expected_responses and fi < n_f:
                amp = 10.0 ** (float(row[4]) / 20.0)
                ph = float(row[5])
                raw[idx, fi] = amp * (math.cos(ph) + 1j * math.sin(ph))
            fi += 1

    grid = np.zeros((n_m, n_p, n_f), dtype=np.complex128)
    # Meridian 0 includes both poles (0° and 180°)
    grid[0, :, :] = raw[0:n_p, :]
    pole_front = grid[0, 0, :]
    pole_rear = grid[0, n_p - 1, :]
    cursor = n_p
    for mi in range(1, n_m):
        grid[mi, 0, :] = pole_front
        grid[mi, 1 : n_p - 1, :] = raw[cursor : cursor + (n_p - 2), :]
        grid[mi, n_p - 1, :] = pole_rear
        cursor += n_p - 2
    assert cursor == expected_responses, f"cursor {cursor} != {expected_responses}"
    return freqs, meridians, parallels, grid


def sample_balloon_complex(
    grid: np.ndarray,
    step_deg: float,
    quarter_symmetry: bool,
    ux: np.ndarray,
    uy: np.ndarray,
    uz: np.ndarray,
) -> np.ndarray:
    """
    Bilinearly sample EASE GLL complex balloon `[M, P, F]` for direction vectors
    `(ux, uy, uz)` in box-local coordinates (`+X` front, `+Y` left, `+Z` up).
    """
    n_m, n_p, _ = grid.shape
    par_deg = np.degrees(np.arccos(np.clip(ux, -1.0, 1.0)))
    # Meridian 0° = horizontal (+Y), 90° = vertical (+Z)
    mer_deg = np.degrees(np.arctan2(uz, uy)) % 360.0
    if quarter_symmetry:
        # Fold 0..360° into 0..90° symmetrically across horizontal & vertical planes
        mer_deg = np.where(mer_deg > 180.0, 360.0 - mer_deg, mer_deg)
        mer_deg = np.where(mer_deg > 90.0, 180.0 - mer_deg, mer_deg)
        m_pos = np.clip(mer_deg / step_deg, 0.0, n_m - 1.000001)
        m0 = np.floor(m_pos).astype(np.int64)
        m1 = np.minimum(m0 + 1, n_m - 1)
        tm = (m_pos - m0)[..., None]
    else:
        m_pos = (mer_deg / step_deg) % n_m
        m0 = np.floor(m_pos).astype(np.int64) % n_m
        m1 = (m0 + 1) % n_m
        tm = (m_pos - np.floor(m_pos))[..., None]

    p_pos = np.clip(par_deg / step_deg, 0.0, n_p - 1.000001)
    p0 = np.floor(p_pos).astype(np.int64)
    p1 = np.minimum(p0 + 1, n_p - 1)
    tp = (p_pos - p0)[..., None]

    c00 = grid[m0, p0]
    c10 = grid[m1, p0]
    c01 = grid[m0, p1]
    c11 = grid[m1, p1]
    return (
        c00 * (1.0 - tm) * (1.0 - tp)
        + c10 * tm * (1.0 - tp)
        + c01 * (1.0 - tm) * tp
        + c11 * tm * tp
    )


def compute_di_6band(az_deg: np.ndarray, el_deg: np.ndarray, db_grid: np.ndarray) -> list[float]:
    """Compute 4π spherical Directivity Index (dB) on the output `(az, el)` grid."""
    lin = 10.0 ** (db_grid / 20.0)
    # Find on-axis (az=0, el=0)
    ia0 = int(np.argmin(np.abs(az_deg)))
    ie0 = int(np.argmin(np.abs(el_deg)))
    on_sq = lin[ia0, ie0] ** 2

    # Spherical midpoint integration over az in [-180, 180) and el in [-90, 90]
    el_rad = np.radians(el_deg)
    weights = np.cos(el_rad)
    # Exclude duplicate +180° azimuth wrap column
    az_mask = az_deg < 179.999
    pow_grid = (lin[az_mask] ** 2) * weights[None, :, None]
    mean_pow = pow_grid.sum(axis=(0, 1)) / (np.sum(az_mask) * weights.sum())
    return [float(10.0 * math.log10(max(on_sq[b], 1e-12) / max(mean_pow[b], 1e-12))) for b in range(6)]


def synthesize_j_line_array(
    freqs: np.ndarray,
    lf_grid: np.ndarray,
    mf_grid: np.ndarray,
    hf_grid: np.ndarray,
    splay_angles_deg: list[float],
    pivot_step_m: float = 0.227,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Coherently synthesize a curved N-box JBL VTX A8 J-line-array 3D balloon
    using exact 3D box-to-box pivot offsets and progressive splay angles.
    """
    # Compute cumulative downward tilt and 3D acoustic center of each box
    cum_deg: list[float] = []
    acc = 0.0
    for s in splay_angles_deg:
        acc += s
        cum_deg.append(acc)

    # Chain pivot positions downwards (-Z), tilting forward (+X) as array curves
    positions: list[np.ndarray] = []
    cur = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    for deg in cum_deg:
        rad = math.radians(deg)
        # Box hangs downwards along local -Z rotated by +deg around +Y (tilting +X down toward -Z)
        step = np.array([-pivot_step_m * math.sin(rad), 0.0, -pivot_step_m * math.cos(rad)])
        positions.append(cur + 0.5 * step)
        cur = cur + step
    # Recenter around array midpoint and reference acoustic main-lobe tilt (median box tilt)
    pos_arr = np.array(positions)
    pos_arr -= pos_arr.mean(axis=0, keepdims=True)
    ref_tilt_deg = float(np.mean(cum_deg[: max(2, len(cum_deg) // 2)]))
    # Tilt box angles relative to array's nominal forward axis so el = 0° aligns with main lobe!
    rel_tilts_deg = [d - ref_tilt_deg for d in cum_deg]
    # Rotate box positions into the same array-axis frame
    rt = math.radians(-ref_tilt_deg)
    c_rt, s_rt = math.cos(rt), math.sin(rt)
    rot_pos = np.empty_like(pos_arr)
    rot_pos[:, 0] = c_rt * pos_arr[:, 0] + s_rt * pos_arr[:, 2]
    rot_pos[:, 1] = pos_arr[:, 1]
    rot_pos[:, 2] = -s_rt * pos_arr[:, 0] + c_rt * pos_arr[:, 2]

    # Output high-res spherical grid: 10° azimuth (-180..180) × 5° elevation (-90..90)
    az_deg = np.arange(-180.0, 180.1, 10.0)
    el_deg = np.arange(-90.0, 90.1, 5.0)
    az_r = np.radians(az_deg)[:, None]
    el_r = np.radians(el_deg)[None, :]
    ux = np.cos(el_r) * np.cos(az_r)
    uy = np.cos(el_r) * np.sin(az_r)
    uz = np.broadcast_to(np.sin(el_r), ux.shape)

    # Combine LF (<350 Hz), MF (350..1500 Hz), HF (>=1500 Hz) per octave band
    out_db = np.zeros((len(az_deg), len(el_deg), 6), dtype=np.float64)
    n_boxes = len(splay_angles_deg)

    for b, fc in enumerate(OCTAVE_CENTERS_HZ):
        f_lo = fc / math.sqrt(2.0)
        f_hi = fc * math.sqrt(2.0)
        f_idx = np.where((freqs >= f_lo) & (freqs <= f_hi))[0]
        band_freqs = freqs[f_idx]

        # Select transducer balloon matching VTX A8's 3-way crossover (350 Hz / 1500 Hz)
        if fc <= 250.0:
            src_grid, step = lf_grid[:, :, f_idx], 5.0
        elif fc <= 1000.0:
            src_grid, step = mf_grid[:, :, f_idx], 5.0
        else:
            src_grid, step = hf_grid[:, :, f_idx], 2.0

        h_sum = np.zeros((len(az_deg), len(el_deg), len(f_idx)), dtype=np.complex128)
        for k in range(n_boxes):
            # Rotate direction vector into box k's local frame (tilted down by rel_tilts_deg[k])
            a = math.radians(rel_tilts_deg[k])
            ca, sa = math.cos(a), math.sin(a)
            # Box tilted downward by +a: its +X points to (cos a, 0, -sin a), +Z to (sin a, 0, cos a)
            bx = ca * ux - sa * uz
            by = uy
            bz = sa * ux + ca * uz
            h_box = sample_balloon_complex(src_grid, step, True, bx, by, bz)
            # Exact far-field propagation phase: |R*u - r_k| ≈ R - (r_k · u) => exp(+j 2π f (r_k · u) / c)
            proj = rot_pos[k, 0] * ux + rot_pos[k, 1] * uy + rot_pos[k, 2] * uz
            phase = +2.0 * math.pi * proj[..., None] * band_freqs[None, None, :] / C_SOUND
            h_sum += h_box * np.exp(1j * phase)

        # Band power average (normalized to on-axis az=0, el=0 = 0 dB)
        band_pow = np.mean(np.abs(h_sum / n_boxes) ** 2, axis=-1)
        ia0 = int(np.argmin(np.abs(az_deg)))
        ie0 = int(np.argmin(np.abs(el_deg)))
        ref_pow = max(float(band_pow[ia0, ie0]), 1e-12)
        out_db[:, :, b] = 10.0 * np.log10(np.maximum(band_pow / ref_pow, 1e-10))

    return az_deg, el_deg, out_db


def synthesize_b18_sub_stack(
    freqs: np.ndarray,
    b18_grid: np.ndarray,
    cardioid: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesize a 2-box stacked JBL VTX B18 subwoofer balloon (`10° az × 10° el`):
      - `cardioid = False`: 2 forward-firing B18 stacked vertically (`dz = 0.564 m`).
      - `cardioid = True`: 1 forward B18 + 1 rear-facing B18 REAR (`dx = -0.618 m` acoustic offset,
        `delay = 0.618 / 343 = 1.80 ms`, polarity inverted — matching JBL `B18 80 REAR` cardioid).
    """
    az_deg = np.arange(-180.0, 180.1, 10.0)
    el_deg = np.arange(-90.0, 90.1, 10.0)
    az_r = np.radians(az_deg)[:, None]
    el_r = np.radians(el_deg)[None, :]
    ux = np.cos(el_r) * np.cos(az_r)
    uy = np.cos(el_r) * np.sin(az_r)
    uz = np.broadcast_to(np.sin(el_r), ux.shape)

    # B18 operates primarily 20..200 Hz (we integrate 63..125 Hz for band 0 & copy smoothly upwards
    # since LR4 80 Hz LPF attenuates >250 Hz by >40 dB anyway)
    out_db = np.zeros((len(az_deg), len(el_deg), 6), dtype=np.float64)
    band_ranges = [
        (45.0, 140.0),   # 125 Hz slot (carries actual B18 sub-bass operating band!)
        (140.0, 220.0),  # 250 Hz slot (upper B18 roll-off edge)
        (140.0, 220.0),
        (140.0, 220.0),
        (140.0, 220.0),
        (140.0, 220.0),
    ]
    d_cardioid_m = 0.618  # Exact B18 REAR acoustic offset from JBL VTX A8/B18 XGLL
    delay_s = d_cardioid_m / C_SOUND
    dz_stack = 0.564

    for b, (f_lo, f_hi) in enumerate(band_ranges):
        f_idx = np.where((freqs >= f_lo) & (freqs <= f_hi))[0]
        band_freqs = freqs[f_idx]
        sub_grid = b18_grid[:, :, f_idx]

        h_front = sample_balloon_complex(sub_grid, 5.0, False, ux, uy, uz)
        if not cardioid:
            # 2 stacked forward B18s at z = ±0.282 m
            ph0 = +2.0 * math.pi * (-0.5 * dz_stack * uz)[..., None] * band_freqs[None, None, :] / C_SOUND
            ph1 = +2.0 * math.pi * (+0.5 * dz_stack * uz)[..., None] * band_freqs[None, None, :] / C_SOUND
            h_tot = 0.5 * (h_front * np.exp(1j * ph0) + h_front * np.exp(1j * ph1))
        else:
            # Front B18 at (0, 0, -0.282), Rear B18 flipped 180° at (-0.618, 0, +0.282) + inverted + delayed
            # Rear propagation: exp(+j 2π f (r_rear · u) / c) * exp(-j 2π f delay_s)
            # At ux = -1 (180° rear): r_rear · u / c - delay_s = +d/c - d/c = 0 => exact rear cancellation!
            h_rear = sample_balloon_complex(sub_grid, 5.0, False, -ux, -uy, uz)
            ph_f = +2.0 * math.pi * (-0.5 * dz_stack * uz)[..., None] * band_freqs[None, None, :] / C_SOUND
            proj_r = -d_cardioid_m * ux + 0.5 * dz_stack * uz
            ph_r = 2.0 * math.pi * (proj_r[..., None] / C_SOUND - delay_s) * band_freqs[None, None, :]
            h_tot = 0.5 * (h_front * np.exp(1j * ph_f) - h_rear * np.exp(1j * ph_r))

        band_pow = np.mean(np.abs(h_tot) ** 2, axis=-1)
        ia0 = int(np.argmin(np.abs(az_deg)))
        ie0 = int(np.argmin(np.abs(el_deg)))
        ref_pow = max(float(band_pow[ia0, ie0]), 1e-12)
        out_db[:, :, b] = 10.0 * np.log10(np.maximum(band_pow / ref_pow, 1e-10))

    return az_deg, el_deg, out_db


def write_rart_directivity_json(
    out_path: Path,
    source_name: str,
    az_deg: np.ndarray,
    el_deg: np.ndarray,
    db_grid: np.ndarray,
) -> None:
    payload = {
        "source": source_name,
        "az_deg": [round(float(x), 3) for x in az_deg],
        "el_deg": [round(float(x), 3) for x in el_deg],
        # rart-core Directivity::from_json layout: gains_db[el_idx][az_idx][band]
        "gains_db": [
            [[round(float(v), 3) for v in db_grid[ia, ie]] for ia in range(len(az_deg))]
            for ie in range(len(el_deg))
        ],
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Import AFMG EASE .gll line array into RART directivity JSON.")
    ap.add_argument("--gll", required=True, type=Path, help="Path to input .gll file")
    ap.add_argument("--gllinfo", default="gllinfo", help="Path to gllinfo binary")
    ap.add_argument("--out", required=True, type=Path, help="Output speaker directory")
    ap.add_argument(
        "--splay",
        default="0,0.5,1,2,3,4",
        help="Comma-separated progressive splay angles (deg) for each A8 box in the J-array",
    )
    args = ap.parse_args()
    splay_angles = [float(x.strip()) for x in args.splay.split(",") if x.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        csvs = {
            "lf": (0, tdir / "lf.csv", 5.0, True),
            "mf": (1, tdir / "mf.csv", 5.0, True),
            "hf": (2, tdir / "hf.csv", 2.0, True),
            "b18": (3, tdir / "b18.csv", 5.0, False),
        }
        grids = {}
        freqs_ref = None
        for key, (src_idx, out_csv, step, qsym) in csvs.items():
            subprocess.run(
                [args.gllinfo, "acoustic", "-s", str(src_idx), "--export-csv", str(out_csv), str(args.gll)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            freqs, _, _, grid = parse_gll_balloon_csv(out_csv, step, qsym)
            if freqs_ref is None:
                freqs_ref = freqs
            grids[key] = grid

        assert freqs_ref is not None
        az_a, el_a, db_a = synthesize_j_line_array(
            freqs_ref, grids["lf"], grids["mf"], grids["hf"], splay_angles
        )
        di_a = compute_di_6band(az_a, el_a, db_a)
        write_rart_directivity_json(
            args.out / "directivity.json",
            f"JBL VTX A8 ({len(splay_angles)}-box J-Array, GLL coherent synthesis)",
            az_a,
            el_a,
            db_a,
        )

        az_s, el_s, db_sub_std = synthesize_b18_sub_stack(freqs_ref, grids["b18"], cardioid=False)
        di_s_std = compute_di_6band(az_s, el_s, db_sub_std)
        write_rart_directivity_json(
            args.out / "sub_standard.json",
            "JBL VTX B18 (2x Stacked Forward, GLL)",
            az_s,
            el_s,
            db_sub_std,
        )

        _, _, db_sub_card = synthesize_b18_sub_stack(freqs_ref, grids["b18"], cardioid=True)
        di_s_card = compute_di_6band(az_s, el_s, db_sub_card)
        write_rart_directivity_json(
            args.out / "sub_cardioid.json",
            "JBL VTX B18 (2x Cardioid Front+Rear, GLL)",
            az_s,
            el_s,
            db_sub_card,
        )

        rig_meta = {
            "schema_version": 1,
            "kind": "jbl_vtx_a8_b18_line_array",
            "label": "JBL VTX A8×6 + B18×2 (线阵+超低)",
            "source_gll": args.gll.name,
            "array_boxes": len(splay_angles),
            "splay_angles_deg": splay_angles,
            "array_directivity": "directivity.json",
            "sub_standard_directivity": "sub_standard.json",
            "sub_cardioid_directivity": "sub_cardioid.json",
            "default_crossover_hz": 80.0,
            "default_sub_trim_db": 2.0,
            "default_hf_air_db": 1.5,
            "measured_array_di_db": [round(x, 2) for x in di_a],
            "measured_sub_std_di_db": [round(x, 2) for x in di_s_std],
            "measured_sub_cardioid_di_db": [round(x, 2) for x in di_s_card],
        }
        (args.out / "rig_spec.json").write_text(
            json.dumps(rig_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Print acoustic diagnostics
        ia0 = int(np.argmin(np.abs(az_a)))
        ie0 = int(np.argmin(np.abs(el_a)))
        ie_p15 = int(np.argmin(np.abs(el_a - 15.0)))
        ie_m15 = int(np.argmin(np.abs(el_a + 15.0)))
        ia180 = int(np.argmin(np.abs(az_s - 180.0)))
        ie0_s = int(np.argmin(np.abs(el_s)))
        print(f"Synthesized {len(splay_angles)}-box JBL VTX A8 J-Array -> {args.out}")
        print(f"  Array 6-band DI (125-4k Hz): {[round(x, 2) for x in di_a]} dB")
        print(f"  Array @ 1k/4k vertical cut: el=+15° ({db_a[ia0, ie_p15, 3]:+.1f}/{db_a[ia0, ie_p15, 5]:+.1f} dB), el=0° (0.0/0.0 dB), el=-15° ({db_a[ia0, ie_m15, 3]:+.1f}/{db_a[ia0, ie_m15, 5]:+.1f} dB)")
        print(f"  B18 Std Sub   DI (125 Hz): {di_s_std[0]:.2f} dB | 180° rear: {db_sub_std[ia180, ie0_s, 0]:+.1f} dB")
        print(f"  B18 Cardioid  DI (125 Hz): {di_s_card[0]:.2f} dB | 180° rear: {db_sub_card[ia180, ie0_s, 0]:+.1f} dB")


if __name__ == "__main__":
    main()
