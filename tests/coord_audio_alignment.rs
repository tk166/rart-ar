//! 声画坐标系严格对齐回归测试：
//! 1. 验证 `rart-ar`（`MultiSourceEngine` + `bevy_to_rart_quat` + `RealtimeCallback`）与
//!    `play_cr4.sh`（`BinauralEngine` + `StaticPose`）在直达+早期反射波形上逐位一致（`corr > 0.9999`）；
//! 2. 验证面向舞台（`180°`）、左转（`ArrowLeft` → `210°`）、右转（`ArrowRight` → `150°`）、背对舞台（`0°`）
//!    时视觉屏幕方位、头系到达方向、耳间电平差（ILD）、耳间时间差（ITD）与前后耳廓高频线索完全自洽；
//! 3. 验证 `rooms/cr4_auditorium/room_pack.json` 全部席位（含左/右侧席）左右坐标与朝向角严格匹配舞台。

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy::math::{Quat as BevyQuat, Vec3 as BevyVec3};
use rart_core::bundle::Bundle;
use rart_core::hrtf::Map;
use rart_core::pose::math::Quat as RartQuat;
use rart_core::runtime::{pose_channel, PoseStamp};
use rart_spatial::{
    AudioEngine, BinauralEngine, MultiSourceEngine, RealtimeCallback, RealtimeConfig,
    RealtimeControls, RealtimeStats, Scene, Source,
};

fn rart_to_bevy_vec3(p: [f64; 3]) -> BevyVec3 {
    BevyVec3::new(-p[1] as f32, p[2] as f32, -p[0] as f32)
}

fn bevy_to_rart_quat(q: BevyQuat) -> RartQuat {
    let qn = q.normalize();
    RartQuat {
        w: qn.w as f64,
        x: -qn.z as f64,
        y: -qn.x as f64,
        z: qn.y as f64,
    }
    .normalize()
}

fn corr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let (mut sa, mut sb, mut sab) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let (x, y) = (a[i] as f64, b[i] as f64);
        sa += x * x;
        sb += y * y;
        sab += x * y;
    }
    sab / ((sa * sb).sqrt().max(1e-30))
}

fn measure_ild_and_itd_us(l: &[f32], r: &[f32], fs: f64) -> (f64, f64) {
    let el: f64 = l.iter().map(|&v| (v as f64).powi(2)).sum();
    let er: f64 = r.iter().map(|&v| (v as f64).powi(2)).sum();
    let ild_db = 10.0 * ((el + 1e-30) / (er + 1e-30)).log10();
    let win = ((0.020 * fs) as usize).min(l.len()).min(r.len());
    let max_lag = ((0.0012 * fs) as isize).max(4);
    let mut best_lag = 0isize;
    let mut best_cc = f64::NEG_INFINITY;
    for lag in -max_lag..=max_lag {
        let mut cc = 0.0f64;
        for i in 0..win {
            let j = i as isize - lag;
            if j >= 0 && (j as usize) < win {
                // lag > 0 表示左耳滞后于右耳（声源在右）
                cc += l[i] as f64 * r[j as usize] as f64;
            }
        }
        if cc > best_cc {
            best_cc = cc;
            best_lag = lag;
        }
    }
    (ild_db, best_lag as f64 / fs * 1e6)
}

fn band_energy_db(x: &[f32], fs: f64, f_lo: f64, f_hi: f64) -> f64 {
    let n = x.len();
    let mut e = 0.0f64;
    let mut cnt = 0usize;
    let k_lo = ((f_lo * n as f64 / fs).ceil() as usize).max(1);
    let k_hi = ((f_hi * n as f64 / fs).floor() as usize).min(n / 2);
    for k in k_lo..=k_hi {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        let w = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
        for (i, &v) in x.iter().enumerate() {
            let ang = w * i as f64;
            re += v as f64 * ang.cos();
            im -= v as f64 * ang.sin();
        }
        e += re * re + im * im;
        cnt += 1;
    }
    10.0 * (e / cnt.max(1) as f64 + 1e-30).log10()
}

#[test]
fn cr4_visual_and_binaural_audio_coordinates_are_strictly_aligned() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let bundle_path = manifest_dir.join("../rart-showcase/web/assets/cr4_v2.sabundle");
    let hrtf_path =
        manifest_dir.join("../rart-showcase/web/assets/sadie2_d1_az30_el15.sahrf");
    let bundle = Bundle::read(&bundle_path).unwrap();
    let hrtf = Map::from_file(&hrtf_path).unwrap();
    // Match audio.rs: MP1 coordinates are at the floor, not the listener’s ears.
    let pack: serde_json::Value = serde_json::from_slice(
        &std::fs::read(manifest_dir.join("rooms/cr4_auditorium/room_pack.json")).unwrap(),
    ).unwrap();
    let mut listener: [f64; 3] = serde_json::from_value(pack["seats"][0]["pos_rart"].clone()).unwrap();
    listener[2] += pack["eye_height_seated_m"].as_f64().unwrap();
    let same_scene = Scene {
        listener,
        sources: vec![Source {
            name: "stage_center".into(),
            pos: [0.0, 0.0, 1.38],
            gain_db: 0.0,
        }],
    };

    for &fs in &[48_000.0f64, 192_000.0f64] {
        let block = 128usize;
        let hrtf_fs = hrtf.resample_to(fs as f32);
        let n_samp = ((0.05 * fs) as usize / block) * block;
        let mut imp = vec![0.0f32; n_samp];
        imp[0] = 1.0;

        let render_ar = |yaw_deg: f64| -> (Vec<f32>, Vec<f32>) {
            let q_ar = bevy_to_rart_quat(BevyQuat::from_rotation_y(yaw_deg.to_radians() as f32));
            let eng = MultiSourceEngine::new(&bundle, &same_scene, &hrtf_fs, fs, block).unwrap();
            let (mut pose_tx, pose_rx) = pose_channel(64);
            let stats = RealtimeStats::new();
            let controls = RealtimeControls::new(1.0, false);
            controls.set_listener_pos(same_scene.listener);
            let mut cb = RealtimeCallback::new_live(
                AudioEngine::Multi(eng),
                pose_rx,
                vec![imp.clone()],
                RealtimeConfig {
                    pose_buffer_us: 3000,
                    max_turn_dps: 800.0,
                    initial_pose: q_ar,
                    gain: 1.0,
                    looping: false,
                    tail_drain_s: 0.5,
                },
                Arc::clone(&stats),
                Arc::clone(&controls),
                None,
            );
            pose_tx.try_push(PoseStamp { t_us: 0, q: q_ar });
            let mut out = vec![0.0f32; n_samp * 2];
            cb.fill_interleaved(&mut out, 2);
            let mut l = Vec::with_capacity(n_samp);
            let mut r = Vec::with_capacity(n_samp);
            for ch in out.chunks_exact(2) {
                l.push(ch[0]);
                r.push(ch[1]);
            }
            (l, r)
        };

        // 1. 与 play_cr4.sh (BinauralEngine) 0..6ms 纯直达窗逐位一致（6.5ms 后 BinauralEngine
        //    无预延迟 FDN 开始泄漏，而 MultiSourceEngine 已启用 τ_mfp=17.3ms 物理预延迟）
        let q_ref = RartQuat::from_ypr_deg(180.5, 0.0, 0.0);
        let mut play_eng =
            BinauralEngine::new(&bundle, &same_scene, &hrtf_fs, 0, fs, block).unwrap();
        let (mut play_l, mut play_r) = (Vec::with_capacity(n_samp), Vec::with_capacity(n_samp));
        let (mut bl, mut br) = (vec![0.0f32; block], vec![0.0f32; block]);
        for ch in imp.chunks(block) {
            play_eng.render_block_into(ch, q_ref, &mut bl, &mut br);
            play_l.extend_from_slice(&bl);
            play_r.extend_from_slice(&br);
        }
        let (ar_l_ref, ar_r_ref) = render_ar(180.5);
        let w6 = ((0.006 * fs) as usize).min(n_samp);
        let cl = corr(&play_l[..w6], &ar_l_ref[..w6]);
        let cr = corr(&play_r[..w6], &ar_r_ref[..w6]);
        assert!(
            cl > 0.9999 && cr > 0.9999,
            "FS={fs}: rart-ar 与 play_cr4.sh 直达声窗应逐位一致: cl={cl:.6}, cr={cr:.6}"
        );

        // 2. 面向舞台（180°）前后耳廓 4–10 kHz 应比背对舞台（0°）更亮（正面耳廓收集效应）
        let (ar_l180, _) = render_ar(180.0);
        let (ar_l0, _) = render_ar(0.0);
        let w10 = ((0.010 * fs) as usize).min(n_samp);
        let hf_front = band_energy_db(&ar_l180[..w10], fs, 4000.0, 10000.0);
        let hf_back = band_energy_db(&ar_l0[..w10], fs, 4000.0, 10000.0);
        assert!(
            hf_front > hf_back + 0.8,
            "FS={fs}: 正对舞台(180°)高频应高于背对舞台(0°): front={hf_front:.2} dB vs back={hf_back:.2} dB"
        );

        // 3. 左转 (ArrowLeft → 210°) 声像必落向右耳 (ILD < -4 dB, ITD > +150 µs)；
        //    右转 (ArrowRight → 150°) 声像必落向左耳 (ILD > +4 dB, ITD < -150 µs)
        let (l_left_turn, r_left_turn) = render_ar(210.0);
        let (ild_lt, itd_lt) = measure_ild_and_itd_us(&l_left_turn, &r_left_turn, fs);
        assert!(
            ild_lt < -4.0 && itd_lt > 150.0,
            "FS={fs}: 头左转至 210° 时声源在右耳，应满足 ILD<-4dB & ITD>+150µs，实得 ILD={ild_lt:.2} ITD={itd_lt:.0}µs"
        );

        let (l_right_turn, r_right_turn) = render_ar(150.0);
        let (ild_rt, itd_rt) = measure_ild_and_itd_us(&l_right_turn, &r_right_turn, fs);
        assert!(
            ild_rt > 4.0 && itd_rt < -150.0,
            "FS={fs}: 头右转至 150° 时声源在左耳，应满足 ILD>+4dB & ITD<-150µs，实得 ILD={ild_rt:.2} ITD={itd_rt:.0}µs"
        );
    }
}

#[test]
fn cr4_room_pack_seats_match_stage_left_and_right_semantics() {
    let pack_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pack_path).unwrap()).unwrap();
    let srcs = v["default_sources"].as_array().unwrap();
    assert_eq!(srcs.len(), 2, "CR4 默认应配置舞台左/右立体声双音箱");
    let mut src_rart = [0.0f64; 3];
    for s in srcs {
        let p = s["pos_rart"].as_array().unwrap();
        for k in 0..3 {
            src_rart[k] += p[k].as_f64().unwrap() / srcs.len() as f64;
        }
    }
    // 校验左/右音箱对称摆位与向内 Toe-in 朝向
    let left_pos = srcs[0]["pos_rart"].as_array().unwrap();
    let right_pos = srcs[1]["pos_rart"].as_array().unwrap();
    let left_aim = srcs[0]["aim_rart"].as_array().unwrap();
    let right_aim = srcs[1]["aim_rart"].as_array().unwrap();
    assert!(left_pos[1].as_f64().unwrap() < -1.5, "左音箱应在观众左侧 (RART -Y)");
    assert!(right_pos[1].as_f64().unwrap() > 1.5, "右音箱应在观众右侧 (RART +Y)");
    assert!(left_aim[1].as_f64().unwrap() > 0.1, "左音箱应向右内拗 Toe-in (+Y)");
    assert!(right_aim[1].as_f64().unwrap() < -0.1, "右音箱应向左内拗 Toe-in (-Y)");
    let mp1_bevy = rart_to_bevy_vec3([8.5, 0.0, 0.0]);
    let cam_q180 = BevyQuat::from_rotation_y(std::f32::consts::PI);
    let cam_right = cam_q180 * BevyVec3::X; // 面向舞台时的相机右侧方向

    for seat in v["seats"].as_array().unwrap() {
        let id = seat["id"].as_str().unwrap();
        let pos = seat["pos_rart"].as_array().unwrap();
        let p_rart = [
            pos[0].as_f64().unwrap(),
            pos[1].as_f64().unwrap(),
            pos[2].as_f64().unwrap(),
        ];
        let yaw_deg = seat["facing_yaw_deg"].as_f64().unwrap();
        let want_yaw = (src_rart[1] - p_rart[1])
            .atan2(src_rart[0] - p_rart[0])
            .to_degrees();
        let mut diff = (yaw_deg - want_yaw) % 360.0;
        if diff > 180.0 {
            diff -= 360.0;
        }
        if diff < -180.0 {
            diff += 360.0;
        }
        assert!(
            diff.abs() < 1.5,
            "席位 {id} 的 facing_yaw_deg={yaw_deg:.1}° 未对准主声源（期望 {want_yaw:.1}°）"
        );

        let p_bevy = rart_to_bevy_vec3(p_rart);
        let side = (p_bevy - mp1_bevy).dot(cam_right);
        if id == "seat_left" {
            assert!(side < -2.0, "seat_left 应位于面向舞台时的左侧，实得 side={side:.2}");
        } else if id == "seat_right" {
            assert!(side > 2.0, "seat_right 应位于面向舞台时的右侧，实得 side={side:.2}");
        }
    }
}

/// 验证真实 Klippel NFS 实测音箱（JBL L100 Classic MKII / JBL 4367）可被 `Directivity::from_path`
/// 正确解析，并在 CR4 大礼堂前排中座（Row 2, 5.2 m）显著提升轴上直达混响比 DRR。
#[test]
fn real_jbl_speakers_load_and_raise_cr4_row2_drr() {
    use rart_core::render::directivity::Directivity;

    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let l100_path = manifest.join("assets/speakers/jbl_l100_classic_mkii");
    let j4367_path = manifest.join("assets/speakers/jbl_4367");
    let l100 = Directivity::from_path(&l100_path).expect("load JBL L100 Classic MKII");
    let j4367 = Directivity::from_path(&j4367_path).expect("load JBL 4367");
    let omni = Directivity::omni();

    let di_l100 = l100.directivity_index_db();
    let di_4367 = j4367.directivity_index_db();
    println!("JBL L100 Classic MKII DI (125-4k): {di_l100:?}");
    println!("JBL 4367              DI (125-4k): {di_4367:?}");
    assert!(di_l100[5] > 5.0 && di_l100[2] > 4.0, "L100 DI 异常: {di_l100:?}");
    assert!(di_4367[3] > 6.5 && di_4367[5] > 7.5, "4367 DI 异常: {di_4367:?}");

    let bundle_path = manifest.join("../rart-showcase/web/assets/cr4_v2.sabundle");
    let hrtf_path = manifest.join("../rart-showcase/web/assets/sadie2_d1_az30_el15.sahrf");

    let bundle = Bundle::read(&bundle_path).expect("read cr4_v2");
    let hrtf = Map::parse(&std::fs::read(&hrtf_path).expect("read hrtf")).expect("parse hrtf");
    let scene = Scene {
        listener: [5.2, 0.0, 0.677], // Row 2 坐姿眼高 (-0.473 + 1.15)
        sources: vec![Source {
            name: "stage_center".into(),
            pos: [0.0, 0.0, 1.38],
            gain_db: 0.0,
        }],
    };
    let aim = [1.0, 0.0, 0.0];
    let q_face = RartQuat::from_ypr_deg(180.0, 0.0, 0.0);
    let (fs, block) = (48_000.0, 128);

    let eval_drr = |dir: &Directivity| -> f64 {
        let mut eng = MultiSourceEngine::new_with_sources(
            &bundle,
            &scene,
            &hrtf,
            fs,
            block,
            &[(dir, aim)],
        )
        .expect("engine");
        let n_blocks = 750; // 2.0 s 覆盖 CR4 完整混响尾
        let mut imp = vec![0.0f32; block * n_blocks];
        imp[0] = 1.0;
        let (mut l_all, mut r_all) = (Vec::with_capacity(imp.len()), Vec::with_capacity(imp.len()));
        let (mut ol, mut or) = (vec![0.0f32; block], vec![0.0f32; block]);
        for ch in imp.chunks(block) {
            eng.render_block_into(&[ch], q_face, &mut ol, &mut or);
            l_all.extend_from_slice(&ol);
            r_all.extend_from_slice(&or);
        }
        let energy = |a: usize, z: usize| -> f64 {
            (a..z)
                .map(|i| (l_all[i] as f64).powi(2) + (r_all[i] as f64).powi(2))
                .sum()
        };
        let e_direct = energy(0, 240); // 0..5 ms (含直达脉冲 + HRIR)
        let e_reverb = energy(240, l_all.len()); // 5..2000 ms (早反 + 完整 FDN 晚期)
        10.0 * (e_direct / e_reverb.max(1e-30)).log10()
    };

    let drr_omni = eval_drr(&omni);
    let drr_l100 = eval_drr(&l100);
    let drr_4367 = eval_drr(&j4367);
    println!(
        "CR4 Row 2 (5.2 m, 2.0 s full-tail) 实测双耳 DRR: Omni={drr_omni:+.2} dB | JBL L100 Classic MKII={drr_l100:+.2} dB (Δ={:+.2} dB) | JBL 4367={drr_4367:+.2} dB (Δ={:+.2} dB)",
        drr_l100 - drr_omni,
        drr_4367 - drr_omni
    );
    assert!(
        drr_l100 - drr_omni > 2.2,
        "JBL L100 Classic MKII 在 CR4 Row 2 应比 Omni 显著提升 DRR (>2.2 dB)，实测 {:+.2} dB",
        drr_l100 - drr_omni
    );
    assert!(
        drr_4367 - drr_l100 > 2.0,
        "号角高指向性 JBL 4367 应比 JBL L100 进一步提升 DRR (>2.0 dB)，实测 {:+.2} dB",
        drr_4367 - drr_l100
    );

    // 立体声双箱左右分离回归：在 CR4 MP1 (8.5, 0, 1.01) 正对舞台，分别单独激励左箱 (y=-2.1, +15° Toe-in)
    // 与右箱 (y=+2.1, -15° Toe-in)，验证直达声左耳明显强于右耳 / 右耳明显强于左耳（符号严格对应左右视野）。
    let toe = 15.0f64.to_radians();
    let stereo_scene = Scene {
        listener: [8.5, 0.0, 1.011],
        sources: vec![
            Source {
                name: "stage_left".into(),
                pos: [0.0, -2.1, 0.76],
                gain_db: 0.0,
            },
            Source {
                name: "stage_right".into(),
                pos: [0.0, 2.1, 0.76],
                gain_db: 0.0,
            },
        ],
    };
    let aim_l = [toe.cos(), toe.sin(), 0.0];
    let aim_r = [toe.cos(), -toe.sin(), 0.0];
    let eval_stereo_ild = |excite_left: bool| -> f64 {
        let mut eng = MultiSourceEngine::new_with_sources(
            &bundle,
            &stereo_scene,
            &hrtf,
            fs,
            block,
            &[(&l100, aim_l), (&l100, aim_r)],
        )
        .expect("stereo engine");
        let n_samp = block * 8;
        let mut imp = vec![0.0f32; n_samp];
        imp[0] = 1.0;
        let zero = vec![0.0f32; n_samp];
        let (in_l, in_r): (&[f32], &[f32]) = if excite_left {
            (&imp, &zero)
        } else {
            (&zero, &imp)
        };
        let (mut l_all, mut r_all) = (Vec::with_capacity(n_samp), Vec::with_capacity(n_samp));
        let (mut ol, mut or) = (vec![0.0f32; block], vec![0.0f32; block]);
        for (cl, cr) in in_l.chunks(block).zip(in_r.chunks(block)) {
            eng.render_block_into(&[cl, cr], q_face, &mut ol, &mut or);
            l_all.extend_from_slice(&ol);
            r_all.extend_from_slice(&or);
        }
        let w = 240usize.min(n_samp);
        let el: f64 = l_all[..w].iter().map(|&v| (v as f64).powi(2)).sum();
        let er: f64 = r_all[..w].iter().map(|&v| (v as f64).powi(2)).sum();
        10.0 * (el.max(1e-30) / er.max(1e-30)).log10()
    };
    let ild_left_spk = eval_stereo_ild(true);
    let ild_right_spk = eval_stereo_ild(false);
    println!(
        "CR4 MP1 立体声双箱 JBL L100 左右分离 ILD (L/R dB): 左箱={ild_left_spk:+.2} dB, 右箱={ild_right_spk:+.2} dB"
    );
    assert!(
        ild_left_spk > 1.5,
        "左音箱直达声应左耳显著更强，实测 ILD={ild_left_spk:+.2} dB"
    );
    assert!(
        ild_right_spk < -1.5,
        "右音箱直达声应右耳显著更强，实测 ILD={ild_right_spk:+.2} dB"
    );
}

/// 实时 CPU 预算剖析探针：实测 CR4 大礼堂在 192 kHz（`VfdPEQ 2ch` 实机采样率）下
/// 4 路 VTX A8+B18 线阵+超低的块长 `block=128` vs `block=512` 稳态渲染、交叉淡化与热重建耗时。
#[test]
fn profile_cr4_192k_line_array_cpu_budget() {
    use rart_core::render::directivity::Directivity;
    use rart_spatial::{CrossoverFilter, PeqBand, PeqKind, RoomAcousticsCache, SourceDspSpec};
    use std::time::Instant;

    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let bundle_path = manifest.join("../rart-showcase/web/assets/cr4_v2.sabundle");
    let hrtf_path = manifest.join("../rart-showcase/web/assets/sadie2_d1_az30_el15.sahrf");
    let arr_path = manifest.join("assets/speakers/jbl_vtx_a8_b18_array/directivity.json");
    let sub_path = manifest.join("assets/speakers/jbl_vtx_a8_b18_array/sub_cardioid.json");

    let bundle = Bundle::read(&bundle_path).unwrap();
    let hrtf = Map::parse(&std::fs::read(&hrtf_path).unwrap()).unwrap();
    let arr_dir = Directivity::from_path(&arr_path).unwrap();
    let sub_dir = Directivity::from_path(&sub_path).unwrap();
    let cache = RoomAcousticsCache::new(&bundle).unwrap();
    let hrtf_192 = hrtf.resample_to(192_000.0);

    let scene = Scene {
        listener: [8.5, 0.0, 1.011],
        sources: vec![
            Source { name: "arr_l".into(), pos: [0.0, -4.9, 3.25], gain_db: 0.0 },
            Source { name: "arr_r".into(), pos: [0.0, 4.9, 3.25], gain_db: 0.0 },
            Source { name: "sub_l".into(), pos: [0.0, -4.9, 0.56], gain_db: 0.0 },
            Source { name: "sub_r".into(), pos: [0.0, 4.9, 0.56], gain_db: 0.0 },
        ],
    };
    let dirs = [
        (&arr_dir, [0.85, 0.49, -0.19]),
        (&arr_dir, [0.85, -0.49, -0.19]),
        (&sub_dir, [0.87, 0.50, 0.0]),
        (&sub_dir, [0.87, -0.50, 0.0]),
    ];
    let top_dsp = SourceDspSpec {
        crossover: CrossoverFilter::Lr4HighPass(80.0),
        peq: vec![PeqBand { kind: PeqKind::HighShelf, freq_hz: 4000.0, q: 0.707, gain_db: 1.5 }],
        gain_db: 0.0,
        delay_ms: 0.0,
        invert_polarity: false,
    };
    let sub_dsp = SourceDspSpec {
        crossover: CrossoverFilter::Lr4LowPass(80.0),
        peq: Vec::new(),
        gain_db: 2.0,
        delay_ms: 0.7,
        invert_polarity: false,
    };
    let dsp = [top_dsp.clone(), top_dsp, sub_dsp.clone(), sub_dsp];

    for (fs, block) in [(48_000.0f64, 128usize), (192_000.0f64, 128usize), (192_000.0f64, 512usize)] {
        let map_use = if (fs - 192_000.0).abs() < 1.0 { &hrtf_192 } else { &hrtf };
        let t_build = Instant::now();
        let mut eng = MultiSourceEngine::new_with_cache_and_dsp(
            &bundle, &cache, &scene, map_use, fs, block, &dirs, &dsp,
        )
        .unwrap();
        let build_ms = t_build.elapsed().as_secs_f64() * 1e3;
        let early_counts: Vec<usize> = eng.diag.iter().map(|d| d.n_early).collect();

        let q = RartQuat::from_ypr_deg(180.0, 0.0, 0.0);
        let inp = vec![0.1f32; block];
        let inputs = [&inp[..], &inp[..], &inp[..], &inp[..]];
        let (mut ol, mut or) = (vec![0.0f32; block], vec![0.0f32; block]);
        // Warmup
        for _ in 0..4 {
            eng.render_block_into(&inputs, q, &mut ol, &mut or);
        }

        let n_iters = 40;
        let t_run = Instant::now();
        for i in 0..n_iters {
            // Simulate continuous head rotation + listener movement
            let qi = RartQuat::from_ypr_deg(180.0 + (i as f64) * 0.6, 0.0, 0.0);
            eng.update_listener_live([8.5 - (i as f64) * 0.01, 0.0, 1.011]);
            eng.render_block_into(&inputs, qi, &mut ol, &mut or);
        }
        let avg_us = t_run.elapsed().as_secs_f64() * 1e6 / n_iters as f64;
        let budget_us = block as f64 / fs * 1e6;
        let cpu_pct = avg_us / budget_us * 100.0;
        println!(
            "[PROFILE] fs={fs:6.0} block={block:3} (budget={budget_us:6.0} µs) | n_early={early_counts:?} | rebuild={build_ms:6.2} ms | steady+move={avg_us:6.1} µs ({cpu_pct:5.1}% RT CPU)"
        );
    }

    // 实测新方案：48 kHz 内部 4 路 VTX A8+B18 线阵引擎 + 零分配 16 抽头末端升采样 → 192 kHz 512-frame 回调
    // 包含：① 稳态移动；② 漫游热切换（ContinuousSameLayout）；③ 2 路↔4 路跨声源切音箱（SharedFdnLayoutChange）
    let q_init = RartQuat::from_ypr_deg(180.0, 0.0, 0.0);
    let eng_48 = MultiSourceEngine::new_with_cache_dsp_and_pose(
        &bundle, &cache, &scene, &hrtf, 48_000.0, 128, &dirs, &dsp, q_init,
    )
    .unwrap();
    let (mut pose_tx, pose_rx) = pose_channel(128);
    let (swap_tx, swap_rx) = rart_spatial::engine_swap_channel();
    let stats = RealtimeStats::new();
    let controls = RealtimeControls::new(1.0, true);
    let trk = vec![0.1f32; 48_000];
    let mut cb = RealtimeCallback::new_live_with_output_fs(
        AudioEngine::Multi(eng_48),
        pose_rx,
        vec![trk.clone(), trk.clone(), trk.clone(), trk.clone()],
        RealtimeConfig {
            initial_pose: q_init,
            gain: 1.0,
            looping: true,
            tail_drain_s: 0.5,
            ..RealtimeConfig::default()
        },
        Arc::clone(&stats),
        Arc::clone(&controls),
        Some(swap_rx),
        192_000.0,
    );
    let mut out_192 = vec![0.0f32; 512 * 2]; // 512 frames @ 192 kHz = 2667 µs budget
    for _ in 0..4 {
        cb.fill_interleaved(&mut out_192, 2);
    }
    stats.reset_perf_peaks();
    let n_cb = 30;
    for i in 0..n_cb {
        let qi = RartQuat::from_ypr_deg(180.0 + (i as f64) * 0.4, 0.0, 0.0);
        let _ = pose_tx.try_push(PoseStamp {
            t_us: (i as u64 + 1) * 2667,
            q: qi,
        });
        controls.set_listener_pos([8.5 - (i as f64) * 0.01, 0.0, 1.011]);
        // 第 5 帧触发一次 4 路漫游热切换（已按实时头姿预对齐 HRIR）
        if i == 5 {
            let mut sc2 = scene.clone();
            sc2.listener = [8.2, 0.0, 1.011];
            let eng_walk = MultiSourceEngine::new_with_cache_dsp_and_pose(
                &bundle, &cache, &sc2, &hrtf, 48_000.0, 128, &dirs, &dsp, qi,
            )
            .unwrap();
            swap_tx.publish(Box::new(rart_spatial::HotSwapPayload {
                engine: AudioEngine::Multi(eng_walk),
                tracks: None,
                crossfade_s: 0.080,
            }));
        }
        // 第 20 帧回收旧引擎，并触发一次 4 路线阵 → 2 路 L100 跨声源切换（共享 FDN 不双跑）
        if i == 20 {
            swap_tx.reclaim_garbage();
            let sc_2ch = Scene {
                listener: [8.2, 0.0, 1.011],
                sources: scene.sources[..2].to_vec(),
            };
            let eng_2ch = MultiSourceEngine::new_with_cache_dsp_and_pose(
                &bundle,
                &cache,
                &sc_2ch,
                &hrtf,
                48_000.0,
                128,
                &dirs[..2],
                &[],
                qi,
            )
            .unwrap();
            swap_tx.publish(Box::new(rart_spatial::HotSwapPayload {
                engine: AudioEngine::Multi(eng_2ch),
                tracks: Some(vec![trk.clone(), trk.clone()]),
                crossfade_s: 0.080,
            }));
        }
        cb.fill_interleaved(&mut out_192, 2);
    }
    swap_tx.reclaim_garbage();
    let avg_us = stats.avg_callback_us();
    let max_us = stats.max_callback_us.load(std::sync::atomic::Ordering::Relaxed);
    let cpu_pct = stats.avg_cpu_load_pct();
    let xruns = stats.xruns.load(std::sync::atomic::Ordering::Relaxed);
    println!(
        "[PROFILE NEW + SWAPS] DSP=48kHz -> DAC=192kHz (512 frames, budget=2667 µs) | avg={avg_us} µs, max={max_us} µs ({cpu_pct:.1}% RT CPU) | xruns={xruns}"
    );
    assert!(
        cpu_pct < 45.0,
        "48k->192k 架构下 4 路 VTX 线阵含热切换平均 RT CPU 应 <45%，实测 {cpu_pct:.1}%"
    );
    assert_eq!(xruns, 0, "含漫游与切音箱热切换不应产生任何 Xrun，实测 {xruns}");

    // ── 对比验证 WASM 性能优化档位（1(2) 超低快路径 + 1(3) FOA 早反合流）──
    let mut eng_native = MultiSourceEngine::new_with_cache_dsp_pose_and_profile(
        &bundle,
        &cache,
        &scene,
        &hrtf,
        48_000.0,
        128,
        &dirs,
        &dsp,
        q_init,
        rart_spatial::RenderProfile::native_full(),
    )
    .unwrap();
    let mut eng_wasm = MultiSourceEngine::new_with_cache_dsp_pose_and_profile(
        &bundle,
        &cache,
        &scene,
        &hrtf,
        48_000.0,
        128,
        &dirs,
        &dsp,
        q_init,
        rart_spatial::RenderProfile::wasm_optimized(),
    )
    .unwrap();

    // 确定性宽带噪声 + 80 Hz 低频混合测试信号
    let mut st = 0xCAFE_BABEu64;
    let mut dry = vec![0.0f32; 128];
    for (k, v) in dry.iter_mut().enumerate() {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        let noise = ((st.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32;
        let sub = (2.0 * std::f32::consts::PI * 75.0 * k as f32 / 48_000.0).sin();
        *v = 0.25 * noise + 0.35 * sub;
    }
    let inputs: [&[f32]; 4] = [&dry, &dry, &dry, &dry];
    let (mut nl, mut nr) = (vec![0.0f32; 128], vec![0.0f32; 128]);
    let (mut wl, mut wr) = (vec![0.0f32; 128], vec![0.0f32; 128]);

    // 预热
    for _ in 0..8 {
        eng_native.render_block_into(&inputs, q_init, &mut nl, &mut nr);
        eng_wasm.render_block_into(&inputs, q_init, &mut wl, &mut wr);
    }

    let n_bench = 80usize;
    let t_n = std::time::Instant::now();
    let mut e_nat = 0.0f64;
    for i in 0..n_bench {
        let qi = RartQuat::from_ypr_deg(180.0 + (i as f64) * 1.5, 0.0, 0.0);
        eng_native.render_block_into(&inputs, qi, &mut nl, &mut nr);
        e_nat += nl.iter().zip(&nr).map(|(&a, &b)| (a * a + b * b) as f64).sum::<f64>();
    }
    let us_nat = t_n.elapsed().as_micros() as f64 / n_bench as f64;

    let t_w = std::time::Instant::now();
    let mut e_wasm = 0.0f64;
    for i in 0..n_bench {
        let qi = RartQuat::from_ypr_deg(180.0 + (i as f64) * 1.5, 0.0, 0.0);
        eng_wasm.render_block_into(&inputs, qi, &mut wl, &mut wr);
        e_wasm += wl.iter().zip(&wr).map(|(&a, &b)| (a * a + b * b) as f64).sum::<f64>();
    }
    let us_wasm = t_w.elapsed().as_micros() as f64 / n_bench as f64;
    let diff_db = (10.0 * (e_wasm / e_nat.max(1e-30)).log10()).abs();
    println!(
        "[WASM OPT 1(2)+1(3) BENCH] CR4 4-src Line Array @ 48kHz/128: NativeFull={us_nat:.1} µs/blk vs WasmOpt(1(2)+1(3))={us_wasm:.1} µs/blk ({:.2}× faster) | ΔE={diff_db:.2} dB",
        us_nat / us_wasm.max(0.1)
    );
    assert!(
        us_wasm < us_nat * 0.75,
        "WASM 1(2)+1(3) 优化档位耗时应显著低于全逐路基线: wasm={us_wasm:.1} µs vs native={us_nat:.1} µs"
    );
    assert!(
        diff_db < 3.0,
        "WASM 1(2)+1(3) 优化档位与原生全精度总能量偏差应 <3 dB，实测 {diff_db:.2} dB"
    );
}
