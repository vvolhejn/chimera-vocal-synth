//! Experiment: the linear, frame-wise source–filter variant a differentiable port would use, rendered
//! from the same articulation as the real voice.
//!
//! The real voice runs alongside only to supply what a port would compute from the controls: the
//! geometry (its linearised airway at each frame), the glottis's parameters, lung pressure and the
//! turbulence sources' placement. The sound itself is made without the time-domain airway:
//!
//! - glottal flow: the glottal area pulse through two orifices in series (glottis, then the tightest
//!   supraglottal section, the nose in parallel with the mouth), quasi-steady Bernoulli. No tract
//!   inertance (no skewing or ripple), no pressure build-up behind closures.
//! - turbulence: each source's Re² gain from that flow, band-filtered white noise, injected as a
//!   series pressure source in its branch (as a flow pair ±e/Z at the branch's nodes).
//! - filter: per frame, H(f) of the linearised airway from `transfer_function`'s tree elimination
//!   (complex here), times jω for radiated pressure. Hann windows of 2·hop at hop spacing are
//!   convolved with their frame's response and overlap-added.
//!
//! `chimera irola <outdir> <hop_ms> ["Text." ...]`

use crate::chunked::{DEFAULT_TEXTS, prepared};
use crate::{Ctx, FS};
use chimera::airway::network::LinearElements;
use chimera::analysis::fft::{Fft, next_pow2};
use chimera::math::{Rng, js_round};
use chimera::physics::{C_SOUND, NU, RE_CRIT, RHO};
use chimera::sources::glottis::ParametricGlottis;
use std::f64::consts::PI;

/// The glottis port's kinetic losses (entrance + exit), as `human_airway` builds it.
const K_GLOTTIS: f64 = 0.37 + 1.0;
/// Free-field length of the impulse responses kept (samples at 48 kHz, 85 ms).
const IR_LEN: usize = 4096;

/// U_rad(f) (complex) for unit volume velocity injected at `inject`: `transfer_function` without the
/// magnitude step.
fn transfer(el: &LinearElements, inject: usize, freqs: &[f64], cut: &[usize]) -> Vec<(f64, f64)> {
    let n = el.n_nodes;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for j in 0..el.n_branches {
        if !el.open[j] || cut.contains(&j) {
            continue;
        }
        adj[el.a[j]].push(j);
        adj[el.b[j]].push(j);
    }
    let mut order = vec![inject];
    let mut parent = vec![-2isize; n];
    let mut pbr = vec![usize::MAX; n];
    parent[inject] = -1;
    let mut q = 0;
    while q < order.len() {
        let m = order[q];
        for &j in &adj[m] {
            let k = if el.a[j] == m { el.b[j] } else { el.a[j] };
            if parent[k] != -2 {
                continue;
            }
            parent[k] = m as isize;
            pbr[k] = j;
            order.push(k);
        }
        q += 1;
    }
    let mut rad_of = vec![None; n];
    for (r, &node) in el.rad_nodes.iter().enumerate() {
        rad_of[node] = Some(r);
    }
    let (mut yr, mut yi, mut er, mut ei) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let (mut pr, mut pi) = (vec![0.0; n], vec![0.0; n]);
    let (mut ryr, mut ryi, mut wyr, mut wyi) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut out = Vec::with_capacity(freqs.len());
    for &fq in freqs {
        let w = 2.0 * PI * fq.max(1e-3);
        for &k in &order {
            let mut gr = 0.0;
            let mut gi = w * el.c[k];
            wyr[k] = 0.0;
            wyi[k] = 0.0;
            if el.wall_area[k] > 0.0 {
                let zr = el.wall_r[k];
                let zi = w * el.wall_m[k] - el.wall_k[k] / w;
                let d = zr * zr + zi * zi;
                wyr[k] = el.wall_area[k] * zr / d;
                wyi[k] = -el.wall_area[k] * zi / d;
                gr += wyr[k];
                gi += wyi[k];
            }
            ryr[k] = 0.0;
            ryi[k] = 0.0;
            if let Some(r) = rad_of[k] {
                let a = el.rad_area[r];
                let lr = 8.0 * RHO / (3.0 * PI * (PI * a).sqrt());
                let rr = 128.0 * RHO * C_SOUND / (9.0 * PI * PI * a);
                ryr[k] = 1.0 / rr;
                ryi[k] = -1.0 / (w * lr);
                gr += ryr[k];
                gi += ryi[k];
            }
            if el.fixed[k] {
                gr += 1e30;
            }
            yr[k] = gr;
            yi[k] = gi;
        }
        for q in (1..order.len()).rev() {
            let k = order[q];
            let j = pbr[k];
            let (zr, zi) = (el.r[j], w * el.l[j]);
            let dr = 1.0 + zr * yr[k] - zi * yi[k];
            let di = zr * yi[k] + zi * yr[k];
            let dd = dr * dr + di * di;
            er[k] = (yr[k] * dr + yi[k] * di) / dd;
            ei[k] = (yi[k] * dr - yr[k] * di) / dd;
            let m = parent[k] as usize;
            yr[m] += er[k];
            yi[m] += ei[k];
        }
        let dd = yr[inject] * yr[inject] + yi[inject] * yi[inject];
        pr[inject] = yr[inject] / dd;
        pi[inject] = -yi[inject] / dd;
        let (mut ur, mut ui) = (0.0, 0.0);
        for (q, &k) in order.iter().enumerate() {
            if q > 0 {
                let m = parent[k] as usize;
                let j = pbr[k];
                let ir = pr[m] * er[k] - pi[m] * ei[k];
                let ii = pr[m] * ei[k] + pi[m] * er[k];
                let (zr, zi) = (el.r[j], w * el.l[j]);
                pr[k] = pr[m] - (zr * ir - zi * ii);
                pi[k] = pi[m] - (zr * ii + zi * ir);
            }
            if rad_of[k].is_some() {
                ur += pr[k] * ryr[k] - pi[k] * ryi[k];
                ui += pr[k] * ryi[k] + pi[k] * ryr[k];
            }
            if el.wall_rad[k] > 0.0 && el.wall_area[k] > 0.0 {
                ur += el.wall_rad[k] * (pr[k] * wyr[k] - pi[k] * wyi[k]);
                ui += el.wall_rad[k] * (pr[k] * wyi[k] + pi[k] * wyr[k]);
            }
        }
        out.push((ur, ui));
    }
    out
}

/// Per output sample, what the sources need: glottal flow and each turbulence source's amplitude.
struct Excitation {
    flow: Vec<f64>,
    a_g: Vec<f64>,
    a_c: Vec<f64>,
    /// flow out through the tightest section
    u_c: Vec<f64>,
    /// what the cavity gives up (stored pressure, squeezed walls): U_c − U_g
    disch: Vec<f64>,
    /// (src branch, inject branch, amplitude) per sample
    noise: Vec<Vec<(usize, usize, f64)>>,
}

struct Frame {
    el: LinearElements,
    /// (src, inject branch, lowpass, highpass)
    sources: Vec<(usize, usize, f64, f64)>,
    /// the branch at the tightest supraglottal section
    c_branch: usize,
}

fn render_ir(v0: &chimera::voice::human_voice::HumanVoice, total: usize, hop: usize) -> (Vec<f32>, Vec<f32>) {
    let mut v = v0.clone();
    let no_noise = std::env::var("IROLA_NONOISE").is_ok();
    if no_noise {
        v.airway.net.noise_scale = 0.0;
    }
    let mut glot = ParametricGlottis::new(FS);
    let noise_scale = (FS / 96000.0).sqrt();
    let sat = 12000.0 * 12000.0 - RE_CRIT * RE_CRIT;
    let n_frames = total / hop + 2;
    let mut frames: Vec<Option<Frame>> = (0..n_frames).map(|_| None).collect();
    let mut ex = Excitation { flow: vec![0.0; total], a_g: vec![0.0; total], a_c: vec![0.0; total], u_c: vec![0.0; total], disch: vec![0.0; total], noise: vec![Vec::new(); total] };
    let mut reference = vec![0f32; total];
    // the cavity between the glottis and the tightest section: its pressure and compliance
    let mut p_o = 0.0f64;
    let mut c_cav = 1e-6f64;
    let dt = 1.0 / FS;
    // the nodes behind the constriction, and their air volume last sample (for the moving walls' −dV/dt)
    let mut behind: Vec<usize> = Vec::new();
    let mut vol_prev = f64::NAN;
    // the network low-passes its moving-wall source (2 poles): areas ramp per control block, so
    // the raw dV/dt steps every block
    let vlp = 1.0 - (-2.0 * PI * v0.airway.net.volume_source_hz / FS).exp();
    let (mut dv1, mut dv2) = (0.0f64, 0.0f64);
    let mut dbg: Vec<f32> = Vec::with_capacity(total * 4);
    for t in 0..total {
        v.render(&mut reference[t..t + 1]);
        let aw = &v.airway;
        if t % hop == 0 {
            let specs = aw.noise_specs().iter().map(|s| (s.src, s.fwd, s.lowpass_hz, s.highpass_hz)).collect();
            let (mut mi, mut ma) = (0usize, f64::INFINITY);
            for (i, &x) in aw.ph_min.iter().chain(aw.or_min.iter()).enumerate() {
                if x > 0.0 && x < ma {
                    ma = x;
                    mi = i;
                }
            }
            let c_branch = if mi < aw.n_ph { aw.branch_of(aw.pharynx, mi as isize) } else { aw.branch_of(aw.oral, (mi - aw.n_ph) as isize) };
            let el = aw.net.linear_elements();
            // air (V/ρc²) plus the walls' static compliance (S/k) of every node behind the constriction
            behind = if mi < aw.n_ph {
                (0..=mi).map(|i| aw.pharynx.node(i)).collect()
            } else {
                (0..aw.n_ph).map(|i| aw.pharynx.node(i)).chain((0..=mi - aw.n_ph).map(|i| aw.oral.node(i))).collect()
            };
            c_cav = behind.iter().map(|&n| el.c[n] + if el.wall_k[n] > 0.0 { el.wall_area[n] / el.wall_k[n] } else { 0.0 }).sum::<f64>().max(1e-9);
            frames[t / hop] = Some(Frame { el, sources: specs, c_branch });
            vol_prev = f64::NAN; // a new set of nodes: no volume change across the switch
        }
        // two orifices in series: the glottis, then the tightest section (the nose in parallel past the velum)
        let a_ph = aw.ph_min.iter().cloned().fold(f64::INFINITY, f64::min).max(0.0);
        let a_or = aw.or_min.iter().cloned().fold(f64::INFINITY, f64::min).max(0.0);
        let a_nose = aw.frame.as_ref().map_or(0.0, |f| f.velum_port).clamp(0.0, 1.0);
        let a_c = a_ph.min(a_or + a_nose);
        let p = v.lung_pressure().max(0.0);
        glot.params = v.glottis.params;
        let a_g = glot.next(p - p_o);
        let net = &aw.net;
        let vol: f64 = behind.iter().map(|&n| net.area[n].max(net.min_node_area) * net.dx[n]).sum();
        let dv_raw = if vol_prev.is_nan() { 0.0 } else { (vol - vol_prev) / dt };
        dv1 += vlp * (dv_raw - dv1);
        dv2 += vlp * (dv1 - dv2);
        let dv = dv2;
        vol_prev = vol;
        // C·dP_o/dt = U_g(P_o) − U_c(P_o) − dV/dt, implicit in P_o (the open cavity is stiff): the residual
        // rises with P_o, so bisect
        let ug = |po: f64| { let d = p - po; d.signum() * a_g * (2.0 * d.abs() / (RHO * K_GLOTTIS)).sqrt() };
        let uc = |po: f64| { po.signum() * a_c * (2.0 * po.abs() / RHO).sqrt() };
        let (mut lo, mut hi) = (-1e5, 1e5);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if c_cav * (mid - p_o) / dt - ug(mid) + uc(mid) + dv > 0.0 { hi = mid } else { lo = mid }
        }
        p_o = 0.5 * (lo + hi);
        let u = ug(p_o);
        let u_c = uc(p_o);
        ex.flow[t] = u;
        ex.u_c[t] = u_c;
        ex.disch[t] = u_c - u;
        ex.a_g[t] = a_g;
        ex.a_c[t] = a_c;
        let sim_po = v.airway.net.p[v.airway.pharynx.first_node()];
        dbg.extend_from_slice(&[u as f32, v.airway.net.u[v.airway.glottis_port] as f32, p_o as f32, sim_po as f32]);
        for s in aw.noise_specs() {
            let a = if s.src == aw.glottis_port { a_g } else { aw.net.branch_area[s.src] };
            let mut amp = 0.0;
            if a > aw.net.closed_area {
                let flow = if s.src == aw.glottis_port { u } else { u_c };
                let re = flow.abs() * 2.0 / (NU * (PI * a).sqrt());
                if re > RE_CRIT {
                    let x = re * re - RE_CRIT * RE_CRIT;
                    amp = s.gain * noise_scale * x / (1.0 + x / sat);
                }
            }
            ex.noise[t].push((s.src, s.fwd, amp));
        }
    }

    if let Ok(path) = std::env::var("IROLA_DEBUG") {
        let bytes: Vec<u8> = dbg.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(path, bytes).unwrap();
    }
    // only the discharge's slow, aerodynamic part: above the voice's f0 it is the cavity's acoustic
    // response to the glottal pulses, which the frames' filters already give
    let dlp = 1.0 - (-2.0 * PI * 80.0 / FS).exp();
    let (mut d1, mut d2) = (0.0, 0.0);
    for t in 0..total {
        d1 += dlp * (ex.disch[t] - d1);
        d2 += dlp * (d1 - d2);
        ex.disch[t] = d2;
    }
    let nfft = next_pow2((2 * hop + IR_LEN) as f64);
    let fft = Fft::new(nfft);
    let freqs: Vec<f64> = (0..=nfft / 2).map(|k| k as f64 * FS / nfft as f64).collect();
    let gain = v0.output_gain;
    let inject_g = v0.airway.pharynx.first_node();
    let gp = v0.airway.glottis_port;
    let ks = v0.airway.body.scale;
    let cut: [usize; 0] = [];
    let mut out = vec![0f64; total + nfft];
    let mut rng = Rng::new(4242);
    let (mut re, mut im) = (vec![0.0; nfft], vec![0.0; nfft]);
    for (k, fr) in frames.iter().enumerate() {
        let Some(fr) = fr else { continue };
        let s0 = k as isize * hop as isize - hop as isize; // window [s0, s0 + 2 hop), centred on the frame
        let win = |t: usize| -> f64 {
            let n = (t as isize - s0) as f64;
            0.5 - 0.5 * (PI * n / hop as f64).cos()
        };
        let range: Vec<usize> = (s0.max(0) as usize..((s0 + 2 * hop as isize).max(0) as usize).min(total)).collect();
        if range.is_empty() {
            continue;
        }
        let start = range[0];
        // the glottis as a flow source in parallel with its differential resistance (Bernoulli
        // ρKU/A² plus the slit's viscous loss), averaged over the window as a conductance; the
        // tightest section's Bernoulli resistance ρU/A² likewise
        let mut el = fr.el.clone();
        let (mut g_sum, mut a_sum, mut rc_sum, mut w_sum) = (0.0, 0.0, 0.0, 0.0);
        for &t in &range {
            let w = win(t);
            let (ag, u, ac, u_c) = (ex.a_g[t], ex.flow[t].abs(), ex.a_c[t], ex.u_c[t].abs());
            if ag > 1e-6 {
                let (len, sw) = (0.3 * ks, 1.4 * ks);
                let r = 12.0 * chimera::physics::MU * len * sw * sw / (ag * ag * ag) + RHO * K_GLOTTIS * u / (ag * ag);
                g_sum += w / r;
                a_sum += w * ag;
            }
            if ac > 1e-6 {
                rc_sum += w * RHO * u_c / (ac * ac);
            }
            w_sum += w;
        }
        let g = g_sum / w_sum;
        if g > 1e-6 {
            el.open[gp] = true;
            el.r[gp] = 1.0 / g;
            el.l[gp] = RHO * 0.3 * ks / (a_sum / w_sum).max(1e-4);
        } else {
            el.open[gp] = false;
        }
        if el.open[fr.c_branch] {
            el.r[fr.c_branch] += rc_sum / w_sum;
        }
        let fr = Frame { el, sources: fr.sources.clone(), c_branch: fr.c_branch };
        let fr = &fr;
        // Y(f) = Σ_sources X_s(f)·H_s(f), H_s including jω and the output gain
        let mut acc_r = vec![0.0; nfft / 2 + 1];
        let mut acc_i = vec![0.0; nfft / 2 + 1];
        let mut add = |x: &[f64], h: &[(f64, f64)], re: &mut Vec<f64>, im: &mut Vec<f64>| {
            re.fill(0.0);
            im.fill(0.0);
            re[..x.len()].copy_from_slice(x);
            fft.transform(re, im);
            for f in 0..=nfft / 2 {
                let w = 2.0 * PI * freqs[f];
                // jω·H
                let (hr, hi) = (-w * h[f].1 * gain, w * h[f].0 * gain);
                acc_r[f] += re[f] * hr - im[f] * hi;
                acc_i[f] += re[f] * hi + im[f] * hr;
            }
        };
        let xg: Vec<f64> = range.iter().map(|&t| ex.flow[t] * win(t)).collect();
        let hg = transfer(&fr.el, inject_g, &freqs, &cut);
        add(&xg, &hg, &mut re, &mut im);
        if std::env::var("IROLA_DISCH").as_deref() == Ok("filter") {
            // the cavity's discharge, injected just behind the constriction
            let xd: Vec<f64> = range.iter().map(|&t| ex.disch[t] * win(t)).collect();
            if xd.iter().any(|&x| x != 0.0) {
                let hd = transfer(&fr.el, fr.el.a[fr.c_branch], &freqs, &cut);
                add(&xd, &hd, &mut re, &mut im);
            }
        }
        for &(src, inj, lp, hp) in fr.sources.iter().filter(|_| !no_noise) {
            if !fr.el.open[inj] {
                continue;
            }
            // band-filtered white noise (warmed up), times this source's amplitude per sample
            let lp_c = 1.0 - (-2.0 * PI * lp / FS).exp();
            let hp_c = (-2.0 * PI * hp / FS).exp();
            let (mut h1, mut l1, mut l2) = (0.0, 0.0, 0.0);
            let mut x = Vec::with_capacity(range.len());
            for i in 0..512 + range.len() {
                let w = rng.bipolar() * 1.732;
                h1 += (1.0 - hp_c) * (w - h1);
                l1 += lp_c * ((w - h1) - l1);
                l2 += lp_c * (l1 - l2);
                if i >= 512 {
                    let t = range[i - 512];
                    let amp = ex.noise[t].iter().find(|e| e.0 == src && e.1 == inj).map_or(0.0, |e| e.2);
                    x.push(amp * l2 * win(t));
                }
            }
            if x.iter().all(|&s| s == 0.0) {
                continue;
            }
            // a series pressure source e in branch a→b is a flow e/Z out of a into b
            let (a, b) = (fr.el.a[inj], fr.el.b[inj]);
            let ha = transfer(&fr.el, a, &freqs, &cut);
            let hb = transfer(&fr.el, b, &freqs, &cut);
            let h: Vec<(f64, f64)> = (0..freqs.len())
                .map(|f| {
                    let (zr, zi) = (fr.el.r[inj], 2.0 * PI * freqs[f].max(1e-3) * fr.el.l[inj]);
                    let (nr, ni) = (hb[f].0 - ha[f].0, hb[f].1 - ha[f].1);
                    let d = zr * zr + zi * zi;
                    ((nr * zr + ni * zi) / d, (ni * zr - nr * zi) / d)
                })
                .collect();
            add(&x, &h, &mut re, &mut im);
        }
        // inverse real FFT through the forward transform: x = conj(F(conj X)) / N
        for f in 0..nfft {
            let (r, i) = if f <= nfft / 2 { (acc_r[f], acc_i[f]) } else { (acc_r[nfft - f], -acc_i[nfft - f]) };
            re[f] = r;
            im[f] = -i;
        }
        fft.transform(&mut re, &mut im);
        for i in 0..nfft {
            out[start + i] += re[i] / nfft as f64;
        }
    }
    if std::env::var("IROLA_DISCH").as_deref() == Ok("direct") {
        // the discharge leaves through the opening: radiated as its derivative
        for t in 1..total {
            out[t] += gain * (ex.disch[t] - ex.disch[t - 1]) * FS;
        }
    }
    // the voice's own DC blocker
    let c = (-2.0 * PI * 25.0 / FS).exp();
    let (mut px, mut py) = (0.0, 0.0);
    let y: Vec<f32> = out[..total]
        .iter()
        .map(|&x| {
            let h = x - px + c * py;
            px = x;
            py = h;
            h as f32
        })
        .collect();
    (reference, y)
}

pub fn run(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let dir = a.first().map(String::as_str).unwrap_or("out/irola");
    let hop_ms: f64 = a.get(1).map(|s| s.parse().map_err(|e| format!("{e}"))).transpose()?.unwrap_or(10.0);
    let texts: Vec<String> = if a.len() > 2 { a[2..].to_vec() } else { DEFAULT_TEXTS.iter().map(|s| s.to_string()).collect() };
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let hop = js_round(FS * hop_ms / 1000.0) as usize;
    for (i, text) in texts.iter().enumerate() {
        println!("s{i} {text:?}");
        let (v0, total) = prepared(text)?;
        let (reference, y) = render_ir(&v0, total, hop);
        let rms = |x: &[f32]| (x.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
        println!("   level vs reference: {:+.1} dB", 20.0 * (rms(&y) / rms(&reference)).log10());
        ctx.write_wav(&format!("{dir}/s{i}_ref.wav"), &reference)?;
        ctx.write_wav(&format!("{dir}/s{i}_ir_hop{hop_ms}.wav"), &y)?;
    }
    Ok(())
}
