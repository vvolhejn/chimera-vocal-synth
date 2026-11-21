//! Experiment: would a chunked, overlap-added render of the full time-domain voice sound like the
//! real one? Each chunk is a clone of the voice whose acoustic state (airway pressures, flows, walls,
//! the glottis's pressure smoother) is zeroed `preroll` before the chunk, as a parallel Torch port
//! starting every chunk from rest would. Articulators, geometry, score and pitch phase are kept,
//! since a port would compute those for the whole clip first.
//!
//! `chimera chunked <outdir> <hop_ms> <preroll_ms,...> ["Text." ...]`

use crate::render::g2p;
use crate::{Ctx, FS, body};
use chimera::math::js_round;
use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
use chimera::voice::human_voice::{HumanVoice, SourcePatch};
use std::f64::consts::PI;

pub const DEFAULT_TEXTS: [&str; 4] = [
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "Peter picked a peck of pickled peppers.",
    "It's easy to tell the depth of a well.",
];

pub fn prepared(text: &str) -> Result<(HumanVoice, usize), String> {
    let g = g2p()?;
    let phrases = g.to_phrases(text);
    let os: usize = std::env::var("CHIMERA_OS").ok().and_then(|s| s.parse().ok()).unwrap_or(2);
    let mut voice = HumanVoice::new(FS, body("male")?, os);
    voice.limiter = false;
    voice.set_source(&SourcePatch::f0(112.0));
    let inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plan = plan_phrases(&inputs, &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(112.0), ..Default::default() });
    voice.schedule(&plan.gestures);
    let segs: Vec<String> = plan.segments.iter().map(|s| format!("{}@{:.2}", s.ipa, s.t0)).collect();
    println!("   segments: {}", segs.join(" "));
    Ok((voice, js_round(FS * (plan.end + 0.3)) as usize))
}

fn render(v: &mut HumanVoice, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    for b in out.chunks_mut(128) {
        v.render(b);
    }
    out
}

/// Hann windows of 2·hop at hop spacing (they sum to 1); chunk k covers [(k−1)·hop, (k+1)·hop).
fn chunked(voice0: &HumanVoice, total: usize, hop: usize, pre: usize) -> Vec<f32> {
    let mut out = vec![0f64; total];
    let mut master = voice0.clone();
    let mut pos = 0usize;
    let mut k = 0usize;
    loop {
        let s = k as isize * hop as isize - hop as isize;
        if s >= total as isize {
            break;
        }
        let r = s - pre as isize;
        let (mut v, start) = if r <= 0 {
            (voice0.clone(), 0usize) // the voice at rest is the true state: nothing to reset
        } else {
            let r = r as usize;
            render(&mut master, r - pos);
            pos = r;
            let mut v = master.clone();
            v.reset_acoustics();
            (v, r)
        };
        let end = ((s + 2 * hop as isize) as usize).min(total);
        let y = render(&mut v, end - start);
        for t in s.max(0) as usize..end {
            let n = (t as isize - s) as f64;
            let w = 0.5 - 0.5 * (PI * n / hop as f64).cos();
            out[t] += w * y[t - start] as f64;
        }
        k += 1;
    }
    out.into_iter().map(|x| x as f32).collect()
}

fn snr(r: &[f32], x: &[f32]) -> f64 {
    let (mut e, mut d) = (0.0f64, 0.0f64);
    for (a, b) in r.iter().zip(x) {
        e += (*a as f64).powi(2);
        d += (*a as f64 - *b as f64).powi(2);
    }
    10.0 * (e / d.max(1e-30)).log10()
}

pub fn run(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let dir = a.first().map(String::as_str).unwrap_or("out/chunked");
    let hop_ms: f64 = a.get(1).map(|s| s.parse().map_err(|e| format!("{e}"))).transpose()?.unwrap_or(20.0);
    let pres: Vec<f64> = a.get(2).map(String::as_str).unwrap_or("0,10,25,50,100").split(',').map(|s| s.parse().unwrap()).collect();
    let texts: Vec<String> = if a.len() > 3 { a[3..].to_vec() } else { DEFAULT_TEXTS.iter().map(|s| s.to_string()).collect() };
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let hop = js_round(FS * hop_ms / 1000.0) as usize;
    for (i, text) in texts.iter().enumerate() {
        let (v0, total) = prepared(text)?;
        let reference = render(&mut v0.clone(), total);
        ctx.write_wav(&format!("{dir}/s{i}_ref.wav"), &reference)?;
        print!("s{i} {text:?}\n   ");
        for &p in &pres {
            let pre = js_round(FS * p / 1000.0) as usize;
            let y = chunked(&v0, total, hop, pre);
            ctx.write_wav(&format!("{dir}/s{i}_hop{hop_ms}_pre{p}.wav"), &y)?;
            print!("  pre {p} ms: {:.1} dB", snr(&reference, &y));
        }
        println!();
    }
    Ok(())
}

/// Experiment: the sentences with the airway at each rate in `rates_hz`. At 48 kHz and above the
/// output stays 48 kHz (oversampled); below it the output runs at the airway's rate, the lowest the
/// engine allows. `chimera rates <outdir> <hz,hz,...> ["Text." ...]`
pub fn rates(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let dir = a.first().map(String::as_str).unwrap_or("out/rates");
    let list: Vec<f64> = a.get(1).map(String::as_str).unwrap_or("192000,96000,48000,32000,24000,16000,8000").split(',').map(|s| s.parse().unwrap()).collect();
    let texts: Vec<String> = if a.len() > 2 { a[2..].to_vec() } else { DEFAULT_TEXTS.iter().map(|s| s.to_string()).collect() };
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let g = g2p()?;
    for (i, text) in texts.iter().enumerate() {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .iter()
            .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        let plan = plan_phrases(&inputs, &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(112.0), ..Default::default() });
        for &hz in &list {
            let (fs_out, os) = if hz >= FS { (FS, (hz / FS).round() as usize) } else { (hz, 1) };
            let mut v = HumanVoice::new(fs_out, body("male")?, os);
            v.limiter = false;
            v.set_source(&SourcePatch::f0(112.0));
            v.schedule(&plan.gestures);
            let y = render(&mut v, js_round(fs_out * (plan.end + 0.3)) as usize);
            let bad = y.iter().filter(|x| !x.is_finite()).count();
            let rms = (y.iter().filter(|x| x.is_finite()).map(|&x| (x as f64).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
            println!("s{i} airway {:>6} Hz: {} sections pharynx/oral, rms {:.4}{}", hz, v.airway.n_ph + v.airway.n_or, rms, if bad > 0 { format!(", {bad} NaN samples") } else { String::new() });
            let y: Vec<f32> = y.into_iter().map(|x| if x.is_finite() { x } else { 0.0 }).collect();
            crate::wav::write(&format!("{dir}/s{i}_{}k.wav", hz / 1000.0), &y, fs_out as u32, ctx.float).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
