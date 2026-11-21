//! Experiment (Torch port): a reference trace of one utterance. Everything the airway, the glottis
//! and the output stage consume per control step, the network's constants and initial state, and
//! per internal sample the glottal area, the network's output and the glottal flow, plus the final
//! output (limiter off). A Torch port replays the control steps and must land on the same samples.
//!
//! `chimera dump <out.json> <fs_out> <oversample> "Text."`
//! `CHIMERA_DUMP_NONOISE=1` turns the turbulence noise off.

use crate::render::g2p;
use crate::{Ctx, body};
use chimera::math::js_round;
use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
use chimera::voice::human_voice::{HumanVoice, SourcePatch};
use serde_json::json;

pub fn run(_ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let out = a.first().ok_or("usage: chimera dump <out.json> <fs_out> <oversample> \"Text.\"")?;
    let fs_out: f64 = a.get(1).map(|s| s.parse().unwrap()).unwrap_or(44100.0);
    let os: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(2);
    let text = a.get(3).map(String::as_str).unwrap_or("Peter picked a peck of pickled peppers.");
    let g = g2p()?;
    let inputs: Vec<PhraseInput> = g
        .to_phrases(text)
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plan = plan_phrases(&inputs, &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(112.0), ..Default::default() });
    let mut v = HumanVoice::new(fs_out, body("male")?, os);
    v.limiter = false;
    if std::env::var("CHIMERA_DUMP_NONOISE").is_ok() {
        v.airway.net.noise_scale = 0.0;
    }
    v.set_source(&SourcePatch::f0(112.0));
    v.schedule(&plan.gestures);
    let total = js_round(fs_out * (plan.end + 0.3)) as usize;
    let air = &v.airway;
    let (_, gain, dc_coef, taps, ctrl_every) = v.port_constants();
    let header = json!({
        "text": text, "fs_out": fs_out, "oversample": os, "ctrl_every": ctrl_every, "n_out": total,
        "output_gain": gain, "dc_coef": dc_coef, "decimator": taps,
        "lungs": air.lungs, "lung_port": air.lung_port, "lung_port_excess": air.lung_port_excess, "lung_port_coef": air.lung_port_coef,
        "glottis_port": air.glottis_port, "velum_port": air.velum_port, "sub_node": air.trachea.last_node(), "supra_node": air.pharynx.first_node(),
        "tubes": {"trachea": [air.trachea.first, air.trachea.n, air.trachea.branch_base], "pharynx": [air.pharynx.first, air.pharynx.n, air.pharynx.branch_base], "oral": [air.oral.first, air.oral.n, air.oral.branch_base], "nasal": [air.nasal.first, air.nasal.n, air.nasal.branch_base], "fossa": [air.fossa.first, air.fossa.n, air.fossa.branch_base]},
        "rad_lips": air.rad_lips, "rad_nose": air.rad_nose,
        "segments": plan.segments.iter().map(|s| json!([s.ipa, s.t0])).collect::<Vec<_>>(),
    });
    let net0 = serde_json::to_value(v.airway.net.dump()).map_err(|e| e.to_string())?;
    v.trace = Some(Vec::with_capacity(total * os + 64 * os));
    let mut y = vec![0f32; total];
    let mut ctrl = Vec::new();
    let mut pos = 0;
    while pos < total {
        let n = 64.min(total - pos);
        v.render(&mut y[pos..pos + n]);
        pos += n;
        let d = v.airway.net.dump();
        let gp = v.glottis.params;
        let (p_lung, ..) = v.port_constants();
        let air = &v.airway;
        let f = air.frame.as_ref().unwrap();
        ctrl.push(json!({
            "area_target": d.area_target, "amin_target": d.amin_target, "dx_target": d.dx_target, "port_area_target": d.port_area_target,
            "noise": d.noise, "p_lung": p_lung,
            "glottis": {"f0": gp.f0, "amplitude": gp.amplitude, "abduction": gp.abduction, "chink": gp.chink, "open_quotient": gp.open_quotient,
                "open_with_abduction": gp.open_with_abduction, "skew": gp.skew, "closure_sharpness": gp.closure_sharpness, "effort": gp.effort,
                "jitter": gp.jitter, "shimmer": gp.shimmer, "vibrato_depth": gp.vibrato_depth, "vibrato_rate": gp.vibrato_rate, "drift": gp.drift,
                "fry": gp.fry, "diplophonia": gp.diplophonia, "closure": gp.closure, "chaos": gp.chaos},
            "artic": v.artic.x.to_array(),
            "ph_areas": air.ph_areas, "or_areas": air.or_areas, "ph_min": air.ph_min, "or_min": air.or_min, "ph_len": air.ph_len, "or_len": air.or_len,
            "velum_port": f.velum_port, "teeth_s": f.teeth_s, "lip_s": f.lip_s,
        }));
    }
    let trace = v.trace.take().unwrap();
    let doc = json!({
        "header": header, "net": net0, "ctrl": ctrl, "out": y,
        "glottal_area": trace.iter().map(|t| t[0]).collect::<Vec<_>>(),
        "net_out": trace.iter().map(|t| t[1]).collect::<Vec<_>>(),
        "glottal_flow": trace.iter().map(|t| t[2]).collect::<Vec<_>>(),
    });
    std::fs::write(out, serde_json::to_string(&doc).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    println!("{out}: {} output samples, {} control steps, {} internal samples", total, ctrl.len(), trace.len());
    Ok(())
}
