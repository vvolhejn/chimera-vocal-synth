//! Experiment (Torch port): the geometry alone, for each articulation of a `chimera dump` trace and
//! for jittered copies of them. Per articulation: the grid (rays, gaps, areas, centreline), the
//! resampled pharynx and oral tubes (no slew limiting), the contact distances and the landmarks.
//!
//! `chimera dump-geometry <trace.json> <out.json> [every_nth] [jitter_copies]`

use crate::Ctx;
use chimera::anatomy::human::{BODY_MALE, HumanArtic, HumanFrame, HumanVocalTract};
use chimera::control::articulators::ARTIC_SPECS;
use chimera::math::Rng;
use chimera::voice::human_airway::HumanAirway;
use serde_json::{Value, json};

pub fn run(_ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let src = a.first().ok_or("usage: chimera dump-geometry <trace.json> <out.json> [every_nth] [jitter_copies]")?;
    let out = a.get(1).ok_or("missing <out.json>")?;
    let every: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(4);
    let copies: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(1);
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(src).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let fs = doc["header"]["fs_out"].as_f64().unwrap() * doc["header"]["oversample"].as_f64().unwrap();
    let air = HumanAirway::new(fs, BODY_MALE);
    let (n_ph, n_or) = (air.n_ph, air.n_or);
    let mut tract = HumanVocalTract::new(BODY_MALE);
    let mut rng = Rng::new(99);
    let jitter: f64 = std::env::var("CHIMERA_GEO_JITTER").ok().and_then(|s| s.parse().ok()).unwrap_or(0.1);
    let mut arts: Vec<[f64; 17]> = Vec::new();
    for c in doc["ctrl"].as_array().unwrap().iter().step_by(every) {
        let x: Vec<f64> = c["artic"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let base: [f64; 17] = x.try_into().unwrap();
        arts.push(base);
        for _ in 0..copies {
            // a fraction of each articulator's range (CHIMERA_GEO_JITTER, default 0.1), kept inside it
            let mut j = base;
            for (i, s) in ARTIC_SPECS.iter().enumerate() {
                j[i] = (j[i] + jitter * (s.max - s.min) * rng.bipolar()).clamp(s.min, s.max);
            }
            arts.push(j);
        }
    }
    let mut f = HumanFrame::with_capacity();
    let mut items = Vec::new();
    for x in &arts {
        let art = HumanArtic::from_array(x);
        tract.compute(&art, &mut f);
        let (mut ph, mut or, mut ph_min, mut or_min) = (vec![0.0; n_ph], vec![0.0; n_or], vec![0.0; n_ph], vec![0.0; n_or]);
        let (ph_len, or_len) = tract.resample(&art, &f, &mut ph, &mut or, Some(&mut ph_min), Some(&mut or_min));
        let g = &f.grid;
        items.push(json!({
            "artic": x,
            "ph_areas": ph, "or_areas": or, "ph_min": ph_min, "or_min": or_min, "ph_len": ph_len, "or_len": or_len,
            "teeth_s": f.teeth_s, "lip_s": f.lip_s, "pharynx_length": f.pharynx_length, "velum_port": f.velum_port, "split_index": f.split_index,
            "contact_tip": tract.contact_tip, "contact_body": tract.contact_body,
            "contact_tip_n": [tract.contact_tip_n.x, tract.contact_tip_n.y], "contact_body_n": [tract.contact_body_n.x, tract.contact_body_n.y],
            "tip": [f.tip.x, f.tip.y],
            "grid": {
                "d": g.iter().map(|s| s.d).collect::<Vec<_>>(), "ray": g.iter().map(|s| s.ray).collect::<Vec<_>>(),
                "area": g.iter().map(|s| s.area).collect::<Vec<_>>(), "s": g.iter().map(|s| s.s).collect::<Vec<_>>(),
                "region": g.iter().map(|s| s.region).collect::<Vec<_>>(),
                "inner": g.iter().map(|s| [s.inner.x, s.inner.y]).collect::<Vec<_>>(), "outer": g.iter().map(|s| [s.outer.x, s.outer.y]).collect::<Vec<_>>(),
            },
            "outer": f.outer.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>(), "inner": f.inner.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>(),
            "tongue": f.tongue.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>(),
        }));
    }
    let doc = json!({"fs": fs, "n_ph": n_ph, "n_or": n_or, "items": items});
    std::fs::write(out, serde_json::to_string(&doc).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    println!("{out}: {} articulations", arts.len());
    Ok(())
}
