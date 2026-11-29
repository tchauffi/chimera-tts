//! Exact geometry in bulk: articulator vectors -> tube areas, sub-section minima, lengths, velum port (no slew limit).
//!
//! usage: geom_batch <in.f32> <out.f32> [body]
//! in:  float32 LE, [N, 17] in the engine's ArticKey order (jaw, tbX, tbY, ttX, ttY, ttCurl, root, lipAp, lipProt,
//!      lipWidth, labiodental, velum, larynx, epilarynx, ventricular, lateral, dorsum)
//! out: float32 LE, [N, 2*n_ph + 2*n_or + 3]: ph_areas, or_areas, ph_min, or_min, ph_len, or_len, velum_port

use chimera::anatomy::human::{HumanArtic, N_ARTIC};
use chimera::voice::human_airway::HumanAirway;
use chimera_export::PlanOpts;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let body = PlanOpts { body_name: a.get(3).cloned().unwrap_or("male".into()), ..Default::default() }.body();
    let raw = std::fs::read(&a[1]).unwrap();
    let x: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert_eq!(x.len() % N_ARTIC, 0);
    let mut air = HumanAirway::new(96000.0, body);
    let mut out: Vec<f32> = Vec::with_capacity(x.len() / N_ARTIC * 75);
    for row in x.chunks_exact(N_ARTIC) {
        let v: Vec<f64> = row.iter().map(|&f| f as f64).collect();
        let art = HumanArtic::from_array(&v);
        air.apply(&art, 0.0);
        out.extend(air.ph_areas.iter().map(|&f| f as f32));
        out.extend(air.or_areas.iter().map(|&f| f as f32));
        out.extend(air.ph_min.iter().map(|&f| f as f32));
        out.extend(air.or_min.iter().map(|&f| f as f32));
        let vp = air.frame.as_ref().map_or(0.0, |f| f.velum_port);
        out.extend([air.ph_len as f32, air.or_len as f32, vp as f32]);
    }
    std::fs::write(&a[2], out.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}
