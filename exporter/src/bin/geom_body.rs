//! Exact geometry for any body, on a fixed grid of 18 pharynx + 18 oral sections (the male airway's counts).
//!
//! usage: geom_body <in.f32> <out.f32>
//! in:  float32 LE, [N, 21]: the 17 articulators in the engine's ArticKey order, then the body's scale, pharynx,
//!      tongue_radius and lip_width (HumanBody fields; the source fields do not change the geometry)
//! out: float32 LE, [N, 75]: ph_areas (18), or_areas (18), ph_min (18), or_min (18), ph_len, or_len, velum_port
//!
//! The engine sizes its tubes from the body for time-domain stability (a woman's pharynx gets about 15 sections); the
//! frequency-domain model in torch has no such limit, so every body is resampled onto the same 18 + 18 sections.
//! Consecutive rows with the same body reuse the tract.

use chimera::anatomy::human::{HumanArtic, HumanBody, HumanFrame, HumanVocalTract, N_ARTIC};

const N_PH: usize = 18;
const N_OR: usize = 18;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let x: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let w = N_ARTIC + 4;
    assert_eq!(x.len() % w, 0);
    let mut out: Vec<f32> = Vec::with_capacity(x.len() / w * (2 * N_PH + 2 * N_OR + 3));
    let (mut ph, mut or, mut ph_min, mut or_min) = (vec![0.0; N_PH], vec![0.0; N_OR], vec![0.0; N_PH], vec![0.0; N_OR]);
    let mut f = HumanFrame::with_capacity();
    let mut cur: Option<([f32; 4], HumanVocalTract)> = None;
    for row in x.chunks_exact(w) {
        let b = [row[N_ARTIC], row[N_ARTIC + 1], row[N_ARTIC + 2], row[N_ARTIC + 3]];
        if cur.as_ref().is_none_or(|(cb, _)| *cb != b) {
            let body = HumanBody {
                name: "custom",
                scale: b[0] as f64,
                pharynx: b[1] as f64,
                tongue_radius: b[2] as f64,
                lip_width: b[3] as f64,
                fold_length: 1.0,
                open_phase: 0.0,
            };
            cur = Some((b, HumanVocalTract::new(body)));
        }
        let tract = &mut cur.as_mut().unwrap().1;
        let v: Vec<f64> = row[..N_ARTIC].iter().map(|&f| f as f64).collect();
        let art = HumanArtic::from_array(&v);
        tract.compute(&art, &mut f);
        let (ph_len, or_len) = tract.resample(&art, &f, &mut ph, &mut or, Some(&mut ph_min), Some(&mut or_min));
        out.extend(ph.iter().chain(or.iter()).chain(ph_min.iter()).chain(or_min.iter()).map(|&v| v as f32));
        out.extend([ph_len as f32, or_len as f32, f.velum_port as f32]);
    }
    std::fs::write(&a[2], out.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}
