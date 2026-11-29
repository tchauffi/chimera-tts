//! Dump random airway configurations (articulators -> areas -> LinearElements -> transfer
//! function) from the reference Rust implementation, as ground truth for the PyTorch port.
//!
//! usage: chimera-export <n_samples> <seed> <out.json> [body]
//! body: male (default) | female | child (the engine's presets, at 96 kHz: the airway exactly as it runs), or
//! scale=K: the male body scaled by K, built at 96/K kHz so that every node count (tract, nasal tract, trachea, fossa)
//! is the male's; only the sizes change (for learning how the fixed airway scales with the body in torch).

use chimera::airway::frequency::transfer_function;
use chimera::anatomy::human::{BODY_CHILD, BODY_FEMALE, BODY_MALE, HumanArtic, HumanBody, NEUTRAL};
use chimera::voice::human_airway::HumanAirway;
use serde_json::{Value, json};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
}

fn random_artic(r: &mut Rng) -> HumanArtic {
    HumanArtic {
        jaw: r.range(0.0, 2.0),
        tb_x: r.range(1.8, 4.2),
        tb_y: r.range(5.8, 8.0),
        tt_x: NEUTRAL.tt_x + r.range(-0.6, 0.6),
        tt_y: NEUTRAL.tt_y + r.range(-0.6, 0.6),
        tt_curl: r.range(0.0, 0.5),
        root: r.range(-0.8, 0.8),
        lip_ap: r.range(0.2, 1.8),
        lip_prot: r.range(0.0, 1.2),
        lip_width: r.range(0.0, 1.0),
        larynx: r.range(-0.5, 0.5),
        velum: if r.next() < 0.3 { r.range(0.0, 0.6) } else { NEUTRAL.velum },
        labiodental: if r.next() < 0.25 { r.range(0.0, 1.0) } else { 0.0 },
        lateral: if r.next() < 0.2 { r.range(0.0, 1.0) } else { 0.0 },
        dorsum: if r.next() < 0.2 { r.range(0.0, 0.6) } else { 0.0 },
        epilarynx: r.range(0.0, 1.0),
        ventricular: r.range(0.0, 1.0),
        ..NEUTRAL
    }
}

fn artic_json(a: &HumanArtic) -> Value {
    json!({
        "jaw": a.jaw, "tb_x": a.tb_x, "tb_y": a.tb_y, "tt_x": a.tt_x, "tt_y": a.tt_y,
        "tt_curl": a.tt_curl, "root": a.root, "lip_ap": a.lip_ap, "lip_prot": a.lip_prot,
        "lip_width": a.lip_width, "labiodental": a.labiodental, "velum": a.velum,
        "larynx": a.larynx, "epilarynx": a.epilarynx, "ventricular": a.ventricular,
        "lateral": a.lateral, "dorsum": a.dorsum,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args[1].parse().unwrap();
    let mut rng = Rng(args[2].parse().unwrap());
    let freqs: Vec<f64> = (0..360).map(|i| 60.0 * (8000.0f64 / 60.0).powf(i as f64 / 359.0)).collect();

    let spec = args.get(4).cloned().unwrap_or("male".into());
    let (body, fs) = match spec.as_str() {
        "male" => (BODY_MALE, 96000.0),
        "female" => (BODY_FEMALE, 96000.0),
        "child" => (BODY_CHILD, 96000.0),
        s => {
            let k: f64 = s.strip_prefix("scale=").expect("body: male|female|child|scale=K").parse().unwrap();
            (HumanBody { name: "scaled male", scale: k, ..BODY_MALE }, 96000.0 / k)
        }
    };
    let mut air = HumanAirway::new(fs, body);
    let mut samples = Vec::new();
    for _ in 0..n {
        let a = random_artic(&mut rng);
        air.apply(&a, 0.0);
        let el = air.net.linear_elements();
        let h = transfer_function(&el, air.pharynx.first_node(), &freqs, &[air.glottis_port]);
        samples.push(json!({
            "artic": artic_json(&a),
            "ph_areas": air.ph_areas, "or_areas": air.or_areas,
            "ph_min": air.ph_min, "or_min": air.or_min,
            "ph_len": air.ph_len, "or_len": air.or_len,
            "el": {
                "l": el.l, "r": el.r, "open": el.open, "c": el.c,
                "wall_area": el.wall_area, "rad_area": el.rad_area,
            },
            "inputs": air.net.linear_inputs(),
            "frame": serde_json::to_value(air.frame.as_ref().unwrap()).unwrap(),
            "mag": h.mag,
        }));
    }
    let el = air.net.linear_elements();
    let out = json!({
        "freqs": freqs,
        "inject": air.pharynx.first_node(),
        "meta": {"ph_first": air.pharynx.first_node(), "n_ph": air.n_ph, "or_first": air.oral.first_node(), "n_or": air.n_or, "velum_port": air.velum_port, "dx_stable": air.dx_stable, "fs": fs, "body": spec, "scale": body.scale, "pharynx": body.pharynx,
                 "tongue_radius": body.tongue_radius, "lip_width": body.lip_width},
        "cut": [air.glottis_port],
        "topology": {
            "n_nodes": el.n_nodes, "n_branches": el.n_branches, "a": el.a, "b": el.b,
            "wall_m": el.wall_m, "wall_r": el.wall_r, "wall_k": el.wall_k,
            "wall_rad": el.wall_rad, "fixed": el.fixed,
            "rad_nodes": el.rad_nodes,
        },
        "samples": samples,
    });
    std::fs::write(&args[3], serde_json::to_string(&out).unwrap()).unwrap();
}
