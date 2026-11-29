//! Render steady vowels with the full FDTD voice at hidden articulator values.
//!
//! usage: render-vowel <jobs.json> <out_dir>
//! jobs.json: {"f0":110,"seconds":1.5,"body":"male","jobs":[{"name":"a","artic":{"tbX":2.9,...}}]}
//! Writes <out_dir>/<name>.f32 (little-endian float32, 48 kHz mono).

use chimera::anatomy::human::{ArticPatch, BODY_CHILD, BODY_FEMALE, BODY_MALE};
use chimera::voice::human_voice::{HumanVoice, SourcePatch};
use serde_json::Value;

const FS: f64 = 48000.0;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(&args[1]).unwrap()).unwrap();
    let out_dir = &args[2];
    std::fs::create_dir_all(out_dir).unwrap();
    let f0 = cfg["f0"].as_f64().unwrap_or(110.0);
    let seconds = cfg["seconds"].as_f64().unwrap_or(1.5);
    let body = match cfg["body"].as_str().unwrap_or("male") {
        "female" => BODY_FEMALE,
        "child" => BODY_CHILD,
        _ => BODY_MALE,
    };
    for job in cfg["jobs"].as_array().unwrap() {
        let name = job["name"].as_str().unwrap();
        let patch: ArticPatch = serde_json::from_value(job["artic"].clone()).unwrap();
        let mut v = HumanVoice::new(FS, body, 2);
        let mut src = SourcePatch::f0(job["f0"].as_f64().unwrap_or(f0));
        src.vibrato_depth = Some(0.0);
        src.drift = Some(0.0);
        v.set_source(&src);
        v.set_articulation(&patch, Some(true));
        v.set_gate(1.0);
        let mut out = vec![0f32; (FS * seconds) as usize];
        for block in out.chunks_mut(128) {
            v.render(block);
        }
        let bytes: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("{out_dir}/{name}.f32"), bytes).unwrap();
    }
}
