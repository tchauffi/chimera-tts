//! Speak IPA with the CHIMERA planner + FDTD voice, with the planner's knobs exposed.
//!
//! usage: speak <ipa> <out.f32> [--nasal-port X] [--cons-port X] [--rate R] [--vowel-scale V] [--cons-scale C] [--word-scales a,b,..] [--speed K] [--params file.json] [--list-segments] [--accent A] [--f0 Hz] [--body male|female|child]
//! --params file.json: {"rate","vowel_scale","cons_scale","accent","f0","nasal_port","deltas":{"y":{"tbX":0.1,...},...},"jitter":{...}}
//! flags override the matching --params keys; "deltas" are added to the articulator targets of that vowel's gestures.
//! --word-scales multiplies the durations of the k-th space-separated word by the k-th number (before --rate).
//! --list-segments prints, as JSON, the engine's segments of each utterance (ipa, natural duration, kind, word index) and exits.
//! --vowel-scale / --cons-scale multiply the planner's own duration of every vowel / consonant (before --rate).
//! "/" separates utterances (0.35 s pause), as in `chimera render speech`. Output: float32 LE, 48 kHz.
//! The engine plans nasalised vowels (combining tilde) with a fixed 0.3 cm^2 port, nasal consonants with 0.45;
//! --nasal-port / --cons-port replace those values.

use chimera::voice::human_voice::{HumanVoice, SourcePatch};
use chimera_export::{PlanOpts, default_f0, plan_ipa};

const FS: f64 = 48000.0;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (ipa, out_path) = (&a[1], &a[2]);
    let opt = |name: &str| a.iter().position(|x| x == name).map(|i| a[i + 1].clone());
    let params: serde_json::Value = opt("--params").map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap_or(serde_json::Value::Null);
    let mut o = PlanOpts::from_json(&params);
    let num = |name: &str| opt(name).map(|x| x.parse::<f64>().unwrap());
    if let Some(b) = opt("--body") {
        o.body_name = b;
        if params.get("f0").is_none() {
            o.f0 = default_f0(&o.body_name);
        }
    }
    o.nasal_port = num("--nasal-port").or(o.nasal_port);
    o.cons_port = num("--cons-port").or(o.cons_port);
    o.rate = num("--rate").or(o.rate);
    o.accent = num("--accent").or(o.accent);
    o.vowel_scale = num("--vowel-scale").or(o.vowel_scale);
    o.cons_scale = num("--cons-scale").or(o.cons_scale);
    o.speed = num("--speed").or(o.speed);
    o.f0 = num("--f0").unwrap_or(o.f0);
    if let Some(w) = opt("--word-scales") {
        o.word_scales = Some(w.split(',').map(|v| v.parse().unwrap()).collect());
    }
    let list = a.iter().any(|x| x == "--list-segments");
    let plan = plan_ipa(ipa, &o, list);
    if list {
        println!("{}", serde_json::to_string(&plan.listing).unwrap());
        return;
    }
    let mut voice = HumanVoice::new(FS, o.body(), 2);
    voice.set_source(&SourcePatch::f0(o.f0));
    voice.schedule(&plan.gestures);
    let mut out = vec![0f32; ((plan.end + 0.2) * FS).round() as usize];
    for block in out.chunks_mut(128) {
        voice.render(block);
    }
    std::fs::write(out_path, out.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}
