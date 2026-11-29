//! Shared planning for the exporter binaries (`speak`, `dump_speech`): IPA -> CHIMERA planner gestures, with the
//! knobs our experiments use (rate, duration scales, per-vowel target offsets, nasal ports, articulator speed) and an
//! optional seeded jitter for building diverse training data.

use chimera::anatomy::human::{ArticKey, BODY_CHILD, BODY_FEMALE, BODY_MALE, BodyMix, HumanBody};
use chimera::control::score::{Gesture, Label};
use chimera::phonetics::ipa::tokenize_ipa;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use serde_json::{Map, Value};

/// Seeded jitter: per-segment duration noise (log-normal) and per-gesture articulator-target noise (cm).
#[derive(Clone, Copy, Debug)]
pub struct Jitter {
    pub seed: u64,
    pub dur_sigma: f64,
    pub target_sigma: f64,
}

#[derive(Clone, Debug, Default)]
pub struct PlanOpts {
    pub nasal_port: Option<f64>,
    pub cons_port: Option<f64>,
    pub rate: Option<f64>,
    pub accent: Option<f64>,
    pub vowel_scale: Option<f64>,
    pub cons_scale: Option<f64>,
    pub word_scales: Option<Vec<f64>>,
    pub speed: Option<f64>,
    pub deltas: Option<Map<String, Value>>,
    pub f0: f64,
    pub body_name: String,
    /// a blend of the presets ("body": {"female": f, "child": c}); None: the preset `body_name`
    pub mix: Option<BodyMix>,
    pub jitter: Option<Jitter>,
}

impl PlanOpts {
    /// From a JSON object with the `speak --params` keys (plus "jitter": {"seed","dur_sigma","target_sigma"},
    /// "speed", "word_scales", "body", "cons_port").
    pub fn from_json(p: &Value) -> PlanOpts {
        let f = |k: &str| p.get(k).and_then(|v| v.as_f64());
        // "body": a preset name, or {"female": f, "child": c} (BodyMix: the planner blends its per-body vowel targets,
        // the voice the presets' anatomy and source)
        let mix = p.get("body").filter(|v| v.is_object()).map(|b| {
            let g = |k: &str| b.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
            BodyMix::new(g("female"), g("child"))
        });
        let body_name = match mix {
            Some(m) => m.nearest().as_str().to_string(),
            None => p.get("body").and_then(|v| v.as_str()).unwrap_or("male").to_string(),
        };
        let f0_default = match mix {
            Some(m) => m.blend(|b| default_f0(b.as_str())),
            None => default_f0(&body_name),
        };
        let jitter = p.get("jitter").filter(|j| j.is_object()).map(|j| Jitter {
            seed: j.get("seed").and_then(|v| v.as_u64()).unwrap_or(1),
            dur_sigma: j.get("dur_sigma").and_then(|v| v.as_f64()).unwrap_or(0.0),
            target_sigma: j.get("target_sigma").and_then(|v| v.as_f64()).unwrap_or(0.0),
        });
        PlanOpts {
            nasal_port: f("nasal_port"),
            cons_port: f("cons_port"),
            rate: f("rate"),
            accent: f("accent"),
            vowel_scale: f("vowel_scale"),
            cons_scale: f("cons_scale"),
            word_scales: p.get("word_scales").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()),
            speed: f("speed"),
            deltas: p.get("deltas").and_then(|d| d.as_object()).cloned(),
            f0: f("f0").unwrap_or(f0_default),
            body_name,
            mix,
            jitter,
        }
    }

    pub fn body(&self) -> HumanBody {
        if let Some(m) = self.mix {
            return m.body();
        }
        match self.body_name.as_str() {
            "female" => BODY_FEMALE,
            "child" => BODY_CHILD,
            _ => BODY_MALE,
        }
    }

    /// The body as the planner takes it.
    pub fn plan_body(&self) -> BodyMix {
        self.mix.unwrap_or_else(|| self.body_name.as_str().into())
    }
}

pub fn default_f0(body_name: &str) -> f64 {
    match body_name {
        "female" => 200.0,
        "child" => 250.0,
        _ => 110.0,
    }
}

/// Tiny deterministic RNG (xorshift64*), with a Box-Muller normal.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64) / ((1u64 << 53) as f64)
    }
    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// The planned performance: gestures on the voice clock, where it ends, and (if asked) the segment listing.
pub struct Planned {
    pub gestures: Vec<Gesture>,
    pub end: f64,
    pub listing: Vec<Value>,
    /// the planned timeline: {"ipa", "t0", "t1", "kind", "stress", "nasal", "word"} per segment, on the voice clock
    pub segments: Vec<Value>,
}

/// Plan every "/"-separated utterance of `ipa` (0.35 s pauses between them), applying the options.
pub fn plan_ipa(ipa: &str, o: &PlanOpts, list: bool) -> Planned {
    let mut rng = o.jitter.map(|j| Rng::new(j.seed));
    let mut gestures = Vec::new();
    let mut listing = Vec::new();
    let mut t0 = 0.05;
    let mut word_base = 0usize;
    let mut timeline: Vec<Value> = Vec::new();
    for u in ipa.split('/').map(str::trim).filter(|u| !u.is_empty()) {
        let mut segs = tokenize_ipa(u);
        let dur_jitter = o.jitter.map_or(0.0, |j| j.dur_sigma);
        if list || o.vowel_scale.is_some() || o.cons_scale.is_some() || o.word_scales.is_some() || dur_jitter > 0.0 {
            // plan once at the natural rate to read each segment's duration, scale it, plan again
            let probe = plan_utterance(&segs, &PlanOptions { body: o.plan_body(), t0: 0.0, f0: Some(o.f0), accent: o.accent, ..Default::default() });
            if probe.segments.len() == segs.len() {
                let mut word = 0usize;
                let mut last_word = 0usize;
                for (sg, p) in segs.iter_mut().zip(&probe.segments) {
                    last_word = word;
                    let natural = p.t1 - p.t0;
                    if list {
                        listing.push(serde_json::json!({"ipa": sg.ipa, "dur": natural, "kind": p.kind, "word": word_base + word, "nasal": sg.nasalized == Some(true), "stress": sg.stress}));
                    }
                    if sg.ipa != "_" {
                        let k = if p.kind == "vowel" { o.vowel_scale.unwrap_or(1.0) } else { o.cons_scale.unwrap_or(1.0) };
                        let w = o.word_scales.as_ref().and_then(|v| v.get(word_base + word)).copied().unwrap_or(1.0);
                        let jit = match rng.as_mut() {
                            Some(r) if dur_jitter > 0.0 => (dur_jitter * r.normal()).exp(),
                            _ => 1.0,
                        };
                        sg.dur = Some(natural * k * w * jit);
                    }
                    if sg.word_end == Some(true) {
                        word += 1;
                    }
                }
                // words continue across utterances: the next one starts after this one's last word
                word_base += last_word + 1;
            } else {
                eprintln!("warning: {} planned segments for {} input segments (a diphthong?): duration scales skipped", probe.segments.len(), segs.len());
            }
        }
        let mut plan = plan_utterance(&segs, &PlanOptions { body: o.plan_body(), t0, f0: Some(o.f0), rate: o.rate, accent: o.accent, ..Default::default() });
        {
            // the timeline, with nasality and word index per planned segment. The planner splits diphthongs (aɪ -> a ɪ,
            // oʊ -> o u), so planned segments map to input segments in order, a diphthong taking up to as many planned
            // vowels as it has vowel letters; if that does not account for every planned segment, no word index.
            let owner = segment_owners(&segs, &plan.segments);
            let utt_base = timeline.iter().filter_map(|v| v.get("word").and_then(|x| x.as_u64())).max().map_or(0, |m| m as usize + 1);
            let mut word_of_input = Vec::with_capacity(segs.len());
            let mut w = 0usize;
            for sg in &segs {
                word_of_input.push(w);
                if sg.word_end == Some(true) {
                    w += 1;
                }
            }
            for (k, ps) in plan.segments.iter().enumerate() {
                let (nasal, word) = match &owner {
                    Some(o) => (segs[o[k]].nasalized == Some(true), Some(utt_base + word_of_input[o[k]])),
                    None => (false, None),
                };
                timeline.push(serde_json::json!({"ipa": ps.ipa, "t0": ps.t0, "t1": ps.t1, "kind": ps.kind, "stress": ps.stress, "nasal": nasal, "word": word}));
            }
        }
        let velum = Label::new("velum");
        let nasal_t0: Vec<f64> = plan.gestures.iter().filter(|g| g.label == Some(velum) && g.targets.get(ArticKey::Velum).is_some_and(|x| (x - 0.3).abs() < 1e-9)).map(|g| g.t0).collect();
        for g in plan.gestures.iter_mut() {
            if g.label == Some(velum) {
                if let Some(x) = g.targets.get(ArticKey::Velum) {
                    // the planner's nasal-vowel port is exactly 0.3; its nasal-consonant ports differ
                    if (x - 0.3).abs() < 1e-9 {
                        if let Some(p) = o.nasal_port {
                            g.targets.set(ArticKey::Velum, p);
                        }
                    } else if let Some(p) = o.cons_port {
                        g.targets.set(ArticKey::Velum, p);
                    }
                }
            }
        }
        if let Some(d) = &o.deltas {
            for g in plan.gestures.iter_mut() {
                for (vowel, arts) in d {
                    // a key written with a combining tilde (ɑ̃) applies to nasalised vowels only; a plain key to oral ones
                    // (and to nasalised ones when no tilde key exists for that vowel)
                    let nasal_key = vowel.contains('\u{0303}');
                    let base = vowel.replace('\u{0303}', "");
                    let g_is_nasal = nasal_t0.iter().any(|t| (t - g.t0).abs() < 1e-9);
                    let has_nasal_key = d.contains_key(&format!("{base}\u{0303}"));
                    let applies = if nasal_key { g_is_nasal } else { !(g_is_nasal && has_nasal_key) };
                    if g.label == Some(Label::new(&base)) && applies {
                        for (name, x) in arts.as_object().into_iter().flatten() {
                            if let (Some(key), Some(dx)) = (ArticKey::from_name(name), x.as_f64()) {
                                if let Some(v) = g.targets.get(key) {
                                    g.targets.set(key, v + dx);
                                }
                            }
                        }
                    }
                }
            }
        }
        if let (Some(j), Some(r)) = (o.jitter, rng.as_mut()) {
            if j.target_sigma > 0.0 {
                // noise on every articulator target a gesture sets (source channels untouched)
                for g in plan.gestures.iter_mut() {
                    for key in ArticKey::ALL {
                        if let Some(v) = g.targets.get(key) {
                            g.targets.set(key, v + j.target_sigma * r.normal());
                        }
                    }
                }
            }
        }
        if let Some(k) = o.speed {
            // articulator speed multiplier on every gesture (the planner leaves it unset: 1x)
            for g in plan.gestures.iter_mut() {
                g.speed = Some(g.speed.unwrap_or(1.0) * k);
            }
        }
        gestures.extend_from_slice(&plan.gestures);
        t0 = plan.end + 0.35;
    }
    Planned { gestures, end: t0, listing, segments: timeline }
}

/// Which input segment each planned segment comes from (in order; a diphthong may become several planned vowels), or
/// None when the planned timeline cannot be matched that way.
fn segment_owners(segs: &[chimera::phonetics::Segment], planned: &[chimera::phonetics::PlannedSegment]) -> Option<Vec<usize>> {
    const VOWELS: &str = "aeiouyɑɐɒæɛɜəɪɔʊʌʏøœɤɯɨʉɵɘɞɶɚɝ";
    if planned.len() == segs.len() {
        return Some((0..segs.len()).collect());
    }
    let n_vowels = |s: &str| s.chars().filter(|c| VOWELS.contains(*c)).count();
    let mut owner = Vec::with_capacity(planned.len());
    let mut p = 0usize;
    for (i, sg) in segs.iter().enumerate() {
        if p >= planned.len() {
            return None;
        }
        owner.push(i);
        p += 1;
        let extra = n_vowels(&sg.ipa).saturating_sub(1);
        // the next input segment's first planned segment must stay with it: only take extra planned vowels while
        // enough planned segments remain for the inputs after this one
        for _ in 0..extra {
            if p < planned.len() && planned[p].kind == "vowel" && planned.len() - p > segs.len() - i - 1 {
                owner.push(i);
                p += 1;
            }
        }
    }
    (p == planned.len()).then_some(owner)
}
