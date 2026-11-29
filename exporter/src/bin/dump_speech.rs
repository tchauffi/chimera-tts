//! Render planned speech with the FDTD voice and dump, every 10 ms, what the differentiable renderer needs to learn from.
//!
//! usage: dump_speech <jobs.jsonl> <out_dir>
//! jobs.jsonl: one job per line, {"name": "...", "ipa": "...", "params": {<speak --params keys>, "jitter": {...}}}
//! Writes <out_dir>/<name>.f32 (audio, float32 LE, 48 kHz) and <out_dir>/<name>.frames (float32 LE, [T, C] row-major,
//! one row per 10 ms, sampled at the end of each 10 ms block), and <out_dir>/columns.json (the C column names).
//! Columns: voice clock; the commanded blend of all 22 controls (value, weight, speed); the realized articulators and
//! their effective (blended) targets; glottis and breath state; the tube areas, their minima and lengths; the velum port.

use chimera::anatomy::human::ArticKey;
use chimera::control::score::{Blended, ControlKey, GestureScore, N_CONTROL};
use chimera::voice::human_voice::{HumanVoice, SourcePatch};
use chimera_export::{PlanOpts, plan_ipa};
use std::io::BufRead;

const FS: f64 = 48000.0;
const HOP: usize = 480; // 10 ms

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (jobs_path, out_dir) = (&a[1], &a[2]);
    std::fs::create_dir_all(out_dir).unwrap();
    let mut wrote_columns = false;
    let mut first_cols: Vec<String> = Vec::new();
    for line in std::io::BufReader::new(std::fs::File::open(jobs_path).unwrap()).lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let job: serde_json::Value = serde_json::from_str(&line).unwrap();
        let name = job["name"].as_str().unwrap();
        let ipa = job["ipa"].as_str().unwrap();
        let o = PlanOpts::from_json(&job["params"]);
        let plan = plan_ipa(ipa, &o, false);
        let mut voice = HumanVoice::new(FS, o.body(), 2);
        voice.set_source(&SourcePatch::f0(o.f0));
        voice.schedule(&plan.gestures);
        let mut score = GestureScore::new();
        score.add_all(&plan.gestures);
        let n_ph = voice.airway.n_ph;
        let n_or = voice.airway.n_or;

        let mut cols: Vec<String> = vec!["t".into()];
        for i in 0..N_CONTROL {
            let k = ControlKey::from_index(i).name();
            cols.push(format!("cmd_{k}"));
            cols.push(format!("w_{k}"));
            cols.push(format!("spd_{k}"));
        }
        for k in ArticKey::ALL {
            cols.push(format!("x_{}", k.name()));
        }
        for k in ArticKey::ALL {
            cols.push(format!("eff_{}", k.name()));
        }
        for c in ["f0", "abduction", "closure", "effort", "vibrato_depth", "gate", "pressure"] {
            cols.push(format!("src_{c}"));
        }
        for i in 0..n_ph {
            cols.push(format!("ph_area_{i}"));
        }
        for i in 0..n_or {
            cols.push(format!("or_area_{i}"));
        }
        for i in 0..n_ph {
            cols.push(format!("ph_min_{i}"));
        }
        for i in 0..n_or {
            cols.push(format!("or_min_{i}"));
        }
        for c in ["ph_len", "or_len", "velum_port", "teeth_s", "lip_s"] {
            cols.push(c.into());
        }
        if !wrote_columns {
            std::fs::write(format!("{out_dir}/columns.json"), serde_json::to_string(&cols).unwrap()).unwrap();
            first_cols = cols.clone();
            wrote_columns = true;
        } else if cols != first_cols {
            // another body: its tract has other section counts, so other area columns (written per utterance)
            std::fs::write(format!("{out_dir}/{name}.columns.json"), serde_json::to_string(&cols).unwrap()).unwrap();
        }

        let total = ((plan.end + 0.2) * FS).round() as usize;
        let mut audio = vec![0f32; total];
        let mut frames: Vec<f32> = Vec::with_capacity(total / HOP * cols.len());
        let mut blend = [Blended::default(); N_CONTROL];
        let mut pos = 0;
        while pos < total {
            let end = (pos + HOP).min(total);
            for block in audio[pos..end].chunks_mut(128) {
                voice.render(block);
            }
            pos = end;
            let t = voice.clock;
            score.blend_all(t, &mut blend);
            let mut row: Vec<f64> = vec![t];
            for b in blend.iter() {
                row.extend([b.value, b.weight, b.speed]);
            }
            for k in ArticKey::ALL {
                row.push(voice.artic.x.get(k));
            }
            for k in ArticKey::ALL {
                row.push(voice.artic.effective.get(k));
            }
            let gp = &voice.glottis.params;
            row.extend([gp.f0, gp.abduction, gp.closure, gp.effort, gp.vibrato_depth, voice.gate, voice.source.pressure]);
            row.extend(voice.airway.ph_areas.iter().copied());
            row.extend(voice.airway.or_areas.iter().copied());
            row.extend(voice.airway.ph_min.iter().copied());
            row.extend(voice.airway.or_min.iter().copied());
            let fr = voice.airway.frame.as_ref();
            row.extend([
                voice.airway.ph_len,
                voice.airway.or_len,
                fr.map_or(0.0, |f| f.velum_port),
                fr.map_or(0.0, |f| f.teeth_s),
                fr.map_or(0.0, |f| f.lip_s),
            ]);
            assert_eq!(row.len(), cols.len());
            frames.extend(row.iter().map(|&x| x as f32));
        }
        std::fs::write(format!("{out_dir}/{name}.f32"), audio.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        std::fs::write(format!("{out_dir}/{name}.frames"), frames.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
}
