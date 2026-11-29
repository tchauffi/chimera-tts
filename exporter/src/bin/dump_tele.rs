//! Render planned speech with the original CHIMERA voice and dump its visual telemetry at video frame rate.
//!
//! usage: dump_tele <jobs.jsonl> <out_dir> [fps]          (fps default 30)
//! jobs.jsonl: as dump_speech ({"name", "ipa", "params"}). Writes <out_dir>/<name>.f32 (audio, float32 LE, 48 kHz) and
//! <out_dir>/<name>.tele (float64 LE: one flat telemetry block per video frame, `VoiceTelemetry::write_flat`, the
//! block the UI's worklet posts; every block has the same length; frame k is taken at the end of [k/fps, (k+1)/fps)).
//! The pressure RMS and airflow accumulate over each frame, as the app's ~60 Hz snapshots do.

use chimera::voice::human_voice::{HumanVoice, SourcePatch, TELE_LABELS, VoiceTelemetry};
use chimera_export::{PlanOpts, plan_ipa};
use std::io::BufRead;

const FS: f64 = 48000.0;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (jobs_path, out_dir) = (&a[1], &a[2]);
    let fps: f64 = a.get(3).map_or(30.0, |s| s.parse().unwrap());
    std::fs::create_dir_all(out_dir).unwrap();
    for line in std::io::BufReader::new(std::fs::File::open(jobs_path).unwrap()).lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let job: serde_json::Value = serde_json::from_str(&line).unwrap();
        let name = job["name"].as_str().unwrap();
        let o = PlanOpts::from_json(&job["params"]);
        let plan = plan_ipa(job["ipa"].as_str().unwrap(), &o, false);
        let mut voice = HumanVoice::new(FS, o.body(), 2);
        voice.set_source(&SourcePatch::f0(o.f0));
        voice.schedule(&plan.gestures);
        let total = ((plan.end + 0.3) * FS).round() as usize;
        let mut audio = vec![0f32; total];
        let mut tele = VoiceTelemetry::default();
        let (mut block, mut labels) = (Vec::<f64>::new(), [0u8; TELE_LABELS]);
        let mut out: Vec<u8> = Vec::new();
        let (mut pos, mut k) = (0usize, 0usize);
        while pos < total {
            let end = (((k + 1) as f64 / fps) * FS).round() as usize;
            let end = end.min(total);
            for b in audio[pos..end].chunks_mut(128) {
                voice.render(b);
            }
            pos = end;
            k += 1;
            voice.telemetry(&mut tele);
            tele.write_flat(&mut block, &mut labels);
            out.extend(block.iter().flat_map(|x| x.to_le_bytes()));
        }
        std::fs::write(format!("{out_dir}/{name}.f32"), audio.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        std::fs::write(format!("{out_dir}/{name}.tele"), out).unwrap();
        println!("{name}: {:.2} s, {k} frames of {} values", total as f64 / FS, block.len());
    }
}
