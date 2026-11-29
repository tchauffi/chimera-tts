//! Re-plan dump_speech jobs (no audio) and print each job's planned segment timeline as JSON lines.
//!
//! usage: plan_segments <jobs.jsonl>   ->  stdout: {"name": ..., "end": ..., "segments": [{"ipa","t0","t1","kind","stress","nasal","word"}, ...]}
//! Planning is deterministic given the job's params (jitter included), so this matches what dump_speech rendered.

use chimera_export::{PlanOpts, plan_ipa};
use std::io::BufRead;

fn main() {
    let path = std::env::args().nth(1).expect("usage: plan_segments <jobs.jsonl>");
    for line in std::io::BufReader::new(std::fs::File::open(path).unwrap()).lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let job: serde_json::Value = serde_json::from_str(&line).unwrap();
        let plan = plan_ipa(job["ipa"].as_str().unwrap(), &PlanOpts::from_json(&job["params"]), false);
        println!("{}", serde_json::json!({"name": job["name"], "end": plan.end, "segments": plan.segments}));
    }
}
