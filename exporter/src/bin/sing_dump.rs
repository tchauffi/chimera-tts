//! Sing one of the engine's demo songs with the original CHIMERA voice, and dump what our torch model needs to sing it
//! with the same timing.
//!
//! usage: sing_dump <song name | score.json> <cmudict.txt (plain text)> <out_dir>
//! score.json (your own song): {"bpm": 112, "lyrics": "one syllable per note ...", "notes": [[midi, beats], ...],
//! "octave_male": -1}  (notes at the female register, as the demo songs; octave_male shifts them for the male voice)
//! Writes <out_dir>/original.f32 (audio, float32 LE, 48 kHz), <out_dir>/original.frames (the realized articulators,
//! float32 [T, 17], one row per 10 ms) and prints JSON: {"segments": [{"ipa","t0","t1","kind","stress"}], "notes":
//! [{"t","midi","beats","text"}], "end", "bpm"}: the song planner's timeline (male body, the song's male octave), as
//! `chimera render song` plans it (t0 0.3 s, vibrato 35 cents).

use chimera::anatomy::human::ArticKey;
use chimera::phonetics::english::EnglishG2P;
use chimera::phonetics::mandarin::MandarinLexicon;
use chimera::phonetics::sing::{SongOptions, SungNote, plan_song};
use chimera::phonetics::songs::DEMO_SONGS;
use chimera::phonetics::syllables::{Lang, lyrics_in};
use chimera::voice::human_voice::{HumanVoice, SourcePatch};
use chimera_export::PlanOpts;

const FS: f64 = 48000.0;
const HOP: usize = 480;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (name, dict, out_dir) = (&a[1], &a[2], &a[3]);
    std::fs::create_dir_all(out_dir).unwrap();
    // a demo song of the engine, or a score file
    let (bpm, lyrics, raw, octave_male): (f64, String, Vec<[f64; 2]>, f64) = if name.ends_with(".json") {
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(name).unwrap()).unwrap();
        let notes = j["notes"].as_array().expect("notes").iter().map(|n| [n[0].as_f64().unwrap(), n[1].as_f64().unwrap()]).collect();
        (j["bpm"].as_f64().expect("bpm"), j["lyrics"].as_str().expect("lyrics").to_string(), notes, j["octave_male"].as_f64().unwrap_or(-1.0))
    } else {
        let s = DEMO_SONGS.iter().find(|s| s.name == name).expect("no such demo song");
        (s.bpm, s.lyrics.to_string(), s.notes.to_vec(), s.octave.male)
    };
    let mut g = EnglishG2P::new();
    g.load_dict(&std::fs::read_to_string(dict).unwrap());
    let syl = lyrics_in(&lyrics, &g, &MandarinLexicon::new(), Lang::En);
    let shift = octave_male * 12.0;
    let notes: Vec<SungNote> = raw
        .iter()
        .enumerate()
        .map(|(i, n)| SungNote { midi: n[0] + shift, beats: n[1], syl: syl[i % syl.len()].clone() })
        .collect();
    let o = PlanOpts::from_json(&serde_json::json!({}));
    let plan = plan_song(&notes, &SongOptions { body: o.plan_body(), bpm, t0: 0.3, vibrato: 35.0, ..Default::default() });

    // the original voice, as `chimera render song` sets it up
    let mut v = HumanVoice::new(FS, o.body(), 2);
    v.set_source(&SourcePatch {
        f0: Some(440.0 * 2f64.powf((notes[0].midi - 69.0) / 12.0)),
        voiced: Some(true),
        pressure: Some(9.0),
        tension: Some(0.55),
        ..Default::default()
    });
    v.schedule(&plan.gestures);
    let total = ((plan.end + 0.4) * FS).round() as usize;
    let mut audio = vec![0f32; total];
    let mut frames: Vec<f32> = Vec::new();
    let mut pos = 0;
    while pos < total {
        let end = (pos + HOP).min(total);
        for block in audio[pos..end].chunks_mut(128) {
            v.render(block);
        }
        pos = end;
        for k in ArticKey::ALL {
            frames.push(v.artic.x.get(k) as f32);
        }
    }
    std::fs::write(format!("{out_dir}/original.f32"), audio.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    std::fs::write(format!("{out_dir}/original.frames"), frames.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();

    let beat = 60.0 / bpm;
    let mut t = 0.3;
    let notes_json: Vec<_> = notes
        .iter()
        .map(|n| {
            let j = serde_json::json!({"t": t, "midi": n.midi, "beats": n.beats, "text": n.syl.text});
            t += n.beats * beat;
            j
        })
        .collect();
    let segs: Vec<_> = plan
        .segments
        .iter()
        .map(|s| serde_json::json!({"ipa": s.ipa, "t0": s.t0, "t1": s.t1, "kind": s.kind, "stress": s.stress}))
        .collect();
    println!("{}", serde_json::json!({"segments": segs, "notes": notes_json, "end": plan.end, "bpm": bpm}));
}
