//! SonicDecision Rust SDK (`sonicdecision-pack/v1`).
//! Supports `noul`, `choice` (2-255), `score` (2-10), and shared-context `batch`.

use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Candidate {
    pub key: String,
    pub text: String,
}

#[derive(Clone, Debug)]
pub struct ScoreLevel {
    pub value: f64,
    pub text: String,
}

#[derive(Clone, Debug)]
pub struct ChoiceResult {
    pub choice: String,
    pub best_index: usize,
    pub probs: Vec<f64>,
    pub confidence: f64,
    pub margin: f64,
    pub route: String,
    pub gate_sim: f64,
    pub needs_escalation: bool,
}

#[derive(Clone, Debug)]
pub struct NoulResult {
    pub value: bool,
    pub prob_true: f64,
    pub prob_false: f64,
    pub confidence: f64,
    pub margin: f64,
    pub route: String,
    pub gate_sim: f64,
    pub needs_escalation: bool,
}

#[derive(Clone, Debug)]
pub struct ScoreResult {
    pub expected_score: f64,
    pub best_level: f64,
    pub best_index: usize,
    pub probs: Vec<f64>,
    pub confidence: f64,
    pub margin: f64,
    pub route: String,
    pub gate_sim: f64,
    pub needs_escalation: bool,
}

pub enum BatchQuestion {
    Noul { id: String },
    Choice { id: String, candidates: Vec<Candidate>, self_center: bool },
    Score { id: String, levels: Vec<ScoreLevel>, self_center: bool },
}

pub enum BatchResult {
    Noul(NoulResult),
    Choice(ChoiceResult),
    Score(ScoreResult),
}

pub trait Embedder {
    fn encode(&self, texts: &[&str], max_length: usize) -> Result<Vec<Vec<f32>>, String>;
}

pub trait UnifiedHeadRunner {
    fn run_unified(&self, sx: &[f32], mu_c: &[f32]) -> Result<(Vec<f32>, f64, usize), String>;
}

pub struct SonicDecisionClient<'a, E: Embedder, H: UnifiedHeadRunner> {
    pub embedder: &'a E,
    pub head_runner: Option<&'a H>,
    pub gate_thr: f64,
    pub effective_tau: f64,
    pub escalation_threshold: f64,
    pub single_pass_max_tokens: usize,
    pub chunk_size_chars: usize,
    pub chunk_stride_chars: usize,
    pub max_chunks: usize,
    pub proto_slots: Vec<String>,
}

fn chunk_text(text: &str, chunk_size: usize, stride: usize, max_chunks: usize) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    if chars.len() <= chunk_size || chunk_size == 0 || stride == 0 {
        return vec![text];
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < chars.len() && out.len() < max_chunks {
        let end = (start + chunk_size).min(chars.len());
        let b0 = chars[start].0;
        let b1 = if end < chars.len() { chars[end].0 } else { text.len() };
        out.push(&text[b0..b1]);
        if end >= chars.len() { break; }
        start += stride;
    }
    out
}

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt().max(1e-8);
    v.iter().map(|x| (*x as f64 / n) as f32).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (*x as f64) * (*y as f64)).sum()
}

fn mean_vec(vs: &[Vec<f32>]) -> Vec<f32> {
    let d = vs[0].len();
    let mut out = vec![0.0f32; d];
    for v in vs {
        for i in 0..d { out[i] += v[i] / (vs.len() as f32); }
    }
    l2_normalize(&out)
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = logits.iter().map(|x| (x - mx).exp()).collect();
    let s: f64 = ex.iter().sum();
    ex.into_iter().map(|e| e / s).collect()
}

impl<'a, E: Embedder, H: UnifiedHeadRunner> SonicDecisionClient<'a, E, H> {
    fn choice_with_emb(&self, sx: &[f32], candidates: &[Candidate], self_center: bool) -> Result<ChoiceResult, String> {
        if !(2..=255).contains(&candidates.len()) {
            return Err(format!("choice requires 2-255 candidates, got {}", candidates.len()));
        }
        let texts: Vec<&str> = candidates.iter().map(|c| c.text.as_str()).collect();
        let ce: Vec<Vec<f32>> = self.embedder.encode(&texts, 128)?.into_iter().map(|v| l2_normalize(&v)).collect();
        let mu = mean_vec(&ce);
        let (q, gate_sim, route) = if let Some(hr) = self.head_runner {
            let (q, gs, idx) = hr.run_unified(sx, &mu)?;
            let r = if gs >= self.gate_thr {
                format!("expert:{}", self.proto_slots.get(idx).cloned().unwrap_or_else(|| idx.to_string()))
            } else { "zeroshot".to_string() };
            (q, gs, r)
        } else { (sx.to_vec(), -1.0, "zeroshot".to_string()) };

        let raw: Vec<f64> = ce.iter().map(|c| dot(&q, c)).collect();
        let mean = raw.iter().sum::<f64>() / (raw.len() as f64);
        let tau = self.effective_tau.max(1e-6);
        let scaled: Vec<f64> = raw.iter().map(|x| (if self_center { x - mean } else { *x }) / tau).collect();
        let probs = softmax(&scaled);
        let (best_index, &confidence) = probs.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
        let mut sorted = probs.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let margin = if sorted.len() >= 2 { sorted[sorted.len() - 1] - sorted[sorted.len() - 2] } else { confidence };
        Ok(ChoiceResult {
            choice: candidates[best_index].key.clone(),
            best_index,
            probs,
            confidence,
            margin,
            route,
            gate_sim,
            needs_escalation: confidence < self.escalation_threshold || margin < 0.08,
        })
    }

    fn encode_query(&self, prompt: &str, ce: Option<&[Vec<f32>]>) -> Result<Vec<f32>, String> {
        let max_tok = if self.single_pass_max_tokens > 0 { self.single_pass_max_tokens } else { 512 };
        let csz = if self.chunk_size_chars > 0 { self.chunk_size_chars } else { 1600 };
        let cst = if self.chunk_stride_chars > 0 { self.chunk_stride_chars } else { 1200 };
        let mch = if self.max_chunks > 0 { self.max_chunks } else { 64 };
        let chunks = chunk_text(prompt, csz, cst, mch);
        let z_ch: Vec<Vec<f32>> = self.embedder.encode(&chunks, max_tok)?.into_iter().map(|v| l2_normalize(&v)).collect();
        if let Some(cands) = ce {
            if z_ch.len() > 1 {
                let sal: Vec<f64> = z_ch.iter().map(|z| cands.iter().map(|c| dot(z, c)).fold(f64::NEG_INFINITY, f64::max) / 0.05).collect();
                let w = softmax(&sal);
                let mut out = vec![0.0f32; z_ch[0].len()];
                for (m, z) in z_ch.iter().enumerate() {
                    for i in 0..out.len() { out[i] += (w[m] as f32) * z[i]; }
                }
                return Ok(l2_normalize(&out));
            }
        }
        Ok(mean_vec(&z_ch))
    }

    pub fn choice(&self, prompt: &str, candidates: &[Candidate], self_center: bool) -> Result<ChoiceResult, String> {
        let texts: Vec<&str> = candidates.iter().map(|c| c.text.as_str()).collect();
        let ce: Vec<Vec<f32>> = self.embedder.encode(&texts, 128)?.into_iter().map(|v| l2_normalize(&v)).collect();
        let sx = self.encode_query(prompt, Some(&ce))?;
        self.choice_with_emb(&sx, candidates, self_center)
    }

    pub fn noul(&self, context: &str, question: &str) -> Result<NoulResult, String> {
        let prompt = if question.is_empty() { context.to_string() } else { format!("{} | {}", question, context) };
        let r = self.choice(&prompt, &[
            Candidate { key: "True".into(), text: "True / Yes / Valid".into() },
            Candidate { key: "False".into(), text: "False / No / Invalid".into() },
        ], false)?;
        Ok(NoulResult { value: r.probs[0] >= r.probs[1], prob_true: r.probs[0], prob_false: r.probs[1], confidence: r.confidence, margin: r.margin, route: r.route, gate_sim: r.gate_sim, needs_escalation: r.needs_escalation })
    }

    pub fn score(&self, prompt: &str, levels: &[ScoreLevel], self_center: bool) -> Result<ScoreResult, String> {
        if !(2..=10).contains(&levels.len()) {
            return Err(format!("score requires 2-10 levels, got {}", levels.len()));
        }
        let cands: Vec<Candidate> = levels.iter().map(|l| Candidate { key: l.value.to_string(), text: l.text.clone() }).collect();
        let r = self.choice(prompt, &cands, self_center)?;
        let expected_score = levels.iter().zip(r.probs.iter()).map(|(l, p)| l.value * p).sum();
        Ok(ScoreResult { expected_score, best_level: levels[r.best_index].value, best_index: r.best_index, probs: r.probs, confidence: r.confidence, margin: r.margin, route: r.route, gate_sim: r.gate_sim, needs_escalation: r.needs_escalation })
    }

    pub fn batch(&self, context: &str, questions: &[BatchQuestion]) -> Result<HashMap<String, BatchResult>, String> {
        let sx = self.encode_query(context, None)?;
        let mut out = HashMap::new();
        for q in questions {
            match q {
                BatchQuestion::Noul { id } => {
                    let r = self.choice_with_emb(&sx, &[
                        Candidate { key: "True".into(), text: "True / Yes / Valid".into() },
                        Candidate { key: "False".into(), text: "False / No / Invalid".into() },
                    ], false)?;
                    out.insert(id.clone(), BatchResult::Noul(NoulResult { value: r.probs[0] >= r.probs[1], prob_true: r.probs[0], prob_false: r.probs[1], confidence: r.confidence, margin: r.margin, route: r.route, gate_sim: r.gate_sim, needs_escalation: r.needs_escalation }));
                }
                BatchQuestion::Choice { id, candidates, self_center } => {
                    out.insert(id.clone(), BatchResult::Choice(self.choice_with_emb(&sx, candidates, *self_center)?));
                }
                BatchQuestion::Score { id, levels, self_center } => {
                    if !(2..=10).contains(&levels.len()) { return Err(format!("score requires 2-10 levels, got {}", levels.len())); }
                    let cands: Vec<Candidate> = levels.iter().map(|l| Candidate { key: l.value.to_string(), text: l.text.clone() }).collect();
                    let r = self.choice_with_emb(&sx, &cands, *self_center)?;
                    let expected_score = levels.iter().zip(r.probs.iter()).map(|(l, p)| l.value * p).sum();
                    out.insert(id.clone(), BatchResult::Score(ScoreResult { expected_score, best_level: levels[r.best_index].value, best_index: r.best_index, probs: r.probs, confidence: r.confidence, margin: r.margin, route: r.route, gate_sim: r.gate_sim, needs_escalation: r.needs_escalation }));
                }
            }
        }
        Ok(out)
    }
}
