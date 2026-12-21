// SonicDecision TypeScript SDK (sonicdecision-pack/v1).
// Supports noul, choice (2-255), score (2-10), and parallel batch.

export interface Candidate { key: string; text: string; }
export interface ScoreLevel { value: number; text: string; }

export interface ChoiceResult {
  choice: string;
  bestIndex: number;
  probs: Record<string, number>;
  probsList: number[];
  confidence: number;
  margin: number;
  route: string;
  gateSim: number;
  needsEscalation: boolean;
  escalationReason?: string;
}

export interface NoulResult {
  value: boolean;
  probTrue: number;
  probFalse: number;
  confidence: number;
  margin: number;
  route: string;
  gateSim: number;
  needsEscalation: boolean;
  escalationReason?: string;
}

export interface ScoreResult {
  expectedScore: number;
  bestLevel: number;
  bestIndex: number;
  probs: number[];
  levelProbs: Record<string, number>;
  confidence: number;
  margin: number;
  route: string;
  gateSim: number;
  needsEscalation: boolean;
  escalationReason?: string;
}

export type BatchQuestion =
  | { id: string; kind: "noul"; question?: string }
  | { id: string; kind: "choice"; candidates: Candidate[]; selfCenter?: boolean }
  | { id: string; kind: "score"; levels: ScoreLevel[]; selfCenter?: boolean };

export interface EmbedderBackend {
  encode(texts: string[], maxLength?: number): Promise<Float32Array[]>;
}

export interface UnifiedHeadRunner {
  runUnified(sx: Float32Array, muC: Float32Array): Promise<{ q: Float32Array; gateSim: number; routeIdx: number }>;
}

export interface SonicDecisionManifest {
  gateThr: number;
  effectiveTau: number;
  protoSlots: string[];
  singlePassMaxTokens?: number;
  singlePassMaxChars?: number;
  chunkSizeChars?: number;
  chunkStrideChars?: number;
  maxChunks?: number;
}

function chunkText(text: string, chunkSize = 1600, stride = 1200, maxChunks = 64): string[] {
  if (text.length <= chunkSize) return [text];
  const out: string[] = [];
  for (let start = 0; start < text.length && out.length < maxChunks; start += stride) {
    out.push(text.slice(start, start + chunkSize));
    if (start + chunkSize >= text.length) break;
  }
  return out;
}

function l2Normalize(v: Float32Array): Float32Array {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  const n = Math.max(Math.sqrt(s), 1e-8);
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

function dot(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function meanVec(vs: Float32Array[]): Float32Array {
  const out = new Float32Array(vs[0].length);
  for (const v of vs) for (let i = 0; i < v.length; i++) out[i] += v[i] / vs.length;
  return l2Normalize(out);
}

function softmax(logits: number[]): number[] {
  const mx = Math.max(...logits);
  const ex = logits.map((x) => Math.exp(x - mx));
  const sum = ex.reduce((a, b) => a + b, 0);
  return ex.map((e) => e / sum);
}

export class SonicDecisionClient {
  constructor(
    private readonly manifest: SonicDecisionManifest,
    private readonly embedder: EmbedderBackend,
    private readonly headRunner?: UnifiedHeadRunner,
    private readonly escalationThreshold = 0.60
  ) {}

  private async encodeQuery(prompt: string, ce?: Float32Array[]): Promise<Float32Array> {
    const maxTok = this.manifest.singlePassMaxTokens ?? 512;
    const maxChars = this.manifest.singlePassMaxChars ?? 2400;
    if (prompt.length <= maxChars) {
      return l2Normalize((await this.embedder.encode([prompt], maxTok))[0]);
    }
    const chunks = chunkText(
      prompt,
      this.manifest.chunkSizeChars ?? 1600,
      this.manifest.chunkStrideChars ?? 1200,
      this.manifest.maxChunks ?? 64
    );
    const zCh = (await this.embedder.encode(chunks, maxTok)).map(l2Normalize);
    if (ce && zCh.length > 1) {
      const sal = zCh.map((z) => Math.max(...ce.map((c) => dot(z, c))) / 0.05);
      const w = softmax(sal);
      const out = new Float32Array(zCh[0].length);
      for (let m = 0; m < zCh.length; m++) for (let i = 0; i < out.length; i++) out[i] += w[m] * zCh[m][i];
      return l2Normalize(out);
    }
    return meanVec(zCh);
  }

  private async choiceWithEmb(sx: Float32Array, candidates: Candidate[], selfCenter = false): Promise<ChoiceResult> {
    if (candidates.length < 2 || candidates.length > 255) {
      throw new Error(`choice requires 2-255 candidates, got ${candidates.length}`);
    }
    const ce = (await this.embedder.encode(candidates.map((c) => c.text), 128)).map(l2Normalize);
    const mu = meanVec(ce);
    let q = sx, gateSim = -1, route = "zeroshot";
    if (this.headRunner) {
      const r = await this.headRunner.runUnified(sx, mu);
      q = r.q; gateSim = r.gateSim;
      if (gateSim >= this.manifest.gateThr) route = `expert:${this.manifest.protoSlots[r.routeIdx] ?? r.routeIdx}`;
    }
    const raw = ce.map((c) => dot(q, c));
    const mean = raw.reduce((a, b) => a + b, 0) / raw.length;
    const tau = Math.max(this.manifest.effectiveTau, 1e-6);
    const probsList = softmax(raw.map((x) => (selfCenter ? x - mean : x) / tau));
    let bestIndex = 0;
    for (let i = 1; i < probsList.length; i++) if (probsList[i] > probsList[bestIndex]) bestIndex = i;
    const probs: Record<string, number> = {};
    candidates.forEach((c, i) => (probs[c.key] = probsList[i]));
    const sorted = [...probsList].sort((a, b) => a - b);
    const margin = sorted.length >= 2 ? sorted[sorted.length - 1] - sorted[sorted.length - 2] : probsList[bestIndex];
    const reason = probsList[bestIndex] < this.escalationThreshold ? "low_confidence" : margin < 0.08 ? "low_margin" : undefined;
    return { choice: candidates[bestIndex].key, bestIndex, probs, probsList, confidence: probsList[bestIndex], margin, route, gateSim, needsEscalation: !!reason, escalationReason: reason };
  }

  async choice(prompt: string, candidates: Candidate[], selfCenter = false): Promise<ChoiceResult> {
    const ce = (await this.embedder.encode(candidates.map((c) => c.text), 128)).map(l2Normalize);
    const sx = await this.encodeQuery(prompt, ce);
    return this.choiceWithEmb(sx, candidates, selfCenter);
  }

  async noul(context: string, question = ""): Promise<NoulResult> {
    const r = await this.choice(question ? `${question} | ${context}` : context, [
      { key: "True", text: "True / Yes / Valid" },
      { key: "False", text: "False / No / Invalid" },
    ]);
    return { value: r.probs.True >= r.probs.False, probTrue: r.probs.True, probFalse: r.probs.False, confidence: r.confidence, margin: r.margin, route: r.route, gateSim: r.gateSim, needsEscalation: r.needsEscalation, escalationReason: r.escalationReason };
  }

  async score(prompt: string, levels: ScoreLevel[], selfCenter = false): Promise<ScoreResult> {
    if (levels.length < 2 || levels.length > 10) throw new Error(`score requires 2-10 levels, got ${levels.length}`);
    const r = await this.choice(prompt, levels.map((l) => ({ key: String(l.value), text: l.text })), selfCenter);
    const expectedScore = levels.reduce((acc, l, i) => acc + l.value * r.probsList[i], 0);
    return { expectedScore, bestLevel: levels[r.bestIndex].value, bestIndex: r.bestIndex, probs: r.probsList, levelProbs: r.probs, confidence: r.confidence, margin: r.margin, route: r.route, gateSim: r.gateSim, needsEscalation: r.needsEscalation, escalationReason: r.escalationReason };
  }

  async batch(context: string, questions: BatchQuestion[]): Promise<Record<string, NoulResult | ChoiceResult | ScoreResult>> {
    const sx = await this.encodeQuery(context);
    const entries = await Promise.all(
      questions.map(async (q) => {
        if (q.kind === "noul") {
          const r = await this.choiceWithEmb(sx, [{ key: "True", text: "True / Yes / Valid" }, { key: "False", text: "False / No / Invalid" }]);
          return [q.id, { value: r.probs.True >= r.probs.False, probTrue: r.probs.True, probFalse: r.probs.False, confidence: r.confidence, margin: r.margin, route: r.route, gateSim: r.gateSim, needsEscalation: r.needsEscalation, escalationReason: r.escalationReason }] as const;
        }
        if (q.kind === "choice") return [q.id, await this.choiceWithEmb(sx, q.candidates, q.selfCenter)] as const;
        if (q.levels.length < 2 || q.levels.length > 10) throw new Error(`score requires 2-10 levels, got ${q.levels.length}`);
        const r = await this.choiceWithEmb(sx, q.levels.map((l) => ({ key: String(l.value), text: l.text })), q.selfCenter);
        const expectedScore = q.levels.reduce((acc, l, i) => acc + l.value * r.probsList[i], 0);
        return [q.id, { expectedScore, bestLevel: q.levels[r.bestIndex].value, bestIndex: r.bestIndex, probs: r.probsList, levelProbs: r.probs, confidence: r.confidence, margin: r.margin, route: r.route, gateSim: r.gateSim, needsEscalation: r.needsEscalation, escalationReason: r.escalationReason }] as const;
      })
    );
    return Object.fromEntries(entries);
  }
}
