// Package sonicdecision implements the Go SDK for sonicdecision-pack/v1.
//
// Core primitives:
//   - Noul   : True/False boolean gating with calibrated probability & confidence
//   - Choice : 2-255 candidates returning full probability distribution & best index
//   - Score  : 2-10 ordinal levels returning expected score & per-level probabilities
//   - Batch  : Parallel evaluation of multiple questions sharing one encoded context
package sonicdecision

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync"
)

type Candidate struct {
	Key  string
	Text string
}

type ScoreLevel struct {
	Value float64
	Text  string
}

type ChoiceResult struct {
	Choice           string             `json:"choice"`
	BestIndex        int                `json:"best_index"`
	Probs            map[string]float64 `json:"probs"`
	ProbsList        []float64          `json:"probs_list"`
	Confidence       float64            `json:"confidence"`
	Margin           float64            `json:"margin"`
	Route            string             `json:"route"`
	GateSim          float64            `json:"gate_sim"`
	NeedsEscalation  bool               `json:"needs_escalation"`
	EscalationReason string             `json:"escalation_reason,omitempty"`
}

type NoulResult struct {
	Value            bool    `json:"value"`
	ProbTrue         float64 `json:"prob_true"`
	ProbFalse        float64 `json:"prob_false"`
	Confidence       float64 `json:"confidence"`
	Margin           float64 `json:"margin"`
	Route            string  `json:"route"`
	GateSim          float64 `json:"gate_sim"`
	NeedsEscalation  bool    `json:"needs_escalation"`
	EscalationReason string  `json:"escalation_reason,omitempty"`
}

type ScoreResult struct {
	ExpectedScore    float64            `json:"expected_score"`
	BestLevel        float64            `json:"best_level"`
	BestIndex        int                `json:"best_index"`
	Probs            []float64          `json:"probs"`
	LevelProbs       map[string]float64 `json:"level_probs"`
	Confidence       float64            `json:"confidence"`
	Margin           float64            `json:"margin"`
	Route            string             `json:"route"`
	GateSim          float64            `json:"gate_sim"`
	NeedsEscalation  bool               `json:"needs_escalation"`
	EscalationReason string             `json:"escalation_reason,omitempty"`
}

type BatchQuestion struct {
	ID         string
	Kind       string // "noul" | "choice" | "score"
	Question   string
	Candidates []Candidate
	Levels     []ScoreLevel
	SelfCenter bool
}

type BatchItemResult struct {
	Choice *ChoiceResult `json:"choice,omitempty"`
	Noul   *NoulResult   `json:"noul,omitempty"`
	Score  *ScoreResult  `json:"score,omitempty"`
	Err    error         `json:"-"`
}

type Embedder interface {
	Encode(texts []string, maxLength int) ([][]float32, error)
}

type UnifiedHeadRunner interface {
	RunUnified(sx, muC []float32) (q []float32, gateSim float64, routeIdx int, err error)
}

type Manifest struct {
	Schema       string `json:"schema"`
	ModelID      string `json:"model_id"`
	Version      string `json:"version"`
	EmbeddingDim int    `json:"embedding_dim"`
	Routing      struct {
		GateThr    float64  `json:"gate_thr"`
		ProtoNames []string `json:"proto_names"`
		ProtoSlots []string `json:"proto_slots"`
	} `json:"routing"`
	Calibration struct {
		EffectiveTau float64 `json:"effective_tau"`
	} `json:"calibration"`
	LongContext struct {
		SinglePassMaxChars int `json:"single_pass_max_chars"`
		ChunkSizeChars     int `json:"chunk_size_chars"`
		ChunkStrideChars   int `json:"chunk_stride_chars"`
		MaxChunks          int `json:"max_chunks"`
	} `json:"long_context"`
}

type Client struct {
	Manifest            Manifest
	Embedder            Embedder
	HeadRunner          UnifiedHeadRunner
	TrainProtos         [][]float32
	EscalationThreshold float64
}

func LoadManifest(packDir string) (Manifest, error) {
	var m Manifest
	b, err := os.ReadFile(filepath.Join(packDir, "manifest.json"))
	if err != nil {
		return m, err
	}
	err = json.Unmarshal(b, &m)
	return m, err
}

func (c *Client) Choice(prompt string, candidates []Candidate, selfCenter bool) (*ChoiceResult, error) {
	sx, err := c.encodeQuery(prompt)
	if err != nil {
		return nil, err
	}
	return c.choiceWithEmb(sx, candidates, selfCenter)
}

func (c *Client) choiceWithEmb(sx []float32, candidates []Candidate, selfCenter bool) (*ChoiceResult, error) {
	if len(candidates) < 2 || len(candidates) > 255 {
		return nil, fmt.Errorf("sonicdecision: choice requires 2-255 candidates, got %d", len(candidates))
	}
	texts := make([]string, len(candidates))
	for i, cand := range candidates {
		texts[i] = cand.Text
	}
	ce, err := c.Embedder.Encode(texts, 128)
	if err != nil {
		return nil, err
	}
	for i := range ce {
		ce[i] = l2Normalize(ce[i])
	}

	mu := meanVec(ce)
	q := sx
	msim := -1.0
	route := "zeroshot"
	if c.HeadRunner != nil {
		var ridx int
		q, msim, ridx, err = c.HeadRunner.RunUnified(sx, mu)
		if err != nil {
			return nil, err
		}
		if msim >= c.Manifest.Routing.GateThr {
			slots := c.Manifest.Routing.ProtoSlots
			if len(slots) == 0 {
				slots = c.Manifest.Routing.ProtoNames
			}
			if ridx >= 0 && ridx < len(slots) {
				route = "expert:" + slots[ridx]
			}
		}
	} else {
		for _, p := range c.TrainProtos {
			if s := dot(mu, p); s > msim {
				msim = s
			}
		}
	}

	tau := c.Manifest.Calibration.EffectiveTau
	if tau <= 0 {
		tau = 0.06325
	}
	logits := make([]float64, len(ce))
	meanLogit := 0.0
	for i, v := range ce {
		logits[i] = dot(q, v)
		meanLogit += logits[i]
	}
	meanLogit /= float64(len(logits))
	for i := range logits {
		if selfCenter {
			logits[i] -= meanLogit
		}
		logits[i] /= tau
	}

	p := softmax(logits)
	idx := 0
	for i := 1; i < len(p); i++ {
		if p[i] > p[idx] {
			idx = i
		}
	}
	probs := make(map[string]float64, len(candidates))
	for i, cand := range candidates {
		probs[cand.Key] = p[i]
	}
	sortedP := append([]float64(nil), p...)
	sort.Float64s(sortedP)
	margin := p[idx]
	if len(sortedP) >= 2 {
		margin = sortedP[len(sortedP)-1] - sortedP[len(sortedP)-2]
	}
	escThr := c.EscalationThreshold
	if escThr <= 0 {
		escThr = 0.60
	}
	reason := ""
	if p[idx] < escThr {
		reason = "low_confidence"
	} else if margin < 0.08 {
		reason = "low_margin"
	}
	return &ChoiceResult{
		Choice:           candidates[idx].Key,
		BestIndex:        idx,
		Probs:            probs,
		ProbsList:        p,
		Confidence:       p[idx],
		Margin:           margin,
		Route:            route,
		GateSim:          msim,
		NeedsEscalation:  reason != "",
		EscalationReason: reason,
	}, nil
}

func (c *Client) Noul(context, question string) (*NoulResult, error) {
	prompt := context
	if question != "" {
		prompt = question + " | " + context
	}
	res, err := c.Choice(prompt, []Candidate{
		{Key: "True", Text: "True / Yes / Valid"},
		{Key: "False", Text: "False / No / Invalid"},
	}, false)
	if err != nil {
		return nil, err
	}
	return &NoulResult{
		Value:            res.Probs["True"] >= res.Probs["False"],
		ProbTrue:         res.Probs["True"],
		ProbFalse:        res.Probs["False"],
		Confidence:       res.Confidence,
		Margin:           res.Margin,
		Route:            res.Route,
		GateSim:          res.GateSim,
		NeedsEscalation:  res.NeedsEscalation,
		EscalationReason: res.EscalationReason,
	}, nil
}

func (c *Client) Score(prompt string, levels []ScoreLevel, selfCenter bool) (*ScoreResult, error) {
	if len(levels) < 2 || len(levels) > 10 {
		return nil, fmt.Errorf("sonicdecision: score requires 2-10 levels, got %d", len(levels))
	}
	cands := make([]Candidate, len(levels))
	for i, l := range levels {
		cands[i] = Candidate{Key: fmt.Sprintf("%g", l.Value), Text: l.Text}
	}
	res, err := c.Choice(prompt, cands, selfCenter)
	if err != nil {
		return nil, err
	}
	expScore := 0.0
	for i, l := range levels {
		expScore += l.Value * res.ProbsList[i]
	}
	return &ScoreResult{
		ExpectedScore:    expScore,
		BestLevel:        levels[res.BestIndex].Value,
		BestIndex:        res.BestIndex,
		Probs:            res.ProbsList,
		LevelProbs:       res.Probs,
		Confidence:       res.Confidence,
		Margin:           res.Margin,
		Route:            res.Route,
		GateSim:          res.GateSim,
		NeedsEscalation:  res.NeedsEscalation,
		EscalationReason: res.EscalationReason,
	}, nil
}

// Batch encodes the shared context once and evaluates all questions concurrently.
func (c *Client) Batch(context string, questions []BatchQuestion) (map[string]BatchItemResult, error) {
	sx, err := c.encodeQuery(context)
	if err != nil {
		return nil, err
	}
	out := make(map[string]BatchItemResult, len(questions))
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, q := range questions {
		q := q
		wg.Add(1)
		go func() {
			defer wg.Done()
			var item BatchItemResult
			switch q.Kind {
			case "noul":
				r, e := c.choiceWithEmb(sx, []Candidate{
					{Key: "True", Text: "True / Yes / Valid"},
					{Key: "False", Text: "False / No / Invalid"},
				}, false)
				if e != nil {
					item.Err = e
				} else {
					item.Noul = &NoulResult{
						Value:            r.Probs["True"] >= r.Probs["False"],
						ProbTrue:         r.Probs["True"],
						ProbFalse:        r.Probs["False"],
						Confidence:       r.Confidence,
						Route:            r.Route,
						GateSim:          r.GateSim,
						NeedsEscalation:  r.NeedsEscalation,
						EscalationReason: r.EscalationReason,
					}
				}
			case "choice":
				item.Choice, item.Err = c.choiceWithEmb(sx, q.Candidates, q.SelfCenter)
			case "score":
				if len(q.Levels) < 2 || len(q.Levels) > 10 {
					item.Err = fmt.Errorf("sonicdecision: score requires 2-10 levels, got %d", len(q.Levels))
					break
				}
				cands := make([]Candidate, len(q.Levels))
				for i, l := range q.Levels {
					cands[i] = Candidate{Key: fmt.Sprintf("%g", l.Value), Text: l.Text}
				}
				r, e := c.choiceWithEmb(sx, cands, q.SelfCenter)
				if e != nil {
					item.Err = e
				} else {
					exp := 0.0
					for i, l := range q.Levels {
						exp += l.Value * r.ProbsList[i]
					}
					item.Score = &ScoreResult{
						ExpectedScore:    exp,
						BestLevel:        q.Levels[r.BestIndex].Value,
						BestIndex:        r.BestIndex,
						Probs:            r.ProbsList,
						LevelProbs:       r.Probs,
						Confidence:       r.Confidence,
						Route:            r.Route,
						GateSim:          r.GateSim,
						NeedsEscalation:  r.NeedsEscalation,
						EscalationReason: r.EscalationReason,
					}
				}
			default:
				item.Err = fmt.Errorf("sonicdecision: unknown batch kind %q", q.Kind)
			}
			mu.Lock()
			out[q.ID] = item
			mu.Unlock()
		}()
	}
	wg.Wait()
	return out, nil
}

func (c *Client) encodeQuery(prompt string) ([]float32, error) {
	maxSingle := c.Manifest.LongContext.SinglePassMaxChars
	if maxSingle <= 0 {
		maxSingle = 2400
	}
	if len(prompt) <= maxSingle {
		es, err := c.Embedder.Encode([]string{prompt}, 512)
		if err != nil {
			return nil, err
		}
		return l2Normalize(es[0]), nil
	}
	size, stride, maxC := c.Manifest.LongContext.ChunkSizeChars, c.Manifest.LongContext.ChunkStrideChars, c.Manifest.LongContext.MaxChunks
	if size <= 0 {
		size = 1200
	}
	if stride <= 0 {
		stride = 800
	}
	if maxC <= 0 {
		maxC = 12
	}
	var chunks []string
	for start := 0; start < len(prompt) && len(chunks) < maxC; start += stride {
		end := start + size
		if end > len(prompt) {
			end = len(prompt)
		}
		chunks = append(chunks, prompt[start:end])
		if end == len(prompt) {
			break
		}
	}
	es, err := c.Embedder.Encode(chunks, 512)
	if err != nil {
		return nil, err
	}
	for i := range es {
		es[i] = l2Normalize(es[i])
	}
	return meanVec(es), nil
}

func dot(a, b []float32) float64 {
	var s float64
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}

func l2Normalize(v []float32) []float32 {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	norm := math.Sqrt(s)
	if norm < 1e-8 {
		norm = 1e-8
	}
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(float64(x) / norm)
	}
	return out
}

func meanVec(vs [][]float32) []float32 {
	if len(vs) == 0 {
		return nil
	}
	out := make([]float32, len(vs[0]))
	for _, v := range vs {
		for i, x := range v {
			out[i] += x
		}
	}
	inv := float32(1.0 / float64(len(vs)))
	for i := range out {
		out[i] *= inv
	}
	return l2Normalize(out)
}

func softmax(logits []float64) []float64 {
	mx := logits[0]
	for _, x := range logits[1:] {
		if x > mx {
			mx = x
		}
	}
	out := make([]float64, len(logits))
	sum := 0.0
	for i, x := range logits {
		e := math.Exp(x - mx)
		out[i] = e
		sum += e
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}
