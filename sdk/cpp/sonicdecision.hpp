// SonicDecision C++17 Header-Only SDK (sonicdecision-pack/v1).
// Supports: noul, choice (2-255), score (2-10), and shared-context batch.
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sonicdecision {

struct Candidate { std::string key; std::string text; };
struct ScoreLevel { double value; std::string text; };

struct ChoiceResult {
    std::string choice;
    std::size_t best_index = 0;
    std::vector<double> probs;
    double confidence = 0.0;
    double margin = 0.0;
    std::string route = "zeroshot";
    double gate_sim = -1.0;
    bool needs_escalation = false;
};

struct NoulResult {
    bool value = false;
    double prob_true = 0.0;
    double prob_false = 0.0;
    double confidence = 0.0;
    double margin = 0.0;
    std::string route = "zeroshot";
    double gate_sim = -1.0;
    bool needs_escalation = false;
};

struct ScoreResult {
    double expected_score = 0.0;
    double best_level = 0.0;
    std::size_t best_index = 0;
    std::vector<double> probs;
    double confidence = 0.0;
    double margin = 0.0;
    std::string route = "zeroshot";
    double gate_sim = -1.0;
    bool needs_escalation = false;
};

class IEmbedder {
public:
    virtual ~IEmbedder() = default;
    virtual std::vector<std::vector<float>> encode(const std::vector<std::string>& texts, int max_length) = 0;
};

struct UnifiedHeadOut { std::vector<float> q; double gate_sim = -1.0; int route_idx = -1; };

class IUnifiedHeadRunner {
public:
    virtual ~IUnifiedHeadRunner() = default;
    virtual UnifiedHeadOut run_unified(const std::vector<float>& sx, const std::vector<float>& mu_c) = 0;
};

inline std::vector<float> l2_normalize(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += double(x) * double(x);
    double n = std::max(std::sqrt(s), 1e-8);
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = float(double(v[i]) / n);
    return out;
}

inline double dot(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) s += double(a[i]) * double(b[i]);
    return s;
}

inline std::vector<double> softmax(const std::vector<double>& logits) {
    double mx = *std::max_element(logits.begin(), logits.end());
    std::vector<double> out(logits.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) { out[i] = std::exp(logits[i] - mx); sum += out[i]; }
    for (double& x : out) x /= sum;
    return out;
}

inline std::vector<std::string> chunk_text(const std::string& text, std::size_t chunk_size = 1600, std::size_t stride = 1200, std::size_t max_chunks = 64) {
    if (text.size() <= chunk_size || chunk_size == 0 || stride == 0) return {text};
    std::vector<std::string> out;
    for (std::size_t start = 0; start < text.size() && out.size() < max_chunks; start += stride) {
        out.push_back(text.substr(start, chunk_size));
        if (start + chunk_size >= text.size()) break;
    }
    return out;
}

class Client {
public:
    Client(IEmbedder& emb, IUnifiedHeadRunner* hr = nullptr, double gate_thr = 0.90, double eff_tau = 0.06325, double esc_thr = 0.60, int max_tok = 512)
        : emb_(emb), hr_(hr), gate_thr_(gate_thr), eff_tau_(eff_tau), esc_thr_(esc_thr), max_tok_(max_tok) {}

    ChoiceResult choice_with_emb(const std::vector<float>& sx, const std::vector<Candidate>& cands, bool self_center = false) {
        if (cands.size() < 2 || cands.size() > 255) throw std::invalid_argument("choice requires 2-255 candidates");
        std::vector<std::string> texts; texts.reserve(cands.size());
        for (const auto& c : cands) texts.push_back(c.text);
        auto ce = emb_.encode(texts, 128);
        std::vector<float> mu(ce[0].size(), 0.0f);
        for (auto& v : ce) {
            v = l2_normalize(v);
            for (std::size_t i = 0; i < v.size(); ++i) mu[i] += v[i] / float(ce.size());
        }
        mu = l2_normalize(mu);
        std::vector<float> q = sx; double gs = -1.0; std::string route = "zeroshot";
        if (hr_) {
            auto o = hr_->run_unified(sx, mu);
            q = std::move(o.q); gs = o.gate_sim;
            if (gs >= gate_thr_) route = "expert:proto_" + std::to_string(o.route_idx);
        }
        std::vector<double> raw(ce.size()); double mean = 0.0;
        for (std::size_t i = 0; i < ce.size(); ++i) { raw[i] = dot(q, ce[i]); mean += raw[i]; }
        mean /= double(raw.size());
        double tau = std::max(eff_tau_, 1e-6);
        for (double& x : raw) x = (self_center ? (x - mean) : x) / tau;
        auto probs = softmax(raw);
        std::size_t best = std::size_t(std::max_element(probs.begin(), probs.end()) - probs.begin());
        auto sorted = probs;
        std::sort(sorted.begin(), sorted.end());
        double margin = sorted.size() >= 2 ? (sorted[sorted.size() - 1] - sorted[sorted.size() - 2]) : probs[best];
        bool needs_esc = (probs[best] < esc_thr_) || (margin < 0.08);
        return {cands[best].key, best, probs, probs[best], margin, route, gs, needs_esc};
    }

    std::vector<float> encode_query(const std::string& prompt, const std::vector<std::vector<float>>* ce = nullptr) {
        auto chunks = chunk_text(prompt);
        auto z_ch = emb_.encode(chunks, max_tok_);
        for (auto& v : z_ch) v = l2_normalize(v);
        if (ce && z_ch.size() > 1) {
            std::vector<double> sal(z_ch.size());
            for (std::size_t m = 0; m < z_ch.size(); ++m) {
                double mx = -1e9;
                for (const auto& c : *ce) mx = std::max(mx, dot(z_ch[m], c));
                sal[m] = mx / 0.05;
            }
            auto w = softmax(sal);
            std::vector<float> out(z_ch[0].size(), 0.0f);
            for (std::size_t m = 0; m < z_ch.size(); ++m)
                for (std::size_t i = 0; i < out.size(); ++i) out[i] += float(w[m]) * z_ch[m][i];
            return l2_normalize(out);
        }
        std::vector<float> out(z_ch[0].size(), 0.0f);
        for (const auto& v : z_ch)
            for (std::size_t i = 0; i < out.size(); ++i) out[i] += v[i] / float(z_ch.size());
        return l2_normalize(out);
    }

    ChoiceResult choice(const std::string& prompt, const std::vector<Candidate>& cands, bool self_center = false) {
        std::vector<std::string> texts; texts.reserve(cands.size());
        for (const auto& c : cands) texts.push_back(c.text);
        auto ce = emb_.encode(texts, 128);
        for (auto& v : ce) v = l2_normalize(v);
        return choice_with_emb(encode_query(prompt, &ce), cands, self_center);
    }

    NoulResult noul(const std::string& context, const std::string& question = "") {
        std::string p = question.empty() ? context : (question + " | " + context);
        auto r = choice(p, {{"True", "True / Yes / Valid"}, {"False", "False / No / Invalid"}});
        return {r.probs[0] >= r.probs[1], r.probs[0], r.probs[1], r.confidence, r.margin, r.route, r.gate_sim, r.needs_escalation};
    }

    ScoreResult score(const std::string& prompt, const std::vector<ScoreLevel>& levels, bool self_center = false) {
        if (levels.size() < 2 || levels.size() > 10) throw std::invalid_argument("score requires 2-10 levels");
        std::vector<Candidate> cands; cands.reserve(levels.size());
        for (const auto& l : levels) cands.push_back({std::to_string(l.value), l.text});
        auto r = choice(prompt, cands, self_center);
        double exp = 0.0;
        for (std::size_t i = 0; i < levels.size(); ++i) exp += levels[i].value * r.probs[i];
        return {exp, levels[r.best_index].value, r.best_index, r.probs, r.confidence, r.margin, r.route, r.gate_sim, r.needs_escalation};
    }

private:
    IEmbedder& emb_;
    IUnifiedHeadRunner* hr_;
    double gate_thr_, eff_tau_, esc_thr_;
    int max_tok_;
};

} // namespace sonicdecision
