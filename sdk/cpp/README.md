# SonicDecision C++17 Header-Only SDK

Single-header, zero-dependency C++17 SDK ([`sonicdecision.hpp`](./sonicdecision.hpp)) for **`sonicdecision-pack/v1`**. Integrate with **ONNX Runtime C++ API**, **`llama.cpp`** (for `Ultra` GGUF), or **LibTorch**.

## Installation

Simply copy [`sonicdecision.hpp`](./sonicdecision.hpp) into your include path and compile with `-std=c++17`.

## Quickstart

```cpp
#include <iostream>
#include "sonicdecision.hpp"

using namespace sonicdecision;

class MyOrtEmbedder : public IEmbedder {
public:
    std::vector<std::vector<float>> encode(const std::vector<std::string>& texts, int max_length) override {
        // Call ONNX Runtime / llama.cpp and return L2-normalized embeddings
        return {};
    }
};

int main() {
    MyOrtEmbedder embedder;
    SonicDecisionClient client(
        &embedder,
        /*head_runner=*/nullptr, // or pass IUnifiedHeadRunner wrapping onnx/heads.onnx
        /*gate_thr=*/0.99,
        /*effective_tau=*/0.05465,
        /*escalation_threshold=*/0.60
    );

    // 1. Choice (2–255 candidates)
    auto res = client.choice(
        "NVIDIA unveiled its Blackwell Ultra GPU architecture.",
        {{"World", "World news"}, {"Sports", "Sports"}, {"Sci/Tech", "Science and technology"}}
    );
    std::cout << "choice=" << res.choice
              << " conf=" << res.confidence
              << " margin=" << res.margin
              << " escalate=" << res.needs_escalation << "\n";

    // 2. Noul (True / False)
    auto noul = client.noul("Is the claim supported by the reference passage?");
    std::cout << "value=" << noul.value << " p_true=" << noul.prob_true << "\n";

    // 3. Score (ordinal 2–10 levels)
    auto sc = client.score("Operating profit rose 18.4% YoY.", {
        {1.0, "Negative"}, {3.0, "Neutral"}, {5.0, "Positive"}
    });
    std::cout << "expected_score=" << sc.expected_score << "\n";
    return 0;
}
```
