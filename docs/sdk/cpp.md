# C++17 Header-Only SDK

Source: [`sdk/cpp/sonicdecision.hpp`](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/cpp/sonicdecision.hpp)

Copy `sonicdecision.hpp` into your include path and compile with `-std=c++17`. Pair with **ONNX Runtime C++**, **`llama.cpp`** (Ultra GGUF), or **LibTorch**.

## Usage

```cpp
#include <iostream>
#include "sonicdecision.hpp"

using namespace sonicdecision;

int main() {
    MyOrtEmbedder embedder;
    SonicDecisionClient client(&embedder, nullptr, 0.99, 0.05465, 0.60);

    auto res = client.choice(
        "NVIDIA unveiled its Blackwell Ultra GPU architecture.",
        {{"World", "World news"}, {"Sports", "Sports"}, {"Sci/Tech", "Science and technology"}}
    );
    std::cout << "choice=" << res.choice
              << " conf=" << res.confidence
              << " margin=" << res.margin
              << " escalate=" << res.needs_escalation << "\n";

    auto noul = client.noul("Is the claim supported by the reference passage?");
    std::cout << "value=" << noul.value << " p_true=" << noul.prob_true << "\n";
    return 0;
}
```
