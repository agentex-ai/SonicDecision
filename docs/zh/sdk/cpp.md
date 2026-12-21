# C++17 单头文件 SDK

源码：[`sdk/cpp/sonicdecision.hpp`](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/cpp/sonicdecision.hpp)

直接拷贝 `sonicdecision.hpp` 到工程头文件目录并以 `-std=c++17` 编译即可。适合搭配 **ONNX Runtime C++**、**`ncnn`**（手机端 Nano 已提供 `ncnn/` 权重）、**`llama.cpp`**（Ultra GGUF）或 **LibTorch**。

## 快速用法

```cpp
#include <iostream>
#include "sonicdecision.hpp"

using namespace sonicdecision;

int main() {
    MyOrtEmbedder embedder;
    SonicDecisionClient client(&embedder, nullptr, 0.99, 0.05465, 0.60);

    auto res = client.choice(
        "NVIDIA 发布了新一代 Blackwell Ultra GPU 架构。",
        {{"World", "国际时政"}, {"Sports", "体育赛事"}, {"Sci/Tech", "前沿科技"}}
    );
    std::cout << "choice=" << res.choice
              << " conf=" << res.confidence
              << " margin=" << res.margin
              << " escalate=" << res.needs_escalation << "\n";

    auto noul = client.noul("该陈述是否与参考资料一致？");
    std::cout << "value=" << noul.value << " p_true=" << noul.prob_true << "\n";
    return 0;
}
```
