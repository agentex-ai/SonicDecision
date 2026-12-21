import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'SonicDecision',
  description: 'Ultra-compact, calibrated, self-hosted multilingual decision-routing models (63.5 – 327.3 MiB)',
  head: [
    ['link', { rel: 'icon', type: 'image/png', href: '/favicon.png' }],
    ['meta', { name: 'theme-color', content: '#6366f1' }],
  ],
  themeConfig: {
    logo: '/logo.png',
    siteTitle: 'SonicDecision',
    search: {
      provider: 'local',
    },
    nav: [
      { text: 'Quickstart', link: '/guide/quickstart' },
      { text: 'Models', link: '/guide/models' },
      { text: 'Benchmarks', link: '/guide/benchmarks' },
      { text: 'SDKs', link: '/sdk/overview' },
      {
        text: 'Live Demos',
        items: [
          { text: 'ModelScope Studio (Text + Image + Video)', link: 'https://modelscope.cn/studios/agentex/SonicDecision-Demo' },
          { text: 'HF Static Space (Browser ONNX)', link: 'https://huggingface.co/spaces/agentex-ai/SonicDecision-Demo' },
        ],
      },
    ],
    sidebar: [
      {
        text: 'Getting Started',
        items: [
          { text: 'Quickstart', link: '/guide/quickstart' },
          { text: '3-Tier Model Lineup', link: '/guide/models' },
          { text: 'Benchmarks & Latency', link: '/guide/benchmarks' },
          { text: 'Architecture & Calibration', link: '/guide/architecture' },
        ],
      },
      {
        text: '5-Language SDKs',
        items: [
          { text: 'SDK Overview & Primitives', link: '/sdk/overview' },
          { text: 'Python SDK', link: '/sdk/python' },
          { text: 'Go SDK', link: '/sdk/go' },
          { text: 'TypeScript / JS SDK', link: '/sdk/typescript' },
          { text: 'Rust SDK', link: '/sdk/rust' },
          { text: 'C++17 Header-Only SDK', link: '/sdk/cpp' },
        ],
      },
      {
        text: 'Model Repositories',
        items: [
          { text: '🤗 SonicDecision-Nano', link: 'https://huggingface.co/agentex-ai/SonicDecision-Nano' },
          { text: '🤗 SonicDecision-Pro', link: 'https://huggingface.co/agentex-ai/SonicDecision-Pro' },
          { text: '🤗 SonicDecision-Ultra', link: 'https://huggingface.co/agentex-ai/SonicDecision-Ultra' },
          { text: 'ModelScope (agentex)', link: 'https://modelscope.cn/organization/agentex' },
        ],
      },
    ],
    socialLinks: [
      { icon: 'github', link: 'https://github.com/agentex-ai/SonicDecision' },
    ],
    footer: {
      message: 'Released under the Apache 2.0 License.',
      copyright: 'Copyright © 2026 agentex-ai',
    },
  },
})
