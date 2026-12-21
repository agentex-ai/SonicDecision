import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'SonicDecision',
  markdown: {
    math: true,
  },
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
    socialLinks: [
      { icon: 'github', link: 'https://github.com/agentex-ai/SonicDecision' },
    ],
  },
  locales: {
    root: {
      label: 'English',
      lang: 'en',
      description: 'Ultra-compact, calibrated, self-hosted multilingual decision-routing models (63.5 – 327.3 MiB)',
      themeConfig: {
        nav: [
          { text: 'Quickstart', link: '/guide/quickstart' },
          { text: 'Models', link: '/guide/models' },
          { text: 'Benchmarks', link: '/guide/benchmarks' },
          { text: 'SDKs', link: '/sdk/overview' },
          {
            text: 'Live Demos',
            items: [
              { text: 'ModelScope Studio (Text + Image + Video)', link: 'https://modelscope.cn/studios/agentex/SonicDecision-Demo' },
              { text: 'HF Static Space (Browser WebGPU)', link: 'https://huggingface.co/spaces/agentex-ai/SonicDecision-Demo' },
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
        footer: {
          message: 'Released under the Apache 2.0 License.',
          copyright: 'Copyright © 2026 agentex-ai',
        },
      },
    },
    zh: {
      label: '简体中文',
      lang: 'zh-CN',
      link: '/zh/',
      description: '超轻量、概率已校准、可私有化部署的纯 JEPA 多语言决策路由模型（63.5 – 327.3 MiB）',
      themeConfig: {
        nav: [
          { text: '快速上手', link: '/zh/guide/quickstart' },
          { text: '三档模型', link: '/zh/guide/models' },
          { text: '评测基准', link: '/zh/guide/benchmarks' },
          { text: '五语言 SDK', link: '/zh/sdk/overview' },
          {
            text: '在线体验',
            items: [
              { text: 'ModelScope 创空间（图文 + 视频）', link: 'https://modelscope.cn/studios/agentex/SonicDecision-Demo' },
              { text: 'HF Static Space（浏览器 WebGPU）', link: 'https://huggingface.co/spaces/agentex-ai/SonicDecision-Demo' },
            ],
          },
        ],
        sidebar: [
          {
            text: '快速开始',
            items: [
              { text: '60 秒快速上手', link: '/zh/guide/quickstart' },
              { text: '三档模型矩阵与打包规范', link: '/zh/guide/models' },
              { text: '全量评测、OOD 与延迟', link: '/zh/guide/benchmarks' },
              { text: '纯 JEPA 架构与温度校准', link: '/zh/guide/architecture' },
            ],
          },
          {
            text: '五语言 SDK',
            items: [
              { text: 'SDK 总览与四大原语', link: '/zh/sdk/overview' },
              { text: 'Python SDK', link: '/zh/sdk/python' },
              { text: 'Go SDK', link: '/zh/sdk/go' },
              { text: 'TypeScript / JS SDK', link: '/zh/sdk/typescript' },
              { text: 'Rust SDK', link: '/zh/sdk/rust' },
              { text: 'C++17 单头文件 SDK', link: '/zh/sdk/cpp' },
            ],
          },
          {
            text: '模型仓库',
            items: [
              { text: '🤗 SonicDecision-Nano', link: 'https://huggingface.co/agentex-ai/SonicDecision-Nano' },
              { text: '🤗 SonicDecision-Pro', link: 'https://huggingface.co/agentex-ai/SonicDecision-Pro' },
              { text: '🤗 SonicDecision-Ultra', link: 'https://huggingface.co/agentex-ai/SonicDecision-Ultra' },
              { text: '魔搭 ModelScope (agentex)', link: 'https://modelscope.cn/organization/agentex' },
            ],
          },
        ],
        outlineTitle: '本页目录',
        docFooter: { prev: '上一页', next: '下一页' },
        footer: {
          message: '基于 Apache 2.0 协议开源发布。',
          copyright: 'Copyright © 2026 agentex-ai',
        },
      },
    },
  },
})
