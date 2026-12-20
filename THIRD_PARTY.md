# Component provenance and terms

The [MIT License](LICENSE) covers original VLA Praxis code and accompanying software documentation. See the [research use notice](NOTICE.md) for data, figures, recordings and citation. Each component below retains its own terms.

## Included materials

- The [ten original task descriptions](scenes/original/) come from [LIBERO-PRO](https://github.com/RLinf/LIBERO-PRO/tree/d1e11fb181b8544487d27742c0caa3a4d46452ad). Copyright (c) 2023 Lifelong Robot Learning. See the [upstream MIT notice](scenes/LICENSE.LIBERO-PRO.txt).
- The site serves the supplied Mona Sans and Mona Sans Mono WOFF2 files without modifying their bytes. Their embedded notice reads “Copyright 2022 The Mona Sans Project Authors (https://github.com/github/mona-sans), with Reserved Font Name \"Mona\"”. The [upstream license](docs/assets/fonts/OFL.txt) is the SIL Open Font License 1.1. The bilingual architecture figures capture the same site.
- The 22 selected clips, their posters and the Mandarin film show LIBERO simulation. The player follows the original action clock, including for frame-sampled examples. The film was rendered with Remotion. The clips were prepared with LapSRN upscaling. No generative replacement of experiment outcomes is part of this package.

## Research software and models

The [revision table](dependencies/sources.tsv) records the upstream versions. RLinf provides the training framework and policies. RPent provides the tool-use framework. Their respective [RLinf](dependencies/licenses/RLinf.txt) and [RPent](dependencies/licenses/RPent_g3.txt) Apache 2.0 notices are included for attribution.

The study uses OpenPI and the π0.5 model family. Teacher planning uses Qwen3.6-27B with vLLM, Pydantic AI and tools including SAM 3. LIBERO, LIBERO-PRO, robosuite and MuJoCo provide the simulation environment. Other components include PyTorch, Ray, LeRobot, NumPy, ImageIO and FFmpeg. Each project and model retains its own terms.
