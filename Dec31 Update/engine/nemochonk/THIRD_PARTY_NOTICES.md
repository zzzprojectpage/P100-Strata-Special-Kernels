# Third-Party Notices

This repository is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)** (see [`LICENSE`](./LICENSE)), extending upstream work from:

- **`zzzprojectpage/P100-Strata-Special-Kernels`** — `https://github.com/zzzprojectpage/P100-Strata-Special-Kernels` (`MITNC-1.0`, `Copyright (c) 2026 zzzprojectpage`)

## Data & Optional External Build Dependencies

- **Unicode Character Database category tables** (`engine/src/nemochonk/nc_tekken_unicode.hpp`): Auto-generated Unicode General Category codepoint range tables derived from standard Unicode Character Database data (Unicode License v3, `Copyright © Unicode, Inc.`).
- **`llama.cpp` / `mtmd`** (optional, **not vendored** in this repository): Building the optional `vision-pixtral/` frontend (`-DLLAMA_CPP_DIR=/path/to/llama.cpp`) links against a user-supplied checkout of `ggml-org/llama.cpp` (MIT License). `vision-pixtral/strata_vision_pixtral.cpp` and `engine/src/nemochonk/nc_vision_pixtral.cuh` implement clean-room matching math (image resize/bicubic filtering, 2D RoPE, im2col, GELU) for compatibility with `mmproj` weights.
