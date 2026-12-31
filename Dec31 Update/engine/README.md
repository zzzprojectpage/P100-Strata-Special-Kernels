# Dec31 Update — Optimized Self-Contained Engines

Pre-patched, self-contained source snapshots of both Dec 31 optimized Strata engines ready to build out of the box (no upstream checkout or manual patching required):

- **`nemochonk/`**: Combined **[@Clinton-Baptiste/Not-Another-P100-Engine](https://github.com/Clinton-Baptiste/Not-Another-P100-Engine)** + Dec 31 P100 prefill, elastic VRAM borrowing, merged `mtp-Q8_0` catchup, and 230K long-context upgrades for **Mistral 5 NemoChonk Nano 95B (`UD-Q4_K_XL` & `UD-Q8_K_XL`)** + `terminal/serve/` Python server.
- **`qwen4/`**: Latest `sm_60`-optimized `strata` (`q4_lite`) engine for **Qwen4-35B-A3B (`QUASAR-QAT Q6_K` / `UD-Q4_K_XL` / `UD-Q6_K_XL` / `Q8_0`)** + `terminal/serve/` Python server.

> **Credits:** NemoChonk `sm_60` decode/speculation engine and global expert pool by **[@Clinton-Baptiste](https://github.com/Clinton-Baptiste)** ([`Clinton-Baptiste/Not-Another-P100-Engine`](https://github.com/Clinton-Baptiste/Not-Another-P100-Engine)); core Strata engine and `q4_lite` geometry by [Niko1221/Strata](https://github.com/Niko1221/Strata); NemoChonk bring-up by [RubenTorney/Strata](https://github.com/RubenTorney/Strata).

## Quick Build

Use the helper script from the sibling folder:

```bash
# 1x P100 or 2+ P100s (sm_60)
bash "../Kernel optimizations/scripts/build-engines.sh" --target p100

# Mixed P100 (sm_60) + V100 (sm_70) fatbinary
bash "../Kernel optimizations/scripts/build-engines.sh" --target p100+v100
```

See [`../README.md`](../README.md) for full benchmarks (`UD-Q4_K_XL`, `UD-Q8_K_XL`, 230K stress tests, and Qwen4 `Q6_K`), kernel details, multi-GPU parallel configurations, and plug-and-play upgrade instructions.
