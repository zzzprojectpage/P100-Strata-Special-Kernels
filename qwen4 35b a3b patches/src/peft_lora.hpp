// include/strata/kernels/peft_lora.hpp - Opt-in Hugging Face PEFT LoRA runtime adapter for QSA attention projections
// (q_proj / k_proj / v_proj / o_proj).
//
// Designed to be completely zero-overhead when not loaded (--lora omitted):
//   - No VRAM allocated, no kernels launched, bit-identical to stock Strata.
//   - Self-contained module following the same global-table pattern as `cvec.hpp` so engine call-sites stay minimal
//     and easy to maintain across upstream Strata updates.
//   - Each target (Q, K, V, O) owns an isolated scratch slice so concurrent side streams in `verify.cpp`
//     (e.g. STRATA_SIDE_MIXER=2 / STRATA_DF_BRANCH) never race and CUDA Graph captures remain valid.
#pragma once

#include <cstdint>
#include <string>

namespace strata::kernels {

enum class PeftLoraTarget : int {
    Q = 0,
    K = 1,
    V = 2,
    O = 3,
    Count = 4,
};

/// Fast-path check: true only when `--lora` was loaded.
bool peft_lora_loaded();

/// True if a LoRA pair is attached for `(layer, target)`.
bool peft_lora_has(int64_t layer, PeftLoraTarget target);

/// Deterministic FNV-1a digest of the loaded adapter (0 when not loaded), for session/cache keying.
uint64_t peft_lora_digest();

/// Human-readable summary for INFO / logs ("0" when not loaded).
std::string peft_lora_summary();

/// Load a PEFT LoRA from `path` (either a directory containing `adapter_model.safetensors` + optional
/// `adapter_config.json`, or a direct path to a `.safetensors` file) onto the current CUDA device.
/// `scale_mul` multiplies the adapter's `lora_alpha / r` scaling (default 1.0f).
bool peft_lora_load(const std::string& path, float scale_mul, int64_t n_layers, int64_t n_embd, std::string& err);

/// Multi-GPU layer split: replicate the loaded adapter tables onto the CURRENT CUDA device.
/// No-op when no adapter is loaded or the current device already holds a copy.
bool peft_lora_replicate(std::string& err);

/// Release all device allocations.
void peft_lora_free();

/// Decode / verify path: `y[t, 0..out_dim) += ((x[t, 0..in_dim) @ A^T) @ B^T) * scale` for `n_tok` FP32 rows.
/// No-op if no adapter is loaded or `(layer, target)` has no LoRA.
void peft_lora_add_f32(const float* x, int x_ld, float* y, int y_ld, int64_t layer, PeftLoraTarget target, int n_tok,
                       void* stream);

/// Prefill path: `y[t, 0..out_dim) += ((x_f16[t, 0..in_dim) @ A^T) @ B^T) * scale` for `n_tok` FP16 input rows
/// into FP32 output rows. Uses cuBLAS GemmEx (FP16 -> FP32 accumulate) for `n_tok >= 8` and custom kernels below.
/// No-op if no adapter is loaded or `(layer, target)` has no LoRA.
void peft_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, PeftLoraTarget target,
                       int n_tok, void* stream);

}  // namespace strata::kernels
