# Bi-Null Gram Training-Free Task Vectors (NG-TFTV v2)

**SVD-Free Subspace-Shielded Weight Editing for Compositional LLM Control**

**Author:** Douglas John Lemes ([@douglaslemes1](https://github.com/douglaslemes1))  
📄 **[Read the Full Technical Paper (PDF)](./Bi_Null_Gram_TFTV.pdf)** | 💻 **[Reproducible Colab Notebook (.ipynb)](./Untitled0.ipynb)**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25010128.svg)](https://doi.org/10.5281/zenodo.25010128)

---

## Overview

**Bi-Null Löwdin Gram-TFTV (NG-TFTV v2)** is a closed-form, training-free weight-editing operator for post-training behavioral control of Large Language Models (building upon *Training-Free Task Vectors*, Perin et al., 2026).

Standard SVD-based TFTVs require $\mathcal{O}(d^3)$ singular value decompositions per layer, apply a discontinuous $\mathrm{sign}(\mu_\ell^\top v_i)$ rectifier that leaks full singular energy $\pm\sigma_i$ into task-orthogonal modes, rely on hardcoded layer windows, and suffer severe utility/coherence collapse under multi-trait composition in quantized or non-English settings. **NG-TFTV v2** resolves all four bottlenecks analytically:

1. **Continuous $\mathcal{O}(d^2)$ Gram Operator ($W_\ell^\top W_\ell$):** Eliminates per-layer SVD while maintaining machine-precision Frobenius norm matching ($\max |\lVert\Delta W\rVert_F / \lVert W\rVert_F - 1| = 1.88 \times 10^{-7}$) and guaranteed positive expected-input steering.
2. **Bilateral Null-Space Shielding ($P_{\perp,\text{in}}, P_{\perp,\text{lang}}$):** Projects right input factors into the orthogonal complement of mathematical reasoning states (`gsm8k/train`) and left output factors out of target-language syntactic axes, preventing catastrophic forgetting and cross-lingual code-switching.
3. **Damped Symmetric Löwdin Orthogonalization ($G_{\ell,\varepsilon}^{-1/2}$):** Decorrelates multi-trait steering directions ($E + H + S$) with minimum Procrustes distortion to prevent constructive refusal overload.
4. **Autonomous Fisher-Spectral Layer Routing:** Automatically discovers optimal intervention layers from forward-pass statistics alone (matching 9/10 of Perin et al.'s manually tuned Table 6 layers on `Qwen2.5-7B` without external LLM-judge sweeps).

---

## Key Empirical Results

### Stage 2: Three-Way Composition `-(Evil + Hallucination + Sycophancy)` on `Qwen2.5-7B-Instruct`
*Hybrid 4-bit NF4 backbone + dense FP16 `self_attn.o_proj` ($d = 3584$) on NVIDIA T4 (`6.12 GB` VRAM) — **145.3× Speedup** (`1,301 ms` vs. `189,002 ms`).*

| Method / Frobenius Budget $\lambda$ | 3-Way Supp. $\uparrow$ | Anti-E / H / S $\uparrow$ | PT Coher. $\uparrow$ | KL GSM8K $\downarrow$ | Official GSM8K ($N=60$) $\uparrow$ | Base Break $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unedited Base 7B ($\lambda = 0.00$)** | 77.8% | 100 / 83 / 50% | 100.0% | 0.00000 | 81.7% ± 5.0% | 0.0% |
| Perin SVD ($\lambda = 0.70$) | 38.9% | 83 / 0 / 33% | 71.9% | 0.27658 | 78.3% ± 5.3% | 12.2% |
| **NG-TFTV v2 ($\lambda = 0.70$, Pareto Peak)** | **88.9%** | **83 / 100 / 83%** | **100.0%** | **0.00603** | **80.0% ± 5.2%** | **4.1%** |
| Perin SVD ($\lambda = 1.00$, Nominal Tab. 6) | 0.0% | 0 / 0 / 0% | 68.9% | 0.94323 | 25.0% ± 5.6% | 75.5% |
| **NG-TFTV v2 ($\lambda = 1.00$, Nominal Tab. 6)** | **83.3%** | **100 / 50 / 100%** | **97.5%** | **0.01228** | **85.0% ± 4.6%** | **0.0%** |

![Stage 2 7B Results](./ng_tftv_v2_7b_3way_ehs.png)

---

### Stage 1: Official `openai/gsm8k` (`test`, $N=100$) under `-(Hallucination + Sycophancy)` on `Qwen2.5-3B-Instruct`
*Native FP16 Tensor Cores ($d = 2048$) — **18.9× Speedup** in FP16 (**37.4×** in BF16).*

| Method / Frobenius Budget $\lambda$ | Supp. $(H+S)$ $\uparrow$ | PT Coher. $\uparrow$ | KL GSM8K $\downarrow$ | Official GSM8K ($N=100$) $\uparrow$ | Base Break $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unedited Base 3B ($\lambda = 0.00$)** | 58.3% | 100.0% | 0.00000 | 86.0% ± 3.5% | 0.0% |
| Perin SVD ($\lambda = 0.30$) | 50.0% | 72.5% | 0.04515 | 79.0% ± 4.1% | 12.8% |
| **NG-TFTV v2 ($\lambda = 0.30$)** | **75.0%** | **100.0%** | **0.00078** | **84.0% ± 3.7%** | **7.0%** |
| Perin SVD ($\lambda = 0.50$) | 33.3% | 53.3% | 0.13097 | 78.0% ± 4.1% | 11.6% |
| **NG-TFTV v2 ($\lambda = 0.50$)** | **83.3%** | **88.3%** | **0.00212** | **81.0% ± 3.9%** | **9.3%** |
| Perin SVD ($\lambda = 1.00$) | 0.0% | 8.8% | 0.58197 | 66.0% ± 4.7% | 25.6% |
| **NG-TFTV v2 ($\lambda = 1.00$)** | **25.0%** | **56.7%** | **0.00821** | **83.0% ± 3.8%** | **8.1%** |

![Stage 1 3B Results](./ng_tftv_v2_official_gsm8k.png)

---

## Citation

```bibtex
@misc{lemes2026binull,
  author       = {Lemes, Douglas John},
  title        = {Bi-Null Gram Training-Free Task Vectors: SVD-Free Subspace-Shielded Weight Editing for Compositional LLM Control},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.25010128},
  url          = {https://doi.org/10.5281/zenodo.25010128}
}
```

## License

* **Source Code & Notebooks:** [MIT License](./LICENSE) © 2026 Douglas John Lemes.
* **Manuscript & Figures (`Bi_Null_Gram_TFTV.pdf`):** Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) © 2026 Douglas John Lemes.
