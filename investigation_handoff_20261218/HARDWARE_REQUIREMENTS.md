# Hardware requirements for reproduction

| Tier | Evidence-based statement |
|---|---|
| Minimum demonstrated | Run5 artifacts and stage metadata demonstrate execution on the recorded experimental workstation; CPU-only COLMAP/PyCOLMAP is explicitly configured, while E2VID implementation requires CUDA and raises if `torch.cuda.is_available()` is false. The report separately describes an RTX 3070 8 GB machine, which is not verified as the run5 host. Do not claim a single verified minimum GPU until stage metadata and host identity are reconciled. |
| Practical reproduction | Use a CUDA-capable NVIDIA GPU with at least the verified run5 stage requirement once captured; 8 GB VRAM is a cautious recommendation derived from the report's described machine, not a measured minimum. At least 32 GB RAM is practical for 16 sequences and map construction, not a proven lower bound. Keep data/output on a large local disk. |
| Development | A modern multi-core CPU, 64 GB RAM, CUDA GPU with 12+ GB VRAM, and SSD/NVMe are recommendations for iteration and diagnostics, not requirements established by this run. |

Evidence limits: run5 has per-stage runtime and some peak allocated GPU memory fields; use them to establish actual requirements before asserting a minimum. E2VID is CUDA-gated in the current implementation. Mapping feature extraction/matching uses HLoc SuperPoint/LightGlue; PyCOLMAP is configured CPU-only. Full map size, peak host RAM and GPU peak data were not comprehensively measured in the handoff. 6 GB GTX 1660 SUPER is only a user-provided historical claim, not verified by current `nvidia-smi`; do not infer it is adequate or limiting without stage metadata.
