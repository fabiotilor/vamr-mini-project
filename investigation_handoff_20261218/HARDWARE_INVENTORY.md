# Hardware inventory (measured 2026-12-18)

Raw outputs are in `hardware/raw/`.

| Component | Measured evidence | Status |
|---|---|---|
| Host | Linux hostname `pluto`; motherboard/system marketing model not exposed by these commands | Acer Predator G3-605 remains user-provided, not independently checked |
| CPU | Intel Core i7-4770 @ 3.40 GHz; 4 cores, 8 threads; max 3.9 GHz; AVX2, FMA, SSE4.2 | Verified by `lscpu` |
| RAM | 31 GiB visible / 32 GB nominal installed; 25 GiB available at inspection; DDR type/speed/slot population not established | Capacity approximate, topology unknown |
| Swap | 2 GiB swapfile, essentially unused | Verified |
| GPU | `nvidia-smi` cannot communicate with NVIDIA driver; model/VRAM/vendor not established by current live system query | Unverified at inspection; report's RTX 3070 is a different stated machine |
| OS/kernel | Ubuntu 22.04.5 LTS; Linux 6.8.0-149-generic x86_64 | Verified |
| DATA storage | `/dev/sdb1`, WDC WD10EZEX 1 TB rotational disk, NTFS, mounted `/media/fabio/DATA`; 735G total, 472G free | Verified by `lsblk`, `df` |
| Workspace/root | `/dev/sdb4`, ext4, 172G total, 7.1G free at inspection | Verified |

No GPU utilization or CUDA driver version was available because the installed NVIDIA driver interface failed. This means GPU details and CUDA access must be rechecked on the experiment-running environment before publication. A failed `nvidia-smi` does not prove the GPU was absent during run5; run metadata records historical stage device/CUDA fields and should be inspected per stage.
