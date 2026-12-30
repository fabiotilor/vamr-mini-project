# Software environment

The repository environment specification is copied to `software_environment/repository-environment.yml`; the live `vamr-project` Conda export and package list are included alongside it. The currently active shell is base Python 3.13.11, not the project environment.

The repository YAML specifies Python 3.12, PyTorch 2.7.1 + CUDA 12.8 wheel, torchvision 0.22.1 + CUDA 12.8, PyCOLMAP 4.2.1 CPU build, CPU Ceres, CPU ONNX Runtime, OpenCV 5.1.0.95, Kornia 0.8.2, rerun-sdk 0.44.0, and pinned LightGlue commit `5a650c...`; HLoc is imported from the repository checkout. `nvidia-smi` failed on the inspected host, so actual current CUDA runtime/device availability was not established. The run5 configs point at an E2VID checkpoint and repository on DATA; E2VID code explicitly requires CUDA. Record the per-run `run_metadata.json` software and stage-state device values when making a reproduction claim.
