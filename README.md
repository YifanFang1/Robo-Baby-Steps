# Robo-Baby-Steps

Train a humanoid to walk in simulation, speed up training and inference with custom GPU kernels, and deploy the policy through a C++ ROS 2 runtime.

Software and simulation only. Home base is a Mac (MuJoCo, control, C++/ROS 2 in arm64 Docker). Large training runs and kernel benchmarks run on free cloud GPUs (Colab/Kaggle); every benchmark records the GPU model.

## Milestones
- [x] 1. Baseline: G1 tracks a 15 s LAFAN1 walking clip (MuJoCo Playground G1WholeBodyTracking); 10 s play-mode episodes with no early termination. Train: `cloud/train_g1_walk.sh`, evaluate: `train/eval_tracking.py`
- [ ] 2. Robustness: pushes, uneven terrain, domain randomization, success rate on a defined test suite
- [ ] 3. Control baseline: LQR or MPC on the Menagerie G1, compared against the RL policy
- [ ] 4. Profile: ranked bottleneck list for training and inference
- [ ] 5. Kernel: Triton kernel for the top bottleneck, before/after numbers, correctness tests
- [ ] 6. C++ runtime: ONNX policy in a ROS 2 node, p50/p99 latency vs control period, CI passing
- [ ] 7. Write-up: results, profiler traces, demo video

## Layout
- `sim/` environments and configs
- `train/` training scripts
- `control/` LQR / MPC baseline
- `kernels/` Triton / CUDA kernels and benchmarks
- `runtime/` C++17 ROS 2 node, ONNX Runtime
- `tests/` correctness and unit tests
- `docs/` results, profiler traces, write-up
- `cloud/` Colab/Kaggle setup scripts and notebooks

## Reproducing results
Coming with milestone 1 (one command per result).
