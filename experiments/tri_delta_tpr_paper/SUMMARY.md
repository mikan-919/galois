# Tri-Delta TPR (`SWA + DTPR-H`) — Experiment Log

Hardware: NVIDIA GeForce RTX 5060 Ti (16,311 MiB VRAM)

## Saved Artifacts
- `exp0_scale300m_60s.json`: 302.8M scale verification (`d=1024, H=16, L=24, T=512, B=4, lr=6e-4, 60s/model`)
- `logs/exp3_synth_seed42.log`, `seed43.log`, `seed44.log`: Exp 3 State-Tracking & Relational Memory (3 seeds, `d=128, H=4, L=2`, 5 models × 4 tasks)
- `logs/exp4_ablation_50m_seed42.log`: Exp 4 50M Component Ablation (`d=512, H=8, L=16, T=512, B=4, lr=1e-3, 30s/model`, 8 models + 16× extrap)
- `logs/exp3b_s3_2500_seed{42,43,44}.log`: Exp 3b S_3 Non-Abelian Group Composition (2,500 steps, 3 seeds)
- `logs/exp4b_lr_sweep_50m_lr{3e-4,6e-4,1e-3,2e-3}.log` + `exp4b_lr_sweep_50m.json`: Exp 4b 50M Equal-Step (500 steps) Per-Architecture LR Sweep
- `logs/exp5_profile_300m.log` + `exp5_profile_300m.json`: Exp 5 300M No-Grad Prefill Latency & Throughput (`T=512..32768`)
- `logs/exp1_scale150m_60s.log`: Exp 1+2 156M Equal Wall-Clock (60s/model) + 64x Zero-Shot Extrapolation (`L=512..32768`)
- `logs/exp1_scale300m_60s_64x.log` + `exp1_scale300m_60s_64x.json`: Exp 1+2 303M 5-Model Equal Wall-Clock (60s/model) + 64x Zero-Shot Extrapolation (`L=512..32768`)
- `run_long_convergence.sh`: Overnight 3-scale long-convergence runner (`50M 600s` / `156M 900s` / `303M 1200s` per model, 64x extrap)
