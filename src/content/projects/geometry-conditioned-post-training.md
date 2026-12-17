---
title: Geometry-Conditioned Post-Training
summary: Post-training pretrained diffusion priors to use known measurement geometry, for fast few-step solutions of linear inverse problems.
question: Exact Posterior Score (EPS) turns linear inverse problems with Gaussian noise into a denoising task with an exact training target, so one pretrained diffusion model can be post-trained and reused across operators. An exact objective alone does not make adaptation efficient. Can the model be taught to exploit each operator's constraints under small post-training and sampling budgets?
built: A post-training scheme that uses the known measurement geometry to guide both network computation and supervision. A lightweight residual branch applies the normalized EPS covariance to backbone features, a dedicated head recovers image content along selected modes, and an orthogonal output decomposition assigns those modes to the head while keeping the backbone prediction elsewhere.
result: One model serves five operator families without operator-specific fine-tuning. On FFHQ and ImageNet, its 5-step PSNR exceeds matched-exposure EPS fine-tuning and six training-free solvers at their evaluated budgets, with lower online latency than the training-free solvers.
kind: [paper, code]
links:
  - label: Paper
    url: https://arxiv.org/abs/2612.25473
  - label: Code
    url: https://github.com/TtoastXin/geometry-conditioned-post-training
date: 2026-12-15
featured: true
draft: false
---
