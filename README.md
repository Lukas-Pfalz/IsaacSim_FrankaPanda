# IsaacSim_FrankaPanda
Building a language-conditioned manipulation policy for a Franka Panda in NVIDIA Isaac Lab. Generating training demonstrations with Isaac Lab Mimic, training a policy over frozen vision and text encoders on a 16 GB GPU, and evaluating generalization to unseen instruction phrasings and object placements.


# Franka-VLA: Overview

Language-conditioned manipulation policy for a Franka Panda arm in NVIDIA Isaac Lab.

**Status: early. Environment runs, nothing trained yet.** This README is the working plan and the reading list. It will change.

---

## Goal

A policy that takes an RGB observation, proprioceptive state, and a plain-text instruction, and outputs end-effector actions on a few tabletop tasks. Training data comes from demonstrations collected in Isaac Lab and expanded with Isaac Lab Mimic. Evaluation is closed-loop in the same sim.

The question I care about is not whether the arm can stack a cube. A scripted controller does that. It is whether the policy still works when the instruction is worded differently than anything it trained on: train on "pick up the red cube", evaluate on "lift the red block". If that fails, the language pathway is decorative and I have built a task-conditioned policy wearing a VLA costume. Worth finding out early, which is why the first baseline is a version with no language input at all.

This is a learning project. The point is understanding the pieces well enough to build them.

## Why not just fine-tune OpenVLA

OpenVLA is 7B parameters, roughly 14 GB of weights at bf16. I have a 16 GB card (RTX 5070 Ti) that also has to hold the simulator, the renderer, and the training step. LoRA narrows that gap but does not close it comfortably.

So: frozen pretrained vision and text encoders, small trained action head on top. Same structural idea as the large VLAs at a size that fits, and it keeps the components visible instead of buried inside a checkpoint.

Other constraint worth noting: 32 GB system RAM, which Isaac Sim's own compatibility checker flags orange. Expect that to bite during Mimic data generation with many parallel envs before it bites anywhere else.

## Architecture

```
  Isaac Lab (Franka Panda)
        |
        |-- source demos (teleop or scripted, small N)
        v
  Isaac Lab Mimic         segments demos into object-centric subtasks,
        |                 transforms to new object poses, restitches
        v
  HDF5 dataset            obs: RGB, joint state, EE pose, gripper
        |                 action: EE delta pose + gripper
        |                 meta: instruction string, success flag
        v
  Policy
        RGB    -> [frozen vision encoder]
        text   -> [frozen text encoder]     --> [fusion + action head] --> K future EE deltas
        state  -> [linear proj]                        (trained)
        |
        v
  Closed-loop eval        held-out object poses, held-out phrasings
```

Action chunking (predict K future actions per forward pass, per ACT) because it is cheap and cuts compounding error.

Encoders still undecided. DINOv2 or SigLIP for vision, CLIP text encoder for language, both frozen. MLP action head first, so the transformer version has something to beat.

## Where it stands

- [x] Isaac Lab installed, Franka env launching
- [ ] Source demos collected on task 1
- [ ] Mimic producing valid synthetic demos, success rate measured
- [ ] Dataset written to HDF5 with instructions attached
- [ ] No-language BC baseline
- [ ] First policy trained
- [ ] Held-out phrasing eval, first real number

## Setup

Not written yet. Setup instructions written before anything works are fiction.

One note for later: Isaac Lab renames task registrations between releases, so verify env IDs against the installed version rather than copying from a blog post.

## Reading

**Sim and data**
- [Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning](https://arxiv.org/abs/2511.04831) (2025). Section 5.5 covers the Mimic workflow.
- [MimicGen](https://arxiv.org/abs/2310.17596), Mandlekar et al., CoRL 2023. The algorithm Isaac Lab Mimic implements. Explains why preserving the relative end-effector to object transform is what makes a transformed segment still valid.

**VLA architecture**
- [RT-2](https://arxiv.org/abs/2307.15818), Brohan et al., CoRL 2023. First VLA proper: actions as text tokens out of a frozen VLM. This is the paper that explains why semantic generalization is possible at all.
- [OpenVLA](https://arxiv.org/abs/2406.09246), Kim et al., CoRL 2024. Closest published architecture to what this imitates at small scale. Llama 2 backbone, DINOv2 plus SigLIP vision.
- [Fine-Tuning VLA Models: Optimizing Speed and Success](https://arxiv.org/abs/2502.19645), Kim, Finn, Liang (2025). Practical, and directly relevant to the action head.
- [pi-0](https://arxiv.org/abs/2410.24164), Black et al. (2024). Flow matching action head, 50 Hz control.

**Policy learning**
- [Diffusion Policy](https://arxiv.org/abs/2303.04137), Chi et al., RSS 2023. Why modeling the action distribution beats regressing one action.
- [ACT / ALOHA](https://arxiv.org/abs/2304.13705), Zhao et al., RSS 2023. Source of action chunking.

**Sim-to-real (later, this project is sim-only)**
- Tobin et al., IROS 2017, visual domain randomization.
- Peng et al., ICRA 2018, dynamics randomization.

**Queued, not read yet:** [Octo](https://arxiv.org/abs/2405.12213), [Open X-Embodiment](https://arxiv.org/abs/2310.08864), [pi-0.5](https://arxiv.org/abs/2504.16054), [ORBIT](https://arxiv.org/abs/2301.04195).

## Open questions

- What Mimic's demo success rate looks like on my task. The Isaac Lab docs put it anywhere from ~70 percent down to under 1 percent depending on task and robot complexity, so this could quietly become the whole bottleneck.
- Whether a frozen text encoder gives enough signal for phrasing generalization, or whether the instruction embedding needs a trained projection.
- How much VRAM the sim plus rendering actually takes with N parallel envs, and therefore how many envs I can run alongside training.
- Whether templated instructions teach the policy anything about language, or just hand it a categorical task ID in disguise. Suspect the latter. The no-language baseline is the test.
- Whether to subclass the existing Franka stacking Mimic config or write one from scratch.
