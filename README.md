# Decision Transformer with Exploration Signal

Code for my master's thesis at VNU University of Engineering and Technology (2024). It extends the [Decision Transformer](https://arxiv.org/abs/2106.01345) (DT) with a fourth input token that tells the model how often each state was visited in the offline dataset.

> **Status:** research code, kept as it was at the end of the thesis. Please read [Known issues](#known-issues) before running it or using the results.

## Idea

DT treats offline reinforcement learning as sequence modelling: a GPT-style transformer reads past returns-to-go, states and actions, and predicts the next action. It has no information about how well each state is covered by the data.

DT-Exploration (`dte`) adds a state visit count at every timestep:

```text
DT:              R_1, s_1, a_1,       R_2, s_2, a_2,       ...
DT-Exploration:  R_1, s_1, a_1, n_1,  R_2, s_2, a_2, n_2,  ...
```

- `R` is the return-to-go, `s` the state, `a` the action and `n` the square root of the visit count.
- All four inputs are projected into the same embedding space, and a timestep embedding is added to each.
- The action is predicted from the state token, with a mean squared error loss.

The states are continuous, so they must be grouped before they can be counted. The thesis compares three ways to do this:

| Method | How states are grouped | In this repository |
|---|---|---|
| SimHash | Signs of `k` random projections, following [#Exploration](https://arxiv.org/abs/1611.04717) | Yes |
| VAE | Clusters in the latent space of a VAE | No |
| VQ-VAE | Codebook entries of a VQ-VAE | No (`vqvae.py` is an empty placeholder) |

## Repository layout

```text
gym/
  experiment.py                  training and evaluation entry point
  conda_env.yml                  Python environment
  data/download_d4rl_datasets.py downloads and converts the D4RL datasets
  decision_transformer/
    models/dt_exploration.py     DT-Exploration model (four tokens per timestep)
    models/decision_transformer.py   original DT model
    exploration/simhash.py       SimHash visit counter
    training/dte_trainer.py      trainer for DT-Exploration
    evaluation/evaluate_episodes.py  rollouts in the simulator
setup/                           MuJoCo 2.0 and 2.1 archives
```

## Setup

The experiments need MuJoCo; see the [mujoco-py instructions](https://github.com/openai/mujoco-py). Then create the environment and download the data:

```bash
cd gym
conda env create -f conda_env.yml
conda activate decision-transformer-gym

cd data
python download_d4rl_datasets.py
cd ..
```

The script saves one file per dataset, such as `data/hopper-medium-v2.pkl`, for `hopper`, `walker2d` and `halfcheetah`.

## Training

The code on `main` imports a VQ-VAE module that was never added, so `experiment.py` stops at start-up. Use commit `30b8d41` for the SimHash version:

```bash
git checkout 30b8d41
cd gym
python experiment.py --model_type dte --env hopper --dataset medium --k 32
```

Main options and their defaults:

| Option | Default | Meaning |
|---|---|---|
| `--env` | `hopper` | `hopper`, `walker2d` or `halfcheetah` |
| `--dataset` | `medium` | `medium`, `medium-replay`, `medium-expert` or `expert` |
| `--mode` | `normal` | `delayed` moves all reward to the last step (sparse reward) |
| `--k` | `32` | Number of SimHash projections; a larger value gives finer groups |
| `--K` | `20` | Context length in timesteps |
| `--embed_dim`, `--n_layer`, `--n_head` | `128`, `3`, `1` | Transformer size |
| `--batch_size` | `64` | Batch size |
| `--max_iters`, `--num_steps_per_iter` | `10`, `10000` | 100,000 training steps in total |
| `--num_eval_episodes` | `100` | Evaluation episodes per target return |
| `--seed` | `10` | Random seed |
| `-w True` | off | Log to Weights & Biases |

The thesis experiments ran on an NVIDIA Tesla P100. Training with SimHash took between 4.5 hours (`hopper-medium`) and 10 hours (`halfcheetah-medium`).

## Results reported in the thesis

Scores on D4RL locomotion tasks, mean ± standard deviation:

| Task | DT-Exploration (SimHash) | DT |
|---|---|---|
| hopper-medium | 56.17 ± 2.95 | 61.03 ± 5.11 |
| walker2d-medium | 72.17 ± 6.49 | 72.03 ± 4.32 |
| halfcheetah-medium | 42.18 ± 0.50 | 42.43 ± 0.30 |
| hopper-medium-replay | 59.03 ± 6.42 | 62.75 ± 15.06 |
| walker2d-medium-replay | 44.62 ± 4.35 | 42.53 ± 15.36 |
| halfcheetah-medium-replay | 38.21 ± 1.37 | 35.92 ± 1.56 |

Average scores are within 5 points of DT on every task, with no consistent gain. The DT scores are from my own runs; on some medium-replay tasks they are lower than those in the original paper.

## Known issues

- **Visit counts are constant.** `SimHash.count(..., save=False)` always returns 1 and overwrites the stored count. Training and evaluation both call it this way, so the model receives no real information about visits. The results above therefore do not show whether visit counts help.
- **The code on `main` does not start.** `exploration/vqvae.py` is empty, but `experiment.py` imports from it.
- **DT and BC cannot be trained from `experiment.py`.** The data loader returns the extra visit-count field, which the `dt` and `bc` trainers do not expect. For the baselines, use the [original DT code](https://github.com/kzl/decision-transformer).
- **`--beta` has no effect.** It is read but never applied to the visit counts.
- **Fixed output path.** The code on `main` writes evaluation states to `/kaggle/working/`.

## References

- Chen et al., [Decision Transformer: Reinforcement Learning via Sequence Modeling](https://arxiv.org/abs/2106.01345), 2021
- Tang et al., [#Exploration: A Study of Count-Based Exploration for Deep Reinforcement Learning](https://arxiv.org/abs/1611.04717), 2017
- Fu et al., [D4RL: Datasets for Deep Data-Driven Reinforcement Learning](https://arxiv.org/abs/2004.07219), 2020

This repository builds on the official [Decision Transformer code](https://github.com/kzl/decision-transformer).

## Author

Dinh Sy Hao. Thesis supervisors: Dr. Ta Viet Cuong and Assoc. Prof. Le Thanh Ha.
