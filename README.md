# SlimSat Autonomous Docking Software

Simulation software for training a SlimSat to dock autonomously with a second satellite in low Earth orbit, using reinforcement learning. This README is the current technical brief and overview.

> **Status:** research prototype, simulation only. This code has been checked with short tests, no current long form training has been completed due to my lack of hardware.

## Overview

This program trains a policy to guide a SlimSat to a second satellite, the main docking unit (MDU), in low Earth orbit. The chaser starts a random amount of meters away with attitude and velocity errors. To dock it must correct the errors, close the distance, and align with the docking port and dock. Training runs entirely in a physics simulation written in JAX, and each training update simulates 64 environments in parallel on a GPU, across thousands of episodes over a full run. This process takes a while.

Two design choices define the approach:

- The network plans a path but doesn't fire thrusters. It outputs a waypoint, a corridor radius and an approach speed.
- Training follows a six stage curriculum, this is nesisarry for the progrom to learn each crucial step for docking to be complete. It learns to hold a position relative, correct errors, approach, and finally dock. The final stage is tested geometrically against the docking port for collision.

## Problem

| Item | Value |
|---|---|
| SlimSat | 1.2 kg, 0.01 m² drag and solar-pressure area |
| MDU | 4.0 kg, 0.01 m² area, static |
| Orbit | circular, 550 km altitude |
| Chaser propulsion | cold-gas thrusters, 0.05 N per axis, Isp 65 s, 0.1 kg propellant |
| Docking port | 12 cm wide, 12 cm high, 20 cm deep |
| Episode | up to 1800 steps of 1 s |
| Out of bounds | beyond 100 m for 30 consecutive steps ends the episode |

## End-to-end workflow

The simulation follows this loop every simulated second:

1. **Observe** Build a 39-dimensional observation of the relative state, with sensor noise during training. Sensor noise is never applied to its true position.
2. **Decide** An LSTM policy outputs five numbers in [-1, 1] range.
3. **Constrain** Stage specific rules turn these numbers into a waypoint positions, a corridor radius and a speed limit.
4. **Track** A PD controller computes the thrust command toward the waypoint.
5. **Apply with lag** The thrust that acts this step is the command from the previous step, modelling valve latency, purely for realism.
6. **Propagate** Both spacecraft are integrated forward one second under orbital perturbations, this uses Normand Prince as its current propagator.
7. **Score** Compute the reward and test the stage's success condition.
8. **Learn** Update the policy with PPO, evaluate periodically, and advance the curriculum when the agent passes.

Here is a visual diagram of the architecture:

<img width="2700" height="5448" alt="Diagram" src="https://github.com/user-attachments/assets/a0ad504e-7ebb-40e7-8b87-1eba13a7c03e" />

## Simulation

Both spacecraft are propagated separately in an Earth centred frame, so relative motion comes from the physics and not from a linearised model. The forces are:

- two-body gravity and J2 oblateness
- atmospheric drag with a co rotating atmosphere
- solar radiation pressure, switched off inside the Earth's cylindrical shadow
- lunar third-body gravity

The integrator is an adaptive Dormand-Prince with a fixed maximum of 24 substeps per second, which compiles more efficiently under JAX. Positions and the integrator run in float64, because at an orbital radius of about 6.9 million metres(slightly longer than the nile) a 32-bit float resolves only about 0.8 m, that is coarser than the 12 cm port.

Attitude is modelled as pitch and yaw only, driven by a PD controller with a rate limit of 0.087 rad/s. 
### Fidelity limits

The simulation makes simplifications that are worth knowing about, these only apply a diminishing result on the program's fidelity:

- Atmospheric density comes from an analytic approximation in the style of NRLMSISE-00 (an approximation of the Naval Research Laboratory model, not the model itself), valid for roughly 400-600 km, which covers the operating altitude.
- The Sun direction is fixed, and the Moon follows a circular equatorial orbit.
- There is no contact dynamics, plume impingement, propellant slosh or flexible-body model. I left these out because I expect the value added to diminish while training time grows far more than it is worth.
- The chaser's mass stays at 1.2 kg as propellant burns (a change of at most 2.5%).

## Policy and control

- Network- A 256-unit LSTM feeds a shared 128-unit tanh layer, which feeds an actor head (5 outputs) and a critic head.

- Actions- Outputs 0-2 set a waypoint offset, output 3 sets the corridor radius (0.2-8 m) and output 4 sets the approach speed.

- Stage constraints- This differs the waypoint needed for each stage.

- Tracker- A PD controller drives toward the waypoint at the commanded speed.

- 
## Success criteria

Each stage has its own test, which must hold for a number of consecutive steps:

| Stage | Task | Success test | Hold steps |
|---|---|---|---|
| 0 | station keep | within 0.75 m, relative speed under 0.15 m/s | 2 |
| 1 | vel match | relative speed under 0.05 m/s | 3 |
| 2 | coarse att | attitude error under 25°, within 4.5 m | 1 |
| 3 | att align | attitude error under 25°, within 3.5 m, speed under 0.10 m/s | 1 |
| 4 | approach | within 2 m, speed under 0.20 m/s | 1 |
| 5 | full dock | physical capture | 3 |


## Reward

The reward is a weighted sum of shaped terms, with separate weights for each stage:

- distance closure, counts only when getting closer;
- closing speed along the port axis;
- corridor centering;
- speed-gate compliance;
- attitude alignment;
- fuel and thrust economy;
- a proximity hold bonus;
- a lateral-velocity penalty that discourages orbiting.
- 
## Learning algorithm

**Recurrent PPO.** Each environment runs one full episode per rollout, from zero the recurrent goes forward time steps and feeds observations, stores the action, and runs a GAE. This allows the program to properly digest the previous actions it has done.

**Entropy control.** The entropy bonus shrinks as the success rate approaches the stage threshold, is capped so it cannot dominate the policy loss, and is cut sharply if policy variance grows too large.

**Population-based training.** 16 agents with 4 environments each roll out together. After each rollout, agents are ranked by a smoothed running reward. The top 6 get a PPO update, and the bottom 3 are killed and replaced.

## Curriculum

| Stage | Task | Spawn separation | Advance threshold |
|---|---|---|---|
| 0 | station_keep | 0-0.5 m | 55% |
| 1 | vel_match | 3-6 m | 60% |
| 2 | coarse_att | 3-5 m | 30% |
| 3 | att_align | 2-4 m | 25% |
| 4 | approach | 10-20 m | 15% |
| 5 | full_dock | 15-40 m | 15% |

Every 5 updates the best agent is evaluated on 50 episodes with a deterministic policy and clean observations. An episode counts as a success if the test was met at any step. Stages 0-3 advance when a one-sided binomial test shows the rolling success rate (last two evaluations) exceeds the threshold at the 10% significance level. Stages 4-5 use a plain rolling mean, because their success rate is too noisy for the test to settle. On advance, the population is re-diversified with small noise and the reward weights reset to the new stage's defaults.

**Adaptive reward weights.** If success rate stalls for 6 evaluations, a controller raises the stage's primary reward term and lowers one other term. It keeps the change only if the next evaluation improves by at least 5 percentage points, and otherwise reverts it and does not try that term again on that stage.

## Getting started

**Requirements:** Python with JAX, Flax, Optax, NumPy and SciPy. Matplotlib is optional (for plots). A GPU is strongly recommended.

```bash
pip install "jax[cuda12]" flax optax numpy scipy matplotlib
```

**Usage**

```bash
python run.py                              # fresh training run
python run.py --resume path/to/ckpt.pkl    # continue from a checkpoint
python run.py --eval path/to/ckpt.pkl      # evaluate a checkpoint, no training
python run.py --ablation                   # train several seeds and compare
python run.py --set LR=3e-5 EVAL_EVERY=10  # override config values
python run.py --cpu                        # force CPU (slow, for debugging)
```

Configuration values live in `constants.py` and can be overridden with `--set KEY=VALUE`. Unknown keys are rejected.

## Outputs

Each run writes to `slimsat_jax_run/<timestamp>/`:

- checkpoints (`ckpt_<update>.pkl`, every 10 updates and at the end);
- `training_history.csv`, `training_results.csv` and `training.png`;
- `trajectories/`, the best evaluation trajectory at each evaluation.

A SQLite log at `slimsat_jax_run/slimsat_training.db` records updates, evaluations, stage transitions and reward-weight experiments, and can be queried while training runs.

## Repository layout

| File | Role |
|---|---|
| `run.py` | command-line entry point |
| `training.py` | main training loop |
| `ppo.py` | advantage estimation, sequence-based PPO update, entropy schedule |
| `population.py` | simultaneous rollout of all agents, parameter perturbation |
| `evaluation.py` | batched deterministic evaluation, stage-advance test |
| `awc.py` | adaptive reward-weight search |
| `environment.py` | reset, step, observation, reward, success tests |
| `physics.py` | force models, integrator, density approximation |
| `network.py` | LSTM actor-critic and squashed Gaussian policy |
| `constants.py` | configuration, curriculum, reward weights, port geometry |
| `checkpoint.py`, `db.py` | checkpoints, history and plots, SQLite log |

## Known limitations

- No performance results yet, capture success rates, fuel use and robustness are unmeasured.
- Capture is too strict, stage 5 requires true port geometry, which is much harder than a proximity test.
- Drag, the base density already depends on altitude, and the drag term applies a further altitude factor, so absolute drag is an approximate/
- Attitude, the PD error is not wrapped at ± π, it rotates in large motions which makes it struggle in finer rotations.
- Value targets, returns are normalized per minibatch while advantage estimation uses raw value outputs.
- Time-outs are treated as terminal states in advantage estimation.
- Compatibility checkpoints from earlier versions are not compatible currently.

## Acknowledgements

CAPE-Twiggs / High School SlimSat Space Initiative 26.
NASA Hunch HERA CubeSat
