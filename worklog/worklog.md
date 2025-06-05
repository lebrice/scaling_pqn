# 2025-04-17

Current state: Baseline works, and is easy to tweak and extend.

- By default, uses all four GPUs for data parallelism is num_seeds=1.
- Support for running multiple seeds at once isn't there yet. There are issues around checkpointing and wandb logging.

TODOs:

- Running multiple seeds at once with shard_map to make good use of the GPUs.
- Checkpointing support
- Logging to wandb

# 2025-04-22

## Current state

Reworked the structure:

- instead of having everything in `baseline.py`, put the `main` function (training loop, etc) into `main.py` and algorithm in `baseline.py`.
- (re)Add a an `algo` config group. The default is `algo=baseline`.

## Objectives

Deadline: May 1st.

### Must-have

- [ ] Baseline algo
    - [ ] logs to wandb
    - [x] Uses multiple GPUs (with basic data parallelism)
- [ ] Running multiple seeds with vmap, each seed being logged separately to wandb

### Nice-to-have

- [ ] hyper-parameter sweeps with Orion + vmap
- [ ] Multi-node training with one seed

Support for running multiple seeds at once isn't there yet. There are issues around checkpointing and wandb logging.

# 2025-04-24

- Debugging data parallelism with shard_map setup.
- Restructure the config group to make more sense and reduce redundant jitting time due to static fields in algo config

# 2025-04-28

- Let's get wandb logging working (finally)

Other todos:

- Need to make sure that the train-state portion of the runner_state is the same across replicas.



# 2025-05-02

- Logging to wandb with a grid of runs (vmapped) finally works!!
