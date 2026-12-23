# Lunar Lander — Reward Shaping with PPO

A small reinforcement-learning experiment: train the same PPO agent four times on
`LunarLander-v3`, changing only the **reward function**, then evaluate every model on the
**unmodified** environment so the scores are directly comparable.

All four agents use Stable-Baselines3 `PPO` with an `MlpPolicy`, 1,000,000 timesteps, CPU only.

## Why reward shaping

`LunarLander-v3` gives a large positive reward for a soft landing between the flags and
penalises crashing. That signal is sparse-ish and the agent spends most of its early episodes
falling. The four runs below test whether a little extra guidance in the reward helps:

| Model | Reward used during training | Evaluation result (20 episodes, plain env) |
| --- | --- | --- |
| `ppo_lander.zip` | Baseline — no shaping | no evaluation log recorded |
| `ppo_time_penalty.zip` | `-0.02` penalty on every step | **172.5** avg, std 102.6 |
| `ppo_hover.zip` | `+1.0` bonus per step while upright and slow | **36.0** avg, std 80.2 |
| `ppo_fixed.zip` | Potential-based shaping, scale 10, fee 0.02 | **182.4** avg, std 66.8 |

### The three wrappers (`wrappers.py`)

**`TimePenaltyWrapper(penalty=0.02)`** — subtracts a flat amount from every step reward.
A cheap nudge toward finishing sooner instead of drifting around.

**`HoverBonusWrapper(bonus=1.0)`** — adds `+1.0` on any step where the lander is roughly
upright (`|angle| < 0.2`) *and* moving slowly (`|vx| < 0.3` and `|vy| < 0.3`).
This was the most aggressive idea and it backfired: the agent can farm the bonus by hanging
in the air, so it never learns to commit to a landing. Average score dropped to 36.

**`ImprovementWrapper(scale=10.0, fee=0.02)`** — potential-based shaping. The potential is

```
phi(s) = -(|angle| + sqrt(vx^2 + vy^2))
```

and each step the reward becomes `r + scale * (phi(s') - phi(s)) - fee`. This rewards
*making progress* toward upright and slow rather than simply *being* upright and slow, which
is why it avoided the hovering trap. It produced the best average score of the three.

## Results

Evaluated with `evaluate_model.py`, which loads each `.zip` and runs 20 episodes with
`deterministic=True` on a plain `LunarLander-v3` (no shaping wrapper), so all scores are on
the same scale. Full per-episode scores are in `logs/*_eval.txt`.

| Model | Avg | Std |
| --- | --- | --- |
| `ppo_fixed` | 182.4 | 66.8 |
| `ppo_time_penalty` | 172.5 | 102.6 |
| `ppo_hover` | 36.0 | 80.2 |

Takeaways worth noting:

- A well-designed potential-based bonus helps modestly and reduces variance (`std` 66.8 vs
  102.6 for the flat time penalty).
- A naive "reward the behaviour you want to see" bonus is actively harmful — the hover
  wrapper taught the agent to stall.
- The time penalty shows the bimodality you'd expect: most episodes land (200–260), but
  several crash outright (negative scores), which drives that large std.

The `ppo_hover` clip in `videos/` shows the stalling behaviour; `ppo_fixed` shows a clean landing.

## Files

```
train.py            baseline PPO, no shaping        -> ppo_lander.zip
train_wrapped.py    + TimePenaltyWrapper            -> ppo_time_penalty.zip
train_hover.py      + HoverBonusWrapper             -> ppo_hover.zip
train_fixed.py      + ImprovementWrapper            -> ppo_fixed.zip
wrappers.py         the three gymnasium.Wrapper reward shapes
evaluate.py         evaluate ppo_lander (20 episodes)
evaluate_model.py   evaluate any model: python evaluate_model.py ppo_fixed
watch.py            render ppo_lander on screen (5 episodes)
watch_model.py      render any model:  python watch_model.py ppo_fixed
record_model.py     save an .mp4 of any model into videos/
random_lander.py    sanity check: random actions, prints observations/rewards
logs/               training output and evaluation scores
videos/             recorded episodes (ppo_hover, ppo_fixed)
```

## Running it

```bash
python -m venv venv && source venv/bin/activate
pip install "gymnasium[box2d]" stable-baselines3
```

Trained on Python 3.12 with Stable-Baselines3 on CPU. Note that `LunarLander` needs
`box2d` and `pygame`; on macOS with a virtualenv you may need
`brew install swig` before the box2d build.

Train (about 1M steps, CPU, tens of minutes per run):

```bash
python train.py            # or train_wrapped.py / train_hover.py / train_fixed.py
```

To use the saved models without retraining, the four `.zip` files are committed:

```bash
python evaluate_model.py ppo_fixed     # 20-episode score summary
python watch_model.py ppo_fixed        # opens a window
python record_model.py ppo_fixed       # writes videos/ppo_fixed-episode-0.mp4
```

## Notes / limitations

- 1M timesteps and a single seed per variant — these numbers are indicative, not a
  controlled study. Differences of a few points are well inside the run-to-run noise.
- No hyperparameter tuning was done; PPO defaults are used throughout.
- `ppo_lander` was trained but not evaluated into a log file, so it is not in the results
  table.

## License

MIT License. Copyright (c) 2026 Nirmalya Biswas. See [LICENSE](LICENSE) for the full text.
