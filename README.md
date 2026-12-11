# Preference Lapse Lab

A small simulated-user extension of **APReL: A Library for Active Preference-based Reward Learning Algorithms**, by Erdem Bıyık, Aditi Talati and Dorsa Sadigh. It asks whether learning an unknown response-lapse rate alongside reward weights helps a learner choose better held-out trajectories.

[Interactive preference desk](https://harsh23kashyap.github.io/preference-lapse-lab/) · [Paper](https://arxiv.org/abs/2108.07259v2) · [Pinned APReL source](https://github.com/Stanford-ILIAD/APReL/tree/13a1e7f7d93899682a414ce7812f4749dfcbf317)

## Finding

At the registered 30% simulated lapse rate, the joint learner has mean final normalized regret **0.064447**, versus **0.097397** for the softmax-only mutual-information learner. The paired difference is −0.032949, with a 95% seed-bootstrap interval of **[−0.082426, +0.003831]**. The interval includes zero. Across 32 seeds: 7 lower-regret outcomes, 3 higher-regret outcomes and 22 ties.

At zero lapses the joint learner is slightly worse. All three lapse conditions and the random-query control are retained in [FINDINGS.md](FINDINGS.md) and the website. This does not establish a general improvement or anything about real human behavior.

## What ran

- 128 training and 128 held-out CPU MountainCar trajectories in Gymnasium 1.2.3.
- Three features following APReL's example: minimum position, maximum position and mean absolute velocity.
- Three learners, three lapse rates and 32 paired seeds: **288 learning runs**, each with 20 simulated responses.
- A fixed particle approximation; no APReL MCMC runtime or real-user study is claimed.
- An independent implementation reconstructs the action generator, 42,413 simulator steps, every posterior round, active-query objectives, held-out decisions and bootstrap summaries.

The protocol was committed before generating trajectories or responses. First outputs remain in `results/`; they were not replaced after seeing outcomes.

## The application

The visitor compares animated saved trajectories and supplies up to 20 local choices. The browser updates a reward model, optionally learning a lapse rate, and exports the comparison history. Its calculations were checked against independent Python reconstruction of actual browser downloads in both modes. Visitor choices are never added to the saved study, and no server receives them.

The results section shows all three simulated lapse conditions, mean regret curves, paired intervals and clean-response regressions. Animation uses sampled saved simulator states; its display timing is illustrative.

## Reproduce

Create and activate a virtual environment using Python 3.14 and install `requirements.txt`. To reproduce without overwriting the committed first outputs, use a separate clone and move its saved results aside:

```sh
git clone https://github.com/Harsh23Kashyap/preference-lapse-lab.git preference-lapse-reproduction
cd preference-lapse-reproduction
mv results reference-results
mkdir results
python study/experiment.py --prepare
python study/experiment.py --run
python study/analyze.py
python study/validate.py
python study/project_site.py
```

The runner and analyzer refuse to overwrite first outputs. The moved `reference-results/` preserves the original evidence in the reproduction clone. The validator can check saved results without Gymnasium; it requires NumPy. CI validates saved scientific outputs and the exact website projection before publishing.

```sh
python study/validate.py
python3 -m http.server 4414 --directory website
```

`study/check_visitor_export.py /path/to/download.json` checks an actual browser exercise. `study/check_rules.py` checks the analytic information objective and nuisance marginalization.

## Limits and attribution

One environment, a known response temperature, a fixed trajectory generator and a finite particle grid limit interpretation. The joint model's prior support includes the tested lapse rates. No real human, robot, safety or cross-environment validation. Posterior lapse estimates are model beliefs, not measured error rates for a visitor.

APReL's paper and example motivate the modular model and feature definitions; this is an independent implementation and extension. MountainCar simulation comes from Gymnasium / Farama Foundation, with its MIT license retained in `THIRD_PARTY/`. The paper PDF and upstream checkout are private reading sources and are not republished. Independent study and interface: Harsh Kashyap.
