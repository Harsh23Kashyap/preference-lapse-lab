# Preference lapses and held-out decision regret

Frozen before generating trajectories or simulated responses, 12 December 2026.

## Question and source relationship

Does learning an unknown response-lapse rate alongside reward weights improve downstream trajectory selection when a simulated user's feedback departs from a softmax-only model? APReL's modular user-model and belief interfaces motivate this extension. This is a new finite simulated-user experiment, not a reproduction of APReL's real-user example, an implementation of every library method, or evidence about real human behavior.

Read paper arXiv2108.07259v2 and pin APReL source13a1e7f7d93899682a414ce7812f4749dfcbf317. Use the same three example feature definitions: minimum position, maximum position, mean absolute velocity. Implement discrete-particle Bayesian learning and the mutual-information objective; do not claim to execute APReL's MCMC belief implementation. Generate actual CPU rollouts in Gymnasium1.2.3 MountainCarContinuous-v0, using NumPy2.5.5 and Python3.14.7. No rendering, human interaction or robot deployment.

## Fixed trajectory pools

Generate 128 training and 128 held-out trajectories with independent NumPy default_rng seeds20261212 and20261213. Every rollout resets to position−0.5, velocity0; stop on goal termination or300steps. Keep the initial state and every returned state. Trajectory indices0–15 use random actions uniform[−1,1], refreshed every25steps. Indices16–127 use action clip(strength×sign(velocity+bias×0.02)+noise,−1,1), with strength drawn uniform[0.3,1], bias uniform[−0.3,0.3], and independent Gaussian noise std0.2 each step. Draw strength and bias once per trajectory, including unused draws for the random-policy indices for a stable generator sequence.

Compute the three raw trajectory features from these states. Standardize both pools with training-pool means/stds only; stop if any std is below1e−8. No tuning or regeneration based on performance. Select128 query pairs by sorting every i<j training pair by SHA256('preference-lapse-v1:i:j') and taking the first128. Candidate pairs stay fixed; queries may repeat, as noisy repeated feedback can remain informative. Held-out trajectories never enter query selection or posterior updates.

## Simulated users and arms

32 independent seed IDs0–31. True reward weights are normalized3DGaussian draws from default_rng(10000+seed), independently of the particle grid. True inverse temperature beta=3, known to every learner; unknown-temperature effects are outside scope. Simulated lapse rates{0,0.1,0.3}. For a query A/B, P(A)=(1−lapse)×sigmoid(3w·(phiA−phiB))+lapse/2. No real preferences are collected.

Use256 normalized3DGaussian weight particles from default_rng(20261214), uniform prior. Three arms: random-query softmax-only learner; mutual-information softmax-only learner; mutual-information joint weight/lapse learner. The joint learner has a uniform prior on lapse grid{0,0.1,0.2,0.3} crossed with the same weight particles. Softmax-only arms assume zero lapse. All receive20responses. Random query indices use default_rng(30000+seed), so the schedule is the same across lapse conditions. For each seed and lapse-list index r, response uniforms use default_rng(20000+100×seed+r), shared by round across all arms. These are common random numbers, not identical responses when different pairs are asked.

Greedy MI for the baseline is entropy of predictive response minus posterior expected response entropy. For the joint model, marginalize the current lapse distribution conditional on each weight, then maximize MI between the response and reward weights (not information about nuisance lapse alone). Earliest query index breaks ties. Update the full posterior by the observed Bernoulli likelihood. Clip probability only to[1e−12,1−1e−12] for numerical entropy/log safety; no posterior pruning or outcome-based hyperparameter adjustment.

## Registered outcomes

After rounds0–20, use posterior mean reward weights to select the highest-scoring held-out trajectory; earliest index breaks ties. Normalized regret=(true best reward−true reward of chosen trajectory)/(true max−true min reward) over the held-out pool. Stop if the true reward range is zero. Held-out outcomes are assessed only, never used for query/policy selection.

Primary: mean final-round normalized regret difference, joint-MI minus softmax-only-MI, at lapse0.3 across32paired seeds. Negative means lower regret. Descriptive paired seed bootstrap10,000draws, seed20261212, percentile indices249/9749. Report all three lapse conditions and all three arms, including clean-response regressions; do not choose a favorable condition after seeing results. Secondary: full regret curves, final arm means, paired wins/losses/ties(tolerance1e−12), repeated-query counts and estimated lapse. No population human generalization, confidence-calibrated posterior or superiority across environments claim.

Freeze runner before execution. Save environment versions, source hashes, protocol commit, trajectories/features, query indices, response draws, posterior summaries and all learning curves. Refuse first-output overwrite. Independent checks must reconstruct Gym dynamics, features, held-out choices, posterior updates/query objectives for selected full traces, aggregate arithmetic and bootstrap intervals. Website must distinguish measured simulation results from a visitor's local preference exercise. Preserve null/negative outcomes and limitations. No email sending.
