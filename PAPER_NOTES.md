# APReL reading and extension intake

Read the complete five-page APReL paper, arXiv 2108.07259v2 (4 January 2022), extracted lines 1–329 including references. The diagram caption was read; this is not a visual reproduction of the figure. Authors: Erdem Bıyık, Aditi Talati and Dorsa Sadigh. This is an older methodological foundation, not a claim that it is the lab's latest publication. The current Stanford ILIAD publication page was also checked for research context.

APReL separates the environment and trajectory features, query type, user response model, posterior belief, query optimizer and assessment. Its modular design explicitly supports alternative user models and beliefs. The paper reviews mutual-information query selection, batch diversity, regret and other strategies. It does not claim that a softmax user describes every human response process.

Pinned official source: Stanford-ILIAD/APReL at 13a1e7f7d93899682a414ce7812f4749dfcbf317. Read the full README and simple example, plus the complete mutual-information function in acquisition_functions.py. The simple example uses MountainCarContinuous-v0 and three trajectory features: minimum position, maximum position and mean absolute velocity. It uses a softmax response model and asks a real user; no real user has been queried in this project.

Candidate extension, not yet run or established: compare a softmax-only preference learner with a joint reward-weight/lapse-rate learner under explicitly simulated response lapses, while holding trajectory features, query budget and random response draws fixed. Assess downstream selection regret on held-out trajectories, rather than only posterior reward-weight estimates. Include clean-response conditions and random-query controls so robustness is not asserted from one favorable noise setting.

The intended experiment would be a new finite simulated-user study inspired by the library. It would not reproduce the human demonstration in the README, re-run all library algorithms or establish behavior with real users. Exact trajectory generation, posterior grid, query selection and seed plan must be frozen before execution. No results or website exist yet.

Sources: https://arxiv.org/abs/2108.07259v2 ; https://github.com/Stanford-ILIAD/APReL/tree/13a1e7f7d93899682a414ce7812f4749dfcbf317 ; https://iliad.stanford.edu/publications/ .
