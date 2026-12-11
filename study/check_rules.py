"""Analytic checks for reward-only MI and response orientation."""
import numpy as np
from experiment import entropy,information
posterior=np.array([[.5],[.5]])
probs=np.array([[[.9]],[[.1]]])
assert np.allclose(information(posterior,probs),1-entropy(.9))
# Nuisance-only uncertainty must not count as information about reward weights.
joint=np.full((2,2),.25)
nuisance=np.array([[[.9],[.5]],[[.9],[.5]]])
assert np.allclose(information(joint,nuisance),0,atol=1e-12)
updated=posterior*probs[:,:,0];updated/=updated.sum()
assert np.allclose(updated[:,0],[.9,.1])
print('Analytic MI, nuisance marginalization and response orientation checks pass.')
