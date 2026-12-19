# Baseline vs. vanilla REINFORCE

I compared vanilla REINFORCE with the learned value baseline on seeds 0, 1, and
2 for 500 episodes each. As a rough measure of learning speed, I used the first
episode where the 50-episode rolling mean reached 450 steps. Vanilla reached
that mark on two seeds (episodes 177 and 193); the third did not reach it.
With the baseline, all three seeds reached it (episodes 142, 169, and 233).
So the baseline was not consistently faster, but it reached the target on all
three seeds in this run.

The mean episode length over the final 50 episodes was 402.5 steps for vanilla
and 435.8 with the baseline. The standard deviation of those three seed means
was 143.3 steps for vanilla and 80.4 with the baseline, suggesting the baseline
made the outcomes less dependent on the seed. This is only three seeds, so the
results are suggestive rather than conclusive.

Subtracting a state-dependent baseline does not change the expected policy
gradient

Thus, using \(G_t - V(s_t)\) instead of \(G_t\) preserves the expected update.
If \(V(s_t)\) predicts returns well, it removes some state-related variation
from the return signal and can reduce gradient variance. Less noisy updates can
make learning more consistent, although they do not guarantee faster learning.
