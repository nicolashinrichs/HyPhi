# Pseudo-pairs under a shared input

When every dyad hears the same input, for example the same story played to caregiver and child, part
of the inter-brain synchrony comes from the input alone. Pseudo-pairs measure that part: the
caregiver of one dyad is paired with the child of another dyad that heard the same input on the
same timeline. Whatever synchrony the pseudo-pairs keep is driven by the input; the excess in the
real pairs is the interaction.

`hyphi.null_models.dyad_subject_swap` builds the pseudo-pairs. It takes an array of shape
`(n_dyads, 2, n_channels, T)`, where axis 1 holds subject A (0, here the caregiver) and subject B
(1, the child), and gives each dyad the child of another dyad, so that no dyad keeps its own. Pass
it only dyads that share the input and its timing. With several stories or several start times,
call it once per group.

The example simulates twelve caregiver-child dyads who hear one story. Each person's phase follows
the story with their own jitter, and the two members of a dyad share a slow drift, which stands in
for their interaction.

```python
import numpy as np

from hyphi.modeling.windowing import compute_plv_matrix
from hyphi.null_models import dyad_subject_swap

rng = np.random.default_rng(7)
n_dyads, n_ch, n_t = 12, 4, 2000
t = np.arange(n_t) / 250.0  # 8 s at 250 Hz

# One story, heard by every dyad on the same timeline: a shared input phase.
story = 2 * np.pi * 6.0 * t + np.cumsum(rng.normal(0, 0.05, n_t))

phases = np.empty((n_dyads, 2, n_ch, n_t))  # axis 1: 0 = caregiver, 1 = child
for d in range(n_dyads):
    # Interaction: a slow phase drift that only the caregiver and child of this dyad share.
    shared = np.cumsum(rng.normal(0, 0.03, n_t))
    for s in range(2):
        for c in range(n_ch):
            noise = rng.normal(0, 0.8, n_t)  # each person's own phase jitter
            phases[d, s, c] = story + shared + noise


def inter_plv(dyad_phases):
    """Mean caregiver-child PLV over the cross-brain block."""
    stacked = dyad_phases.reshape(2 * n_ch, n_t)
    return compute_plv_matrix(stacked)[:n_ch, n_ch:].mean()


real = np.array([inter_plv(phases[d]) for d in range(n_dyads)])
pseudo = dyad_subject_swap(phases, rng=rng)  # each caregiver with another dyad's child
fake = np.array([inter_plv(pseudo[d]) for d in range(n_dyads)])
print(f"real pairs   {real.mean():.2f}")
print(f"pseudo-pairs {fake.mean():.2f}")
assert real.mean() > fake.mean()
```

The real pairs give a mean inter-brain PLV of about 0.53 and the pseudo-pairs about 0.40. The 0.40
is what the shared story alone produces. Compare any inter-brain measure, for example curvature at
a matched graph density, against the same pseudo-pair baseline.
