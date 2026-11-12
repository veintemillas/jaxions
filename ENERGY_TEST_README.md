# Exact-energy pilot campaign

This pilot runs uniform 2DCYL loops at `R0/L=1/4` for
`msR0 = 16, 24, 32, 48, 64`.  Ordinary outputs contain only the exact energy
measurement (`MEAS_ENERGY=256`).  Two selected outputs also save the complete
cylindrical field (`MEAS_ENERGY|MEAS_3DMAP=4352`).  No spectra, maps, string
finding, AMR, or absorbing sponge are requested.

From a notebook in this directory:

```python
import importlib, energy_campaign_test as ec
importlib.reload(ec)
ec.MANIFEST
ec.run_all(ranks=1, threads=8, overwrite=False)
```

For a short first check:

```python
ec.run_all(ranks=1, threads=8, overwrite=False, selected=[16])
```

Afterward:

```python
import importlib, read_energy_campaign as reader
importlib.reload(reader)
history = reader.load_all()
summary = reader.plot(history)
summary
```

The two saved configurations are the midpoint between focus and `pi*R0`, and
the final `pi*R0` state.  They can later be reopened for spatial masks and
spectra without rerunning the evolution.
