# Setuav fork of NeuralFoil

This fork runs the NeuralFoil 0.4.10 models in [PyThrust](https://github.com/Setuav/PyThrust)
using Python 3.10+ and NumPy 2+. Install with `pip install setuav-neuralfoil` and import
`setuav_neuralfoil`. It can coexist with the upstream `neuralfoil` package.

```python
import setuav_neuralfoil as nf

aero = nf.get_aero_from_naca("23012", alpha=4.0, Re=200_000, mach=0.2)
```

- `geometry` provides four- and five-digit NACA profiles, Selig and Lednicer file readers,
  normalization and Kulfan fitting. Coordinates, Kulfan parameters, NACA designations via
  `get_aero_from_naca()` and `.dat` files all work with NumPy alone.
- `get_aero_from_airfoil()` and CasADi inputs require `pip install "setuav-neuralfoil[asb]"`.
- The upstream 0.4 entry points default to `model_size="large"` and take keyword arguments
  after `Re`. The fork's `get_aero_from_naca()` retains its previous argument order and
  `"xlarge"` default. Specify the same size when comparing entry points.

## Development

Run `uv run --no-dev --extra test pytest tests/inference tests/test_geometry.py tests/test_numpy_core.py`.
Add `--extra asb` before `pytest` to exercise AeroSandbox and CasADi. Training requires Python 3.11+.
Tests import `neuralfoil` from the source tree. Hatch renames the package when building the wheel.

The fourth version component identifies the fork release. Publishing a GitHub release from
`setuav` triggers the fork's test, wheel check and PyPI publishing workflow.

The upstream discussion about optional AeroSandbox support is
[NeuralFoil #29](https://github.com/peterdsharpe/NeuralFoil/issues/29).
