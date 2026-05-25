# Contributing to QuantFactor

Thank you for contributing to QuantFactor! We welcome contributions from quantitative researchers and software engineers.

## Development Setup

1. Clone the repository and navigate into the root directory:
   ```bash
   git clone https://github.com/dikshadamahe/quant-factor-backtest.git
   cd quant-factor-backtest
   ```

2. Create and activate a virtual environment (Python 3.10+):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install the package in editable mode with development dependencies:
   ```bash
   pip install -e .[dev]
   ```

## Running Tests

Run the complete pytest test suite:
```bash
pytest -v --cov=quantfactor
```

## Submitting a Custom Factor

1. Implement your factor subclass inside `src/quantfactor/factors/`.
2. Ensure it inherits from `quantfactor.factors.Factor` and overrides `_compute_raw(self, data: MarketDataContainer) -> pd.DataFrame`.
3. Register the factor in `src/quantfactor/factors/registry.py`.
4. Add unit tests for your factor in `tests/test_factors.py`.
5. Run `pytest` to confirm all tests pass before submitting a pull request.
