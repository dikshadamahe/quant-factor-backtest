import pytest
from click.testing import CliRunner
from quantfactor.cli import main

def test_cli_validate_data():
    runner = CliRunner()
    result = runner.invoke(main, ["validate-data", "--num-assets", "10", "--num-days", "50"])
    assert result.exit_code == 0
    assert "Data Validation Status: PASSED" in result.output

def test_cli_build_factors():
    runner = CliRunner()
    result = runner.invoke(main, ["build-factors", "--factor-name", "momentum"])
    assert result.exit_code == 0
    assert "Successfully computed factor panel" in result.output

def test_cli_analyze_factor():
    runner = CliRunner()
    result = runner.invoke(main, ["analyze-factor", "--factor-name", "momentum"])
    assert result.exit_code == 0
    assert "Factor Diagnostics" in result.output

def test_cli_run_backtest():
    runner = CliRunner()
    result = runner.invoke(main, ["run-backtest", "--config", "configs/momentum_baseline.yaml"])
    assert result.exit_code == 0
    assert "Backtest Results" in result.output
