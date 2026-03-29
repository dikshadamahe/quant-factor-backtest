from pathlib import Path
from quantfactor.data.loader import DataLoader
from quantfactor.utils.logging import get_logger

logger = get_logger("script.generate_sample_data")

def main():
    logger.info("Generating synthetic 5-year multi-asset daily price panel...")
    market_data = DataLoader.generate_synthetic_market_data(num_assets=50, num_days=1260, seed=42)

    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    close_path = data_dir / "sample_prices.csv"
    volume_path = data_dir / "sample_volumes.csv"
    bench_path = data_dir / "sample_benchmark.csv"

    market_data.close.to_csv(close_path)
    if market_data.volume is not None:
        market_data.volume.to_csv(volume_path)
    if market_data.benchmark is not None:
        market_data.benchmark.to_csv(bench_path)

    logger.info(f"Saved sample market dataset to {data_dir.absolute()}")

if __name__ == "__main__":
    main()
