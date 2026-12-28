"""Run the experiment. Finished steps are skipped.

python run.py            download, build the table, tune, test for leakage
python run.py --final    also score the untouched test period (happens once)
"""
import subprocess
import sys

from gb import config, dataset, download, experiment


def main():
    config.RESULTS.mkdir(exist_ok=True)
    if not config.DATASET.exists():
        download.main()
        dataset.main()
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
    if not (config.RESULTS / "tuning.json").exists():
        experiment.tune()
    if "--final" in sys.argv:
        experiment.final()


if __name__ == "__main__":
    main()
