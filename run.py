"""Run the experiment. Finished steps are skipped.

python run.py            download, build the table, check for leakage, tune, rehearse
python run.py --fresh    rebuild and retune first (saved downloads are kept)
python run.py --final    also score the untouched test period (happens once)
"""
import subprocess
import sys

from gb import config, dataset, download, experiment, report


def main():
    config.RESULTS.mkdir(exist_ok=True)
    if "--fresh" in sys.argv:
        if (config.RESULTS / "test_scores.json").exists():
            sys.exit("The test has been scored, so retuning now would not be honest. Stopping.")
        for f in [config.DATASET, *config.RESULTS.glob("tun*")]:
            f.unlink(missing_ok=True)
    if not config.DATASET.exists():
        download.main()
        dataset.main()
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
    if not (config.RESULTS / "tuning.json").exists():
        experiment.tune()
    experiment.evaluate("tune")
    if "--final" in sys.argv:
        experiment.evaluate("test")
    report.main()


if __name__ == "__main__":
    main()
