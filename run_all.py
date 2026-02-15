"""
Run the full project: train all 3 models, test, then generate accuracy table and plots.
Keep your TESS dataset inside the project (see below where to put it), then run:

    python run_all.py

Optional:
    python run_all.py --data_root "path/to/tess"
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def run(cmd, description):
    print("\n" + "=" * 60)
    print(description)
    print("=" * 60)
    ret = subprocess.run(cmd, shell=True)
    if ret.returncode != 0:
        print(f"Failed: {description}")
        sys.exit(ret.returncode)


def main():
    p = argparse.ArgumentParser(description="Run full pipeline: train, test, results, plots")
    p.add_argument(
        "--data_root",
        default=None,
        help="Path to TESS folder (folder containing OAF_angry, YAF_fear, etc). Default: auto-detect in project.",
    )
    p.add_argument("--skip_train", action="store_true", help="Skip training (use existing checkpoints)")
    p.add_argument("--skip_plots", action="store_true", help="Skip generating t-SNE plots")
    p.add_argument("--report", action="store_true", help="Generate PDF report after results and plots")
    args = p.parse_args()

    if args.data_root is None:
        from data.find_tess import find_tess_root
        data_root = find_tess_root()
        print(f"Data root: {data_root}")
        if not os.path.exists(data_root):
            tess_dir = PROJECT_ROOT / "data" / "tess"
            tess_dir.mkdir(parents=True, exist_ok=True)
            print("TESS folder not found. Put the dataset (folder with OAF_angry, YAF_fear, etc.) in:")
            print(f"  {tess_dir}")
            print('Or run:  python run_all.py --data_root "C:\\path\\to\\tess\\folder"')
            sys.exit(1)
        wav_count = sum(1 for _ in Path(data_root).rglob("*.wav"))
        if wav_count == 0:
            print(f"No .wav files in {data_root}. Put TESS folder there (with OAF_angry, YAF_fear, etc.).")
            print('Or run:  python run_all.py --data_root "C:\\path\\to\\tess\\folder"')
            sys.exit(1)
        print(f"Found {wav_count} .wav files.")
    else:
        data_root = args.data_root
        if not os.path.exists(data_root):
            print(f"Data root not found: {data_root}")
            sys.exit(1)

    data_root = os.path.abspath(data_root)

    if not args.skip_train:
        run(
            f'python -m models.speech_pipeline.train --data_root "{data_root}"',
            "1/3 Training Speech-only model",
        )
        run(
            f'python -m models.text_pipeline.train --data_root "{data_root}"',
            "2/3 Training Text-only model",
        )
        run(
            f'python -m models.fusion_pipeline.train --data_root "{data_root}"',
            "3/3 Training Fusion model",
        )

    run(
        f'python -m models.speech_pipeline.test --data_root "{data_root}"',
        "Testing Speech-only",
    )
    run(
        f'python -m models.text_pipeline.test --data_root "{data_root}"',
        "Testing Text-only",
    )
    run(
        f'python -m models.fusion_pipeline.test --data_root "{data_root}"',
        "Testing Fusion",
    )
    run(
        f'python Results/generate_all_results.py --data_root "{data_root}" --output_dir Results',
        "Generating accuracy table (all 3 variants)",
    )
    if not args.skip_plots:
        run(
            f'python Results/plots/generate_cluster_plots.py --data_root "{data_root}" --plots_dir Results/plots',
            "Generating t-SNE cluster plots",
        )
    if args.report:
        run("python Results/generate_report_pdf.py", "Generating PDF report")

    print("\n" + "=" * 60)
    print("Done. Check Results/ and Results/plots/")
    if args.report:
        print("Report: Results/Assignment2_Multimodal_Emotion_Recognition_Report.pdf")
    print("=" * 60)


if __name__ == "__main__":
    main()
