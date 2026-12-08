"""Move data to and from Kaggle with the official CLI.

Kaggle has no Drive-style live mount. A notebook reads its inputs from
``/kaggle/input/<dataset>`` and writes to ``/kaggle/working``, which Kaggle
keeps as the kernel's output. The round trip is therefore explicit: push the
processed tables as a dataset version, run the notebook, then pull the kernel
output back into ``results/kaggle/<run-id>/``.

Only explicitly allowlisted processed tables and reports are pushed. Auxiliary
labels require an opt-in; raw archives, personal reports, and credentials never
enter the dataset or source snapshot.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

from src.data.loaders import GEOMETRY_TABLE, LOAD_REPORT, POLARS_TABLE

PUSH_FILES = (GEOMETRY_TABLE, POLARS_TABLE, LOAD_REPORT)
AUXILIARY_PUSH_FILES = ("airfoil_auxiliary.csv", "auxiliary_report.json")
DEFAULT_PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
DEFAULT_RESULTS = Path(__file__).resolve().parents[2] / "results" / "kaggle"
DEFAULT_SOURCE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NOTEBOOK = (
    Path(__file__).resolve().parents[2] / "notebooks" / "v2_experiment_kaggle.ipynb"
)
# Kaggle refs are "owner/slug"; both parts allow letters, digits, and dashes.
REFERENCE = re.compile(r"^[A-Za-z0-9][\w-]{0,59}/[A-Za-z0-9][\w-]{0,59}$", re.ASCII)


def _reference(value: str, label: str) -> str:
    if not isinstance(value, str) or not REFERENCE.match(value):
        raise ValueError(f"{label} must look like 'owner/slug', got {value!r}.")
    return value


def _title(reference: str, minimum: int) -> str:
    """Derive a display title from a slug, padded to Kaggle's minimum length."""
    slug = reference.split("/", 1)[1].replace("-", " ").replace("_", " ").strip()
    return (slug.title() or "Airfoil tables").ljust(minimum, ".")


def _run(command: list[str], runner=subprocess.run) -> str:
    """Invoke the Kaggle CLI, turning its failures into actionable messages."""
    try:
        environment = os.environ.copy()
        # The CLI deletes this key even when authentication used its token file.
        environment.setdefault("KAGGLE_API_TOKEN", "")
        completed = runner(command, check=True, capture_output=True, text=True, env=environment)
    except FileNotFoundError as error:
        raise RuntimeError(
            "The kaggle CLI is not installed. Run `pip install kaggle`, then save an API "
            "token to ~/.kaggle/kaggle.json from your Kaggle account settings."
        ) from error
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or "").strip()
        raise RuntimeError(f"`{' '.join(command)}` failed: {detail}") from error
    output = completed.stdout or ""
    # Some Kaggle CLI releases print API rejections but still exit with code 0.
    if "kernel push error:" in output.lower():
        raise RuntimeError(output.strip())
    return output


def stage_dataset(dataset: str, staging_dir: Path, processed_dir: Path = DEFAULT_PROCESSED,
                  *, include_auxiliary: bool = False) -> Path:
    """Copy just the pushable files into a clean folder with Kaggle metadata.

    Staging matters: ``kaggle datasets version`` uploads a whole directory, and
    ``data/processed`` also holds the multi-gigabyte intermediates we keep local.
    """
    _reference(dataset, "dataset")
    processed_dir, staging_dir = Path(processed_dir), Path(staging_dir)
    files = PUSH_FILES + (AUXILIARY_PUSH_FILES if include_auxiliary else ())
    missing = [name for name in files if not (processed_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {processed_dir}. Run `python -m src.data.loaders` first."
        )
    if staging_dir.exists() and any(staging_dir.iterdir()):
        raise ValueError("Dataset staging directory must be empty; unrelated files must not be uploaded.")
    staging_dir.mkdir(parents=True, exist_ok=True)
    for name in files:
        shutil.copy2(processed_dir / name, staging_dir / name)
    (staging_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": dataset,
                "title": _title(dataset, 6),
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return staging_dir


def push_tables(
    dataset: str,
    processed_dir: Path = DEFAULT_PROCESSED,
    message: str | None = None,
    create: bool = False,
    runner=subprocess.run,
    *, include_auxiliary: bool = False,
) -> str:
    """Upload the processed tables as a new dataset version.

    Pass ``create=True`` the first time, when the dataset does not exist yet.
    """
    staging = Path(processed_dir) / ".kaggle-upload"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        stage_dataset(dataset, staging, processed_dir, include_auxiliary=include_auxiliary)
        if create:
            command = ["kaggle", "datasets", "create", "-p", str(staging), "--dir-mode", "skip"]
        else:
            note = message or f"v2 tables {datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
            command = ["kaggle", "datasets", "version", "-p", str(staging), "-m", note,
                       "--dir-mode", "skip"]
        return _run(command, runner)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _source_cell(source_root: Path, accelerator: str, machine_shape: str | None = None,
                 study_mode: str = "accuracy") -> dict:
    """Embed an allowlisted source snapshot, never data, credentials, or weights."""
    root = Path(source_root)
    files = [*root.glob("src/**/*.py"), *root.glob("tests/**/*.py")]
    files.append(root / "src/geometry/naca6_profiles.csv")  # Public coordinate mapping constants.
    files += [*root.glob("configs/accuracy_baseline/*.json"),
              *root.glob("configs/accuracy_baseline/*.csv")]
    files += [root / name for name in (
        "configs/frozen_split.json", "configs/config.yaml", "requirements.txt",
        "requirements-kaggle.txt", "pyproject.toml",
        "notebooks/v2_experiment_kaggle.ipynb",
    )]
    if not (root / "src" / "training" / "comparison.py").is_file():
        raise FileNotFoundError(f"Training source not found in {root}.")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            if path.is_file():
                entry = zipfile.ZipInfo(path.relative_to(root).as_posix())
                entry.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(entry, path.read_bytes())
    contents = buffer.getvalue()
    digest = hashlib.sha256(contents).hexdigest()
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
    code = (
        "from pathlib import Path\n"
        "import base64, hashlib, io, tempfile, zipfile\n"
        f"KAGGLE_ACCELERATOR = {accelerator!r}\n"
        f"KAGGLE_MACHINE_SHAPE = {machine_shape!r}\n"
        f"KAGGLE_STUDY_MODE = {study_mode!r}\n"
        f"BUNDLED_SOURCE_SHA256 = {digest!r}\n"
        f"BUNDLED_GIT_REVISION = {revision!r}\n"
        f"_source_archive = base64.b64decode({base64.b64encode(contents).decode('ascii')!r})\n"
        "assert hashlib.sha256(_source_archive).hexdigest() == BUNDLED_SOURCE_SHA256\n"
        "BUNDLED_SOURCE_DIR = Path(tempfile.mkdtemp(prefix='airfoil-source-'))\n"
        "with zipfile.ZipFile(io.BytesIO(_source_archive)) as _archive:\n"
        "    _archive.extractall(BUNDLED_SOURCE_DIR)\n"
        "del _source_archive\n"
        "print('Bundled source SHA256:', BUNDLED_SOURCE_SHA256)\n"
    )
    return {
        "cell_type": "code", "id": "kaggle-source-bundle", "execution_count": None, "metadata": {},
        "outputs": [], "source": code.splitlines(keepends=True),
    }


def stage_kernel(
    kernel: str,
    dataset: str,
    staging_dir: Path,
    notebook: Path = DEFAULT_NOTEBOOK,
    private: bool = True,
    *,
    accelerator: str = "gpu",
    machine_shape: str | None = None,
    source_root: Path = DEFAULT_SOURCE_ROOT,
    study: bool = False,
    auxiliary_study: bool = False,
    fold_study: bool = False,
    input_scaling_study: bool = False,
    selective_scaling_study: bool = False,
) -> Path:
    """Write the notebook and its ``kernel-metadata.json`` into a clean folder.

    GPU is requested by default. The source snapshot travels in the notebook,
    so uncommitted improvements run without a GitHub push; its hash is recorded.
    """
    _reference(kernel, "kernel")
    _reference(dataset, "dataset")
    if accelerator not in ("gpu", "cpu"):
        raise ValueError("accelerator must be 'gpu' or 'cpu'.")
    if machine_shape and accelerator != "gpu":
        raise ValueError("machine_shape requires the GPU accelerator.")
    if sum((study, auxiliary_study, fold_study, input_scaling_study, selective_scaling_study)) > 1:
        raise ValueError("Choose only one study mode; study flags cannot be combined.")
    notebook, staging_dir = Path(notebook), Path(staging_dir)
    if not notebook.is_file():
        raise FileNotFoundError(f"Notebook not found: {notebook}")
    if staging_dir.exists() and any(staging_dir.iterdir()):
        raise ValueError("Kernel staging directory must be empty; unrelated files must not be uploaded.")
    staging_dir.mkdir(parents=True, exist_ok=True)
    document = json.loads(notebook.read_text(encoding="utf-8"))
    if auxiliary_study or fold_study or input_scaling_study or selective_scaling_study:
        queue = next((cell for cell in document["cells"] if cell.get("id") == "v2-queue"), None)
        if queue is None:
            raise ValueError("Development study mode requires the v2-queue notebook cell.")
        queue["source"] = [
            "print('Geometry-fold study: 3 folds x 3 seeds x 2 arms = 18 fits.')\n",
            "print('Ensembles reuse the fold models; seed 42 is the fixed reference, not the best seed.')\n",
            "print('Only canonical training geometries are used; validation and test are not scored.')\n",
        ] if fold_study else [
            "print('Cdp auxiliary study: 6 development fits, then 6 confirmation fits.')\n",
            "print('Paired seeds 42/43/44: unchanged Huber baseline versus auxiliary weight 0.1.')\n",
            "print('Decisions use training-only development tail gates; test is an audit only.')\n",
        ]
        if input_scaling_study:
            queue["source"] = [
                "print('Input-scaling study: 3 folds x 3 seeds x 2 arms = 18 fits.')\n",
                "print('Cdp weight 0.1 in both arms; standard versus profile_rms_floor.')\n",
                "print('Paired ensemble gates, raw clipping diagnostics, and pooled OOF R-squared; ' "
                "'canonical validation/test are never scored.')\n",
            ]
            notes = next((cell for cell in document["cells"] if cell.get("id") == "queue-notes"), None)
            if notes is not None:
                notes["source"] = [
                    "## Paired geometry input-scaling study\n\n",
                    "Both Cdp arms use identical training-only geometry folds, seeds, loss, "
                    "and stopping rules. Only sampled-profile scale denominators change. "
                    "The floor is the RMS of inner-fit profile standard deviations; "
                    "descriptor/flow scales and production defaults remain unchanged.\n\n",
                    "Compare ensemble to ensemble. Preserve every evaluation row and raw "
                    "fitting-space prediction before clipping. A relative gate pass cannot "
                    "override member clipping or nonpositive per-fold primary R-squared. "
                    "These are minimum sanity checks, not a production guarantee.\n",
                ]
        if selective_scaling_study:
            queue["source"] = [
                "print('Selective-scaling study: 3 folds x 3 seeds x 2 arms = 18 fresh fits.')\n",
                "print('Cdp weight 0.1 in both arms; standard versus profile_rms_floor_1pct.')\n",
                "print('Fixed 1% RMS scale floor, not 1% accuracy; unchanged paired gates and numerical safety.')\n",
                "print('Only canonical training geometries are used; validation and test are never scored.')\n",
            ]
            notes = next((cell for cell in document["cells"] if cell.get("id") == "queue-notes"), None)
            if notes is not None:
                notes["source"] = [
                    "## Paired selective input-scaling study\n\n",
                    "18 fresh fits compare standard versus profile_rms_floor_1pct, with Cdp "
                    "weight 0.1 in both arms. Identical training-only geometry folds, seeds, "
                    "loss, and stopping rules isolate this one frozen preprocessing change.\n\n",
                    "For varying sampled thickness/camber coordinates only, the scale floor "
                    "is fixed at 1% of the RMS of inner-fit profile standard deviations "
                    "after reflection. This is a 1% RMS scale floor, not 1% accuracy. "
                    "Descriptor/flow scales and production defaults remain unchanged; "
                    "there is no ratio tuning or sweep.\n\n",
                    "Compare ensemble to ensemble using the same relative gates, raw clipping "
                    "diagnostics, and positive per-fold primary R-squared sanity checks. "
                    "Keep every evaluation row and raw fitting-space prediction before clipping. "
                    "Canonical validation/test remain unscored; passing is not a production guarantee.\n",
                ]
    if study or auxiliary_study or fold_study or input_scaling_study or selective_scaling_study:
        # Reuse bootstrap/preflight/data loading, but let the study orchestrator
        # freeze all choices before evaluation. Never run the ordinary test cells.
        train_index = next((i for i, cell in enumerate(document["cells"])
                            if cell.get("id") == "v2-train"), None)
        if train_index is None:
            raise ValueError("Study mode requires the v2-train notebook cell.")
        cell = document["cells"][train_index]
        source = "".join(cell["source"])
        marker = "validation_results = compare_models("
        if marker not in source:
            raise ValueError("Study mode could not locate the standard training entry point.")
        module, function = (("fold_study", "run_selective_scaling_fold_study") if selective_scaling_study else
                            ("fold_study", "run_input_scaling_fold_study") if input_scaling_study else
                            ("fold_study", "run_fold_study") if fold_study else
                            ("auxiliary_study", "run_auxiliary_study") if auxiliary_study else
                            ("study", "run_study"))
        source = source.split(marker, 1)[0] + (
            f"from src.training.{module} import {function}\n"
            f"{function}(split, feature_columns, target_columns, RUN_OUTPUT,\n"
            "          run_metadata=run_metadata,\n"
            "          device='cuda' if ACCELERATOR == 'gpu' else 'cpu')\n"
            "print(f'Controlled study artifacts: {RUN_OUTPUT}')\n"
        )
        cell["source"] = source.splitlines(keepends=True)
        document["cells"] = document["cells"][:train_index + 1]
    mode = ("selective_scaling" if selective_scaling_study else "input_scaling" if input_scaling_study
            else "folds" if fold_study
            else "auxiliary" if auxiliary_study else "controlled" if study else "accuracy")
    document["cells"].insert(0, _source_cell(source_root, accelerator, machine_shape, mode))
    (staging_dir / notebook.name).write_text(
        json.dumps(document, indent=1) + "\n", encoding="utf-8",
    )
    (staging_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": kernel,
                "title": _title(kernel, 5),
                "code_file": notebook.name,
                "language": "python",
                "kernel_type": "notebook",
                "is_private": bool(private),
                "enable_gpu": accelerator == "gpu",
                "enable_tpu": False,
                "enable_internet": True,
                "dataset_sources": [dataset],
                "competition_sources": [],
                "kernel_sources": [],
                **({"machine_shape": machine_shape} if machine_shape else {}),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return staging_dir


def dataset_status(dataset: str, runner=subprocess.run) -> str:
    """Report whether a dataset's latest version has finished processing."""
    _reference(dataset, "dataset")
    return _run(["kaggle", "datasets", "status", dataset], runner).strip()


def push_kernel(
    kernel: str,
    dataset: str,
    notebook: Path = DEFAULT_NOTEBOOK,
    private: bool = True,
    runner=subprocess.run,
    *,
    accelerator: str = "gpu",
    machine_shape: str | None = None,
    source_root: Path = DEFAULT_SOURCE_ROOT,
    study: bool = False,
    auxiliary_study: bool = False,
    fold_study: bool = False,
    input_scaling_study: bool = False,
    selective_scaling_study: bool = False,
) -> str:
    """Upload the notebook and queue a run.

    Pushing *is* what starts execution on Kaggle: there is no separate run verb.
    Pushing creates another version; it does not cancel older active versions.

    The dataset is checked for readiness first. Kaggle accepts a
    ``dataset_sources`` entry for a dataset whose first version is still
    processing, then mounts nothing, so the notebook fails on an empty
    ``/kaggle/input`` minutes later with no hint as to why.
    """
    if sum((study, auxiliary_study, fold_study, input_scaling_study, selective_scaling_study)) > 1:
        raise ValueError("Choose only one study mode; study flags cannot be combined.")
    status = dataset_status(dataset, runner)
    if "ready" not in status.lower():
        raise RuntimeError(
            f"Dataset {dataset} reports {status!r}, not ready. Attaching a dataset whose "
            "version is still processing mounts nothing, and the run fails later with an "
            "empty /kaggle/input. Wait for 'ready' and push again."
        )
    staging = Path(tempfile.mkdtemp(prefix="kaggle-kernel-"))
    try:
        stage_kernel(
            kernel, dataset, staging, notebook, private, accelerator=accelerator,
            machine_shape=machine_shape, source_root=source_root,
            study=study, auxiliary_study=auxiliary_study, fold_study=fold_study,
            input_scaling_study=input_scaling_study,
            selective_scaling_study=selective_scaling_study,
        )
        return _run(["kaggle", "kernels", "push", "-p", str(staging)], runner)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def kernel_status(kernel: str, runner=subprocess.run) -> str:
    """Report whether the queued run is still running, complete, or errored."""
    _reference(kernel, "kernel")
    return _run(["kaggle", "kernels", "status", kernel], runner)


def pull_run(
    kernel: str,
    destination_root: Path = DEFAULT_RESULTS,
    run_id: str | None = None,
    runner=subprocess.run,
) -> Path:
    """Download a kernel's output into a fresh ``results/kaggle/<run-id>/``.

    Each pull lands in its own directory and an existing one is never
    overwritten, so a finished run cannot be clobbered by a later partial pull.
    """
    _reference(kernel, "kernel")
    run_id = run_id or f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    if not re.fullmatch(r"[\w-]{1,64}", run_id, re.ASCII):
        raise ValueError(f"run_id must be a short alphanumeric name, got {run_id!r}.")
    destination = Path(destination_root) / run_id
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; pass a different run_id.")
    destination.mkdir(parents=True)
    try:
        _run(["kaggle", "kernels", "output", kernel, "-p", str(destination)], runner)
    except Exception:
        # Leave no empty or half-filled directory behind on failure.
        shutil.rmtree(destination, ignore_errors=True)
        raise
    if not any(destination.iterdir()):
        shutil.rmtree(destination, ignore_errors=True)
        raise RuntimeError(
            f"{kernel} produced no output files. Check that the notebook finished successfully."
        )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    push = subcommands.add_parser("push", help="Upload the processed tables as a dataset version.")
    push.add_argument("dataset", help="Kaggle dataset ref, e.g. yourname/airfoil-ml-surrogate-v2.")
    push.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED)
    push.add_argument("-m", "--message", help="Version note recorded on Kaggle.")
    push.add_argument("--create", action="store_true", help="Create the dataset for the first time.")
    push.add_argument("--include-auxiliary", action="store_true", help="Also upload the audited Cdp sidecar and report.")

    kernel = subcommands.add_parser("kernel", help="Upload the notebook and queue a run.")
    kernel.add_argument("kernel", help="Kaggle kernel ref, e.g. yourname/airfoil-v2-experiment.")
    kernel.add_argument("--dataset", required=True, help="Tables dataset to attach as input.")
    kernel.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    kernel.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    mode = kernel.add_mutually_exclusive_group()
    mode.add_argument("--study", action="store_true", help="Run the controlled seed, loss-sweep, and leakage study.")
    mode.add_argument("--auxiliary-study", action="store_true", help="Run paired Cdp supervision with development-only tail gates.")
    mode.add_argument("--fold-study", action="store_true", help="Run training-only geometry folds and ensemble evaluation.")
    mode.add_argument("--input-scaling-study", action="store_true", help="Run the paired Cdp geometry-input-scaling study.")
    mode.add_argument(
        "--selective-scaling-study", action="store_true",
        help="Run 18 fresh paired Cdp fits with the fixed 1% RMS scale floor, not 1% accuracy.",
    )
    kernel.add_argument(
        "--machine-shape", help="Optional Kaggle GPU type, e.g. NvidiaTeslaT4 or NvidiaL4.",
    )
    kernel.add_argument(
        "--public", action="store_true", help="Publish the notebook instead of keeping it private.",
    )

    status = subcommands.add_parser("status", help="Check a queued or finished run.")
    status.add_argument("kernel", help="Kaggle kernel ref.")

    pull = subcommands.add_parser("pull", help="Download a kernel's output files.")
    pull.add_argument("kernel", help="Kaggle kernel ref, e.g. yourname/airfoil-v2-experiment.")
    pull.add_argument("--destination", type=Path, default=DEFAULT_RESULTS)
    pull.add_argument("--run-id", help="Subdirectory name; defaults to a UTC timestamp.")

    args = parser.parse_args()
    try:
        if args.command == "push":
            output = push_tables(args.dataset, args.processed_dir, args.message, args.create,
                                 include_auxiliary=args.include_auxiliary)
            files = PUSH_FILES + (AUXILIARY_PUSH_FILES if args.include_auxiliary else ())
            print(output.strip() or f"Pushed {list(files)} to {args.dataset}.")
        elif args.command == "kernel":
            output = push_kernel(
                args.kernel, args.dataset, args.notebook, private=not args.public,
                accelerator=args.accelerator, machine_shape=args.machine_shape,
                study=args.study, auxiliary_study=args.auxiliary_study, fold_study=args.fold_study,
                input_scaling_study=args.input_scaling_study,
                selective_scaling_study=args.selective_scaling_study,
            )
            print(output.strip() or f"Pushed {args.notebook.name} to {args.kernel}.")
            print(f"Track it with: python -m src.utils.kaggle_sync status {args.kernel}")
        elif args.command == "status":
            print(kernel_status(args.kernel).strip())
        else:
            destination = pull_run(args.kernel, args.destination, args.run_id)
            for path in sorted(destination.iterdir()):
                print(f"Local report: {path}")
            print(f"Kernel output ready in {destination}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Kaggle transfer failed: {error}\n")


if __name__ == "__main__":
    main()
