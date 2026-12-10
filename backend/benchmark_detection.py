import argparse
import json
import platform
import sys

from datetime import datetime, timezone
from pathlib import Path

import onnxruntime

from backend.config import settings
from backend.services.image_loader import (
    ImageLoader,
    ImageLoadError,
)

from backend.services.detector import ScrfdDetector

from backend.services.pipeline_benchmark import (
    PipelineBenchmark,
)


def load_dataset(
    dataset_path: Path,
) -> list:

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_path}"
        )

    if not dataset_path.is_dir():
        raise ValueError(
            "Dataset path must be a directory."
        )

    loader = ImageLoader()

    supported_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }

    image_paths = sorted(
        path
        for path in dataset_path.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower() in supported_extensions
        )
    )

    if not image_paths:
        raise ValueError(
            "No supported images found in dataset directory."
        )

    loaded_images = []

    failed_images = []

    for image_path in image_paths:

        try:

            loaded_image = loader.load_path(
                image_path
            )

            loaded_images.append(
                loaded_image
            )

        except ImageLoadError as exc:

            failed_images.append(
                {
                    "filename": image_path.name,
                    "error": str(exc),
                }
            )

    if not loaded_images:
        raise RuntimeError(
            "No valid images could be loaded."
        )

    print(
        f"Discovered images: {len(image_paths)}"
    )

    print(
        f"Successfully loaded: {len(loaded_images)}"
    )

    print(
        f"Failed to load: {len(failed_images)}"
    )

    return loaded_images, failed_images


def build_parser():

    parser = argparse.ArgumentParser(
        description="Benchmark the SCRFD face detection pipeline."
    )

    parser.add_argument(
        "--images",
        type=Path,
        required=True,
        help="Directory containing wedding photographs.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("backend/data/benchmark_report.json"),
        help="Path for the JSON benchmark report.",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of warmup images.",
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override SCRFD CPU thread count.",
    )

    return parser


def main():

    parser = build_parser()

    args = parser.parse_args()

    if args.warmup < 0:
        parser.error(
            "Warmup count cannot be negative."
        )

    if args.threads is not None and args.threads <= 0:
        parser.error(
            "CPU thread count must be greater than zero."
        )

    print("\n===================================")
    print(" WEDDING ALBUM AI - SCRFD BENCHMARK")
    print("===================================\n")

    print("Loading dataset...")

    images, loading_errors = load_dataset(
        args.images
    )

    print("\nInitializing SCRFD detector...")

    detector = ScrfdDetector()

    if args.threads is not None:

        from backend.services.scrfd_runtime import ScrfdRuntime

        detector = ScrfdDetector(
            runtime=ScrfdRuntime(
                cpu_threads=args.threads
            )
        )

    metadata = detector.load()

    print("\nModel loaded successfully.")

    print(
        f"Model: {metadata.model_path.name}"
    )

    print(
        f"Execution providers: {metadata.providers}"
    )

    print(
        f"CPU threads: {args.threads or settings.scrfd_cpu_threads}"
    )

    print(
        f"Dataset images: {len(images)}"
    )

    print(
        f"Warmup runs: {args.warmup}"
    )

    print("\nRunning benchmark...\n")

    benchmark = PipelineBenchmark(
        detector=detector
    )

    report = benchmark.run(
        images=images,
        warmup_runs=args.warmup,
    )

    report_data = report.to_dict()

    report_data["metadata"] = {
        "application": settings.app_name,
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "onnxruntime_version": onnxruntime.__version__,
        "execution_providers": list(metadata.providers),
        "cpu_threads": args.threads or settings.scrfd_cpu_threads,
        "model_path": str(metadata.model_path),
        "model_input_shape": [
            str(value)
            for value in metadata.input_shape
        ],
        "dataset_directory": str(args.images.resolve()),
    }

    report_data["dataset_loading_errors"] = loading_errors

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            report_data,
            indent=4,
        ),
        encoding="utf-8",
    )

    summary = report.summary

    print("\n===================================")
    print(" BENCHMARK RESULTS")
    print("===================================\n")

    print(
        f"Total images: {summary.total_images}"
    )

    print(
        f"Successful: {summary.successful_images}"
    )

    print(
        f"Failed: {summary.failed_images}"
    )

    print(
        f"Total faces detected: {summary.total_faces}"
    )

    print(
        f"Average latency: {summary.average_latency_ms:.2f} ms"
    )

    print(
        f"Median latency: {summary.median_latency_ms:.2f} ms"
    )

    print(
        f"P95 latency: {summary.p95_latency_ms:.2f} ms"
    )

    print(
        f"Minimum latency: {summary.minimum_latency_ms:.2f} ms"
    )

    print(
        f"Maximum latency: {summary.maximum_latency_ms:.2f} ms"
    )

    print(
        f"Images per second: {summary.images_per_second:.4f}"
    )

    print(
        f"Faces per second: {summary.faces_per_second:.4f}"
    )

    print("\n===================================")

    print(
        f"Report saved to: {args.output.resolve()}"
    )

    print("===================================\n")


if __name__ == "__main__":
    main()