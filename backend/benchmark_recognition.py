import argparse
import json

from pathlib import Path

from backend.services.image_loader import (
    ImageLoader,
    ImageLoadError,
)

from backend.services.detector import ScrfdDetector

from backend.services.quality import (
    FaceQualityAssessor,
    QualityStatus,
)

from backend.services.face_aligner import FaceAligner

from backend.services.recognizer import FaceRecognizer

from backend.services.embedding_normalizer import (
    EmbeddingNormalizer,
)

from backend.services.recognition_benchmark import (
    RecognitionBenchmark,
)


SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}


def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the ArcFace CPU recognition pipeline "
            "using real wedding photographs."
        )
    )

    parser.add_argument(
        "--images-dir",
        type=Path,
        required=True,
        help="Directory containing wedding photographs.",
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=100,
        help="Maximum number of images to process.",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of warmup faces.",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of benchmark repetitions.",
    )

    parser.add_argument(
        "--sample-limit",
        type=int,
        default=128,
        help="Maximum number of aligned faces to benchmark.",
    )

    parser.add_argument(
        "--batch-sizes",
        type=str,
        default="1,2,4,8",
        help="Comma-separated batch sizes.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON report output path.",
    )

    return parser.parse_args()


def collect_aligned_faces(
    images_dir: Path,
    max_images: int,
):

    image_loader = ImageLoader()

    detector = ScrfdDetector()

    quality_assessor = FaceQualityAssessor()

    aligner = FaceAligner()

    detector.load()

    image_paths = sorted(
        path
        for path in images_dir.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    )

    image_paths = image_paths[:max_images]

    if not image_paths:
        raise RuntimeError(
            "No supported images were found in the supplied directory."
        )

    aligned_faces = []

    processed_images = 0

    detected_faces = 0

    rejected_faces = 0

    failed_images = 0

    for image_path in image_paths:

        try:

            image = image_loader.load_path(
                image_path
            )

            detection_result = detector.detect(
                image
            )

            processed_images += 1

            detected_faces += detection_result.face_count

            for detection in detection_result.detections:

                quality = quality_assessor.assess(
                    image,
                    detection,
                )

                if quality.status == QualityStatus.REJECT:

                    rejected_faces += 1

                    continue

                if detection.landmarks is None:

                    rejected_faces += 1

                    continue

                try:

                    aligned_face = aligner.align(
                        image,
                        detection,
                    )

                    aligned_faces.append(
                        aligned_face
                    )

                except Exception:

                    rejected_faces += 1

        except (ImageLoadError, RuntimeError, ValueError) as exc:

            failed_images += 1

            print(
                f"[WARNING] Failed to process "
                f"{image_path.name}: {exc}"
            )

    print("\n========== DATASET SUMMARY ==========")

    print(
        f"Images discovered       : {len(image_paths)}"
    )

    print(
        f"Images processed        : {processed_images}"
    )

    print(
        f"Failed images           : {failed_images}"
    )

    print(
        f"Faces detected          : {detected_faces}"
    )

    print(
        f"Faces rejected          : {rejected_faces}"
    )

    print(
        f"Aligned faces available : {len(aligned_faces)}"
    )

    print("=====================================\n")

    if not aligned_faces:

        raise RuntimeError(
            "No valid aligned faces were collected. "
            "Check your images and SCRFD model."
        )

    return aligned_faces


def main():

    args = parse_arguments()

    if not args.images_dir.exists():

        raise FileNotFoundError(
            f"Image directory does not exist: {args.images_dir}"
        )

    if not args.images_dir.is_dir():

        raise NotADirectoryError(
            f"Expected a directory: {args.images_dir}"
        )

    if args.max_images <= 0:

        raise ValueError(
            "--max-images must be positive."
        )

    try:

        batch_sizes = tuple(
            int(value.strip())
            for value in args.batch_sizes.split(",")
        )

    except ValueError as exc:

        raise ValueError(
            "Batch sizes must be comma-separated integers."
        ) from exc

    aligned_faces = collect_aligned_faces(
        images_dir=args.images_dir,
        max_images=args.max_images,
    )

    recognizer = FaceRecognizer()

    normalizer = EmbeddingNormalizer()

    benchmark = RecognitionBenchmark(
        recognizer=recognizer,
        normalizer=normalizer,
    )

    print("Starting ArcFace CPU benchmark...\n")

    report = benchmark.run(
        faces=aligned_faces,
        warmup_runs=args.warmup,
        repeats=args.repeats,
        batch_sizes=batch_sizes,
        sample_limit=args.sample_limit,
    )

    report_data = report.to_dict()

    print("\n========== ARCFACE BENCHMARK ==========")

    print(
        f"Model                 : {report.model_path}"
    )

    print(
        f"Providers             : {report.model_providers}"
    )

    print(
        f"CPU threads           : {report.cpu_threads}"
    )

    print(
        f"Model load time       : {report.model_load_time_ms:.2f} ms"
    )

    print(
        f"Available faces       : {report.total_available_faces}"
    )

    print(
        f"Benchmarked faces     : {report.benchmarked_faces}"
    )

    print("\n--- Single Face ---")

    print(
        f"Average latency       : "
        f"{report.single_face_latency.average_ms:.2f} ms"
    )

    print(
        f"P50 latency           : "
        f"{report.single_face_latency.p50_ms:.2f} ms"
    )

    print(
        f"P95 latency           : "
        f"{report.single_face_latency.p95_ms:.2f} ms"
    )

    print("\n--- Batch Performance ---")

    for result in report.batch_results:

        print(
            f"Batch {result.batch_size:<3} | "
            f"Average: {result.average_batch_latency_ms:>9.2f} ms | "
            f"P95: {result.p95_batch_latency_ms:>9.2f} ms | "
            f"Throughput: {result.faces_per_second:>9.2f} faces/sec"
        )

    stages = report.stage_timings

    print("\n--- Pipeline Stages ---")

    print(
        f"Preprocessing         : "
        f"{stages.preprocessing.average_ms:.2f} ms"
    )

    print(
        f"ONNX inference        : "
        f"{stages.inference.average_ms:.2f} ms"
    )

    print(
        f"Normalization         : "
        f"{stages.normalization.average_ms:.2f} ms"
    )

    print(
        f"End-to-end            : "
        f"{stages.end_to_end.average_ms:.2f} ms"
    )

    print("\n=======================================")

    if args.output:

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

        print(
            f"\nBenchmark report saved: {args.output}"
        )

    else:

        print("\nJSON REPORT")

        print(
            json.dumps(
                report_data,
                indent=4,
            )
        )


if __name__ == "__main__":

    main()