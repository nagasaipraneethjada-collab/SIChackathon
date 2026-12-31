
"""Command-line interface for common video saliency evaluation."""

import argparse
import sys

from copy import deepcopy

from evaluation.video.config import (
    DEFAULT_CONFIG,
    load_config,
    validate_config,
)

from evaluation.video.runner_contracts import (
    RunnerSettings,
)

from evaluation.video.runner import (
    run_evaluation,
)

from evaluation.video.output import (
    save_evaluation_run,
    validate_output_settings,
    validate_run_id,
)


def positive_int(value):

    try:

        number = int(value)

    except ValueError:

        raise argparse.ArgumentTypeError(
            "Expected a positive integer."
        )

    if number <= 0:

        raise argparse.ArgumentTypeError(
            "Expected a positive integer."
        )

    return number


def build_parser():

    parser = argparse.ArgumentParser(
        description=(
            "Run common video saliency evaluation."
        )
    )

    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Path to evaluation YAML configuration.",
    )

    parser.add_argument(
        "--split",
        default=None,
        help="Override the configured dataset split.",
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default=None,
    )

    parser.add_argument(
        "--max-videos",
        type=positive_int,
        default=None,
    )

    parser.add_argument(
        "--max-frames-per-video",
        type=positive_int,
        default=None,
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Select configured models by name.",
    )

    parser.add_argument(
        "--compare",
        nargs=2,
        action="append",
        metavar=("REFERENCE", "CANDIDATE"),
        default=None,
        help="Specify a model comparison pair.",
    )

    parser.add_argument(
        "--no-comparisons",
        action="store_true",
    )

    parser.add_argument(
        "--output-root",
        default=None,
    )

    parser.add_argument(
        "--run-id",
        default=None,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument(
        "--progress-every",
        type=positive_int,
        default=100,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration without inference.",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
    )

    return parser


def apply_overrides(config, args):

    config = deepcopy(config)

    dataset = config["dataset"]

    if args.split is not None:

        dataset["split"] = args.split

    if args.device is not None:

        config["inference"]["device"] = args.device

    if args.max_videos is not None:

        dataset["max_videos"] = args.max_videos

    if args.max_frames_per_video is not None:

        dataset["max_frames_per_video"] = (
            args.max_frames_per_video
        )

    if args.models is not None:

        if len(set(args.models)) != len(args.models):

            raise ValueError(
                "Duplicate model selection."
            )

        unknown = set(args.models) - set(
            config["models"]
        )

        if unknown:

            raise ValueError(
                f"Unknown models: {sorted(unknown)}"
            )

        for name, model in config["models"].items():

            model["enabled"] = name in args.models

    if args.output_root is not None:

        config["output"]["directory"] = (
            args.output_root
        )

    if args.overwrite:

        config["output"]["overwrite_existing"] = True

    return config


def print_plan(settings, config, pairs):

    print("===== EVALUATION PLAN =====")

    print("Experiment:", config["experiment"]["name"])

    print("Split:", config["dataset"]["split"])

    print("Videos:", list(settings.video_ids))

    print("Models:", list(settings.model_names))

    print("Device:", config["inference"]["device"])

    print(
        "Frame limit:",
        settings.max_frames_per_video,
    )

    print(
        "Frame metrics:",
        list(settings.frame_metric_names),
    )

    print(
        "Temporal metrics:",
        list(settings.temporal_metric_names),
    )

    print(
        "Fixation pool:",
        settings.requires_fixation_pool,
    )

    print("Comparison pairs:", pairs)

    print(
        "Output directory:",
        config["output"]["directory"],
    )


def create_progress_callback(interval):

    def callback(event):

        count = event["processed_frames"]

        if count == 1 or count % interval == 0:

            print(
                f"Frames: {count} | "
                f"Video: {event['video_id']} | "
                f"Frame: {event['frame_index']} | "
                f"Records: {event['frame_records']}",
                flush=True,
            )

    return callback


def main(argv=None):

    parser = build_parser()

    args = parser.parse_args(argv)

    if args.no_comparisons and args.compare:

        parser.error(
            "--compare and --no-comparisons "
            "cannot be used together."
        )

    try:

        from evaluation.video.aggregation_integration import (
            resolve_comparison_pairs,
        )

        config = load_config(args.config)

        config = apply_overrides(config, args)

        validate_config(config)

        validate_output_settings(config["output"])

        if args.run_id is not None:

            validate_run_id(args.run_id)

        settings = RunnerSettings.from_config(config)

        pairs = resolve_comparison_pairs(
            settings,
            [] if args.no_comparisons else args.compare,
        )

        if settings.scene_cut_recovery_enabled:

            raise NotImplementedError(
                "Scene-cut recovery orchestration "
                "is not implemented yet."
            )

        if not args.quiet or args.dry_run:

            print_plan(settings, config, pairs)

        if args.dry_run:

            print("\nConfiguration validation: PASS")

            print("No inference or output files generated.")

            return 0

        callback = (
            None
            if args.quiet
            else create_progress_callback(
                args.progress_every
            )
        )

        run = run_evaluation(
            config,
            comparison_pairs=pairs,
            progress_callback=callback,
        )

        destination = save_evaluation_run(
            run,
            config,
            run_id=args.run_id,
        )

        print("\n===== EVALUATION COMPLETE =====")

        print(
            "Frames:",
            run.runtime_metadata["processed_frames"],
        )

        print(
            "Videos:",
            run.runtime_metadata["processed_videos"],
        )

        print(
            "Frame records:",
            run.runtime_metadata["frame_record_count"],
        )

        print(
            "Transition records:",
            run.runtime_metadata[
                "transition_record_count"
            ],
        )

        print(
            "Runtime:",
            round(
                run.runtime_metadata["total_seconds"],
                3,
            ),
            "seconds",
        )

        print("Results:", destination)

        return 0

    except KeyboardInterrupt:

        print(
            "\nEvaluation interrupted.",
            file=sys.stderr,
        )

        return 130

    except Exception as exc:

        print(
            f"Evaluation failed: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
