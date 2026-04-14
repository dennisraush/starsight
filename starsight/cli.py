"""Unified CLI for the starsight training pipeline.

Usage:
    python -m starsight train [options]
    python -m starsight build-index [options]
    python -m starsight evaluate [options]

Each subcommand supports -h for detailed help.
"""

from __future__ import annotations

import argparse
import sys


def _add_train_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "train",
        help="Train the quad embedding model",
        description="Train the QuadEmbedder MLP using NT-Xent metric learning on synthetic quad pairs.",
    )
    p.add_argument("--epochs", type=int, default=30, help="Number of training epochs (default: 30)")
    p.add_argument("--pairs-per-epoch", type=int, default=50000, help="Training pairs per epoch (default: 50000)")
    p.add_argument("--batch-size", type=int, default=2048, help="Batch size (default: 2048)")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    p.add_argument("--temperature", type=float, default=0.07, help="NT-Xent temperature (used if --no-anneal, default: 0.07)")
    p.add_argument("--temp-start", type=float, default=0.15, help="Temperature annealing start (default: 0.15)")
    p.add_argument("--temp-end", type=float, default=0.04, help="Temperature annealing end (default: 0.04)")
    p.add_argument("--no-anneal", action="store_true", help="Disable temperature annealing, use fixed --temperature")
    p.add_argument("--hard-negative-fraction", type=float, default=0.5, help="Fraction of easy negatives to suppress (default: 0.5)")
    p.add_argument("--top-n", type=int, default=15, help="Brightest N stars for quad generation (default: 15)")
    p.add_argument("--fov-min", type=float, default=15.0, help="Minimum FOV in degrees (default: 15.0)")
    p.add_argument("--fov-max", type=float, default=90.0, help="Maximum FOV in degrees (default: 90.0)")
    p.add_argument("--embed-dim", type=int, default=32, help="Embedding dimensionality (default: 32)")
    p.add_argument("--hidden-dim", type=int, default=128, help="Hidden layer width (default: 128)")
    p.add_argument("--input-dropout", type=float, default=0.1, help="Input dropout rate (default: 0.1)")
    p.add_argument("--input-noise-std", type=float, default=0.05, help="Input noise std (default: 0.05)")
    p.add_argument("--mag-noise", type=float, default=0.3, help="Magnitude noise std (default: 0.3)")
    p.add_argument("--max-jitter-px", type=float, default=5.0, help="Max positional jitter in pixels (default: 5.0)")
    p.add_argument("--distortion-scale", type=float, default=1.5, help="Distortion strength multiplier (default: 1.5)")
    p.add_argument("--reflect-prob", type=float, default=0.3, help="Reflection augmentation probability (default: 0.3)")
    p.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    p.add_argument("--device", default="auto", help="Torch device (default: auto)")
    p.add_argument("--n-workers", type=int, default=0, help="Parallel workers for data generation (default: 0)")
    p.add_argument("--output", "-o", default="quad_embedder.pt", help="Output checkpoint path (default: quad_embedder.pt)")
    p.add_argument("--eval", action="store_true", help="Run embedding quality evaluation after training")


def _add_build_index_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "build-index",
        help="Build the sky index from catalog + trained model",
        description="Tile the celestial sphere, enumerate catalog quads, embed them, and build a FAISS index.",
    )
    p.add_argument("--checkpoint", default="quad_embedder.pt", help="Path to trained model checkpoint (default: quad_embedder.pt)")
    p.add_argument("--output", "-o", default="sky_index", help="Output file prefix (default: sky_index)")
    p.add_argument("--spacing", type=float, default=5.0, help="Tile spacing in degrees (default: 5.0)")
    p.add_argument("--fov-scales", type=float, nargs="+", default=[5.0, 9.0, 16.0, 28.0, 50.0, 80.0],
                   help="FOV scales per tile center in degrees (default: 5 9 16 28 50 80)")
    p.add_argument("--mag-limit", type=float, default=6.5, help="Limiting magnitude (default: 6.5)")
    p.add_argument("--top-n", type=int, default=15, help="Brightest N stars per tile for quads (default: 15)")
    p.add_argument("--max-quads", type=int, default=None, help="Max quads per tile (default: all)")
    p.add_argument("--embed-dim", type=int, default=32, help="Embedding dimensionality (default: 32)")
    p.add_argument("--hidden-dim", type=int, default=128, help="Hidden layer width (default: 128)")
    p.add_argument("--batch-size", type=int, default=4096, help="Embedding batch size (default: 4096)")
    p.add_argument("--device", default="auto", help="Torch device (default: auto)")


def _add_evaluate_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "evaluate",
        help="Evaluate the trained embedding model",
        description="Run evaluation suite: distance histograms, retrieval accuracy, PCA projections, "
                    "failure analysis, distortion stress tests, and more. Outputs to eval_out/.",
    )
    p.add_argument("--checkpoint", default=None,
                   help="Path to trained model checkpoint (default: train a small model on the fly)")
    p.add_argument("--index", default=None,
                   help="Path to sky index prefix for retrieval evaluation (e.g. sky_index)")
    p.add_argument("--embed-dim", type=int, default=32, help="Embedding dimensionality (default: 32)")
    p.add_argument("--hidden-dim", type=int, default=128, help="Hidden layer width (default: 128)")
    p.add_argument("--device", default="auto", help="Torch device (default: auto)")
    p.add_argument("--output-dir", default="eval_out", help="Output directory for plots (default: eval_out)")


def _add_solve_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "solve",
        help="Plate-solve a real image of the night sky",
        description="Detect stars in a photograph, match against the sky index, "
                    "and report the solved sky coordinates.",
    )
    p.add_argument("image", help="Path to input image (JPG, PNG, etc.)")
    p.add_argument("--checkpoint", default="quad_embedder.pt", help="Model checkpoint (default: quad_embedder.pt)")
    p.add_argument("--index", default="sky_index", help="Sky index prefix (default: sky_index)")
    p.add_argument("--embed-dim", type=int, default=32, help="Embedding dimensionality (default: 32)")
    p.add_argument("--hidden-dim", type=int, default=128, help="Hidden layer width (default: 128)")
    p.add_argument("--device", default="auto", help="Torch device (default: auto)")
    p.add_argument("--top-n", type=int, default=15, help="Brightest N stars for quads (default: 15)")
    p.add_argument("--max-stars", type=int, default=200, help="Max detected stars (default: 200)")
    p.add_argument("--detection-sigma", type=float, default=4.0, help="Detection threshold sigma (default: 4.0)")
    p.add_argument("--n-trials", type=int, default=10, help="Number of solve attempts with magnitude jitter (default: 10)")
    p.add_argument("--mag-jitter", type=float, default=0.5, help="Magnitude jitter std per trial (default: 0.5)")
    p.add_argument("--debug", action="store_true", help="Save detection debug image")
    p.add_argument("--output", "-o", default=None, help="Output annotated image path")


def _add_compare_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "compare",
        help="Compare metrics from multiple evaluation runs",
        description="Load metrics.json files from multiple eval runs and print a side-by-side "
                    "comparison table. Useful for tracking model/index improvements over time.",
    )
    p.add_argument("reports", nargs="+", help="Paths to metrics.json files to compare")


def _run_train(args: argparse.Namespace) -> None:
    import torch
    from . import parse
    from .model import QuadEmbedder, TrainConfig, train, evaluate_embedding

    print("Loading catalog...")
    catalog = parse.load()
    print(f"  {catalog.count:,} stars")

    config = TrainConfig(
        pairs_per_epoch=args.pairs_per_epoch,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        temperature=args.temperature,
        temp_start=None if args.no_anneal else args.temp_start,
        temp_end=None if args.no_anneal else args.temp_end,
        hard_negative_fraction=args.hard_negative_fraction,
        top_n=args.top_n,
        fov_range=(args.fov_min, args.fov_max),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        input_dropout=args.input_dropout,
        input_noise_std=args.input_noise_std,
        mag_noise=args.mag_noise,
        max_jitter_px=args.max_jitter_px,
        distortion_scale=args.distortion_scale,
        reflect_prob=args.reflect_prob,
        seed=args.seed,
        device=args.device,
        n_workers=args.n_workers,
    )

    print(f"\nTraining ({config.epochs} epochs, {config.pairs_per_epoch:,} pairs/epoch)...")
    model = train(catalog, config)

    torch.save(model.state_dict(), args.output)
    print(f"\nSaved checkpoint to {args.output}")

    if args.eval:
        print("\nEvaluating embedding quality...")
        stats = evaluate_embedding(model, catalog, n_scenes=30)
        print(f"  Positive pairs: {stats['n_positive_pairs']}")
        print(f"    distance: {stats['pos_mean']:.4f} +/- {stats['pos_std']:.4f}")
        print(f"  Negative pairs: {stats['n_negative_pairs']}")
        print(f"    distance: {stats['neg_mean']:.4f} +/- {stats['neg_std']:.4f}")
        print(f"  Separation score: {stats['separation']:.2f}")
        print(f"    (higher = better; >2 is good, >4 is excellent)")


def _run_build_index(args: argparse.Namespace) -> None:
    from . import parse
    from .build_index import IndexConfig, build_index

    print("Loading catalog...")
    catalog = parse.load()
    print(f"  {catalog.count:,} stars")

    config = IndexConfig(
        tile_spacing_deg=args.spacing,
        tile_fov_scales=tuple(args.fov_scales),
        mag_limit=args.mag_limit,
        top_n=args.top_n,
        max_quads_per_tile=args.max_quads,
        checkpoint_path=args.checkpoint,
        output_prefix=args.output,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        device=args.device,
    )

    build_index(catalog, config)


def _run_evaluate(args: argparse.Namespace) -> None:
    import os
    import torch
    from . import parse
    from .model import QuadEmbedder, TrainConfig, train
    from .evaluate import run_all, EVAL_DIR

    print("Loading catalog...")
    catalog = parse.load()
    print(f"  {catalog.count:,} stars")

    # Override the eval output directory
    import starsight.evaluate as eval_module
    eval_module.EVAL_DIR = args.output_dir

    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f"Loading model from {args.checkpoint}")
        model = QuadEmbedder(embed_dim=args.embed_dim, hidden=args.hidden_dim)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        if args.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(args.device)
        model = model.to(device)
    else:
        if args.checkpoint:
            print(f"Checkpoint not found: {args.checkpoint}")
        print("Training a small model on the fly...")
        config = TrainConfig(pairs_per_epoch=10000, epochs=10, seed=42)
        model = train(catalog, config)

    run_all(catalog, model, checkpoint=args.checkpoint, index_path=args.index)


def _run_solve(args: argparse.Namespace) -> None:
    import os
    import cv2
    import torch
    from . import parse
    from .model import QuadEmbedder
    from .build_index import load_index
    from .detection import detect_stars, detect_and_visualize, DetectionParams
    from .solve import solve

    # Load image
    image = cv2.imread(args.image)
    if image is None:
        print(f"Error: cannot read image '{args.image}'")
        sys.exit(1)
    h, w = image.shape[:2]
    print(f"Image: {args.image} ({w}x{h})")

    # Detection
    det_params = DetectionParams(
        detection_sigma=args.detection_sigma,
        min_separation_px=10,
        min_fwhm=1.2,
        max_fwhm=15.0,
        max_ellipticity=0.5,
        edge_margin=15,
    )

    if args.debug:
        stars, debug_img = detect_and_visualize(
            image, params=det_params, max_stars=args.max_stars
        )
        debug_path = os.path.splitext(args.image)[0] + "_detection.png"
        cv2.imwrite(debug_path, debug_img)
        print(f"Detection debug: {debug_path}")
    else:
        stars = detect_stars(image, params=det_params, max_stars=args.max_stars)

    print(f"Detected {len(stars)} stars")
    if len(stars) < 4:
        print("Error: too few stars detected for plate solving")
        sys.exit(1)

    # Load model
    print(f"Loading model from {args.checkpoint}")
    model = QuadEmbedder(embed_dim=args.embed_dim, hidden=args.hidden_dim)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model = model.to(device)

    # Load index
    print(f"Loading index from {args.index}")
    sky_index = load_index(args.index)
    sky_index.ensure_fast_index()
    print(f"  {sky_index.size:,} vectors")

    # Load catalog
    catalog = parse.load()

    # Solve
    print("Solving...")
    result = solve(
        stars, model, sky_index, catalog,
        img_width=w, img_height=h,
        top_n=args.top_n,
        n_trials=args.n_trials,
        mag_jitter=args.mag_jitter,
    )

    if result.success:
        print(f"\nSolved!")
        print(f"  RA  = {result.ra_deg:>8.3f}° ({result.ra_deg / 15:.4f}h)")
        print(f"  DEC = {result.dec_deg:>+8.3f}°")
        print(f"  Quads: {result.n_quads}, Votes: {result.n_votes:.0f}")
        print(f"  Consensus stars: {result.n_consensus}")
        print(f"  Fit residual: {result.residual:.4f}")
        print(f"  Confidence (peak/median vote): {result.confidence:.1f}")

        # Annotated output
        output_path = args.output
        if output_path is None:
            output_path = os.path.splitext(args.image)[0] + "_solved.png"
        from .annotate import annotate_image, estimate_roll
        import math as _math

        fov = result.fov_deg if result.fov_deg > 0 else 40.0
        print(f"  FOV estimate: {fov:.1f}°")

        if result.consensus and result.affine_ra0 != 0.0:
            print("  Using polynomial projection from consensus matches")
            annotated = annotate_image(
                image, catalog,
                ra_rad=result.ra_rad,
                dec_rad=result.dec_rad,
                fov_deg=fov,
                consensus=result.consensus,
                detected_stars=stars,
                affine_ra0=result.affine_ra0,
                affine_dec0=result.affine_dec0,
            )
        else:
            # Fallback: estimate roll and use camera model projection
            print("Estimating roll for overlay...")
            roll = estimate_roll(
                catalog, stars,
                result.ra_rad, result.dec_rad,
                fov_deg=fov,
                img_width=w, img_height=h,
            )
            print(f"  Roll: {_math.degrees(roll):.1f}°")
            annotated = annotate_image(
                image, catalog,
                ra_rad=result.ra_rad,
                dec_rad=result.dec_rad,
                roll_rad=roll,
                fov_deg=fov,
            )
        cv2.imwrite(output_path, annotated)
        print(f"Annotated image: {output_path}")
    else:
        print("\nSolve failed.")
        print(f"  Quads: {result.n_quads}, Consensus: {result.n_consensus}")
        print(f"  Confidence (peak/median vote): {result.confidence:.2f}")
        if result.failure_reason:
            print(f"  Reason: {result.failure_reason}")


def _run_compare(args: argparse.Namespace) -> None:
    from .evaluate import compare_reports
    compare_reports(*args.reports)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m starsight",
        description="starsight training pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    _add_train_parser(subparsers)
    _add_build_index_parser(subparsers)
    _add_evaluate_parser(subparsers)
    _add_solve_parser(subparsers)
    _add_compare_parser(subparsers)

    args = parser.parse_args()

    if args.command == "train":
        _run_train(args)
    elif args.command == "build-index":
        _run_build_index(args)
    elif args.command == "evaluate":
        _run_evaluate(args)
    elif args.command == "solve":
        _run_solve(args)
    elif args.command == "compare":
        _run_compare(args)


if __name__ == "__main__":
    main()
