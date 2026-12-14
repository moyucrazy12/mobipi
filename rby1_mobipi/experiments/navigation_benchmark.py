"""Batch reporting for the recorded CloseSingleDoor navigation experiment."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from multiprocessing import get_context
import random
from shutil import copyfile
from statistics import mean, median
import traceback

import cv2
import h5py
import numpy as np

from rby1_mobipi.experiments.navigation_refinement import run


def trial_row(summary):
    nav = summary.get("navigation", {})
    trial = summary.get("refinement", {})
    row = dict(
        demo=summary["demo"], layout_id=summary.get("layout_id"), style_id=summary.get("style_id"),
        reference_compatible=summary.get("recorded_image_compatible"),
        pose_source=summary.get("pose_source"),
        navigation_attempted=summary["navigation_attempted"],
        navigation_success=summary.get("navigation_success", False),
        navigation_position_cm=summary.get("navigation_position_error_cm"),
        navigation_abs_yaw_deg=summary.get("navigation_yaw_error_deg"),
        refined_position_cm=trial.get("final_position_error_cm"),
        refined_abs_yaw_deg=abs(trial["final_yaw_error_deg"]) if trial else None,
        navigation_image_px=trial.get("initial_image_error_px"),
        refined_image_px=trial.get("final_image_error_px"),
        corrections=trial.get("iterations"), refinement_travel_cm=summary.get("adjustment_distance_cm"),
        navigation_contact_steps=nav.get("num_collision_steps"),
        navigation_final_contact_pairs=len(nav["final_contacts"]) if nav else None,
        initial_contact_pairs=len(summary["initial_contacts"]) if "initial_contacts" in summary else None,
        refinement_contact_pairs=len(summary["refinement_final_contacts"]) if trial else None,
        pose_within_threshold=trial.get("success"),
        image_converged=trial.get("status") == "converged" if trial else None,
        refinement_status=trial.get("status", "skipped"),
        failure_reason=(summary.get("stage") if "error" in summary else
                        trial.get("outcome_reason") if not trial.get("success") else None),
        failure_detail=summary.get("error") or summary.get("calibration_error"),
    )
    for phase, key in (("initial", "post_navigation_registration"), ("final", "post_refinement_registration")):
        registration = summary.get(key, {})
        row[f"{phase}_registration"] = registration.get("registration")
        for field in ("matches", "inliers", "inlier_ratio", "inlier_coverage", "inlier_rmse_px"):
            row[f"{phase}_orb_{field}"] = registration.get("confidence", {}).get(field)
    return row


def run_demo(args, demo, output):
    args.demo = demo
    cv2.setNumThreads(1)
    # Navigation may invoke RRT. Keep its random stream independent of worker assignment.
    random.seed(0)
    np.random.seed(0)
    folder = output / demo
    folder.mkdir()
    summary = dict(demo=demo, stage="load_reference", navigation_attempted=False)
    try:
        run(args, folder, summary, save_video=False)
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        (folder / "error.txt").write_text(traceback.format_exc())
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda x: x.tolist()))
    return trial_row(summary)


def paired(rows, before, after):
    return [row for row in rows if row[before] is not None and row[after] is not None]


def describe(values):
    if not values:
        return None
    return dict(mean=mean(values), median=median(values), worst=max(values))


def save_aggregate(output, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comparison = {}
    specs = (
        ("position", "Position error (cm)", "navigation_position_cm", "refined_position_cm"),
        ("yaw", "Absolute yaw error (deg)", "navigation_abs_yaw_deg", "refined_abs_yaw_deg"),
        ("image", "Image alignment error (px RMS)", "navigation_image_px", "refined_image_px"),
    )
    for metric, label, before, after in specs:
        cohort = paired(rows, before, after)
        initial = [r[before] for r in cohort]
        final = [r[after] for r in cohort]
        improved = sum(a - b > 1e-6 for a, b in zip(initial, final))
        worsened = sum(b - a > 1e-6 for a, b in zip(initial, final))
        comparison[metric] = dict(
            label=label, paired=len(cohort), before=describe(initial), after=describe(final),
            improved=improved, worsened=worsened, unchanged=len(cohort) - improved - worsened,
            improved_pct=100 * improved / len(cohort) if cohort else None,
        )
        if metric in ("position", "image"):
            figure, axis = plt.subplots(figsize=(6, 5))
            axis.scatter(initial, final, s=22, alpha=.65)
            limit = max([1., *initial, *final]) * 1.04
            axis.plot([0, limit], [0, limit], color="gray", linestyle="--")
            axis.set(xlim=(0, limit), ylim=(0, limit), xlabel=f"After navigation · {label}",
                     ylabel=f"After refinement · {label}", title=f"Paired CloseSingleDoor trials (n={len(cohort)})")
            figure.tight_layout()
            figure.savefig(output / f"{metric}_before_after.png", dpi=150)
            plt.close(figure)

    pose_rows = paired(rows, "navigation_position_cm", "refined_position_cm")
    ranked = sorted(pose_rows, key=lambda row: row["refined_position_cm"] - row["navigation_position_cm"])
    representatives = {}
    if ranked:
        for label, row in zip(("best", "median", "worst"),
                              (ranked[0], ranked[len(ranked) // 2], ranked[-1])):
            source = output / row["demo"] / "comparison.png"
            if source.is_file():
                name = f"{label}_{row['demo']}.png"
                copyfile(source, output / name)
                representatives[label] = name
    navigated = sum(row["navigation_success"] for row in rows)
    attempted = sum(row["navigation_attempted"] for row in rows)
    image_converged = sum(row["image_converged"] is True for row in rows)
    pose_within = sum(row["pose_within_threshold"] is True for row in rows)
    pose_worse = sum(row["refined_position_cm"] - row["navigation_position_cm"] > 1e-6 or
                     row["refined_abs_yaw_deg"] - row["navigation_abs_yaw_deg"] > 1e-6
                     for row in pose_rows)
    aggregate = dict(
        demos=len(rows), reference_compatible=sum(row["reference_compatible"] is True for row in rows),
        navigation_attempted=attempted, navigation_success=navigated,
        navigation_success_pct=100 * navigated / len(rows),
        refinement_evaluated=len(pose_rows), image_converged=image_converged,
        image_convergence_pct=100 * image_converged / navigated if navigated else None,
        pose_within_threshold=pose_within,
        pose_within_threshold_pct=100 * pose_within / navigated if navigated else None,
        position_and_or_yaw_worsened=pose_worse, comparison=comparison,
        failures=dict(Counter(row["failure_reason"] for row in rows if row["failure_reason"])),
        refinement_status=dict(Counter(row["refinement_status"] for row in rows)),
        representatives=representatives,
    )
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2))
    with (output / "aggregate.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "pairs", "before_mean", "after_mean", "before_median", "after_median",
                         "before_worst", "after_worst", "improved", "worsened", "unchanged", "improved_pct"])
        for entry in comparison.values():
            writer.writerow([entry["label"], entry["paired"],
                             *(entry[phase][stat] if entry[phase] else None
                               for stat in ("mean", "median", "worst") for phase in ("before", "after")),
                             *(entry[key] for key in ("improved", "worsened", "unchanged", "improved_pct"))])
    print(json.dumps(aggregate, indent=2), flush=True)


def run_batch(args, output):
    with h5py.File(args.dataset, "r") as dataset:
        demos = sorted(dataset["data"], key=lambda name: int(name.removeprefix("demo_")))
    if not demos:
        raise ValueError(f"No demonstrations in {args.dataset}")
    print(f"Discovered {len(demos)} demos in {args.dataset.name}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        futures = {workers.submit(run_demo, args, demo, output): demo for demo in demos}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(f"{len(rows)}/{len(demos)} {row['demo']}: "
                  f"{row['failure_reason'] or row['refinement_status']}", flush=True)
    rows.sort(key=lambda row: int(row["demo"].removeprefix("demo_")))
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_aggregate(output, rows)
