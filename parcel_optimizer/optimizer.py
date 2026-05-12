from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pulp as pl


def detect_parcels(
    image_path: str | Path,
    output_dir: str | Path = "outputs",
    min_area: int = 8_000,
) -> tuple[pd.DataFrame, Path, Path, Path]:
    """Detect parcel-like objects and save measurement artifacts."""
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, threshold = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    threshold = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, kernel, iterations=2)
    threshold = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    parcels: list[dict[str, int | str]] = []
    for contour in contours:
        contour_area = cv2.contourArea(contour)
        if contour_area < min_area:
            continue

        x, y, width, height = cv2.boundingRect(contour)
        if width < 50 or height < 50:
            continue

        parcels.append(
            {
                "x": x,
                "y": y,
                "width_px": width,
                "height_px": height,
                "area_px": width * height,
                "contour_area_px": int(contour_area),
            }
        )

    parcels = sorted(parcels, key=lambda parcel: (parcel["y"], parcel["x"]))
    for index, parcel in enumerate(parcels, start=1):
        parcel["parcel_id"] = f"P{index}"

    columns = ["parcel_id", "x", "y", "width_px", "height_px", "area_px", "contour_area_px"]
    measurements = pd.DataFrame(parcels, columns=columns)

    annotated = image_rgb.copy()
    for parcel in parcels:
        x = int(parcel["x"])
        y = int(parcel["y"])
        width = int(parcel["width_px"])
        height = int(parcel["height_px"])
        label = str(parcel["parcel_id"])

        cv2.rectangle(annotated, (x, y), (x + width, y + height), (0, 255, 0), 3)
        cv2.putText(
            annotated,
            f"{label} ({width}x{height})",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )

    annotated_path = output_dir / "annotated_output.png"
    measurements_path = output_dir / "parcel_measurements.csv"
    mask_path = output_dir / "threshold_mask.png"

    cv2.imwrite(str(annotated_path), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(mask_path), threshold)
    measurements.to_csv(measurements_path, index=False)

    return measurements, annotated_path, mask_path, measurements_path


def build_container_instances(container_types: dict[str, dict[str, float]]) -> dict[str, dict[str, Any]]:
    """Expand container types into individual selectable container instances."""
    containers = {}

    for container_type, values in container_types.items():
        capacity = int(values["capacity"])
        cost = float(values["cost"])
        max_count = int(values["max_count"])

        if capacity <= 0 or cost < 0 or max_count < 0:
            raise ValueError(f"Invalid container configuration for {container_type}.")

        for index in range(1, max_count + 1):
            containers[f"{container_type}_{index}"] = {
                "type": container_type,
                "capacity": capacity,
                "cost": cost,
            }

    if not containers:
        raise ValueError("At least one container must be available.")

    return containers


def optimize_parcel_assignments(
    parcel_data: dict[str, int],
    container_types: dict[str, dict[str, float]],
) -> tuple[str, float, pd.DataFrame, pd.DataFrame]:
    """Assign parcels to containers while minimizing total container cost."""
    containers = build_container_instances(container_types)

    model = pl.LpProblem("Parcel_Packing_Optimization", pl.LpMinimize)

    use_container = {
        container_name: pl.LpVariable(f"use_{container_name}", cat="Binary")
        for container_name in containers
    }
    assign = {
        (parcel_id, container_name): pl.LpVariable(
            f"assign_{parcel_id}_{container_name}",
            cat="Binary",
        )
        for parcel_id in parcel_data
        for container_name in containers
    }

    model += pl.lpSum(
        containers[container_name]["cost"] * use_container[container_name]
        for container_name in containers
    )

    for parcel_id in parcel_data:
        model += (
            pl.lpSum(assign[(parcel_id, container_name)] for container_name in containers) == 1
        )

    for container_name in containers:
        model += (
            pl.lpSum(
                parcel_data[parcel_id] * assign[(parcel_id, container_name)]
                for parcel_id in parcel_data
            )
            <= containers[container_name]["capacity"] * use_container[container_name]
        )

    solver = pl.PULP_CBC_CMD(msg=False)
    model.solve(solver)
    status = pl.LpStatus[model.status]

    total_cost = sum(
        containers[container_name]["cost"]
        for container_name in containers
        if use_container[container_name].value() == 1
    )

    assignment_rows = []
    summary_rows = []

    for container_name, container in containers.items():
        used_area = 0

        for parcel_id, parcel_area in parcel_data.items():
            if assign[(parcel_id, container_name)].value() == 1:
                assignment_rows.append(
                    {
                        "parcel_id": parcel_id,
                        "container_name": container_name,
                        "container_type": container["type"],
                        "parcel_area": parcel_area,
                    }
                )
                used_area += parcel_area

        if use_container[container_name].value() == 1:
            summary_rows.append(
                {
                    "container": container_name,
                    "container_type": container["type"],
                    "cost": container["cost"],
                    "capacity": container["capacity"],
                    "used_area": used_area,
                    "remaining_area": container["capacity"] - used_area,
                }
            )

    assignments = pd.DataFrame(
        assignment_rows,
        columns=["parcel_id", "container_name", "container_type", "parcel_area"],
    )
    container_summary = pd.DataFrame(
        summary_rows,
        columns=["container", "container_type", "cost", "capacity", "used_area", "remaining_area"],
    )

    return status, float(total_cost), assignments, container_summary


def run_parcel_optimizer(
    image_path: str | Path,
    container_types: dict[str, dict[str, float]],
    output_dir: str | Path = "outputs",
    min_area: int = 8_000,
) -> dict[str, Any]:
    """Detect parcels from an image, then optimize their container assignment."""
    measurements, annotated_path, mask_path, measurements_path = detect_parcels(
        image_path=image_path,
        output_dir=output_dir,
        min_area=min_area,
    )

    if measurements.empty:
        return {
            "status": "No parcels detected",
            "total_cost": 0.0,
            "parcel_count": 0,
            "assignments": [],
            "container_summary": [],
            "artifacts": {
                "annotated_image": str(annotated_path),
                "threshold_mask": str(mask_path),
                "measurements_csv": str(measurements_path),
            },
        }

    parcel_data = dict(zip(measurements["parcel_id"], measurements["area_px"].astype(int)))
    status, total_cost, assignments, container_summary = optimize_parcel_assignments(
        parcel_data=parcel_data,
        container_types=container_types,
    )

    assignments_path = Path(output_dir) / "parcel_assignments.csv"
    summary_path = Path(output_dir) / "container_summary.csv"
    assignments.to_csv(assignments_path, index=False)
    container_summary.to_csv(summary_path, index=False)

    return {
        "status": status,
        "total_cost": total_cost,
        "parcel_count": int(len(measurements)),
        "assignments": assignments.to_dict(orient="records"),
        "container_summary": container_summary.to_dict(orient="records"),
            "artifacts": {
                "annotated_image": str(annotated_path),
                "threshold_mask": str(mask_path),
                "measurements_csv": str(measurements_path),
                "assignments_csv": str(assignments_path),
            "container_summary_csv": str(summary_path),
        },
    }
