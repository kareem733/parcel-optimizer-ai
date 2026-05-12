# Parcel Packaging Optimizer

Computer vision and optimization project for detecting parcels from an image and assigning them to available containers at minimum cost.

The project combines:

- OpenCV image processing for parcel detection
- pixel-area measurements for each detected parcel
- PuLP linear programming for cost-minimizing container assignment
- optional Gradio assistant interface with OpenAI tool calling

## Project Structure

```text
.
├── app.py                         # Gradio assistant app
├── optimizer.py                   # Backward-compatible import wrapper
├── run_optimizer.py               # Command-line runner
├── parcel_optimizer/
│   ├── __init__.py
│   └── optimizer.py               # Detection and optimization logic
├── examples/
│   └── container_types.json
├── .env.example
├── requirements.txt
└── README.md
```

## How It Works

1. The input image is loaded with OpenCV.
2. The image is converted to grayscale, blurred, thresholded, and cleaned with morphology.
3. External contours are detected and filtered by minimum area and bounding-box size.
4. Each parcel receives an ID such as `P1`, `P2`, and a pixel-area estimate.
5. PuLP creates a binary optimization model:
   - each parcel must be assigned to exactly one container
   - a container can only hold parcels up to its capacity
   - the objective is to minimize total container cost
6. The app saves annotated detections, measurements, assignments, and container summaries.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For the assistant interface, create a local `.env` file:

```bash
cp .env.example .env
```

Then add your API key:

```text
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-5.4
```

Do not commit `.env`.

## Run the Gradio App

```bash
python app.py
```

The app lets you upload an image, set container capacities, costs, and quantities, then ask the assistant to optimize the packaging plan.

If no `OPENAI_API_KEY` is configured, the app still runs the optimizer directly and returns a structured result.

## Run from the Command Line

```bash
python run_optimizer.py path/to/parcel_image.jpg
```

With a custom container configuration:

```bash
python run_optimizer.py path/to/parcel_image.jpg \
  --containers examples/container_types.json \
  --output-dir outputs
```

## Output Files

The optimizer writes these files to `outputs/` by default:

- `annotated_output.png`
- `threshold_mask.png`
- `parcel_measurements.csv`
- `parcel_assignments.csv`
- `container_summary.csv`

## Container Configuration

Container capacity uses the same unit as parcel area: pixels squared. Example:

```json
{
  "Small": {"capacity": 400000, "cost": 2, "max_count": 5},
  "Medium": {"capacity": 600000, "cost": 4, "max_count": 2},
  "Large": {"capacity": 800000, "cost": 6, "max_count": 3}
}
```

## Notes

This project is a practical prototype. Pixel area is useful for image-based planning, but real packaging decisions usually need calibrated physical dimensions, object depth, weight limits, and orientation constraints.

Large outputs and local secrets are ignored by Git. Keep code in the repository and store generated artifacts separately when publishing to GitHub.
