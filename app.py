import json
import os
from typing import Any

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI

from optimizer import run_parcel_optimizer

load_dotenv()


def is_missing(value: Any) -> bool:
    return value is None or value == ""


def build_container_types(
    small_capacity,
    small_cost,
    small_quantity,
    medium_capacity,
    medium_cost,
    medium_quantity,
    large_capacity,
    large_cost,
    large_quantity,
):
    return {
        "Small": {
            "capacity": int(small_capacity),
            "cost": float(small_cost),
            "max_count": int(small_quantity),
        },
        "Medium": {
            "capacity": int(medium_capacity),
            "cost": float(medium_cost),
            "max_count": int(medium_quantity),
        },
        "Large": {
            "capacity": int(large_capacity),
            "cost": float(large_cost),
            "max_count": int(large_quantity),
        },
    }


def missing_input_message(missing_fields: list[str]) -> str:
    fields = "\n".join(f"- {field}" for field in missing_fields)
    return f"I need these inputs before I can run the optimizer:\n\n{fields}"


def collect_missing_inputs(
    image_path,
    small_capacity,
    small_cost,
    small_quantity,
    medium_capacity,
    medium_cost,
    medium_quantity,
    large_capacity,
    large_cost,
    large_quantity,
) -> list[str]:
    values = {
        "parcel image": image_path,
        "small container capacity": small_capacity,
        "small container cost": small_cost,
        "small container quantity": small_quantity,
        "medium container capacity": medium_capacity,
        "medium container cost": medium_cost,
        "medium container quantity": medium_quantity,
        "large container capacity": large_capacity,
        "large container cost": large_cost,
        "large container quantity": large_quantity,
    }
    return [label for label, value in values.items() if is_missing(value)]


def optimizer_tool(
    image_path,
    small_capacity,
    small_cost,
    small_quantity,
    medium_capacity,
    medium_cost,
    medium_quantity,
    large_capacity,
    large_cost,
    large_quantity,
):
    container_types = build_container_types(
        small_capacity,
        small_cost,
        small_quantity,
        medium_capacity,
        medium_cost,
        medium_quantity,
        large_capacity,
        large_cost,
        large_quantity,
    )
    result = run_parcel_optimizer(image_path, container_types)
    return json.dumps(result, indent=2)


def format_optimizer_result(result_json: str) -> str:
    result = json.loads(result_json)
    lines = [
        f"Status: {result['status']}",
        f"Detected parcels: {result['parcel_count']}",
        f"Total cost: {result['total_cost']}",
        "",
        "Container summary:",
    ]

    if result["container_summary"]:
        for row in result["container_summary"]:
            lines.append(
                "- "
                f"{row['container']}: used {row['used_area']} of {row['capacity']} "
                f"({row['remaining_area']} remaining), cost {row['cost']}"
            )
    else:
        lines.append("- No containers selected.")

    lines.extend(["", "Artifacts:"])
    for label, path in result["artifacts"].items():
        lines.append(f"- {label}: {path}")

    return "\n".join(lines)


def optimizer_tool_schema():
    return [
        {
            "type": "function",
            "name": "optimizer_tool",
            "description": "Run the parcel packaging optimizer when all required inputs are available.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_path": {"type": "string"},
                    "small_capacity": {"type": "number"},
                    "small_cost": {"type": "number"},
                    "small_quantity": {"type": "number"},
                    "medium_capacity": {"type": "number"},
                    "medium_cost": {"type": "number"},
                    "medium_quantity": {"type": "number"},
                    "large_capacity": {"type": "number"},
                    "large_cost": {"type": "number"},
                    "large_quantity": {"type": "number"},
                },
                "required": [
                    "image_path",
                    "small_capacity",
                    "small_cost",
                    "small_quantity",
                    "medium_capacity",
                    "medium_cost",
                    "medium_quantity",
                    "large_capacity",
                    "large_cost",
                    "large_quantity",
                ],
                "additionalProperties": False,
            },
        }
    ]


def call_model_with_optimizer(input_payload, tools):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    client = OpenAI(api_key=api_key)
    model_name = os.getenv("OPENAI_MODEL", "gpt-5.4")

    response = client.responses.create(
        model=model_name,
        input=input_payload,
        tools=tools,
    )

    tool_call = next(
        (
            item
            for item in response.output
            if getattr(item, "type", None) == "function_call"
            and getattr(item, "name", None) == "optimizer_tool"
        ),
        None,
    )

    if tool_call is None:
        return response.output_text

    args = json.loads(tool_call.arguments)
    tool_result = optimizer_tool(**args)

    tool_call_payload = (
        tool_call.model_dump(exclude_none=True)
        if hasattr(tool_call, "model_dump")
        else {
            "type": "function_call",
            "call_id": tool_call.call_id,
            "name": tool_call.name,
            "arguments": tool_call.arguments,
        }
    )

    second_response = client.responses.create(
        model=model_name,
        input=[
            *input_payload,
            tool_call_payload,
            {
                "type": "function_call_output",
                "call_id": tool_call.call_id,
                "output": tool_result,
            },
        ],
        tools=tools,
    )
    return second_response.output_text


def chat_with_optimizer(
    image_path,
    small_capacity,
    small_cost,
    small_quantity,
    medium_capacity,
    medium_cost,
    medium_quantity,
    large_capacity,
    large_cost,
    large_quantity,
    user_message,
):
    missing_fields = collect_missing_inputs(
        image_path,
        small_capacity,
        small_cost,
        small_quantity,
        medium_capacity,
        medium_cost,
        medium_quantity,
        large_capacity,
        large_cost,
        large_quantity,
    )
    if missing_fields:
        return missing_input_message(missing_fields)

    system_prompt = """
You are an assistant for a parcel packaging optimizer app.

Your job:
- Read the user's request in plain language.
- Do not invent input values.
- Only call the optimizer tool when the user wants to optimize or analyze the uploaded image.
- After the tool returns, explain the result simply and clearly.
"""

    input_payload = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"User request: {user_message}\n\n"
                f"Available inputs:\n"
                f"- image_path: {image_path}\n"
                f"- small_capacity: {small_capacity}\n"
                f"- small_cost: {small_cost}\n"
                f"- small_quantity: {small_quantity}\n"
                f"- medium_capacity: {medium_capacity}\n"
                f"- medium_cost: {medium_cost}\n"
                f"- medium_quantity: {medium_quantity}\n"
                f"- large_capacity: {large_capacity}\n"
                f"- large_cost: {large_cost}\n"
                f"- large_quantity: {large_quantity}"
            ),
        },
    ]

    model_response = call_model_with_optimizer(input_payload, optimizer_tool_schema())
    if model_response:
        return model_response

    result = optimizer_tool(
        image_path,
        small_capacity,
        small_cost,
        small_quantity,
        medium_capacity,
        medium_cost,
        medium_quantity,
        large_capacity,
        large_cost,
        large_quantity,
    )
    return format_optimizer_result(result)


with gr.Blocks(title="Parcel Packaging Optimizer") as demo:
    gr.Markdown("# Parcel Packaging Optimizer Assistant")
    gr.Markdown("Upload a parcel image, set container options, then ask the assistant to optimize.")

    image_input = gr.Image(type="filepath", label="Upload parcel image")
    user_message_input = gr.Textbox(
        label="Ask the assistant",
        lines=3,
        value="Optimize the parcel packaging plan.",
    )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Small container")
            small_capacity_input = gr.Number(label="Small capacity", value=400000)
            small_cost_input = gr.Number(label="Small cost", value=2)
            small_quantity_input = gr.Number(label="Small quantity", value=5)

        with gr.Column():
            gr.Markdown("### Medium container")
            medium_capacity_input = gr.Number(label="Medium capacity", value=600000)
            medium_cost_input = gr.Number(label="Medium cost", value=4)
            medium_quantity_input = gr.Number(label="Medium quantity", value=2)

        with gr.Column():
            gr.Markdown("### Large container")
            large_capacity_input = gr.Number(label="Large capacity", value=800000)
            large_cost_input = gr.Number(label="Large cost", value=6)
            large_quantity_input = gr.Number(label="Large quantity", value=3)

    output_box = gr.Textbox(label="Assistant response", lines=16)
    run_button = gr.Button("Send", variant="primary")

    run_button.click(
        fn=chat_with_optimizer,
        inputs=[
            image_input,
            small_capacity_input,
            small_cost_input,
            small_quantity_input,
            medium_capacity_input,
            medium_cost_input,
            medium_quantity_input,
            large_capacity_input,
            large_cost_input,
            large_quantity_input,
            user_message_input,
        ],
        outputs=output_box,
    )


if __name__ == "__main__":
    demo.launch()
