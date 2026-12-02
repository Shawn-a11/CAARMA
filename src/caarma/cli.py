"""Typer CLI for CAARMA: one entry point (`caarma train <config>`, `validate`, `hash`, `schema`).

Config validation, run-hash inspection, and JSON Schema export are completely torch-free and run
in milliseconds on CPU before any GPU allocation is requested.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Optional

import typer

from caarma.config import ConfigError, export_json_schema, load_config, run_hash, run_id, to_dict

app = typer.Typer(
    name="caarma",
    help="CAARMA / GeoVirt: config-driven speaker verification trainer and validator.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)


@app.command()
def train(
    config: Annotated[Path, typer.Argument(help="Path to the experiment YAML config.")],
    overrides: Annotated[
        Optional[list[str]],
        typer.Argument(help="Optional OmegaConf dotlist overrides (e.g. optim.lr=1e-3 compute.devices=1)."),
    ] = None,
    smoke_steps: Annotated[
        int,
        typer.Option("--smoke-steps", min=0, help="Run N training steps without validation or checkpointing."),
    ] = 0,
) -> None:
    """Validate an experiment YAML and launch training."""
    from caarma.train import run_training

    try:
        run_training(config, overrides=overrides or (), smoke_steps=smoke_steps)
    except ConfigError as err:
        typer.secho(f"ConfigError: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err


@app.command()
def validate(
    config: Annotated[Path, typer.Argument(help="Path to the experiment YAML config.")],
    overrides: Annotated[
        Optional[list[str]],
        typer.Argument(help="Optional OmegaConf dotlist overrides."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print the resolved configuration as JSON."),
    ] = False,
) -> None:
    """Validate an experiment YAML (and all 7 component slots) without importing PyTorch."""
    try:
        cfg = load_config(config, validate_components=True, overrides=overrides or ())
    except ConfigError as err:
        typer.secho(f"ConfigError: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err

    payload = {
        "status": "ok",
        "run_id": run_id(cfg),
        "run_hash": run_hash(cfg),
        "config": to_dict(cfg),
    }
    if as_json:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
    else:
        typer.echo(f"OK {payload['run_id']} {payload['run_hash']}")


@app.command("hash")
def show_hash(
    config: Annotated[Path, typer.Argument(help="Path to the experiment YAML config.")],
    overrides: Annotated[
        Optional[list[str]],
        typer.Argument(help="Optional OmegaConf dotlist overrides."),
    ] = None,
) -> None:
    """Print the deterministic experiment deduplication identity (<run_id> <sha256>)."""
    try:
        cfg = load_config(config, validate_components=True, overrides=overrides or ())
    except ConfigError as err:
        typer.secho(f"ConfigError: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err
    typer.echo(f"{run_id(cfg)} {run_hash(cfg)}")


@app.command()
def schema(
    out: Annotated[
        Optional[Path],
        typer.Option("--out", "-o", help="Write JSON Schema to this path instead of stdout."),
    ] = None,
) -> None:
    """Export the full Pydantic v2 JSON Schema (including all 7 discriminated component unions)."""
    text = json.dumps(export_json_schema(), indent=2, sort_keys=True) + "\n"
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        typer.echo(f"Wrote JSON Schema to {out}")
    else:
        typer.echo(text, nl=False)


if __name__ == "__main__":
    app()
