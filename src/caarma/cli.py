"""Typer CLI for CAARMA: one entry point (`caarma train`, `check`, `validate`, `show`, `diff`, `hash`, `schema`).

Config validation, inspection, diffing, run-hash computation, and JSON Schema export are completely
torch-free and run in milliseconds on CPU before any GPU allocation is requested.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Optional

import typer
import yaml

from caarma.config import ConfigError, export_json_schema, load_config, run_hash, run_id, to_dict

app = typer.Typer(
    name="caarma",
    help="CAARMA / GeoVirt: config-driven speaker verification trainer and validator.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obj, dict) and obj:
        out: dict[str, Any] = {}
        for k in sorted(obj):
            out.update(_flatten(obj[k], f"{prefix}{k}."))
        return out
    return {prefix[:-1]: obj}


@app.command()
def train(
    config: Annotated[Path, typer.Argument(help="Path to the experiment YAML config.")],
    overrides: Annotated[
        Optional[list[str]],
        typer.Argument(help="Optional OmegaConf dotlist overrides (e.g. optim.lr=1e-3 compute.devices=1)."),
    ] = None,
    set_values: Annotated[
        Optional[list[str]],
        typer.Option("--set", help="Override a config field (repeatable, e.g. --set optim.lr=1e-3)."),
    ] = None,
    smoke_steps: Annotated[
        int,
        typer.Option("--smoke-steps", min=0, help="Run N training steps without validation or checkpointing."),
    ] = 0,
) -> None:
    """Validate an experiment YAML and launch training."""
    from caarma.train import run_training

    combined = [*(overrides or ()), *(set_values or ())]
    try:
        run_training(config, overrides=combined, smoke_steps=smoke_steps)
    except ConfigError as err:
        typer.secho(f"ConfigError: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err


@app.command()
def check(
    config: Annotated[Path, typer.Argument(help="Path to the experiment YAML config.")],
    overrides: Annotated[
        Optional[list[str]],
        typer.Argument(help="Optional OmegaConf dotlist overrides."),
    ] = None,
    set_values: Annotated[
        Optional[list[str]],
        typer.Option("--set", help="Override a config field before checking (repeatable)."),
    ] = None,
) -> None:
    """Validate an experiment YAML and all 7 component slots (torch-free)."""
    combined = [*(overrides or ()), *(set_values or ())]
    try:
        cfg = load_config(config, validate_components=True, overrides=combined)
    except ConfigError as err:
        typer.secho(f"ConfigError: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err
    typer.echo(f"OK {cfg.name} (hash {run_hash(cfg)[:8]})")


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


@app.command()
def show(
    config: Annotated[Path, typer.Argument(help="Path to the experiment YAML config.")],
    overrides: Annotated[
        Optional[list[str]],
        typer.Argument(help="Optional OmegaConf dotlist overrides."),
    ] = None,
    set_values: Annotated[
        Optional[list[str]],
        typer.Option("--set", help="Override a config field before showing (repeatable)."),
    ] = None,
) -> None:
    """Print the full resolved experiment config (with defaults and run identity)."""
    combined = [*(overrides or ()), *(set_values or ())]
    try:
        cfg = load_config(config, validate_components=True, overrides=combined)
    except ConfigError as err:
        typer.secho(f"ConfigError: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err
    resolved = to_dict(cfg)
    resolved["run_hash"] = run_hash(cfg)
    resolved["run_id"] = run_id(cfg)
    typer.echo(yaml.safe_dump(resolved, sort_keys=False), nl=False)


@app.command()
def diff(
    config_a: Annotated[Path, typer.Argument(help="First experiment YAML config.")],
    config_b: Annotated[Path, typer.Argument(help="Second experiment YAML config.")],
    scientific_only: Annotated[
        bool,
        typer.Option("--scientific-only", help="Ignore paths/titles/runtime fields."),
    ] = False,
) -> None:
    """Show exact resolved setting differences between two experiment configs."""
    try:
        a = _flatten(to_dict(load_config(config_a, validate_components=True), scientific_only=scientific_only))
        b = _flatten(to_dict(load_config(config_b, validate_components=True), scientific_only=scientific_only))
    except ConfigError as err:
        typer.secho(f"ConfigError: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err
    missing = object()
    lines: list[str] = []
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key, missing), b.get(key, missing)
        if va != vb:
            sa = "<unset>" if va is missing else json.dumps(va)
            sb = "<unset>" if vb is missing else json.dumps(vb)
            lines.append(f"{key}: {sa} -> {sb}")
    if not lines:
        typer.echo("(identical)")
    else:
        typer.echo("\n".join(lines))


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
