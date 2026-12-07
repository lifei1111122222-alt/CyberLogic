"""Publish the canonical manuscript figure set from validated experiment outputs.

The final visual argument uses six experiment figures:

1. prospective-orientation semantics and indirect human-report information;
2. orientation-conditioned Belief updating;
3. integrated functional diagnostics, including controlled ablation, HGB-prior
   attribution, single-task ceilings, subgroup audit, and sequential updates;
4. external predictive competitiveness and stress robustness;
5. Governance counterfactual calibration and weight sensitivity; and
6. independent OULAD fitting and strict within-dataset transport.

All figures originate from the canonical Python experiment scripts. This
publisher converts SVG sources to vector PDF, copies canonical PDF sources,
validates each document, and removes superseded paper assets when a LaTeX
directory is supplied. The external-baseline figure is published for the
supplement but is intentionally not copied into the main-paper directory.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "manuscript_figures"

FIGURE_SOURCES = {
    "fig_goal_validation.pdf": RESULTS / "goal_validation.svg",
    "fig_belief_validation.pdf": RESULTS / "belief_validation.svg",
    "fig_functional_diagnostics.pdf": RESULTS / "functional_diagnostics.pdf",
    "fig_external_baselines.pdf": RESULTS / "external_baselines.pdf",
    "fig_governance_validation.pdf": RESULTS / "governance_validation.pdf",
    "fig_cross_scene.pdf": RESULTS / "cross_dataset_validation.svg",
}

MAIN_FIGURES = {
    "fig_goal_validation.pdf",
    "fig_belief_validation.pdf",
    "fig_functional_diagnostics.pdf",
    "fig_governance_validation.pdf",
    "fig_cross_scene.pdf",
}

SVG_TEXT_REPLACEMENTS = {
    "fig_goal_validation.pdf": {
        "1  No Goal loss / unconstrained slot": "1  No orientation loss / free slot",
        "2  Random/shuffled Goal labels": "2  Random/shuffled orientation labels",
        "3  Temporally shifted Goal labels": "3  Temporally shifted orientation labels",
        "7  Semantic Goal": "7  Semantic orientation",
        "a  Convergent semantic evidence": "A  Convergent semantic evidence",
        "b  Mood-report alignment": "B  Mood-report alignment",
        "c  Frozen self-report probe": "C  Frozen self-report probe",
        "d  Goal-specific proxy alignment": "D  Orientation-profile alignment",
        "e  Cross-seed stability": "E  Cross-seed stability",
        "f  Capacity-matched far probe": "F  Capacity-matched far probe",
    },
    "fig_belief_validation.pdf": {
        "Goal condition": "Orientation condition",
        "HGB + Goal": "HGB + orientation",
        "Goal-conditioned - comparator RMSE (95% player CI)": (
            "Orientation-conditioned - comparator RMSE (95% player CI)"
        ),
        "Shuffled Goal": "Shuffled orientation",
        "Predicted Goal": "Predicted orientation",
        "a  Absolute-level tracking": "A  Absolute-level tracking",
        "b  Belief-update prediction": "B  Belief-update prediction",
        "c  Incremental Goal effect": "C  Incremental orientation effect",
        "d  Cross-task sample efficiency": "D  Cross-task sample efficiency",
    },
    "fig_cross_scene.pdf": {
        "Goal": "Orientation",
        "Functional gain (%, goal in +pp)": "Functional gain (%, orient. in +pp)",
    },
}

LEGACY_MANUSCRIPT_FIGURE_NAMES = {
    "goal_validation.pdf",
    "goal_validation.png",
    "goal_validation.svg",
    "belief_validation.pdf",
    "belief_validation.png",
    "belief_validation.svg",
    "strengthened_ablation.pdf",
    "strengthened_ablation.png",
    "strengthened_ablation.svg",
    "external_baselines.pdf",
    "external_baselines.png",
    "external_baselines.svg",
    "functional_diagnostics.pdf",
    "functional_diagnostics.png",
    "functional_diagnostics.svg",
    "hgb_prior_fairness.pdf",
    "hgb_prior_fairness.png",
    "hgb_prior_fairness.svg",
    "governance_validation.pdf",
    "governance_validation.png",
    "governance_validation.svg",
    "cross_dataset_validation.pdf",
    "cross_dataset_validation.png",
    "cross_dataset_validation.svg",
}

EXPERIMENT_PREFIXES = (
    "belief_validation",
    "cross_dataset_validation",
    "deployment_benchmark",
    "external_baselines",
    "functional_diagnostics",
    "goal_validation",
    "governance_validation",
    "hgb_prior_fairness",
    "ibd_ablation",
    "strengthened_ablation",
    "unified_protocol",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--latex-dir",
        type=Path,
        help="Copy final PDFs to this manuscript directory and prune obsolete assets.",
    )
    return parser.parse_args()


def prepare_output_dir() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if OUTPUT.resolve().parent != RESULTS.resolve():
        raise RuntimeError(f"Refusing to clean unexpected directory: {OUTPUT}")
    for path in OUTPUT.iterdir():
        if path.is_dir():
            raise RuntimeError(f"Unexpected subdirectory in figure output: {path}")
        path.unlink()


def publish_figure(source: Path, target: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(source)
    if source.suffix.lower() == ".svg":
        svg_text = source.read_text(encoding="utf-8")
        replacements = SVG_TEXT_REPLACEMENTS.get(target.name, {})
        for old, new in replacements.items():
            old_node = f">{old}</text>"
            if old_node not in svg_text:
                raise RuntimeError(f"Expected SVG text node is missing: {old!r}")
            svg_text = svg_text.replace(old_node, f">{new}</text>")
        svg_bytes = svg_text.encode("utf-8")
        with fitz.open(stream=svg_bytes, filetype="svg") as document:
            target.write_bytes(document.convert_to_pdf())
    elif source.suffix.lower() == ".pdf":
        shutil.copy2(source, target)
    else:
        raise ValueError(f"Unsupported figure source: {source}")


def write_source_notes() -> None:
    text = """# Manuscript figure source and QA notes

## Figure contract

The final figures form a compact evidence chain rather than reproducing every
result table. They distinguish module semantics, action prediction, external
competitiveness, model-based governance, and cross-scene transport. Positive
module-function evidence is kept separate from the D/Full next-action parity
finding.

## Final figures

- `fig_goal_validation.pdf`: convergent behavioral semantics, the prespecified
  independent mood-report check, indirect in-situ human-report probes,
  prediction/representation stability, and a frozen far-horizon probe. Source:
  `goal_validation.svg`, `goal_validation_results.csv`, and
  `goal_validation_trials.csv`.
- `fig_belief_validation.pdf`: player-grouped, out-of-fold belief-change
  prediction and sample efficiency. Source: `belief_validation.svg`,
  `belief_validation_results.csv`, and `belief_validation_comparisons.csv`.
- `fig_functional_diagnostics.pdf`: the controlled stage ablation, matched
  HGB-prior audit, same-capacity single-task ceilings, transparent subgroup
  audit, chronological supervised updates, and OULAD SASRec-style comparator.
  Source: `functional_diagnostics.pdf` and the
  `functional_diagnostics_*.csv` result tables.
- `fig_external_baselines.pdf`: clean external competitiveness, hierarchical
  paired inference, and fixed stress tests. Source: `external_baselines.pdf`,
  `external_baselines_results.csv`, `external_baselines_significance.csv`, and
  `external_baselines_robustness.csv`.
- `fig_governance_validation.pdf`: held-out calibration, intervention-strength
  response, and the risk-weight simplex. Source: `governance_validation.pdf`,
  `governance_validation_results.csv`, `governance_validation_calibration.csv`,
  and `governance_validation_sensitivity.csv`.
- `fig_cross_scene.pdf`: independently fitted OULAD ablation, held-out modules,
  and source-only-tuned temporal/unseen-group shifts. Source:
  `cross_dataset_validation.svg`, `cross_dataset_validation_results.csv`,
  `cross_dataset_validation_transfer.csv`, and
  `cross_dataset_validation_shifts.csv`.

The deployment experiment is reported as a table because latency, throughput,
and memory require exact device- and batch-specific values rather than another
multi-panel plot. Its sources are `deployment_benchmark_results.csv` and
`deployment_benchmark_metadata.json`.

## Statistical and construct boundaries

- Train, validation, and test entities are disjoint; all prediction targets
  occur strictly after their inputs.
- Clean scores are mean +/- SD over ten seeds unless explicitly deterministic.
- Primary PowerWash action contrasts use a two-level seed/player bootstrap and
  Holm correction; neural external baselines share the parameter and tuning
  budget cap.
- External neural-family comparisons do not isolate the locked-backbone HGB
  residual prior.
  The dedicated matched audit disables both injection sites while retaining the
  same instantiated neural topology, split, budget, and ten seeds.
- The PowerWash orientation-validation data have repeated human reports for six
  independent dimensions, but no contemporaneous orientation/intention
  self-report or human goal annotation.
  Frozen report probes are indirect evidence and do not validate subjective
  intention; no annotation-based evidence is included in the manuscript.
- Governance values are fitted-model counterfactual estimates and materially
  depend on risk weights; they are not causal intervention effects.
- OULAD is independently fitted and tests within-dataset transport without
  target tuning. It is not cross-application zero-shot transfer or universal
  CPST generalization.
- Local deployment measurements cover device-resident model computation, not a
  production service path.

All final experiment figures are one-page vector PDFs with extractable text.
No raster image manipulation is used.
"""
    (OUTPUT / "SOURCE.md").write_text(text, encoding="utf-8")


def validate_pdfs(
    directory: Path,
    names: set[str] | dict[str, Path] = FIGURE_SOURCES,
) -> None:
    for name in names:
        path = directory / name
        if not path.exists() or path.stat().st_size < 10_000:
            raise RuntimeError(f"Missing or unexpectedly small figure: {path}")
        with fitz.open(path) as document:
            if document.page_count != 1:
                raise RuntimeError(f"Expected one-page PDF: {path}")
            page = document[0]
            if page.rect.width < 100 or page.rect.height < 100:
                raise RuntimeError(f"Unexpected page dimensions: {path}")
            if len(page.get_text().strip()) < 100:
                raise RuntimeError(f"Figure has too little extractable text: {path}")


def is_obsolete_experiment_asset(path: Path, keep: set[str]) -> bool:
    if path.name in keep or not path.is_file():
        return False
    if path.name in LEGACY_MANUSCRIPT_FIGURE_NAMES:
        return True
    suffix = path.suffix.lower()
    if path.name.startswith("fig_") and suffix in {
        ".pdf",
        ".png",
        ".svg",
        ".tif",
        ".tiff",
        ".jpg",
        ".jpeg",
    }:
        return True
    if suffix in {".csv", ".parquet", ".json", ".md"}:
        return path.stem.startswith(EXPERIMENT_PREFIXES)
    return False


def normalize_framework_labels(latex_dir: Path) -> None:
    path = latex_dir / "framework.pdf"
    if not path.exists():
        raise FileNotFoundError(path)
    replacements = [
        ("Goal-Proxy", "Orientation", 7.5),
        ("Continual Update", "Sequential Update", 7.5),
    ]
    fill = (1.0, 0.922, 0.741)
    with fitz.open(path) as document:
        page = document[0]
        pending: list[tuple[fitz.Rect, str, float]] = []
        for old, new, fontsize in replacements:
            old_rects = page.search_for(old)
            if not old_rects:
                if not page.search_for(new):
                    raise RuntimeError(
                        f"Framework contains neither expected label {old!r} nor {new!r}"
                    )
                continue
            if len(old_rects) != 1:
                raise RuntimeError(f"Expected one framework label {old!r}: {old_rects}")
            clear_rect = old_rects[0] + (-3.0, -1.0, 3.0, 1.0)
            text_rect = old_rects[0] + (-7.0, -3.0, 7.0, 3.0)
            page.add_redact_annot(clear_rect, fill=fill)
            pending.append((text_rect, new, fontsize))
        if not pending:
            return
        page.apply_redactions()
        for rect, text, fontsize in pending:
            remaining = page.insert_textbox(
                rect,
                text,
                fontsize=fontsize,
                fontname="helv",
                color=(0.08, 0.08, 0.08),
                align=fitz.TEXT_ALIGN_CENTER,
            )
            if remaining < 0:
                raise RuntimeError(f"Framework replacement does not fit: {text!r}")
        temporary = path.with_name(".framework.normalized.pdf")
        document.save(temporary, garbage=4, deflate=True)
    temporary.replace(path)


def copy_to_latex(latex_dir: Path) -> list[str]:
    latex_dir = latex_dir.expanduser().resolve()
    if not latex_dir.is_dir() or not (latex_dir / "main.tex").exists():
        raise RuntimeError(f"Not a manuscript directory: {latex_dir}")
    normalize_framework_labels(latex_dir)
    keep = MAIN_FIGURES | {"framework.png", "main.pdf"}
    removed: list[str] = []
    for path in latex_dir.iterdir():
        if is_obsolete_experiment_asset(path, keep):
            path.unlink()
            removed.append(path.name)
    for name in MAIN_FIGURES:
        shutil.copy2(OUTPUT / name, latex_dir / name)
    validate_pdfs(latex_dir, MAIN_FIGURES)
    return sorted(removed)


def main() -> None:
    args = parse_args()
    prepare_output_dir()
    for name, source in FIGURE_SOURCES.items():
        publish_figure(source, OUTPUT / name)
    write_source_notes()
    validate_pdfs(OUTPUT)

    removed: list[str] = []
    if args.latex_dir is not None:
        removed = copy_to_latex(args.latex_dir)

    for name in FIGURE_SOURCES:
        path = OUTPUT / name
        with fitz.open(path) as document:
            page = document[0]
            print(
                f"{name}: {path.stat().st_size} bytes, "
                f"{page.rect.width:.1f} x {page.rect.height:.1f} pt"
            )
    print(f"removed obsolete manuscript assets: {removed}")


if __name__ == "__main__":
    main()
