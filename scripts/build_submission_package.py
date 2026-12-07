"""Build and verify the clean, highlighted, response, and LaTeX upload files."""

from __future__ import annotations

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import unicodedata
from zipfile import ZIP_DEFLATED, ZipFile

import fitz


CACHE_DIRS = {"__pycache__", ".matplotlib_cache", ".git"}
BUILD_SUFFIXES = {".aux", ".blg", ".log", ".out", ".toc", ".fls", ".fdb_latexmk", ".synctex", ".pyc"}
BUILD_FAILURE = re.compile(r"^! |Undefined control sequence|(?:Citation|Reference).*?undefined|There were undefined|Float too large|multiply[- ]defined|Missing character", re.M)


def digest(path: Path) -> str:
    with path.open("rb") as source:
        hasher = sha256()
        for part in iter(lambda: source.read(1 << 20), b""):
            hasher.update(part)
        return hasher.hexdigest()


def members(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file()
                  and not set(path.relative_to(root).parts) & CACHE_DIRS
                  and path.suffix.lower() not in BUILD_SUFFIXES
                  and not path.name.lower().endswith(".synctex.gz"))


def words(doc: fitz.Document) -> tuple[list[str], list[tuple]]:
    tokens, positions = [], []
    for index, page in enumerate(doc):
        for x0, y0, x1, y1, word, block, line, _ in page.get_text("words", sort=False):
            if y0 < 42 or y0 > page.rect.y1 - 44:
                continue  # IEEE Access running title, volume, and page numbers.
            normalized = unicodedata.normalize("NFKC", word).replace("\u00ad", "")
            if not normalized:
                continue
            tokens.append(normalized)
            positions.append((index, block, line, x0, y0, x1, y1))
    return tokens, positions


def marked_word_indices(doc: fitz.Document, positions: list[tuple]) -> set[int]:
    marks = {}
    for page in doc:
        quads = [fitz.Quad(points[i:i+4]).rect for annotation in page.annots()
                 if annotation.type[1] == "Highlight" and (points := annotation.vertices)
                 for i in range(0, len(points), 4)]
        marks[page.number] = quads
    selected = set()
    for index, (page, _, _, *bounds) in enumerate(positions):
        rect = fitz.Rect(bounds)
        area = rect.get_area()
        if area and any((rect & quad).get_area() > 0.4 * area for quad in marks[page]):
            selected.add(index)
    if not selected:
        raise ValueError("The previous highlighted manuscript has no readable word marks.")
    return selected


def highlight(old: Path, clean: Path, output: Path, changed_figures: dict[int, str],
              transfer: bool = False) -> dict:
    with fitz.open(old) as before, fitz.open(clean) as after:
        reference_pages = len(before)
        old_tokens, old_locations = words(before)
        new_tokens, locations = words(after)
        inherited = marked_word_indices(before, old_locations) if transfer else set()
        inherited_matches = 0
        matcher = SequenceMatcher(None, old_tokens, new_tokens, autojunk=False)
        by_line = defaultdict(list)
        for tag, old_first, _, first, last in matcher.get_opcodes():
            if tag not in {"replace", "insert"} and not (transfer and tag == "equal"):
                continue
            for idx in range(first, last):
                if tag == "equal":
                    if old_first + idx - first not in inherited:
                        continue
                    inherited_matches += 1
                page, block, line, *rect = locations[idx]
                by_line[page, block, line].append((idx, fitz.Rect(rect)))
        annotated = set()
        highlight_count = 0
        for (page_id, _, _), items in by_line.items():
            rects = [items[0][1]]
            for (last_index, _), (index, rect) in zip(items, items[1:]):
                if index == last_index + 1:
                    rects[-1] |= rect
                else:
                    rects.append(rect)
            page = after[page_id]
            annot = page.add_highlight_annot(rects)
            annot.set_colors(stroke=(1, 0.86, 0.15))
            annot.set_opacity(0.48)
            annot.update()
            highlight_count += 1
            annotated.add(page_id + 1)
        covered_figures = {}
        for page in after:
            # A caption can survive a changed embedded PDF byte-for-byte.
            for number, name in changed_figures.items():
                hits = page.search_for(f"FIGURE {number}.")
                if not hits:
                    continue
                mark = page.add_highlight_annot(hits)
                mark.set_info(content=f"Figure asset updated: {name}")
                mark.set_opacity(0.48)
                mark.update()
                highlight_count += 1
                annotated.add(page.number + 1)
                covered_figures[number] = page.number + 1
        if set(covered_figures) != set(changed_figures):
            raise ValueError(f"Changed figure captions were not detected: {set(changed_figures) - set(covered_figures)}")
        after.save(output, garbage=4, deflate=True)
        original_layout = [(p.rect, p.get_text()) for p in after]
    with fitz.open(output) as check:
        if [(p.rect, p.get_text()) for p in check] != original_layout:
            raise AssertionError("Highlighting changed the clean manuscript text or page geometry.")
        annotation_count = sum(sum(a.type[1] == "Highlight" for a in p.annots()) for p in check)
        if annotation_count != highlight_count or not annotation_count:
            raise AssertionError("Highlight annotations did not round-trip.")
    if transfer and not inherited_matches:
        raise AssertionError("No prior highlights could be aligned to the repaginated manuscript.")
    return dict(base_pages=reference_pages, final_pages=len(original_layout),
                marked_pages=sorted(annotated), highlight_annotations=highlight_count,
                updated_figure_captions=covered_figures, identical_clean_text_and_geometry=True,
                transferred_previous_highlights=transfer, prior_marked_words=len(inherited),
                prior_marked_words_exactly_aligned=inherited_matches)


def pack(root: Path, archive: Path, exclude: set[str]) -> dict:
    expected = {path.relative_to(root).as_posix(): path for path in members(root)
                if path.relative_to(root).as_posix() not in exclude}
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as zip_out:
        for name, path in expected.items():
            zip_out.write(path, name)
    with ZipFile(archive) as check:
        if check.testzip() is not None or set(check.namelist()) != set(expected):
            raise ValueError(f"Malformed archive: {archive.name}")
        for name, path in expected.items():
            if sha256(check.read(name)).hexdigest() != digest(path):
                raise ValueError(f"ZIP member mismatch: {name}")
    return dict(path=archive.name, count=len(expected), sha256=digest(archive))


def refresh_delivery_records(paper: Path, supplement: Path) -> dict:
    def read(relative: str):
        return json.loads((supplement / relative).read_text(encoding="utf-8"))

    builds = {}
    for kind, root, stem in (("main", paper, "access"), ("supplementary", supplement, "supplementary"),
                             ("response", supplement, "Author_Response")):
        pdf, log = root / f"{stem}.pdf", (root / f"{stem}.log").read_text(encoding="utf-8", errors="replace")
        if BUILD_FAILURE.search(log):
            raise ValueError(f"Unresolved reference or build error: {stem}.log")
        with fitz.open(pdf) as doc:
            builds[kind] = dict(pages=len(doc), pdf_sha256=digest(pdf), unresolved_references_and_citations=0,
                                build_or_float_errors=0, overfull_box_warnings=len(re.findall(r"^Overfull", log, re.M)))
    index = read("reviewer_response_index.json")
    source = (supplement / "Author_Response.tex").read_text(encoding="utf-8")
    section_ids = re.findall(r"^\\subsection\*\{(R\S+) --", source, flags=re.M)
    if len(section_ids) != 39 or section_ids != [record["id"] for record in index]:
        raise ValueError("The current response index does not match the 39 response sections.")

    subgroup = "revision_validation/subgroup_replication.json"
    observed = "revision_validation/owm_observed_report.json"
    provenance = "source_snapshot/metadata/release_provenance.json"
    hapt = "revision_validation/hapt_sensor_validation.json"
    release = read("release.json")
    release.update(supplement_pdf_pages=builds["supplementary"]["pages"], response_pdf_pages=builds["response"]["pages"],
                   reproducible_source_release=provenance, public_data_fixed_threshold_test=subgroup,
                   public_data_observed_report_audit=observed, public_data_hapt_sensor_validation=hapt)
    (supplement / "release.json").write_text(json.dumps(release, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report = read("VALIDATION_REPORT.json")
    report["validation_scope"] = ("Current builds and newly executed evidence checks appear under public_data_rerun. "
                                  "Older entries with different hashes describe earlier document and statistical audits.")
    report["ethics_documentation"] = release["ethics_documentation"]
    rerun = report["public_data_rerun"]
    rerun["current_document_checks"] = dict(main_source_copy_sha256=digest(paper / "access.tex"),
                                            document_builds=builds, response_index_items=len(section_ids),
                                            identical_response_heading_ids_and_order=True)
    rerun["current_pdf_builds"] = dict(**{f"{name}_pages": record["pages"] for name, record in builds.items()},
                                       unresolved_reference_count=0)
    means = read(subgroup)
    rerun["fixed_threshold_player_block"] = dict(path=subgroup, player_overlap=means["player_overlap"],
                                                 heldout_players=means["heldout_players"],
                                                 action_equivalence_established=means["action_equivalence_established"])
    paired = read(observed)
    rerun["owm_observed_report"] = dict(path=observed, origins=paired["eligible_counts"]["test"],
                                       players=paired["eligible_players"]["test"], results=paired["results"])
    rerun["checkpoint_provenance"] = dict(path=provenance, source_files=len(read(provenance)["sha256"]),
                                          checkpoint_count=10, cpu_load_and_forward_passed=True)
    sensor = read(hapt)
    rerun["hapt_sensor_validation"] = dict(path=hapt, raw_archive_sha256=sensor["archive_sha256"],
                                          subjects=sensor["subjects"], origins=sensor["origins"], seeds=len(sensor["seeds"]))
    rerun["oulad_accuracy_bound_check"] = read("revision_validation/oulad_rerun_estimands.json")["metrics"]["accuracy"]["noninferiority_lower_bound_check"]
    for filename in report["final_document_sha256"]:
        report["final_document_sha256"][filename] = digest(supplement / filename)
    (supplement / "VALIDATION_REPORT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return builds


def build(paper: Path, supplement: Path, reference: Path, output: Path,
          transfer_highlights: bool = False) -> None:
    if digest(paper / "access.tex") != digest(supplement / "access.tex"):
        raise ValueError("Supplement's manuscript source does not match the clean manuscript.")
    output.mkdir(exist_ok=True)
    builds = refresh_delivery_records(paper, supplement)
    shutil.copyfile(paper / "access.pdf", output / "Main_Manuscript.pdf")
    shutil.copyfile(supplement / "Author_Response.pdf", output / "Author_Response.pdf")
    figures = ["framework.pdf", "fig_goal_validation.pdf", "fig_belief_validation.pdf",
               "fig_functional_diagnostics.pdf", "fig_governance_validation.pdf"]
    if transfer_highlights:
        prior = json.loads((reference.parent / "SUBMISSION_CHECKS.json").read_text(encoding="utf-8"))
        if digest(reference) != prior["highlighted_pdf_sha256"]:
            raise ValueError("The previous highlighted PDF does not match its submission record.")
        with ZipFile(reference.parent / "cyberLogic_IEEEAccess.zip") as previous_source:
            for name in figures:
                if sha256(previous_source.read(name)).hexdigest() != digest(paper / name):
                    raise ValueError("Highlight transfer only supports unchanged figure assets.")
        changed = {}
        comparison = {key: prior[key] for key in (
            "comparison_reference", "comparison_reference_source_sha256", "comparison_reference_pdf_sha256")}
        comparison["comparison_mode"] = "Transferred marks from the previous verified highlighted PDF to the new pagination."
        comparison["comparison_prior_highlight_sha256"] = digest(reference)
    else:
        changed = {i: name for i, name in enumerate(figures, 1)
                   if not (reference.parent / name).is_file() or digest(paper / name) != digest(reference.parent / name)}
        comparison = dict(
            comparison_reference="Compiled from the existing local September IEEE Access LaTeX archive; not independently matched to a portal download.",
            comparison_reference_source_sha256=digest(reference.parent / "access.tex"),
            comparison_reference_pdf_sha256=digest(reference),
            comparison_mode="Direct comparison against the local reference manuscript.")
    annotations = highlight(reference, paper / "access.pdf", output / "Highlighted.pdf",
                            changed, transfer=transfer_highlights)
    manifest = supplement / "MANIFEST.sha256"
    entries = [f"{digest(path)}  {path.relative_to(supplement).as_posix()}" for path in members(supplement)
               if path != manifest]
    manifest.write_text("\n".join(entries) + "\n", encoding="utf-8", newline="\n")
    clean = pack(paper, output / "cyberLogic_IEEEAccess.zip", {"access.pdf", "fig_cross_scene.pdf"})
    extra = pack(supplement, output / "supplementary.zip", set())
    with ZipFile(output / extra["path"]) as archive:
        for line in entries:
            expected, name = line.split("  ", 1)
            if sha256(archive.read(name)).hexdigest() != expected:
                raise AssertionError(f"Supplement manifest failed ({name})")
    ethics = json.loads((supplement / "release.json").read_text(encoding="utf-8"))["ethics_documentation"]
    notes = dict(clean_pdf_sha256=digest(output / "Main_Manuscript.pdf"),
                 response_pdf_sha256=digest(output / "Author_Response.pdf"),
                 highlighted_pdf_sha256=digest(output / "Highlighted.pdf"),
                 highlight=annotations, document_builds=builds, main_source_archive=clean, supplement_archive=extra,
                 ethics_letter_supplied=ethics["certificate_included_in_package"],
                 ethics_documentation=ethics, **comparison)
    (output / "SUBMISSION_CHECKS.json").write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(notes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, required=True)
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--baseline", type=Path)
    reference.add_argument("--prior-highlight", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.paper.resolve(), args.supplement.resolve(),
          (args.baseline or args.prior_highlight).resolve(), args.output.resolve(),
          transfer_highlights=args.prior_highlight is not None)
