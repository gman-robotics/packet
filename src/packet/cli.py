from __future__ import annotations

import argparse
import errno
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from packet.backends import OcrConfigError, default_extractors
from packet.pipeline import Pipeline, PipelineConfig

if TYPE_CHECKING:
    from packet.eval.politax_ocr_eval import CacheStats

_DISTRIBUTION = "packet-dl"


def _unit_interval(value: str) -> float:
    try:
        x = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
    if not (0.0 <= x <= 1.0):  # rejects nan, inf, negatives, > 1
        raise argparse.ArgumentTypeError(f"must be within [0, 1]: {value!r}")
    return x


def _ocr_config_stderr_line(exc: OcrConfigError) -> str:
    msg = str(exc)
    if exc.pip_extra == "ocr-mlx":
        return (
            f"packet: {msg}; install with pip install '{_DISTRIBUTION}[ocr-mlx]' "
            "on Apple silicon"
        )
    if exc.pip_extra == "ocr-paddle":
        return f"packet: {msg}; install with pip install '{_DISTRIBUTION}[ocr-paddle]'"
    return f"packet: {msg}"


def _fail_ocr_config(exc: OcrConfigError) -> None:
    print(_ocr_config_stderr_line(exc), file=sys.stderr)
    raise SystemExit(2) from exc


def _extractors_or_exit(force_inspect: bool = False):
    try:
        return default_extractors(force_inspect=force_inspect)
    except OcrConfigError as exc:
        _fail_ocr_config(exc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="packet", description="Document language understanding")
    sub = parser.add_subparsers(dest="cmd", required=True)

    inspect = sub.add_parser("inspect", help="classify pages and print events")
    inspect.add_argument("path")
    inspect.add_argument("--force-inspect", action="store_true", help="OCR every page, even text pages")

    parse = sub.add_parser("parse", help="write a PacketTree JSON file")
    parse.add_argument("path", nargs="+",
                       help="one or more PDFs; several files share one loaded OCR model")
    parse.add_argument("-o", "--output", default="-", help="output file for a single PDF")
    parse.add_argument("--out-dir", default=None,
                       help="write <name>.json per PDF here (required for several PDFs)")
    parse.add_argument("--timings", default=None,
                       help="append one JSON line per PDF: seconds, pages, OCR page seconds")
    parse.add_argument("--trace", default=None, metavar="OUT.JSONL",
                       help="write every pipeline event as one JSON line (off by default)")
    parse.add_argument("--no-split", action="store_true", help="force a single logical document")
    parse.add_argument("--force-inspect", action="store_true", help="OCR every page, even text pages")
    parse.add_argument(
        "--boundary-weights",
        default=None,
        help="JSON logistic boundary weights (optional; load errors exit 2)",
    )
    parse.add_argument(
        "--decision-config",
        default=None,
        help="JSON decision backend config for parse (optional; load errors exit 2)",
    )
    parse.add_argument(
        "--confirm-config",
        default=None,
        help="JSON mid-band confirmer (optional; off by default; load errors exit 2)",
    )

    viz = sub.add_parser("viz", help="write a self-contained HTML review of a parse trace")
    viz.add_argument("trace", help="JSONL from packet parse --trace")
    viz.add_argument("-o", "--output", required=True, help="HTML report path")
    viz.add_argument("--tree", required=True, help="Packet JSON from packet parse")
    viz.add_argument("--pdf", default=None, help="source PDF; page images inlined when render works")
    viz.add_argument("--gold", default=None, help="comma-separated gold document start pages, e.g. 0,2")

    ev = sub.add_parser("eval", help="run built-in packet fixtures")
    ev.add_argument("--json", action="store_true")
    ev.add_argument("--dir", default=None, help="cache dir for generated PDFs")
    ev.add_argument(
        "--set",
        default="builtin",
        choices=["builtin", "dlnet-whole", "politax"],
        help="builtin fixtures (default), packet-dlnet-whole, or packet-politax (PoliTax-Split)",
    )
    ev.add_argument(
        "--data-dir",
        default=None,
        help="download cache for --set dlnet-whole (default ~/.cache/packet/dlnet-whole) "
        "or politax (default ~/.cache/packet/politax)",
    )
    ev.add_argument("--min-f1", type=_unit_interval, default=None,
                    help="per-fixture boundary F1 floor in [0,1] (tolerance 0); default 1.0, "
                         "which suits the deterministic built-in fixtures; lower it for "
                         "real-model or DocLayNet runs")
    ev.add_argument("--min-macro-f1", type=_unit_interval, default=None,
                    help="macro-average boundary F1 floor in [0,1]; default = the set floor "
                         "(politax --ocr-cache 0.41 on holdout; builtin = --min-f1)")
    ev.add_argument(
        "--boundary-weights",
        default=None,
        help="JSON logistic boundary weights for eval (optional; load errors exit 2)",
    )
    ev.add_argument(
        "--confirm-config",
        default=None,
        help="JSON mid-band confirmer (optional; off by default; load errors exit 2)",
    )
    ev.add_argument(
        "--ocr-cache",
        action="store_true",
        help="--set politax only (GMA-274, opt-in): feed scan pages from the cached "
             "politax-ocr text under <data-dir>/ocr; no OCR runs; off by default; "
             "gates holdout macro F1 >= 0.41 (GMA-274 Q7)",
    )
    ev.add_argument(
        "--viz-dir",
        default=None,
        help="after the run, write one self-contained HTML review per fixture into DIR "
             "(off by default). Reports can contain document text; put DIR under "
             ".packet-eval/ (already gitignored). Also writes known fail-mode fixtures, "
             "which are not part of the gated set.",
    )

    pt = sub.add_parser(
        "politax-train-weights",
        help="train schema-1 logistic weights on PoliTax trump PDFs only",
    )
    pt.add_argument(
        "--data-dir",
        default=None,
        help="PoliTax download cache (default ~/.cache/packet/politax)",
    )
    pt.add_argument(
        "-o",
        "--output",
        required=True,
        help="write exported JSON weights (not committed by default)",
    )

    po = sub.add_parser(
        "politax-ocr",
        help="optional OCR text cache for PoliTax scan pages (LightOn MLX; outside eval/CI)",
    )
    po.add_argument("--data-dir", default=None,
                    help="PoliTax download cache (default ~/.cache/packet/politax)")
    po.add_argument("--subject", default=None, help="only this manifest subject")
    po.add_argument("--file", default=None, help="only this PDF (manifest file or file_name)")
    po.add_argument("--limit-pages", type=int, default=None,
                    help="stop after this many engine calls (cached pages do not count)")
    po.add_argument("--max-tokens", type=int, default=4096)
    po.add_argument("--render-px", type=int, default=1540)
    po.add_argument(
        "--loop-stop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="stop a page when its tail compresses under the zlib loop rule "
             "(default: on; --no-loop-stop runs to eos or max tokens)",
    )
    po.add_argument("--loop-window-chars", type=int, default=1500,
                    help="loop-stop window in characters (default 1500)")
    po.add_argument("--only-looped", action="store_true",
                    help="re-run only cached truncated pages whose text trips the loop rule "
                         "at --loop-window-chars (GMA-417); records are overwritten, not deleted")
    mode = po.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="fetch PDFs, print selected/cached/pending pages; no model load")
    mode.add_argument("--report", action="store_true",
                      help="read-only totals for the PR (pages, engine, wall time)")
    ps = sub.add_parser(
        "politax-ship-check",
        help="run PoliTax default-on ship gate (GMA-291); does not change defaults",
    )
    ps.add_argument(
        "--weights",
        default=None,
        help="existing JSON weights (load errors exit 2); if omitted, trains trump weights "
             "to --train-output",
    )
    ps.add_argument(
        "--train-output",
        default=None,
        help="path to write freshly trained weights when --weights is omitted",
    )
    ps.add_argument("--data-dir", default=None, help="PoliTax cache (default ~/.cache/packet/politax)")
    ps.add_argument(
        "--dlnet-cache",
        default=None,
        help="dlnet-whole cache for item 4 (default ~/.cache/packet/dlnet-whole)",
    )
    ps.add_argument("--json", action="store_true")

    plan = sub.add_parser("eval-plan", help="plan DocLayNet synthetic packets from a catalog")
    plan.add_argument("--catalog", required=True)
    plan.add_argument("--slice", default="poly-seq")
    plan.add_argument("--split", default="val")
    plan.add_argument("--out", default="evals/generated")
    plan.add_argument("--count", type=int, default=8)

    args = parser.parse_args(argv)

    handler = {
        "eval": _cmd_eval,
        "politax-train-weights": _cmd_politax_train_weights,
        "politax-ocr": _cmd_politax_ocr,
        "politax-ship-check": _cmd_politax_ship_check,
        "eval-plan": _cmd_eval_plan,
        "parse": _cmd_parse,
        "viz": _cmd_viz,
    }.get(args.cmd)
    if handler is not None:
        return handler(args)

    path = Path(args.path)
    if not path.exists():
        print(f"not found: {path}", file=sys.stderr)
        return 2
    pipe = Pipeline(extractors=_extractors_or_exit(force_inspect=args.force_inspect))
    try:
        for event in pipe.stream(path):
            print(f"{event.kind.value:20} page={event.page} {json.dumps(event.payload)[:180]}")
    except OcrConfigError as exc:
        _fail_ocr_config(exc)
    return 0


def _parse_pipeline_config(args) -> PipelineConfig | None:
    config = _parse_backend_config(args)
    if config is None or not _attach_confirmer(config, getattr(args, "confirm_config", None)):
        return None
    return config


def _parse_backend_config(args) -> PipelineConfig | None:
    from packet.boundary_model import BoundaryWeightsError, load_logistic_scorer
    from packet.decision import DecisionBackendError, load_decision_config
    from packet.pipeline import PipelineConfig

    if args.boundary_weights and args.decision_config:
        print(
            "packet: --decision-config cannot be used with --boundary-weights",
            file=sys.stderr,
        )
        return None
    config = PipelineConfig()
    if args.boundary_weights:
        try:
            config.scorer = load_logistic_scorer(Path(args.boundary_weights))
        except BoundaryWeightsError as exc:
            print(f"packet: {exc}", file=sys.stderr)
            return None
    if args.decision_config:
        try:
            config.decision_backend = load_decision_config(Path(args.decision_config))
        except (DecisionBackendError, BoundaryWeightsError) as exc:
            print(f"packet: {exc}", file=sys.stderr)
            return None
    return config


_CONFIRM_FAILED = object()


def _load_confirmer(path: str | None):
    """Return a confirmer, None when the flag is omitted, or ``_CONFIRM_FAILED``.

    An omitted path returns before ``packet.confirm`` is imported.
    """
    if not path:
        return None
    from packet.boundary_model import BoundaryWeightsError
    from packet.confirm import load_confirm_config
    from packet.decision import DecisionBackendError

    try:
        return load_confirm_config(Path(path))
    except (DecisionBackendError, BoundaryWeightsError) as exc:
        print(f"packet: {exc}", file=sys.stderr)
        return _CONFIRM_FAILED


def _attach_confirmer(config: PipelineConfig, path: str | None) -> bool:
    confirmer = _load_confirmer(path)
    if confirmer is _CONFIRM_FAILED:
        return False
    if confirmer is not None:
        config.confirmer = confirmer
    return True


def _timing_decision_fields(config: PipelineConfig) -> dict:
    backend = config.decision_backend
    if backend is None:
        return {}
    return {
        "decision_backend": backend.backend_label,
        "decision_degraded_pages": list(backend.degraded_pages),
    }


def _cmd_parse(args) -> int:
    paths = [Path(p) for p in args.path]
    if len(paths) > 1 and not args.out_dir:
        print("packet parse: several PDFs need --out-dir", file=sys.stderr)
        return 2
    if len(paths) > 1 and args.output != "-":
        print("packet parse: -o takes one PDF; use --out-dir for several", file=sys.stderr)
        return 2
    stems = [p.stem for p in paths]
    dupes = sorted({s for s in stems if stems.count(s) > 1})
    if dupes:
        print(f"packet parse: several PDFs have the same name ({', '.join(dupes)}); "
              "their outputs would overwrite each other", file=sys.stderr)
        return 2
    missing = [p for p in paths if not p.exists()]
    if len(paths) == 1 and missing:
        print(f"not found: {missing[0]}", file=sys.stderr)
        return 2

    # One pipeline and one set of extractors for the whole run; OCR engines also sit in
    # the process-level cache, so the model loads once however many files there are.
    extractors = _extractors_or_exit(force_inspect=args.force_inspect)

    config = _parse_pipeline_config(args)
    if config is None:
        return 2
    pipe = Pipeline(extractors=extractors, config=config)
    if args.no_split:
        pipe.config.split_on_boundary = False
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    if not args.trace:
        return _parse_paths(args, paths, pipe, config, extractors, out_dir, None)

    target = Path(args.trace)
    try:
        # Check before ``with_name``: '.' and '/' have no name and would raise
        # ValueError there. An unsearchable parent raises PermissionError here.
        is_dir = target.is_dir()
    except OSError as exc:
        print(f"packet parse: cannot write trace {target}: {exc.strerror}", file=sys.stderr)
        return 2
    if is_dir:
        print(
            f"packet parse: cannot write trace {target}: {os.strerror(errno.EISDIR)}",
            file=sys.stderr,
        )
        return 2
    partial = target.with_name(target.name + ".partial")

    opened = False
    try:
        with open(partial, "w", encoding="utf-8", buffering=1) as trace_fh:
            opened = True
            try:
                code = _parse_paths(args, paths, pipe, config, extractors, out_dir, trace_fh)
            except BaseException:
                print(
                    f"packet parse: run failed; partial trace kept at {partial}",
                    file=sys.stderr,
                )
                raise
            if code != 0:
                print(
                    f"packet parse: run failed; partial trace kept at {partial}",
                    file=sys.stderr,
                )
                return code
    except OSError as exc:
        if opened:
            raise
        print(
            f"packet parse: cannot write trace {target}: {exc.strerror}",
            file=sys.stderr,
        )
        return 2
    os.replace(partial, target)
    return 0


def _parse_paths(args, paths, pipe, config, extractors, out_dir, trace_fh) -> int:
    from packet.decision import DecisionBackendError

    def on_event(event) -> None:
        trace_fh.write(json.dumps(event.model_dump(mode="json")) + "\n")

    failed = 0
    for path in paths:
        backend = config.decision_backend
        if backend is not None:
            backend.reset_parse_budget()
        for ext in extractors:
            if hasattr(ext, "ocr_timings"):
                ext.ocr_timings.clear()
        start = time.perf_counter()
        row: dict = {"file": path.name}
        try:
            if not path.exists():
                raise FileNotFoundError(f"not found: {path}")
            packet = pipe.parse(path, on_event=on_event if trace_fh is not None else None)
            text = json.dumps(packet.model_dump(), indent=2)
            if out_dir:
                out = out_dir / f"{path.stem}.json"
            elif args.output != "-":
                out = Path(args.output)
            else:
                out = None
            if out is None:
                print(text)
            else:
                out.write_text(text)
                print(f"wrote {out} ({packet.document_count()} document(s), "
                      f"{packet.origin.page_count} pages)")
            row.update(ok=True, pages=packet.origin.page_count, documents=packet.document_count())
            row.update(_timing_decision_fields(config))
        except OcrConfigError as exc:
            _fail_ocr_config(exc)
        except DecisionBackendError as exc:
            print(f"packet: {exc}", file=sys.stderr)
            row.update(ok=False, error=str(exc))
            _write_timing(args.timings, row, start, extractors)
            return 2
        except Exception as exc:  # one bad file must not stop a batch
            failed += 1
            row.update(ok=False, error=f"{type(exc).__name__}: {exc}")
            _write_timing(args.timings, row, start, extractors)
            if len(paths) == 1:
                raise
            print(f"packet: {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        _write_timing(args.timings, row, start, extractors)
    return 1 if failed else 0


def _gold_pages(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(part == "" for part in parts):
        raise ValueError("--gold must be comma-separated page numbers, for example 0,2")
    pages: list[int] = []
    for part in parts:
        try:
            page = int(part)
        except ValueError:
            raise ValueError(f"--gold page is not a whole number: {part!r}") from None
        if page < 0:
            raise ValueError(f"--gold page is not a whole number: {part!r}")
        pages.append(page)
    return pages


def _cmd_viz(args) -> int:
    from pydantic import ValidationError

    from packet.types import Packet
    from packet.viz import load_trace, render_html

    trace = Path(args.trace)
    tree_path = Path(args.tree)
    out = Path(args.output)
    if not trace.is_file():
        print(f"packet viz: trace not found: {trace}", file=sys.stderr)
        return 2
    if not tree_path.is_file():
        print(f"packet viz: packet json not found: {tree_path}", file=sys.stderr)
        return 2
    pdf = None
    if args.pdf:
        pdf = Path(args.pdf)
        if not pdf.is_file():
            print(f"packet viz: pdf not found: {pdf}", file=sys.stderr)
            return 2
    try:
        gold = _gold_pages(args.gold)
    except ValueError as exc:
        print(f"packet viz: {exc}", file=sys.stderr)
        return 2
    try:
        events = load_trace(trace)
        packet = Packet.model_validate(json.loads(tree_path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        print(f"packet viz: {exc}", file=sys.stderr)
        return 2
    try:
        out.write_text(render_html(packet, events, pdf=pdf, gold=gold), encoding="utf-8")
    except OSError as exc:
        print(f"packet viz: {exc}", file=sys.stderr)
        return 2
    return 0


def _write_timing(path: str | None, row: dict, start: float, extractors) -> None:
    if not path:
        return
    row["seconds"] = round(time.perf_counter() - start, 3)
    row["ocr_page_seconds"] = [round(t["seconds"], 3) for ext in extractors
                               for t in getattr(ext, "ocr_timings", [])]
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def _pipeline_for_boundary_weights(path: str | None) -> Pipeline | None:
    if not path:
        return Pipeline()
    from packet.boundary_model import BoundaryWeightsError, load_logistic_scorer

    try:
        scorer = load_logistic_scorer(Path(path))
    except BoundaryWeightsError as exc:
        print(f"packet: {exc}", file=sys.stderr)
        return None
    return Pipeline(config=PipelineConfig(scorer=scorer))


def _cmd_politax_ship_check(args) -> int:
    from packet.eval.politax_ship import evaluate_politax_ship, train_and_evaluate_ship
    from packet.eval.run import DEFAULT_POLITAX_CACHE, DEFAULT_WHOLEDOC_CACHE

    politax = Path(args.data_dir) if args.data_dir else DEFAULT_POLITAX_CACHE
    dlnet = Path(args.dlnet_cache) if args.dlnet_cache else DEFAULT_WHOLEDOC_CACHE
    if args.weights:
        from packet.boundary_model import BoundaryWeightsError, load_logistic_scorer

        try:
            load_logistic_scorer(Path(args.weights))
        except BoundaryWeightsError as exc:
            print(f"packet: {exc}", file=sys.stderr)
            return 2
        report = evaluate_politax_ship(Path(args.weights), politax, dlnet)
    else:
        out = Path(args.train_output or "/tmp/packet-politax-ship-weights.json")
        report = train_and_evaluate_ship(politax, out, dlnet)
    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    else:
        print(f"ship={'pass' if report.ship else 'FAIL'} outcome ({report.outcome})")
        for item in report.items:
            mark = "PASS" if item.passed else "FAIL"
            print(f"  {item.number}. [{mark}] {item.title}: {item.detail}")
        print(f"max holdout model p={report.max_holdout_model_p:.4f}")
    return 0 if report.ship else 1


def _cmd_politax_train_weights(args) -> int:
    from packet.eval.politax_train import train_trump_logistic
    from packet.eval.run import DEFAULT_POLITAX_CACHE

    data = Path(args.data_dir) if args.data_dir else DEFAULT_POLITAX_CACHE
    out = Path(args.output)
    _, rows = train_trump_logistic(data, out)
    print(
        f"wrote {out} ({len(rows.training_packets)} trump PDFs, "
        f"{len(rows.X)} training pages, {sum(rows.y)} gold cuts)"
    )
    return 0


def _cmd_politax_ocr(args) -> int:
    import importlib.metadata
    import importlib.util

    from packet.backends import LightOnExtractor, LoopRule
    from packet.eval import politax
    from packet.eval import politax_ocr as po
    from packet.eval.run import DEFAULT_POLITAX_CACHE

    data = (Path(args.data_dir) if args.data_dir else DEFAULT_POLITAX_CACHE).expanduser()
    repo = Path(__file__).resolve().parents[2]
    if data.resolve().is_relative_to(repo):
        print(f"packet: --data-dir {data} is inside the repo checkout; use a path outside git",
              file=sys.stderr)
        return 2
    err = _politax_ocr_arg_error(args)
    if err:
        print(err, file=sys.stderr)
        return 2
    engine = po.EngineId("lighton-mlx", LightOnExtractor.model, LightOnExtractor.revision,
                         LightOnExtractor.mode, args.max_tokens, args.render_px)
    if args.report:
        rep = po.report(data, engine)
        print(json.dumps(rep, indent=2))
        print(po.format_report(rep))
        return 0
    m = politax.load_manifest()
    t_setup = time.perf_counter()
    politax.fetch(m, cache=data)
    plans, native = po.plan_pages(m.docs, data, subject=args.subject, file=args.file)
    states = po.classify(plans, data, engine)
    setup_s = time.perf_counter() - t_setup
    print(f"selected {len(plans)} pages (<{po.OCR_MIN_NATIVE_CHARS} native chars), "
          f"native-text skipped {native}; cached {states['cached']} stale {states['stale']} "
          f"corrupt {states['corrupt']} pending {states['pending']}")
    rule = LoopRule(window_chars=args.loop_window_chars)
    plans = _only_looped(args, plans, data, rule, po)
    if args.dry_run:
        return 0
    if importlib.util.find_spec("mlx_vlm") is None:
        _fail_ocr_config(OcrConfigError("politax-ocr needs mlx-vlm", pip_extra="ocr-mlx"))
    ext = LightOnExtractor(max_tokens=args.max_tokens)
    sources: dict = {}
    recognize = _ocr_recognizer(ext, sources, data, engine.render_px,
                                rule, args.loop_stop, po)

    versions = {"packet": _version_or_dash(importlib.metadata, _DISTRIBUTION),
                "mlx_vlm": _version_or_dash(importlib.metadata, "mlx-vlm")}
    try:
        s = po.run(plans, recognize, data, engine, limit=args.limit_pages, versions=versions,
                   setup_s=setup_s, force=args.only_looped)
    except Exception as exc:  # noqa: BLE001 - any engine failure exits 1; log is kept
        print(f"packet: politax-ocr engine error: {exc}", file=sys.stderr)
        return 1
    finally:
        for src in sources.values():
            src.close()
    print(f"ocr_done {s.ocr_done} redone {s.redone} skipped_cached {s.skipped_cached} "
          f"truncated {s.truncated} wall_s {s.wall_s} gen_s {s.gen_s}")
    return 0


def _ocr_recognizer(ext, sources: dict, data: Path, render_px: int, rule, loop_stop: bool, po):
    from packet.source import PdfPageSource

    loop_rule = rule if loop_stop else None

    def recognize(plan):
        t0 = time.perf_counter()
        src = sources.get(plan.file)
        if src is None:
            for old in sources.values():
                old.close()
            sources.clear()
            src = sources[plan.file] = PdfPageSource(data / plan.file)
        img = src.render(plan.index, longest_px=render_px)
        render_s = time.perf_counter() - t0
        rec = ext.recognize(img, loop_rule=loop_rule)
        return po.PageResult(raw=rec.raw, tokens=rec.tokens, prompt_tokens=rec.prompt_tokens,
                             prefill_s=rec.prefill_s, decode_s=rec.decode_s, stop=rec.stop,
                             render_s=render_s)

    return recognize


def _politax_ocr_arg_error(args) -> str | None:
    if args.limit_pages is not None and args.limit_pages < 0:
        return "packet: --limit-pages must be >= 0"
    if args.loop_window_chars <= 0:
        return "packet: --loop-window-chars must be > 0"
    return None


def _only_looped(args, plans, data, rule, po):
    if not args.only_looped:
        return plans
    from packet.backends import _loop_fired

    picked = po.looped_plans(plans, data, lambda raw: _loop_fired(raw, rule))
    print(f"only-looped: {len(picked)} of {len(plans)} pages")
    return picked


def _version_or_dash(md, dist: str) -> str:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return "-"


@dataclass
class _EvalRun:
    results: list
    macro_results: list | None = None
    census: dict | None = None
    gold_totals: tuple | None = None
    holdout_baseline: object = None
    holdout_scorer: object = None
    scorer_fn: object = None
    ocr_stats: CacheStats | None = None


def _eval_arg_error(args) -> str | None:
    if args.ocr_cache and args.set != "politax":
        return "packet: --ocr-cache needs --set politax"
    if args.ocr_cache and args.boundary_weights:
        return "packet: --ocr-cache cannot be used with --boundary-weights"
    return None


def _eval_thresholds(args, ev) -> tuple[float, float]:
    floors = (ev.OCR_CACHE_FLOORS if args.ocr_cache else ev.SET_FLOORS).get(
        args.set, ev.SET_FLOORS[args.set])
    min_f1 = floors[0] if args.min_f1 is None else args.min_f1
    min_macro = floors[1] if args.min_macro_f1 is None else args.min_macro_f1
    return min_f1, min_macro


def _eval_politax(args, ev, pipe, viz_kw) -> _EvalRun:
    from packet.eval import politax
    from packet.eval.politax_split import compute_holdout_baseline
    from packet.eval.politax_train import holdout_scorecard

    data = Path(args.data_dir) if args.data_dir else ev.DEFAULT_POLITAX_CACHE
    m, fixtures = ev.prepare_politax(data)
    subjects = {d.file_name: d.subject for d in m.docs}
    run = _EvalRun(results=[])
    run.gold_totals = politax.corpus_gold_label_totals(m)
    run.census = politax.text_layer_census(fixtures, subjects=subjects)
    native_viz = _native_politax_viz(args, viz_kw)
    native_heur_results = [ev.run_fixture(fx, Pipeline(), **native_viz) for fx in fixtures]
    run.holdout_baseline = compute_holdout_baseline(m, fixtures, native_heur_results)
    run.scorer_fn = holdout_scorecard
    _fill_politax_results(args, ev, pipe, viz_kw, m, fixtures, data, run, native_heur_results)
    return run


def _native_politax_viz(args, viz_kw) -> dict:
    if args.ocr_cache or args.boundary_weights or args.confirm_config:
        return {}
    return viz_kw


def _fill_politax_results(args, ev, pipe, viz_kw, m, fixtures, data, run, native) -> None:
    if args.ocr_cache:
        _fill_politax_ocr(args, pipe, viz_kw, m, fixtures, data, run)
        return
    if args.boundary_weights or args.confirm_config:
        _fill_politax_pipe(args, ev, pipe, viz_kw, m, fixtures, run)
        return
    run.results = native


def _fill_politax_ocr(args, pipe, viz_kw, m, fixtures, data, run) -> None:
    from packet.eval.politax_ocr_eval import run_with_ocr_cache
    from packet.eval.politax_split import holdout_results

    ocr_config = pipe.config if args.confirm_config else None
    run.results, run.ocr_stats = run_with_ocr_cache(
        m, fixtures, data, config=ocr_config, **viz_kw
    )
    run.macro_results = holdout_results(m, fixtures, run.results)


def _fill_politax_pipe(args, ev, pipe, viz_kw, m, fixtures, run) -> None:
    run.results = [ev.run_fixture(fx, pipe, **viz_kw) for fx in fixtures]
    if args.boundary_weights:
        run.holdout_scorer = run.scorer_fn(m, fixtures, run.results)


def _eval_collect(args, ev, pipe, root, viz_kw) -> _EvalRun:
    if args.set == "dlnet-whole":
        data = Path(args.data_dir) if args.data_dir else ev.DEFAULT_WHOLEDOC_CACHE
        return _EvalRun(results=ev.run_dlnet_whole(data, root, pipeline=pipe, **viz_kw))
    if args.set == "politax":
        return _eval_politax(args, ev, pipe, viz_kw)
    return _EvalRun(results=ev.run_named_fixtures(root, pipeline=pipe, **viz_kw))


def _holdout_scorer_dict(scorer) -> dict:
    return {
        "macro_f1": scorer.macro_f1,
        "micro_boundary_p": scorer.micro_p,
        "micro_boundary_r": scorer.micro_r,
        "micro_boundary_f1": scorer.micro_f1,
        "per_packet_f1": scorer.per_packet_f1,
    }


def _politax_payload(run: _EvalRun) -> dict:
    from packet.eval.metrics import micro_boundary_prf

    mp, mr, mf = micro_boundary_prf(run.results)
    extra = {"micro_boundary_p": mp, "micro_boundary_r": mr, "micro_boundary_f1": mf}
    if run.gold_totals is not None:
        boundaries, sub_documents = run.gold_totals
        extra["gold_label_totals"] = {"boundaries": boundaries, "sub_documents": sub_documents}
    if run.census is not None:
        extra["text_layer_census"] = run.census
    if run.ocr_stats is not None:
        extra["ocr_cache"] = run.ocr_stats.as_dict()
    if run.holdout_baseline is not None:
        from packet.eval.politax_split import holdout_baseline_as_dict

        holdout_payload = holdout_baseline_as_dict(run.holdout_baseline)
        extra["holdout_heuristic"] = holdout_payload
        extra["holdout_baseline"] = holdout_payload
    if run.holdout_scorer is not None:
        extra["holdout_scorer"] = _holdout_scorer_dict(run.holdout_scorer)
    return extra


def _eval_json(args, ev, run: _EvalRun, gate, min_f1) -> int:
    payload = {
        "set": args.set,
        "fixtures": ev.results_as_dict(run.results, min_f1),
        "gate": {
            "passed": gate.passed,
            "failures": gate.failures,
            "macro_f1": gate.macro_f1,
            "min_f1": gate.min_f1,
            "min_macro_f1": gate.min_macro_f1,
            "macro_scope": "holdout" if run.macro_results is not None else "all",
        },
    }
    if args.set == "politax":
        payload.update(_politax_payload(run))
    print(json.dumps(payload, indent=2))
    return 0 if gate.passed else 1


def _print_eval_table(results, min_f1) -> None:
    print(f"{'fixture':16} {'cond':14} pages gold pred   P     R    F1 fOCR  gate")
    for r in results:
        mark = "PASS" if r.passed_gate(min_f1) else "FAIL"
        print(
            f"{r.name:16} {r.condition:14} {r.pages:5} {r.gold_docs:4} {r.pred_docs:4} "
            f"{r.boundary.precision:5.2f} {r.boundary.recall:5.2f} {r.boundary.f1:5.2f} "
            f"{len(r.false_ocr_pages):4}  {mark}"
        )


def _print_holdout_scorer(scorer) -> None:
    print("holdout with boundary weights:")
    print(
        f"  macro F1 {scorer.macro_f1:.4f}  "
        f"micro P {scorer.micro_p:.4f} "
        f"R {scorer.micro_r:.4f} "
        f"F1 {scorer.micro_f1:.4f}"
    )
    for name, f1 in scorer.per_packet_f1.items():
        print(f"    {name}: F1 {f1:.4f}")


def _print_politax_summary(run: _EvalRun) -> None:
    from packet.eval import politax
    from packet.eval.metrics import micro_boundary_prf

    print(politax.format_census(run.census))
    if run.gold_totals is not None:
        print(politax.format_gold_label_totals(*run.gold_totals))
    mp, mr, mf = micro_boundary_prf(run.results)
    print(f"micro boundary P {mp:.2f} R {mr:.2f} F1 {mf:.2f} (all {len(run.results)} packets)")
    if run.ocr_stats is not None:
        st = run.ocr_stats.as_dict()
        print(f"ocr cache (GMA-274 opt-in): pages used {st['pages_used']} "
              f"missing {st['pages_missing']} truncated {st['pages_truncated']}")
    if run.holdout_baseline is not None:
        from packet.eval.politax_split import format_holdout_baseline

        print(format_holdout_baseline(run.holdout_baseline))
    if run.holdout_scorer is not None:
        _print_holdout_scorer(run.holdout_scorer)


def _print_gate(run: _EvalRun, gate, min_f1) -> int:
    scope = " holdout" if run.macro_results is not None else ""
    print(f"macro{scope} F1 {gate.macro_f1:.2f} (min {gate.min_macro_f1:.2f}; "
          f"per-fixture min {min_f1:.2f})")
    if gate.passed:
        print("GATE PASS")
        return 0
    print("GATE FAIL")
    for f in gate.failures:
        print(f"  - {f}")
    return 1


def _cmd_eval(args) -> int:
    from packet.eval import run as ev

    root = Path(args.dir) if args.dir else None
    viz_dir = Path(args.viz_dir) if args.viz_dir else None
    viz_kw = {"viz_dir": viz_dir} if viz_dir is not None else {}
    min_f1, min_macro = _eval_thresholds(args, ev)
    err = _eval_arg_error(args)
    if err:
        print(err, file=sys.stderr)
        return 2
    pipe = _pipeline_for_boundary_weights(args.boundary_weights)
    if pipe is None:
        return 2
    if not _attach_confirmer(pipe.config, args.confirm_config):
        return 2
    run = _eval_collect(args, ev, pipe, root, viz_kw)
    if viz_dir is not None:
        ev.write_fail_mode_viz(root, viz_dir)
    gate = ev.evaluate_gate(run.results, min_f1=min_f1, min_macro_f1=min_macro,
                            macro_results=run.macro_results)
    if args.json:
        return _eval_json(args, ev, run, gate, min_f1)
    _print_eval_table(run.results, min_f1)
    if run.census is not None:
        _print_politax_summary(run)
    return _print_gate(run, gate, min_f1)


def _cmd_eval_plan(args) -> int:
    from packet.eval.doclaynet import (
        load_catalog,
        materialize_placeholder_packet,
        plan_packets,
        write_manifest,
    )

    catalog = Path(args.catalog)
    if not catalog.exists():
        print(f"not found: {catalog}", file=sys.stderr)
        return 2
    grouped = load_catalog(catalog)
    records = grouped.get(args.split, [])
    if not records:
        print(f"no records for split={args.split}", file=sys.stderr)
        return 2
    specs = plan_packets(
        records, slice_name=args.slice, split=args.split, packet_count=args.count
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(out / "manifest.json", specs)
    for spec in specs:
        materialize_placeholder_packet(spec, out)
    print(f"planned {len(specs)} packets under {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
