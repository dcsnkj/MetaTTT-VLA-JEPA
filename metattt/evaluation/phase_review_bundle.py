"""Build an oracle-blinded phase-boundary review bundle from real M5 reports."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from metattt.diagnostics.oracle import PHASE_NAMES


PUBLIC_SCHEMA_VERSION = "metattt.blind_phase_review.public.v1"
ANNOTATION_SCHEMA_VERSION = "metattt.blind_phase_review.annotation.v1"
PRIVATE_SCHEMA_VERSION = "metattt.blind_phase_review.private.v1"
REQUIRED_VIEWS = ("agentview", "wrist")
HIDDEN_SOURCE_KEYS = frozenset(
    {
        "adaptation",
        "condition",
        "done",
        "failure_type",
        "outcome",
        "phase",
        "phase_confidence",
        "reward",
        "should_adapt",
        "stable_grasp",
        "target_contact",
        "task_predicate",
        "trigger",
    }
)


@dataclass(frozen=True, slots=True)
class BlindPhaseReviewBundle:
    bundle_id: str
    output_dir: str
    episode_count: int
    frame_count: int
    public_manifest_sha256: str
    annotation_template_sha256: str
    private_mapping_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _load_json(path: Path, *, name: str) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"{name} does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{name} is not valid JSON: {path}") from error
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _require_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _require_string(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_int(value: Any, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return value


def _safe_source_image(capture_dir: Path, relative_path: Any, *, name: str) -> Path:
    value = _require_string(relative_path, name=name)
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{name} must be a safe relative path")
    root = capture_dir.resolve()
    source = (root / candidate).resolve()
    if root not in source.parents:
        raise ValueError(f"{name} escapes the capture directory")
    if not source.is_file():
        raise ValueError(f"{name} does not exist: {source}")
    return source


def _policy_frames(
    report: Mapping[str, Any],
    *,
    capture_dir: Path,
) -> tuple[tuple[int, Mapping[str, Path]], ...]:
    trace = report.get("trace")
    if not isinstance(trace, list):
        raise ValueError("report.trace must be a list")
    frames: list[tuple[int, Mapping[str, Path]]] = []
    seen_steps: set[int] = set()
    for trace_index, raw_entry in enumerate(trace):
        entry = _require_mapping(raw_entry, name=f"trace[{trace_index}]")
        if entry.get("kind") != "policy":
            continue
        policy_step = _require_int(
            entry.get("policy_step"), name=f"trace[{trace_index}].policy_step"
        )
        if policy_step in seen_steps:
            raise ValueError(f"duplicate policy step in report: {policy_step}")
        seen_steps.add(policy_step)
        input_images = _require_mapping(
            entry.get("input_images"), name=f"trace[{trace_index}].input_images"
        )
        views = {
            view: _safe_source_image(
                capture_dir,
                input_images.get(view),
                name=f"trace[{trace_index}].input_images.{view}",
            )
            for view in REQUIRED_VIEWS
        }
        frames.append((policy_step, views))
    frames.sort(key=lambda item: item[0])
    if not frames:
        raise ValueError("report contains no policy frames")
    expected_steps = list(range(frames[-1][0] + 1))
    if [step for step, _ in frames] != expected_steps:
        raise ValueError("policy frames must cover every step starting at zero")
    return tuple(frames)


def _registration_runs(registration: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    raw_runs = registration.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise ValueError("registration.runs must be a non-empty list")
    runs: list[Mapping[str, Any]] = []
    run_ids: set[str] = set()
    units: set[tuple[str, int, int, int]] = set()
    for index, raw_run in enumerate(raw_runs):
        run = _require_mapping(raw_run, name=f"registration.runs[{index}]")
        run_id = _require_string(run.get("run_id"), name=f"runs[{index}].run_id")
        unit = (
            _require_string(run.get("suite"), name=f"runs[{index}].suite"),
            _require_int(run.get("task_id"), name=f"runs[{index}].task_id"),
            _require_int(run.get("init_state_id"), name=f"runs[{index}].init_state_id"),
            _require_int(run.get("action_seed"), name=f"runs[{index}].action_seed"),
        )
        if run_id in run_ids:
            raise ValueError(f"duplicate registration run_id: {run_id}")
        if unit in units:
            raise ValueError(f"duplicate registered task/init/seed unit: {unit}")
        run_ids.add(run_id)
        units.add(unit)
        runs.append(run)
    return tuple(runs)


def _validate_report_unit(
    report: Mapping[str, Any],
    *,
    run: Mapping[str, Any],
    expected_phase: str,
) -> Mapping[str, Any]:
    environment = _require_mapping(report.get("environment"), name="report.environment")
    expected = (
        run.get("suite"),
        run.get("task_id"),
        run.get("init_state_id"),
        run.get("action_seed"),
    )
    actual = (
        environment.get("suite"),
        environment.get("task_id"),
        environment.get("init_state_id"),
        environment.get("seed"),
    )
    if actual != expected:
        raise ValueError(f"report unit {actual!r} does not match registration {expected!r}")
    trigger = _require_mapping(report.get("trigger"), name="report.trigger")
    if trigger.get("required_expected_phase") != expected_phase:
        raise ValueError("report expected phase differs from frozen registration")
    _require_string(environment.get("instruction"), name="report.environment.instruction")
    _require_string(report.get("project_revision"), name="report.project_revision")
    return environment


def _assert_no_hidden_source_keys(value: Any, *, path: str = "public_manifest") -> None:
    if isinstance(value, Mapping):
        leaked = HIDDEN_SOURCE_KEYS.intersection(value)
        if leaked:
            raise AssertionError(f"hidden source keys leaked at {path}: {sorted(leaked)}")
        for key, child in value.items():
            _assert_no_hidden_source_keys(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_no_hidden_source_keys(child, path=f"{path}[{index}]")


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return _sha256(path)


def _review_readme(bundle_id: str) -> str:
    return f"""# Blind phase-boundary review: {bundle_id}

Review only this `public` directory. Do not request or open `private_mapping.json`
until all annotations and the reviewer attestation are final.

Use both camera views. Label contiguous half-open `[start_step, end_step)` segments
with only the phase names listed in `annotation_template.json`. Cover every frame,
do not infer labels from model success, and record uncertainty in `review_notes`.
Each segment must have exactly `phase`, `start_step`, and `end_step` fields. Save a
completed copy as `completed_annotations.json`; do not overwrite the blank template.

The template is intentionally incomplete. Fill the reviewer identity/date,
attestation fields, evaluation windows, and contiguous phase segments. A second
person should resolve uncertain phase boundaries before the labels are admitted to
a paper-use phase bank.
"""


def build_blind_phase_review_bundle(
    registration_path: str | Path,
    *,
    reports_root: str | Path,
    output_dir: str | Path,
    blind_salt: str,
) -> BlindPhaseReviewBundle:
    """Copy registered RGB traces into an opaque public pack plus private mapping."""

    if not blind_salt.strip():
        raise ValueError("blind_salt must be non-empty")
    registration_path = Path(registration_path).resolve()
    reports_root = Path(reports_root).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite review bundle: {output_dir}")
    registration = _load_json(registration_path, name="registration")
    registration_id = _require_string(
        registration.get("registration_id"), name="registration.registration_id"
    )
    frozen_inputs = _require_mapping(
        registration.get("frozen_inputs"), name="registration.frozen_inputs"
    )
    expected_phase = _require_string(
        frozen_inputs.get("expected_phase"), name="frozen_inputs.expected_phase"
    )
    runs = _registration_runs(registration)
    registration_sha256 = _sha256(registration_path)

    loaded: list[
        tuple[Mapping[str, Any], Path, Mapping[str, Any], Mapping[str, Any], str]
    ] = []
    for run in runs:
        run_id = str(run["run_id"])
        report_path = (reports_root / run_id / "report.json").resolve()
        if reports_root not in report_path.parents:
            raise ValueError(f"run_id escapes reports root: {run_id!r}")
        report = _load_json(report_path, name=f"report for {run_id}")
        environment = _validate_report_unit(
            report, run=run, expected_phase=expected_phase
        )
        loaded.append((run, report_path, report, environment, _sha256(report_path)))

    bundle_material = "\n".join(
        [registration_sha256, *[item[-1] for item in loaded], blind_salt]
    )
    bundle_id = f"blind-phase-review-{_sha256_text(bundle_material)[:16]}"
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    public_root = temporary / "public"
    episodes_root = public_root / "episodes"
    episodes_root.mkdir(parents=True)
    public_episodes: list[dict[str, Any]] = []
    annotation_episodes: list[dict[str, Any]] = []
    private_episodes: list[dict[str, Any]] = []
    total_frames = 0
    try:
        for index, (run, report_path, report, environment, report_sha256) in enumerate(
            loaded, start=1
        ):
            blind_token = _sha256_text(f"{blind_salt}:{report_sha256}")[:10]
            blind_id = f"episode-{index:03d}-{blind_token}"
            capture_dir = report_path.parent / "capture"
            policy_frames = _policy_frames(report, capture_dir=capture_dir)
            episode_root = episodes_root / blind_id
            for view in REQUIRED_VIEWS:
                (episode_root / view).mkdir(parents=True)
            frame_records: list[dict[str, Any]] = []
            for policy_step, source_views in policy_frames:
                public_views: dict[str, str] = {}
                hashes: dict[str, str] = {}
                for view, source in source_views.items():
                    relative = Path("episodes") / blind_id / view / f"{policy_step:06d}.png"
                    destination = public_root / relative
                    shutil.copyfile(source, destination)
                    source_hash = _sha256(source)
                    if _sha256(destination) != source_hash:
                        raise RuntimeError(f"copied image hash mismatch: {source}")
                    public_views[view] = relative.as_posix()
                    hashes[view] = source_hash
                frame_records.append(
                    {"step": policy_step, "views": public_views, "sha256": hashes}
                )
            total_frames += len(frame_records)
            public_episodes.append(
                {
                    "blind_episode_id": blind_id,
                    "instruction": environment["instruction"],
                    "frame_count": len(frame_records),
                    "frames": frame_records,
                }
            )
            annotation_episodes.append(
                {
                    "blind_episode_id": blind_id,
                    "evaluation_window": {
                        "start_step": 0,
                        "end_step": len(frame_records),
                    },
                    "reference_segments": [],
                    "review_notes": "",
                }
            )
            private_episodes.append(
                {
                    "blind_episode_id": blind_id,
                    "run_id": run["run_id"],
                    "source_report": str(report_path),
                    "source_report_sha256": report_sha256,
                    "source_capture_dir": str(capture_dir.resolve()),
                    "project_revision": report["project_revision"],
                    "suite": environment["suite"],
                    "task_id": environment["task_id"],
                    "init_state_id": environment["init_state_id"],
                    "action_seed": environment["seed"],
                }
            )

        public_manifest = {
            "schema_version": PUBLIC_SCHEMA_VERSION,
            "bundle_id": bundle_id,
            "review_status": "awaiting_independent_human_annotation",
            "independence_requirements": {
                "source_oracle_hidden": True,
                "source_diagnostics_hidden": True,
                "reviewer_must_not_open_private_mapping": True,
            },
            "required_views": list(REQUIRED_VIEWS),
            "allowed_phase_names": list(PHASE_NAMES),
            "episode_count": len(public_episodes),
            "frame_count": total_frames,
            "episodes": public_episodes,
        }
        _assert_no_hidden_source_keys(public_manifest)
        annotation_template = {
            "schema_version": ANNOTATION_SCHEMA_VERSION,
            "bundle_id": bundle_id,
            "provenance": {
                "annotation_method": "independent_manual_visual_review",
                "annotator": "",
                "annotation_date": "",
                "independent_human_verified": None,
                "source_oracle_seen_before_annotation": None,
                "source_diagnostics_seen_before_annotation": None,
                "paper_use_status": "awaiting_completed_review_and_validation",
            },
            "allowed_phase_names": list(PHASE_NAMES),
            "episodes": annotation_episodes,
        }
        public_manifest_hash = _write_json(public_root / "manifest.json", public_manifest)
        annotation_hash = _write_json(
            public_root / "annotation_template.json", annotation_template
        )
        (public_root / "README.md").write_text(
            _review_readme(bundle_id), encoding="utf-8"
        )
        private_mapping = {
            "schema_version": PRIVATE_SCHEMA_VERSION,
            "bundle_id": bundle_id,
            "warning": "Do not share this mapping with reviewers before labels are final.",
            "registration_id": registration_id,
            "registration_path": str(registration_path),
            "registration_sha256": registration_sha256,
            "blind_salt_sha256": _sha256_text(blind_salt),
            "public_manifest_sha256": public_manifest_hash,
            "annotation_template_sha256": annotation_hash,
            "episodes": private_episodes,
        }
        private_hash = _write_json(temporary / "private_mapping.json", private_mapping)
        temporary.replace(output_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    return BlindPhaseReviewBundle(
        bundle_id=bundle_id,
        output_dir=str(output_dir),
        episode_count=len(public_episodes),
        frame_count=total_frames,
        public_manifest_sha256=public_manifest_hash,
        annotation_template_sha256=annotation_hash,
        private_mapping_sha256=private_hash,
    )
