"""Sequential frontend stages with original errors and reviewable artifacts."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import time
import traceback
from contextlib import contextmanager
from collections.abc import Mapping
from pathlib import Path

from .bundle import DTYPES, capture_signature, create_manifest, seal_bundle, validate_bundle, write_json
from .config import effective_config


def require_empty_output(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Refusing to overwrite non-empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def tool_versions() -> dict:
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("torch", "transformers", "safetensors", "numpy", "ml_dtypes"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


class Report:
    def __init__(self, output: Path, config: dict):
        self.output = output
        self.value = {"status": "running", "output": str(output.resolve()),
                      "requested_configuration": config, "tool_versions": tool_versions(), "stages": []}
        self.save()

    def save(self):
        write_json(self.output / "report.json", self.value)

    def log(self, **fields):
        line = json.dumps(fields, ensure_ascii=False)
        print(line, flush=True)
        with (self.output / "frontend.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    @contextmanager
    def stage(self, name):
        item = {"stage": name, "status": "running"}
        self.value["stages"].append(item)
        self.save()
        self.log(stage=name, status="started")
        start = time.perf_counter()
        try:
            yield item
        except BaseException as error:
            item.update(status="failed", error_type=type(error).__name__, error=str(error))
            self.value.update(status="failed", failed_stage=name)
            if name in ("numerical_verification", "backend"):
                key = "backend_verification" if name == "backend" else name
                self.value[key] = {"status": "failed", "error": str(error)}
            trace = traceback.format_exc()
            (self.output / "error.txt").write_text(trace, encoding="utf-8")
            with (self.output / "frontend.log").open("a", encoding="utf-8") as stream:
                stream.write(trace)
            self.log(stage=name, status="failed", error=str(error), traceback="error.txt")
            raise
        else:
            item["status"] = "passed"
        finally:
            item["elapsed_seconds"] = round(time.perf_counter() - start, 6)
            self.save()
            self.log(stage=name, status=item["status"], elapsed_seconds=item["elapsed_seconds"])


def _numerics(config, checkpoint, capture, loaded_state_dtypes=None) -> dict:
    loaded = {item["dtype"] for item in capture["inputs"] if item["kind"] in ("PARAMETER", "BUFFER")}
    dtype_names = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}
    casts = []
    checkpoint_tensors = checkpoint.get("tensors", {})
    for item in capture["inputs"]:
        for name in item.get("hf_names", []):
            stored = checkpoint_tensors.get(name)
            observed_dtype = (loaded_state_dtypes or {}).get(name,
                item["dtype"] if config["quantization"] == "none" else config["load_dtype"])
            if stored and dtype_names.get(stored["dtype"], stored["dtype"]) != observed_dtype:
                casts.append({"parameter": item["target"], "hf_name": name,
                              "from": stored["dtype"], "to": observed_dtype})
    transformations = []
    if casts:
        transformations.append({"stage": "hf_loading", "operation": "dtype_cast", "tensors": casts})
    return {"checkpoint_storage": checkpoint,
            "requested_load_dtype": config["load_dtype"], "observed_state_dtypes": sorted(loaded),
            "quantization": config["quantization"], "transformations": transformations,
            "export_compute_policy": "torch_export_preserve_captured_operations"}


def _compare(wrapped, exported, inputs, program, rtol, atol, output=None,
             criterion="strict_torch_close"):
    import torch
    from torch.utils._pytree import tree_flatten

    with torch.inference_mode():
        reference = wrapped(*inputs)
        captured = exported.module()(*inputs)
        converted = program(*inputs)
    reference_values, reference_tree = tree_flatten(reference)
    metrics = {}
    failures = []
    if output is not None:
        import numpy as np
        from .tensor_io import numpy_tensor
        (output / "validation").mkdir(exist_ok=True)
        metrics["reference_outputs"] = []
        metrics["actual_outputs"] = []
        for index, value in enumerate(reference_values):
            array = numpy_tensor(value)
            relative = f"validation/reference_{index}.npy"
            np.save(output / relative, array, allow_pickle=False)
            metrics["reference_outputs"].append({"file": relative, "shape": list(array.shape), "dtype": str(array.dtype)})
    for label, result in (("capture", captured), ("archive", converted)):
        values, tree = tree_flatten(result)
        if tree != reference_tree or len(values) != len(reference_values):
            raise ValueError(f"{label} output structure differs from framework output")
        maximum = 0.0
        for index, (value, expected) in enumerate(zip(values, reference_values)):
            from .tensor_io import torch_tensor
            actual = torch_tensor(value).cpu()
            expected = expected.cpu()
            if output is not None:
                array = numpy_tensor(actual)
                relative = f"validation/{label}_{index}.npy"
                np.save(output / relative, array, allow_pickle=False)
                metrics["actual_outputs"].append({"file": relative, "shape": list(array.shape),
                                                   "dtype": str(array.dtype), "stage": label})
            if label == "archive" and criterion == "legacy_bf16_checkpoint":
                if actual.dtype != torch.bfloat16 or expected.dtype != torch.bfloat16:
                    raise ValueError("existing BF16 criterion applies only to BF16 outputs")
                from .profile_validation import check_legacy_bf16
                observed = check_legacy_bf16(actual.float().numpy(), expected.float().numpy(), raise_on_error=False)
                observed["strict_fp32_tolerance"] = {
                    "rtol": rtol, "atol": atol,
                    "violations": int((~torch.isclose(actual.float(), expected.float(), rtol=rtol, atol=atol)).sum()),
                }
                metrics[label] = observed
                if observed["status"] == "failed":
                    failures.append(f"{label} output {index}: {observed}")
            else:
                torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
            if actual.numel():
                maximum = max(maximum, float((actual.to(torch.float64) - expected.to(torch.float64)).abs().max()))
        if label not in metrics:
            metrics[label] = {"max_absolute_error": maximum, "rtol": rtol, "atol": atol}
    if output is not None:
        write_json(output / "validation/numerical_comparison.json", metrics)
    if failures:
        raise AssertionError("existing BF16 checkpoint criterion failed: " + "; ".join(failures))
    return metrics


def backend_arguments(tool, options, *, row_program=False):
    """Forward explicit target settings to C++. Leave unspecified policy to the compiler."""
    if options is None:
        return []
    if not isinstance(options, Mapping):
        raise ValueError("backend options must be a mapping")
    flags = []
    for key, value in options.items():
        if key == "target_config":
            from .kernel import tool_path
            path = Path(value)
            if not path.is_file():
                raise ValueError(f"missing backend target configuration: {path}")
            value = tool_path(path, tool)
        elif row_program and key in ("row_tile_trials", "row_storage_bytes", "row_bandwidth_mbps",
                                      "row_ingress_mbps", "row_egress_mbps"):
            if type(value) is not int or value <= 0:
                raise ValueError(f"invalid backend option {key}")
            value = str(value)
        elif key not in ("sxm_architecture", "icu_compression", "mxm_execution", "projection_paging"):
            raise ValueError(f"unsupported backend option {key}")
        if not isinstance(value, str) or not value or value.startswith("-"):
            raise ValueError(f"invalid backend option {key}")
        flags.extend(("--" + key.replace("_", "-"), value))
    return flags


def _backend_inputs(exported, capture, inputs):
    """Bind flattened public tensors in the export signature's order, including kwargs."""
    from .bundle import tensor_spec
    samples = (inputs, {}) if inputs is not None else exported.example_inputs
    users = [s for s in capture["inputs"] if s["kind"] == "USER_INPUT"]
    if samples is None:
        return None if users else {}
    spec = exported.call_spec.in_spec
    if spec is None:
        raise ValueError("cannot bind example inputs without an exported input tree")
    values = spec.flatten_up_to(samples)
    bindings = {}
    for user, value in zip(users, values, strict=True):
        if tensor_spec(value) != {key: user[key] for key in ("shape", "dtype")}:
            raise ValueError(f'{user["name"]}: example input shape/dtype mismatch')
        bindings[user["name"]] = value
    return bindings


def export_model(model, output, *, example_inputs=None, verify_numerics=False,
                 rtol=1e-4, atol=1e-5, backend_tool=None, backend_pipeline="ftlpu-verify-kernel",
                 attention_precision=None, capture_only=False, state=None, input_provenance=None,
                 materialize_inputs=False, backend_options=None):
    """Export an HF configuration, nn.Module, ExportedProgram or trusted PT2 path.

    Use backend_pipeline="ftlpu-row-program" with the verifier ftlpu_opt and
    backend_options={"target_config": ...} for a compiled row program. The
    sibling ftlpu-compile selects the strategy from the verified Kernel.
    """
    output = Path(output)
    require_empty_output(output)
    hf_config = isinstance(model, dict)
    report = Report(output, model if hf_config else {"source": type(model).__name__})
    report.log(output=str(output.resolve()), tool_versions=report.value["tool_versions"])
    with report.stage("configuration"):
        config = effective_config(model) if hf_config else None
        if capture_only and (backend_pipeline != "ftlpu-verify-kernel" or attention_precision or state):
            raise ValueError("capture-only cannot select a Kernel precision, state or pipeline")
        if backend_pipeline != "ftlpu-verify-kernel" and not backend_tool:
            raise ValueError("an additional backend pipeline requires --backend-tool")
        if backend_options and backend_pipeline == "ftlpu-verify-kernel":
            raise ValueError("backend options require an explicit backend pipeline")
        row_program = backend_pipeline == "ftlpu-row-program"
        flags = backend_arguments(backend_tool, backend_options, row_program=row_program)
        if row_program:
            if "--target-config" not in flags:
                raise ValueError("a row program requires target_config")
            opt = Path(shutil.which(str(backend_tool)) or backend_tool)
            compiler = opt.with_name("ftlpu-compile" + opt.suffix)
            if not compiler.is_file():
                raise ValueError(f"missing row compiler next to the Kernel verifier: {compiler}")
            compiler = compiler.resolve()
    with report.stage("loading"):
        import torch
        from .capture import load_archive
        exported = None
        inputs = example_inputs
        checkpoint = {"status": "unknown"}
        if hf_config:
            from .hf import load_model, prepare_entry, checkpoint_metadata
            model = load_model(config)
            checkpoint = checkpoint_metadata(model, config)
            wrapped, inputs = (prepare_entry(model, config) if inputs is None
                               else prepare_entry(model, config, inputs))
        elif isinstance(model, torch.nn.Module):
            if inputs is None:
                raise ValueError("nn.Module export requires example_inputs")
            wrapped = model
        else:
            exported = model if isinstance(model, torch.export.ExportedProgram) else load_archive(Path(model))
            if verify_numerics or inputs is not None:
                raise ValueError("PT2 import has no source module for example_inputs or numerical comparison")
            wrapped = model = None
    with report.stage("capture"):
        if exported is None:
            with torch.inference_mode():
                exported = torch.export.export(wrapped, inputs, strict=config["strict"] if hf_config else False)
        # HF attention can retain non-serializable Python callbacks. Functionalize
        # the capture before recording its signature so the saved graph agrees.
        if capture_only and any(n.op == "call_function" and
                                getattr(n.target, "__name__", "") == "lazy_load_decompositions"
                                for n in exported.graph.nodes):
            exported = exported.run_decompositions({})
        (output / "capture_graph.txt").write_text(str(exported.graph_module), encoding="utf-8")
        capture = capture_signature(exported, wrapped if hf_config and config["quantization"] != "none" else model)
        if not hf_config:
            config = {"model": type(model).__name__ if model is not None else "ExportedProgram",
                      "entry": "forward", "entry_options": {}, "revision": None, "loader": None,
                      "load_dtype": None, "quantization": "none", "verification": "strict_torch_close",
                      "exporter": "torch_export",
                      "inputs": [dict(name=x["name"], shape=x["shape"], dtype=x["dtype"])
                                 for x in capture["inputs"] if x["kind"] == "USER_INPUT"]}
        report.value["effective_configuration"] = config
        write_json(output / "configuration.json", config)
        model_config = getattr(model, "config", None)
        source = {"model": config["model"], "requested_revision": config["revision"],
                  "resolved_commit": getattr(model_config, "_commit_hash", None),
                  "model_type": getattr(model_config, "model_type", config["model"]), "loader": config["loader"],
                  "entry": config["entry"], "entry_options": config["entry_options"]}
        if config["quantization"] != "none":
            roles_by_target = {entry["target"]: entry for entry in wrapped.profile["roles"].values()}
            for item in capture["inputs"]:
                if item["target"] in roles_by_target:
                    item["hf_names"] = [roles_by_target[item["target"]]["hf_name"]]
        for item in capture["inputs"]:
            source_name = getattr(wrapped, "frontend_hf_names", {}).get(item["target"])
            if source_name:
                item["hf_names"] = [source_name]
        write_json(output / "capture_signature.json", capture)
        loaded_state_dtypes = {name: str(value.dtype).removeprefix("torch.")
                               for name, value in model.named_parameters(remove_duplicate=False)} if model is not None else {}
        numerics = _numerics(config, checkpoint, capture, loaded_state_dtypes)
        numerics["transformations"].extend(getattr(wrapped, "frontend_transformations", []))
        if hasattr(wrapped, "frontend_backend_profile"):
            numerics["backend_numeric_profile"] = wrapped.frontend_backend_profile
            numerics["backend_numeric_contract"] = "existing BF16 RMSNorm backend; arithmetic and rounding differ from HF, explicitly compared"
        if example_inputs is not None:
            from .tensor_io import numpy_tensor
            import numpy as np
            (output / "validation").mkdir(exist_ok=True)
            for index, value in enumerate(inputs):
                np.save(output / "validation" / f"input_{index}.npy", numpy_tensor(value), allow_pickle=False)
            write_json(output / "input_provenance.json", input_provenance or {"source": "explicit_caller_tensor"})
        if config["quantization"] != "none":
            numerics["transformations"].extend(wrapped.profile["transformations"])
            numerics["backend_numeric_contract"] = wrapped.profile["numerical_contract"]
    if config["quantization"] != "none":
        with report.stage("profile_reference"):
            from .profile_validation import save_profile_evidence
            report.value["profile_comparison"] = save_profile_evidence(model, wrapped, inputs, output)
    with report.stage("conversion") as stage:
        torch.export.save(exported, output / "capture.pt2")
        module = None
        if not capture_only:
            from .importer import import_exported_program
            module = import_exported_program(exported, backend_tool=backend_tool,
                                             attention_precision=attention_precision, state=state)
            kernel = module.write(output)
            stage["boundary"] = module.abi["boundary"]
            stage["patterns"] = module.abi.get("patterns", [])
            report.value["backend_verification"] = {"status": "passed", "pipeline": "ftlpu-verify-kernel"}
        else:
            stage["capture_only"] = True
            report.value["backend_verification"] = {"status": "not_requested"}
    with report.stage("bundle_validation"):
        manifest = create_manifest(output, config, capture, source, report.value["tool_versions"], numerics,
                                   version=2)
        if module is not None:
            from .bundle import kernel_index
            manifest["kernel"] = kernel_index(output)
            write_json(output / "manifest.json", manifest)
        if config["quantization"] != "none":
            manifest["backend_profile"] = "backend_profile.json"
            manifest["validation_inputs"] = [
                {"file": "validation/input_0.npy", "shape": list(inputs[0].shape), "dtype": "bfloat16"}]
            manifest["profile_evidence"] = [str(path.relative_to(output)).replace("\\", "/")
                                            for path in sorted((output / "validation").iterdir())]
            write_json(output / "manifest.json", manifest)
        if example_inputs is not None:
            manifest["validation_inputs"] = [
                {"file": f"validation/input_{index}.npy", "shape": list(value.shape),
                 "dtype": str(value.dtype).removeprefix("torch.")}
                for index, value in enumerate(inputs)]
            manifest["input_provenance"] = "input_provenance.json"
            write_json(output / "manifest.json", manifest)
        manifest = validate_bundle(output)
        # Describe observed IR ABI dtypes, including mixed precision. There is
        # no fictional global W8A16/export dtype or physical memory layout.
        manifest["numerics"]["export_signature_dtypes"] = sorted({
            spec["dtype"] for func in manifest["functions"]
            for spec in func["arguments"] + func["outputs"]})
        manifest["numerics"]["export_tensor_dtypes"] = sorted({
            DTYPES.get(dtype, dtype) for dtype in re.findall(
                r"tensor<(?:[0-9]+x)*([a-z][a-zA-Z0-9]*)>",
                kernel.read_text(encoding="utf-8"))
        }) if module is not None else manifest["numerics"]["export_signature_dtypes"]
        if module is not None:
            # These are explicit operations in the captured model. The loader
            # did not quantize the source checkpoint.
            blocks = [p for p in module.abi.get("patterns", []) if p["kind"] == "block_linear"]
            if blocks:
                manifest["numerics"]["captured_block_linear"] = blocks
        write_json(output / "manifest.json", manifest)
        report.log(manifest=str((output / "manifest.json").resolve()),
                   functions=manifest.get("kernel", {}).get("mlir", manifest["capture_archive"]),
                   parameters=len(manifest["tensors"]), constants=len(manifest["constants"]))
    report.value["numerical_verification"] = {"status": "not_requested"}
    if verify_numerics:
        with report.stage("numerical_verification"):
            from .capture import load_saved_program
            program = load_saved_program(output, manifest)
            report.value["numerical_verification"] = {"status": "passed", **_compare(
                wrapped, exported, inputs, program, rtol, atol, output, config["verification"])}
    if row_program:
        # Use the export signature to keep keyword and nested inputs in the
        # exact same ABI order as ordinary Kernel lowering. Never select a
        # graph family, tile count, memory layout or schedule in Python.
        from .kernel import tool_path
        with report.stage("input_binding") as stage:
            bindings = _backend_inputs(exported, capture, inputs)
            if bindings is None:
                raise ValueError("a row program requires a complete example invocation")
            stage["input_binding"] = "caller" if inputs is not None else "exported_program"
            files = module.materialize_inputs(output, bindings, tool=compiler)
            if any("\n" in p or "\r" in p for p in files):
                raise ValueError("invalid line break in logical input path")
            # The device packer owns inputs.txt. Keep its logical operand
            # list in a distinct namespace even in the same directory.
            (output / "logical_inputs.txt").write_text("".join(f"{p}\n" for p in files), encoding="utf-8")
    elif materialize_inputs:
        with report.stage("input_binding"):
            if inputs is None or module is None or backend_pipeline != "ftlpu-verify-kernel":
                raise ValueError("materialize_inputs requires an example invocation and Kernel export")
            names = [s["name"] for s in capture["inputs"] if s["kind"] == "USER_INPUT"]
            files = module.materialize_inputs(output, dict(zip(names, inputs, strict=True)))
            (output / "inputs.txt").write_text("".join(f"{p}\n" for p in files), encoding="utf-8")
    if backend_pipeline != "ftlpu-verify-kernel":
        from .kernel import tool_path
        with report.stage("backend") as stage:
            if row_program:
                artifact = output / "row_program.json"
                command = [str(compiler), "--input-stage", "kernel", "--input", tool_path(kernel, compiler),
                           "--logical-inputs", tool_path(output / "logical_inputs.txt", compiler),
                           "--emit-row-program", "--output", tool_path(artifact, compiler), *flags]
            else:
                bindings = _backend_inputs(exported, capture, inputs)
                stage["input_binding"] = "unbound"
                if bindings is not None:
                    stage["input_binding"] = "caller" if inputs is not None else "exported_program"
                    kernel = module.bind(output, bindings, tool=backend_tool)
                artifact = output / "backend.mlir"
                command = [str(backend_tool), "--input", tool_path(kernel, backend_tool),
                           "--output", tool_path(artifact, backend_tool), "--pipeline", backend_pipeline, *flags]
            stage["command"] = command
            result = subprocess.run(command, capture_output=True)
            (output / "backend.stdout.txt").write_bytes(result.stdout)
            (output / "backend.stderr.txt").write_bytes(result.stderr)
            stage["returncode"] = result.returncode
            if result.returncode != 0:
                detail = result.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"backend failed with exit code {result.returncode}: "
                                   f"{detail[:1200]} (see backend.stderr.txt)")
            if not artifact.is_file():
                raise RuntimeError(f"backend reported success without producing {artifact.name}")
            if row_program:
                program = json.loads(artifact.read_bytes())
                if not isinstance(program, dict) or not isinstance(program.get("format"), str):
                    raise RuntimeError("missing row program format")
                stage["row_program"] = artifact.name
                stage["format"] = program["format"]
                stage["device_execution"] = False
            report.value["backend_verification"] = {"status": "passed", "pipeline": backend_pipeline}
    if verify_numerics:
        with report.stage("bundle_sealing"):
            seal_bundle(output)
    report.value["status"] = "passed"
    report.save()
    report.log(status="passed", bundle=str(output.resolve()))
    return manifest
