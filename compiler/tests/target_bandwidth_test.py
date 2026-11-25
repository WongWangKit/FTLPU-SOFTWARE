"""Exercise effective and legacy DDR bandwidth through the public target reader."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main(tool):
    effective = "ddr_effective_peak_bytes_per_second"
    legacy = "ddr_peak_bandwidth_mbytes_per_second"
    efficiency = "ddr_scheduling_efficiency_percent"
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        source = directory / "empty.mlir"
        source.write_text("module {}")
        config = directory / "target.json"
        output = directory / "lowered.mlir"
        command = [tool, "--input", source, "--output", output,
                   "--target-config", config, "--pipeline", "ftlpu-stablehlo-to-kernel"]
        for memory, rate, percent in [
            ({}, 51200, 90),
            ({legacy: 25600, efficiency: 80}, 25600, 80),
            ({effective: 20_480_000_000, efficiency: 80}, 20480, 100),
            ({effective: 1_200_000_000_000, legacy: 51200}, 1_200_000, 100),
        ]:
            config.write_text(json.dumps({"external_memory": memory}))
            subprocess.run(command, check=True)
            ir = output.read_text()
            assert f"{legacy} = {rate} : i64" in ir, memory
            assert f"{efficiency} = {percent} : i64" in ir, memory

        for rate in (0, -1, 51_200_000_001, (2**32) * 1_000_000, "invalid"):
            config.write_text(json.dumps({"external_memory": {effective: rate, legacy: 51200}}))
            failed = subprocess.run(command, capture_output=True, text=True)
            assert failed.returncode and "invalid target configuration" in failed.stderr, rate


if __name__ == "__main__":
    main(sys.argv[1])
