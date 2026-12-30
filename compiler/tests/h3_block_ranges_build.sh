#!/usr/bin/env bash
# Overlay the S320 ModelSession interfaces on the frozen ranges source.
# The shared runner can execute the DDR case, but cannot parse SRAM links.
set -euo pipefail
if (( $# != 2 )); then
    echo "usage: $0 RANGES_20261230_DIRECTORY NEW_BUILD_DIRECTORY" >&2
    exit 2
fi
pkg=$(cd "$1" && pwd)
sw=$(cd "$(dirname "$0")"/../.. && pwd)
jobs=${BUILD_JOBS:-4}
(cd "$pkg" && sha256sum -c --quiet SHA256SUMS)
echo "95a585608418c96752a0f52a4bb5ab5ac26d28586d159fe2ea2e76f816364011  $pkg/src/ranges.tar.gz" | sha256sum -c -
mkdir -- "$2"
cd "$2"
mkdir cm rt
tar xzf "$pkg/src/ranges.tar.gz" -C cm
for name in rt rt-core rt-tests ranges-rt; do
    tar xzf "$pkg/src/$name.tar.gz" -C rt
done
cmp cm/config/ftlpu-max-fifo32.json "$pkg/ftlpu-max-fifo32.json"
find cm -type f -print0 | sort -z | xargs -0 sha256sum > cm.lock

# Keep the accelerated simulator, execution trace, DDR and validation code.
# Overlay the resident routes, certified leases and disjoint upload planner.
for path in include/ftlpu/software/runtime/{common_overlap.hpp,model_session.hpp,planar_input_batch.hpp,resident_column_map.hpp} \
            src/runtime/{c2c_weight_pager.cpp,model_session.cpp,resident_column_session.inc} \
            tests/runtime/{c2c_weight_ping_pong_test.cpp,ddr_handoff.hpp,nvx2_overlap_test.cpp} \
            tests/runtime/{resident_column_map_test.cpp,resident_stage_pair_runner.cpp}; do
    tr -d '\r' < "$sw/runtime/$path" > "rt/runtime/$path"
done
# Preserve the release's thread dependency and its DDR word order regression.
tr -d '\r' < rt/runtime/CMakeLists.txt > ranges-runtime.cmake
tr -d '\r' < "$sw/runtime/CMakeLists.txt" | sed -n \
    '/^add_executable(resident_column_map_test /,/^add_test(NAME resident_column_map_test /p' > column-test.cmake
test "$(wc -l < column-test.cmake)" -eq 3
awk '/^add_executable\(native_compute_image_test / {
        while ((getline line < "column-test.cmake") > 0) print line
        print ""
        ++hits
     }
     {print}
     END { if (hits != 1) exit 1 }' ranges-runtime.cmake > rt/runtime/CMakeLists.txt
grep -qF 'target_link_libraries(ftlpu_cmodel_static PUBLIC Threads::Threads)' rt/runtime/CMakeLists.txt
grep -qF 'nvx2_overlap_test' rt/runtime/CMakeLists.txt
find rt -type f -print0 | sort -z | xargs -0 sha256sum >merged.lock
echo "db81b8523e1eebc46a237eddc4875a6fa7b7198f7a3886a0fb492cb5da4d887b  $pkg/hardware_config.hpp" | sha256sum -c -
cmake -G Ninja -S "$PWD/rt" -B b -DFTLPU_CMODEL_DIR="$PWD/cm" \
    -DFTLPU_BUILD_COMPILER=OFF -DFTLPU_HARDWARE_CONFIG="$PWD/cm/config/ftlpu-max-fifo32.json" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -g1 -fno-omit-frame-pointer" \
    -DFTLPU_DDR_TIMING=BANKED -DFTLPU_EXPERIMENTAL_PAGE_HOLD=ON \
    -DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON -DFTLPU_EXPERIMENTAL_VXM_FP32_IO=ON \
    -DFTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL=ON -DFTLPU_EXPERIMENTAL_VXM_DUAL_LUT=OFF
cmp "$pkg/hardware_config.hpp" b/generated/include/ftlpu/core/hardware_config.hpp
cmake --build b --parallel "$jobs" --target resident_stage_pair_runner ftlpu_icu_program_export \
    nvx2_overlap_test resident_column_map_test runtime_common_barrier_test weight_ddr_layout_test \
    native_compute_image_test program_load_runtime_test c2c_weight_ping_pong_test
sha256sum b/runtime/{resident_stage_pair_runner,ftlpu_icu_program_export,nvx2_overlap_test} | tee bins.lock
sha256sum -c --quiet cm.lock
sha256sum -c --quiet merged.lock
export FTLPU_SIM_MXM_THREADS=4 FTLPU_PACKAGE_TRACE=off FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=fifo FTLPU_WEIGHT_DDR_LAYOUT=AUTO
ulimit -s 65536
ctest --test-dir b --output-on-failure -R '^(runtime_common_barrier_test|weight_ddr_layout_test|nvx2_overlap_test|resident_column_map_test|native_compute_image_test|program_load_runtime_test|c2c_weight_ping_pong_test)$' | tee ctest.log
grep -q '0 tests failed out of 7' ctest.log
