# SPDX-License-Identifier: Apache-2.0
# CPU-only build & ASan/UBSan verification for bf16x and GeoRefine TBE codecs.
# Builds into /tmp/siliquant_bf16_codec_build so the source tree stays 0-ELF, 0-__pycache__.

SHELL := /bin/bash
CXX ?= g++
BUILD_DIR := /tmp/siliquant_bf16_codec_build

CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -Werror -pthread
ASAN_CXXFLAGS := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -std=c++17 -Wall -Wextra -Werror -pthread

.PHONY: all compile-cpu compile-shared test-cpu test-asan clean

all: compile-cpu compile-shared test-cpu test-asan

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

compile-cpu: $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CXX) $(CXXFLAGS) bf16_cpu_test.cpp bf16_codec_lib.cpp -lm -o $(BUILD_DIR)/bf16_cpu_test

compile-shared: $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CXX) $(CXXFLAGS) -fPIC -shared bf16_codec_lib.cpp -o $(BUILD_DIR)/libbf16_codec.so

test-cpu: compile-cpu compile-shared
	CUDA_VISIBLE_DEVICES="" $(BUILD_DIR)/bf16_cpu_test --self-test

test-asan: $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CXX) $(ASAN_CXXFLAGS) bf16_cpu_test.cpp bf16_codec_lib.cpp -lm -o $(BUILD_DIR)/bf16_cpu_asan
	CUDA_VISIBLE_DEVICES="" ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 $(BUILD_DIR)/bf16_cpu_asan --self-test 2> $(BUILD_DIR)/asan_stderr.txt
	test ! -s $(BUILD_DIR)/asan_stderr.txt

clean:
	@bd="$(BUILD_DIR)"; \
	test -n "$${bd:?BUILD_DIR must be non-empty}" && test "$${bd}" != "/"; \
	rm -f "$${bd:?}/bf16_cpu_test" "$${bd:?}/bf16_cpu_asan" "$${bd:?}/asan_stderr.txt" \
	      "$${bd:?}/libbf16_codec.so"; \
	rm -rf __pycache__; \
	if [ -d "$${bd:?}" ]; then rmdir "$${bd:?}" 2>/dev/null || true; fi
