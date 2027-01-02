// CLI rule checks for the fixed-GPU service swap switches. The probe's parse() refuses every
// illegal combination before model or device I/O and exits 2; a valid default service parse
// proceeds to a model error and exits 1, so valid syntax is not mistaken for a rejected switch.
#include <cstdio>
#include <cstdlib>
#include <string>

static int failures = 0;

static int run(const std::string& probe, const std::string& args) {
#if defined(_WIN32)
    const std::string redirect = " >NUL 2>&1";
#else
    const std::string redirect = " >/dev/null 2>&1";
#endif
    const int status = std::system(("\"" + probe + "\" " + args + redirect).c_str());
#if defined(_WIN32)
    return status;
#else
    return (status >> 8) & 0xff;
#endif
}

static void expect_exit(const std::string& probe, int want, const std::string& args, const char* what) {
    const int got = run(probe, args);
    if (got != want) {
        ++failures;
        std::printf("FAIL: %s: exit %d (want %d): %s\n", what, got, want, args.c_str());
    }
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::printf("usage: segment_swap_option_test PROBE\n");
        return 2;
    }
    const std::string probe = argv[1];
    const std::string assets =
        "--pack x --native-dense-gguf x --ple-gguf x --cut 20 --chunk 512 --session 0102030405060708090a0b0c0d0e0f10";
    // Non-service --expert-swaps keeps its cached --windows rule.
    expect_exit(probe, 2, assets + " --expert-swaps 4", "swaps without --windows or --serve");
    // Serve swaps need --expert-pcie, static slots and a profile, without RAM or loan.
    expect_exit(probe, 2, assets + " --serve --loopback 0 --expert-swaps 4", "serve swaps without --expert-pcie");
    expect_exit(probe, 2, assets + " --serve --loopback 0 --expert-slots 128 --expert-profile x --expert-swaps 4",
                "serve swaps with slots and profile but without --expert-pcie");
    expect_exit(probe, 2, "--pack x --native-dense-gguf x --ple-gguf x --cut 20 --windows --expert-swaps 4",
                "--windows swaps without slots");
    expect_exit(probe, 2, assets + " --serve --loopback 0 --expert-pcie --expert-swaps 4", "serve swaps without slots");
    expect_exit(probe, 2, assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-swaps 4",
                "serve swaps without profile");
    expect_exit(probe, 2, assets + " --serve --loopback 0 --expert-pcie --expert-profile x --expert-swaps 4",
                "serve swaps without slots but with profile");
    expect_exit(probe, 2,
                assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-profile x --expert-loan --expert-swaps 4",
                "serve swaps with loan");
    expect_exit(probe, 2,
                assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-profile x --expert-ram-mib 1 --expert-swaps 4",
                "serve swaps with RAM budget");
    expect_exit(probe, 2,
                assets + " --serve --loopback 0 --expert-pcie --expert-slots 2 --expert-profile x --expert-swaps 4",
                "serve swaps above slots");
    expect_exit(probe, 2, assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-profile x --expert-swaps 0",
                "zero swaps");
    expect_exit(probe, 2, assets + " --serve --loopback 0 --expert-swaps 4 --expert-swap-retain-heat", "retain heat without swaps");
    expect_exit(probe, 2,
                assets + " --windows --expert-slots 128 --expert-profile x --expert-swaps 4 --expert-swap-retain-heat",
                "retain heat outside --serve");
    expect_exit(probe, 2,
                assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-profile x --expert-swaps 4 --calibrated-profile y",
                "calibrated profile in --serve");
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("segment_swap_option_test: all checks passed\n");
    return 0;
}
