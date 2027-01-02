// CLI rule checks for the fixed-GPU service swap switches. Every illegal combination must
// exit 2 with its own diagnostic; a legal static-slot swap command (with a generated STRP v1
// profile) must get past parsing and only fail when it opens the dummy model pack. No GPU or
// real model asset is needed.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

static int failures = 0;

static int normalise(int status) {
#if defined(_WIN32)
    return status;
#else
    if (status == -1) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

static bool set_env(const char* name, const char* value) {
#if defined(_WIN32)
    return _putenv_s(name, value ? value : "") == 0;
#else
    return value ? setenv(name, value, 1) == 0 : unsetenv(name) == 0;
#endif
}

static std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

struct Run {
    int code = -1;
    std::string err;
};

static Run run_capture(const std::string& probe, const std::string& args, const std::string& errpath) {
    std::error_code ec;
    std::filesystem::remove(errpath, ec);
#if defined(_WIN32)
    const std::string command = "\"" + probe + "\" " + args + " >NUL 2>" + errpath;
#else
    const std::string command = "\"" + probe + "\" " + args + " >/dev/null 2>" + errpath;
#endif
    const int status = std::system(command.c_str());
    Run run{normalise(status), read_file(errpath)};
    std::filesystem::remove(errpath, ec);
    return run;
}

static void expect_rejected(const std::string& probe, const std::string& args, const char* diagnostic,
                            const std::string& errpath, const char* what) {
    const Run got = run_capture(probe, args, errpath);
    if (got.code != 2) {
        ++failures;
        std::printf("FAIL: %s: exit %d (want 2): %s\n", what, got.code, args.c_str());
    }
    if (got.err.find(diagnostic) == std::string::npos) {
        ++failures;
        std::printf("FAIL: %s: stderr lacks '%s': %s\nstderr: %s\n", what, diagnostic, args.c_str(),
                    got.err.c_str());
    }
}

static bool poke_port(unsigned port) {
#if defined(_WIN32)
    static bool started = false;
    if (!started) {
        WSADATA data;
        if (WSAStartup(MAKEWORD(2, 2), &data) != 0) return false;
        started = true;
    }
    SOCKET sock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sock == INVALID_SOCKET) return false;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<unsigned short>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const bool ok = ::connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0;
    ::closesocket(sock);
    return ok;
#else
    const int sock = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) return false;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<unsigned short>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const bool ok = ::connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0;
    ::close(sock);
    return ok;
#endif
}

struct PositiveRun {
    int code = -1;
    std::string out;
    std::string err;
};

static PositiveRun run_positive(const std::string& probe, const std::string& args, const std::string& errpath) {
    std::error_code ec;
    std::filesystem::remove(errpath, ec);
    const std::string command = "\"" + probe + "\" " + args + " 2>" + errpath;
#if defined(_WIN32)
    FILE* pipe = _popen(command.c_str(), "r");
#else
    FILE* pipe = popen(command.c_str(), "r");
#endif
    PositiveRun run;
    if (!pipe) {
        run.err = "cannot spawn probe";
        return run;
    }
    bool connected = false;
    char buffer[1024];
    while (std::fgets(buffer, sizeof buffer, pipe)) {
        run.out += buffer;
        if (!connected) {
            unsigned port = 0;
            if (std::sscanf(buffer, "PORT %u", &port) == 1 && port && port <= 65535) {
                connected = poke_port(port);
                if (!connected) {
                    ++failures;
                    std::printf("FAIL: could not connect to probe listener on PORT %u\n", port);
                }
            }
        }
    }
#if defined(_WIN32)
    const int status = _pclose(pipe);
#else
    const int status = pclose(pipe);
#endif
    run.code = normalise(status);
    run.err = read_file(errpath);
    std::filesystem::remove(errpath, ec);
    return run;
}

// Minimal legal STRP v1 profile: 40 layers x 256 experts, 256 ranked pairs (128 per segment
// at cut 20), want = n_ranked and the trailing rank table present. The service reads it in
// select_static_cache() after CLI validation, before any model asset is opened.
static bool write_profile(const std::filesystem::path& path) {
    constexpr uint32_t n_layers = 40, n_expert = 256;
    std::vector<std::pair<uint16_t, uint16_t>> pairs;
    pairs.reserve(256);
    for (uint32_t i = 0; i < 128; ++i) pairs.emplace_back(uint16_t(i % 20), uint16_t(i / 20));
    for (uint32_t i = 0; i < 128; ++i) pairs.emplace_back(uint16_t(20 + i % 20), uint16_t(i / 20));
    std::vector<int32_t> table((size_t) n_layers * n_expert, -1);
    for (size_t rank = 0; rank < pairs.size(); ++rank)
        table[(size_t) pairs[rank].first * n_expert + pairs[rank].second] = (int32_t) rank;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write("STRP", 4);
    const uint32_t header[5] = {1u, n_layers, n_expert, uint32_t(pairs.size()), uint32_t(pairs.size())};
    out.write(reinterpret_cast<const char*>(header), sizeof header);
    for (const auto& pair : pairs) {
        const uint16_t raw[2] = {pair.first, pair.second};
        out.write(reinterpret_cast<const char*>(raw), sizeof raw);
    }
    out.write(reinterpret_cast<const char*>(table.data()), (std::streamsize) (table.size() * sizeof(int32_t)));
    out.flush();
    const bool ok = out.good();
    out.close();
    return ok;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::printf("usage: segment_swap_option_test PROBE\n");
        return 2;
    }
    const std::string probe = argv[1];
#if defined(_WIN32)
    const int pid = _getpid();
#else
    const int pid = (int) getpid();
#endif
    const std::string suffix = std::to_string(pid);
    const std::string errpath = "segment_swap_option_" + suffix + "_stderr.txt";
    const std::filesystem::path profile = "segment_swap_option_" + suffix + "_profile.bin";
    std::error_code ec;
    const std::string assets =
        "--pack x --native-dense-gguf x --ple-gguf x --cut 20 --chunk 512 --session 0102030405060708090a0b0c0d0e0f10";

    expect_rejected(probe, assets + " --expert-swaps 4", "swaps require cached --windows", errpath,
                    "swaps without --windows or --serve");
    expect_rejected(probe, "--pack x --native-dense-gguf x --ple-gguf x --cut 20 --windows --expert-swaps 4",
                    "swaps require cached --windows", errpath, "--windows swaps without slots");
    expect_rejected(probe, assets + " --serve --loopback 0 --expert-swaps 4", "service swaps require", errpath,
                    "serve swaps without --expert-pcie");
    expect_rejected(probe, assets + " --serve --loopback 0 --expert-slots 128 --expert-profile x --expert-swaps 4",
                    "service swaps require", errpath, "serve swaps with slots/profile but without --expert-pcie");
    expect_rejected(probe, assets + " --serve --loopback 0 --expert-pcie --expert-swaps 4", "service swaps require",
                    errpath, "serve swaps without slots");
    expect_rejected(probe, assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-swaps 4",
                    "service swaps require", errpath, "serve swaps without profile");
    expect_rejected(probe, assets + " --serve --loopback 0 --expert-pcie --expert-profile x --expert-swaps 4",
                    "service swaps require", errpath, "serve swaps without slots but with profile");
    expect_rejected(probe,
                    assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-profile x --expert-loan --expert-swaps 4",
                    "service swaps require", errpath, "serve swaps with loan");
    expect_rejected(probe,
                    assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-profile x --expert-ram-mib 1 --expert-swaps 4",
                    "service swaps require", errpath, "serve swaps with RAM budget");
    expect_rejected(probe,
                    assets + " --serve --loopback 0 --expert-pcie --expert-slots 2 --expert-profile x --expert-swaps 4",
                    "service swaps require", errpath, "serve swaps above slots");
    expect_rejected(probe, assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-profile x --expert-swaps 0",
                    "expected positive swaps per round", errpath, "zero swaps");
    expect_rejected(probe, assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-profile x --expert-swap-retain-heat",
                    "--expert-swap-retain-heat requires", errpath, "retain heat without swaps");
    expect_rejected(probe, assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-profile x --expert-swap-multi",
                    "--expert-swap-multi requires", errpath, "multi without swaps");
    expect_rejected(probe, assets + " --windows --expert-slots 128 --expert-profile x --expert-swaps 4 --expert-swap-multi",
                    "--expert-swap-multi requires", errpath, "multi outside --serve");
    expect_rejected(probe,
                    assets + " --windows --expert-slots 128 --expert-profile x --expert-swaps 4 --expert-swap-retain-heat",
                    "--expert-swap-retain-heat requires", errpath, "retain heat outside --serve");
    expect_rejected(probe,
                    assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-profile x --expert-swaps 4 --calibrated-profile y",
                    "--calibrated-profile requires", errpath, "calibrated profile in --serve");
    expect_rejected(probe, assets + " --pin-checkpoint-gdn", "service options require --serve", errpath,
                    "checkpoint pin without service");
    expect_rejected(probe, assets + " --serve --loopback 0 --pin-checkpoint-gdn",
                    "--pin-checkpoint-gdn requires --reuse-checkpoint", errpath, "checkpoint pin without reuse");
    expect_rejected(probe, assets + " --measure-verify-layers", "service options require --serve", errpath,
                    "verify layer measurement without --serve");
    for (const char* extra : {"", " --serve --loopback 0 --expert-pcie",
                              " --serve --loopback 0 --time-service --measure-verify-layers"})
        expect_rejected(probe, assets + extra + " --measure-verify-dma", "--measure-verify-dma requires", errpath,
                        "DMA timing outside a measured GPU service");
    for (const char* extra : {" --serve --loopback 0", " --windows --expert-pcie"})
        for (const char* mode : {" --coalesce-expert-dma", " --pipeline-expert-dma", " --pipeline-expert-dma-query"})
            expect_rejected(probe, assets + extra + mode, "expert DMA mode requires", errpath,
                            "DMA policy outside a GPU service");
    for (const char* both : {" --coalesce-expert-dma --pipeline-expert-dma", " --pipeline-expert-dma --coalesce-expert-dma",
                             " --pipeline-expert-dma --pipeline-expert-dma-query", " --pipeline-expert-dma-query --coalesce-expert-dma"})
        expect_rejected(probe, assets + " --serve --loopback 0 --expert-pcie" + both, "choose one expert DMA mode",
                        errpath, "conflicting DMA policies");
    expect_rejected(probe, "--pack x --native-dense-gguf x --ple-gguf x --cut 20 --windows --measure-verify-layers",
                    "service options require --serve", errpath, "verify layer measurement in --windows");
    expect_rejected(probe, assets + " --serve --loopback 0 --measure-verify-layers",
                    "--measure-verify-layers requires --time-service", errpath,
                    "verify layer measurement without --time-service");
    expect_rejected(probe,
                    assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-profile x --expert-swaps 4 --measure-verify-layers",
                    "--measure-verify-layers requires --time-service", errpath,
                    "swap verify layer measurement without --time-service");
    expect_rejected(probe, assets + " --measure-first-token",
                    "--measure-first-token requires --serve --time-service", errpath,
                    "first-token timing without --serve");
    expect_rejected(probe, assets + " --measure-first-token --time-service",
                    "--measure-first-token requires --serve --time-service", errpath,
                    "first-token timing without --serve but with --time-service");
    expect_rejected(probe, assets + " --serve --loopback 0 --measure-first-token",
                    "--measure-first-token requires --serve --time-service", errpath,
                    "first-token timing without --time-service");
    expect_rejected(probe, assets + " --overlap-snapshot-check",
                    "--overlap-snapshot-check requires --serve --reuse-checkpoint --snapshot-views", errpath,
                    "overlap snapshot check without --serve");
    expect_rejected(probe, assets + " --reuse-checkpoint --snapshot-views --overlap-snapshot-check",
                    "--overlap-snapshot-check requires --serve --reuse-checkpoint --snapshot-views", errpath,
                    "overlap snapshot check with reuse and views but without --serve");
    expect_rejected(probe, assets + " --serve --loopback 0 --overlap-snapshot-check",
                    "--overlap-snapshot-check requires --serve --reuse-checkpoint --snapshot-views", errpath,
                    "overlap snapshot check without reuse and views");
    expect_rejected(probe, assets + " --serve --loopback 0 --snapshot-views --overlap-snapshot-check",
                    "--overlap-snapshot-check requires --serve --reuse-checkpoint --snapshot-views", errpath,
                    "overlap snapshot check without --reuse-checkpoint");
    expect_rejected(probe, assets + " --serve --loopback 0 --reuse-checkpoint --overlap-snapshot-check",
                    "--overlap-snapshot-check requires --serve --reuse-checkpoint --snapshot-views", errpath,
                    "overlap snapshot check without --snapshot-views");
    for (const char* extra : {"", " --serve --loopback 0 --reuse-checkpoint --pin-checkpoint-gdn --snapshot-views",
                              " --serve --loopback 0 --reuse-checkpoint --snapshot-views --overlap-snapshot-check"})
        expect_rejected(probe, assets + extra + " --async-checkpoint-gdn",
                        "--async-checkpoint-gdn requires --pin-checkpoint-gdn --overlap-snapshot-check", errpath,
                        "asynchronous GDN read without both pin and overlap");

    if (!write_profile(profile)) {
        ++failures;
        std::printf("FAIL: cannot write test profile %s\n", profile.string().c_str());
    } else {
        const std::string positive = assets + " --serve --loopback 0 --expert-pcie --expert-slots 128 --expert-profile " +
            profile.string() + " --expert-swaps 4";
        for (const char* extra : {"", " --expert-swap-retain-heat", " --expert-swap-multi",
                                  " --expert-swap-retain-heat --expert-swap-multi",
                                  " --coalesce-expert-dma", " --time-service --measure-verify-layers --measure-verify-dma",
                                  " --pipeline-expert-dma", " --pipeline-expert-dma --time-service --measure-verify-layers --measure-verify-dma",
                                  " --pipeline-expert-dma --time-service --measure-first-token",
                                  " --pipeline-expert-dma-query", " --pipeline-expert-dma-query --time-service --measure-verify-layers --measure-verify-dma",
                                  " --measure-verify-layers --time-service", " --reuse-checkpoint --pin-checkpoint-gdn"}) {
            const std::string args = positive + extra;
            const PositiveRun got = run_positive(probe, args, errpath);
            if (got.code != 1) {
                ++failures;
                std::printf("FAIL: legal swap command (%s) exit %d (want 1 after model open), not 2: %s\n",
                            extra, got.code, args.c_str());
            }
            if (got.err.find("service swaps require") != std::string::npos ||
                got.err.find("--expert-swap-retain-heat requires") != std::string::npos ||
                got.err.find("usage: segment_prefill_probe") != std::string::npos) {
                ++failures;
                std::printf("FAIL: legal swap command (%s) was rejected at argument parsing\nstderr: %s\n",
                            extra, got.err.c_str());
            }
            if (got.err.find("segment: reading the model geometry") == std::string::npos &&
                got.err.find("cannot open") == std::string::npos) {
                ++failures;
                std::printf("FAIL: legal swap command (%s) lacks model/asset error\nstderr: %s\n",
                            extra, got.err.c_str());
            }
            if (got.out.find("PORT ") == std::string::npos) {
                ++failures;
                std::printf("FAIL: legal swap command (%s) did not reach the loopback listener\nstdout: %s\n",
                            extra, got.out.c_str());
            }
        }
    }
    for (const char* extra : {"--measure-verify-layers --time-service",
                              "--time-service --measure-first-token",
                              "--time-service --measure-first-token --reuse-checkpoint --snapshot-views --overlap-snapshot-check",
                              "--reuse-checkpoint --pin-checkpoint-gdn --snapshot-views --overlap-snapshot-check --async-checkpoint-gdn",
                              "--reuse-checkpoint --snapshot-views --overlap-snapshot-check",
                              "--reuse-checkpoint --snapshot-views --overlap-snapshot-check --measure-snapshot"}) {
        const std::string args = assets + " --serve --loopback 0 " + extra;
        const PositiveRun got = run_positive(probe, args, errpath);
        if (got.code != 1) {
            ++failures;
            std::printf("FAIL: legal ordinary serve command (%s) exit %d (want 1 after model open), not 2: %s\n",
                        extra, got.code, args.c_str());
        }
        if (got.err.find("service options require --serve") != std::string::npos ||
            got.err.find("--overlap-snapshot-check requires") != std::string::npos ||
            got.err.find("usage: segment_prefill_probe") != std::string::npos) {
            ++failures;
            std::printf("FAIL: legal ordinary serve command (%s) was rejected at argument parsing\nstderr: %s\n",
                        extra, got.err.c_str());
        }
        if (got.out.find("PORT ") == std::string::npos) {
            ++failures;
            std::printf("FAIL: legal ordinary serve command (%s) did not reach the loopback listener\nstdout: %s\n",
                        extra, got.out.c_str());
        }
    }
    // A valid trace file used to hit an MSVC setvbuf crash during static initialization;
    // reaching the listener and exiting through the ordinary model-open error covers it.
    const std::string tracepath = "segment_swap_option_" + suffix + "_trace.jsonl";
    std::filesystem::remove(tracepath, ec);
    for (const auto* mode : {"1", "routes"}) {
        if (!set_env("STRATA_GAP_TRACE", mode) || !set_env("STRATA_GAP_TRACE_FILE", tracepath.c_str())) {
            ++failures;
            std::printf("FAIL: cannot set the gap-trace environment\n");
        } else {
            const PositiveRun traced = run_positive(probe, assets + " --serve --loopback 0", errpath);
            if (traced.code != 1 || traced.out.find("PORT ") == std::string::npos ||
                !std::filesystem::exists(tracepath)) {
                ++failures;
                std::printf("FAIL: gap-trace %s startup exit %d, listener/example trace missing\nstdout: %s\nstderr: %s\n",
                            mode, traced.code, traced.out.c_str(), traced.err.c_str());
            }
        }
        (void) set_env("STRATA_GAP_TRACE", nullptr);
        (void) set_env("STRATA_GAP_TRACE_FILE", nullptr);
        std::filesystem::remove(tracepath, ec);
    }
    std::filesystem::remove(profile, ec);
    std::filesystem::remove(errpath, ec);
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("segment_swap_option_test: all checks passed\n");
    return 0;
}
