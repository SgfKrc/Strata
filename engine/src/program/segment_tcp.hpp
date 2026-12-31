// One loopback peer, one in-flight frame. The HTTP server has its own text
// parser and lifetime rules. No external bind address or background workers.
#pragma once

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "strata/program/segment_wire.hpp"
#include <cerrno>
#include <cstdio>
#include <optional>
#include <string_view>
#include <utility>

namespace strata::program::wire {
#if defined(_WIN32)
using Handle = SOCKET;
using AddrSize = int;
struct Network {
    Network() { WSADATA w; require(!WSAStartup(MAKEWORD(2, 2), &w), "WSAStartup failed"); }
    ~Network() { WSACleanup(); }
};
#else
using Handle = int;
using AddrSize = socklen_t;
struct Network {};
#endif

class Socket {
public:
    explicit Socket(Handle h = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)) : fd(h) {
        require(fd != Handle(-1), "cannot open loopback socket");
    }
    Socket(const Socket&) = delete;
    Socket(Socket&& other) noexcept : fd(std::exchange(other.fd, Handle(-1))) {}
    ~Socket() {
        if (fd == Handle(-1)) return;
#if defined(_WIN32)
        closesocket(fd);
#else
        ::close(fd);
#endif
    }
    Handle fd;
    template<class T> void option(int level, int key, const T& value) {
        require(!setsockopt(fd, level, key, reinterpret_cast<const char*>(&value), sizeof value), "socket option failed");
    }
};

struct Disconnect : std::runtime_error {
    bool timeout;
    explicit Disconnect(const char* reason, bool expired = false) : std::runtime_error(reason), timeout(expired) {}
};

inline Socket connect_peer(uint16_t port, std::optional<Socket>& server) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    if (port) {
        Socket peer;
        require(!::connect(peer.fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr), "connect failed");
        return peer;
    }
    const bool initial = !server;
    if (initial) {
        auto& listener = server.emplace();
        AddrSize size = sizeof addr;
        require(!::bind(listener.fd, reinterpret_cast<sockaddr*>(&addr), size) && !::listen(listener.fd, 1) &&
                !getsockname(listener.fd, reinterpret_cast<sockaddr*>(&addr), &size), "listen failed");
        std::printf("PORT %u\n", unsigned(ntohs(addr.sin_port)));
        std::fflush(stdout);
    }
    auto& listener = *server;
    fd_set readers;
    FD_ZERO(&readers);
    FD_SET(listener.fd, &readers);
    timeval wait{initial ? 180L : 10L, 0};
    require(select(int(listener.fd + 1), &readers, nullptr, nullptr, &wait) == 1, "loopback accept timed out");
    return Socket(::accept(listener.fd, nullptr, nullptr));
}

class Channel {
    Network network_;
    std::optional<Socket> server_, socket_;
    uint16_t port_;
    Plan& plan_;
    Session session_;

    bool read(std::span<uint8_t> dst, bool allow_eof = false) {
        while (!dst.empty()) {
            const auto n = ::recv(socket_->fd, reinterpret_cast<char*>(dst.data()), int(dst.size()), 0);
            if (!n && allow_eof) return false;
            if (n <= 0) {
#if defined(_WIN32)
                const bool expired = n < 0 && WSAGetLastError() == WSAETIMEDOUT;
#else
                const bool expired = n < 0 && (errno == EWOULDBLOCK || errno == EAGAIN);
#endif
                throw Disconnect("timeout, EOF or truncated frame", expired);
            }
            allow_eof = false;
            received += n;
            dst = dst.subspan(n);
        }
        return true;
    }
    void write(std::span<const uint8_t> src) {
        while (!src.empty()) {
#if defined(MSG_NOSIGNAL)
            constexpr int flags = MSG_NOSIGNAL;
#else
            constexpr int flags = 0;
#endif
            const auto n = ::send(socket_->fd, reinterpret_cast<const char*>(src.data()), int(src.size()), flags);
            if (n <= 0) throw Disconnect("loopback write failed");
            sent += n;
            src = src.subspan(n);
        }
    }
public:
    uint64_t sent = 0, received = 0;
    unsigned reconnects = 0;
    unsigned fragments = 0;
    uint64_t payload = 0;
    uint64_t epoch = 1;
    Channel(uint16_t port, Plan& p, Session session) : port_(port), plan_(p), session_(session) {
        connect();
    }
    void next_epoch() {
        require(plan_.service && epoch < UINT64_MAX, "invalid service epoch");
        ++epoch;
        sent = received = payload = 0;
        reconnects = fragments = 0;
        plan_.service_prompt(0);
    }
    void connect() {
        if (socket_) {
            require(plan_.recovery && reconnects < 8, "session disconnected or retry limit reached");
            ++reconnects;
            socket_.reset();
        }
        socket_.emplace(connect_peer(port_, server_));
        if (!plan_.recovery) server_.reset();
        timeout();
        socket_->option(IPPROTO_TCP, TCP_NODELAY, 1);
    }
    void timeout(unsigned ms = 120000) {
#if defined(_WIN32)
        const DWORD timeout = ms;
#else
        const timeval timeout{long(ms / 1000), long(ms % 1000) * 1000};
#endif
        socket_->option(SOL_SOCKET, SO_RCVTIMEO, timeout);
        socket_->option(SOL_SOCKET, SO_SNDTIMEO, timeout);
    }
    bool receive(Frame& frame, const Label* expected = nullptr, bool allow_eof = false, bool opening = false) {
        Header b;
        if (opening && !reconnects) {
            timeout(0);
            read(std::span(b).first(1));
            timeout();
            read(std::span(b).subspan(1));
        } else if (!read(b, allow_eof)) return false;
        const auto h = decode(plan_, b, session_, epoch);
        if (expected && plan_.super && expected->op == Op::Hidden)
            require(h.op == expected->op && h.seq == expected->seq, "wrong fragment operation or sequence");
        else if (expected) require(h == *expected, "mismatched response");
        else if (opening) require(h.op == Op::Hello || h.op == Op::Status || h.op == Op::Quit, "expected service start");
        else if (h.op != Op::Close) (void) response(h);
        frame.label = h;
        frame.data.resize((size_t) get<uint64_t>(b, 64));
        read(frame.data);
        const auto crc = get<uint32_t>(b, 72);
        if (opening && h.op != Op::Quit) admit(plan_, frame, crc);
        else validate(plan_, frame, crc);
        return true;
    }
    void send(const Label& label, std::span<const uint8_t> data) {
        write(encode(plan_, label, data));
        write(data);
    }
    void send(const Frame& f) { send(f.label, f.data); }
    void send_block(const Frame& reply, std::string_view fault) {
        Fragments parts{reply.label};
        auto emit = [&](const Label& part) {
            const auto offset = (part.pos - reply.label.pos) * plan_.residual;
            const auto bytes = std::span(reply.data).subspan(offset, part.rows * plan_.residual);
            send(part, bytes);
            ++fragments;
            payload += bytes.size();
        };
        while (!parts.complete()) {
            const auto label = parts.next(plan_);
            emit(label);
            parts.accept(plan_, label);
            if (!fault.empty()) {
                if (fault == "duplicate") emit(label);
                if (fault == "missing") {
                    parts.accept(plan_, parts.next(plan_));
                    emit(parts.next(plan_));
                }
                return;
            }
        }
    }
    void receive_part(Fragments& parts, Frame& part, std::span<float> rows = {}, bool repeat = false) {
        const auto offset = size_t(parts.received) * plan_.residual / sizeof(float);
        receive(part, &parts.block);
        ++fragments;
        payload += part.data.size();
        parts.accept(plan_, part.label);
        if (rows.empty()) return;
        require(rows.size_bytes() == size_t(parts.block.rows) * plan_.residual, "invalid block buffer");
        if (repeat) require(!std::memcmp(rows.data() + offset, part.data.data(), part.data.size()), "changed retry");
        else std::memcpy(rows.data() + offset, part.data.data(), part.data.size());
    }
    // Exercise a split header and a write spanning two messages. The second
    // HELLO is the very same request, so no second operation is in flight.
    void send_hello_twice(const Frame& f) {
        require(f.label.op == Op::Hello, "expected handshake");
        const auto h = encode(plan_, f);
        write(std::span(h).first(7));
        Bytes rest(h.begin() + 7, h.end());
        rest.insert(rest.end(), f.data.begin(), f.data.end());
        rest.insert(rest.end(), h.begin(), h.end());
        rest.insert(rest.end(), f.data.begin(), f.data.end());
        write(rest);
    }
};
}  // namespace strata::program::wire
