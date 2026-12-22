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
#include <cstdio>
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

inline Socket connect_peer(uint16_t port) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    if (port) {
        Socket peer;
        require(!::connect(peer.fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr), "connect failed");
        return peer;
    }
    Socket listener;
    AddrSize size = sizeof addr;
    require(!::bind(listener.fd, reinterpret_cast<sockaddr*>(&addr), size) && !::listen(listener.fd, 1) &&
            !getsockname(listener.fd, reinterpret_cast<sockaddr*>(&addr), &size), "listen failed");
    std::printf("PORT %u\n", unsigned(ntohs(addr.sin_port)));
    std::fflush(stdout);
    fd_set readers;
    FD_ZERO(&readers);
    FD_SET(listener.fd, &readers);
    timeval wait{180, 0};
    require(select(int(listener.fd + 1), &readers, nullptr, nullptr, &wait) == 1, "loopback accept timed out");
    return Socket(::accept(listener.fd, nullptr, nullptr));
}

class Channel {
    Network network_;
    Socket socket_;
    const Plan& plan_;
    Session session_;

    bool read(std::span<uint8_t> dst, bool allow_eof = false) {
        while (!dst.empty()) {
            const auto n = ::recv(socket_.fd, reinterpret_cast<char*>(dst.data()), int(dst.size()), 0);
            if (!n && allow_eof) return false;
            require(n > 0, "timeout, EOF or truncated frame");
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
            const auto n = ::send(socket_.fd, reinterpret_cast<const char*>(src.data()), int(src.size()), flags);
            require(n > 0, "loopback write failed");
            sent += n;
            src = src.subspan(n);
        }
    }
public:
    uint64_t sent = 0, received = 0;
    Channel(uint16_t port, const Plan& p, Session session) : socket_(connect_peer(port)), plan_(p), session_(session) {
#if defined(_WIN32)
        const DWORD timeout = 120000;
#else
        const timeval timeout{120, 0};
#endif
        socket_.option(SOL_SOCKET, SO_RCVTIMEO, timeout);
        socket_.option(SOL_SOCKET, SO_SNDTIMEO, timeout);
        socket_.option(IPPROTO_TCP, TCP_NODELAY, 1);
    }
    bool receive(Frame& frame, const Label* expected = nullptr, bool allow_eof = false) {
        Header b;
        if (!read(b, allow_eof)) return false;
        const auto h = decode(plan_, b, session_, 1);
        if (expected) require(h == *expected, "mismatched response");
        else (void) response(h); // refuse a response on the worker before allocating
        frame.label = h;
        frame.data.resize((size_t) get<uint64_t>(b, 64));
        read(frame.data);
        validate(plan_, frame, get<uint32_t>(b, 72));
        return true;
    }
    void send(const Frame& f) {
        write(encode(plan_, f));
        write(f.data);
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
