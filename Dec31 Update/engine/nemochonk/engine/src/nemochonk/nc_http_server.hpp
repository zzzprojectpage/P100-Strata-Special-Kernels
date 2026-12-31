// engine/src/nemochonk/nc_http_server.hpp - Lightweight cross-platform OpenAI-compatible HTTP+SSE server for strata-nemochonk.
// Connects directly to Strata Web UI (app/host openai-chat provider), strata bench, and any OpenAI client with zero third-party deps.
#pragma once

#include "nc_engine.hpp"
#include "nc_w4_45_suffix_replay.hpp"
#include "nc_http_cache.hpp"
#include "nc_tekken.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  pragma comment(lib, "ws2_32.lib")
using nc_sock_t = SOCKET;
static constexpr nc_sock_t NC_INVALID_SOCK = INVALID_SOCKET;
static inline void nc_close_sock(nc_sock_t s) { if (s != INVALID_SOCKET) closesocket(s); }
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <signal.h>
#  include <poll.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <sys/wait.h>
#  include <unistd.h>
#  include <sys/stat.h>
using nc_sock_t = int;
static constexpr nc_sock_t NC_INVALID_SOCK = -1;
static inline void nc_close_sock(nc_sock_t s) { if (s >= 0) ::close(s); }
#endif

namespace strata::nemochonk {

struct NcHttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string served_model_name;
    std::string default_reasoning_effort = "high";
    float default_temp = 1.0f;
    float default_top_p = 1.0f;
    float default_min_p = 0.005f;
    int default_top_k = 0;
    uint64_t default_seed = 42;
    int default_max_tokens = 2048;
    std::string vision_exe;     // strata-vision-pixtral path (empty = no vision)
    std::string vision_mmproj;  // mmproj GGUF handed to the vision helper
    std::string vision_model;   // text GGUF for the helper's vocab (empty = projector-only)
    int vision_threads = 14;
};

using NcSampleFn = std::function<int(const std::vector<float>&, float, float, float, int, std::mt19937_64&)>;

namespace http_detail {

// Minimal RFC 8259 JSON value for OpenAI chat/completions requests
struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
    std::string as_str(const std::string& def = "") const { return type == Str ? s : def; }
    double as_num(double def = 0.0) const { return type == Num ? n : def; }
    int as_int(int def = 0) const { return type == Num ? (int)std::llround(n) : def; }
    bool as_bool(bool def = false) const { return type == Bool ? b : def; }

    static void append_escaped(std::ostringstream& os, const std::string& s) {
        os << '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"':  os << "\\\""; break;
                case '\\': os << "\\\\"; break;
                case '\b': os << "\\b"; break;
                case '\f': os << "\\f"; break;
                case '\n': os << "\\n"; break;
                case '\r': os << "\\r"; break;
                case '\t': os << "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        os << buf;
                    } else {
                        os << (char)c;
                    }
            }
        }
        os << '"';
    }

    void dump_to(std::ostringstream& os) const {
        switch (type) {
            case Null: os << "null"; break;
            case Bool: os << (b ? "true" : "false"); break;
            case Num: {
                double iv = 0.0;
                if (std::isfinite(n) && std::modf(n, &iv) == 0.0 && std::fabs(n) < 9e15) {
                    os << (long long)iv;
                } else {
                    os << n;
                }
                break;
            }
            case Str: append_escaped(os, s); break;
            case Arr:
                os << '[';
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i > 0) os << ',';
                    arr[i].dump_to(os);
                }
                os << ']';
                break;
            case Obj:
                os << '{';
                bool first = true;
                for (const auto& kv : obj) {
                    if (!first) os << ',';
                    first = false;
                    append_escaped(os, kv.first);
                    os << ':';
                    kv.second.dump_to(os);
                }
                os << '}';
                break;
        }
    }

    std::string dump() const {
        std::ostringstream os;
        dump_to(os);
        return os.str();
    }
};

struct JParser {
    const std::string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size()) {
            unsigned char c = (unsigned char)src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
            else break;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back((char)(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > src.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src[pos++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos >= src.size() || src[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= src.size()) return false;
                char e = src[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= src.size() &&
                            src[pos] == '\\' && src[pos + 1] == 'u') {
                            pos += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JVal& out, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (pos >= src.size()) return false;
        char c = src[pos];
        if (c == '"') {
            out.type = JVal::Str;
            return parse_string(out.s);
        }
        if (c == '{') {
            out.type = JVal::Obj;
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
            while (pos < src.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= src.size() || src[pos] != ':') return false;
                ++pos;
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.obj[std::move(k)] = std::move(v);
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JVal::Arr;
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
            while (pos < src.size()) {
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (src.compare(pos, 4, "true") == 0) { out.type = JVal::Bool; out.b = true; pos += 4; return true; }
        if (src.compare(pos, 5, "false") == 0) { out.type = JVal::Bool; out.b = false; pos += 5; return true; }
        if (src.compare(pos, 4, "null") == 0) { out.type = JVal::Null; pos += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = src.c_str() + pos;
            char* endp = nullptr;
            double v = std::strtod(start, &endp);
            if (endp == start) return false;
            out.type = JVal::Num;
            out.n = v;
            pos = (size_t)(endp - src.c_str());
            return true;
        }
        return false;
    }
};

static inline std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

// Split any incomplete trailing UTF-8 multibyte sequence into `pending` so every SSE chunk is 100% valid UTF-8.
static inline std::string flush_complete_utf8(std::string& pending) {
    if (pending.empty()) return {};
    size_t n = pending.size();
    size_t cut = n;
    size_t start = (n >= 3) ? (n - 3) : 0;
    for (size_t i = n; i > start; --i) {
        unsigned char b = (unsigned char)pending[i - 1];
        if ((b & 0x80) == 0) break;
        if ((b & 0xC0) == 0xC0) {
            size_t need = 1;
            if ((b & 0xE0) == 0xC0) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if ((b & 0xF8) == 0xF0) need = 4;
            size_t have = n - (i - 1);
            if (have < need) cut = i - 1;
            break;
        }
    }
    std::string ready = pending.substr(0, cut);
    pending.erase(0, cut);
    return ready;
}

static inline bool send_all(nc_sock_t fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
#ifdef _WIN32
        int n = ::send(fd, data + off, (int)std::min<size_t>(len - off, 1u << 20), 0);
#elif defined(MSG_NOSIGNAL)
        ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
#else
        ssize_t n = ::send(fd, data + off, len - off, 0);
#endif
        if (n <= 0) return false;
        off += (size_t)n;
    }
    return true;
}

static inline bool send_str(nc_sock_t fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

static inline bool is_client_disconnected(nc_sock_t fd) {
#ifdef _WIN32
    (void)fd;
    return false;
#else
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLERR | POLLHUP;
#ifdef POLLRDHUP
    pfd.events |= POLLRDHUP;
#endif
    int r = ::poll(&pfd, 1, 0);
    if (r <= 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP)) return true;
#ifdef POLLRDHUP
    if (pfd.revents & POLLRDHUP) return true;
#endif
    if (pfd.revents & POLLIN) {
        char b = 0;
        ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
    }
    return false;
#endif
}

// Globally unique 9-char base62 [A-Za-z0-9]{9} tool_call_id (Mistral/Tekken format, collision-safe across restarts).
static inline std::string make_tool_call_id() {
    static const char kB62[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    static uint64_t g_salt = []() -> uint64_t {
        std::random_device rd;
        uint64_t now = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
        uint64_t wall = (uint64_t)std::chrono::system_clock::now().time_since_epoch().count();
#ifdef _WIN32
        uint64_t pid = 0;
#else
        uint64_t pid = (uint64_t)::getpid();
#endif
        return (((uint64_t)rd() << 32) ^ (uint64_t)rd() ^ now ^ (wall * 0x9e3779b97f4a7c15ULL) ^ (pid << 17));
    }();
    static uint64_t g_seq = 0;
    // 62^9 = 13,537,086,546,263,552 (~53.6 bits). Reserve low 20 bits (~1M calls/boot) for exact monotonicity.
    constexpr uint64_t kMod9 = 13537086546263552ULL;
    uint64_t v = ((g_salt << 20) ^ (g_salt >> 11) ^ (++g_seq)) % kMod9;
    std::string out(9, '0');
    for (int i = 8; i >= 0; --i) {
        out[(size_t)i] = kB62[v % 62ULL];
        v /= 62ULL;
    }
    return out;
}

static inline bool is_loopback_host(const std::string& host) {
    if (host == "localhost" || host == "::1") return true;
    if (host.empty() || host == "0.0.0.0") return false;
    in_addr ia{};
    if (::inet_pton(AF_INET, host.c_str(), &ia) == 1) {
        return (ntohl(ia.s_addr) >> 24) == 127u;
    }
    return false;
}

static inline bool is_loopback_origin(const std::string& origin) {
    if (origin.empty() || origin.size() > 256) return false;
    for (unsigned char c : origin) {
        if (c < 0x20 || c == 0x7F) return false; // reject CR/LF/control chars
    }
    static const char* const kPrefixes[] = {
        "http://localhost", "https://localhost",
        "http://127.0.0.1", "https://127.0.0.1",
        "http://[::1]",     "https://[::1]",
    };
    for (const char* pref : kPrefixes) {
        const size_t n = std::strlen(pref);
        if (origin.size() >= n && origin.compare(0, n, pref) == 0) {
            if (origin.size() == n) return true;
            const char next = origin[n];
            if (next == ':') {
                // Verify port digits only
                size_t i = n + 1;
                if (i >= origin.size()) return false;
                while (i < origin.size() && origin[i] >= '0' && origin[i] <= '9') ++i;
                return i == origin.size();
            }
        }
    }
    return false;
}

static inline std::string build_cors_headers(bool bind_loopback, const std::string& req_origin) {
    if (bind_loopback) {
        return "Access-Control-Allow-Origin: *\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
    }
    if (is_loopback_origin(req_origin)) {
        return "Access-Control-Allow-Origin: " + req_origin + "\r\n"
               "Vary: Origin\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
    }
    // Non-loopback bind: never emit wildcard Access-Control-Allow-Origin: *
    return "Vary: Origin\r\n";
}

static inline void send_json_response(nc_sock_t fd, int status_code, const char* status_text,
                                      const std::string& body, const std::string& cors_hdrs = "") {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << cors_hdrs
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

static inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

static inline bool decode_chunked_body(const std::string& raw, std::string& out) {
    out.clear();
    size_t p = 0;
    while (p < raw.size()) {
        size_t crlf = raw.find("\r\n", p);
        if (crlf == std::string::npos) return false;
        std::string hex = raw.substr(p, crlf - p);
        size_t semi = hex.find(';');
        if (semi != std::string::npos) hex.resize(semi);
        size_t sz = (size_t)std::strtoull(hex.c_str(), nullptr, 16);
        p = crlf + 2;
        if (sz == 0) return true;
        if (sz > raw.size() - p || raw.size() - p - sz < 2) return false;
        out.append(raw, p, sz);
        p += sz + 2;
    }
    return false;
}

static inline bool read_http_request(nc_sock_t fd, HttpRequest& req) {
    std::string buf;
    const size_t max_body = http_cache::max_body_bytes();
    buf.reserve(8192);
    std::vector<char> tmp(65536);
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
#ifdef _WIN32
        int n = ::recv(fd, tmp.data(), (int)tmp.size(), 0);
#else
        ssize_t n = ::recv(fd, tmp.data(), tmp.size(), 0);
#endif
        if (n <= 0) return false;
        buf.append(tmp.data(), (size_t)n);
        if (buf.size() > max_body) {
            (void)send_str(fd, http_cache::build_http_413_json(max_body));
            return false;
        }
        hdr_end = buf.find("\r\n\r\n");
    }

    std::string hdrs = buf.substr(0, hdr_end);
    size_t line_end = hdrs.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        iss >> req.method >> req.path;
        size_t q = req.path.find('?');
        if (q != std::string::npos) req.path.resize(q);
    }
    size_t pos = (line_end == std::string::npos) ? hdrs.size() : (line_end + 2);
    while (pos < hdrs.size()) {
        size_t nl = hdrs.find("\r\n", pos);
        std::string line = (nl == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? hdrs.size() : (nl + 2);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = to_lower_ascii(line.substr(0, colon));
            std::string v = line.substr(colon + 1);
            size_t b = v.find_first_not_of(" \t");
            v = (b == std::string::npos) ? "" : v.substr(b);
            req.headers[k] = v;
        }
    }

    std::string rest = buf.substr(hdr_end + 4);
    if (auto exp_it = req.headers.find("expect");
        exp_it != req.headers.end() && to_lower_ascii(exp_it->second).find("100-continue") != std::string::npos) {
        if (!send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
    }
    bool is_chunked = false;
    auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        is_chunked = true;
    }

    if (is_chunked) {
        size_t prev_sz = 0;
        while (!http_cache::chunked_body_complete(rest, prev_sz)) {
#ifdef _WIN32
            int n = ::recv(fd, tmp.data(), (int)tmp.size(), 0);
#else
            ssize_t n = ::recv(fd, tmp.data(), tmp.size(), 0);
#endif
            if (n <= 0) break;
            prev_sz = rest.size();
            rest.append(tmp.data(), (size_t)n);
            if (rest.size() > max_body) {
                (void)send_str(fd, http_cache::build_http_413_json(max_body));
                return false;
            }
        }
        return decode_chunked_body(rest, req.body);
    }

    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        const char* cs = cl_it->second.c_str();
        while (*cs == ' ' || *cs == '\t') ++cs;
        if (*cs == '-') return false;
        content_len = (size_t)std::strtoull(cs, nullptr, 10);
        if (content_len > max_body) {
            (void)send_str(fd, http_cache::build_http_413_json(max_body));
            return false;
        }
    }
    while (rest.size() < content_len) {
#ifdef _WIN32
        int n = ::recv(fd, tmp.data(), (int)tmp.size(), 0);
#else
        ssize_t n = ::recv(fd, tmp.data(), tmp.size(), 0);
#endif
        if (n <= 0) return false;
        rest.append(tmp.data(), (size_t)n);
        if (rest.size() > max_body) {
            (void)send_str(fd, http_cache::build_http_413_json(max_body));
            return false;
        }
    }
    if (rest.size() > content_len && content_len > 0) rest.resize(content_len);
    req.body = std::move(rest);
    return true;
}

static inline std::string extract_message_text(const JVal& content_val) {
    if (content_val.type == JVal::Str) return content_val.s;
    if (content_val.type == JVal::Arr) {
        std::string out;
        for (const auto& part : content_val.arr) {
            if (part.type != JVal::Obj) continue;
            const auto* t = part.get("type");
            if (!t || t->as_str() == "text" || t->as_str() == "input_text") {
                const auto* txt = part.get("text");
                if (txt && txt->type == JVal::Str) {
                    if (!out.empty()) out.push_back('\n');
                    out += txt->s;
                }
            }
        }
        return out;
    }
    return {};
}

// ---- Vision: resident strata-vision-pixtral helper (Pixtral mmproj over libmtmd) ----
// The helper speaks "ENC <img> <out>" / "OK <n> <nx> <ny>" lines and writes an
// NCV1 file: int32 {'NCV1', n_tokens, nx, ny, n_embd} then float32 projected rows.

struct ReqImage {
    int nx = 0, ny = 0;
    std::vector<uint16_t> bf16_rows;  // (nx*ny) rows of 3072
};

inline uint16_t f32_to_bf16_bits(float x) {
    if (x != x) return 0x7fc0;
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 64u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

#ifndef _WIN32
inline bool gpu_vision_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_GPU_VISION");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

inline int gpu_vision_prec_mode() {
    static const int pm = [] {
        const char* v = std::getenv("STRATA_NC_GPU_VISION_PREC");
        if (!v || !*v) return 2;  // default: fp32 (IEEE-754 exact!)
        std::string s(v);
        if (s == "hybrid" || s == "fp16") return 1;
        if (s == "fp32acc") return 0;
        return 2;
    }();
    return pm;
}

inline bool img_cache_disabled() {
    const char* v = std::getenv("STRATA_NC_IMG_CACHE_DISABLE");
    return v && (std::atoi(v) != 0);
}

inline std::string gpu_vision_mmproj_path(const std::string& fallback) {
    if (const char* v = std::getenv("STRATA_NC_GPU_VISION_MMPROJ"); v && *v) return std::string(v);
    // If caller passed a quantized mmproj (e.g. mmproj-Q8_0.gguf), check for sibling mmproj-BF16.gguf.
    const size_t slash = fallback.find_last_of("/\\");
    if (slash != std::string::npos) {
        const std::string bf16 = fallback.substr(0, slash + 1) + "mmproj-BF16.gguf";
        struct stat st{};
        if (::stat(bf16.c_str(), &st) == 0 && st.st_size > 0) return bf16;
    }
    return fallback;
}

inline uint32_t gpu_vision_cache_tag(const std::string& mmproj_path, int prec_mode) {
    uint64_t h = 14695981039346656037ULL;
    struct stat st{};
    std::string key = mmproj_path;
    if (::stat(mmproj_path.c_str(), &st) == 0) {
        key += ":" + std::to_string((long long)st.st_size) + ":" + std::to_string((long long)st.st_mtime);
    }
    key += (prec_mode == 2) ? ":fp32" : ((prec_mode == 1) ? ":hybrid" : ":fp32acc");
    for (unsigned char ch : key) { h ^= ch; h *= 1099511628211ULL; }
    uint32_t tag = (uint32_t)(h ^ (h >> 32));
    return tag ? tag : 1u;
}

struct VisionHelper {
    pid_t pid = -1;
    int to_fd = -1, from_fd = -1;
    std::string saved_exe, saved_mmproj, saved_model;
    int saved_threads = 0;
    bool pixels_only = false;
    bool alive() const { return pid > 0; }
    bool configured() const { return !saved_exe.empty(); }

    bool read_line(std::string& out, int timeout_s, const std::function<bool()>* on_wait = nullptr) {
        out.clear();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
        auto last_data = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() < deadline) {
            pollfd pfd{from_fd, POLLIN, 0};
            int r = ::poll(&pfd, 1, 250);
            if (r < 0) return false;
            if (r == 0) {
                if (on_wait && std::chrono::steady_clock::now() - last_data >= std::chrono::seconds(2)) {
                    last_data = std::chrono::steady_clock::now();
                    if (!(*on_wait)()) return false;
                }
                continue;
            }
            last_data = std::chrono::steady_clock::now();
            char buf[512];
            ssize_t n = ::read(from_fd, buf, sizeof(buf));
            if (n <= 0) return false;
            out.append(buf, (size_t)n);
            size_t nl = out.find('\n');
            if (nl != std::string::npos) {
                out.resize(nl);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return true;
            }
        }
        return false;
    }

    bool ready = false;
    bool start_async(const std::string& exe, const std::string& mmproj, const std::string& model, int threads,
                     int req_pixels_only = -1) {
        saved_exe = exe;
        saved_mmproj = mmproj;
        saved_model = model;
        saved_threads = threads;
        pixels_only = (req_pixels_only < 0) ? gpu_vision_enabled() : (req_pixels_only != 0);
        ready = false;
        int p2c[2], c2p[2];
        if (::pipe(p2c) != 0 || ::pipe(c2p) != 0) return false;
        pid = ::fork();
        if (pid == 0) {
            ::dup2(p2c[0], 0);
            ::dup2(c2p[1], 1);
            ::close(p2c[0]); ::close(p2c[1]); ::close(c2p[0]); ::close(c2p[1]);
            std::string th = std::to_string(threads);
            const std::string use_mm = pixels_only ? gpu_vision_mmproj_path(mmproj) : mmproj;
            if (pixels_only) {
                if (!model.empty()) {
                    ::execl(exe.c_str(), exe.c_str(), "--mmproj", use_mm.c_str(), "--model", model.c_str(), "--threads", th.c_str(), "--pixels-only", (char*)nullptr);
                } else {
                    ::execl(exe.c_str(), exe.c_str(), "--mmproj", use_mm.c_str(), "--threads", th.c_str(), "--pixels-only", (char*)nullptr);
                }
            } else if (!model.empty()) {
                ::execl(exe.c_str(), exe.c_str(), "--mmproj", use_mm.c_str(), "--model", model.c_str(), "--threads", th.c_str(), (char*)nullptr);
            } else {
                ::execl(exe.c_str(), exe.c_str(), "--mmproj", use_mm.c_str(), "--threads", th.c_str(), (char*)nullptr);
            }
            ::_exit(127);
        }
        if (pid < 0) return false;
        ::close(p2c[0]);
        ::close(c2p[1]);
        to_fd = p2c[1];
        from_fd = c2p[0];
        return true;
    }
    bool ensure_ready(const std::function<bool()>* on_wait = nullptr) {
        if (ready && alive()) return true;
        if (!alive()) {
            if (!configured()) return false;
            std::fprintf(stderr, "[nc-http] vision helper not running; restarting asynchronously...\n");
            std::fflush(stderr);
            if (!start_async(saved_exe, saved_mmproj, saved_model, saved_threads, pixels_only ? 1 : 0)) return false;
        }
        std::string line;
        if (!read_line(line, 300, on_wait) || line.rfind("READY", 0) != 0) { stop(); return false; }
        ready = true;
        std::fprintf(stderr, "[nc-http] vision helper ready (%s)\n", line.c_str());
        return true;
    }
    bool start(const std::string& exe, const std::string& mmproj, const std::string& model, int threads) {
        return start_async(exe, mmproj, model, threads) && ensure_ready();
    }

    bool pixels(const std::string& img, const std::string& out, int& n_px, int& n_py, int& n_tok, std::string& err,
                const std::function<bool()>* on_wait = nullptr) {
        if (!ensure_ready(on_wait)) { err = "vision helper is not running"; return false; }
        std::string line = "PIX " + img + " " + out + "\n";
        if (::write(to_fd, line.data(), line.size()) != (ssize_t)line.size()) {
            err = "vision helper write failed"; stop(); return false;
        }
        std::string resp;
        if (!read_line(resp, 120, on_wait)) { err = "vision helper timed out (PIX)"; stop(); return false; }
        int a = 0, b = 0, c = 0;
        if (std::sscanf(resp.c_str(), "OKP %d %d %d", &a, &b, &c) == 3) { n_px = a; n_py = b; n_tok = c; return true; }
        err = resp.empty() ? std::string("vision pixel preprocess failed") : resp.substr(0, 200);
        return false;
    }

    bool encode(const std::string& img, const std::string& out, int& n, int& nx, int& ny, std::string& err,
                const std::function<bool()>* on_wait = nullptr) {
        if (pixels_only) {
            std::fprintf(stderr, "[nc-http] GPU ViT fallback: restarting vision helper with full CPU mmproj...\n");
            std::fflush(stderr);
            stop();
            if (!start_async(saved_exe, saved_mmproj, saved_model, saved_threads, 0)) {
                err = "vision CPU fallback failed to start";
                return false;
            }
        }
        if (!ensure_ready(on_wait)) { err = "vision helper is not running"; return false; }
        std::string line = "ENC " + img + " " + out + "\n";
        if (::write(to_fd, line.data(), line.size()) != (ssize_t)line.size()) {
            err = "vision helper write failed"; stop(); return false;
        }
        std::string resp;
        if (!read_line(resp, 600, on_wait)) { err = "vision helper timed out"; stop(); return false; }
        int a = 0, b = 0, c = 0;
        if (std::sscanf(resp.c_str(), "OK %d %d %d", &a, &b, &c) == 3) { n = a; nx = b; ny = c; return true; }
        err = resp.empty() ? std::string("vision encode failed") : resp.substr(0, 200);
        return false;
    }

    void stop() {
        ready = false;
        if (to_fd >= 0) { (void)::write(to_fd, "QUIT\n", 5); ::close(to_fd); to_fd = -1; }
        if (from_fd >= 0) { ::close(from_fd); from_fd = -1; }
        if (pid > 0) {
            int st = 0;
            bool reaped = false;
            for (int i = 0; i < 15; ++i) {
                pid_t r = ::waitpid(pid, &st, WNOHANG);
                if (r == pid || r < 0) { reaped = true; break; }
                ::usleep(100000);
            }
            if (!reaped) {
                ::kill(pid, SIGTERM);
                for (int i = 0; i < 15; ++i) {
                    pid_t r = ::waitpid(pid, &st, WNOHANG);
                    if (r == pid || r < 0) { reaped = true; break; }
                    ::usleep(100000);
                }
            }
            if (!reaped) {
                ::kill(pid, SIGKILL);
                ::waitpid(pid, &st, 0);
            }
            pid = -1;
        }
    }
    ~VisionHelper() { stop(); }
};

inline bool fetch_url_to_file(const std::string& url, const std::string& path) {
    pid_t pid = ::fork();
    if (pid == 0) {
        ::execlp("curl", "curl", "-fsSL", "--max-time", "60", "-o", path.c_str(), url.c_str(), (char*)nullptr);
        ::_exit(127);
    }
    if (pid < 0) return false;
    int st = 0;
    if (::waitpid(pid, &st, 0) < 0) return false;
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}
#else
struct VisionHelper {
    bool alive() const { return false; }
    bool configured() const { return false; }
    bool start_async(const std::string&, const std::string&, const std::string&, int) { return false; }
    bool ensure_ready(const std::function<bool()>* = nullptr) { return false; }
    bool start(const std::string&, const std::string&, const std::string&, int) { return false; }
    bool encode(const std::string&, const std::string&, int&, int&, int&, std::string& err,
                const std::function<bool()>* = nullptr) {
        err = "vision helper is not supported on this platform"; return false;
    }
    void stop() {}
};
inline bool fetch_url_to_file(const std::string&, const std::string&) { return false; }
#endif

inline std::string vis_tmp_path(const char* tag, const std::string& ext) {
    static std::atomic<int> counter{0};
    const int id = counter.fetch_add(1);
#ifndef _WIN32
    const long pid = (long)::getpid();
#else
    const long pid = 0;
#endif
    return std::string("/tmp/strata-nc-") + tag + "-" + std::to_string(pid) + "-" + std::to_string(id) + ext;
}

inline bool write_file_bytes(const std::string& path, const std::string& bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    std::fclose(f);
    return ok;
}

// Acquire one image part (data URL, http(s) URL, local path, or pre-decoded
// Anthropic base64 bytes in raw_bytes) and encode it into projected BF16 rows.
inline bool load_image_part(VisionHelper* vh, NcEngine* eng, const std::string& url, const std::string& raw_bytes,
                            ReqImage& out, std::string& err, const std::function<bool()>* on_wait = nullptr) {
    if (!vh || (!vh->alive() && !vh->configured())) { err = "vision is not configured on this server"; return false; }
    const bool use_gpu_vis = gpu_vision_enabled() && (eng != nullptr);
    const int vis_prec = gpu_vision_prec_mode();
    const std::string gpu_mm = use_gpu_vis ? gpu_vision_mmproj_path(vh->saved_mmproj) : std::string();
    const uint32_t vis_tag = use_gpu_vis ? gpu_vision_cache_tag(gpu_mm, vis_prec) : 0u;
    const uint64_t mm_fp = http_cache::compute_mmproj_fingerprint(use_gpu_vis ? gpu_mm : vh->saved_mmproj)
                         ^ (uint64_t)vis_tag;
    static http_cache::ImgRamLru<ReqImage> g_img_lru;
    http_cache::ImgCacheKey cache_key{};
    std::string img_cache_dir;
    std::string disk_cache_path;
    const bool cacheable = !img_cache_disabled() && ((!raw_bytes.empty()) || (url.rfind("data:", 0) == 0));
    if (cacheable) {
        const std::string& src_k = !raw_bytes.empty() ? raw_bytes : url;
        uint64_t h1 = 14695981039346656037ULL ^ (uint64_t)vis_tag;
        uint64_t h2 = 0x9e3779b97f4a7c15ULL;
        for (unsigned char ch : src_k) {
            h1 ^= ch; h1 *= 1099511628211ULL;
            h2 ^= (uint64_t)ch + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2);
        }
        cache_key = {h1, h2, src_k.size(), mm_fp};
        if (g_img_lru.get(cache_key, out)) {
            return true;
        }
        const char* env_dir = std::getenv("STRATA_NC_IMG_CACHE_DIR");
        const char* home = std::getenv("HOME");
        std::string cdir;
        if (env_dir && *env_dir) {
            cdir = std::string(env_dir);
        } else if (home && *home) {
            cdir = std::string(home) + "/.cache/strata-nemochonk/img-cache";
        } else {
            cdir = ".cache/strata-nemochonk/img-cache";
        }
        img_cache_dir = cdir;
        char name_buf[160];
        if (use_gpu_vis) {
            std::snprintf(name_buf, sizeof(name_buf), "%016llx-%016llx-%zu-%08x.ncb2",
                          (unsigned long long)h1, (unsigned long long)h2, src_k.size(), vis_tag);
        } else {
            std::snprintf(name_buf, sizeof(name_buf), "%016llx-%016llx-%zu.ncb",
                          (unsigned long long)h1, (unsigned long long)h2, src_k.size());
        }
        disk_cache_path = cdir + "/" + name_buf;
        if (FILE* df = std::fopen(disk_cache_path.c_str(), "rb")) {
            uint32_t dh[5] = {};
            char dmagic[4] = {};
            const size_t nh = use_gpu_vis ? 5u : 4u;
            bool dgood = std::fread(dh, sizeof(uint32_t), nh, df) == nh;
            std::memcpy(dmagic, &dh[0], 4);
            const char* exp_magic = use_gpu_vis ? "NCB2" : "NCB1";
            dgood = dgood && std::memcmp(dmagic, exp_magic, 4) == 0 && dh[1] > 0 && dh[2] > 0 && dh[3] == 3072u
                  && (!use_gpu_vis || dh[4] == vis_tag);
            const size_t n_elems = (size_t)dh[1] * (size_t)dh[2] * 3072u;
            if (dgood && n_elems > 0 && n_elems <= (size_t)4096 * 3072u) {
                ReqImage loaded;
                loaded.nx = (int)dh[1];
                loaded.ny = (int)dh[2];
                loaded.bf16_rows.resize(n_elems);
                if (std::fread(loaded.bf16_rows.data(), sizeof(uint16_t), n_elems, df) == n_elems) {
                    std::fclose(df);
                    http_cache::touch_img_cache_file(disk_cache_path);
                    out = std::move(loaded);
                    g_img_lru.put(cache_key, out, out.bf16_rows.size() * sizeof(uint16_t));
                    return true;
                }
            }
            std::fclose(df);
        }
    }
    std::string img_path;
    bool cleanup_img = false;
    if (!raw_bytes.empty()) {
        img_path = vis_tmp_path("vis", ".img");
        if (!write_file_bytes(img_path, raw_bytes)) { err = "cannot write temp image"; return false; }
        cleanup_img = true;
    } else if (url.rfind("data:", 0) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string::npos) { err = "bad data URL"; return false; }
        const std::string head = url.substr(0, comma);
        std::string bytes = TekkenTokenizer::base64_decode(url.substr(comma + 1));
        if (bytes.empty()) { err = "empty image data"; return false; }
        std::string ext = ".img";
        if (head.find("image/png") != std::string::npos) ext = ".png";
        else if (head.find("image/jpeg") != std::string::npos) ext = ".jpg";
        else if (head.find("image/webp") != std::string::npos) ext = ".webp";
        else if (head.find("image/gif") != std::string::npos) ext = ".gif";
        else if (head.find("image/bmp") != std::string::npos) ext = ".bmp";
        img_path = vis_tmp_path("vis", ext);
        if (!write_file_bytes(img_path, bytes)) { err = "cannot write temp image"; return false; }
        cleanup_img = true;
    } else if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
        img_path = vis_tmp_path("vis", ".img");
        if (!fetch_url_to_file(url, img_path)) { err = "cannot download image URL"; return false; }
        cleanup_img = true;
    } else {
        img_path = url;
        if (img_path.rfind("file://", 0) == 0) img_path = img_path.substr(7);
        if (img_path.empty()) { err = "empty image source"; return false; }
    }

    bool encoded_on_gpu = false;
    if (use_gpu_vis && vh->pixels_only) {
        const std::string pix_path = vis_tmp_path("pix", ".ncp");
        int n_px = 0, n_py = 0, n_tok_p = 0;
        std::string perr;
        const bool pok = vh->pixels(img_path, pix_path, n_px, n_py, n_tok_p, perr, on_wait);
        if (pok) {
            FILE* pf = std::fopen(pix_path.c_str(), "rb");
            std::remove(pix_path.c_str());
            int32_t phdr[4] = {};
            char pmag[4] = {};
            bool pgood = pf && (std::fread(phdr, sizeof(phdr), 1, pf) == 1);
            if (pgood) {
                std::memcpy(pmag, &phdr[0], 4);
                pgood = (std::memcmp(pmag, "NCP1", 4) == 0 && phdr[1] == n_px && phdr[2] == n_py && phdr[3] == 3);
            }
            std::vector<float> chw;
            if (pgood) {
                const size_t pel = (size_t)3 * (size_t)(n_px * 14) * (size_t)(n_py * 14);
                chw.resize(pel);
                pgood = (std::fread(chw.data(), sizeof(float), pel, pf) == pel);
            }
            if (pf) std::fclose(pf);
            if (pgood) {
                std::string gerr;
                int gnx = 0, gny = 0;
                if (eng->encode_image_gpu(gpu_mm, chw.data(), n_px, n_py, vis_prec, out.bf16_rows, gnx, gny, gerr)) {
                    out.nx = gnx;
                    out.ny = gny;
                    encoded_on_gpu = true;
                } else {
                    std::fprintf(stderr, "[nc-http] GPU ViT encode failed (%s); falling back to CPU mmproj\n", gerr.c_str());
                    std::fflush(stderr);
                }
            } else {
                std::fprintf(stderr, "[nc-http] bad NCP1 pixel file; falling back to CPU mmproj\n");
                std::fflush(stderr);
            }
        } else {
            std::remove(pix_path.c_str());
            std::fprintf(stderr, "[nc-http] PIX preprocess failed (%s); falling back to CPU mmproj\n", perr.c_str());
            std::fflush(stderr);
        }
    }
    if (!encoded_on_gpu) {
        const std::string out_path = vis_tmp_path("emb", ".ncv");
        int n = 0, nx = 0, ny = 0;
        const bool ok = vh->encode(img_path, out_path, n, nx, ny, err, on_wait);
        if (cleanup_img) std::remove(img_path.c_str());
        if (!ok) return false;

        FILE* f = std::fopen(out_path.c_str(), "rb");
        std::remove(out_path.c_str());
        if (!f) { err = "cannot read vision output"; return false; }
        int32_t hdr[5] = {};
        bool good = std::fread(hdr, sizeof(hdr), 1, f) == 1;
        char magic[4];
        std::memcpy(magic, &hdr[0], 4);
        good = good && std::memcmp(magic, "NCV1", 4) == 0 && hdr[4] == 3072 && hdr[1] == n && hdr[2] == nx && hdr[3] == ny;
        std::vector<float> rows;
        if (good) {
            rows.resize((size_t)n * 3072);
            good = std::fread(rows.data(), sizeof(float), rows.size(), f) == rows.size();
        }
        std::fclose(f);
        if (!good) { err = "bad vision output file"; return false; }
        out.nx = nx;
        out.ny = ny;
        out.bf16_rows.resize(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) out.bf16_rows[i] = f32_to_bf16_bits(rows[i]);
    } else if (cleanup_img) {
        std::remove(img_path.c_str());
    }
    if (cacheable) {
        if (!disk_cache_path.empty()) {
            const std::string tmp_p = disk_cache_path + ".tmp." + std::to_string((long)getpid());
            if (FILE* df = std::fopen(tmp_p.c_str(), "wb")) {
                uint32_t dh[5] = {};
                std::memcpy(&dh[0], use_gpu_vis ? "NCB2" : "NCB1", 4);
                dh[1] = (uint32_t)out.nx;
                dh[2] = (uint32_t)out.ny;
                dh[3] = 3072u;
                dh[4] = vis_tag;
                const size_t nh = use_gpu_vis ? 5u : 4u;
                bool wok = std::fwrite(dh, sizeof(uint32_t), nh, df) == nh
                        && std::fwrite(out.bf16_rows.data(), sizeof(uint16_t), out.bf16_rows.size(), df) == out.bf16_rows.size();
                std::fclose(df);
                if (wok) {
                    if (std::rename(tmp_p.c_str(), disk_cache_path.c_str()) == 0) {
                        http_cache::enforce_img_disk_lru_cap(img_cache_dir, disk_cache_path);
                    }
                } else {
                    std::remove(tmp_p.c_str());
                }
            }
        }
        g_img_lru.put(cache_key, out, out.bf16_rows.size() * sizeof(uint16_t));
    }
    return true;
}

// Message content -> prompt text with "\x1eIMG<idx>\x1e" placeholders for image
// parts (grids recorded in `grids`, embedding rows appended to `req_images`).
inline bool build_message_content(const JVal& content, const std::string& role, VisionHelper* vh, NcEngine* eng,
                                  std::string& out, std::vector<std::pair<int, int>>& grids,
                                  std::vector<ReqImage>& req_images, std::string& err,
                                  const std::function<bool()>* on_wait = nullptr) {
    out.clear();
    grids.clear();
    if (content.type == JVal::Str) { out = content.s; return true; }
    if (content.type != JVal::Arr) return true;
    auto append_text = [&](const std::string& t) {
        if (t.empty()) return;
        out += t;
    };
    for (const auto& part : content.arr) {
        if (part.type != JVal::Obj) continue;
        const auto* tj = part.get("type");
        const std::string type = tj ? tj->as_str() : "";
        if (type == "thinking") continue;
        if (type == "text" || type == "input_text" || type == "output_text") {
            const auto* txt = part.get("text");
            if (txt) append_text(txt->as_str());
            continue;
        }
        if (type != "image_url" && type != "input_image" && type != "image") continue;
        if (role != "user" && role != "tool") { err = "images are only accepted in user/tool messages"; return false; }
        std::string url, raw;
        if (type == "image") {
            const auto* src = part.get("source");
            if (src && src->type == JVal::Obj) {
                const auto* d = src->get("data");
                if (d && d->type == JVal::Str) raw = TekkenTokenizer::base64_decode(d->s);
            }
            if (raw.empty()) { err = "unsupported Anthropic image block"; return false; }
        } else {
            const auto* iu = part.get("image_url");
            if (iu && iu->type == JVal::Str) url = iu->s;
            else if (iu && iu->type == JVal::Obj) {
                const auto* u = iu->get("url");
                if (u) url = u->as_str();
            }
            if (url.empty()) {
                const auto* u = part.get("url");
                if (u) url = u->as_str();
            }
            if (url.empty()) { err = "image part without a url"; return false; }
        }
        ReqImage im;
        if (!load_image_part(vh, eng, url, raw, im, err, on_wait)) return false;
        const int idx = (int)grids.size();
        grids.push_back({im.nx, im.ny});
        req_images.push_back(std::move(im));
        out += "\x1eIMG";
        out += std::to_string(idx);
        out += "\x1e";
    }
    return true;
}

} // namespace http_detail

inline int run_openai_http_server(NcEngine& eng,
                                  const TekkenTokenizer& tok,
                                  const NcEngineOpts& opts,
                                  const NcHttpServerConfig& scfg,
                                  const NcSampleFn& sample_fn,
                                  http_detail::VisionHelper* prewarmed_vision = nullptr) {
    using namespace http_detail;
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "ERROR: WSAStartup failed\n");
        return 1;
    }
#else
    ::signal(SIGPIPE, SIG_IGN);
    static volatile sig_atomic_t* g_nc_stop_ptr = nullptr;
    volatile sig_atomic_t nc_http_stop_flag = 0;
    g_nc_stop_ptr = &nc_http_stop_flag;
    {
        struct sigaction sa{};
        sa.sa_handler = [](int) {
            if (g_nc_stop_ptr) *g_nc_stop_ptr = 1;
        };
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0; // no SA_RESTART so accept() wakes immediately on SIGTERM/SIGINT
        ::sigaction(SIGTERM, &sa, nullptr);
        ::sigaction(SIGINT, &sa, nullptr);
    }
#endif

    nc_sock_t srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == NC_INVALID_SOCK) {
        std::fprintf(stderr, "ERROR: failed to create TCP socket\n");
        return 1;
    }
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)scfg.port);
    if (scfg.host == "0.0.0.0" || scfg.host.empty()) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, scfg.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "ERROR: invalid --host IPv4 address: %s\n", scfg.host.c_str());
        nc_close_sock(srv);
        return 1;
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "ERROR: bind(%s:%d) failed\n", scfg.host.c_str(), scfg.port);
        nc_close_sock(srv);
        return 1;
    }
    if (::listen(srv, 16) != 0) {
        std::fprintf(stderr, "ERROR: listen(%s:%d) failed\n", scfg.host.c_str(), scfg.port);
        nc_close_sock(srv);
        return 1;
    }

    const auto& pl = eng.placement();
    std::string model_id = scfg.served_model_name;
    if (model_id.empty()) {
        std::string p = opts.model_dir;
        while (!p.empty() && (p.back() == '/' || p.back() == '\\')) p.pop_back();
        size_t sl = p.find_last_of("/\\");
        model_id = (sl == std::string::npos) ? p : p.substr(sl + 1);
        if (model_id.empty()) model_id = "nemochonk-nano-95b";
    }

    const bool bind_loopback = is_loopback_host(scfg.host);
    std::fprintf(stderr,
        "[nc-http] OpenAI-compatible HTTP+SSE server listening on http://%s:%d/v1\n"
        "[nc-http] model=%s gpus=%d peer=%d mtp=%d (depth=%d) dflash2=%d (k=%d) max_ctx=%d vram_experts=%d/%d\n"
        "[nc-http] Strata Web UI: add OpenAI-compatible connection with base URL http://%s:%d/v1\n",
        scfg.host.c_str(), scfg.port, model_id.c_str(), pl.num_gpus, opts.peer_device,
        (int)pl.mtp_loaded, opts.mtp_depth, (int)pl.dflash2_loaded, opts.dflash2_k,
        opts.max_ctx, pl.total_vram_experts, pl.total_moe_experts,
        scfg.host.c_str(), scfg.port);
    if (!bind_loopback) {
        std::fprintf(stderr,
            "[nc-http] WARNING: binding to non-loopback host '%s' without authentication! "
            "Wildcard CORS disabled (loopback Origin only); protect this port with a firewall or reverse proxy.\n",
            scfg.host.c_str());
    }
    std::fflush(stderr);

    VisionHelper vision_helper;
    VisionHelper* vh_ptr = nullptr;
    if (prewarmed_vision && prewarmed_vision->alive()) {
        vh_ptr = prewarmed_vision;
    } else if (!scfg.vision_exe.empty()) {
        if (!vision_helper.start_async(scfg.vision_exe, scfg.vision_mmproj, scfg.vision_model, scfg.vision_threads)) {
            std::fprintf(stderr, "[nc-http] WARNING: vision helper failed to fork (%s --mmproj %s); image requests will be refused\n",
                         scfg.vision_exe.c_str(), scfg.vision_mmproj.c_str());
        } else {
            vh_ptr = &vision_helper;
        }
    }

    uint64_t req_counter = 0;
    // Last-request speed stats for /v1/status (single-threaded server).
    double last_pp_ms = 0, last_tg_ms = 0, last_pp_tps = 0, last_tg_tps = 0, last_hit_pct = 0, last_mtp_pct = 0;
    int last_pp_n = 0, last_pred_n = 0, last_cache_n = 0;
    int64_t last_req_ts = 0;

    for (;;) {
#ifndef _WIN32
        if (nc_http_stop_flag) {
            std::fprintf(stderr, "[nc-http] Signal received, shutting down gracefully...\n");
            std::fflush(stderr);
            (void)eng.spill_all_parked();
            break;
        }
#endif
        sockaddr_in cli_addr{};
#ifdef _WIN32
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        nc_sock_t cli = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli == NC_INVALID_SOCK) {
#ifndef _WIN32
            if (nc_http_stop_flag) {
                std::fprintf(stderr, "[nc-http] Signal received, shutting down gracefully...\n");
                std::fflush(stderr);
                (void)eng.spill_all_parked();
                break;
            }
#endif
            continue;
        }
        int nodelay = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#ifdef _WIN32
        DWORD rcv_to = 30000;
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
#else
        timeval rcv_to{30, 0};
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &rcv_to, sizeof(rcv_to));
#endif

        HttpRequest req;
        if (!read_http_request(cli, req)) {
            nc_close_sock(cli);
            continue;
        }

        std::string req_origin;
        if (auto oit = req.headers.find("origin"); oit != req.headers.end()) req_origin = oit->second;
        const std::string cors_hdrs = build_cors_headers(bind_loopback, req_origin);

        if (req.method == "OPTIONS") {
            std::string resp =
                "HTTP/1.1 204 No Content\r\n" +
                cors_hdrs +
                "Content-Length: 0\r\nConnection: close\r\n\r\n";
            send_str(cli, resp);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"arch\":\"nemochonk\",\"model\":\"" << json_escape(model_id)
                << "\",\"gpus\":" << pl.num_gpus
                << ",\"peer_device\":" << opts.peer_device
                << ",\"peer_direct\":" << opts.peer_direct_signal
                << ",\"mtp\":" << (pl.mtp_loaded ? "true" : "false")
                << ",\"mtp_depth\":" << opts.mtp_depth
                << ",\"dflash2\":" << (pl.dflash2_loaded ? "true" : "false")
                << ",\"dflash2_k\":" << opts.dflash2_k
                << ",\"max_ctx\":" << opts.max_ctx
                << ",\"vram_experts\":" << pl.total_vram_experts
                << ",\"total_experts\":" << pl.total_moe_experts
                << ",\"requests_served\":" << req_counter << "}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && req.path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << opts.max_ctx
                << "},\"total_slots\":1,\"arch\":\"nemochonk\",\"model_path\":\""
                << json_escape(model_id) << "\"}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/v1/status" || req.path == "/status")) {
            std::ostringstream oss;
            oss << "{\"engine\":{\"model\":\"" << json_escape(model_id)
                << "\",\"max_context\":" << opts.max_ctx
                << ",\"images\":" << (vh_ptr ? 1 : 0)
                << ",\"arch\":\"nemochonk\"}"
                << ",\"activity\":{\"requests\":" << req_counter
                << ",\"in_flight\":0,\"last_request_at\":" << last_req_ts << "}"
                << ",\"last_timings\":{\"prompt_n\":" << last_pp_n
                << ",\"prompt_ms\":" << last_pp_ms
                << ",\"prompt_per_second\":" << last_pp_tps
                << ",\"predicted_n\":" << last_pred_n
                << ",\"predicted_ms\":" << last_tg_ms
                << ",\"predicted_per_second\":" << last_tg_tps
                << ",\"cache_n\":" << last_cache_n
                << ",\"vram_hit_pct\":" << last_hit_pct
                << ",\"mtp_accept_pct\":" << last_mtp_pct << "}}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(model_id)
                << "\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"strata-nemochonk\"}]}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
            // Minimal built-in chat page so the upstream root (e.g. llama-swap's
            // /upstream/<model>/ link) is useful in a browser, like Strata's
            // server serves its chat page at /. Relative fetch path keeps it
            // working under the /upstream/<model>/ prefix.
            std::string html = R"NCHTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>__MODEL_ID__</title>
<style>body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:2rem auto;max-width:52rem;padding:0 1rem}
textarea{width:100%;height:5rem;background:#222;color:#eee;border:1px solid #444;border-radius:6px;padding:.5rem}
button{background:#2b6cb0;color:#fff;border:0;border-radius:6px;padding:.5rem 1.2rem;cursor:pointer}
button:disabled{opacity:.5}
pre{white-space:pre-wrap;background:#1a1a1a;border:1px solid #333;border-radius:6px;padding:1rem;min-height:3rem}
#rea{display:none;color:#9db8d9;font-style:italic}
#stats{color:#9fd69f;font-family:monospace;white-space:pre-wrap;margin:.4rem 0}
.row{display:flex;gap:.7rem;align-items:center;flex-wrap:wrap;margin:.6rem 0}
input[type=number]{width:5rem;background:#222;color:#eee;border:1px solid #444;border-radius:4px}
select{background:#222;color:#eee;border:1px solid #444;border-radius:4px}</style>
</head><body>
<h1>__MODEL_ID__</h1>
<p>Mistral 5 NemoChonk (native Strata engine, P100 sm_60) &mdash; text + image. Single-turn demo page; use OpenCode or the llama-swap UI for full conversations.</p>
<textarea id="q" placeholder="Ask something... (or attach an image and ask about it)"></textarea>
<div class="row">
<label>Image <input type="file" id="img" accept="image/*"></label>
<label>Reasoning <select id="effort"><option value="none">none</option><option value="low" selected>low</option><option value="high">high</option><option value="max">max</option></select></label>
<label>Temp <input type="number" id="temp" value="1.0" step="0.1" min="0" max="2"></label>
<button id="send">Send</button>
</div>
<pre id="rea"></pre>
<div id="stats"></div>
<pre id="out"></pre>
<script>
const MODEL = "__MODEL_ID__";
function fileAsDataURL(file){return new Promise((res,rej)=>{const r=new FileReader();r.onload=()=>res(r.result);r.onerror=rej;r.readAsDataURL(file);});}
async function send(){
  const q=document.getElementById('q').value.trim();
  const img=document.getElementById('img').files[0];
  if(!q&&!img)return;
  const out=document.getElementById('out'), rea=document.getElementById('rea'), stats=document.getElementById('stats');
  out.textContent=''; rea.textContent=''; rea.style.display='none'; stats.textContent='prefill…';
  const btn=document.getElementById('send'); btn.disabled=true;
  let tokApprox=0, firstTokT=null;
  const timer=setInterval(()=>{ if(firstTokT){ const dt=(Date.now()-firstTokT)/1000; if(dt>0.2) stats.textContent='prefill… decode ≈ '+(tokApprox/dt).toFixed(1)+' tok/s ('+tokApprox+' tok)'; } },250);
  let content;
  if(img){const url=await fileAsDataURL(img);content=[{type:'image_url',image_url:{url}},{type:'text',text:q||'Describe this image.'}];}
  else content=q;
  const body={model:MODEL,messages:[{role:'user',content}],stream:true,
    temperature:parseFloat(document.getElementById('temp').value||'1.0'),
    reasoning_effort:document.getElementById('effort').value,max_tokens:4096};
  try{
    const resp=await fetch('v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    if(!resp.ok){stats.textContent='';out.textContent='HTTP '+resp.status+' '+(await resp.text());return;}
    const reader=resp.body.getReader(),dec=new TextDecoder();let buf='';
    for(;;){const{done,value}=await reader.read();if(done)break;
      buf+=dec.decode(value,{stream:true});
      let i;while((i=buf.indexOf('\n'))>=0){const line=buf.slice(0,i).trim();buf=buf.slice(i+1);
        if(!line.startsWith('data:'))continue;
        const data=line.slice(5).trim();if(data==='[DONE]')continue;
        try{const d=JSON.parse(data);const delta=(d.choices&&d.choices[0]&&d.choices[0].delta)||{};
          if(delta.reasoning_content||delta.content){ if(!firstTokT)firstTokT=Date.now(); tokApprox++; }
          if(delta.reasoning_content){rea.style.display='block';rea.textContent+=delta.reasoning_content;}
          if(delta.content)out.textContent+=delta.content;
          if(d.error)out.textContent+='\n[error] '+JSON.stringify(d.error);
          if(d.timings){const t=d.timings;
            stats.textContent='prefill '+Number(t.prompt_per_second||0).toFixed(1)+' tok/s ('+t.prompt_n+' tok, '+(Number(t.prompt_ms||0)/1000).toFixed(2)+'s) · decode '+Number(t.predicted_per_second||0).toFixed(1)+' tok/s ('+t.predicted_n+' tok, '+(Number(t.predicted_ms||0)/1000).toFixed(2)+'s) · VRAM hit '+Number(t.vram_hit_pct||0).toFixed(0)+'% · MTP accept '+Number(t.mtp_accept_pct||0).toFixed(0)+'%';
          }
        }catch(e){}
      }
    }
  }catch(e){out.textContent='Request failed: '+e;}
  finally{clearInterval(timer);btn.disabled=false;}
}
document.getElementById('send').addEventListener('click',send);
</script>
</body></html>
)NCHTML";
            const std::string token = "__MODEL_ID__";
            const std::string replacement = json_escape(model_id);
            for (size_t at = html.find(token); at != std::string::npos; at = html.find(token, at + replacement.size())) {
                html.replace(at, token.size(), replacement);
            }
            std::ostringstream oss;
            oss << "HTTP/1.1 200 OK\r\n"
                << "Content-Type: text/html; charset=utf-8\r\n"
                << "Content-Length: " << html.size() << "\r\n"
                << cors_hdrs
                << "Connection: close\r\n\r\n"
                << html;
            (void)send_str(cli, oss.str());
            nc_close_sock(cli);
            continue;
        }

        if (req.method != "POST" || (req.path != "/v1/chat/completions" && req.path != "/chat/completions")) {
            send_json_response(cli, 404, "Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"not_found\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        JVal jreq;
        JParser parser{req.body, 0};
        if (!parser.parse_value(jreq) || jreq.type != JVal::Obj) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        const JVal* jmsgs = jreq.get("messages");
        if (!jmsgs || jmsgs->type != JVal::Arr || jmsgs->arr.empty()) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        bool stream = jreq.get("stream") ? jreq.get("stream")->as_bool(false) : false;
        bool no_park = false;
        if (auto np_it = req.headers.find("x-no-park"); np_it != req.headers.end()) {
            const std::string npv = to_lower_ascii(np_it->second);
            no_park = (npv == "1" || npv == "true" || npv == "yes");
        }
        ++req_counter;
        const int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string comp_id = "chatcmpl-nc-" + std::to_string(created_ts) + "-" + std::to_string(req_counter);
        bool client_gone = false;
        bool stop_hit = false;
        bool stream_alive = true;
        auto log_abort = [&](const char* stage, int pp_done, int pp_total, int tg_done, const std::string& note = "") {
            std::fprintf(stderr,
                "[nc-http] #%llu %s ABORT stage=%s client_gone=%d stop=%d pp=%d/%d tg=%d%s%s\n",
                (unsigned long long)req_counter, stream ? "SSE" : "JSON", stage,
                (int)client_gone, (int)stop_hit, pp_done, pp_total, tg_done,
                note.empty() ? "" : " err=", note.empty() ? "" : note.c_str());
            std::fflush(stderr);
        };
        std::function<bool()> heartbeat = [&]() -> bool {
#ifndef _WIN32
            if (nc_http_stop_flag) { stop_hit = true; client_gone = true; return false; }
#endif
            if (is_client_disconnected(cli)) { client_gone = true; return false; }
            if (!stream) return true;
            if (!send_str(cli, ": keepalive\n\n")) { client_gone = true; return false; }
            return true;
        };
        auto fail_http = [&](int code, const char* status, const char* type, const std::string& msg) {
            if (client_gone) return;
            if (stream) {
                (void)send_str(cli, "data: {\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"" + type + "\"}}\n\n");
            } else {
                send_json_response(cli, code, status, "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"" + type + "\"}}", cors_hdrs);
            }
        };
        if (stream) {
            // SSE headers + role chunk go out BEFORE message parsing / vision
            // encoding / prefill, with : keepalive heartbeats during those
            // waits: clients (OpenCode / llama-swap) treat a silent upstream
            // as a disconnect and abort/retry against this single-threaded
            // server, which then cannot serve the retry until the long
            // silent operation finishes.
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n" +
                cors_hdrs +
                "Connection: close\r\n\r\n";
            stream_alive = send_str(cli, sse_hdr);
            if (stream_alive) {
                std::ostringstream c0;
                c0 << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                stream_alive = send_str(cli, c0.str());
            }
            if (!stream_alive) { client_gone = true; log_abort("sse_hdr", 0, 0, 0); nc_close_sock(cli); continue; }
        }

        std::vector<TekkenTokenizer::ChatMessage> msgs;
        msgs.reserve(jmsgs->arr.size());
        std::vector<ReqImage> req_images;
        bool bad_req = false;
        std::string bad_err;
        for (const auto& jm : jmsgs->arr) {
            if (jm.type != JVal::Obj) continue;
            TekkenTokenizer::ChatMessage m;
            if (const auto* r = jm.get("role")) m.role = r->as_str("user");
            if (const auto* c = jm.get("content")) {
                std::string cerr_str;
                const size_t img_base = req_images.size();
                if (!build_message_content(*c, m.role, vh_ptr, &eng, m.content, m.images, req_images, cerr_str, &heartbeat)) {
                    bad_req = true;
                    bad_err = cerr_str;
                    break;
                }
                for (size_t ik = img_base; ik < req_images.size(); ++ik) {
                    m.img_req_indices.push_back((int)ik);
                }
            }
            if (const auto* tcid = jm.get("tool_call_id")) m.tool_call_id = tcid->as_str();
            if (const auto* rc = jm.get("reasoning_content"); rc && rc->type == JVal::Str && !rc->s.empty()) {
                m.reasoning_content = rc->s;
            } else if (const auto* rn = jm.get("reasoning"); rn && rn->type == JVal::Str && !rn->s.empty()) {
                m.reasoning_content = rn->s;
            } else if (const auto* c = jm.get("content"); c && c->type == JVal::Arr) {
                for (const auto& part : c->arr) {
                    if (part.type != JVal::Obj) continue;
                    const auto* tj = part.get("type");
                    if (tj && tj->as_str() == "thinking") {
                        const auto* th = part.get("thinking");
                        if (!th || th->type != JVal::Str) th = part.get("text");
                        if (th && th->type == JVal::Str) m.reasoning_content += th->s;
                    }
                }
            }
            if (const auto* tcs = jm.get("tool_calls"); tcs && tcs->type == JVal::Arr) {
                for (const auto& jtc : tcs->arr) {
                    if (jtc.type != JVal::Obj) continue;
                    const JVal* jfn = jtc.get("function");
                    const JVal* src = (jfn && jfn->type == JVal::Obj) ? jfn : &jtc;
                    TekkenTokenizer::ToolCall tc;
                    if (const auto* idv = jtc.get("id")) tc.id = idv->as_str();
                    if (const auto* nm = src->get("name")) tc.name = nm->as_str();
                    if (const auto* ar = src->get("arguments")) {
                        tc.arguments = (ar->type == JVal::Str) ? ar->s : ar->dump();
                    }
                    if (tc.arguments.empty()) tc.arguments = "{}";
                    if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
                }
            }
            msgs.push_back(std::move(m));
        }
        if (bad_req) {
            log_abort(client_gone ? "vision_wait" : "bad_req", 0, 0, 0, bad_err);
            fail_http(400, "Bad Request", "invalid_request_error", bad_err);
            nc_close_sock(cli);
            continue;
        }

        std::string tools_json;
        const JVal* jtc_choice = jreq.get("tool_choice");
        bool tools_disabled = false;
        bool force_tool_call = false;
        std::string force_tool_name;
        if (jtc_choice) {
            if (jtc_choice->type == JVal::Str) {
                const std::string tcs = to_lower_ascii(jtc_choice->s);
                if (tcs == "none") tools_disabled = true;
                else if (tcs == "required" || tcs == "any") force_tool_call = true;
            } else if (jtc_choice->type == JVal::Obj) {
                const JVal* jfn = jtc_choice->get("function");
                const JVal* nm = (jfn && jfn->type == JVal::Obj) ? jfn->get("name") : jtc_choice->get("name");
                if (nm && nm->type == JVal::Str && !nm->s.empty()) {
                    force_tool_call = true;
                    force_tool_name = nm->s;
                }
            }
        }
        bool parallel_tool_calls = true;
        if (const auto* jptc = jreq.get("parallel_tool_calls"); jptc && jptc->type == JVal::Bool) {
            parallel_tool_calls = jptc->b;
        }
        if (!tools_disabled) {
            if (const auto* jtools = jreq.get("tools"); jtools && jtools->type == JVal::Arr && !jtools->arr.empty()) {
                std::vector<http_cache::ToolEntry> t_entries;
                t_entries.reserve(jtools->arr.size());
                for (const auto& jt : jtools->arr) {
                    if (jt.type != JVal::Obj) continue;
                    const JVal* fn = jt.get("function");
                    const JVal* src = (fn && fn->type == JVal::Obj) ? fn : &jt;
                    const JVal* nm = src->get("name");
                    if (!nm || nm->type != JVal::Str || nm->s.empty()) continue;
                    std::string desc = (src->get("description") && src->get("description")->type == JVal::Str)
                        ? src->get("description")->s : "";
                    std::string params = (src->get("parameters") && src->get("parameters")->type == JVal::Obj)
                        ? src->get("parameters")->dump() : "{}";
                    std::ostringstream tos;
                    tos << "{\"type\": \"function\", \"function\": {\"name\": \""
                        << TekkenTokenizer::json_escape_str(nm->s)
                        << "\", \"description\": \""
                        << TekkenTokenizer::json_escape_str(desc)
                        << "\", \"parameters\": " << params << "}}";
                    t_entries.push_back({nm->s, tos.str()});
                }
                if (!t_entries.empty()) {
                    tools_json = http_cache::serialize_tools_canonical(t_entries, http_cache::tools_sort_enabled());
                }
            }
        }
        if (tools_json.empty()) { force_tool_call = false; force_tool_name.clear(); }
        std::string response_format_json;
        if (const auto* rf = jreq.get("response_format"); rf && rf->type == JVal::Obj) {
            const auto* rft = rf->get("type");
            const std::string rfts = rft ? rft->as_str() : "";
            if (rfts == "json_schema" || rfts == "json_object") {
                response_format_json = rf->dump();
            }
        }

        int max_tokens = scfg.default_max_tokens;
        if (const auto* mt = jreq.get("max_completion_tokens"); mt && mt->type == JVal::Num) max_tokens = mt->as_int(max_tokens);
        else if (const auto* mt2 = jreq.get("max_tokens"); mt2 && mt2->type == JVal::Num) max_tokens = mt2->as_int(max_tokens);
        if (max_tokens < 1) max_tokens = 1;

        float temp = jreq.get("temperature") ? (float)jreq.get("temperature")->as_num(scfg.default_temp) : scfg.default_temp;
        float top_p = jreq.get("top_p") ? (float)jreq.get("top_p")->as_num(scfg.default_top_p) : scfg.default_top_p;
        float min_p = jreq.get("min_p") ? (float)jreq.get("min_p")->as_num(scfg.default_min_p) : scfg.default_min_p;
        int top_k = jreq.get("top_k") ? jreq.get("top_k")->as_int(scfg.default_top_k) : scfg.default_top_k;
        uint64_t seed = jreq.get("seed") ? (uint64_t)std::llround(jreq.get("seed")->as_num((double)scfg.default_seed)) : scfg.default_seed;
        const bool deepconf_on = (jreq.get("deepconf") && jreq.get("deepconf")->as_bool(false)) ||
                                 (jreq.get("logprobs") && jreq.get("logprobs")->as_bool(false));
        const bool deepconf_tokens = (jreq.get("deepconf_tokens") && jreq.get("deepconf_tokens")->as_bool(false)) ||
                                     (jreq.get("logprobs") && jreq.get("logprobs")->as_bool(false));
        int deepconf_window = jreq.get("deepconf_window") ? jreq.get("deepconf_window")->as_int(512) : 512;
        if (deepconf_window < 16) deepconf_window = 16;
        if (deepconf_window > 4096) deepconf_window = 4096;

        bool explicit_effort = false;
        std::string reasoning_effort = TekkenTokenizer::normalize_reasoning_effort(scfg.default_reasoning_effort);
        if (const auto* re = jreq.get("reasoning_effort"); re && re->type == JVal::Str) {
            const std::string norm = TekkenTokenizer::normalize_reasoning_effort(re->s);
            if (!norm.empty()) { reasoning_effort = norm; explicit_effort = true; }
        }
        if (const auto* ctk = jreq.get("chat_template_kwargs"); ctk && ctk->type == JVal::Obj) {
            if (const auto* et = ctk->get("enable_thinking"); et && et->type == JVal::Bool) {
                if (!et->b) {
                    reasoning_effort = "none";
                    explicit_effort = true;
                } else if (!explicit_effort && reasoning_effort == "none") {
                    reasoning_effort = "low";
                }
            }
            if (const auto* re2 = ctk->get("reasoning_effort"); re2 && re2->type == JVal::Str) {
                const std::string norm = TekkenTokenizer::normalize_reasoning_effort(re2->s);
                if (!norm.empty()) reasoning_effort = norm;
            }
        }

        std::vector<std::string> stop_seqs;
        if (const auto* js = jreq.get("stop")) {
            if (js->type == JVal::Str && !js->s.empty()) stop_seqs.push_back(js->s);
            else if (js->type == JVal::Arr) {
                for (const auto& it : js->arr) {
                    if (it.type == JVal::Str && !it.s.empty()) stop_seqs.push_back(it.s);
                }
            }
        }

        std::vector<int> emitted_img_order;
        int settings_split_pos = 0;
        std::vector<int> prompt_ids = tok.encode_chat_v15_messages(
            msgs, reasoning_effort, tools_json, response_format_json, &emitted_img_order, &settings_split_pos);
        if ((int)prompt_ids.size() >= opts.max_ctx) {
            log_abort("ctx_limit", 0, (int)prompt_ids.size(), 0, "Prompt exceeds configured max_ctx");
            fail_http(400, "Bad Request", "invalid_request_error", "Prompt exceeds configured max_ctx");
            nc_close_sock(cli);
            continue;
        }
        int room = opts.max_ctx - (int)prompt_ids.size();
        if (max_tokens > room) max_tokens = room;

        std::string err;
        const bool has_images = !req_images.empty();
        int cache_n = 0;
        static http_cache::CacheTracer g_cache_tracer;
        if (has_images) {
            // Replace [IMG]/[IMG_BREAK] runs with deterministic content tags matching
            // NcEngine::forward_input_impl() so prefix KV cache & checkpoints survive image turns!
            const int H_tag = eng.config().dim;
            std::vector<int> match_ids = prompt_ids;
            bool tag_ok = (emitted_img_order.size() == req_images.size());
            size_t tpos = 0, timg = 0;
            while (tpos < match_ids.size() && tag_ok) {
                if (match_ids[tpos] == TekkenTokenizer::ID_IMG || match_ids[tpos] == TekkenTokenizer::ID_IMG_BREAK) {
                    size_t run = 0;
                    while (tpos + run < match_ids.size() &&
                           (match_ids[tpos + run] == TekkenTokenizer::ID_IMG ||
                            match_ids[tpos + run] == TekkenTokenizer::ID_IMG_BREAK)) ++run;
                    if (timg >= emitted_img_order.size()) { tag_ok = false; break; }
                    const int gidx = emitted_img_order[timg];
                    if (gidx < 0 || (size_t)gidx >= req_images.size()) { tag_ok = false; break; }
                    const ReqImage& im = req_images[(size_t)gidx];
                    const int expected_run = im.nx * im.ny + (im.ny - 1);
                    if ((int)run != expected_run || im.bf16_rows.size() < run * (size_t)H_tag) {
                        tag_ok = false;
                        break;
                    }
                    for (size_t rk = 0; rk < run; ++rk) {
                        match_ids[tpos + rk] = nc_img_token_tag(im.bf16_rows.data() + rk * (size_t)H_tag, H_tag);
                    }
                    ++timg;
                    tpos += run;
                } else {
                    ++tpos;
                }
            }
            if (tag_ok && timg == req_images.size()) {
                cache_n = eng.reuse_prefix(match_ids.data(), (int)match_ids.size(), err);
                if (cache_n < 0) {
                    fail_http(500, "Internal Server Error", "server_error", err);
                    nc_close_sock(cli);
                    continue;
                }
                g_cache_tracer.log_result(match_ids, cache_n);
            } else {
                eng.reset_state();
            }
        } else {
            cache_n = eng.reuse_prefix(prompt_ids.data(), (int)prompt_ids.size(), err);
            if (cache_n < 0) {
                fail_http(500, "Internal Server Error", "server_error", err);
                nc_close_sock(cli);
                continue;
            }
            g_cache_tracer.log_result(prompt_ids, cache_n);
        }
        const int delta_n = (int)prompt_ids.size() - cache_n;
        eng.set_no_park(no_park);
        eng.set_suffix_prompt_len(prompt_ids.size());
        eng.reset_stats();
        if (delta_n > 1 && !eng.ensure_kv_capacity((int)prompt_ids.size(), err)) {
            log_abort("prefill_kv", eng.cur_pos(), (int)prompt_ids.size(), 0, err);
            fail_http(500, "Internal Server Error", "server_error", err);
            nc_close_sock(cli);
            continue;
        }
        const bool did_pf_borrow = eng.begin_prefill_borrow(delta_n);
        std::vector<float> logits;
        int next_id = 0;
        auto t_pp0 = std::chrono::steady_clock::now();

        auto forward_sliced = [&](const int* ids, int n, bool last_segment) -> bool {
            const int SLICE = std::max(512, eng.max_chunk());
            for (int off = 0; off < n; ) {
                const int cur = std::min(SLICE, n - off);
                const bool seg_last = last_segment && (off + cur == n);
                const bool need = seg_last && temp > 0.0f;
#ifndef _WIN32
                if (nc_http_stop_flag) {
                    client_gone = true;
                    std::fprintf(stderr, "[nc-http] Signal received during prefill, aborting request gracefully...\n");
                    std::fflush(stderr);
                    return false;
                }
#endif
                const int _anc_step = strata::nemochonk::w4_suffix::gdp_anchor_step();
                const int _anc_b = eng.cur_pos();
                if (!eng.forward_tokens(ids + off, cur, need, need ? &logits : nullptr, seg_last ? &next_id : nullptr, err)) return false;
                const int _anc_a = eng.cur_pos();
                if (!no_park && !seg_last && _anc_step > 0 &&
                    strata::nemochonk::w4_suffix::should_save_gdp_anchor(_anc_b, _anc_a, _anc_step)) {
                    eng.save_prefix_checkpoint(false);
                    std::fprintf(stderr, "[nc-gdp-anchor] saved exact checkpoint at pos=%d (step=%d)\n", _anc_a, _anc_step);
                    std::fflush(stderr);
                }
                off += cur;
                if (!seg_last && !heartbeat()) return false;
            }
            return true;
        };

        auto pick_split_pos = [&]() -> int {
            const int n = (int)prompt_ids.size();
            // On reasoning_effort="none", save right BEFORE trailing [THINK][/THINK] so the next
            // turn (and A->B->A sub_checkpoint) hits right after the latest [/INST] even multi-turn!
            if (n >= 3 &&
                prompt_ids[(size_t)(n - 2)] == TekkenTokenizer::ID_THINK &&
                prompt_ids[(size_t)(n - 1)] == TekkenTokenizer::ID_THINK_END &&
                n - 2 > cache_n) {
                return n - 2;
            }
            for (int i = n - 2; i > cache_n; --i) {
                if (prompt_ids[(size_t)i] == TekkenTokenizer::ID_EOS) return i + 1;
            }
            for (int i = n - 2; i > cache_n; --i) {
                if (prompt_ids[(size_t)i] == TekkenTokenizer::ID_INST_END) return i + 1;
            }
            return 0;
        };

        if (has_images) {
            const int H_img = eng.config().dim;
            int img_split_pos = pick_split_pos();
            bool img_split_saved = false;
            bool img_settings_saved = false;
            bool fwd_ok = true;
            size_t pos = 0, img_idx = 0;
            while (pos < prompt_ids.size() && fwd_ok) {
                if (prompt_ids[pos] == TekkenTokenizer::ID_IMG || prompt_ids[pos] == TekkenTokenizer::ID_IMG_BREAK) {
                    // [IMG] cells and [IMG_BREAK] separators both take projected rows
                    // (the break row is the mmproj's img_break vector, identical to the
                    // trunk embedding for token 12); [IMG_END] stays a text token.
                    size_t run = 0;
                    while (pos + run < prompt_ids.size() &&
                           (prompt_ids[pos + run] == TekkenTokenizer::ID_IMG || prompt_ids[pos + run] == TekkenTokenizer::ID_IMG_BREAK)) ++run;
                    if (img_idx >= emitted_img_order.size()) { err = "image token run without embeddings"; fwd_ok = false; break; }
                    const int gidx = emitted_img_order[img_idx];
                    if (gidx < 0 || (size_t)gidx >= req_images.size()) { err = "image order index out of range"; fwd_ok = false; break; }
                    const ReqImage& im = req_images[(size_t)gidx];
                    if ((int)run != im.nx * im.ny + (im.ny - 1)) { err = "image token count does not match the vision grid"; fwd_ok = false; break; }
                    if (pos + run <= (size_t)cache_n) {
                        ++img_idx;
                        pos += run;
                        continue;
                    }
                    const size_t skip = (pos < (size_t)cache_n) ? ((size_t)cache_n - pos) : 0;
                    const size_t send_n = run - skip;
                    const bool last = (pos + run == prompt_ids.size());
                    const bool need = last && temp > 0.0f;
                    fwd_ok = eng.forward_embeddings_bf16(im.bf16_rows.data() + skip * (size_t)H_img, (int)send_n, need,
                                                         need ? &logits : nullptr, &next_id, err);
                    if (fwd_ok && !last && !heartbeat()) fwd_ok = false;
                    ++img_idx;
                    pos += run;
                } else {
                    size_t run = 0;
                    while (pos + run < prompt_ids.size() && prompt_ids[pos + run] != TekkenTokenizer::ID_IMG &&
                           prompt_ids[pos + run] != TekkenTokenizer::ID_IMG_BREAK) ++run;
                    if (pos + run <= (size_t)cache_n) {
                        pos += run;
                        continue;
                    }
                    const size_t skip = (pos < (size_t)cache_n) ? ((size_t)cache_n - pos) : 0;
                    const size_t start = pos + skip;
                    const size_t end = pos + run;
                    int cur_s = (int)start;
                    if (!no_park && !img_settings_saved && settings_split_pos > cur_s && settings_split_pos < (int)end) {
                        fwd_ok = forward_sliced(prompt_ids.data() + cur_s, settings_split_pos - cur_s, false);
                        if (fwd_ok) {
                            eng.save_prefix_checkpoint(true);
                            img_settings_saved = true;
                            cur_s = settings_split_pos;
                        }
                    }
                    if (fwd_ok && !no_park && !img_split_saved && img_split_pos > cur_s && img_split_pos < (int)end) {
                        fwd_ok = forward_sliced(prompt_ids.data() + cur_s, img_split_pos - cur_s, false);
                        if (fwd_ok) {
                            eng.save_prefix_checkpoint(false);
                            img_split_saved = true;
                            cur_s = img_split_pos;
                        }
                    }
                    if (fwd_ok && cur_s < (int)end) {
                        fwd_ok = forward_sliced(prompt_ids.data() + cur_s, (int)end - cur_s, end == prompt_ids.size());
                        if (fwd_ok && !no_park && !img_settings_saved && settings_split_pos == (int)end) {
                            eng.save_prefix_checkpoint(true);
                            img_settings_saved = true;
                        }
                        if (fwd_ok && !no_park && !img_split_saved && img_split_pos == (int)end) {
                            eng.save_prefix_checkpoint(false);
                            img_split_saved = true;
                        }
                    }
                    pos += run;
                }
            }
            if (fwd_ok && img_idx != req_images.size()) { err = "unused image embeddings"; fwd_ok = false; }
            if (!fwd_ok) {
                if (did_pf_borrow) eng.end_prefill_borrow();
                log_abort("prefill_img", eng.cur_pos(), (int)prompt_ids.size(), 0, err);
                if (!err.empty()) eng.reset_state();
                if (!client_gone) fail_http(500, "Internal Server Error", "server_error", err);
                nc_close_sock(cli);
                continue;
            }
        } else {
        // Save a pinned prefix checkpoint right before [MODEL_SETTINGS] (~8.8K SYS+TOOLS prefix)
        // AND a turn-boundary checkpoint at the trailing [/INST] / last EOS.
        int split_pos = pick_split_pos();
        bool fwd_failed = false;
        int cur_off = cache_n;
        if (!no_park && settings_split_pos > cur_off && settings_split_pos < (int)prompt_ids.size() &&
            settings_split_pos != split_pos) {
            if (!forward_sliced(prompt_ids.data() + cur_off, settings_split_pos - cur_off, false)) {
                fwd_failed = true;
            } else {
                eng.save_prefix_checkpoint(true);
                cur_off = settings_split_pos;
            }
        }
        if (!fwd_failed && !no_park && split_pos > cur_off && split_pos < (int)prompt_ids.size()) {
            if (!forward_sliced(prompt_ids.data() + cur_off, split_pos - cur_off, false)) {
                fwd_failed = true;
            } else {
                eng.save_prefix_checkpoint(false);
                cur_off = split_pos;
            }
        }
        if (!fwd_failed && cur_off < (int)prompt_ids.size()) {
            if (!forward_sliced(prompt_ids.data() + cur_off, (int)prompt_ids.size() - cur_off, true)) {
                fwd_failed = true;
            }
        }
        if (fwd_failed) {
            if (did_pf_borrow) eng.end_prefill_borrow();
            log_abort("prefill", eng.cur_pos(), (int)prompt_ids.size(), 0, err);
            if (!err.empty()) eng.reset_state();
            if (!client_gone) fail_http(500, "Internal Server Error", "server_error", err);
            nc_close_sock(cli);
            continue;
        }
        }
        if (did_pf_borrow) eng.end_prefill_borrow();
        auto t_pp1 = std::chrono::steady_clock::now();
        double pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();
        const bool ends_empty_think = (prompt_ids.size() >= 3 &&
            prompt_ids[prompt_ids.size() - 2] == TekkenTokenizer::ID_THINK &&
            prompt_ids[prompt_ids.size() - 1] == TekkenTokenizer::ID_THINK_END);
        // On effort=none we already saved at n-2 (before [THINK][/THINK]); skip the duplicate n save
        // so SUBCP_MIN_GAP doesn't evict the matchable n-2 checkpoint with unmatchable n.
        if (!no_park && (int)prompt_ids.size() >= 16 && !ends_empty_think) eng.save_prefix_checkpoint();
        std::mt19937_64 rng(seed);
        NcTokenConf pending_conf{};
        bool has_pending_conf = false;
        auto compute_logits_conf = [&](const std::vector<float>& lg, int chosen_tok) -> NcTokenConf {
            NcTokenConf c{};
            c.token_id = chosen_tok;
            if (lg.empty() || temp <= 0.0f) return c;
            float mx = lg[0];
            for (float v : lg) if (v > mx) mx = v;
            const float inv_t = 1.0f / temp;
            double Z = 0.0;
            for (float v : lg) Z += std::exp((double)(v - mx) * inv_t);
            const double logZ = std::log(std::max(Z, 1e-30));
            const double p_ch = (chosen_tok >= 0 && chosen_tok < (int)lg.size())
                ? std::exp((double)(lg[(size_t)chosen_tok] - mx) * inv_t - logZ) : 1e-12;
            double H = 0.0;
            for (float v : lg) {
                const double p = std::exp((double)(v - mx) * inv_t - logZ);
                if (p > 1e-12) H -= p * std::log(p);
            }
            c.logprob = (float)std::log(std::max(p_ch, 1e-12));
            c.entropy = (float)std::max(0.0, H);
            return c;
        };
        if (temp > 0.0f) {
            next_id = sample_fn(logits, temp, top_p, min_p, top_k, rng);
            if (deepconf_on) { pending_conf = compute_logits_conf(logits, next_id); has_pending_conf = true; }
        }

        bool client_alive = stream_alive;  // SSE headers already sent before prefill when streaming

        eng.reset_stats();
        auto t_tg0 = std::chrono::steady_clock::now();
        bool in_think = false;
        bool in_tool_call = false;
        bool in_tool_args = false;
        bool just_exited_think = false;
        bool force_injected = false;
        bool decode_failed = false;
        std::string decode_err;
        int poll_tick = 0;
        std::string cur_call_name;
        std::string cur_call_args;
        bool cur_call_started = false;
        size_t cur_call_idx = 0;
        std::string cur_call_id;
        struct OutToolCall {
            std::string id;
            std::string name;
            std::string arguments;
        };
        std::vector<OutToolCall> tool_calls_acc;
        std::string utf8_pending;
        std::string stop_pending;
        std::string reasoning_acc, content_acc;
        int gen_cnt = 0;
        const char* finish_reason = "length";
        bool hit_stop_seq = false;
        // Opt-in DeepConf sliding-window confidence tracker (0% overhead when deepconf_on=false)
        struct DeepConfTracker {
            int window = 512;
            int count = 0;
            double sum_lp = 0.0;
            double sum_ent = 0.0;
            double win_sum_lp = 0.0;
            double win_sum_ent = 0.0;
            double deepconf_low = 0.0;
            double max_win_ent = 0.0;
            double last_group_conf = 0.0;
            double last_win_ent = 0.0;
            NcTokenConf last{};
            std::vector<float> lp_ring;
            std::vector<float> ent_ring;
            std::vector<NcTokenConf> history;
            size_t head = 0;
            int filled = 0;
            void init(int w, bool keep_hist) {
                window = w;
                lp_ring.assign((size_t)w, 0.0f);
                ent_ring.assign((size_t)w, 0.0f);
                if (keep_hist) history.reserve(512);
            }
            void push(const NcTokenConf& c, bool keep_hist) {
                last = c;
                if (keep_hist) history.push_back(c);
                sum_lp += c.logprob;
                sum_ent += c.entropy;
                ++count;
                if (filled < window) {
                    lp_ring[head] = c.logprob;
                    ent_ring[head] = c.entropy;
                    win_sum_lp += c.logprob;
                    win_sum_ent += c.entropy;
                    head = (head + 1) % (size_t)window;
                    ++filled;
                } else {
                    win_sum_lp += (double)c.logprob - (double)lp_ring[head];
                    win_sum_ent += (double)c.entropy - (double)ent_ring[head];
                    lp_ring[head] = c.logprob;
                    ent_ring[head] = c.entropy;
                    head = (head + 1) % (size_t)window;
                }
                last_group_conf = win_sum_lp / (double)filled;
                last_win_ent = win_sum_ent / (double)filled;
                if (count == 1) {
                    deepconf_low = last_group_conf;
                    max_win_ent = last_win_ent;
                } else {
                    if (last_group_conf < deepconf_low) deepconf_low = last_group_conf;
                    if (last_win_ent > max_win_ent) max_win_ent = last_win_ent;
                }
            }
            void dump_summary(std::ostringstream& os) const {
                const double mean_lp = count > 0 ? sum_lp / (double)count : 0.0;
                const double mean_ent = count > 0 ? sum_ent / (double)count : 0.0;
                os << "{\"window\":" << window
                   << ",\"tokens_n\":" << count
                   << ",\"mean_logprob\":" << mean_lp
                   << ",\"deepconf_low\":" << deepconf_low
                   << ",\"tail_logprob\":" << last_group_conf
                   << ",\"mean_entropy\":" << mean_ent
                   << ",\"max_window_entropy\":" << max_win_ent;
                if (!history.empty()) {
                    os << ",\"token_logprobs\":[";
                    for (size_t i = 0; i < history.size(); ++i) {
                        if (i > 0) os << ',';
                        os << "{\"id\":" << history[i].token_id
                           << ",\"lp\":" << history[i].logprob
                           << ",\"h\":" << history[i].entropy << "}";
                    }
                    os << "]";
                }
                os << "}";
            }
        } dc;
        if (deepconf_on) dc.init(deepconf_window, deepconf_tokens);

        static const bool sse_batch_on = [] {
            const char* v = std::getenv("STRATA_NC_SSE_BATCH");
            return v ? (std::atoi(v) != 0) : true;
        }();
        const std::string sse_prefix = "data: {\"id\":\"" + comp_id +
            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created_ts) +
            ",\"model\":\"" + json_escape(model_id) + "\",\"choices\":[{\"index\":0,\"delta\":{\"";
        std::string sse_buf;
        if (sse_batch_on) sse_buf.reserve(1024);
        bool sse_batching = false;
        auto flush_sse_buf = [&]() -> bool {
            if (sse_buf.empty()) return true;
            const bool ok = send_all(cli, sse_buf.data(), sse_buf.size());
            sse_buf.clear();
            return ok;
        };
        const std::string sse_tc_prefix = "data: {\"id\":\"" + comp_id +
            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created_ts) +
            ",\"model\":\"" + json_escape(model_id) + "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":";
        auto start_streaming_tool_call = [&]() -> bool {
            if (!in_tool_call || cur_call_started || cur_call_name.empty()) return true;
            cur_call_started = true;
            cur_call_idx = tool_calls_acc.size();
            cur_call_id = make_tool_call_id();
            if (!stream) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << cur_call_idx
               << ",\"id\":\"" << cur_call_id << "\",\"type\":\"function\",\"function\":{\"name\":\""
               << json_escape(cur_call_name) << "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        auto append_tool_arg_piece = [&](const std::string& piece) -> bool {
            if (piece.empty()) return true;
            cur_call_args += piece;
            if (!stream) return true;
            if (!start_streaming_tool_call()) return false;
            if (!cur_call_started) return true;
            if (sse_batch_on && !deepconf_on) {
                sse_buf += sse_tc_prefix;
                sse_buf += std::to_string(cur_call_idx);
                sse_buf += ",\"function\":{\"arguments\":\"";
                sse_buf += json_escape(piece);
                sse_buf += "\"}}]},\"finish_reason\":null}]}\n\n";
                return sse_batching ? true : flush_sse_buf();
            }
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << cur_call_idx
               << ",\"function\":{\"arguments\":\"" << json_escape(piece)
               << "\"}}]},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        auto flush_current_tool_call = [&]() -> bool {
            if (!in_tool_call) return true;
            in_tool_call = false;
            in_tool_args = false;
            if (cur_call_name.empty()) {
                cur_call_args.clear();
                cur_call_started = false;
                cur_call_idx = 0;
                cur_call_id.clear();
                return true;
            }
            const bool already_started = cur_call_started;
            const bool args_were_empty = cur_call_args.empty();
            OutToolCall tc;
            const size_t idx = already_started ? cur_call_idx : tool_calls_acc.size();
            tc.id = already_started ? std::move(cur_call_id) : make_tool_call_id();
            tc.name = std::move(cur_call_name);
            tc.arguments = args_were_empty ? "{}" : std::move(cur_call_args);
            cur_call_name.clear();
            cur_call_args.clear();
            cur_call_started = false;
            cur_call_idx = 0;
            cur_call_id.clear();
            tool_calls_acc.push_back(tc);
            if (!stream) return true;
            if (!already_started) {
                std::ostringstream ev;
                ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
                   << ",\"id\":\"" << tc.id << "\",\"type\":\"function\",\"function\":{\"name\":\""
                   << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments)
                   << "\"}}]},\"finish_reason\":null}]}\n\n";
                return send_str(cli, ev.str());
            }
            if (args_were_empty) {
                std::ostringstream ev;
                ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
                   << ",\"function\":{\"arguments\":\"{}\"}}]},\"finish_reason\":null}]}\n\n";
                return send_str(cli, ev.str());
            }
            return true;
        };

        auto emit_piece = [&](const std::string& piece, bool is_reasoning) -> bool {
            if (piece.empty()) return true;
            if (is_reasoning) reasoning_acc += piece;
            else content_acc += piece;
            if (!stream) return true;
            if (sse_batch_on && !deepconf_on) {
                sse_buf += sse_prefix;
                sse_buf += (is_reasoning ? "reasoning_content" : "content");
                sse_buf += "\":\"";
                sse_buf += json_escape(piece);
                sse_buf += "\"},\"finish_reason\":null}]}\n\n";
                return sse_batching ? true : flush_sse_buf();
            }
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\""
               << (is_reasoning ? "reasoning_content" : "content") << "\":\""
               << json_escape(piece) << "\"},\"finish_reason\":null}]";
            if (deepconf_on && dc.count > 0) {
                ev << ",\"deepconf\":{\"id\":" << dc.last.token_id
                   << ",\"logprob\":" << dc.last.logprob
                   << ",\"entropy\":" << dc.last.entropy
                   << ",\"group_conf\":" << dc.last_group_conf
                   << ",\"deepconf_low\":" << dc.deepconf_low
                   << ",\"window_ent\":" << dc.last_win_ent
                   << ",\"window_n\":" << dc.filled
                   << ",\"tokens_n\":" << dc.count << "}";
            }
            ev << "}\n\n";
            return send_str(cli, ev.str());
        };

        // Process visible content through stop_pending holdback so stop sequences NEVER leak to SSE.
        // Returns true if generation should continue, false if a stop sequence matched or socket closed.
        auto feed_visible_piece = [&](const std::string& piece) -> bool {
            if (piece.empty()) return true;
            if (stop_seqs.empty()) {
                if (!emit_piece(piece, false)) { client_alive = false; return false; }
                return true;
            }
            stop_pending += piece;
            size_t earliest = std::string::npos;
            for (const auto& s : stop_seqs) {
                if (s.empty()) continue;
                size_t p = stop_pending.find(s);
                if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                    earliest = p;
                }
            }
            if (earliest != std::string::npos) {
                if (earliest > 0) {
                    if (!emit_piece(stop_pending.substr(0, earliest), false)) client_alive = false;
                }
                stop_pending.clear();
                finish_reason = "stop";
                hit_stop_seq = true;
                return false;
            }
            size_t hold = 0;
            for (const auto& s : stop_seqs) {
                if (s.size() <= 1) continue;
                const size_t max_k = std::min(stop_pending.size(), s.size() - 1);
                for (size_t k = max_k; k > hold; --k) {
                    if (stop_pending.compare(stop_pending.size() - k, k, s, 0, k) == 0) {
                        hold = k;
                        break;
                    }
                }
            }
            size_t emit_len = stop_pending.size() - hold;
            // Never split a multi-byte UTF-8 sequence when holding back a suffix
            while (emit_len > 0 && (((unsigned char)stop_pending[emit_len] & 0xC0u) == 0x80u)) {
                --emit_len;
            }
            if (emit_len > 0) {
                std::string safe_out = stop_pending.substr(0, emit_len);
                stop_pending.erase(0, emit_len);
                if (!emit_piece(safe_out, false)) { client_alive = false; return false; }
            }
            return true;
        };

        auto flush_stop_pending = [&]() -> bool {
            if (stop_pending.empty()) return true;
            std::string rem = std::move(stop_pending);
            stop_pending.clear();
            if (!emit_piece(rem, false)) { client_alive = false; return false; }
            return true;
        };

        auto consume_token = [&](int tid) -> bool {
            if (tid == TekkenTokenizer::ID_EOS) {
                finish_reason = "stop";
                return false;
            }
            ++gen_cnt;
            if (!in_tool_call && tid == TekkenTokenizer::ID_THINK) {
                if (!utf8_pending.empty()) {
                    bool ok_p = in_think ? emit_piece(utf8_pending, true) : feed_visible_piece(utf8_pending);
                    utf8_pending.clear();
                    if (!ok_p) { if (!hit_stop_seq) client_alive = false; return false; }
                }
                if (!in_think && !flush_stop_pending()) return false;
                in_think = true;
                just_exited_think = false;
                return gen_cnt < max_tokens;
            }
            if (!in_tool_call && tid == TekkenTokenizer::ID_THINK_END) {
                if (!utf8_pending.empty()) {
                    if (!emit_piece(utf8_pending, in_think)) { client_alive = false; return false; }
                    utf8_pending.clear();
                }
                in_think = false;
                just_exited_think = true;
                return gen_cnt < max_tokens;
            }
            if (in_tool_call && (tid == TekkenTokenizer::ID_THINK || tid == TekkenTokenizer::ID_THINK_END)) {
                return gen_cnt < max_tokens;
            }
            if (!in_think && tools_json.empty() &&
                (tid == TekkenTokenizer::ID_TOOL_CALLS || tid == TekkenTokenizer::ID_ARGS)) {
                return gen_cnt < max_tokens;
            }
            if (!in_think && tid == TekkenTokenizer::ID_TOOL_CALLS) {
                if (!utf8_pending.empty()) {
                    if (in_tool_call) {
                        if (in_tool_args) {
                            if (!append_tool_arg_piece(utf8_pending)) { client_alive = false; return false; }
                        } else {
                            cur_call_name += utf8_pending;
                        }
                    } else if (!feed_visible_piece(utf8_pending)) {
                        return false;
                    }
                    utf8_pending.clear();
                }
                if (!in_tool_call && !flush_stop_pending()) return false;
                const bool had_active_call = in_tool_call && !cur_call_name.empty();
                if (sse_batch_on && !flush_sse_buf()) { client_alive = false; return false; }
                if (!flush_current_tool_call()) { client_alive = false; return false; }
                if (!parallel_tool_calls && (had_active_call || !tool_calls_acc.empty())) {
                    finish_reason = "tool_calls";
                    return false;
                }
                force_injected = true;
                just_exited_think = false;
                in_tool_call = true;
                in_tool_args = false;
                cur_call_started = false;
                cur_call_idx = 0;
                cur_call_id.clear();
                return gen_cnt < max_tokens;
            }
            if (!in_think && in_tool_call && tid == TekkenTokenizer::ID_ARGS) {
                if (!utf8_pending.empty()) {
                    cur_call_name += utf8_pending;
                    utf8_pending.clear();
                }
                in_tool_args = true;
                if (sse_batch_on && !flush_sse_buf()) { client_alive = false; return false; }
                if (!start_streaming_tool_call()) { client_alive = false; return false; }
                return gen_cnt < max_tokens;
            }
            utf8_pending += tok.decode_token(tid, false);
            std::string ready = flush_complete_utf8(utf8_pending);
            if (!ready.empty()) {
                if (in_think) {
                    if (!emit_piece(ready, true)) { client_alive = false; return false; }
                } else if (in_tool_call) {
                    if (in_tool_args) {
                        if (!append_tool_arg_piece(ready)) { client_alive = false; return false; }
                    } else {
                        cur_call_name += ready;
                    }
                } else {
                    if (!feed_visible_piece(ready)) return false;
                }
            }
            return gen_cnt < max_tokens;
        };

        auto need_force_now = [&]() -> bool {
            if (!force_tool_call || force_injected || in_tool_call) return false;
            if (force_tool_name.empty() && next_id == TekkenTokenizer::ID_TOOL_CALLS) return false;
            if (gen_cnt == 0 && (reasoning_effort == "none" || next_id != TekkenTokenizer::ID_THINK)) return true;
            if (just_exited_think && !in_think) return true;
            return false;
        };

        auto inject_forced_tool_prefix = [&]() -> bool {
            force_injected = true;
            just_exited_think = false;
            has_pending_conf = false;
            std::vector<int> fseq;
            fseq.push_back(TekkenTokenizer::ID_TOOL_CALLS);
            if (!force_tool_name.empty()) {
                auto nids = tok.encode_plain(force_tool_name);
                fseq.insert(fseq.end(), nids.begin(), nids.end());
                fseq.push_back(TekkenTokenizer::ID_ARGS);
            }
            for (int ft : fseq) {
                if (!consume_token(ft)) return false;
            }
            if (!eng.forward_tokens(fseq.data(), (int)fseq.size(), temp > 0.0f,
                                    temp > 0.0f ? &logits : nullptr, &next_id, err)) {
                decode_failed = true;
                decode_err = err;
                return false;
            }
            if (temp > 0.0f) {
                next_id = sample_fn(logits, temp, top_p, min_p, top_k, rng);
                if (deepconf_on) { pending_conf = compute_logits_conf(logits, next_id); has_pending_conf = true; }
            }
            return true;
        };

        uint64_t req_mtp_steps = 0, req_single_steps = 0;
        while (client_alive && gen_cnt < max_tokens) {
#ifndef _WIN32
            if (nc_http_stop_flag) {
                stop_hit = true;
                client_alive = false;
                client_gone = true;
                std::fprintf(stderr, "[nc-http] Signal received during generation, aborting request gracefully...\n");
                std::fflush(stderr);
                break;
            }
#endif
            if ((++poll_tick & 15) == 0 && is_client_disconnected(cli)) {
                client_alive = false;
                client_gone = true;
                break;
            }
            if (next_id < 0 || next_id >= tok.vocab_size) {
                decode_failed = true;
                decode_err = "invalid generated token id: " + std::to_string(next_id);
                break;
            }
            if (need_force_now()) {
                if (!inject_forced_tool_prefix()) break;
                if (gen_cnt >= max_tokens) break;
                continue;
            }
            if (deepconf_on && has_pending_conf && next_id != TekkenTokenizer::ID_EOS) {
                dc.push(pending_conf, deepconf_tokens);
            }
            has_pending_conf = false;
            if (!consume_token(next_id)) break;
            if (force_tool_call && !force_injected && just_exited_think && !in_think) {
                if (!eng.forward_tokens(&next_id, 1, false, nullptr, nullptr, err)) {
                    decode_failed = true;
                    decode_err = err;
                    break;
                }
                if (!inject_forced_tool_prefix()) break;
                continue;
            }
            const bool single_step_for_force = force_tool_call && !force_injected && !in_think;
            const int mtp_stop_id = (force_tool_call && !force_injected && in_think) ? TekkenTokenizer::ID_THINK_END : -1;
            if (!single_step_for_force && (pl.mtp_loaded || pl.dflash2_loaded || opts.lookup_min_match > 0)) {
                req_mtp_steps++;
                std::vector<int> step_toks;
                std::vector<NcTokenConf> step_confs;
                const bool ok_step = (temp <= 0.0f)
                    ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err, mtp_stop_id)
                    : eng.step_mtp_sampled(next_id, opts.mtp_depth, {temp, top_p, min_p, top_k}, rng, step_toks, err,
                                           deepconf_on ? &step_confs : nullptr, mtp_stop_id);
                if (!ok_step) {
                    decode_failed = true;
                    decode_err = err.empty() ? "MTP decode step failed" : err;
                    std::fprintf(stderr, "[nc-http] MTP step error: %s\n", decode_err.c_str());
                    std::fflush(stderr);
                    break;
                }
                bool keep_going = true;
                sse_batching = sse_batch_on;
                for (size_t si = 0; si + 1 < step_toks.size() && client_alive; ++si) {
                    if (deepconf_on && si < step_confs.size() && step_toks[si] != TekkenTokenizer::ID_EOS) {
                        dc.push(step_confs[si], deepconf_tokens);
                    }
                    if (!consume_token(step_toks[si])) { keep_going = false; break; }
                }
                sse_batching = false;
                if (sse_batch_on && client_alive && !flush_sse_buf()) { client_alive = false; keep_going = false; }
                if (!keep_going || !client_alive || gen_cnt >= max_tokens) break;
                next_id = step_toks.back();
                if (deepconf_on && step_confs.size() == step_toks.size()) {
                    pending_conf = step_confs.back();
                    has_pending_conf = true;
                }
            } else {
                req_single_steps++;
                if (!eng.forward_tokens(&next_id, 1, temp > 0.0f,
                                        temp > 0.0f ? &logits : nullptr, &next_id, err)) {
                    decode_failed = true;
                    decode_err = err.empty() ? "decode forward_tokens failed" : err;
                    std::fprintf(stderr, "[nc-http] decode error: %s\n", decode_err.c_str());
                    std::fflush(stderr);
                    break;
                }
                if (temp > 0.0f) {
                    next_id = sample_fn(logits, temp, top_p, min_p, top_k, rng);
                    if (deepconf_on) { pending_conf = compute_logits_conf(logits, next_id); has_pending_conf = true; }
                }
            }
        }
        if (decode_failed) {
            log_abort("decode", eng.cur_pos(), (int)prompt_ids.size(), gen_cnt, decode_err);
            eng.reset_state();
            if (client_alive) {
                fail_http(500, "Internal Server Error", "server_error", decode_err);
            }
            nc_close_sock(cli);
            continue;
        }
        if (!client_alive) {
            log_abort("decode", eng.cur_pos(), (int)prompt_ids.size(), gen_cnt);
            if (!no_park && gen_cnt > 0 && eng.cur_pos() >= 16) eng.save_prefix_checkpoint();
            nc_close_sock(cli);
            continue;
        }
        if (client_alive && !hit_stop_seq) {
            if (!utf8_pending.empty()) {
                if (in_think) emit_piece(utf8_pending, true);
                else if (in_tool_call) {
                    if (in_tool_args) {
                        if (sse_batch_on && !flush_sse_buf()) client_alive = false;
                        if (client_alive && !append_tool_arg_piece(utf8_pending)) client_alive = false;
                    } else {
                        cur_call_name += utf8_pending;
                    }
                }
                else feed_visible_piece(utf8_pending);
                utf8_pending.clear();
            }
            if (in_tool_call && sse_batch_on && !flush_sse_buf()) client_alive = false;
            if (in_tool_call && client_alive && !flush_current_tool_call()) client_alive = false;
            if (client_alive && !hit_stop_seq) {
                flush_stop_pending();
            }
        }
        if (!tool_calls_acc.empty() && std::string(finish_reason) == "stop") {
            finish_reason = "tool_calls";
        }

        auto t_tg1 = std::chrono::steady_clock::now();
        if (!no_park && gen_cnt > 0 && eng.cur_pos() >= 16) eng.save_prefix_checkpoint();
        double tg_ms = std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count();
        const int pp_total_n = (int)prompt_ids.size();
        const int pp_n = delta_n;
        const int pred_n = std::max(0, gen_cnt - 1);
        const double pp_tps = (double)pp_n / std::max(pp_ms / 1000.0, 1e-9);
        const double tg_tps = (double)pred_n / std::max(tg_ms / 1000.0, 1e-9);
        const auto& st = eng.stats();
        const double hit_pct = st.total_expert_lookups > 0
            ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
        const double mtp_pct = st.mtp_drafted > 0
            ? (100.0 * (double)st.mtp_accepted / (double)st.mtp_drafted) : 0.0;
        last_pp_ms = pp_ms; last_tg_ms = tg_ms; last_pp_tps = pp_tps; last_tg_tps = tg_tps;
        last_hit_pct = hit_pct; last_mtp_pct = mtp_pct;
        last_pp_n = pp_n; last_pred_n = pred_n; last_cache_n = cache_n;
        last_req_ts = (int64_t)std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        std::ostringstream tail;
        tail << "\"usage\":{\"prompt_tokens\":" << pp_total_n
             << ",\"completion_tokens\":" << gen_cnt
             << ",\"total_tokens\":" << (pp_total_n + gen_cnt)
             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}}"
             << ",\"timings\":{\"cache_n\":" << cache_n << ",\"prompt_n\":" << pp_n
             << ",\"prompt_ms\":" << pp_ms
             << ",\"prompt_per_second\":" << pp_tps
             << ",\"predicted_n\":" << pred_n
             << ",\"predicted_ms\":" << tg_ms
             << ",\"predicted_per_second\":" << tg_tps
             << ",\"vram_hit_pct\":" << hit_pct
             << ",\"mtp_accept_pct\":" << mtp_pct << "}";
        if (deepconf_on) {
            tail << ",\"deepconf\":";
            dc.dump_summary(tail);
        }

        if (stream) {
            if (client_alive) {
                std::ostringstream fin;
                fin << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    << created_ts << ",\"model\":\"" << json_escape(model_id)
                    << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}],"
                    << tail.str() << "}\n\ndata: [DONE]\n\n";
                send_str(cli, fin.str());
            }
        } else {
            std::ostringstream body;
            body << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"created\":"
                 << created_ts << ",\"model\":\"" << json_escape(model_id)
                 << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
            if (content_acc.empty() && !tool_calls_acc.empty()) {
                body << "null";
            } else {
                body << "\"" << json_escape(content_acc) << "\"";
            }
            if (!reasoning_acc.empty()) {
                body << ",\"reasoning_content\":\"" << json_escape(reasoning_acc) << "\"";
            }
            if (!tool_calls_acc.empty()) {
                body << ",\"tool_calls\":[";
                for (size_t i = 0; i < tool_calls_acc.size(); ++i) {
                    if (i > 0) body << ',';
                    body << "{\"id\":\"" << json_escape(tool_calls_acc[i].id)
                         << "\",\"type\":\"function\",\"function\":{\"name\":\""
                         << json_escape(tool_calls_acc[i].name) << "\",\"arguments\":\""
                         << json_escape(tool_calls_acc[i].arguments) << "\"}}";
                }
                body << "]";
            }
            body << "},\"finish_reason\":\"" << finish_reason << "\"}]," << tail.str() << "}";
            send_json_response(cli, 200, "OK", body.str(), cors_hdrs);
        }

        std::fprintf(stderr,
            "[nc-http] #%llu %s pp=%d (%.1f tok/s) tg=%d (%.2f tok/s) hit=%.1f%% mtp=%.1f%% (m=%llu s=%llu) finish=%s\n",
            (unsigned long long)req_counter, stream ? "SSE" : "JSON",
            pp_n, pp_tps, gen_cnt, tg_tps, hit_pct, mtp_pct,
            (unsigned long long)req_mtp_steps, (unsigned long long)req_single_steps, finish_reason);
        static const bool log_tree_stats = [] {
            const char* v = std::getenv("STRATA_NC_TREE_STATS");
            return v ? (std::atoi(v) != 0) : false;
        }();
        if (log_tree_stats && st.tree_steps > 0) {
            const double inv = 1.0 / (double)st.tree_steps;
            std::fprintf(stderr,
                "[nc-tree] steps=%llu avg_T=%.2f avg_acc=%.2f b2=%.1f%% r3=%.1f%% sam_root=%.1f%% sam_br=%.1f%%\n",
                (unsigned long long)st.tree_steps,
                (double)st.tree_nodes_sum * inv,
                (double)st.tree_acc_sum * inv,
                100.0 * (double)st.tree_b2_steps * inv,
                100.0 * (double)st.tree_r3_steps * inv,
                100.0 * (double)st.tree_sam_root_steps * inv,
                100.0 * (double)st.tree_sam_br_steps * inv);
        }
        std::fflush(stderr);
        nc_close_sock(cli);
    }

    nc_close_sock(srv);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

} // namespace strata::nemochonk
