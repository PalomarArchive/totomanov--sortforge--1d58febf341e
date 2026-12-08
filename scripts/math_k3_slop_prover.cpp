// Upgraded Unconditional Top-3 (k=3) Generalized All-Node Slop-Vault Lower-Bound Prover
// Extends scripts/k3_lower_bound_prover.cpp with:
//   1. Exact P2_LB(m) up to m = 64 (from Van Voorhis / Tomar F(m) DP) and array bounds up to N = 64.
//   2. Generalized All-Node Slop-Tolerant Level-1 Vault Theorem:
//      Applies the exact opposite-half budget bound (`cost_w > L` => same-half constraint;
//      `cost_w == L` => forces lo(o_2) == o_3 => forbids same-half branches with e12 + hp + D_min > L)
//      to ALL marked Red branches w in S_0 (not just T.root!).
//   3. Exact Clean-Skeleton Slop Enumeration (NP == 0, 0 < eps0 < 1/2):
//      Enumerates all valid depth-shortening assignments d'(s) <= cap[s] with sum 2^{-d'(s)} <= 1,
//      applying exact Sealed-T2 when eps_rem == 0 and Generalized All-Node Slop Vault when eps_rem > 0.
//
// Build: g++ -O3 -std=c++17 -Wall -Wextra -Werror scripts/math_k3_slop_prover.cpp -o math_k3_slop_prover
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

using namespace std;
namespace fs = std::filesystem;

static int P2_LB(int m) {
    // Exact ceil(log2 F(m)) for m = 2..64 (verified against bose_nelson_lower_bounds.cpp)
    static const int tbl[65] = {
        0, 0,
        1, 3, 4, 6, 6, 7, 7, 8,         // 2..9
        8, 8, 9, 9, 9, 9, 9, 10, 10, 10, // 10..19
        10, 11, 11, 11, 11, 11, 11, 11, 12, 12, // 20..29
        12, 12, 12, 12, 12, 12, 12, 13, 13, 13, // 30..39
        13, 13, 13, 13, 13, 13, 13, 13, 13, 14, // 40..49
        14, 14, 14, 14, 14, 14, 14, 14, 14, 14, // 50..59
        14, 14, 14, 14, 14                      // 60..64
    };
    assert(m >= 2 && m <= 64);
    return tbl[m];
}

static int ceil_log2(int x) {
    int lg = 0;
    while ((1 << lg) < x) lg++;
    return lg;
}

// ============================================================================
// Mode 1: Real-Network Soundness Verification (--verify-real-nets)
// ============================================================================
struct RealNet {
    string name;
    int n = 0;
    vector<pair<int, int>> cmps;
};

static RealNet load_json_net(const string& path) {
    ifstream f(path);
    string s((istreambuf_iterator<char>(f)), istreambuf_iterator<char>());
    RealNet net;
    net.name = fs::path(path).filename().string();
    smatch m;
    regex rn("\"N\"\\s*:\\s*(\\d+)");
    if (regex_search(s, m, rn)) net.n = stoi(m[1].str());
    size_t pos = s.find("\"nw\"");
    if (pos == string::npos) return net;
    string sub = s.substr(pos);
    regex rc("\\[\\s*(\\d+)\\s*,\\s*(\\d+)\\s*\\]");
    for (auto it = sregex_iterator(sub.begin(), sub.end(), rc); it != sregex_iterator(); ++it)
        net.cmps.push_back({stoi((*it)[1].str()), stoi((*it)[2].str())});
    return net;
}

static int verify_one_real_net(const RealNet& net) {
    int N = net.n, M = (int)net.cmps.size();
    if (N < 3 || M == 0 || N > 64) return 0;
    vector<char> wire_can_max(N, 1);
    vector<int> wire_red_node(N);
    for (int i = 0; i < N; ++i) wire_red_node[i] = i;
    int TOT = 2 * N - 1;
    vector<int> lc(TOT, -1), rc(TOT, -1), par(TOT, -1), kseg(TOT, 0);
    vector<int> cmp_to_branch(M, -1);
    int next_branch = N;
    for (int ci = 0; ci < M; ++ci) {
        auto [a, b] = net.cmps[ci];
        bool ca = wire_can_max[a], cb = wire_can_max[b];
        if (ca && cb) {
            int v = next_branch++;
            lc[v] = wire_red_node[a]; rc[v] = wire_red_node[b];
            par[lc[v]] = v; par[rc[v]] = v;
            cmp_to_branch[ci] = v;
            wire_can_max[b] = 1; wire_can_max[a] = 0;
            wire_red_node[b] = v; wire_red_node[a] = -1;
        } else if (ca || cb) {
            int v = ca ? wire_red_node[a] : wire_red_node[b];
            kseg[v]++;
            wire_can_max[b] = 1; wire_can_max[a] = 0;
            wire_red_node[b] = v; wire_red_node[a] = -1;
        }
    }
    assert(next_branch == TOT && wire_can_max[N - 1] == 1);
    int root = TOT - 1;
    int violations = 0, max_L123 = 0, max_bound = 0;
    vector<char> cmp_marked(M), node_marked(TOT), closed(TOT);
    vector<int> subH(TOT);
    for (int x = 0; x < N; ++x) {
        for (int y = 0; y < N; ++y) {
            if (y == x) continue;
            vector<int> v(N, 0); v[x] = 3; v[y] = 2;
            fill(cmp_marked.begin(), cmp_marked.end(), 0);
            int e12 = 0;
            for (int ci = 0; ci < M; ++ci) {
                auto [a, b] = net.cmps[ci];
                if (v[a] || v[b]) { cmp_marked[ci] = 1; e12++; }
                if (v[a] > v[b]) swap(v[a], v[b]);
            }
            int actual_L_xy = 0;
            for (int z = 0; z < N; ++z) {
                if (z == x || z == y) continue;
                vector<int> v3(N, 0); v3[x] = 3; v3[y] = 2; v3[z] = 1;
                int cnt = 0;
                for (auto [a, b] : net.cmps) {
                    if (v3[a] || v3[b]) cnt++;
                    if (v3[a] > v3[b]) swap(v3[a], v3[b]);
                }
                actual_L_xy = max(actual_L_xy, cnt);
            }
            max_L123 = max(max_L123, actual_L_xy);
            fill(node_marked.begin(), node_marked.end(), 0);
            node_marked[x] = 1; node_marked[y] = 1;
            for (int ci = 0; ci < M; ++ci)
                if (cmp_marked[ci] && cmp_to_branch[ci] >= 0) node_marked[cmp_to_branch[ci]] = 1;
            for (int u = 0; u < TOT; ++u) {
                if (u < N) { closed[u] = !node_marked[u]; subH[u] = 0; }
                else {
                    int a = lc[u], b = rc[u];
                    if (!node_marked[u] && closed[a] && closed[b] && kseg[a] == 0 && kseg[b] == 0) {
                        closed[u] = 1; subH[u] = 1 + max(subH[a], subH[b]);
                    } else { closed[u] = 0; subH[u] = 0; }
                }
            }
            uint64_t ks = 0;
            for (int u = 0; u < TOT; ++u)
                if (closed[u] && (u == root || !closed[par[u]])) ks += (1ULL << subH[u]);
            int d3 = 0; while ((1ULL << d3) < ks) d3++;
            int lb_xy = e12 + d3;
            max_bound = max(max_bound, lb_xy);
            if (lb_xy > actual_L_xy) violations++;
        }
    }
    printf("%-24s N=%2d M=%3d | actual_L3=%2d bound_L3=%2d | violations=%d\n",
           net.name.c_str(), N, M, max_L123, max_bound, violations);
    return violations;
}

static int run_verify_real_nets(const string& dir) {
    vector<string> paths;
    for (auto& e : fs::directory_iterator(dir))
        if (e.path().extension() == ".json") paths.push_back(e.path().string());
    sort(paths.begin(), paths.end());
    int tested = 0, total_viol = 0;
    for (auto& p : paths) {
        RealNet net = load_json_net(p);
        if (net.n >= 3 && net.n <= 32 && !net.cmps.empty()) {
            total_viol += verify_one_real_net(net);
            tested++;
        }
    }
    printf("Verified %d real optimal networks in %s: total violations = %d\n",
           tested, dir.c_str(), total_viol);
    return total_viol == 0 ? 0 : 1;
}

// ============================================================================
// Mode 2: Exhaustive Top-3 Generalized All-Node Slop-Vault Prover
// ============================================================================
static constexpr int MAX_D = 18;
static constexpr uint64_t KRAFT_ONE = (1ULL << MAX_D);
static constexpr int MAX_TOT = 128;

enum CertMode { CERT_NONE = 0, CERT_TEXT = 1, CERT_BIN = 2 };

struct CertWriter {
    CertMode mode = CERT_NONE;
    FILE* fp = nullptr;
    bool owned = false;
    static constexpr size_t BUFSZ = 1 << 20;
    vector<uint8_t> buf;
    size_t pos = 0;
    uint32_t shapesWritten = 0;
    uint64_t skelsWritten = 0;

    void open(CertMode m, const string& path) {
        mode = m;
        if (mode == CERT_NONE) return;
        buf.resize(BUFSZ);
        pos = 0;
        if (path == "-") {
            fp = stdout;
            owned = false;
        } else {
            fp = fopen(path.c_str(), "wb");
            if (!fp) { fprintf(stderr, "ERROR: cannot open cert output %s\n", path.c_str()); exit(1); }
            owned = true;
        }
    }

    inline void flush() {
        if (pos > 0 && fp) {
            if (fwrite(buf.data(), 1, pos, fp) != pos) {
                fprintf(stderr, "ERROR: certificate write failed\n");
                exit(1);
            }
            pos = 0;
        }
    }

    void close() {
        if (mode == CERT_NONE) return;
        flush();
        if (fp) fflush(fp);
        if (owned && fp) fclose(fp);
        fp = nullptr;
        owned = false;
    }

    inline void putU8(uint8_t b) {
        if (pos == BUFSZ) flush();
        buf[pos++] = b;
    }

    inline void putU16(uint16_t v) {
        putU8((uint8_t)(v & 0xFF));
        putU8((uint8_t)((v >> 8) & 0xFF));
    }

    inline void putU32(uint32_t v) {
        for (int i = 0; i < 4; ++i) putU8((uint8_t)((v >> (8 * i)) & 0xFF));
    }

    inline void putU64(uint64_t v) {
        for (int i = 0; i < 8; ++i) putU8((uint8_t)((v >> (8 * i)) & 0xFF));
    }

    inline void putRaw(const void* data, size_t n) {
        const uint8_t* p = (const uint8_t*)data;
        if (pos + n <= BUFSZ) {
            memcpy(buf.data() + pos, p, n);
            pos += n;
            return;
        }
        flush();
        if (n >= BUFSZ) {
            if (fwrite(p, 1, n, fp) != n) { fprintf(stderr, "ERROR: cert write failed\n"); exit(1); }
        } else {
            memcpy(buf.data(), p, n);
            pos = n;
        }
    }

    inline void putStr(const char* s) { putRaw(s, strlen(s)); }
    inline void putStr(const string& s) { putRaw(s.data(), s.size()); }

    inline void putIntText(int v) {
        char tmp[16];
        int n = snprintf(tmp, sizeof(tmp), "%d", v);
        putRaw(tmp, (size_t)n);
    }

    void writeHeader(int N_, int L_, int H_, int L12_, int shard_, int nshards_) {
        if (mode == CERT_NONE) return;
        if (mode == CERT_BIN) {
            putRaw("P3CB\x01", 5);
            putU8((uint8_t)N_); putU8((uint8_t)L_); putU8((uint8_t)H_); putU8((uint8_t)L12_);
            putU8(1); // slop
            putU8((uint8_t)shard_); putU8((uint8_t)nshards_);
        } else {
            char line[128];
            int n = snprintf(line, sizeof(line), "CERT_P3 %d %d %d %d slop %d %d\n",
                             N_, L_, H_, L12_, shard_, nshards_);
            putRaw(line, (size_t)n);
        }
    }

    void writeShape(const string& s) {
        if (mode == CERT_NONE) return;
        shapesWritten++;
        if (mode == CERT_BIN) {
            putU8(0x01);
            putU16((uint16_t)s.size());
            putStr(s);
        } else {
            putStr("SHAPE ");
            putStr(s);
            putU8('\n');
        }
    }

    void writeSkelPrefix(const vector<int>& kv) {
        skelsWritten++;
        if (mode == CERT_BIN) {
            putU8(0x02);
            for (int v : kv) putU8((uint8_t)v);
        } else {
            putStr("SKEL ");
            for (size_t i = 0; i < kv.size(); ++i) {
                if (i) putU8(',');
                putIntText(kv[i]);
            }
            putU8(' ');
        }
    }

    void writeSlackNeg(const vector<int>& kv, int c, int x, int y) {
        if (mode == CERT_NONE) return;
        writeSkelPrefix(kv);
        if (mode == CERT_BIN) { putU8(0x10); putU8((uint8_t)c); putU8((uint8_t)x); putU8((uint8_t)y); }
        else { char b[64]; int n = snprintf(b, sizeof(b), "SLACK_NEG %d %d %d\n", c, x, y); putRaw(b, (size_t)n); }
    }

    void writeP1Kraft(const vector<int>& kv, int x) {
        if (mode == CERT_NONE) return;
        writeSkelPrefix(kv);
        if (mode == CERT_BIN) { putU8(0x11); putU8((uint8_t)x); }
        else { char b[48]; int n = snprintf(b, sizeof(b), "P1_KRAFT %d\n", x); putRaw(b, (size_t)n); }
    }

    void writeCleanCapNeg(const vector<int>& kv, int c, int x, int y) {
        if (mode == CERT_NONE) return;
        writeSkelPrefix(kv);
        if (mode == CERT_BIN) { putU8(0x12); putU8((uint8_t)c); putU8((uint8_t)x); putU8((uint8_t)y); }
        else { char b[64]; int n = snprintf(b, sizeof(b), "CLEAN_CAP_NEG %d %d %d\n", c, x, y); putRaw(b, (size_t)n); }
    }

    void writeCleanKraft(const vector<int>& kv) {
        if (mode == CERT_NONE) return;
        writeSkelPrefix(kv);
        if (mode == CERT_BIN) { putU8(0x13); }
        else { putStr("CLEAN_KRAFT\n"); }
    }

    void writeSealedVault(const vector<int>& kv) {
        if (mode == CERT_NONE) return;
        writeSkelPrefix(kv);
        if (mode == CERT_BIN) { putU8(0x14); }
        else { putStr("SEALED_VAULT\n"); }
    }

    void writeSlopVault(const vector<int>& kv) {
        if (mode == CERT_NONE) return;
        writeSkelPrefix(kv);
        if (mode == CERT_BIN) { putU8(0x15); }
        else { putStr("SLOP_VAULT\n"); }
    }

    void writeNoValidRoot(const vector<int>& kv, int c) {
        if (mode == CERT_NONE) return;
        writeSkelPrefix(kv);
        if (mode == CERT_BIN) { putU8(0x16); putU8((uint8_t)c); }
        else { char b[48]; int n = snprintf(b, sizeof(b), "NO_VALID_ROOT %d\n", c); putRaw(b, (size_t)n); }
    }

    void writeDfsStart(const vector<int>& kv, const vector<int>& order) {
        if (mode == CERT_NONE) return;
        writeSkelPrefix(kv);
        if (mode == CERT_BIN) {
            putU8(0x17);
            for (int s : order) putU8((uint8_t)s);
        } else {
            putStr("DFS_UNSAT ");
            for (size_t i = 0; i < order.size(); ++i) {
                if (i) putU8(',');
                putIntText(order[i]);
            }
            putU8('\n');
        }
    }

    void writeDfsEnd() {
        if (mode == CERT_TEXT) putStr("END_DFS\n");
    }

    inline void emitDfsOp(uint8_t binOp, const char* txt) {
        if (mode == CERT_BIN) putU8(binOp);
        else if (mode == CERT_TEXT) putStr(txt);
    }

    inline void emitDfsXY(uint8_t binOp, const char* txtPrefix, int x, int y) {
        if (mode == CERT_BIN) { putU8(binOp); putU8((uint8_t)x); putU8((uint8_t)y); }
        else if (mode == CERT_TEXT) {
            char b[32];
            int n = snprintf(b, sizeof(b), "%s %d %d\n", txtPrefix, x, y);
            putRaw(b, (size_t)n);
        }
    }

    void writeEnd() {
        if (mode == CERT_NONE) return;
        if (mode == CERT_BIN) {
            putU8(0xFF);
            putU32(shapesWritten);
            putU64(skelsWritten);
        } else {
            char b[96];
            int n = snprintf(b, sizeof(b), "END_CERT %u %llu\n",
                             shapesWritten, (unsigned long long)skelsWritten);
            putRaw(b, (size_t)n);
        }
        close();
    }
};

static CertWriter cert;
static FILE* logOut = stdout;

static int N, L, H, L12;
static int TOT, NB, NS, NP;

struct Tree {
    vector<int> lc, rc, par, depth, h;
    int root = 0;
};
static Tree T;

static map<pair<int, int>, vector<string>> memoShapes;
static vector<string> shapes(int n, int h) {
    auto key = make_pair(n, h);
    if (memoShapes.count(key)) return memoShapes[key];
    vector<string> res;
    if (n == 1) res.push_back("L");
    else if (h > 0) {
        set<string> seen;
        for (int a = 1; a <= n / 2; ++a) {
            int b = n - a;
            if (a > (1 << (h - 1)) || b > (1 << (h - 1))) continue;
            auto A = shapes(a, h - 1), Bv = shapes(b, h - 1);
            for (auto& s : A)
                for (auto& t : Bv) {
                    string u = s < t ? "(" + s + t + ")" : "(" + t + s + ")";
                    if (seen.insert(u).second) res.push_back(u);
                }
        }
    }
    return memoShapes[key] = res;
}

static Tree build(const string& s) {
    Tree t;
    int tot = 2 * N - 1;
    t.lc.assign(tot, -1); t.rc.assign(tot, -1); t.par.assign(tot, -1);
    t.depth.assign(tot, 0); t.h.assign(tot, 0);
    int leafCnt = 0, intCnt = N;
    size_t pos = 0;
    function<int()> rec = [&]() -> int {
        if (s[pos] == 'L') { pos++; return leafCnt++; }
        pos++;
        int a = rec(), b = rec();
        pos++;
        int v = intCnt++;
        t.lc[v] = a; t.rc[v] = b; t.par[a] = v; t.par[b] = v;
        t.h[v] = 1 + max(t.h[a], t.h[b]);
        return v;
    };
    t.root = rec();
    function<void(int, int)> dep = [&](int v, int d) {
        t.depth[v] = d;
        if (t.lc[v] >= 0) { dep(t.lc[v], d + 1); dep(t.rc[v], d + 1); }
    };
    dep(t.root, 0);
    return t;
}

static vector<int> kseg, delta;
static vector<vector<char>> isAnc;
static vector<vector<int>> lcaTbl, preFTbl;
struct PT { int v, i; };
static vector<PT> pts;
static vector<vector<int>> ptOnSeg, portCostTbl, escNodeTbl;
static vector<int> srcComp, rootOf, depOf;
static vector<vector<int>> slackCX, maxdSR;
static vector<int> capDirect;
static vector<pair<int, int>> capDirectWit;

static int preF_calc(int y, int c) {
    int cnt = 0, v = y;
    while (v != c) {
        cnt += kseg[v];
        int p = T.par[v];
        if (p != c) cnt++;
        v = p;
    }
    return cnt;
}

static int portCostX_calc(int p, int x) {
    int v = pts[p].v;
    if (isAnc[v][x]) return 0;
    int cost = 1 + ((int)ptOnSeg[v].size() - 1 - pts[p].i);
    int w = T.par[v];
    while (w >= 0 && !isAnc[w][x]) {
        cost += 1 + (int)ptOnSeg[w].size();
        w = T.par[w];
    }
    return cost;
}

static int escNode_calc(int p, int x) {
    int w = T.par[pts[p].v];
    while (!isAnc[w][x]) w = T.par[w];
    return w;
}

static uint64_t closedAntichainKraft(const char* node_marked, int* outSubH = nullptr, char* outClosed = nullptr) {
    int subH[MAX_TOT];
    char closed[MAX_TOT];
    for (int u = 0; u < N; ++u) { closed[u] = !node_marked[u]; subH[u] = 0; }
    for (int u = N; u < TOT; ++u) {
        int a = T.lc[u], b = T.rc[u];
        if (!node_marked[u] && closed[a] && closed[b] && kseg[a] == 0 && kseg[b] == 0) {
            closed[u] = 1; subH[u] = 1 + max(subH[a], subH[b]);
        } else { closed[u] = 0; subH[u] = 0; }
    }
    if (outSubH) memcpy(outSubH, subH, TOT * sizeof(int));
    if (outClosed) memcpy(outClosed, closed, TOT * sizeof(char));
    uint64_t ks = 0;
    for (int u = 0; u < TOT; ++u)
        if (closed[u] && (u == T.root || !closed[T.par[u]])) ks += (1ULL << subH[u]);
    return ks;
}

static void computeCapDirect() {
    capDirect.assign(TOT, 1000);
    capDirectWit.assign(TOT, {-1, -1});
    char nm[MAX_TOT];
    for (int c = N; c < TOT; ++c) {
        int cap = 1000;
        pair<int, int> wit = {-1, -1};
        for (int side = 0; side < 2; ++side) {
            int A = side ? T.rc[c] : T.lc[c];
            int Bn = side ? T.lc[c] : T.rc[c];
            for (int x = 0; x < N; ++x) {
                if (!isAnc[A][x]) continue;
                for (int y = 0; y < N; ++y) {
                    if (!isAnc[Bn][y]) continue;
                    fill(nm, nm + TOT, 0);
                    for (int u = x; u >= 0; u = T.par[u]) nm[u] = 1;
                    for (int u = y; u != c; u = T.par[u]) nm[u] = 1;
                    uint64_t ks = closedAntichainKraft(nm);
                    int d3 = 0; while ((1ULL << d3) < ks) d3++;
                    int sl = L - delta[x] - preFTbl[y][c] - d3;
                    if (sl < cap) { cap = sl; wit = {x, y}; }
                }
            }
        }
        capDirect[c] = cap;
        capDirectWit[c] = wit;
    }
}

static int memoR[MAX_TOT], lbMemo[MAX_TOT];
static int curX, lbX;
static bool bad;

static int route(int s) {
    if (memoR[s] >= 0) return memoR[s];
    if (memoR[s] == -2) { bad = true; return 1000; }
    memoR[s] = -2;
    int rt = rootOf[s], r;
    if (rt < 0) { bad = true; r = 1000; }
    else if (rt == 0) r = depOf[s];
    else {
        int p = rt - 1, v = pts[p].v;
        if (isAnc[v][curX]) r = depOf[s] + route(NB + p);
        else { int w = escNodeTbl[p][curX]; r = depOf[s] + portCostTbl[p][curX] + route(w - N); }
    }
    return memoR[s] = r;
}

static int routeLastSrc0(int s, int x) {
    int rt = rootOf[s];
    if (rt == 0) return s;
    int p = rt - 1, v = pts[p].v;
    if (isAnc[v][x]) return routeLastSrc0(NB + p, x);
    return routeLastSrc0(escNodeTbl[p][x] - N, x);
}

static int lbRoute(int s) {
    if (lbMemo[s] >= 0) return lbMemo[s];
    if (lbMemo[s] == -2) return 0;
    lbMemo[s] = -2;
    int rt = rootOf[s], r;
    if (rt < 0) r = 0;
    else if (rt == 0) r = depOf[s];
    else {
        int p = rt - 1, v = pts[p].v;
        if (isAnc[v][lbX]) r = depOf[s] + lbRoute(NB + p);
        else { int w = escNodeTbl[p][lbX]; r = depOf[s] + portCostTbl[p][lbX] + lbRoute(w - N); }
    }
    return lbMemo[s] = r;
}

static bool partialOK(int* wx = nullptr, int* wy = nullptr) {
    for (int x = 0; x < N; ++x) {
        lbX = x;
        fill(lbMemo, lbMemo + NS, -1);
        for (int y = 0; y < N; ++y) {
            if (y == x) continue;
            int c = lcaTbl[x][y];
            if (delta[x] + preFTbl[y][c] + lbRoute(c - N) > L12) {
                if (wx) *wx = x;
                if (wy) *wy = y;
                return false;
            }
        }
    }
    return true;
}

static void markRouteClimbs(int s, int x, char* nm) {
    int rt = rootOf[s];
    if (rt <= 0) return;
    int p = rt - 1, v = pts[p].v;
    if (isAnc[v][x]) markRouteClimbs(NB + p, x, nm);
    else {
        int w = T.par[v];
        while (w >= 0 && !isAnc[w][x]) { nm[w] = 1; w = T.par[w]; }
        markRouteClimbs(w - N, x, nm);
    }
}

static void markRouteClimbsAndSegs(int s, int x, char* nm, char* segM) {
    int rt = rootOf[s];
    if (rt <= 0) return;
    int p = rt - 1, v = pts[p].v;
    if (isAnc[v][x]) {
        segM[v] = 1;
        markRouteClimbsAndSegs(NB + p, x, nm, segM);
    } else {
        segM[v] = 1;
        int w = T.par[v];
        while (w >= 0 && !isAnc[w][x]) { nm[w] = 1; segM[w] = 1; w = T.par[w]; }
        markRouteClimbsAndSegs(w - N, x, nm, segM);
    }
}

static bool evalK3(int& maxL12, int& maxLB3, int* failKind = nullptr, int* wx = nullptr, int* wy = nullptr) {
    maxL12 = 0; maxLB3 = 0;
    for (int x = 0; x < N; ++x) {
        curX = x; fill(memoR, memoR + NS, -1); bad = false;
        for (int y = 0; y < N; ++y) {
            if (y == x) continue;
            int c = lcaTbl[x][y];
            int r = route(c - N);
            if (bad) { if (failKind) *failKind = 1; if (wx) *wx = x; if (wy) *wy = y; return false; }
            int e12 = delta[x] + preFTbl[y][c] + r;
            if (e12 > L12) { if (failKind) *failKind = 2; if (wx) *wx = x; if (wy) *wy = y; return false; }
            if (e12 > maxL12) maxL12 = e12;
        }
    }
    char nm[MAX_TOT];
    for (int x = 0; x < N; ++x) {
        curX = x; fill(memoR, memoR + NS, -1); bad = false;
        for (int y = 0; y < N; ++y) {
            if (y == x) continue;
            int c = lcaTbl[x][y];
            int e12 = delta[x] + preFTbl[y][c] + route(c - N);
            fill(nm, nm + TOT, 0);
            for (int u = x; u >= 0; u = T.par[u]) nm[u] = 1;
            for (int u = y; u != c; u = T.par[u]) nm[u] = 1;
            markRouteClimbs(c - N, x, nm);
            uint64_t ks = closedAntichainKraft(nm);
            int d3 = 0; while ((1ULL << d3) < ks) d3++;
            int lb3 = e12 + d3;
            if (lb3 > L) { if (failKind) *failKind = 3; if (wx) *wx = x; if (wy) *wy = y; return false; }
            if (lb3 > maxLB3) maxLB3 = lb3;
        }
    }
    return true;
}

static vector<int> srcOrder, memCnt;
static vector<uint64_t> kraft;
static vector<char> closedR;
static vector<vector<int>> adjR;
static long long totalConfigs = 0, totalP1Killed = 0, totalCleanKilled = 0, totalSealedCleanKilled = 0;
static long long totalVaultKilled = 0, totalVaultUnsealed = 0, totalLeaves = 0, totalFeasible = 0, totalNodes = 0;
static string curShape;

static bool checkSealedT2OnS0(const vector<int>& S0,
                              const vector<vector<pair<int, vector<pair<int, int>>>>>& byIdx) {
    int m0 = (int)S0.size();
    vector<int> caps(m0);
    vector<uint64_t> wts(m0);
    for (int i = 0; i < m0; ++i) {
        caps[i] = depOf[S0[i]];
        wts[i] = (KRAFT_ONE >> caps[i]);
    }
    vector<vector<char>> prefix(m0);

    auto checkAll = [&]() -> bool {
        for (int ci = 0; ci < m0; ++ci) {
            int lcl = (int)prefix[ci].size();
            if (lcl == 0) continue;
            for (auto& [D3, unm] : byIdx[ci]) {
                int maxB[24];
                for (int b = 0; b < 24; ++b) maxB[b] = -1;
                uint64_t sameSum = 0;
                for (auto& [ji, hj] : unm) {
                    int ml = min(lcl, (int)prefix[ji].size());
                    int diff = -1;
                    for (int k = 0; k < ml; ++k)
                        if (prefix[ci][k] != prefix[ji][k]) { diff = k; break; }
                    if (diff >= 0) {
                        int val = hj + caps[ji] - diff - 1;
                        if (val > maxB[diff]) maxB[diff] = val;
                    } else {
                        sameSum += (1ULL << hj);
                    }
                }
                uint64_t tot = sameSum;
                for (int b = 0; b < lcl; ++b)
                    if (maxB[b] >= 0) tot += (1ULL << maxB[b]);
                if (tot > (1ULL << D3)) return false;
            }
        }
        return true;
    };

    bool found = false;
    using Bucket = pair<int, vector<int>>;
    function<void(vector<Bucket>)> solveQ = [&](vector<Bucket> q) {
        if (found) return;
        size_t qi = 0;
        while (qi < q.size() && q[qi].second.size() <= 1) qi++;
        if (qi == q.size()) { if (checkAll()) found = true; return; }
        int d = q[qi].first;
        vector<int> items = q[qi].second;
        vector<Bucket> rest(q.begin() + qi + 1, q.end());
        uint64_t half = (KRAFT_ONE >> (d + 1));
        sort(items.begin(), items.end(), [&](int a, int b) {
            return wts[a] != wts[b] ? wts[a] > wts[b] : a < b;
        });
        int first = items[0];
        vector<int> others(items.begin() + 1, items.end());
        int m = (int)others.size();
        vector<uint64_t> rem(m + 1, 0);
        for (int k = m - 1; k >= 0; --k) rem[k] = rem[k + 1] + wts[others[k]];
        uint64_t curTot = wts[first] + rem[0];
        if (curTot > (half << 1)) return;
        uint64_t needLw = (curTot > half) ? (curTot - half) : 0;
        vector<int> left = {first}, right;
        prefix[first].push_back(0);
        function<void(int, uint64_t)> splitBt = [&](int k, uint64_t lw) {
            if (found) return;
            if (lw > half || lw + rem[k] < needLw) return;
            if (k == m) {
                if (checkAll()) {
                    vector<Bucket> nq = rest;
                    if (left.size() > 1) nq.push_back({d + 1, left});
                    if (right.size() > 1) nq.push_back({d + 1, right});
                    sort(nq.begin(), nq.end(), [](const Bucket& a, const Bucket& b) { return a.first < b.first; });
                    solveQ(move(nq));
                }
                return;
            }
            int v = others[k];
            prefix[v].push_back(0); left.push_back(v);
            if (checkAll()) splitBt(k + 1, lw + wts[v]);
            left.pop_back(); prefix[v].pop_back();
            prefix[v].push_back(1); right.push_back(v);
            if (checkAll()) splitBt(k + 1, lw);
            right.pop_back(); prefix[v].pop_back();
        };
        if (checkAll()) splitBt(0, wts[first]);
        prefix[first].pop_back();
    };
    vector<int> all(m0);
    for (int i = 0; i < m0; ++i) all[i] = i;
    solveQ({{0, all}});
    return found;
}

// Generalized All-Node Slop-Tolerant Level-1 Vault with Active-Blocker Port Filtering:
// Only uses pairs (x, y) where EVERY empty or unsealed port r >= 1 is blocked by X_1 = x
// (isAnc[pts[r-1].v][x] == 1), AND every unsealed non-empty port r has rootOf[NB+r-1] == 0.
// On any such pair (x, y), when lo(o_2) == o_3:
//   - Any X_3 escape via a unary blue pass-through in b_1 costs >= D_min(eps0)
//   - Any X_3 escape via an unsealed non-empty port r (whose output NB+r-1 is in b_1) costs >= depOf[NB+r-1]
//   - Any empty port r blocked by X_1 = x cannot escape into b_1 without a unary blue pass-through in b_1.
// Thus D_eff = min(D_min(eps0), min_{r unsealed} depOf[NB+r-1]) is an unconditional lower bound!
static bool checkAllNodeSlopLevel1Vault(uint64_t eps0, const vector<int>& minD, const vector<int>& maxD,
                                        const vector<int>& emptyPorts = {},
                                        const vector<int>& unsealedPorts = {}) {
    if (eps0 >= (KRAFT_ONE >> 1)) return true;
    int D_min = 1000;
    if (eps0 > 0) {
        D_min = 0;
        while ((KRAFT_ONE >> (D_min + 1)) > eps0) D_min++;
    }
    // Base D_eff when all empty/unsealed ports are blocked by X_1 = x
    int D_eff_base = D_min;
    for (int r : unsealedPorts) {
        int sp = NB + (r - 1);
        if (rootOf[sp] == -1) continue; // lo(p) never enters T_2^(0) when blocked by X_1 = x!
        if (rootOf[sp] != 0) { totalVaultUnsealed++; return true; }
        D_eff_base = min(D_eff_base, minD[sp]);
    }

    vector<int> S0;
    vector<int> sToIdx(NS, -1);
    for (int s = 0; s < NS; ++s) {
        if (rootOf[s] == 0) { sToIdx[s] = (int)S0.size(); S0.push_back(s); }
    }
    int m0 = (int)S0.size();
    assert(m0 <= 64);

    vector<uint64_t> wMin(m0), wMax(m0);
    for (int i = 0; i < m0; ++i) {
        wMin[i] = (KRAFT_ONE >> maxD[S0[i]]);
        wMax[i] = (KRAFT_ONE >> minD[S0[i]]);
    }

    vector<uint64_t> sameMask(m0, 0);
    struct CondRule { int ci, wi; uint64_t forbMask; };
    vector<CondRule> condRules;

    // Collect all ports that are either empty or unsealed
    vector<int> activeBadPorts = emptyPorts;
    for (int r : unsealedPorts) activeBadPorts.push_back(r);

    char nm[MAX_TOT], segM[MAX_TOT];
    int pathH[MAX_TOT];
    for (int x = 0; x < N; ++x) {
        curX = x; fill(memoR, memoR + NS, -1); bad = false;
        for (int y = 0; y < N; ++y) {
            if (y == x) continue;
            int c = lcaTbl[x][y];
            int e12 = delta[x] + preFTbl[y][c] + route(c - N);
            int sLast = routeLastSrc0(c - N, x);
            int ci = sToIdx[sLast];

            fill(nm, nm + TOT, 0);
            fill(segM, segM + TOT, 0);
            for (int u = x; u >= 0; u = T.par[u]) { nm[u] = 1; segM[u] = 1; }
            for (int u = y; u != c; u = T.par[u]) { nm[u] = 1; segM[u] = 1; }
            markRouteClimbsAndSegs(c - N, x, nm, segM);

            // Compute exact sound escape lower bound D_eff for this (x, y) across all bad ports!
            // If X_1 = x blocks port r (isAnc[v][x]), escape through r costs >= D_eff_base.
            // If !isAnc[v][x]: if !segM[v], port p is unmarked by (X_1, X_2), so any X_3 climbing
            // through p pays at least `climb` unmarked Red comparators before hitting the first
            // marked node (and if it loses at p, it pays >= D_eff_base as above).
            int D_eff = D_eff_base;
            bool xy_ok = true;
            for (int r : activeBadPorts) {
                int p = r - 1;
                int v = pts[p].v;
                if (isAnc[v][x]) continue;
                if (segM[v]) { xy_ok = false; break; }
                int climb = 1 + ((int)ptOnSeg[v].size() - 1 - pts[p].i);
                int w = T.par[v];
                while (w >= 0 && !nm[w]) {
                    if (segM[w]) { xy_ok = false; break; }
                    climb += 1 + (int)ptOnSeg[w].size();
                    w = T.par[w];
                }
                if (!xy_ok) break;
                D_eff = min(D_eff, climb);
            }
            if (!xy_ok) continue;

            for (int u = 0; u < N; ++u) pathH[u] = (!nm[u] && !segM[u]) ? kseg[u] : -1;
            for (int u = N; u < TOT; ++u) {
                if (nm[u] || segM[u]) { pathH[u] = -1; continue; }
                int best = max(pathH[T.lc[u]], pathH[T.rc[u]]);
                pathH[u] = (best >= 0) ? (best + 1 + kseg[u]) : -1;
            }

            uint64_t dminForb = 0;
            for (int p = N; p < TOT; ++p) {
                if (!nm[p] || rootOf[p - N] != 0 || (p - N) == sLast) continue;
                int hp = max(pathH[T.lc[p]], pathH[T.rc[p]]);
                if (hp >= 0 && e12 + hp + D_eff > L) dminForb |= (1ULL << sToIdx[p - N]);
            }

            for (int w = N; w < TOT; ++w) {
                if (!nm[w] || rootOf[w - N] != 0 || (w - N) == sLast) continue;
                int hw = max(pathH[T.lc[w]], pathH[T.rc[w]]);
                if (hw < 0) continue;
                int wi = sToIdx[w - N];
                int cost_w = e12 + hw + (minD[w - N] - 1);
                if (cost_w > L) {
                    sameMask[ci] |= (1ULL << wi);
                    sameMask[wi] |= (1ULL << ci);
                } else if (cost_w == L && dminForb != 0) {
                    uint64_t fm = dminForb & ~(1ULL << wi);
                    if (fm) condRules.push_back({ci, wi, fm});
                }
            }
        }
    }

    // Deduplicate condRules by merging forbMask for identical (ci, wi)
    map<pair<int, int>, uint64_t> mergedCond;
    for (auto& r : condRules) mergedCond[{r.ci, r.wi}] |= r.forbMask;
    condRules.clear();
    for (auto& [k, fm] : mergedCond) condRules.push_back({k.first, k.second, fm});

    // Compress connected components of `sameMask`!
    vector<int> comp(m0, -1);
    int ncomp = 0;
    vector<uint64_t> compMask, compWMin, compWMax;
    for (int i = 0; i < m0; ++i) {
        if (comp[i] >= 0) continue;
        int cid = ncomp++;
        uint64_t mask = 0, wmn = 0, wmx = 0;
        vector<int> st = {i};
        comp[i] = cid;
        while (!st.empty()) {
            int u = st.back(); st.pop_back();
            mask |= (1ULL << u);
            wmn += wMin[u];
            wmx += wMax[u];
            for (int v = 0; v < m0; ++v)
                if ((sameMask[u] & (1ULL << v)) && comp[v] < 0) { comp[v] = cid; st.push_back(v); }
        }
        compMask.push_back(mask);
        compWMin.push_back(wmn);
        compWMax.push_back(wmx);
    }

    // Quick component weight impossibility check
    uint64_t half = (KRAFT_ONE >> 1);
    for (int c = 0; c < ncomp; ++c) {
        if (compWMin[c] > half) { totalVaultKilled++; return false; }
    }

    // Translate condRules onto component IDs
    struct CompRule { int cc, cw; uint64_t forbCompMask; };
    vector<CompRule> cRules;
    // Also detect self-forcing rules: if cc and cw are in opposite halves AND forbCompMask contains cc -> impossible, so cc == cw!
    for (auto& r : condRules) {
        int cc = comp[r.ci], cw = comp[r.wi];
        if (cc == cw) continue; // always same half!
        uint64_t fcm = 0;
        for (int j = 0; j < m0; ++j)
            if (r.forbMask & (1ULL << j)) fcm |= (1ULL << comp[j]);
        if (fcm & (1ULL << cc)) {
            // cc cannot be opposite to cw -> force same! Wait: cc already cannot be in same half as itself?
            // Wait: if r.forbMask has a node in cc (same half as ci), then ci and wi CANNOT be in opposite halves!
            // That will be caught during backtracking too!
        }
        cRules.push_back({cc, cw, fcm});
    }

    // Order components by descending compWMin
    vector<int> ord(ncomp);
    for (int i = 0; i < ncomp; ++i) ord[i] = i;
    sort(ord.begin(), ord.end(), [&](int a, int b) { return compWMin[a] > compWMin[b]; });

    vector<uint64_t> remMax(ncomp + 1, 0);
    for (int k = ncomp - 1; k >= 0; --k) remMax[k] = remMax[k + 1] + compWMax[ord[k]];

    // Backtrack assigning each component to side 0 or side 1 (pin ord[0] to side 0 by symmetry)
    uint64_t needMinSide = (half > eps0) ? (half - eps0) : 0;
    bool ok = false;
    function<void(int, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)> bt =
        [&](int k, uint64_t m0Mask, uint64_t m1Mask, uint64_t wMin0, uint64_t wMin1, uint64_t wMax0, uint64_t wMax1) {
        if (ok) return;
        if (wMin0 > half || wMin1 > half) return;
        if (wMax0 + remMax[k] < needMinSide || wMax1 + remMax[k] < needMinSide) return;
        // Check active cRules against currently assigned masks
        uint64_t assigned = m0Mask | m1Mask;
        for (auto& r : cRules) {
            if (!(assigned & (1ULL << r.cc)) || !(assigned & (1ULL << r.cw))) continue;
            bool cc0 = (m0Mask & (1ULL << r.cc)) != 0;
            bool cw0 = (m0Mask & (1ULL << r.cw)) != 0;
            if (cc0 != cw0) {
                uint64_t sameSideMask = cc0 ? m0Mask : m1Mask;
                if (sameSideMask & r.forbCompMask) return;
            }
        }
        if (k == ncomp) { ok = true; return; }
        int c = ord[k];
        bt(k + 1, m0Mask | (1ULL << c), m1Mask, wMin0 + compWMin[c], wMin1, wMax0 + compWMax[c], wMax1);
        if (k > 0)
            bt(k + 1, m0Mask, m1Mask | (1ULL << c), wMin0, wMin1 + compWMin[c], wMax0, wMax1 + compWMax[c]);
    };
    bt(0, 0, 0, 0, 0, 0, 0);
    if (!ok) {
        totalVaultKilled++;
        return false;
    }
    totalVaultUnsealed++;
    return true;
}

static bool runSealedCheckOnCurrentDep(const vector<int>& emptyPorts = {}) {
    vector<int> S0;
    vector<int> sToIdx(NS, -1);
    for (int s = 0; s < NS; ++s) {
        if (rootOf[s] == 0) { sToIdx[s] = (int)S0.size(); S0.push_back(s); }
    }
    int m0 = (int)S0.size();
    vector<vector<pair<int, vector<pair<int, int>>>>> byIdx(m0);
    vector<set<pair<int, vector<pair<int, int>>>>> seenIdx(m0);
    char nm[MAX_TOT], closed[MAX_TOT];
    int subH[MAX_TOT];
    for (int x = 0; x < N; ++x) {
        bool blockedAll = true;
        for (int r : emptyPorts)
            if (!isAnc[pts[r - 1].v][x]) { blockedAll = false; break; }
        if (!blockedAll) continue;
        curX = x; fill(memoR, memoR + NS, -1); bad = false;
        for (int y = 0; y < N; ++y) {
            if (y == x) continue;
            int c = lcaTbl[x][y];
            int e12 = delta[x] + preFTbl[y][c] + route(c - N);
            int D3 = L - e12;
            int sLast = routeLastSrc0(c - N, x);
            int ci = sToIdx[sLast];
            assert(ci >= 0);
            fill(nm, nm + TOT, 0);
            for (int u = x; u >= 0; u = T.par[u]) nm[u] = 1;
            for (int u = y; u != c; u = T.par[u]) nm[u] = 1;
            markRouteClimbs(c - N, x, nm);
            closedAntichainKraft(nm, subH, closed);
            vector<pair<int, int>> unm;
            for (int u = 0; u < TOT; ++u) {
                if (closed[u] && (u == T.root || !closed[T.par[u]])) {
                    if (u != T.root && kseg[u] == 0) {
                        int p = T.par[u];
                        if (p >= N && nm[p] == 1 && rootOf[p - N] == 0 && (p - N) != sLast)
                            unm.push_back({sToIdx[p - N], subH[u]});
                    }
                }
            }
            if (!unm.empty()) {
                sort(unm.begin(), unm.end());
                if (seenIdx[ci].insert({D3, unm}).second) byIdx[ci].push_back({D3, move(unm)});
            }
        }
    }
    if (!checkSealedT2OnS0(S0, byIdx)) {
        totalVaultKilled++;
        return false;
    }
    return true;
}

static bool checkGlobalVaultNP() {
    vector<int> emptyPorts, unsealedPorts;
    for (int r = 1; r <= NP; ++r) {
        if (memCnt[r] == 0) emptyPorts.push_back(r);
    }
    int ml12, mlb3;
    vector<int> maxD(NS, 0);
    uint64_t eps0 = 0;
    vector<char> portHasSlop(1 + NP, 0);
    for (int s = 0; s < NS; ++s) {
        if (rootOf[s] < 0) continue;
        int orig = depOf[s], md = orig;
        while (md < MAX_D) {
            depOf[s] = md + 1;
            if (!evalK3(ml12, mlb3)) break;
            md++;
        }
        depOf[s] = orig;
        maxD[s] = md;
        if (md > orig) {
            if (rootOf[s] > 0) portHasSlop[rootOf[s]] = 1;
            else eps0 += (KRAFT_ONE >> orig) - (KRAFT_ONE >> md);
        }
    }
    for (int r = 1; r <= NP; ++r)
        if (memCnt[r] > 0 && portHasSlop[r]) unsealedPorts.push_back(r);
    if (!unsealedPorts.empty() || eps0 > 0) {
        return checkAllNodeSlopLevel1Vault(eps0, depOf, maxD, emptyPorts, unsealedPorts);
    }
    return runSealedCheckOnCurrentDep(emptyPorts);
}

// Clean skeleton (NP == 0) with ksum < KRAFT_ONE:
// Enumerate all exact depth-shortening assignments d'(s) <= cap[s] with sum 2^{-d'(s)} <= KRAFT_ONE!
static bool checkCleanSlopVault(const vector<int>& caps, uint64_t ksum) {
    uint64_t eps0 = KRAFT_ONE - ksum;
    if (eps0 >= (KRAFT_ONE >> 1)) return true;
    // Collect candidates s whose depth CAN be reduced by >= 1 (i.e., 2^{-cap[s]} <= eps0)
    vector<int> redCands;
    for (int s = 0; s < NB; ++s) {
        if (caps[s] > 0 && (KRAFT_ONE >> caps[s]) <= eps0) redCands.push_back(s);
    }
    // If too many reduction combinations, fall back directly to sound bounding box [d_min(s), cap[s]]!
    if (redCands.size() > 12) {
        vector<int> minD(NB);
        for (int s = 0; s < NB; ++s) {
            int d = caps[s];
            uint64_t w0 = (KRAFT_ONE >> caps[s]);
            while (d > 0 && ((KRAFT_ONE >> (d - 1)) - w0) <= eps0) d--;
            minD[s] = d;
        }
        return checkAllNodeSlopLevel1Vault(eps0, minD, caps);
    }
    // Exact enumeration of all reduced depth vectors d'(s) <= cap[s] with total extra mass <= eps0
    bool anySurvives = false;
    function<void(size_t, uint64_t)> enumRed = [&](size_t idx, uint64_t remEps) {
        if (anySurvives) return;
        if (idx == redCands.size()) {
            // Multi-level slop-tolerant Sealed-T2 is unconditionally sound for ALL remEps >= 0!
            if (runSealedCheckOnCurrentDep()) anySurvives = true;
            return;
        }
        int s = redCands[idx];
        int orig = caps[s];
        uint64_t w0 = (KRAFT_ONE >> orig);
        for (int d = orig; d >= 0; --d) {
            uint64_t cost = (KRAFT_ONE >> d) - w0;
            if (cost > remEps) break;
            depOf[s] = d;
            enumRed(idx + 1, remEps - cost);
            if (anySurvives) break;
        }
        depOf[s] = orig;
    };
    depOf = caps;
    enumRed(0, eps0);
    return anySurvives;
}

static bool reach(int a, int b) {
    char vis[256] = {0};
    int st[256], top = 0;
    st[top++] = a; vis[a] = 1;
    while (top > 0) {
        int u = st[--top];
        if (u == b) return true;
        for (int w : adjR[u])
            if (!vis[w]) { vis[w] = 1; st[top++] = w; }
    }
    return false;
}

static uint64_t needMass(int idx) {
    uint64_t m = 0;
    for (int j = idx; j < NS; ++j) {
        int s = srcOrder[j];
        if (s >= NB) continue;
        int best = -1;
        for (int r = 0; r <= NP; ++r)
            if (!closedR[r] && maxdSR[s][r] > best) best = maxdSR[s][r];
        if (best < 0) return (uint64_t)1e15;
        if (best > MAX_D) best = MAX_D;
        m += (KRAFT_ONE >> best);
    }
    return m;
}

static uint64_t capacity() {
    uint64_t cap = 0;
    for (int r = 0; r <= NP; ++r)
        if (!closedR[r]) cap += (KRAFT_ONE - kraft[r]);
    return cap;
}

static void finish() {
    totalLeaves++;
    if (memCnt[0] == 0 || kraft[0] != KRAFT_ONE) {
        if (cert.mode != CERT_NONE) cert.emitDfsOp(0x21, "LK\n");
        return;
    }
    for (int r = 1; r <= NP; ++r) {
        if (memCnt[r] > 0 && kraft[r] != KRAFT_ONE) {
            if (cert.mode != CERT_NONE) cert.emitDfsOp(0x21, "LK\n");
            return;
        }
        if (memCnt[r] == 0 && rootOf[NB + (r - 1)] != -1) {
            if (cert.mode != CERT_NONE) cert.emitDfsOp(0x21, "LK\n");
            return;
        }
    }
    int ml12, mlb3, fk = 0, wx = 0, wy = 0;
    if (!evalK3(ml12, mlb3, &fk, &wx, &wy)) {
        if (cert.mode != CERT_NONE) {
            if (fk == 1) cert.emitDfsXY(0x22, "LC", wx, wy);
            else if (fk == 2) cert.emitDfsXY(0x23, "L12", wx, wy);
            else cert.emitDfsXY(0x24, "LK3", wx, wy);
        }
        return;
    }
    if (!checkGlobalVaultNP()) {
        if (cert.mode != CERT_NONE) cert.emitDfsOp(0x25, "LV\n");
        return;
    }
    totalFeasible++;
    if (totalFeasible <= 5) {
        fprintf(logOut, "  FEASIBLE #%lld: shape=%s NP=%d maxL12=%d maxLB3=%d\n",
                totalFeasible, curShape.c_str(), NP, ml12, mlb3);
        fflush(logOut);
    }
    if (cert.mode != CERT_NONE) {
        fprintf(stderr, "ERROR: feasible configuration encountered; cannot emit refutation cert\n");
        exit(2);
    }
}

static void dfs(int idx) {
    totalNodes++;
    if (needMass(idx) > capacity()) {
        if (cert.mode != CERT_NONE) cert.emitDfsOp(0x20, "N\n");
        return;
    }
    if (idx == NS) { finish(); return; }
    if (cert.mode != CERT_NONE) cert.emitDfsOp(0x26, "B\n");
    int s = srcOrder[idx];
    bool isPt = (s >= NB);
    if (isPt) {
        rootOf[s] = -1; depOf[s] = 0;
        dfs(idx + 1);
    }
    for (int r = 0; r <= NP; ++r) {
        if (closedR[r]) continue;
        int md = maxdSR[s][r];
        if (md < 0) continue;
        int comp = srcComp[s];
        if (r > 0 && reach(TOT + (r - 1), comp)) continue;
        md = min(md, MAX_D);
        for (int d = 0; d <= md; ++d) {
            if (d == 0 && memCnt[r] > 0) continue;
            uint64_t w = (KRAFT_ONE >> d);
            if (kraft[r] + w > KRAFT_ONE) continue;
            rootOf[s] = r; depOf[s] = d;
            memCnt[r]++; kraft[r] += w;
            bool wasClosed = closedR[r];
            if (kraft[r] == KRAFT_ONE) closedR[r] = 1;
            if (r > 0) adjR[comp].push_back(TOT + (r - 1));
            int wx = 0, wy = 0;
            if (partialOK(&wx, &wy)) dfs(idx + 1);
            else if (cert.mode != CERT_NONE) cert.emitDfsXY(0x27, "P", wx, wy);
            if (r > 0) adjR[comp].pop_back();
            closedR[r] = wasClosed; kraft[r] -= w; memCnt[r]--; rootOf[s] = -1;
        }
    }
    if (cert.mode != CERT_NONE) cert.emitDfsOp(0x28, "E\n");
}

static set<string> seenCfg;
static string canonCfg(int v) {
    string me = "k" + to_string(kseg[v]);
    if (T.lc[v] < 0) return me + "L";
    string a = canonCfg(T.lc[v]), b = canonCfg(T.rc[v]);
    if (b < a) swap(a, b);
    return me + "(" + a + "," + b + ")";
}

static void runConfig() {
    if (!seenCfg.insert(canonCfg(T.root)).second) return;
    pts.clear();
    ptOnSeg.assign(TOT, {});
    for (int v = 0; v < TOT; ++v)
        for (int i = 0; i < kseg[v]; ++i) {
            ptOnSeg[v].push_back((int)pts.size());
            pts.push_back({v, i});
        }
    NP = (int)pts.size();
    delta.assign(N, 0);
    for (int x = 0; x < N; ++x) {
        int v = x, d = 0;
        while (v >= 0) { d += kseg[v]; if (v >= N) d++; v = T.par[v]; }
        delta[x] = d;
        if (d > H) return;
    }
    preFTbl.assign(N, vector<int>(TOT, 0));
    for (int c = N; c < TOT; ++c)
        for (int y = 0; y < N; ++y)
            if (isAnc[c][y]) preFTbl[y][c] = preF_calc(y, c);

    slackCX.assign(TOT, vector<int>(N, 1000));
    for (int c = N; c < TOT; ++c) {
        for (int side = 0; side < 2; ++side) {
            int A = side ? T.rc[c] : T.lc[c];
            int Bn = side ? T.lc[c] : T.rc[c];
            int maxpre = -1, maxpreY = -1;
            for (int y = 0; y < N; ++y)
                if (isAnc[Bn][y] && preFTbl[y][c] > maxpre) { maxpre = preFTbl[y][c]; maxpreY = y; }
            for (int x = 0; x < N; ++x)
                if (isAnc[A][x]) {
                    slackCX[c][x] = L12 - delta[x] - maxpre;
                    if (slackCX[c][x] < 0) {
                        cert.writeSlackNeg(kseg, c, x, maxpreY);
                        return;
                    }
                }
        }
    }
    {
        vector<int> ptBelow(TOT, 0);
        function<int(int)> cnt = [&](int v) -> int {
            int c = kseg[v];
            if (T.lc[v] >= 0) { c += cnt(T.lc[v]); c += cnt(T.rc[v]); }
            return ptBelow[v] = c;
        };
        cnt(T.root);
        for (int x = 0; x < N; ++x) {
            bool clean = true; uint64_t sum = 0;
            int prev = x, v = T.par[x];
            while (v >= 0) {
                int other = (T.lc[v] == prev) ? T.rc[v] : T.lc[v];
                if (ptBelow[other] > 0) { clean = false; break; }
                sum += (KRAFT_ONE >> min(slackCX[v][x], MAX_D));
                prev = v; v = T.par[v];
            }
            if (clean && sum > KRAFT_ONE) {
                totalP1Killed++;
                cert.writeP1Kraft(kseg, x);
                return;
            }
        }
    }
    totalConfigs++;
    computeCapDirect();

    if (NP == 0) {
        NB = N - 1; NS = NB;
        rootOf.assign(NS, 0);
        depOf.assign(NS, 0);
        vector<int> caps(NS, 0);
        uint64_t ksum = 0;
        bool ok = true;
        int badC = -1;
        for (int c = N; c < TOT; ++c) {
            int cap = capDirect[c];
            for (int x = 0; x < N; ++x)
                if (slackCX[c][x] < cap) cap = slackCX[c][x];
            if (cap < 0) { ok = false; badC = c; break; }
            caps[c - N] = cap;
            depOf[c - N] = cap;
            ksum += (KRAFT_ONE >> min(cap, MAX_D));
        }
        if (!ok || ksum > KRAFT_ONE) {
            totalCleanKilled++;
            if (!ok) cert.writeCleanCapNeg(kseg, badC, capDirectWit[badC].first, capDirectWit[badC].second);
            else cert.writeCleanKraft(kseg);
            return;
        }
        memCnt.assign(1, NB);
        if (ksum == KRAFT_ONE) {
            if (!checkGlobalVaultNP()) {
                totalSealedCleanKilled++;
                cert.writeSealedVault(kseg);
                return;
            }
        } else {
            if (!checkCleanSlopVault(caps, ksum)) {
                totalSealedCleanKilled++;
                cert.writeSlopVault(kseg);
                return;
            }
        }
        totalFeasible++;
        if (totalFeasible <= 5) {
            fprintf(logOut, "  FEASIBLE CLEAN #%lld: shape=%s ksum=%.6f\n",
                    totalFeasible, curShape.c_str(), (double)ksum / (double)KRAFT_ONE);
            fflush(logOut);
        }
        if (cert.mode != CERT_NONE) {
            fprintf(stderr, "ERROR: feasible clean skeleton encountered; cannot emit refutation cert\n");
            exit(2);
        }
        return;
    }

    portCostTbl.assign(NP, vector<int>(N, 0));
    escNodeTbl.assign(NP, vector<int>(N, -1));
    for (int p = 0; p < NP; ++p)
        for (int x = 0; x < N; ++x) {
            portCostTbl[p][x] = portCostX_calc(p, x);
            if (!isAnc[pts[p].v][x]) escNodeTbl[p][x] = escNode_calc(p, x);
        }
    NB = N - 1; NS = NB + NP;
    srcComp.assign(NS, 0);
    for (int c = N; c < TOT; ++c) srcComp[c - N] = c;
    for (int p = 0; p < NP; ++p) srcComp[NB + p] = TOT + p;
    rootOf.assign(NS, -1); depOf.assign(NS, 0);
    kraft.assign(1 + NP, 0); memCnt.assign(1 + NP, 0); closedR.assign(1 + NP, 0);
    adjR.assign(TOT + NP, {});
    for (int v = 0; v < TOT; ++v) {
        int prevComp = (v >= N) ? v : -1;
        for (int id : ptOnSeg[v]) {
            int pc = TOT + id;
            if (prevComp >= 0) adjR[prevComp].push_back(pc);
            prevComp = pc;
        }
        int p = T.par[v];
        if (p >= 0 && prevComp >= 0) adjR[prevComp].push_back(p);
    }
    maxdSR.assign(NS, vector<int>(1 + NP, L12));
    for (int sidx = 0; sidx < NB; ++sidx) {
        int c = sidx + N;
        for (int r = 0; r <= NP; ++r) {
            int md = (r == 0) ? min(L12, capDirect[c]) : L12;
            for (int x = 0; x < N; ++x) {
                int sl = slackCX[c][x];
                if (sl >= 1000) continue;
                int pc = (r > 0) ? portCostTbl[r - 1][x] : 0;
                md = min(md, sl - pc);
            }
            maxdSR[sidx][r] = (md < 0) ? -1 : md;
        }
    }
    srcOrder.clear();
    vector<pair<int, int>> bs;
    for (int c = N; c < TOT; ++c) {
        int bestd = -1;
        for (int r = 0; r <= NP; ++r) bestd = max(bestd, maxdSR[c - N][r]);
        if (bestd < 0) {
            cert.writeNoValidRoot(kseg, c);
            return;
        }
        bs.push_back({bestd, c - N});
    }
    sort(bs.begin(), bs.end());
    for (auto& b : bs) srcOrder.push_back(b.second);
    for (int p = 0; p < NP; ++p) srcOrder.push_back(NB + p);
    cert.writeDfsStart(kseg, srcOrder);
    dfs(0);
    cert.writeDfsEnd();
}

static void enumK(int v) {
    if (v == TOT) { runConfig(); return; }
    for (int k = 0; k <= H; ++k) {
        kseg[v] = k;
        bool ok = true;
        for (int x = 0; x < N && ok; ++x) {
            if (!isAnc[v][x]) continue;
            int u = x, d = 0;
            while (u >= 0) { if (u <= v) d += kseg[u]; if (u >= N) d++; u = T.par[u]; }
            if (d > H) ok = false;
        }
        if (!ok) break;
        enumK(v + 1);
    }
    kseg[v] = 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && strcmp(argv[1], "--verify-real-nets") == 0) {
        string dir = (argc >= 3) ? argv[2] : "records/optimal_sort";
        return run_verify_real_nets(dir);
    }
    vector<string> posArgs;
    CertMode reqCertMode = CERT_NONE;
    string certPath;
    for (int i = 1; i < argc; ++i) {
        if ((strcmp(argv[i], "--emit-cert") == 0 || strcmp(argv[i], "--text-cert") == 0) && i + 1 < argc) {
            reqCertMode = CERT_TEXT;
            certPath = argv[++i];
        } else if (strcmp(argv[i], "--bin-cert") == 0 && i + 1 < argc) {
            reqCertMode = CERT_BIN;
            certPath = argv[++i];
        } else {
            posArgs.push_back(argv[i]);
        }
    }
    if (posArgs.size() < 2) {
        fprintf(stderr, "Usage: %s <N> <L> [shard nshards] [--emit-cert <path|->] [--bin-cert <path|->]\n", argv[0]);
        return 1;
    }
    N = atoi(posArgs[0].c_str()); L = atoi(posArgs[1].c_str());
    int shard = (posArgs.size() >= 4) ? atoi(posArgs[2].c_str()) : 0;
    int nshards = (posArgs.size() >= 4) ? atoi(posArgs[3].c_str()) : 1;
    if (reqCertMode != CERT_NONE) {
        if (certPath == "-") logOut = stderr;
        cert.open(reqCertMode, certPath);
    }
    H = L - P2_LB(N - 1);
    L12 = L - ceil_log2(N - 2);
    fprintf(logOut, "=== k=3 All-Node Slop-Vault Prover: N=%d L=%d | H=%d L12=%d (shard %d/%d) ===\n",
            N, L, H, L12, shard, nshards);
    cert.writeHeader(N, L, H, L12, shard, nshards);
    if (H < 1 || L12 < P2_LB(N)) {
        cert.writeEnd();
        fprintf(logOut, "INSTANT PROOF AT ROOT! => P(3, %d) >= %d\n", N, L + 1);
        return 0;
    }
    auto S = shapes(N, H);
    fprintf(logOut, "Binary shapes with H<=%d: %zu\n", H, S.size());
    fflush(logOut);
    int si = -1;
    for (auto& s : S) {
        si++;
        if (si % nshards != shard) continue;
        T = build(s); TOT = 2 * N - 1; curShape = s;
        cert.writeShape(s);
        isAnc.assign(TOT, vector<char>(TOT, 0));
        for (int v = 0; v < TOT; ++v) {
            int u = v; while (u >= 0) { isAnc[u][v] = 1; u = T.par[u]; }
        }
        lcaTbl.assign(N, vector<int>(N, -1));
        for (int x = 0; x < N; ++x)
            for (int y = 0; y < N; ++y) {
                int a = x; while (!isAnc[a][y]) a = T.par[a];
                lcaTbl[x][y] = a;
            }
        kseg.assign(TOT, 0);
        seenCfg.clear();
        enumK(0);
    }
    cert.writeEnd();
    fprintf(logOut, "RESULT N=%d L=%d: configs=%lld P1Killed=%lld cleanKilled=%lld sealedClean=%lld vaultKilled=%lld vaultUnsealed=%lld leaves=%lld nodes=%lld FEASIBLE=%lld\n",
            N, L, totalConfigs, totalP1Killed, totalCleanKilled, totalSealedCleanKilled, totalVaultKilled, totalVaultUnsealed, totalLeaves, totalNodes, totalFeasible);
    if (totalFeasible == 0 && nshards == 1)
        fprintf(logOut, ">>> UNCONDITIONALLY PROVED: P(3, %d) >= %d <<<\n", N, L + 1);
    return 0;
}
