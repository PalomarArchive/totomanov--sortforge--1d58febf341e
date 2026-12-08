// Independent, Self-Contained Proof-Certificate Verifier for Unconditional P(3, N) Lower Bounds
//
// Independently checks both human-readable text certificates (`CERT_P3 ...`) and high-speed
// streaming binary certificates (`P3CB\x01...`) emitted by:
//   - scripts/k3_lower_bound_prover.cpp   (mode = zero_slop)
//   - scripts/math_k3_slop_prover.cpp     (mode = slop)
//
// Guarantees verified from first principles (zero trust in solver heuristics or enumeration):
//   1. Parameter soundness: H = L - P2_LB(N - 1), L12 = L - ceil_log2(N - 2).
//   2. 100% Skeleton Coverage: Independently enumerates ALL unordered rooted full binary trees
//      of N leaves and height <= H (filtered by shard % nshards) and ALL valid kseg assignments
//      with delta[x] <= H modulo tree isomorphism; rejects if even ONE canonical skeleton is
//      missing, duplicated, or out of shard.
//   3. Per-Skeleton Refutation Soundness: Independently recomputes delta, preF, slackCX,
//      closedAntichainKraft, capDirect, portCost, escNode, maxdSR, and Red DAG edges, then
//      verifies every refutation witness (SLACK_NEG, P1_KRAFT, CLEAN_CAP_NEG, CLEAN_KRAFT,
//      SEALED_VAULT, SLOP_VAULT, NO_VALID_ROOT, and full DFS_UNSAT finite proof trees).
//
// Build:
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror scripts/verify_p3_cert.cpp -o verify_p3_cert
//
// Usage:
//   ./verify_p3_cert <cert_path | ->

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace std;

// ============================================================================
// Constants & Wire Opcodes
// ============================================================================

static constexpr int MAX_N = 64;
static constexpr int MAX_TOT = 128;

enum CertMode : uint8_t { MODE_ZERO_SLOP = 0, MODE_SLOP = 1 };

enum BinOp : uint8_t {
    OP_SHAPE = 0x01,
    OP_SKEL = 0x02,
    OP_END = 0xFF,

    REF_SLACK_NEG = 0x10,
    REF_P1_KRAFT = 0x11,
    REF_CLEAN_CAP_NEG = 0x12,
    REF_CLEAN_KRAFT = 0x13,
    REF_SEALED_VAULT = 0x14,
    REF_SLOP_VAULT = 0x15,
    REF_NO_VALID_ROOT = 0x16,
    REF_DFS_UNSAT = 0x17,

    DFS_NEED = 0x20,
    DFS_LEAF_KRAFT = 0x21,
    DFS_LEAF_CYCLE = 0x22,
    DFS_LEAF_L12 = 0x23,
    DFS_LEAF_K3 = 0x24,
    DFS_LEAF_VAULT = 0x25,
    DFS_BRANCH = 0x26,
    DFS_PARTIAL_L12 = 0x27,
    DFS_BRANCH_END = 0x28
};

// Exact unconditionally proven P(2, m) = ceil(log2 F(m)) for m = 2..64
// (Tomar 2026 Theorem 1.2; P(2, 19) >= 10 also kernel-verified in proofs/TripleKraft.lean)
static int p2LowerBound(int m) {
    static const int tbl[65] = {
        0, 0,
        1, 3, 4, 6, 6, 7, 7, 8,                 // 2..9
        8, 8, 9, 9, 9, 9, 9, 10, 10, 10,        // 10..19
        10, 11, 11, 11, 11, 11, 11, 11, 12, 12, // 20..29
        12, 12, 12, 12, 12, 12, 12, 13, 13, 13, // 30..39
        13, 13, 13, 13, 13, 13, 13, 13, 13, 14, // 40..49
        14, 14, 14, 14, 14, 14, 14, 14, 14, 14, // 50..59
        14, 14, 14, 14, 14                      // 60..64
    };
    if (m < 2 || m > 64) throw runtime_error("P2_LB out of range: " + to_string(m));
    return tbl[m];
}

static int ceilLog2(uint64_t x) {
    int lg = 0;
    while ((1ULL << lg) < x) lg++;
    return lg;
}

[[noreturn]] static void fail(const string& msg) {
    fprintf(stderr, "CERT REJECTED: %s\n", msg.c_str());
    exit(1);
}

// ============================================================================
// Fast Buffered Reader (Auto-Detects Text vs Binary)
// ============================================================================

struct FastReader {
    FILE* fp = nullptr;
    bool owned = false;
    bool isBinary = false;
    static constexpr size_t BUFSZ = 1 << 20;
    vector<uint8_t> buf;
    size_t pos = 0, len = 0;
    uint64_t bytesRead = 0;

    explicit FastReader(const string& path) : buf(BUFSZ) {
        if (path == "-") {
            fp = stdin;
            owned = false;
        } else {
            fp = fopen(path.c_str(), "rb");
            if (!fp) fail("Cannot open certificate file: " + path);
            owned = true;
        }
        refill();
        if (len < 5) fail("Certificate too short (< 5 bytes)");
        if (memcmp(buf.data(), "P3CB\x01", 5) == 0) {
            isBinary = true;
            pos = 5;
        } else if (memcmp(buf.data(), "CERT_", 5) == 0) {
            isBinary = false;
            pos = 0;
        } else {
            fail("Unrecognized certificate header magic");
        }
    }

    ~FastReader() {
        if (owned && fp) fclose(fp);
    }

    inline bool refill() {
        pos = 0;
        len = fread(buf.data(), 1, BUFSZ, fp);
        bytesRead += len;
        return len > 0;
    }

    inline bool eof() {
        return pos == len && !refill();
    }

    inline uint8_t getU8() {
        if (pos == len && !refill()) fail("Unexpected EOF in binary stream");
        return buf[pos++];
    }

    inline uint16_t getU16() {
        uint16_t lo = getU8();
        uint16_t hi = getU8();
        return (uint16_t)(lo | (hi << 8));
    }

    inline uint32_t getU32() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= ((uint32_t)getU8() << (8 * i));
        return v;
    }

    inline uint64_t getU64() {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= ((uint64_t)getU8() << (8 * i));
        return v;
    }

    string getString(size_t n) {
        string s(n, '\0');
        for (size_t i = 0; i < n; ++i) s[i] = (char)getU8();
        return s;
    }

    // Text token reader
    bool nextTok(string& out) {
        out.clear();
        while (true) {
            if (pos == len && !refill()) return false;
            uint8_t c = buf[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                pos++;
            } else if (c == '#') {
                // Skip comment line
                while (true) {
                    if (pos == len && !refill()) return false;
                    if (buf[pos++] == '\n') break;
                }
            } else {
                break;
            }
        }
        while (true) {
            if (pos == len && !refill()) break;
            uint8_t c = buf[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') break;
            out.push_back((char)c);
            pos++;
        }
        return true;
    }

    string reqTok(const char* ctx) {
        string t;
        if (!nextTok(t)) fail(string("Unexpected EOF expecting ") + ctx);
        return t;
    }

    int reqInt(const char* ctx) {
        string t = reqTok(ctx);
        try {
            size_t idx = 0;
            int v = stoi(t, &idx);
            if (idx != t.size()) fail("Non-integer token '" + t + "' for " + ctx);
            return v;
        } catch (...) {
            fail("Invalid integer '" + t + "' for " + ctx);
        }
    }

    uint64_t reqU64(const char* ctx) {
        string t = reqTok(ctx);
        try {
            size_t idx = 0;
            uint64_t v = stoull(t, &idx);
            if (idx != t.size()) fail("Non-uint64 token '" + t + "' for " + ctx);
            return v;
        } catch (...) {
            fail("Invalid uint64 '" + t + "' for " + ctx);
        }
    }

    vector<int> parseCsvInts(const string& s, int expectedLen, const char* ctx) {
        vector<int> res;
        size_t i = 0;
        while (i < s.size()) {
            size_t j = s.find(',', i);
            string part = (j == string::npos) ? s.substr(i) : s.substr(i, j - i);
            if (part.empty()) fail(string("Empty CSV entry in ") + ctx);
            size_t idx = 0;
            int v = stoi(part, &idx);
            if (idx != part.size()) fail("Bad CSV int '" + part + "' in " + ctx);
            res.push_back(v);
            if (j == string::npos) break;
            i = j + 1;
        }
        if ((int)res.size() != expectedLen)
            fail(string("CSV length mismatch in ") + ctx + ": got " + to_string(res.size()) +
                 ", expected " + to_string(expectedLen));
        return res;
    }
};

// ============================================================================
// Independent Shape & Canonical Skeleton Enumerator
// ============================================================================

struct RedTree {
    int n = 0, tot = 0, root = 0;
    vector<int> lc, rc, par, depth, h;
    vector<vector<uint8_t>> isAnc;
    vector<vector<int>> lca;
};

static vector<string> genCanonicalShapes(int n, int h, map<pair<int, int>, vector<string>>& memo) {
    auto key = make_pair(n, h);
    auto it = memo.find(key);
    if (it != memo.end()) return it->second;
    vector<string> out;
    if (n == 1) {
        out.push_back("L");
    } else if (h > 0) {
        set<string> uniq;
        for (int a = 1; a <= n / 2; ++a) {
            int b = n - a;
            if (a > (1 << (h - 1)) || b > (1 << (h - 1))) continue;
            auto A = genCanonicalShapes(a, h - 1, memo);
            auto B = genCanonicalShapes(b, h - 1, memo);
            for (const auto& sa : A)
                for (const auto& sb : B) {
                    string s = (sa < sb) ? ("(" + sa + sb + ")") : ("(" + sb + sa + ")");
                    if (uniq.insert(s).second) out.push_back(s);
                }
        }
    }
    return memo[key] = out;
}

static RedTree parseRedTree(const string& s, int N, int H) {
    RedTree t;
    t.n = N;
    t.tot = 2 * N - 1;
    t.lc.assign(t.tot, -1);
    t.rc.assign(t.tot, -1);
    t.par.assign(t.tot, -1);
    t.depth.assign(t.tot, 0);
    t.h.assign(t.tot, 0);
    int leafCnt = 0, intCnt = N;
    size_t pos = 0;
    function<int()> rec = [&]() -> int {
        if (pos >= s.size()) fail("Truncated shape string: " + s);
        if (s[pos] == 'L') {
            pos++;
            if (leafCnt >= N) fail("Too many leaves in shape: " + s);
            return leafCnt++;
        }
        if (s[pos] != '(') fail("Bad char in shape: " + s);
        pos++;
        int a = rec();
        int b = rec();
        if (pos >= s.size() || s[pos] != ')') fail("Missing ')' in shape: " + s);
        pos++;
        if (intCnt >= t.tot) fail("Too many internal nodes in shape: " + s);
        int v = intCnt++;
        t.lc[v] = a;
        t.rc[v] = b;
        t.par[a] = v;
        t.par[b] = v;
        t.h[v] = 1 + max(t.h[a], t.h[b]);
        return v;
    };
    t.root = rec();
    if (pos != s.size() || leafCnt != N || intCnt != t.tot)
        fail("Shape did not match N=" + to_string(N) + ": " + s);
    if (t.h[t.root] > H) fail("Shape height exceeds H: " + s);
    function<void(int, int)> setDep = [&](int v, int d) {
        t.depth[v] = d;
        if (t.lc[v] >= 0) {
            setDep(t.lc[v], d + 1);
            setDep(t.rc[v], d + 1);
        }
    };
    setDep(t.root, 0);
    t.isAnc.assign(t.tot, vector<uint8_t>(t.tot, 0));
    for (int v = 0; v < t.tot; ++v) {
        for (int u = v; u >= 0; u = t.par[u]) t.isAnc[u][v] = 1;
    }
    t.lca.assign(N, vector<int>(N, -1));
    for (int x = 0; x < N; ++x)
        for (int y = 0; y < N; ++y) {
            int a = x;
            while (!t.isAnc[a][y]) a = t.par[a];
            t.lca[x][y] = a;
        }
    return t;
}

static string canonicalSkeletonSig(const RedTree& t, const vector<int>& kseg, int v) {
    string me = "k" + to_string(kseg[v]);
    if (t.lc[v] < 0) return me + "L";
    string a = canonicalSkeletonSig(t, kseg, t.lc[v]);
    string b = canonicalSkeletonSig(t, kseg, t.rc[v]);
    if (b < a) swap(a, b);
    return me + "(" + a + "," + b + ")";
}

static unordered_set<string> genExpectedSkeletonSigs(const RedTree& t, int H) {
    unordered_set<string> out;
    vector<int> kseg(t.tot, 0);
    function<void(int)> rec = [&](int v) {
        if (v == t.tot) {
            out.insert(canonicalSkeletonSig(t, kseg, t.root));
            return;
        }
        for (int k = 0; k <= H; ++k) {
            kseg[v] = k;
            bool ok = true;
            for (int x = 0; x < t.n && ok; ++x) {
                if (!t.isAnc[v][x]) continue;
                int d = 0;
                for (int u = x; u >= 0; u = t.par[u]) {
                    if (u <= v) d += kseg[u];
                    if (u >= t.n) d++;
                }
                if (d > H) ok = false;
            }
            if (!ok) break;
            rec(v + 1);
        }
        kseg[v] = 0;
    };
    rec(0);
    return out;
}

// ============================================================================
// Verifier State & Independent Mathematical Checks
// ============================================================================

struct Verifier {
    int N = 0, L = 0, H = 0, L12 = 0, shard = 0, nshards = 1;
    CertMode mode = MODE_ZERO_SLOP;
    int MAX_D = 16;
    uint64_t KRAFT_ONE = (1ULL << 16);

    // Current shape & skeleton data
    string curShapeStr;
    RedTree T;
    int TOT = 0, NB = 0, NP = 0, NS = 0;
    vector<int> kseg, delta;
    vector<vector<int>> preF, slackCX;
    vector<int> capDirect;
    struct Port { int v, i; };
    vector<Port> pts;
    vector<vector<int>> ptOnSeg, portCost, escNode;
    vector<int> srcComp;
    vector<vector<int>> maxdSR;

    // DFS state
    vector<int> srcOrder, rootOf, depOf, memCnt;
    vector<uint64_t> kraft;
    vector<uint8_t> closedR;
    vector<vector<int>> adjR;

    // Coverage tracking
    set<string> unseenShapes;
    unordered_set<string> unseenSkels;
    bool hasCurShape = false;

    // Counters
    uint64_t shapesDone = 0, skelsDone = 0;
    uint64_t cntSlackNeg = 0, cntP1 = 0, cntCleanCapNeg = 0, cntCleanKraft = 0;
    uint64_t cntSealedVault = 0, cntSlopVault = 0, cntNoValidRoot = 0, cntDfsUnsat = 0;
    uint64_t cntDfsNeed = 0, cntDfsBranch = 0, cntDfsPartial = 0;
    uint64_t cntLeafKraft = 0, cntLeafCycle = 0, cntLeafL12 = 0, cntLeafK3 = 0, cntLeafVault = 0;

    void initHeader(int n_, int l_, int h_, int l12_, CertMode m_, int sh_, int nsh_) {
        N = n_; L = l_; H = h_; L12 = l12_; mode = m_; shard = sh_; nshards = nsh_;
        if (N < 3 || N > MAX_N) fail("Invalid N: " + to_string(N));
        if (nshards < 1 || shard < 0 || shard >= nshards) fail("Invalid shard/nshards");
        int expH = L - p2LowerBound(N - 1);
        int expL12 = L - ceilLog2((uint64_t)(N - 2));
        if (H != expH) fail("H mismatch: cert=" + to_string(H) + " expected=" + to_string(expH));
        if (L12 != expL12)
            fail("L12 mismatch: cert=" + to_string(L12) + " expected=" + to_string(expL12));
        MAX_D = (mode == MODE_SLOP) ? 18 : 16;
        KRAFT_ONE = (1ULL << MAX_D);
        TOT = 2 * N - 1;
        NB = N - 1;

        if (H >= 1 && L12 >= p2LowerBound(N)) {
            map<pair<int, int>, vector<string>> memo;
            auto allS = genCanonicalShapes(N, H, memo);
            for (int i = 0; i < (int)allS.size(); ++i) {
                if (i % nshards == shard) unseenShapes.insert(allS[i]);
            }
        }
    }

    void beginShape(const string& shapeStr) {
        if (hasCurShape) {
            if (!unseenSkels.empty())
                fail("Incomplete skeleton coverage on shape " + curShapeStr + ": " +
                     to_string(unseenSkels.size()) + " canonical skeletons missing");
        }
        auto it = unseenShapes.find(shapeStr);
        if (it == unseenShapes.end())
            fail("Unexpected, duplicate, or out-of-shard shape: " + shapeStr);
        unseenShapes.erase(it);
        curShapeStr = shapeStr;
        T = parseRedTree(shapeStr, N, H);
        unseenSkels = genExpectedSkeletonSigs(T, H);
        hasCurShape = true;
        shapesDone++;
    }

    // Recompute delta, preF, slackCX, pts for current kseg
    void loadSkeleton(const vector<int>& kv) {
        if (!hasCurShape) fail("SKEL record before SHAPE record");
        if ((int)kv.size() != TOT) fail("kseg size mismatch");
        kseg = kv;
        delta.assign(N, 0);
        for (int x = 0; x < N; ++x) {
            int d = 0;
            for (int u = x; u >= 0; u = T.par[u]) {
                if (kseg[u] < 0) fail("Negative kseg");
                d += kseg[u];
                if (u >= N) d++;
            }
            if (d > H) fail("Skeleton violates delta[x] <= H");
            delta[x] = d;
        }
        string sig = canonicalSkeletonSig(T, kseg, T.root);
        auto it = unseenSkels.find(sig);
        if (it == unseenSkels.end())
            fail("Duplicate or invalid canonical skeleton: " + sig + " on shape " + curShapeStr);
        unseenSkels.erase(it);
        skelsDone++;

        pts.clear();
        ptOnSeg.assign(TOT, {});
        for (int v = 0; v < TOT; ++v)
            for (int i = 0; i < kseg[v]; ++i) {
                ptOnSeg[v].push_back((int)pts.size());
                pts.push_back({v, i});
            }
        NP = (int)pts.size();
        NS = NB + NP;

        preF.assign(N, vector<int>(TOT, 0));
        for (int c = N; c < TOT; ++c)
            for (int y = 0; y < N; ++y) {
                if (!T.isAnc[c][y]) continue;
                int cnt = 0, v = y;
                while (v != c) {
                    cnt += kseg[v];
                    int p = T.par[v];
                    if (p != c) cnt++;
                    v = p;
                }
                preF[y][c] = cnt;
            }
    }

    void computeSlackTable() {
        slackCX.assign(TOT, vector<int>(N, 1000));
        for (int c = N; c < TOT; ++c) {
            for (int side = 0; side < 2; ++side) {
                int A = side ? T.rc[c] : T.lc[c];
                int Bn = side ? T.lc[c] : T.rc[c];
                int maxpre = 0;
                for (int y = 0; y < N; ++y)
                    if (T.isAnc[Bn][y]) maxpre = max(maxpre, preF[y][c]);
                for (int x = 0; x < N; ++x)
                    if (T.isAnc[A][x]) slackCX[c][x] = L12 - delta[x] - maxpre;
            }
        }
    }

    uint64_t closedAntichainKraft(const uint8_t* nm, int* outSubH = nullptr, uint8_t* outClosed = nullptr) const {
        int subH[MAX_TOT];
        uint8_t closed[MAX_TOT];
        for (int u = 0; u < N; ++u) {
            closed[u] = !nm[u];
            subH[u] = 0;
        }
        for (int u = N; u < TOT; ++u) {
            int a = T.lc[u], b = T.rc[u];
            if (!nm[u] && closed[a] && closed[b] && kseg[a] == 0 && kseg[b] == 0) {
                closed[u] = 1;
                subH[u] = 1 + max(subH[a], subH[b]);
            } else {
                closed[u] = 0;
                subH[u] = 0;
            }
        }
        if (outSubH) memcpy(outSubH, subH, TOT * sizeof(int));
        if (outClosed) memcpy(outClosed, closed, TOT * sizeof(uint8_t));
        uint64_t ks = 0;
        for (int u = 0; u < TOT; ++u)
            if (closed[u] && (u == T.root || !closed[T.par[u]])) ks += (1ULL << subH[u]);
        return ks;
    }

    void computeCapDirectTable() {
        capDirect.assign(TOT, 1000);
        uint8_t nm[MAX_TOT];
        for (int c = N; c < TOT; ++c) {
            int cap = 1000;
            for (int side = 0; side < 2; ++side) {
                int A = side ? T.rc[c] : T.lc[c];
                int Bn = side ? T.lc[c] : T.rc[c];
                for (int x = 0; x < N; ++x) {
                    if (!T.isAnc[A][x]) continue;
                    for (int y = 0; y < N; ++y) {
                        if (!T.isAnc[Bn][y]) continue;
                        memset(nm, 0, TOT);
                        for (int u = x; u >= 0; u = T.par[u]) nm[u] = 1;
                        for (int u = y; u != c; u = T.par[u]) nm[u] = 1;
                        int d3 = ceilLog2(closedAntichainKraft(nm));
                        int sl = L - delta[x] - preF[y][c] - d3;
                        if (sl < cap) cap = sl;
                    }
                }
            }
            capDirect[c] = cap;
        }
    }

    void setupPortAndDfsTables() {
        computeSlackTable();
        computeCapDirectTable();
        portCost.assign(NP, vector<int>(N, 0));
        escNode.assign(NP, vector<int>(N, -1));
        for (int p = 0; p < NP; ++p) {
            int v = pts[p].v;
            for (int x = 0; x < N; ++x) {
                if (T.isAnc[v][x]) {
                    portCost[p][x] = 0;
                    escNode[p][x] = -1;
                } else {
                    int cost = 1 + ((int)ptOnSeg[v].size() - 1 - pts[p].i);
                    int w = T.par[v];
                    while (w >= 0 && !T.isAnc[w][x]) {
                        cost += 1 + (int)ptOnSeg[w].size();
                        w = T.par[w];
                    }
                    portCost[p][x] = cost;
                    escNode[p][x] = w;
                }
            }
        }
        maxdSR.assign(NS, vector<int>(1 + NP, L12));
        for (int sidx = 0; sidx < NB; ++sidx) {
            int c = sidx + N;
            for (int r = 0; r <= NP; ++r) {
                int md = (r == 0) ? min(L12, capDirect[c]) : L12;
                for (int x = 0; x < N; ++x) {
                    int sl = slackCX[c][x];
                    if (sl >= 1000) continue;
                    int pc = (r > 0) ? portCost[r - 1][x] : 0;
                    md = min(md, sl - pc);
                }
                maxdSR[sidx][r] = (md < 0) ? -1 : md;
            }
        }
    }

    // ---- Direct non-DFS skeleton refutations ----

    void verifySlackNeg(int c, int x, int y) {
        if (x < 0 || x >= N || y < 0 || y >= N || x == y || c < N || c >= TOT)
            fail("SLACK_NEG indices out of bounds");
        if (T.lca[x][y] != c) fail("SLACK_NEG lca(x,y) != c");
        if (delta[x] + preF[y][c] <= L12) fail("SLACK_NEG does not exceed L12");
        cntSlackNeg++;
    }

    void verifyP1Kraft(int x) {
        if (x < 0 || x >= N) fail("P1_KRAFT x out of bounds");
        computeSlackTable();
        vector<int> ptBelow(TOT, 0);
        function<int(int)> cnt = [&](int v) -> int {
            int c = kseg[v];
            if (T.lc[v] >= 0) c += cnt(T.lc[v]) + cnt(T.rc[v]);
            return ptBelow[v] = c;
        };
        cnt(T.root);
        uint64_t sum = 0;
        int prev = x, v = T.par[x];
        while (v >= 0) {
            int other = (T.lc[v] == prev) ? T.rc[v] : T.lc[v];
            if (ptBelow[other] > 0) fail("P1_KRAFT off-path subtree contains pass-through");
            if (slackCX[v][x] < 0) fail("P1_KRAFT negative slack");
            sum += (KRAFT_ONE >> min(slackCX[v][x], MAX_D));
            prev = v;
            v = T.par[v];
        }
        if (sum <= KRAFT_ONE) fail("P1_KRAFT sum <= 1");
        cntP1++;
    }

    void verifyCleanCapNeg(int c, int x, int y) {
        if (NP != 0) fail("CLEAN_CAP_NEG on NP > 0");
        if (x < 0 || x >= N || y < 0 || y >= N || x == y || c < N || c >= TOT)
            fail("CLEAN_CAP_NEG indices out of bounds");
        if (T.lca[x][y] != c) fail("CLEAN_CAP_NEG lca(x,y) != c");
        if (delta[x] + preF[y][c] > L12) { cntCleanCapNeg++; return; }
        uint8_t nm[MAX_TOT];
        memset(nm, 0, TOT);
        for (int u = x; u >= 0; u = T.par[u]) nm[u] = 1;
        for (int u = y; u != c; u = T.par[u]) nm[u] = 1;
        int d3 = ceilLog2(closedAntichainKraft(nm));
        if (delta[x] + preF[y][c] + d3 <= L) fail("CLEAN_CAP_NEG witness does not exceed L");
        cntCleanCapNeg++;
    }

    void verifyCleanKraft() {
        if (NP != 0) fail("CLEAN_KRAFT on NP > 0");
        computeSlackTable();
        computeCapDirectTable();
        uint64_t ksum = 0;
        for (int c = N; c < TOT; ++c) {
            int cap = capDirect[c];
            for (int x = 0; x < N; ++x) cap = min(cap, slackCX[c][x]);
            if (cap < 0) { cntCleanKraft++; return; }
            ksum += (KRAFT_ONE >> min(cap, MAX_D));
        }
        if (ksum <= KRAFT_ONE) fail("CLEAN_KRAFT sum <= 1");
        cntCleanKraft++;
    }

    void verifyNoValidRoot(int c) {
        if (NP < 1) fail("NO_VALID_ROOT on NP == 0");
        if (c < N || c >= TOT) fail("NO_VALID_ROOT c out of range");
        setupPortAndDfsTables();
        for (int r = 0; r <= NP; ++r) {
            if (maxdSR[c - N][r] >= 0) fail("NO_VALID_ROOT branch actually has valid root " + to_string(r));
        }
        cntNoValidRoot++;
    }

    // ---- Fast Single-Pair Routing (O(NP + H), zero full-table scan) ----

    inline int lbRouteSingle(int s, int x) const {
        int cost = 0;
        for (int steps = 0; steps <= NS; ++steps) {
            int rt = rootOf[s];
            if (rt < 0) return cost;
            if (rt == 0) return cost + depOf[s];
            int p = rt - 1;
            int v = pts[p].v;
            if (T.isAnc[v][x]) {
                cost += depOf[s];
                s = NB + p;
            } else {
                cost += depOf[s] + portCost[p][x];
                s = escNode[p][x] - N;
            }
        }
        return cost;
    }

    inline bool routeSingle(int s, int x, int& outCost, int* outLastSrc0 = nullptr,
                            uint8_t* nm = nullptr, uint8_t* segM = nullptr) const {
        uint8_t vis[MAX_TOT];
        memset(vis, 0, NS);
        int cost = 0;
        while (true) {
            if (vis[s]) return false;
            vis[s] = 1;
            int rt = rootOf[s];
            if (rt < 0) return false;
            if (rt == 0) {
                outCost = cost + depOf[s];
                if (outLastSrc0) *outLastSrc0 = s;
                return true;
            }
            int p = rt - 1;
            int v = pts[p].v;
            if (segM) segM[v] = 1;
            if (T.isAnc[v][x]) {
                cost += depOf[s];
                s = NB + p;
            } else {
                cost += depOf[s] + portCost[p][x];
                if (nm || segM) {
                    int w = T.par[v];
                    while (w >= 0 && !T.isAnc[w][x]) {
                        if (nm) nm[w] = 1;
                        if (segM) segM[w] = 1;
                        w = T.par[w];
                    }
                }
                s = escNode[p][x] - N;
            }
        }
    }

    bool evalK3All() const {
        uint8_t nm[MAX_TOT];
        for (int x = 0; x < N; ++x) {
            for (int y = 0; y < N; ++y) {
                if (y == x) continue;
                int c = T.lca[x][y];
                int r = 0;
                if (!routeSingle(c - N, x, r)) return false;
                int e12 = delta[x] + preF[y][c] + r;
                if (e12 > L12) return false;
            }
        }
        for (int x = 0; x < N; ++x) {
            for (int y = 0; y < N; ++y) {
                if (y == x) continue;
                int c = T.lca[x][y];
                int r = 0;
                memset(nm, 0, TOT);
                for (int u = x; u >= 0; u = T.par[u]) nm[u] = 1;
                for (int u = y; u != c; u = T.par[u]) nm[u] = 1;
                if (!routeSingle(c - N, x, r, nullptr, nm)) return false;
                int d3 = ceilLog2(closedAntichainKraft(nm));
                if (delta[x] + preF[y][c] + r + d3 > L) return false;
            }
        }
        return true;
    }

    // ---- Independent Vault Verifiers (Exact Sealed-T2, Root Slop, All-Node Slop) ----

    // Returns true iff a valid binary tree T_2^(0) exists; false means REFUTED!
    bool checkSealedT2Exists(const vector<int>& S0,
                             const vector<vector<pair<int, vector<pair<int, int>>>>>& byIdx,
                             bool allowSlop) const {
        int m0 = (int)S0.size();
        vector<int> caps(m0);
        vector<uint64_t> wts(m0);
        for (int i = 0; i < m0; ++i) {
            caps[i] = depOf[S0[i]];
            wts[i] = (KRAFT_ONE >> caps[i]);
        }
        vector<vector<uint8_t>> prefix(m0);

        auto partialPrefixOK = [&]() -> bool {
            for (int ci = 0; ci < m0; ++ci) {
                int lcl = (int)prefix[ci].size();
                if (lcl == 0) continue;
                for (const auto& [D3, unm] : byIdx[ci]) {
                    int maxB[24];
                    for (int b = 0; b < 24; ++b) maxB[b] = -1;
                    uint64_t sameSum = 0;
                    for (const auto& [ji, hj] : unm) {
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
            if (qi == q.size()) { if (partialPrefixOK()) found = true; return; }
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
            uint64_t needLw = allowSlop ? ((curTot > half) ? (curTot - half) : 0) : half;
            vector<int> left = {first}, right;
            prefix[first].push_back(0);
            function<void(int, uint64_t)> splitBt = [&](int k, uint64_t lw) {
                if (found) return;
                if (lw > half || lw + rem[k] < needLw) return;
                if (k == m) {
                    if (partialPrefixOK()) {
                        vector<Bucket> nq = rest;
                        if (left.size() > 1) nq.push_back({d + 1, left});
                        if (right.size() > 1) nq.push_back({d + 1, right});
                        sort(nq.begin(), nq.end(),
                             [](const Bucket& a, const Bucket& b) { return a.first < b.first; });
                        solveQ(move(nq));
                    }
                    return;
                }
                int v = others[k];
                prefix[v].push_back(0); left.push_back(v);
                if (partialPrefixOK()) splitBt(k + 1, lw + wts[v]);
                left.pop_back(); prefix[v].pop_back();
                prefix[v].push_back(1); right.push_back(v);
                if (partialPrefixOK()) splitBt(k + 1, lw);
                right.pop_back(); prefix[v].pop_back();
            };
            if (partialPrefixOK()) splitBt(0, wts[first]);
            prefix[first].pop_back();
        };
        vector<int> all(m0);
        for (int i = 0; i < m0; ++i) all[i] = i;
        solveQ({{0, all}});
        return found;
    }

    bool runSealedCheckOnCurrentDep(const vector<int>& emptyPorts, bool allowSlop) const {
        vector<int> S0;
        vector<int> sToIdx(NS, -1);
        for (int s = 0; s < NS; ++s)
            if (rootOf[s] == 0) { sToIdx[s] = (int)S0.size(); S0.push_back(s); }
        int m0 = (int)S0.size();
        vector<vector<pair<int, vector<pair<int, int>>>>> byIdx(m0);
        vector<set<pair<int, vector<pair<int, int>>>>> seenIdx(m0);
        uint8_t nm[MAX_TOT], closed[MAX_TOT];
        int subH[MAX_TOT];
        for (int x = 0; x < N; ++x) {
            bool blockedAll = true;
            for (int r : emptyPorts)
                if (!T.isAnc[pts[r - 1].v][x]) { blockedAll = false; break; }
            if (!blockedAll) continue;
            for (int y = 0; y < N; ++y) {
                if (y == x) continue;
                int c = T.lca[x][y];
                int r = 0, sLast = -1;
                memset(nm, 0, TOT);
                for (int u = x; u >= 0; u = T.par[u]) nm[u] = 1;
                for (int u = y; u != c; u = T.par[u]) nm[u] = 1;
                if (!routeSingle(c - N, x, r, &sLast, nm)) fail("Unexpected route failure in sealed vault");
                int D3 = L - (delta[x] + preF[y][c] + r);
                int ci = sToIdx[sLast];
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
        return checkSealedT2Exists(S0, byIdx, allowSlop);
    }

    // Root-only Level-1 Slop Vault (zero_slop prover mode)
    bool checkRootSlopLevel1Exists(uint64_t eps0, const vector<int>& maxD) const {
        if (eps0 >= (KRAFT_ONE >> 1)) return true;
        int D_min = 0;
        while ((KRAFT_ONE >> (D_min + 1)) > eps0) D_min++;
        int c0_src = T.root - N;
        if (rootOf[c0_src] != 0 || maxD[c0_src] != depOf[c0_src] || kseg[T.root] != 0) return true;

        vector<int> S0;
        vector<int> sToIdx(NS, -1);
        for (int s = 0; s < NS; ++s)
            if (rootOf[s] == 0) { sToIdx[s] = (int)S0.size(); S0.push_back(s); }
        int m0 = (int)S0.size();
        int rootIdx = sToIdx[c0_src];
        vector<uint64_t> wts(m0);
        for (int i = 0; i < m0; ++i) wts[i] = (KRAFT_ONE >> depOf[S0[i]]);

        vector<uint8_t> forbSelf(m0, 0);
        forbSelf[rootIdx] = 1;
        vector<uint64_t> conflMask(m0, 0);
        uint8_t nm[MAX_TOT], segM[MAX_TOT];
        int pathH[MAX_TOT];
        for (int x = 0; x < N; ++x) {
            for (int y = 0; y < N; ++y) {
                if (y == x) continue;
                int c = T.lca[x][y];
                int r = 0, sLast = -1;
                memset(nm, 0, TOT);
                memset(segM, 0, TOT);
                for (int u = x; u >= 0; u = T.par[u]) { nm[u] = 1; segM[u] = 1; }
                for (int u = y; u != c; u = T.par[u]) { nm[u] = 1; segM[u] = 1; }
                if (!routeSingle(c - N, x, r, &sLast, nm, segM)) fail("Route fail in root slop vault");
                int ci = sToIdx[sLast];
                if (ci == rootIdx) continue;
                int e12 = delta[x] + preF[y][c] + r;
                for (int u = 0; u < N; ++u) pathH[u] = (!nm[u] && !segM[u]) ? kseg[u] : -1;
                for (int u = N; u < TOT; ++u) {
                    if (nm[u] || segM[u]) { pathH[u] = -1; continue; }
                    int best = max(pathH[T.lc[u]], pathH[T.rc[u]]);
                    pathH[u] = (best >= 0) ? (best + 1 + kseg[u]) : -1;
                }
                int h_c0 = max(pathH[T.lc[T.root]], pathH[T.rc[T.root]]);
                if (h_c0 < 0) continue;
                int cost_c0 = e12 + h_c0 + (depOf[c0_src] - 1);
                if (cost_c0 > L) { forbSelf[ci] = 1; continue; }
                if (cost_c0 == L) {
                    for (int p = N; p < TOT; ++p) {
                        if (p == T.root || !nm[p]) continue;
                        if (rootOf[p - N] != 0 || (p - N) == sLast) continue;
                        int hu = max(pathH[T.lc[p]], pathH[T.rc[p]]);
                        if (hu >= 0 && e12 + hu + D_min > L) {
                            int ji = sToIdx[p - N];
                            conflMask[ci] |= (1ULL << ji);
                            conflMask[ji] |= (1ULL << ci);
                        }
                    }
                }
            }
        }
        uint64_t needW = (KRAFT_ONE >> 1) - eps0;
        vector<int> cand;
        for (int i = 0; i < m0; ++i) if (!forbSelf[i]) cand.push_back(i);
        sort(cand.begin(), cand.end(), [&](int a, int b) { return wts[a] > wts[b]; });
        int nc = (int)cand.size();
        vector<uint64_t> rem(nc + 1, 0);
        for (int k = nc - 1; k >= 0; --k) rem[k] = rem[k + 1] + wts[cand[k]];
        bool ok = false;
        function<void(int, uint64_t, uint64_t)> bt = [&](int k, uint64_t curW, uint64_t mask) {
            if (ok) return;
            if (curW >= needW) { ok = true; return; }
            if (k == nc || curW + rem[k] < needW) return;
            int v = cand[k];
            if ((mask & conflMask[v]) == 0) bt(k + 1, curW + wts[v], mask | (1ULL << v));
            bt(k + 1, curW, mask);
        };
        bt(0, 0, 0);
        return ok;
    }

    // Generalized All-Node Slop Level-1 Vault (slop prover mode)
    bool checkAllNodeSlopLevel1Exists(uint64_t eps0, const vector<int>& minD, const vector<int>& maxD,
                                      const vector<int>& emptyPorts,
                                      const vector<int>& unsealedPorts) const {
        if (eps0 >= (KRAFT_ONE >> 1)) return true;
        int D_min = 1000;
        if (eps0 > 0) {
            D_min = 0;
            while ((KRAFT_ONE >> (D_min + 1)) > eps0) D_min++;
        }
        int D_eff_base = D_min;
        for (int r : unsealedPorts) {
            int sp = NB + (r - 1);
            if (rootOf[sp] == -1) continue;
            if (rootOf[sp] != 0) return true;
            D_eff_base = min(D_eff_base, minD[sp]);
        }
        vector<int> S0;
        vector<int> sToIdx(NS, -1);
        for (int s = 0; s < NS; ++s)
            if (rootOf[s] == 0) { sToIdx[s] = (int)S0.size(); S0.push_back(s); }
        int m0 = (int)S0.size();
        if (m0 > 64) fail("S0 size > 64 in all-node slop vault");
        vector<uint64_t> wMin(m0), wMax(m0);
        for (int i = 0; i < m0; ++i) {
            wMin[i] = (KRAFT_ONE >> maxD[S0[i]]);
            wMax[i] = (KRAFT_ONE >> minD[S0[i]]);
        }
        vector<uint64_t> sameMask(m0, 0);
        map<pair<int, int>, uint64_t> mergedCond;
        vector<int> activeBadPorts = emptyPorts;
        for (int r : unsealedPorts) activeBadPorts.push_back(r);

        uint8_t nm[MAX_TOT], segM[MAX_TOT];
        int pathH[MAX_TOT];
        for (int x = 0; x < N; ++x) {
            for (int y = 0; y < N; ++y) {
                if (y == x) continue;
                int c = T.lca[x][y];
                int r = 0, sLast = -1;
                memset(nm, 0, TOT);
                memset(segM, 0, TOT);
                for (int u = x; u >= 0; u = T.par[u]) { nm[u] = 1; segM[u] = 1; }
                for (int u = y; u != c; u = T.par[u]) { nm[u] = 1; segM[u] = 1; }
                if (!routeSingle(c - N, x, r, &sLast, nm, segM)) fail("Route fail in all-node slop vault");
                int ci = sToIdx[sLast];
                int e12 = delta[x] + preF[y][c] + r;

                int D_eff = D_eff_base;
                bool xy_ok = true;
                for (int pr : activeBadPorts) {
                    int p = pr - 1, v = pts[p].v;
                    if (T.isAnc[v][x]) continue;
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
                        if (fm) mergedCond[{ci, wi}] |= fm;
                    }
                }
            }
        }
        vector<int> comp(m0, -1);
        int ncomp = 0;
        vector<uint64_t> compWMin, compWMax;
        for (int i = 0; i < m0; ++i) {
            if (comp[i] >= 0) continue;
            int cid = ncomp++;
            uint64_t wmn = 0, wmx = 0;
            vector<int> st = {i};
            comp[i] = cid;
            while (!st.empty()) {
                int u = st.back(); st.pop_back();
                wmn += wMin[u]; wmx += wMax[u];
                for (int v = 0; v < m0; ++v)
                    if ((sameMask[u] & (1ULL << v)) && comp[v] < 0) { comp[v] = cid; st.push_back(v); }
            }
            compWMin.push_back(wmn);
            compWMax.push_back(wmx);
        }
        uint64_t half = (KRAFT_ONE >> 1);
        for (int c = 0; c < ncomp; ++c)
            if (compWMin[c] > half) return false;
        struct CompRule { int cc, cw; uint64_t forbCompMask; };
        vector<CompRule> cRules;
        for (const auto& [k, fm] : mergedCond) {
            int cc = comp[k.first], cw = comp[k.second];
            if (cc == cw) continue;
            uint64_t fcm = 0;
            for (int j = 0; j < m0; ++j)
                if (fm & (1ULL << j)) fcm |= (1ULL << comp[j]);
            cRules.push_back({cc, cw, fcm});
        }
        vector<int> ord(ncomp);
        for (int i = 0; i < ncomp; ++i) ord[i] = i;
        sort(ord.begin(), ord.end(), [&](int a, int b) { return compWMin[a] > compWMin[b]; });
        vector<uint64_t> remMax(ncomp + 1, 0);
        for (int k = ncomp - 1; k >= 0; --k) remMax[k] = remMax[k + 1] + compWMax[ord[k]];
        uint64_t needMinSide = (half > eps0) ? (half - eps0) : 0;
        bool ok = false;
        function<void(int, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)> bt =
            [&](int k, uint64_t m0M, uint64_t m1M, uint64_t wMin0, uint64_t wMin1,
                uint64_t wMax0, uint64_t wMax1) {
                if (ok) return;
                if (wMin0 > half || wMin1 > half) return;
                if (wMax0 + remMax[k] < needMinSide || wMax1 + remMax[k] < needMinSide) return;
                uint64_t assigned = m0M | m1M;
                for (const auto& r : cRules) {
                    if (!(assigned & (1ULL << r.cc)) || !(assigned & (1ULL << r.cw))) continue;
                    bool cc0 = (m0M & (1ULL << r.cc)) != 0;
                    bool cw0 = (m0M & (1ULL << r.cw)) != 0;
                    if (cc0 != cw0) {
                        uint64_t sameSide = cc0 ? m0M : m1M;
                        if (sameSide & r.forbCompMask) return;
                    }
                }
                if (k == ncomp) { ok = true; return; }
                int c = ord[k];
                bt(k + 1, m0M | (1ULL << c), m1M, wMin0 + compWMin[c], wMin1, wMax0 + compWMax[c], wMax1);
                if (k > 0)
                    bt(k + 1, m0M, m1M | (1ULL << c), wMin0, wMin1 + compWMin[c], wMax0, wMax1 + compWMax[c]);
            };
        bt(0, 0, 0, 0, 0, 0, 0);
        return ok;
    }

    // Returns true iff Global Vault REFUTES current (rootOf, depOf, memCnt)
    bool verifyGlobalVaultRefutes() {
        if (!evalK3All()) fail("Vault refutation claimed on configuration failing evalK3");
        vector<int> emptyPorts, unsealedPorts;
        for (int r = 1; r <= NP; ++r)
            if (memCnt[r] == 0) emptyPorts.push_back(r);
        if (mode == MODE_ZERO_SLOP && !emptyPorts.empty()) return false;

        vector<int> maxD(NS, 0);
        uint64_t eps0 = 0;
        vector<uint8_t> portHasSlop(1 + NP, 0);
        for (int s = 0; s < NS; ++s) {
            if (rootOf[s] < 0) continue;
            int orig = depOf[s], md = orig;
            while (md < MAX_D) {
                depOf[s] = md + 1;
                if (!evalK3All()) break;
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

        if (mode == MODE_ZERO_SLOP) {
            if (!unsealedPorts.empty()) return false;
            if (eps0 > 0) return !checkRootSlopLevel1Exists(eps0, maxD);
            return !runSealedCheckOnCurrentDep({}, false);
        } else {
            if (!unsealedPorts.empty() || eps0 > 0)
                return !checkAllNodeSlopLevel1Exists(eps0, depOf, maxD, emptyPorts, unsealedPorts);
            return !runSealedCheckOnCurrentDep(emptyPorts, true);
        }
    }

    void verifyCleanSealedVault() {
        if (NP != 0) fail("SEALED_VAULT on NP > 0");
        computeSlackTable();
        computeCapDirectTable();
        rootOf.assign(NS, 0);
        depOf.assign(NS, 0);
        memCnt.assign(1, NB);
        uint64_t ksum = 0;
        for (int c = N; c < TOT; ++c) {
            int cap = capDirect[c];
            for (int x = 0; x < N; ++x) cap = min(cap, slackCX[c][x]);
            if (cap < 0) fail("SEALED_VAULT claimed with cap < 0");
            depOf[c - N] = cap;
            ksum += (KRAFT_ONE >> min(cap, MAX_D));
        }
        if (ksum != KRAFT_ONE) fail("SEALED_VAULT claimed when ksum != 1");
        if (!verifyGlobalVaultRefutes()) fail("SEALED_VAULT failed to refute clean skeleton");
        cntSealedVault++;
    }

    void verifyCleanSlopVault() {
        if (mode != MODE_SLOP) fail("SLOP_VAULT not permitted in zero_slop mode");
        if (NP != 0) fail("SLOP_VAULT on NP > 0");
        computeSlackTable();
        computeCapDirectTable();
        rootOf.assign(NS, 0);
        depOf.assign(NS, 0);
        memCnt.assign(1, NB);
        vector<int> caps(NS, 0);
        uint64_t ksum = 0;
        for (int c = N; c < TOT; ++c) {
            int cap = capDirect[c];
            for (int x = 0; x < N; ++x) cap = min(cap, slackCX[c][x]);
            if (cap < 0) fail("SLOP_VAULT claimed with cap < 0");
            caps[c - N] = cap;
            depOf[c - N] = cap;
            ksum += (KRAFT_ONE >> min(cap, MAX_D));
        }
        if (ksum >= KRAFT_ONE) fail("SLOP_VAULT claimed with ksum >= 1");
        uint64_t eps0 = KRAFT_ONE - ksum;
        if (eps0 >= (KRAFT_ONE >> 1)) fail("SLOP_VAULT claimed with eps0 >= 1/2");

        vector<int> redCands;
        for (int s = 0; s < NB; ++s)
            if (caps[s] > 0 && (KRAFT_ONE >> caps[s]) <= eps0) redCands.push_back(s);

        bool survives = false;
        if (redCands.size() > 12) {
            vector<int> minD(NB);
            for (int s = 0; s < NB; ++s) {
                int d = caps[s];
                uint64_t w0 = (KRAFT_ONE >> caps[s]);
                while (d > 0 && ((KRAFT_ONE >> (d - 1)) - w0) <= eps0) d--;
                minD[s] = d;
            }
            survives = checkAllNodeSlopLevel1Exists(eps0, minD, caps, {}, {});
        } else {
            function<void(size_t, uint64_t)> enumRed = [&](size_t idx, uint64_t remEps) {
                if (survives) return;
                if (idx == redCands.size()) {
                    if (runSealedCheckOnCurrentDep({}, true)) survives = true;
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
                    if (survives) break;
                }
                depOf[s] = orig;
            };
            depOf = caps;
            enumRed(0, eps0);
        }
        if (survives) fail("SLOP_VAULT failed to refute clean slop skeleton");
        cntSlopVault++;
    }

    // ---- DFS Proof Tree Verification ----

    inline bool reach(int a, int b) const {
        uint8_t vis[256] = {0};
        int st[256], top = 0;
        st[top++] = a;
        vis[a] = 1;
        while (top > 0) {
            int u = st[--top];
            if (u == b) return true;
            for (int w : adjR[u])
                if (!vis[w]) { vis[w] = 1; st[top++] = w; }
        }
        return false;
    }

    inline uint64_t computeNeedMass(int idx) const {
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

    inline uint64_t computeCapacity() const {
        uint64_t cap = 0;
        for (int r = 0; r <= NP; ++r)
            if (!closedR[r]) cap += (KRAFT_ONE - kraft[r]);
        return cap;
    }

    inline uint8_t readDfsOp(FastReader& rd) {
        if (rd.isBinary) return rd.getU8();
        string tok = rd.reqTok("DFS opcode");
        if (tok == "N") return DFS_NEED;
        if (tok == "B") return DFS_BRANCH;
        if (tok == "E") return DFS_BRANCH_END;
        if (tok == "P") return DFS_PARTIAL_L12;
        if (tok == "LK") return DFS_LEAF_KRAFT;
        if (tok == "LC") return DFS_LEAF_CYCLE;
        if (tok == "L12") return DFS_LEAF_L12;
        if (tok == "LK3") return DFS_LEAF_K3;
        if (tok == "LV") return DFS_LEAF_VAULT;
        fail("Unknown text DFS opcode: " + tok);
    }

    inline void readXY(FastReader& rd, int& x, int& y) {
        if (rd.isBinary) {
            x = rd.getU8();
            y = rd.getU8();
        } else {
            x = rd.reqInt("x");
            y = rd.reqInt("y");
        }
        if (x < 0 || x >= N || y < 0 || y >= N || x == y)
            fail("Invalid witness pair (x,y)=(" + to_string(x) + "," + to_string(y) + ")");
    }

    void verifyDfsNode(FastReader& rd, int idx, bool allowPartial) {
        uint8_t op = readDfsOp(rd);
        if (op == DFS_PARTIAL_L12) {
            if (!allowPartial) fail("PARTIAL_L12 not allowed at this DFS position");
            int x, y;
            readXY(rd, x, y);
            int c = T.lca[x][y];
            int lb = lbRouteSingle(c - N, x);
            if (delta[x] + preF[y][c] + lb <= L12)
                fail("PARTIAL_L12 witness (" + to_string(x) + "," + to_string(y) + ") does not exceed L12");
            cntDfsPartial++;
            return;
        }
        if (op == DFS_NEED) {
            if (computeNeedMass(idx) <= computeCapacity())
                fail("DFS_NEED claimed when needMass <= capacity");
            cntDfsNeed++;
            return;
        }
        if (op == DFS_LEAF_KRAFT || op == DFS_LEAF_CYCLE || op == DFS_LEAF_L12 ||
            op == DFS_LEAF_K3 || op == DFS_LEAF_VAULT) {
            if (idx != NS) fail("Leaf opcode at non-leaf DFS depth " + to_string(idx));
            if (op == DFS_LEAF_KRAFT) {
                bool badK = (memCnt[0] == 0 || kraft[0] != KRAFT_ONE);
                for (int r = 1; r <= NP && !badK; ++r) {
                    if (memCnt[r] > 0 && kraft[r] != KRAFT_ONE) badK = true;
                    if (memCnt[r] == 0 && rootOf[NB + (r - 1)] != -1) badK = true;
                }
                if (!badK) fail("LEAF_KRAFT claimed on exact-Kraft leaf");
                cntLeafKraft++;
            } else if (op == DFS_LEAF_CYCLE) {
                int x, y;
                readXY(rd, x, y);
                int c = T.lca[x][y], r = 0;
                if (routeSingle(c - N, x, r))
                    fail("LEAF_CYCLE witness (" + to_string(x) + "," + to_string(y) + ") routes cleanly");
                cntLeafCycle++;
            } else if (op == DFS_LEAF_L12) {
                int x, y;
                readXY(rd, x, y);
                int c = T.lca[x][y], r = 0;
                if (!routeSingle(c - N, x, r)) fail("LEAF_L12 witness fails to route");
                if (delta[x] + preF[y][c] + r <= L12)
                    fail("LEAF_L12 witness (" + to_string(x) + "," + to_string(y) + ") does not exceed L12");
                cntLeafL12++;
            } else if (op == DFS_LEAF_K3) {
                int x, y;
                readXY(rd, x, y);
                int c = T.lca[x][y], r = 0;
                uint8_t nm[MAX_TOT];
                memset(nm, 0, TOT);
                for (int u = x; u >= 0; u = T.par[u]) nm[u] = 1;
                for (int u = y; u != c; u = T.par[u]) nm[u] = 1;
                if (!routeSingle(c - N, x, r, nullptr, nm)) fail("LEAF_K3 witness fails to route");
                int d3 = ceilLog2(closedAntichainKraft(nm));
                if (delta[x] + preF[y][c] + r + d3 <= L)
                    fail("LEAF_K3 witness (" + to_string(x) + "," + to_string(y) + ") does not exceed L");
                cntLeafK3++;
            } else {
                // DFS_LEAF_VAULT
                if (memCnt[0] == 0 || kraft[0] != KRAFT_ONE) fail("LEAF_VAULT on invalid Kraft");
                if (!verifyGlobalVaultRefutes()) fail("LEAF_VAULT failed to refute leaf");
                cntLeafVault++;
            }
            return;
        }
        if (op == DFS_BRANCH) {
            if (idx >= NS) fail("DFS_BRANCH at leaf depth");
            cntDfsBranch++;
            int s = srcOrder[idx];
            if (s >= NB) {
                rootOf[s] = -1;
                depOf[s] = 0;
                verifyDfsNode(rd, idx + 1, false);
            }
            int comp = srcComp[s];
            for (int r = 0; r <= NP; ++r) {
                if (closedR[r]) continue;
                int md = maxdSR[s][r];
                if (md < 0) continue;
                if (r > 0 && reach(TOT + (r - 1), comp)) continue;
                md = min(md, MAX_D);
                for (int d = 0; d <= md; ++d) {
                    if (d == 0 && memCnt[r] > 0) continue;
                    uint64_t w = (KRAFT_ONE >> d);
                    if (kraft[r] + w > KRAFT_ONE) continue;
                    rootOf[s] = r;
                    depOf[s] = d;
                    memCnt[r]++;
                    kraft[r] += w;
                    uint8_t wasClosed = closedR[r];
                    if (kraft[r] == KRAFT_ONE) closedR[r] = 1;
                    if (r > 0) adjR[comp].push_back(TOT + (r - 1));
                    verifyDfsNode(rd, idx + 1, true);
                    if (r > 0) adjR[comp].pop_back();
                    closedR[r] = wasClosed;
                    kraft[r] -= w;
                    memCnt[r]--;
                    rootOf[s] = -1;
                }
            }
            uint8_t endOp = readDfsOp(rd);
            if (endOp != DFS_BRANCH_END) fail("Missing DFS_BRANCH_END after all legal children");
            return;
        }
        fail("Unexpected DFS opcode: " + to_string((int)op));
    }

    void verifyDfsUnsat(FastReader& rd) {
        if (NP < 1) fail("DFS_UNSAT on NP == 0");
        setupPortAndDfsTables();
        srcOrder.resize(NS);
        if (rd.isBinary) {
            for (int i = 0; i < NS; ++i) srcOrder[i] = rd.getU8();
        } else {
            srcOrder = rd.parseCsvInts(rd.reqTok("srcOrder"), NS, "srcOrder");
        }
        vector<uint8_t> seenSrc(NS, 0);
        for (int s : srcOrder) {
            if (s < 0 || s >= NS || seenSrc[s]) fail("srcOrder is not a valid permutation of 0..NS-1");
            seenSrc[s] = 1;
        }
        srcComp.assign(NS, 0);
        for (int c = N; c < TOT; ++c) srcComp[c - N] = c;
        for (int p = 0; p < NP; ++p) srcComp[NB + p] = TOT + p;
        rootOf.assign(NS, -1);
        depOf.assign(NS, 0);
        kraft.assign(1 + NP, 0);
        memCnt.assign(1 + NP, 0);
        closedR.assign(1 + NP, 0);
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
        verifyDfsNode(rd, 0, false);
        if (!rd.isBinary) {
            string endTok = rd.reqTok("END_DFS");
            if (endTok != "END_DFS") fail("Expected END_DFS, got " + endTok);
        }
        cntDfsUnsat++;
    }

    void verifyStream(FastReader& rd) {
        if (rd.isBinary) {
            int n_ = rd.getU8(), l_ = rd.getU8(), h_ = rd.getU8(), l12_ = rd.getU8();
            uint8_t m_ = rd.getU8();
            int sh_ = rd.getU8(), nsh_ = rd.getU8();
            if (m_ > 1) fail("Invalid binary mode byte");
            initHeader(n_, l_, h_, l12_, (CertMode)m_, sh_, nsh_);
            bool gotEnd = false;
            while (!gotEnd) {
                uint8_t op = rd.getU8();
                if (op == OP_SHAPE) {
                    uint16_t slen = rd.getU16();
                    beginShape(rd.getString(slen));
                } else if (op == OP_SKEL) {
                    vector<int> kv(TOT);
                    for (int i = 0; i < TOT; ++i) kv[i] = rd.getU8();
                    loadSkeleton(kv);
                    uint8_t tag = rd.getU8();
                    if (tag == REF_SLACK_NEG) {
                        int c = rd.getU8(), x = rd.getU8(), y = rd.getU8();
                        verifySlackNeg(c, x, y);
                    } else if (tag == REF_P1_KRAFT) {
                        verifyP1Kraft(rd.getU8());
                    } else if (tag == REF_CLEAN_CAP_NEG) {
                        int c = rd.getU8(), x = rd.getU8(), y = rd.getU8();
                        verifyCleanCapNeg(c, x, y);
                    } else if (tag == REF_CLEAN_KRAFT) {
                        verifyCleanKraft();
                    } else if (tag == REF_SEALED_VAULT) {
                        verifyCleanSealedVault();
                    } else if (tag == REF_SLOP_VAULT) {
                        verifyCleanSlopVault();
                    } else if (tag == REF_NO_VALID_ROOT) {
                        verifyNoValidRoot(rd.getU8());
                    } else if (tag == REF_DFS_UNSAT) {
                        verifyDfsUnsat(rd);
                    } else {
                        fail("Unknown binary refutation tag: " + to_string((int)tag));
                    }
                } else if (op == OP_END) {
                    uint32_t expShapes = rd.getU32();
                    uint64_t expSkels = rd.getU64();
                    if (expShapes != shapesDone || expSkels != skelsDone)
                        fail("END count mismatch");
                    gotEnd = true;
                } else {
                    fail("Unknown top-level binary opcode: " + to_string((int)op));
                }
            }
            if (!rd.eof()) fail("Trailing bytes after OP_END");
        } else {
            string hdr = rd.reqTok("CERT_P3");
            if (hdr != "CERT_P3") fail("Expected CERT_P3 header, got " + hdr);
            int n_ = rd.reqInt("N"), l_ = rd.reqInt("L"), h_ = rd.reqInt("H"), l12_ = rd.reqInt("L12");
            string modeStr = rd.reqTok("mode");
            CertMode m_;
            if (modeStr == "zero_slop") m_ = MODE_ZERO_SLOP;
            else if (modeStr == "slop") m_ = MODE_SLOP;
            else fail("Invalid mode: " + modeStr);
            int sh_ = rd.reqInt("shard"), nsh_ = rd.reqInt("nshards");
            initHeader(n_, l_, h_, l12_, m_, sh_, nsh_);
            bool gotEnd = false;
            string tok;
            while (rd.nextTok(tok)) {
                if (tok == "SHAPE") {
                    beginShape(rd.reqTok("shape string"));
                } else if (tok == "SKEL") {
                    vector<int> kv = rd.parseCsvInts(rd.reqTok("kseg"), TOT, "kseg");
                    loadSkeleton(kv);
                    string tag = rd.reqTok("refutation tag");
                    if (tag == "SLACK_NEG") {
                        int c = rd.reqInt("c"), x = rd.reqInt("x"), y = rd.reqInt("y");
                        verifySlackNeg(c, x, y);
                    } else if (tag == "P1_KRAFT") {
                        verifyP1Kraft(rd.reqInt("x"));
                    } else if (tag == "CLEAN_CAP_NEG") {
                        int c = rd.reqInt("c"), x = rd.reqInt("x"), y = rd.reqInt("y");
                        verifyCleanCapNeg(c, x, y);
                    } else if (tag == "CLEAN_KRAFT") {
                        verifyCleanKraft();
                    } else if (tag == "SEALED_VAULT") {
                        verifyCleanSealedVault();
                    } else if (tag == "SLOP_VAULT") {
                        verifyCleanSlopVault();
                    } else if (tag == "NO_VALID_ROOT") {
                        verifyNoValidRoot(rd.reqInt("c"));
                    } else if (tag == "DFS_UNSAT") {
                        verifyDfsUnsat(rd);
                    } else {
                        fail("Unknown text refutation tag: " + tag);
                    }
                } else if (tok == "END_CERT") {
                    uint64_t expShapes = rd.reqU64("num_shapes");
                    uint64_t expSkels = rd.reqU64("num_skels");
                    if (expShapes != shapesDone || expSkels != skelsDone)
                        fail("END_CERT count mismatch");
                    gotEnd = true;
                    break;
                } else {
                    fail("Unknown top-level text record: " + tok);
                }
            }
            if (!gotEnd) fail("Missing END_CERT footer");
            if (rd.nextTok(tok)) fail("Trailing token after END_CERT: " + tok);
        }

        // Final 100% coverage check!
        if (hasCurShape && !unseenSkels.empty())
            fail("Incomplete skeleton coverage on last shape " + curShapeStr + ": " +
                 to_string(unseenSkels.size()) + " canonical skeletons missing");
        if (!unseenShapes.empty())
            fail("Incomplete shape coverage: " + to_string(unseenShapes.size()) +
                 " binary shapes missing from shard " + to_string(shard) + "/" + to_string(nshards));
    }
};

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <cert_path | ->\n", argv[0]);
        return 1;
    }
    auto t0 = chrono::steady_clock::now();
    try {
        FastReader rd(argv[1]);
        Verifier v;
        v.verifyStream(rd);
        double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        uint64_t totalLeaves = v.cntLeafKraft + v.cntLeafCycle + v.cntLeafL12 + v.cntLeafK3 + v.cntLeafVault;
        uint64_t totalDfsNodes = v.cntDfsNeed + v.cntDfsBranch + totalLeaves;
        printf("VERIFIED OK [%s]: P(3,%d)>=%d (L=%d H=%d L12=%d mode=%s shard=%d/%d) | "
               "shapes=%llu skels=%llu (slackNeg=%llu p1=%llu cleanCapNeg=%llu cleanKraft=%llu "
               "sealedVault=%llu slopVault=%llu noRoot=%llu dfs=%llu) | "
               "dfsNodes=%llu (need=%llu branch=%llu partialL12=%llu leaves=%llu "
               "[kraft=%llu cycle=%llu l12=%llu k3=%llu vault=%llu]) | bytes=%llu time=%.3fs\n",
               rd.isBinary ? "BIN" : "TEXT",
               v.N, v.L + 1, v.L, v.H, v.L12,
               v.mode == MODE_SLOP ? "slop" : "zero_slop",
               v.shard, v.nshards,
               (unsigned long long)v.shapesDone, (unsigned long long)v.skelsDone,
               (unsigned long long)v.cntSlackNeg, (unsigned long long)v.cntP1,
               (unsigned long long)v.cntCleanCapNeg, (unsigned long long)v.cntCleanKraft,
               (unsigned long long)v.cntSealedVault, (unsigned long long)v.cntSlopVault,
               (unsigned long long)v.cntNoValidRoot, (unsigned long long)v.cntDfsUnsat,
               (unsigned long long)totalDfsNodes,
               (unsigned long long)v.cntDfsNeed, (unsigned long long)v.cntDfsBranch,
               (unsigned long long)v.cntDfsPartial, (unsigned long long)totalLeaves,
               (unsigned long long)v.cntLeafKraft, (unsigned long long)v.cntLeafCycle,
               (unsigned long long)v.cntLeafL12, (unsigned long long)v.cntLeafK3,
               (unsigned long long)v.cntLeafVault,
               (unsigned long long)rd.bytesRead, elapsed);
        return 0;
    } catch (const exception& e) {
        fail(e.what());
    }
}
