/* Solveur cartes ouvertes d'une misere a UN declarant, sans atout : la defense
 * (les 3 autres, ensemble) peut-elle FORCER le declarant a prendre au moins un
 * pli ? 1 = oui, 0 = non, -1 = limite de noeuds. Carte = couleur*13+rang.
 * Charge par scripts/moine_replay.py (ctypes), verifie la-bas contre une
 * recherche naive. Coupe sure : si le declarant n'entame pas et que, dans
 * chaque couleur, sa i-eme plus petite carte a au plus i-1 cartes adverses
 * en dessous, il passe toujours (il joue la plus haute sous l'entame). */
#include <stdint.h>
#include <stdlib.h>
typedef uint64_t u64;
#define TT_BITS 20
typedef struct { u64 k0, k1; int8_t tag, val; } Entry; /* tag 0 = vide */
static Entry *tt;
static u64 H[4];
static int tc[4], lead, decl, aborted;
static long long nodes, limit_;

static inline u64 sm(int s) { return 0x1FFFULL << (13 * s); }
static inline int hi(u64 x) { return 63 - __builtin_clzll(x); }
static inline int lo(u64 x) { return __builtin_ctzll(x); }

static int suit_safe(int s) {
    u64 d = H[decl] & sm(s), o = (H[0] | H[1] | H[2] | H[3]) & ~H[decl] & sm(s);
    for (int i = 0; d; i++, d &= d - 1)
        if (__builtin_popcountll(o & ((1ULL << lo(d)) - 1)) > i) return 0;
    return 1;
}

static void key(u64 *k0, u64 *k1) {
    u64 k[2] = {0, 0}, all = H[0] | H[1] | H[2] | H[3];
    for (int s = 0; s < 4; s++) {
        u64 m = all & sm(s), part = 0;
        int n = 0;
        for (; m; n++) {
            int c = hi(m), o = 0;
            m ^= 1ULL << c;
            while (!(H[o] >> c & 1)) o++;
            part = part << 2 | (u64)o;
        }
        k[s >> 1] = k[s >> 1] << 30 | part << 4 | (u64)n;
    }
    *k0 = k[0]; *k1 = k[1];
}

static int best_idx(int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (tc[i] / 13 == tc[b] / 13 && tc[i] > tc[b]) b = i;
    return b;
}

static int node(int n);

static int play(int seat, int c, int n) {
    H[seat] ^= 1ULL << c;
    tc[n] = c;
    int r = node(n + 1);
    H[seat] |= 1ULL << c;
    return r;
}

static int node(int n) {
    if (aborted) return 0;
    if (++nodes > limit_) { aborted = 1; return 0; }
    if (n == 4) {
        int w = (lead + best_idx(4)) & 3;
        if (w == decl) return 1;
        if (!(H[0] | H[1] | H[2] | H[3])) return 0;
        int t[4] = {tc[0], tc[1], tc[2], tc[3]}, l = lead;
        lead = w;
        int r = node(0);
        lead = l;
        for (int i = 0; i < 4; i++) tc[i] = t[i];
        return r;
    }
    int seat = (lead + n) & 3, unsafe[4] = {1, 1, 1, 1};
    u64 k0 = 0, k1 = 0;
    Entry *e = NULL;
    int tag = 1 + lead + 4 * decl;
    if (n == 0) {
        if (!(H[0] | H[1] | H[2] | H[3])) return 0;
        if (lead != decl) {
            int any = 0;
            for (int s = 0; s < 4; s++) any |= unsafe[s] = !suit_safe(s);
            if (!any) return 0;
        }
        key(&k0, &k1);
        u64 h = (k0 * 0x9E3779B97F4A7C15ULL) ^ (k1 * 0xC2B2AE3D27D4EB4FULL) ^ (u64)tag * 0x165667B19E3779F9ULL;
        e = &tt[(h ^ h >> 29) * 0xBF58476D1CE4E5B9ULL >> (64 - TT_BITS)];
        if (e->tag == tag && e->k0 == k0 && e->k1 == k1) return e->val;
    }
    u64 m = H[seat];
    int follow = n > 0 && (m & sm(tc[0] / 13));
    if (follow) m &= sm(tc[0] / 13);
    int mv[13], nm = 0, r;
    if (seat == decl && n > 0) {
        if (follow) {
            u64 under = m & ((1ULL << tc[best_idx(n)]) - 1);
            if (under) mv[nm++] = hi(under);
            else if (n == 3) return 1;
            else for (; m; m &= m - 1) mv[nm++] = lo(m);
        } else
            for (int s = 0; s < 4; s++)
                if (m & sm(s)) mv[nm++] = hi(m & sm(s));
        r = 1;
        for (int i = 0; i < nm && r; i++) r = play(seat, mv[i], n);
        return r;
    }
    /* cartes equivalentes : la carte en jeu juste au-dessus est dans la meme main */
    u64 all = H[0] | H[1] | H[2] | H[3];
    for (int i = 0; i < n; i++) all |= 1ULL << tc[i];
    for (int pass = 0; pass < 2; pass++)
        for (int s = 0; s < 4; s++) {
            int first = (H[decl] & sm(s)) && unsafe[s];
            if (first == pass) continue; /* pass 0 : couleurs attaquables d'abord */
            for (u64 x = m & sm(s); x; x &= x - 1) {
                int c = lo(x);
                u64 above = all & sm(s) & ~((2ULL << c) - 1);
                if (above && (H[seat] >> lo(above) & 1)) continue;
                mv[nm++] = c;
            }
        }
    r = seat == decl; /* declarant a l'entame : il cherche un 0 */
    for (int i = 0; i < nm; i++) {
        int v = play(seat, mv[i], n);
        if (seat == decl ? !v : v) { r = v; break; }
    }
    if (e && !aborted) { e->k0 = k0; e->k1 = k1; e->tag = (int8_t)tag; e->val = (int8_t)r; }
    return r;
}

/* hands : cartes encore en main ; trick : les n cartes du pli en cours (n <= 4), entame par leader */
int misere_falls(const u64 *hands, int declarer, int leader, int n, const int *trick, long long limit) {
    if (!tt) tt = calloc(1u << TT_BITS, sizeof(Entry));
    for (int i = 0; i < 4; i++) H[i] = hands[i];
    for (int i = 0; i < n; i++) tc[i] = trick[i];
    decl = declarer; lead = leader; nodes = 0; limit_ = limit; aborted = 0;
    int r = node(n);
    return aborted ? -1 : r;
}
