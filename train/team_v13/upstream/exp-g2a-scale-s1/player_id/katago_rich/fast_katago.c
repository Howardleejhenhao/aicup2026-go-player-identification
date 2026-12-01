/* Bit-exact C99 implementation of KataGo 19x19 Board + Ladder Search + V14 Input Features
 * Matches KataGo-1.15.0/python/{board.py,features.py,gamestate.py} bit-for-bit on Japanese rules.
 * Compile: gcc -O3 -shared -fPIC fast_katago.c -o libfast_katago.so
 */
#include <stdint.h>
#include <string.h>
#include <stdbool.h>

#define BSIZE 19
#define DY 20
#define ARRSIZE 421  /* (19+1)*(19+2)+1 */
#define EMPTY 0
#define BLACK 1
#define WHITE 2
#define WALL  3
#define PASS_LOC 0

static const int ADJ[4] = {-DY, -1, 1, DY};

typedef struct {
    int8_t  board[ARRSIZE];
    int16_t group_head[ARRSIZE];
    int16_t group_stone_count[ARRSIZE];
    int16_t group_liberty_count[ARRSIZE];
    int16_t group_next[ARRSIZE];
    int16_t group_prev[ARRSIZE];
    int16_t simple_ko_point; /* -1 for None */
    int8_t  pla;
    int32_t num_captures_made[3];
    int32_t num_non_pass_moves_made[3];
} Board;

typedef struct {
    int8_t  pla;
    int16_t loc;
    int16_t simple_ko_point;
    uint8_t cap_mask;
    uint8_t self_cap;
    int32_t old_cap[3];
    int32_t old_nonpass[3];
} MoveRecord;

static inline int get_opp(int pla) { return 3 - pla; }
static inline int loc_xy(int x, int y) { return (x + 1) + DY * (y + 1); }
static inline int loc_to_pos(int loc) { return ((loc / DY) - 1) * BSIZE + ((loc % DY) - 1); }

static inline bool is_on_board(const Board *b, int loc) {
    return loc >= 0 && loc < ARRSIZE && b->board[loc] != WALL;
}

static inline bool is_adjacent(int l1, int l2) {
    int d = l1 - l2;
    return d == -DY || d == -1 || d == 1 || d == DY;
}

static inline bool is_group_adjacent(const Board *b, int head, int loc) {
    return b->group_head[loc - DY] == head ||
           b->group_head[loc - 1]  == head ||
           b->group_head[loc + 1]  == head ||
           b->group_head[loc + DY] == head;
}

static void board_init(Board *b) {
    memset(b, 0, sizeof(Board));
    b->pla = BLACK;
    b->simple_ko_point = -1;
    for (int i = -1; i <= BSIZE; i++) {
        b->board[loc_xy(i, -1)] = WALL;
        b->board[loc_xy(i, BSIZE)] = WALL;
        b->board[loc_xy(-1, i)] = WALL;
        b->board[loc_xy(BSIZE, i)] = WALL;
    }
    b->group_head[0] = -1;
    b->group_next[0] = -1;
    b->group_prev[0] = -1;
}

static inline void change_surrounding_liberties(Board *b, int loc, int pla, int delta) {
    int a0 = loc - DY, a1 = loc - 1, a2 = loc + 1, a3 = loc + DY;
    int h0 = b->group_head[a0], h1 = b->group_head[a1], h2 = b->group_head[a2], h3 = b->group_head[a3];
    if (b->board[a0] == pla) b->group_liberty_count[h0] += delta;
    if (b->board[a1] == pla && h1 != h0) b->group_liberty_count[h1] += delta;
    if (b->board[a2] == pla && h2 != h0 && h2 != h1) b->group_liberty_count[h2] += delta;
    if (b->board[a3] == pla && h3 != h0 && h3 != h1 && h3 != h2) b->group_liberty_count[h3] += delta;
}

static void merge_unsafe(Board *b, int loc0, int loc1) {
    int p, c;
    if (b->group_stone_count[b->group_head[loc0]] >= b->group_stone_count[b->group_head[loc1]]) {
        p = loc0; c = loc1;
    } else {
        c = loc0; p = loc1;
    }
    int phead = b->group_head[p];
    int chead = b->group_head[c];
    if (phead == chead) return;

    int new_stones = b->group_stone_count[phead] + b->group_stone_count[chead];
    int new_libs = b->group_liberty_count[phead];
    int loc = c;
    do {
        int a0 = loc - DY, a1 = loc - 1, a2 = loc + 1, a3 = loc + DY;
        if (b->board[a0] == EMPTY && !is_group_adjacent(b, phead, a0)) new_libs++;
        if (b->board[a1] == EMPTY && !is_group_adjacent(b, phead, a1)) new_libs++;
        if (b->board[a2] == EMPTY && !is_group_adjacent(b, phead, a2)) new_libs++;
        if (b->board[a3] == EMPTY && !is_group_adjacent(b, phead, a3)) new_libs++;
        b->group_head[loc] = (int16_t)phead;
        loc = b->group_next[loc];
    } while (loc != c);

    b->group_stone_count[chead] = 0;
    b->group_liberty_count[chead] = 0;
    b->group_stone_count[phead] = (int16_t)new_stones;
    b->group_liberty_count[phead] = (int16_t)new_libs;

    int plast = b->group_prev[phead];
    int clast = b->group_prev[chead];
    b->group_next[clast] = (int16_t)phead;
    b->group_next[plast] = (int16_t)chead;
    b->group_prev[chead] = (int16_t)plast;
    b->group_prev[phead] = (int16_t)clast;
}

static void remove_unsafe(Board *b, int group) {
    int head = b->group_head[group];
    int pla = b->board[group];
    int opp = get_opp(pla);
    int loc = group;
    do {
        int a0 = loc - DY, a1 = loc - 1, a2 = loc + 1, a3 = loc + DY;
        int h0 = b->group_head[a0], h1 = b->group_head[a1], h2 = b->group_head[a2], h3 = b->group_head[a3];
        if (b->board[a0] == opp) b->group_liberty_count[h0]++;
        if (b->board[a1] == opp && h1 != h0) b->group_liberty_count[h1]++;
        if (b->board[a2] == opp && h2 != h0 && h2 != h1) b->group_liberty_count[h2]++;
        if (b->board[a3] == opp && h3 != h0 && h3 != h1 && h3 != h2) b->group_liberty_count[h3]++;
        int next_loc = b->group_next[loc];
        b->board[loc] = EMPTY;
        b->group_head[loc] = 0;
        b->group_next[loc] = 0;
        b->group_prev[loc] = 0;
        loc = next_loc;
    } while (loc != group);
    b->group_stone_count[head] = 0;
    b->group_liberty_count[head] = 0;
}

static void add_unsafe(Board *b, int pla, int loc) {
    int opp = get_opp(pla);
    b->board[loc] = (int8_t)pla;
    b->group_head[loc] = (int16_t)loc;
    b->group_stone_count[loc] = 1;
    int a0 = loc - DY, a1 = loc - 1, a2 = loc + 1, a3 = loc + DY;
    int libs = (b->board[a0] == EMPTY) + (b->board[a1] == EMPTY) +
               (b->board[a2] == EMPTY) + (b->board[a3] == EMPTY);
    b->group_liberty_count[loc] = (int16_t)libs;
    b->group_next[loc] = (int16_t)loc;
    b->group_prev[loc] = (int16_t)loc;

    int h0 = b->group_head[a0], h1 = b->group_head[a1], h2 = b->group_head[a2], h3 = b->group_head[a3];
    if (b->board[a0] == BLACK || b->board[a0] == WHITE) b->group_liberty_count[h0]--;
    if ((b->board[a1] == BLACK || b->board[a1] == WHITE) && h1 != h0) b->group_liberty_count[h1]--;
    if ((b->board[a2] == BLACK || b->board[a2] == WHITE) && h2 != h0 && h2 != h1) b->group_liberty_count[h2]--;
    if ((b->board[a3] == BLACK || b->board[a3] == WHITE) && h3 != h0 && h3 != h1 && h3 != h2) b->group_liberty_count[h3]--;

    if (b->board[a0] == pla) merge_unsafe(b, loc, a0);
    if (b->board[a1] == pla) merge_unsafe(b, loc, a1);
    if (b->board[a2] == pla) merge_unsafe(b, loc, a2);
    if (b->board[a3] == pla) merge_unsafe(b, loc, a3);

    int opp_cap = 0, caploc = 0;
    if (b->board[a0] == opp && b->group_liberty_count[b->group_head[a0]] == 0) {
        opp_cap += b->group_stone_count[b->group_head[a0]]; caploc = a0; remove_unsafe(b, a0);
    }
    if (b->board[a1] == opp && b->group_liberty_count[b->group_head[a1]] == 0) {
        opp_cap += b->group_stone_count[b->group_head[a1]]; caploc = a1; remove_unsafe(b, a1);
    }
    if (b->board[a2] == opp && b->group_liberty_count[b->group_head[a2]] == 0) {
        opp_cap += b->group_stone_count[b->group_head[a2]]; caploc = a2; remove_unsafe(b, a2);
    }
    if (b->board[a3] == opp && b->group_liberty_count[b->group_head[a3]] == 0) {
        opp_cap += b->group_stone_count[b->group_head[a3]]; caploc = a3; remove_unsafe(b, a3);
    }

    int pla_cap = 0;
    if (b->group_liberty_count[b->group_head[loc]] == 0) {
        pla_cap += b->group_stone_count[b->group_head[loc]];
        remove_unsafe(b, loc);
    }

    b->num_captures_made[pla] += pla_cap;
    b->num_captures_made[opp] += opp_cap;
    b->num_non_pass_moves_made[pla] += 1;

    if (opp_cap == 1 && b->group_stone_count[b->group_head[loc]] == 1 && b->group_liberty_count[b->group_head[loc]] == 1)
        b->simple_ko_point = (int16_t)caploc;
    else
        b->simple_ko_point = -1;
}

static bool would_be_single_stone_suicide(const Board *b, int pla, int loc) {
    int opp = get_opp(pla);
    int a0 = loc - DY, a1 = loc - 1, a2 = loc + 1, a3 = loc + DY;
    if (b->board[a0] == EMPTY || (b->board[a0] == opp && b->group_liberty_count[b->group_head[a0]] == 1) ||
        b->board[a1] == EMPTY || (b->board[a1] == opp && b->group_liberty_count[b->group_head[a1]] == 1) ||
        b->board[a2] == EMPTY || (b->board[a2] == opp && b->group_liberty_count[b->group_head[a2]] == 1) ||
        b->board[a3] == EMPTY || (b->board[a3] == opp && b->group_liberty_count[b->group_head[a3]] == 1))
        return false;
    if (b->board[a0] == pla || b->board[a1] == pla || b->board[a2] == pla || b->board[a3] == pla)
        return false;
    return true;
}

static bool would_be_legal(const Board *b, int pla, int loc) {
    if (pla != BLACK && pla != WHITE) return false;
    if (loc == PASS_LOC) return true;
    if (!is_on_board(b, loc)) return false;
    if (b->board[loc] != EMPTY) return false;
    if (would_be_single_stone_suicide(b, pla, loc)) return false;
    if (loc == b->simple_ko_point) return false;
    return true;
}

static void play_unsafe(Board *b, int pla, int loc) {
    if (loc == PASS_LOC) {
        b->simple_ko_point = -1;
        b->pla = (int8_t)get_opp(pla);
    } else {
        add_unsafe(b, pla, loc);
        b->pla = (int8_t)get_opp(pla);
    }
}

static int flood_fill_helper(Board *b, int head, int tail_target, int loc, int pla) {
    b->board[loc] = (int8_t)pla;
    b->group_head[loc] = (int16_t)head;
    b->group_stone_count[head]++;
    b->group_next[loc] = (int16_t)tail_target;
    b->group_prev[tail_target] = (int16_t)loc;
    change_surrounding_liberties(b, loc, get_opp(pla), -1);
    int next_tail = loc;
    for (int i = 0; i < 4; i++) {
        int adj = loc + ADJ[i];
        if (b->board[adj] == EMPTY)
            next_tail = flood_fill_helper(b, head, next_tail, adj, pla);
    }
    return next_tail;
}

static void flood_fill_stones(Board *b, int pla, int loc) {
    int head = loc;
    b->group_liberty_count[head] = 0;
    b->group_stone_count[head] = 0;
    int front = flood_fill_helper(b, head, head, head, pla);
    b->group_next[head] = (int16_t)front;
    b->group_prev[front] = (int16_t)head;
}

static int rebuild_chain_helper(Board *b, int head, int tail_target, int loc, int pla) {
    for (int i = 0; i < 4; i++) {
        int nl = loc + ADJ[i];
        if (b->board[nl] == EMPTY && !is_group_adjacent(b, head, nl))
            b->group_liberty_count[head]++;
    }
    b->group_head[loc] = (int16_t)head;
    b->group_stone_count[head]++;
    b->group_next[loc] = (int16_t)tail_target;
    b->group_prev[tail_target] = (int16_t)loc;
    int next_tail = loc;
    for (int i = 0; i < 4; i++) {
        int adj = loc + ADJ[i];
        if (b->board[adj] == pla && b->group_head[adj] != head)
            next_tail = rebuild_chain_helper(b, head, next_tail, adj, pla);
    }
    return next_tail;
}

static void rebuild_chain(Board *b, int pla, int loc) {
    int head = loc;
    b->group_liberty_count[head] = 0;
    b->group_stone_count[head] = 0;
    int front = rebuild_chain_helper(b, head, head, head, pla);
    b->group_next[head] = (int16_t)front;
    b->group_prev[front] = (int16_t)head;
}

static MoveRecord play_recorded_unsafe(Board *b, int pla, int loc) {
    MoveRecord r;
    r.pla = (int8_t)pla;
    r.loc = (int16_t)loc;
    r.simple_ko_point = b->simple_ko_point;
    r.cap_mask = 0;
    int opp = get_opp(pla);
    for (int i = 0; i < 4; i++) {
        int adj = loc + ADJ[i];
        if (b->board[adj] == opp && b->group_liberty_count[b->group_head[adj]] == 1)
            r.cap_mask |= (uint8_t)(1u << i);
    }
    memcpy(r.old_cap, b->num_captures_made, sizeof(r.old_cap));
    memcpy(r.old_nonpass, b->num_non_pass_moves_made, sizeof(r.old_nonpass));
    play_unsafe(b, pla, loc);
    r.self_cap = (b->board[loc] == EMPTY) ? 1 : 0;
    return r;
}

static void undo_move(Board *b, const MoveRecord *r) {
    int pla = r->pla;
    int loc = r->loc;
    int opp = get_opp(pla);
    b->simple_ko_point = r->simple_ko_point;
    b->pla = (int8_t)pla;
    memcpy(b->num_captures_made, r->old_cap, sizeof(r->old_cap));
    memcpy(b->num_non_pass_moves_made, r->old_nonpass, sizeof(r->old_nonpass));
    if (loc == PASS_LOC) return;

    for (int i = 0; i < 4; i++) {
        if (r->cap_mask & (1u << i)) {
            int adj = loc + ADJ[i];
            if (b->board[adj] == EMPTY) flood_fill_stones(b, opp, adj);
        }
    }
    if (r->self_cap) flood_fill_stones(b, pla, loc);

    b->board[loc] = EMPTY;
    int head = b->group_head[loc];
    int stone_count = b->group_stone_count[head];
    b->group_stone_count[head] = 0;
    b->group_liberty_count[head] = 0;
    change_surrounding_liberties(b, loc, opp, +1);

    if (stone_count > 1) {
        int cur = loc;
        do {
            b->group_head[cur] = PASS_LOC;
            cur = b->group_next[cur];
        } while (cur != loc);
        for (int i = 0; i < 4; i++) {
            int adj = loc + ADJ[i];
            if (b->board[adj] == pla && b->group_head[adj] == PASS_LOC)
                rebuild_chain(b, pla, adj);
        }
    }
    b->group_head[loc] = 0;
    b->group_next[loc] = 0;
    b->group_prev[loc] = 0;
}

static int find_liberties(const Board *b, int loc, int16_t *buf, int n) {
    int cur = loc;
    do {
        for (int i = 0; i < 4; i++) {
            int lib = cur + ADJ[i];
            if (b->board[lib] == EMPTY) {
                bool dup = false;
                for (int j = 0; j < n; j++) {
                    if (buf[j] == lib) { dup = true; break; }
                }
                if (!dup) buf[n++] = (int16_t)lib;
            }
        }
        cur = b->group_next[cur];
    } while (cur != loc);
    return n;
}

static int find_liberty_gaining_captures(const Board *b, int loc, int16_t *buf, int n) {
    int pla = b->board[loc];
    int opp = get_opp(pla);
    int16_t checked[361];
    int n_checked = 0;
    int cur = loc;
    do {
        for (int i = 0; i < 4; i++) {
            int adj = cur + ADJ[i];
            if (b->board[adj] == opp) {
                int head = b->group_head[adj];
                if (b->group_liberty_count[head] == 1) {
                    bool seen = false;
                    for (int j = 0; j < n_checked; j++) {
                        if (checked[j] == head) { seen = true; break; }
                    }
                    if (!seen) {
                        n = find_liberties(b, adj, buf, n);
                        if (n_checked < 361) checked[n_checked++] = (int16_t)head;
                    }
                }
            }
        }
        cur = b->group_next[cur];
    } while (cur != loc);
    return n;
}

static bool has_liberty_gaining_captures(const Board *b, int loc) {
    int pla = b->board[loc];
    int opp = get_opp(pla);
    int cur = loc;
    do {
        for (int i = 0; i < 4; i++) {
            int adj = cur + ADJ[i];
            if (b->board[adj] == opp && b->group_liberty_count[b->group_head[adj]] == 1)
                return true;
        }
        cur = b->group_next[cur];
    } while (cur != loc);
    return false;
}

static int count_immediate_liberties(const Board *b, int loc) {
    return (b->board[loc - DY] == EMPTY) + (b->board[loc - 1] == EMPTY) +
           (b->board[loc + 1] == EMPTY)  + (b->board[loc + DY] == EMPTY);
}

static bool would_be_ko_capture(const Board *b, int loc, int pla) {
    if (b->board[loc] != EMPTY) return false;
    int opp = get_opp(pla);
    int opp_cap_loc = -1;
    for (int i = 0; i < 4; i++) {
        int adj = loc + ADJ[i];
        if (b->board[adj] != WALL && b->board[adj] != opp) return false;
        if (b->board[adj] == opp && b->group_liberty_count[b->group_head[adj]] == 1) {
            if (opp_cap_loc != -1) return false;
            opp_cap_loc = adj;
        }
    }
    if (opp_cap_loc == -1) return false;
    return b->group_stone_count[b->group_head[opp_cap_loc]] == 1;
}

static int get_liberties_after_play(const Board *b, int pla, int loc, int max_libs) {
    int opp = get_opp(pla);
    int16_t libs[8];
    int n_libs = 0;
    int16_t cap_heads[4];
    int n_cap = 0;

    for (int i = 0; i < 4; i++) {
        int adj = loc + ADJ[i];
        if (b->board[adj] == EMPTY) {
            libs[n_libs++] = (int16_t)adj;
            if (n_libs >= max_libs) return max_libs;
        } else if (b->board[adj] == opp && b->group_liberty_count[b->group_head[adj]] == 1) {
            libs[n_libs++] = (int16_t)adj;
            if (n_libs >= max_libs) return max_libs;
            int head = b->group_head[adj];
            bool seen = false;
            for (int j = 0; j < n_cap; j++) if (cap_heads[j] == head) { seen = true; break; }
            if (!seen) cap_heads[n_cap++] = (int16_t)head;
        }
    }

    int16_t conn_heads[4];
    int n_conn = 0;
    for (int i = 0; i < 4; i++) {
        int adj = loc + ADJ[i];
        if (b->board[adj] == pla) {
            int head = b->group_head[adj];
            bool seen = false;
            for (int j = 0; j < n_conn; j++) if (conn_heads[j] == head) { seen = true; break; }
            if (!seen) {
                conn_heads[n_conn++] = (int16_t)head;
                int cur = adj;
                do {
                    for (int k = 0; k < 4; k++) {
                        int pl = cur + ADJ[k];
                        if (pl == loc) continue;
                        bool empty_after = (b->board[pl] == EMPTY);
                        if (!empty_after && b->board[pl] == opp) {
                            int ph = b->group_head[pl];
                            for (int j = 0; j < n_cap; j++) if (cap_heads[j] == ph) { empty_after = true; break; }
                        }
                        if (empty_after) {
                            bool dup = false;
                            for (int j = 0; j < n_libs; j++) if (libs[j] == pl) { dup = true; break; }
                            if (!dup) {
                                libs[n_libs++] = (int16_t)pl;
                                if (n_libs >= max_libs) return max_libs;
                            }
                        }
                    }
                    cur = b->group_next[cur];
                } while (cur != adj);
            }
        }
    }
    return n_libs;
}

static double count_heuristic_conn_libs(const Board *b, int loc, int pla) {
    double c = 0.0;
    for (int i = 0; i < 4; i++) {
        int adj = loc + ADJ[i];
        if (b->board[adj] == pla) {
            double v = (double)b->group_liberty_count[b->group_head[adj]] - 1.5;
            if (v > 0.0) c += v;
        }
    }
    return c;
}

#define MAX_LADDER_STACK 730
#define MAX_NODE_MOVES 361

static bool search_is_ladder_captured(Board *b, int loc, bool defender_first) {
    if (!is_on_board(b, loc)) return false;
    if (b->board[loc] != BLACK && b->board[loc] != WHITE) return false;
    int init_libs = b->group_liberty_count[b->group_head[loc]];
    if (init_libs > 2 || (defender_first && init_libs > 1)) return false;

    int pla = b->board[loc];
    int opp = get_opp(pla);

    static __thread int16_t move_lists[MAX_LADDER_STACK][MAX_NODE_MOVES];
    static __thread int16_t move_len[MAX_LADDER_STACK];
    static __thread int16_t move_cur[MAX_LADDER_STACK];
    static __thread MoveRecord records[MAX_LADDER_STACK];

    int stack_idx = 0;
    move_len[0] = 0;
    move_cur[0] = -1;
    bool return_value = false;
    bool returned_from_deeper = false;

    int16_t saved_ko = b->simple_ko_point;
    if (defender_first) b->simple_ko_point = -1;

    while (true) {
        if (stack_idx <= -1) {
            b->simple_ko_point = saved_ko;
            return return_value;
        }
        bool is_def = (defender_first && ((stack_idx & 1) == 0)) || (!defender_first && ((stack_idx & 1) == 1));

        if (move_cur[stack_idx] == -1) {
            int libs = b->group_liberty_count[b->group_head[loc]];
            if (!is_def && libs <= 1) { return_value = true; returned_from_deeper = true; stack_idx--; continue; }
            if (!is_def && libs >= 3) { return_value = false; returned_from_deeper = true; stack_idx--; continue; }
            if (is_def && libs >= 2)  { return_value = false; returned_from_deeper = true; stack_idx--; continue; }
            if (is_def && b->simple_ko_point != -1) { return_value = false; returned_from_deeper = true; stack_idx--; continue; }

            if (is_def) {
                int n = 0;
                n = find_liberty_gaining_captures(b, loc, move_lists[stack_idx], n);
                n = find_liberties(b, loc, move_lists[stack_idx], n);
                move_len[stack_idx] = (int16_t)n;
            } else {
                int n = find_liberties(b, loc, move_lists[stack_idx], 0);
                move_len[stack_idx] = (int16_t)n;
                int m0 = move_lists[stack_idx][0];
                int m1 = move_lists[stack_idx][1];
                double l0 = (double)count_immediate_liberties(b, m0);
                double l1 = (double)count_immediate_liberties(b, m1);

                if (l0 == 0.0 && l1 == 0.0 && would_be_ko_capture(b, m0, opp) && would_be_ko_capture(b, m1, opp)) {
                    if (get_liberties_after_play(b, pla, m0, 3) <= 2 && get_liberties_after_play(b, pla, m1, 3) <= 2) {
                        if (has_liberty_gaining_captures(b, loc)) {
                            return_value = true; returned_from_deeper = true; stack_idx--; continue;
                        }
                    }
                }
                if (!is_adjacent(m0, m1)) {
                    if (l0 >= 3.0 && l1 >= 3.0) {
                        return_value = false; returned_from_deeper = true; stack_idx--; continue;
                    } else if (l0 >= 3.0) {
                        move_lists[stack_idx][0] = (int16_t)m0;
                        move_len[stack_idx] = 1;
                    } else if (l1 >= 3.0) {
                        move_lists[stack_idx][0] = (int16_t)m1;
                        move_len[stack_idx] = 1;
                    }
                }
                if (move_len[stack_idx] > 1) {
                    l0 += count_heuristic_conn_libs(b, m0, pla);
                    l1 += count_heuristic_conn_libs(b, m1, pla);
                    if (l1 > l0) {
                        move_lists[stack_idx][0] = (int16_t)m1;
                        move_lists[stack_idx][1] = (int16_t)m0;
                    }
                }
            }
            move_cur[stack_idx] = 0;
        } else {
            if (returned_from_deeper) undo_move(b, &records[stack_idx]);
            if (is_def && !return_value) { returned_from_deeper = true; stack_idx--; continue; }
            if (!is_def && return_value) { returned_from_deeper = true; stack_idx--; continue; }
            move_cur[stack_idx]++;
        }

        if (move_cur[stack_idx] >= move_len[stack_idx]) {
            return_value = is_def;
            returned_from_deeper = true;
            stack_idx--;
            continue;
        }

        int mv = move_lists[stack_idx][move_cur[stack_idx]];
        int p = is_def ? pla : opp;
        if (!would_be_legal(b, p, mv)) {
            return_value = is_def;
            returned_from_deeper = false;
            continue;
        }

        records[stack_idx] = play_recorded_unsafe(b, p, mv);
        stack_idx++;
        move_cur[stack_idx] = -1;
        move_len[stack_idx] = 0;
    }
}

static int search_ladder_attacker_first_2libs(Board *b, int loc, int16_t *working) {
    if (!is_on_board(b, loc)) return 0;
    if (b->board[loc] != BLACK && b->board[loc] != WHITE) return 0;
    if (b->group_liberty_count[b->group_head[loc]] != 2) return 0;
    int pla = b->board[loc];
    int opp = get_opp(pla);
    int16_t moves[4];
    find_liberties(b, loc, moves, 0);
    int n_work = 0;
    for (int i = 0; i < 2; i++) {
        int m = moves[i];
        if (would_be_legal(b, opp, m)) {
            MoveRecord rec = play_recorded_unsafe(b, opp, m);
            bool ok = search_is_ladder_captured(b, loc, true);
            undo_move(b, &rec);
            if (ok) working[n_work++] = (int16_t)m;
        }
    }
    return n_work;
}

static inline void set_bit(uint8_t *bp, int ch, int pos) {
    bp[ch * 46 + (pos >> 3)] |= (uint8_t)(0x80u >> (pos & 7));
}

static void fill_ladders(const Board *b, int opp, uint8_t *bp, int ch_lad, bool fill_working) {
    int8_t solved[ARRSIZE]; /* -1 unknown, 0 false, 1 true */
    memset(solved, -1, sizeof(solved));
    Board copy;
    memcpy(&copy, b, sizeof(Board));

    for (int y = 0; y < BSIZE; y++) {
        for (int x = 0; x < BSIZE; x++) {
            int loc = loc_xy(x, y);
            int st = b->board[loc];
            if (st == BLACK || st == WHITE) {
                int head = b->group_head[loc];
                int libs = b->group_liberty_count[head];
                if (libs == 1 || libs == 2) {
                    int pos = y * BSIZE + x;
                    if (solved[head] != -1) {
                        if (solved[head] == 1) set_bit(bp, ch_lad, pos);
                    } else {
                        int16_t work[2];
                        int n_work = 0;
                        bool lad;
                        if (libs == 1) {
                            lad = search_is_ladder_captured(&copy, loc, true);
                        } else {
                            n_work = search_ladder_attacker_first_2libs(&copy, loc, work);
                            lad = (n_work > 0);
                        }
                        solved[head] = lad ? 1 : 0;
                        if (lad) {
                            set_bit(bp, ch_lad, pos);
                            if (fill_working && st == opp && libs > 1) {
                                for (int k = 0; k < n_work; k++) {
                                    set_bit(bp, 17, loc_to_pos(work[k]));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

static void fill_features_jp(
    const Board *b, const Board *prev_b, const Board *prev2_b,
    const int8_t *hist_pla, const int16_t *hist_loc, int move_idx,
    float white_komi, uint8_t *bp, float *gl
) {
    memset(bp, 0, 22 * 46);
    memset(gl, 0, 19 * sizeof(float));

    int pla = b->pla;
    int opp = get_opp(pla);

    for (int y = 0; y < BSIZE; y++) {
        for (int x = 0; x < BSIZE; x++) {
            int pos = y * BSIZE + x;
            int loc = loc_xy(x, y);
            int st = b->board[loc];
            set_bit(bp, 0, pos);
            if (st == pla) set_bit(bp, 1, pos);
            else if (st == opp) set_bit(bp, 2, pos);
            if (st == pla || st == opp) {
                int libs = b->group_liberty_count[b->group_head[loc]];
                if (libs == 1) set_bit(bp, 3, pos);
                else if (libs == 2) set_bit(bp, 4, pos);
                else if (libs == 3) set_bit(bp, 5, pos);
            }
        }
    }

    if (b->simple_ko_point != -1) {
        set_bit(bp, 6, loc_to_pos(b->simple_ko_point));
    }

    /* Last 5 alternating moves: ch 9..13 & gl 0..4 */
    int expected_pla[5] = {opp, pla, opp, pla, opp};
    for (int k = 0; k < 5; k++) {
        int idx = move_idx - 1 - k;
        if (idx < 0 || hist_pla[idx] != expected_pla[k]) break;
        int mloc = hist_loc[idx];
        if (mloc != PASS_LOC) set_bit(bp, 9 + k, loc_to_pos(mloc));
        else gl[k] = 1.0f;
    }

    /* Ladders: ch 14 (+17), 15, 16 */
    fill_ladders(b, opp, bp, 14, true);
    fill_ladders(prev_b, opp, bp, 15, false);
    fill_ladders(prev2_b, opp, bp, 16, false);

    /* Global inputs for RULES_JAPANESE */
    float white_self_komi = white_komi + (float)(b->num_non_pass_moves_made[BLACK] - b->num_non_pass_moves_made[WHITE]);
    float self_komi = (pla == WHITE) ? white_self_komi : -white_self_komi;
    if (self_komi > 362.0f) self_komi = 362.0f;
    if (self_komi < -362.0f) self_komi = -362.0f;
    gl[5] = self_komi / 20.0f;
    gl[9] = 1.0f;  /* SCORING_TERRITORY */
    gl[10] = 1.0f; /* TAX_SEKI */
}

static const int HANDI_YX[9][2] = {
    {3, 15}, {15, 3}, {3, 3}, {15, 15}, {9, 9}, {9, 3}, {9, 15}, {3, 9}, {15, 9}
};
static const int HANDI_IDX[10][9] = {
    {0}, {0},
    {0, 1},
    {0, 1, 2},
    {0, 1, 2, 3},
    {0, 1, 2, 3, 4},
    {0, 1, 2, 3, 5, 6},
    {0, 1, 2, 3, 5, 6, 4},
    {0, 1, 2, 3, 5, 6, 7, 8},
    {0, 1, 2, 3, 5, 6, 7, 8, 4},
};

int replay_game_c(
    const uint16_t *mv, int n_mv, int hd, int scol, int stride, int maxturn,
    uint8_t *out_B, float *out_G, int16_t *out_T, int16_t *out_P
) {
    if (n_mv > maxturn) n_mv = maxturn;
    Board b, b_prev, b_prev2;
    board_init(&b);
    float white_komi = (hd == 0) ? 6.5f : 0.5f;

    if (hd >= 2 && hd <= 9) {
        for (int i = 0; i < hd; i++) {
            int idx = HANDI_IDX[hd][i];
            int y = HANDI_YX[idx][0], x = HANDI_YX[idx][1];
            add_unsafe(&b, WHITE, loc_xy(x, y));
            b.simple_ko_point = -1;
        }
        b.pla = BLACK;
    }
    memcpy(&b_prev, &b, sizeof(Board));
    memcpy(&b_prev2, &b, sizeof(Board));

    int8_t hist_pla[512];
    int16_t hist_loc[512];
    int move_idx = 0;
    int own_cnt = 0;
    int out_n = 0;

    for (int t = 0; t < n_mv; t++) {
        int m = (int)mv[t];
        int is_w = (m >> 9);
        int pla = is_w ? WHITE : BLACK;
        int pt = m & 511;
        int loc = (pt >= 361) ? PASS_LOC : loc_xy(pt % 19, pt / 19);

        bool is_sel = false;
        if (is_w == scol) {
            if ((own_cnt % stride) == 0) is_sel = true;
            own_cnt++;
        }

        if (b.pla != pla) {
            b.pla = (int8_t)pla;
            /* Match gs.boards[-1] = gs.board.copy() when move_idx==0 -> prev/prev2 also mirror */
        }
        if (!would_be_legal(&b, pla, loc)) break;

        if (is_sel && pt < 361) {
            const Board *pb = (move_idx > 0) ? &b_prev : &b;
            const Board *p2b = (move_idx > 1) ? &b_prev2 : pb;
            fill_features_jp(
                &b, pb, p2b, hist_pla, hist_loc, move_idx, white_komi,
                out_B + out_n * (22 * 46), out_G + out_n * 19
            );
            out_T[out_n] = (int16_t)t;
            out_P[out_n] = (int16_t)pt;
            out_n++;
        }

        /* Save history before play: boards[move_idx] is board BEFORE move move_idx */
        memcpy(&b_prev2, &b_prev, sizeof(Board));
        memcpy(&b_prev, &b, sizeof(Board));
        if (move_idx < 512) {
            hist_pla[move_idx] = (int8_t)pla;
            hist_loc[move_idx] = (int16_t)loc;
        }
        play_unsafe(&b, pla, loc);
        move_idx++;
    }
    return out_n;
}
