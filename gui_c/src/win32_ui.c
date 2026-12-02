/*
 * LoopForge-1B Native Desktop Studio (Pure C99 Win32 GUI — Zero Ports, Zero Browser)
 * Communicates with the PyTorch CUDA engine directly via anonymous OS pipes (NDJSON).
 * Licensed under the Apache License, Version 2.0.
 */
#ifdef _WIN32

#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <windowsx.h>
#include <commctrl.h>
#include <dwmapi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core.h"
#include "ipc.h"
#include "json_mini.h"

#define WM_APP_IPC_LINE (WM_APP + 101)
#define TIMER_UI_REFRESH 1

/* Dark Obsidian Studio Palette */
#define COL_BG         RGB(9, 13, 22)
#define COL_SIDEBAR    RGB(13, 20, 34)
#define COL_HEADER     RGB(15, 22, 36)
#define COL_CARD       RGB(19, 28, 46)
#define COL_CARD2      RGB(24, 35, 56)
#define COL_CARD_HOV   RGB(30, 44, 70)
#define COL_INPUT      RGB(10, 16, 27)
#define COL_BORDER     RGB(38, 53, 82)
#define COL_TEXT       RGB(232, 239, 249)
#define COL_MUTED      RGB(140, 158, 188)
#define COL_CYAN       RGB(56, 189, 248)
#define COL_VIOLET     RGB(167, 139, 250)
#define COL_AMBER      RGB(251, 191, 36)
#define COL_EMERALD    RGB(52, 211, 153)
#define COL_ROSE       RGB(251, 113, 133)
#define COL_BTN_PRIM   RGB(14, 116, 194)
#define COL_BTN_PRIM_H RGB(28, 140, 224)
#define COL_BTN_OK     RGB(16, 148, 104)
#define COL_BTN_OK_H   RGB(26, 178, 126)

/* Control IDs for native dark EDIT inputs */
enum {
    IDC_A_DMODEL = 2001, IDC_A_DFF, IDC_A_HEADS, IDC_A_KVHEADS,
    IDC_A_CORE, IDC_A_LOOPS, IDC_A_PRE, IDC_A_CODA, IDC_A_SEQLEN,

    IDC_T_RUNNAME = 2101, IDC_T_TRAINBIN, IDC_T_VALBIN, IDC_T_ANNEALBIN,
    IDC_T_BS, IDC_T_GA, IDC_T_STEPS, IDC_T_MUONLR, IDC_T_ADAMLR, IDC_T_EVALINT,
    IDC_T_LOGBOX,

    IDC_P_MAXTOK = 2201, IDC_P_TEMP, IDC_P_TOPP, IDC_P_REPPEN,
    IDC_P_PROMPT, IDC_P_OUTPUT
};

/* Hit-tested custom UI actions */
enum {
    ACT_NONE = 0,
    ACT_TAB_0, ACT_TAB_1, ACT_TAB_2, ACT_TAB_3, ACT_TAB_4,
    ACT_PRESET_0, ACT_PRESET_1, ACT_PRESET_2,
    ACT_TOGGLE_QK, ACT_TOGGLE_PERI, ACT_TOGGLE_INJ, ACT_TOGGLE_LEMB, ACT_TOGGLE_TIE, ACT_TOGGLE_CKPT,
    ACT_SEND_TO_TRAINER,
    ACT_DATA_PREP_0, ACT_DATA_PREP_1, ACT_DATA_PREP_2, ACT_DATA_PREP_3, ACT_DATA_PREP_4,
    ACT_DATA_REFRESH,
    ACT_OPT_TOGGLE, ACT_SCHED_TOGGLE,
    ACT_TRAIN_START, ACT_TRAIN_SHOOTOUT, ACT_TRAIN_PAUSE, ACT_TRAIN_STOP,
    ACT_ARENA_REFRESH, ACT_ARENA_X_TOK, ACT_ARENA_X_TIME,
    ACT_ARENA_EVAL_BASE = 100,   /* + run index */
    ACT_ARENA_CHAT_BASE = 200,   /* + run index */
    ACT_PG_SEL_BASE = 300,       /* + run index */
    ACT_PG_LOOP_BASE = 400,      /* + 0..8 */
    ACT_PG_PROMPT_0 = 420, ACT_PG_PROMPT_1, ACT_PG_PROMPT_2, ACT_PG_PROMPT_3,
    ACT_PG_GENERATE = 430
};

typedef struct {
    RECT rc;
    int action;
    int style; /* 0=ghost, 1=primary, 2=success, 3=warn, 4=danger, 5=card, 6=pill */
} UIHit;

typedef struct {
    HWND hwnd;
    HFONT fTitle, fH2, fBold, fBody, fSmall, fMono, fMonoSm, fKpi;
    HBRUSH brInput, brCard;

    char project_root[512];
    char python_exe[512];
    LFIpcClient *ipc;

    int active_tab;          /* 0=Arch, 1=Data, 2=Trainer, 3=Arena, 4=Playground */
    int selected_preset;     /* 0,1,2 or -1 custom */
    LFModelConfig mcfg;
    LFArchStats mstats;
    LFTrainConfig tcfg;
    LFGpuTelemetry gpu;

    LFRunRecord runs[LF_MAX_RUNS];
    int n_runs;
    LFShardInfo shards[LF_MAX_SHARDS];
    int n_shards;

    /* Live training stream */
    LFMetricPoint live_pts[LF_MAX_POINTS];
    int n_live_pts;
    int live_max_steps;
    char log_buf[32768];

    /* Dataset job */
    int data_running;
    double data_progress;
    char data_msg[256];

    /* Arena */
    int arena_x_time; /* 0 = tokens_m, 1 = elapsed_s */

    /* Playground */
    int pg_selected_run;
    int pg_loop_override; /* 0 = Auto, 1..8 = override */
    int pg_generating;
    char pg_stats_line[256];

    /* Toast banner */
    char toast_msg[256];
    DWORD toast_until;

    /* Hit test table for current frame */
    UIHit hits[160];
    int n_hits;
    int hover_action;

    /* Child Win32 EDIT handles */
    HWND edA[9];
    HWND edT[11];
    HWND edP[6];
    int updating_edits;
} AppCtx;

static AppCtx G;

static const COLORREF SERIES_COLS[6] = {
    COL_CYAN, COL_VIOLET, COL_AMBER, COL_EMERALD, COL_ROSE, RGB(45, 212, 191)
};

static const char *DS_KEYS[5] = {
    "fineweb-edu", "fineweb-edu-hq", "tinystories", "wikitext-103", "eval-suite"
};
static const char *DS_TITLES[5] = {
    "FineWeb-Edu (sample-10BT)", "FineWeb-Edu Ultra-HQ (>=4.0)", "TinyStories Fiction",
    "WikiText-103 Articles", "Open-Source Eval Suite"
};
static const char *DS_REPOS[5] = {
    "HuggingFaceFW/fineweb-edu", "HuggingFaceFW/fineweb-edu", "roneneldan/TinyStories",
    "Salesforce/wikitext", "WT103 + HellaSwag + ARC-Easy"
};
static const char *DS_LIC[5] = {
    "ODC-By 1.0", "ODC-By 1.0", "CDLA-1.0", "CC-BY-SA", "MIT / CC-BY"
};

static const char *PG_PROMPTS[4] = {
    "Photosynthesis is the biological process by which plants convert sunlight into chemical energy. Specifically,",
    "In computer science, a hash table achieves O(1) average lookup time because",
    "The Industrial Revolution transformed human society in the 18th and 19th centuries by",
    "To solve a quadratic equation ax^2 + bx + c = 0, we can derive the quadratic formula step by step:\r\n1."
};

/* ---------- Utility helpers ---------- */

static void show_toast(const char *msg) {
    snprintf(G.toast_msg, sizeof(G.toast_msg), "%s", msg ? msg : "");
    G.toast_until = GetTickCount() + 3600;
    if (G.hwnd) InvalidateRect(G.hwnd, NULL, FALSE);
}

static void append_log(const char *line) {
    if (!line || !line[0]) return;
    size_t cur = strlen(G.log_buf);
    size_t add = strlen(line) + 3;
    if (cur + add >= sizeof(G.log_buf)) {
        size_t cut = sizeof(G.log_buf) / 3;
        char *nl = strchr(G.log_buf + cut, '\n');
        if (nl) {
            size_t rem = strlen(nl + 1);
            memmove(G.log_buf, nl + 1, rem + 1);
            cur = rem;
        } else {
            G.log_buf[0] = '\0';
            cur = 0;
        }
    }
    if (cur > 0) {
        G.log_buf[cur++] = '\r';
        G.log_buf[cur++] = '\n';
    }
    size_t n = strlen(line);
    if (cur + n + 1 < sizeof(G.log_buf)) {
        memcpy(G.log_buf + cur, line, n + 1);
    }
    if (G.edT[10]) {
        SetWindowTextA(G.edT[10], G.log_buf);
        int len = GetWindowTextLengthA(G.edT[10]);
        SendMessageA(G.edT[10], EM_SETSEL, (WPARAM)len, (LPARAM)len);
        SendMessageA(G.edT[10], EM_SCROLLCARET, 0, 0);
    }
}

static void refresh_disk_state(void) {
    G.n_runs = lf_scan_runs(G.project_root, G.runs, LF_MAX_RUNS);
    G.n_shards = lf_scan_shards(G.project_root, G.shards, LF_MAX_SHARDS);

    /* Default Playground selection to best-PPL checkpoint with weights */
    if (G.n_runs > 0 && (G.pg_selected_run < 0 || G.pg_selected_run >= G.n_runs || !G.runs[G.pg_selected_run].has_weights)) {
        int best_i = 0;
        double best_ppl = 1e18;
        for (int i = 0; i < G.n_runs; i++) {
            if (!G.runs[i].has_weights) continue;
            double p = (G.runs[i].fineweb_ppl > 0.0) ? G.runs[i].fineweb_ppl : 1e17;
            if (p < best_ppl) { best_ppl = p; best_i = i; }
        }
        G.pg_selected_run = best_i;
    }
}

static void add_hit(int x, int y, int w, int h, int action, int style) {
    if (G.n_hits >= 160) return;
    UIHit *ht = &G.hits[G.n_hits++];
    ht->rc.left = x; ht->rc.top = y; ht->rc.right = x + w; ht->rc.bottom = y + h;
    ht->action = action;
    ht->style = style;
}

static void set_edit_int(HWND h, int v) {
    char b[32]; snprintf(b, sizeof(b), "%d", v); SetWindowTextA(h, b);
}
static void set_edit_dbl(HWND h, double v, const char *fmt) {
    char b[32]; snprintf(b, sizeof(b), fmt, v); SetWindowTextA(h, b);
}
static int get_edit_int(HWND h, int defv) {
    char b[64]; GetWindowTextA(h, b, sizeof(b));
    char *e = NULL; long v = strtol(b, &e, 10);
    return (e != b) ? (int)v : defv;
}
static double get_edit_dbl(HWND h, double defv) {
    char b[64]; GetWindowTextA(h, b, sizeof(b));
    char *e = NULL; double v = strtod(b, &e);
    return (e != b) ? v : defv;
}

static void sync_arch_to_edits(void) {
    G.updating_edits = 1;
    set_edit_int(G.edA[0], G.mcfg.d_model);
    set_edit_int(G.edA[1], G.mcfg.d_ff);
    set_edit_int(G.edA[2], G.mcfg.n_heads);
    set_edit_int(G.edA[3], G.mcfg.n_kv_heads);
    set_edit_int(G.edA[4], G.mcfg.n_core);
    set_edit_int(G.edA[5], G.mcfg.n_loops);
    set_edit_int(G.edA[6], G.mcfg.n_prelude);
    set_edit_int(G.edA[7], G.mcfg.n_coda);
    set_edit_int(G.edA[8], G.mcfg.max_seq_len);
    G.updating_edits = 0;
    lf_estimate_arch(&G.mcfg, G.tcfg.micro_batch_size, G.mcfg.max_seq_len, G.tcfg.use_muon, &G.mstats);
}

static void read_edits_to_arch(void) {
    if (G.updating_edits) return;
    LFModelConfig tmp = G.mcfg;
    tmp.d_model = get_edit_int(G.edA[0], tmp.d_model);
    tmp.d_ff = get_edit_int(G.edA[1], tmp.d_ff);
    tmp.n_heads = get_edit_int(G.edA[2], tmp.n_heads);
    tmp.n_kv_heads = get_edit_int(G.edA[3], tmp.n_kv_heads);
    tmp.n_core = get_edit_int(G.edA[4], tmp.n_core);
    tmp.n_loops = get_edit_int(G.edA[5], tmp.n_loops);
    tmp.n_prelude = get_edit_int(G.edA[6], tmp.n_prelude);
    tmp.n_coda = get_edit_int(G.edA[7], tmp.n_coda);
    tmp.max_seq_len = get_edit_int(G.edA[8], tmp.max_seq_len);
    LFArchStats st;
    if (lf_estimate_arch(&tmp, G.tcfg.micro_batch_size, tmp.max_seq_len, G.tcfg.use_muon, &st)) {
        G.mcfg = tmp;
        G.mstats = st;
        InvalidateRect(G.hwnd, NULL, FALSE);
    }
}

static void sync_train_to_edits(void) {
    G.updating_edits = 1;
    SetWindowTextA(G.edT[0], G.tcfg.run_name);
    SetWindowTextA(G.edT[1], G.tcfg.dataset_train);
    SetWindowTextA(G.edT[2], G.tcfg.dataset_val);
    SetWindowTextA(G.edT[3], G.tcfg.dataset_anneal);
    set_edit_int(G.edT[4], G.tcfg.micro_batch_size);
    set_edit_int(G.edT[5], G.tcfg.grad_accum_steps);
    set_edit_int(G.edT[6], G.tcfg.max_steps);
    set_edit_dbl(G.edT[7], G.tcfg.muon_lr, "%.4f");
    set_edit_dbl(G.edT[8], G.tcfg.adam_lr, "%.4f");
    set_edit_int(G.edT[9], G.tcfg.eval_interval);
    G.updating_edits = 0;
}

static void read_edits_to_train(void) {
    if (G.updating_edits) return;
    GetWindowTextA(G.edT[0], G.tcfg.run_name, sizeof(G.tcfg.run_name));
    GetWindowTextA(G.edT[1], G.tcfg.dataset_train, sizeof(G.tcfg.dataset_train));
    GetWindowTextA(G.edT[2], G.tcfg.dataset_val, sizeof(G.tcfg.dataset_val));
    GetWindowTextA(G.edT[3], G.tcfg.dataset_anneal, sizeof(G.tcfg.dataset_anneal));
    G.tcfg.micro_batch_size = get_edit_int(G.edT[4], G.tcfg.micro_batch_size);
    G.tcfg.grad_accum_steps = get_edit_int(G.edT[5], G.tcfg.grad_accum_steps);
    G.tcfg.max_steps = get_edit_int(G.edT[6], G.tcfg.max_steps);
    G.tcfg.muon_lr = get_edit_dbl(G.edT[7], G.tcfg.muon_lr);
    G.tcfg.adam_lr = get_edit_dbl(G.edT[8], G.tcfg.adam_lr);
    G.tcfg.eval_interval = get_edit_int(G.edT[9], G.tcfg.eval_interval);
    if (G.tcfg.micro_batch_size < 1) G.tcfg.micro_batch_size = 1;
    if (G.tcfg.grad_accum_steps < 1) G.tcfg.grad_accum_steps = 1;
}

/* ---------- Drawing primitives ---------- */

static void draw_round_box(HDC dc, int x, int y, int w, int h, int rad, COLORREF fill, COLORREF border, int bw) {
    HBRUSH br = CreateSolidBrush(fill);
    HPEN pen = (bw > 0) ? CreatePen(PS_SOLID, bw, border) : (HPEN)GetStockObject(NULL_PEN);
    HGDIOBJ ob = SelectObject(dc, br);
    HGDIOBJ op = SelectObject(dc, pen);
    RoundRect(dc, x, y, x + w, y + h, rad, rad);
    SelectObject(dc, ob);
    SelectObject(dc, op);
    DeleteObject(br);
    if (bw > 0) DeleteObject(pen);
}

static void draw_text_rc(HDC dc, HFONT font, COLORREF col, const char *txt, int x, int y, int w, int h, UINT fmt) {
    HGDIOBJ of = SelectObject(dc, font);
    SetTextColor(dc, col);
    SetBkMode(dc, TRANSPARENT);
    RECT r = { x, y, x + w, y + h };
    DrawTextA(dc, txt, -1, &r, fmt | DT_NOPREFIX);
    SelectObject(dc, of);
}

static void draw_button(HDC dc, int x, int y, int w, int h, const char *label, int action, int style, int active_flag) {
    add_hit(x, y, w, h, action, style);
    int hov = (G.hover_action == action && action != ACT_NONE);
    COLORREF fill = COL_CARD2, border = COL_BORDER, text = COL_TEXT;
    if (style == 1) { /* primary */
        fill = hov ? COL_BTN_PRIM_H : COL_BTN_PRIM;
        border = COL_CYAN; text = RGB(255, 255, 255);
    } else if (style == 2) { /* success */
        fill = hov ? COL_BTN_OK_H : COL_BTN_OK;
        border = COL_EMERALD; text = RGB(255, 255, 255);
    } else if (style == 3) { /* warn */
        fill = hov ? RGB(68, 52, 18) : RGB(46, 36, 15);
        border = COL_AMBER; text = COL_AMBER;
    } else if (style == 4) { /* danger */
        fill = hov ? RGB(74, 24, 34) : RGB(52, 18, 25);
        border = COL_ROSE; text = COL_ROSE;
    } else if (style == 6) { /* toggle pill */
        fill = active_flag ? RGB(17, 50, 74) : (hov ? COL_CARD_HOV : COL_INPUT);
        border = active_flag ? COL_CYAN : COL_BORDER;
        text = active_flag ? COL_CYAN : COL_MUTED;
    } else {
        fill = active_flag ? RGB(22, 42, 68) : (hov ? COL_CARD_HOV : COL_CARD2);
        border = active_flag ? COL_CYAN : (hov ? COL_CYAN : COL_BORDER);
        text = active_flag ? RGB(255, 255, 255) : COL_TEXT;
    }
    draw_round_box(dc, x, y, w, h, 8, fill, border, 1);
    draw_text_rc(dc, G.fBold, text, label, x + 6, y, w - 12, h, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
}

static void draw_badge(HDC dc, int x, int y, int w, int h, const char *txt, COLORREF col, COLORREF bg) {
    draw_round_box(dc, x, y, w, h, h, bg, col, 1);
    draw_text_rc(dc, G.fMonoSm, col, txt, x + 4, y, w - 8, h, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
}

typedef struct {
    const char *label;
    COLORREF color;
    const double *xs;
    const double *ys;
    int n;
} ChartSeries;

static void draw_chart_box(HDC dc, int x, int y, int w, int h, const char *title,
                           const ChartSeries *series, int n_series,
                           const char *x_suffix, const char *empty_msg) {
    draw_round_box(dc, x, y, w, h, 10, COL_CARD, COL_BORDER, 1);
    draw_text_rc(dc, G.fH2, COL_TEXT, title, x + 14, y + 10, w - 28, 22, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    int cx = x + 12, cy = y + 38, cw = w - 24, ch = h - 50;
    draw_round_box(dc, cx, cy, cw, ch, 8, COL_INPUT, COL_BORDER, 1);

    int total_pts = 0;
    double xMin = 1e18, xMax = -1e18, yMin = 1e18, yMax = -1e18;
    for (int s = 0; s < n_series; s++) {
        for (int i = 0; i < series[s].n; i++) {
            double xv = series[s].xs[i], yv = series[s].ys[i];
            if (xv < xMin) xMin = xv;
            if (xv > xMax) xMax = xv;
            if (yv < yMin) yMin = yv;
            if (yv > yMax) yMax = yv;
            total_pts++;
        }
    }
    if (total_pts == 0) {
        draw_text_rc(dc, G.fMonoSm, COL_MUTED, empty_msg, cx, cy, cw, ch, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        return;
    }
    if (xMax <= xMin) xMax = xMin + 1.0;
    if (yMax <= yMin) { yMin -= 0.5; yMax += 0.5; }
    double yp = (yMax - yMin) * 0.10;
    yMin -= yp; yMax += yp;

    int pl = cx + 52, pr = cx + cw - 14, pt = cy + 28, pb = cy + ch - 24;
    int pw = pr - pl, ph = pb - pt;
    if (pw < 20 || ph < 20) return;

    /* Grid lines & axis ticks */
    HPEN gpen = CreatePen(PS_SOLID, 1, RGB(26, 38, 60));
    HGDIOBJ op = SelectObject(dc, gpen);
    for (int i = 0; i <= 4; i++) {
        double yv = yMin + (i / 4.0) * (yMax - yMin);
        int py = pb - (int)((i / 4.0) * ph);
        MoveToEx(dc, pl, py, NULL); LineTo(dc, pr, py);
        char lbl[24]; snprintf(lbl, sizeof(lbl), "%.2f", yv);
        draw_text_rc(dc, G.fMonoSm, COL_MUTED, lbl, cx + 2, py - 8, 46, 16, DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
    }
    for (int i = 0; i <= 4; i++) {
        double xv = xMin + (i / 4.0) * (xMax - xMin);
        int px = pl + (int)((i / 4.0) * pw);
        char lbl[24];
        if (xMax - xMin >= 10.0) snprintf(lbl, sizeof(lbl), "%.0f%s", xv, x_suffix);
        else snprintf(lbl, sizeof(lbl), "%.1f%s", xv, x_suffix);
        draw_text_rc(dc, G.fMonoSm, COL_MUTED, lbl, px - 26, pb + 4, 52, 16, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    }
    SelectObject(dc, op);
    DeleteObject(gpen);

    /* Legend (compact labels with automatic 2-row wrap so all series fit cleanly) */
    int lx = pl, ly = cy + 6;
    for (int s = 0; s < n_series; s++) {
        if (series[s].n == 0) continue;
        const char *short_lbl = series[s].label;
        if (strncmp(short_lbl, "arena-chrono-", 13) == 0) short_lbl += 13;
        else if (strncmp(short_lbl, "arena-", 6) == 0) short_lbl += 6;
        else if (strncmp(short_lbl, "champion-1b-chrono-", 19) == 0) short_lbl = "champion-200m-x5";
        int item_w = (int)strlen(short_lbl) * 7 + 22;
        if (lx + item_w > pr && lx > pl) { lx = pl; ly += 15; }
        RECT sw = { lx, ly + 2, lx + 10, ly + 12 };
        HBRUSH sb = CreateSolidBrush(series[s].color);
        FillRect(dc, &sw, sb);
        DeleteObject(sb);
        draw_text_rc(dc, G.fMonoSm, COL_TEXT, short_lbl, lx + 14, ly, item_w - 14, 15, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        lx += item_w + 6;
    }

    /* Series polylines + points */
    for (int s = 0; s < n_series; s++) {
        if (series[s].n == 0) continue;
        HPEN spen = CreatePen(PS_SOLID, 2, series[s].color);
        HBRUSH sbr = CreateSolidBrush(series[s].color);
        HGDIOBJ op2 = SelectObject(dc, spen);
        HGDIOBJ ob2 = SelectObject(dc, sbr);
        for (int i = 0; i < series[s].n; i++) {
            int px = pl + (int)(((series[s].xs[i] - xMin) / (xMax - xMin)) * pw);
            int py = pb - (int)(((series[s].ys[i] - yMin) / (yMax - yMin)) * ph);
            if (i == 0) MoveToEx(dc, px, py, NULL);
            else LineTo(dc, px, py);
        }
        for (int i = 0; i < series[s].n; i++) {
            int px = pl + (int)(((series[s].xs[i] - xMin) / (xMax - xMin)) * pw);
            int py = pb - (int)(((series[s].ys[i] - yMin) / (yMax - yMin)) * ph);
            Ellipse(dc, px - 3, py - 3, px + 4, py + 4);
        }
        SelectObject(dc, op2);
        SelectObject(dc, ob2);
        DeleteObject(spen);
        DeleteObject(sbr);
    }
}

/* ---------- Layout child Win32 controls per active tab ---------- */

static void position_child_controls(int W, int H) {
    int mx = 228, my = 66, mw = W - mx - 18, mh = H - my - 16;

    /* Hide all first */
    for (int i = 0; i < 9; i++) if (G.edA[i]) ShowWindow(G.edA[i], SW_HIDE);
    for (int i = 0; i < 11; i++) if (G.edT[i]) ShowWindow(G.edT[i], SW_HIDE);
    for (int i = 0; i < 6; i++) if (G.edP[i]) ShowWindow(G.edP[i], SW_HIDE);

    if (G.active_tab == 0) {
        /* Architecture Designer left column edits */
        int lx = mx + 14, ly = my + 122 + 46;
        int colw = 166;
        for (int i = 0; i < 9; i++) {
            int col = i % 2, row = i / 2;
            int ex = lx + col * (colw + 14);
            int ey = ly + row * 48 + 16;
            MoveWindow(G.edA[i], ex, ey, colw, 24, TRUE);
            ShowWindow(G.edA[i], SW_SHOW);
        }
    } else if (G.active_tab == 2) {
        /* Trainer left form edits + right log box */
        int lx = mx + 14, ly = my + 44;
        int fw = 352;
        MoveWindow(G.edT[0], lx, ly + 16, fw, 24, TRUE);       /* run_name */
        MoveWindow(G.edT[1], lx, ly + 64, fw, 24, TRUE);       /* train bin */
        MoveWindow(G.edT[2], lx, ly + 112, fw, 24, TRUE);      /* val bin */
        MoveWindow(G.edT[3], lx, ly + 160, fw, 24, TRUE);      /* anneal bin */
        int hw = 168;
        MoveWindow(G.edT[4], lx, ly + 250, hw, 24, TRUE);           /* bs */
        MoveWindow(G.edT[5], lx + hw + 16, ly + 250, hw, 24, TRUE); /* ga */
        MoveWindow(G.edT[6], lx, ly + 298, hw, 24, TRUE);           /* max_steps */
        MoveWindow(G.edT[9], lx + hw + 16, ly + 298, hw, 24, TRUE); /* eval_int */
        MoveWindow(G.edT[7], lx, ly + 346, hw, 24, TRUE);           /* muon_lr */
        MoveWindow(G.edT[8], lx + hw + 16, ly + 346, hw, 24, TRUE); /* adam_lr */
        for (int i = 0; i < 10; i++) ShowWindow(G.edT[i], SW_SHOW);

        int rx = mx + 394, rw = mw - 394;
        int log_y = my + 372;
        int log_h = (my + mh) - log_y - 14;
        if (log_h < 90) log_h = 90;
        MoveWindow(G.edT[10], rx + 12, log_y + 34, rw - 24, log_h - 44, TRUE);
        ShowWindow(G.edT[10], SW_SHOW);
    } else if (G.active_tab == 4) {
        /* Playground edits */
        int lx = mx + 14, ly = my + 332;
        int hw = 164;
        MoveWindow(G.edP[0], lx, ly + 16, hw, 24, TRUE);
        MoveWindow(G.edP[1], lx + hw + 14, ly + 16, hw, 24, TRUE);
        MoveWindow(G.edP[2], lx, ly + 64, hw, 24, TRUE);
        MoveWindow(G.edP[3], lx + hw + 14, ly + 64, hw, 24, TRUE);

        int rx = mx + 388, rw = mw - 388;
        MoveWindow(G.edP[4], rx + 14, my + 40, rw - 28, 96, TRUE);
        int out_y = my + 206;
        int out_h = (my + mh) - out_y - 14;
        if (out_h < 140) out_h = 140;
        MoveWindow(G.edP[5], rx + 14, out_y + 36, rw - 28, out_h - 48, TRUE);
        for (int i = 0; i < 6; i++) ShowWindow(G.edP[i], SW_SHOW);
    }
}

/* ---------- Per-Tab Custom Painting ---------- */

static void paint_header_and_sidebar(HDC dc, int W, int H) {
    /* Header bar */
    RECT hr = { 0, 0, W, 56 };
    HBRUSH hb = CreateSolidBrush(COL_HEADER);
    FillRect(dc, &hr, hb); DeleteObject(hb);
    HPEN bp = CreatePen(PS_SOLID, 1, COL_BORDER);
    HGDIOBJ op = SelectObject(dc, bp);
    MoveToEx(dc, 0, 56, NULL); LineTo(dc, W, 56);

    /* Brand logo */
    draw_round_box(dc, 16, 11, 34, 34, 8, COL_CYAN, COL_EMERALD, 1);
    draw_text_rc(dc, G.fH2, RGB(8, 16, 28), "LF", 16, 11, 34, 34, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    draw_text_rc(dc, G.fTitle, COL_TEXT, "LoopForge-1B Native Studio", 60, 10, 300, 20, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Pure C Desktop App  |  Zero Ports  |  Apache 2.0", 60, 31, 340, 16, DT_LEFT | DT_SINGLELINE);

    /* Right GPU telemetry pills */
    int rx = W - 16;
    char p3[64], p2[64], p1[128], p0[48];
    snprintf(p3, sizeof(p3), "%d C  |  %.0f W", G.gpu.temp_c, G.gpu.power_w);
    snprintf(p2, sizeof(p2), "VRAM: %.1f / %.1f GB", G.gpu.vram_used_gb, G.gpu.vram_total_gb);
    snprintf(p1, sizeof(p1), "%s  (%d%%)", G.gpu.gpu_name[0] ? G.gpu.gpu_name : "GPU Detecting...", G.gpu.gpu_util_pct);
    snprintf(p0, sizeof(p0), "%s", G.gpu.status[0] ? G.gpu.status : "IDLE");

    int w3 = 128, w2 = 166, w1 = 248, w0 = 104;
    rx -= w3; draw_badge(dc, rx, 14, w3, 28, p3, COL_MUTED, COL_CARD);
    rx -= (w2 + 8); draw_badge(dc, rx, 14, w2, 28, p2, COL_CYAN, COL_CARD);
    rx -= (w1 + 8); draw_badge(dc, rx, 14, w1, 28, p1, COL_TEXT, COL_CARD);
    COLORREF scol = (strcmp(G.gpu.status, "running") == 0) ? COL_CYAN : (strcmp(G.gpu.status, "paused") == 0 ? COL_AMBER : COL_EMERALD);
    rx -= (w0 + 8); draw_badge(dc, rx, 14, w0, 28, p0, scol, COL_CARD);

    /* Sidebar */
    RECT sr = { 0, 57, 212, H };
    HBRUSH sb = CreateSolidBrush(COL_SIDEBAR);
    FillRect(dc, &sr, sb); DeleteObject(sb);
    MoveToEx(dc, 212, 56, NULL); LineTo(dc, 212, H);
    SelectObject(dc, op); DeleteObject(bp);

    draw_text_rc(dc, G.fSmall, COL_MUTED, "WORKFLOW", 18, 72, 170, 16, DT_LEFT | DT_SINGLELINE);
    const char *tabs[5] = {
        "1. Architecture", "2. Datasets", "3. Trainer", "4. 1B Arena", "5. Playground"
    };
    for (int i = 0; i < 5; i++) {
        int ty = 96 + i * 46;
        int act = ACT_TAB_0 + i;
        add_hit(12, ty, 188, 38, act, 0);
        int is_cur = (G.active_tab == i);
        int hov = (G.hover_action == act);
        if (is_cur || hov) {
            draw_round_box(dc, 12, ty, 188, 38, 8, is_cur ? RGB(20, 44, 70) : COL_CARD2, is_cur ? COL_CYAN : COL_BORDER, 1);
        }
        if (is_cur) {
            RECT bar = { 12, ty + 7, 16, ty + 31 };
            HBRUSH cb = CreateSolidBrush(COL_CYAN); FillRect(dc, &bar, cb); DeleteObject(cb);
        }
        draw_text_rc(dc, is_cur ? G.fBold : G.fBody, is_cur ? RGB(255, 255, 255) : COL_MUTED, tabs[i], 28, ty, 164, 38, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    }

    /* Bottom Zero-Port IPC card in sidebar */
    int fy = H - 108;
    draw_round_box(dc, 12, fy, 188, 94, 8, COL_CARD, COL_BORDER, 1);
    int alive = lf_ipc_is_alive(G.ipc);
    draw_text_rc(dc, G.fSmall, alive ? COL_EMERALD : COL_ROSE, alive ? "PIPE IPC: CONNECTED" : "PIPE IPC: OFFLINE", 22, fy + 10, 168, 16, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fMonoSm, COL_MUTED, "Transport: OS Pipe", 22, fy + 30, 168, 16, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fMonoSm, COL_CYAN,  "TCP Ports Open: 0", 22, fy + 48, 168, 16, DT_LEFT | DT_SINGLELINE);
    char rc_txt[48]; snprintf(rc_txt, sizeof(rc_txt), "Runs: %d | Shards: %d", G.n_runs, G.n_shards);
    draw_text_rc(dc, G.fMonoSm, COL_MUTED, rc_txt, 22, fy + 68, 168, 16, DT_LEFT | DT_SINGLELINE);
}

static void paint_tab_arch(HDC dc, int mx, int my, int mw, int mh) {
    /* Row 1: 3 Preset Cards */
    const char *p_names[3] = { "chrono-330m-x3", "chrono-200m-x5", "dense-1b" };
    const char *p_tags[3]  = { "330M x 3 LOOPS", "200M x 5 LOOPS", "1B DENSE (1x)" };
    const char *p_desc[3]  = {
        "10 core blocks looped 3x (30 eff layers) with input-injection highway.",
        "5 core blocks looped 5x (25 eff layers) - #1 Winner in 1-Hour Shootout.",
        "20 wide unique blocks (d=2048, ff=5632) - 1.005B classic dense baseline."
    };
    COLORREF p_cols[3] = { COL_CYAN, COL_VIOLET, COL_AMBER };
    int gap = 12;
    int cw = (mw - 2 * gap) / 3;
    for (int i = 0; i < 3; i++) {
        int cx = mx + i * (cw + gap);
        int act = ACT_PRESET_0 + i;
        add_hit(cx, my, cw, 108, act, 5);
        int sel = (G.selected_preset == i);
        int hov = (G.hover_action == act);
        draw_round_box(dc, cx, my, cw, 108, 10, hov ? COL_CARD2 : COL_CARD, sel ? p_cols[i] : COL_BORDER, sel ? 2 : 1);
        draw_text_rc(dc, G.fH2, COL_TEXT, p_names[i], cx + 14, my + 12, cw - 140, 20, DT_LEFT | DT_SINGLELINE);
        draw_badge(dc, cx + cw - 126, my + 10, 114, 22, p_tags[i], p_cols[i], COL_INPUT);
        draw_text_rc(dc, G.fSmall, COL_MUTED, p_desc[i], cx + 14, my + 38, cw - 28, 34, DT_LEFT | DT_WORDBREAK);

        LFModelConfig pc; LFArchStats ps;
        lf_get_preset(i, &pc);
        lf_estimate_arch(&pc, (i == 2 ? 8 : 4), 1024, 1, &ps);
        char line[96];
        snprintf(line, sizeof(line), "Uniq: %.0fM | Eff: %.0fM | %dL | ~%.1f GB",
            ps.unique_params_m, ps.effective_params_m, ps.effective_layers, ps.est_vram_gb);
        draw_text_rc(dc, G.fMonoSm, p_cols[i], line, cx + 14, my + 82, cw - 28, 16, DT_LEFT | DT_SINGLELINE);
    }

    /* Row 2: Left Custom Designer card + Right Stats/VRAM/Topology */
    int y2 = my + 122;
    int h2 = mh - 122;
    int lw = 374;
    draw_round_box(dc, mx, y2, lw, h2, 10, COL_CARD, COL_BORDER, 1);
    draw_text_rc(dc, G.fH2, COL_TEXT, "Custom Architecture Designer", mx + 14, y2 + 12, 230, 22, DT_LEFT | DT_SINGLELINE);
    char loop_b[32]; snprintf(loop_b, sizeof(loop_b), G.mcfg.n_loops > 1 ? "Looped x%d" : "Dense 1x", G.mcfg.n_loops);
    draw_badge(dc, mx + lw - 96, y2 + 11, 82, 22, loop_b, COL_CYAN, COL_INPUT);

    const char *lbls[9] = {
        "d_model (Hidden)", "d_ff (SwiGLU)", "Attention Heads", "KV Heads (GQA)",
        "Core Layers", "Loop Count (K)", "Prelude Layers", "Coda Layers", "Max Seq Len"
    };
    int colw = 166;
    for (int i = 0; i < 9; i++) {
        int col = i % 2, row = i / 2;
        int ex = mx + 14 + col * (colw + 14);
        int ey = y2 + 46 + row * 48;
        draw_text_rc(dc, G.fSmall, COL_MUTED, lbls[i], ex, ey, colw, 15, DT_LEFT | DT_SINGLELINE);
    }

    /* Feature toggles */
    int ty = y2 + 46 + 5 * 48 + 4;
    const char *t_lbls[6] = { "QK-Norm", "Peri-LN", "h0 Highway", "Loop Emb", "Tie Embed", "Grad Ckpt" };
    int t_vals[6] = { G.mcfg.qk_norm, G.mcfg.peri_ln, G.mcfg.use_input_injection, G.mcfg.use_loop_embed, G.mcfg.tie_embeddings, G.mcfg.grad_checkpointing };
    for (int i = 0; i < 6; i++) {
        int col = i % 3, row = i / 3;
        int bx = mx + 14 + col * 116;
        int by = ty + row * 34;
        char btxt[32]; snprintf(btxt, sizeof(btxt), "%s %s", t_vals[i] ? "[x]" : "[ ]", t_lbls[i]);
        draw_button(dc, bx, by, 110, 28, btxt, ACT_TOGGLE_QK + i, 6, t_vals[i]);
    }
    draw_button(dc, mx + 14, ty + 78, lw - 28, 36, "Send Architecture to Trainer  ->", ACT_SEND_TO_TRAINER, 1, 0);

    /* Right Column: 4 KPI tiles + VRAM bar + Topology Diagram */
    int rx = mx + lw + 14, rw = mw - lw - 14;
    int tw = (rw - 3 * 10) / 4;
    char v0[32], v1[32], v2[32], v3[32], s0[48], s1[48], s2[48], s3[48];
    snprintf(v0, sizeof(v0), "%.1fM", G.mstats.unique_params_m);
    snprintf(s0, sizeof(s0), "%d unique blocks", G.mstats.unique_layers);
    snprintf(v1, sizeof(v1), "%.1fM", G.mstats.effective_params_m);
    snprintf(s1, sizeof(s1), "%d eff layers (%.2fx)", G.mstats.effective_layers, G.mstats.weight_sharing_ratio);
    snprintf(v2, sizeof(v2), "%.2f GF", G.mstats.gflops_per_tok);
    snprintf(s2, sizeof(s2), "Fwd+Bwd @ T=%d", G.mcfg.max_seq_len);
    snprintf(v3, sizeof(v3), "%.1fM", G.mstats.non_emb_effective_m);
    snprintf(s3, sizeof(s3), "%.1fM unique core", G.mstats.non_emb_unique_m);

    const char *kt[4] = { "UNIQUE PARAMS", "EFFECTIVE SCALE", "COMPUTE / TOK", "NON-EMB CORE" };
    const char *kv[4] = { v0, v1, v2, v3 };
    const char *ks[4] = { s0, s1, s2, s3 };
    COLORREF kc[4] = { COL_CYAN, COL_EMERALD, COL_VIOLET, COL_AMBER };
    for (int i = 0; i < 4; i++) {
        int kx = rx + i * (tw + 10);
        draw_round_box(dc, kx, y2, tw, 84, 10, COL_CARD, COL_BORDER, 1);
        draw_text_rc(dc, G.fSmall, COL_MUTED, kt[i], kx + 12, y2 + 10, tw - 24, 14, DT_LEFT | DT_SINGLELINE);
        draw_text_rc(dc, G.fKpi, kc[i], kv[i], kx + 12, y2 + 28, tw - 24, 28, DT_LEFT | DT_SINGLELINE);
        draw_text_rc(dc, G.fMonoSm, COL_MUTED, ks[i], kx + 12, y2 + 60, tw - 24, 14, DT_LEFT | DT_SINGLELINE);
    }

    /* VRAM Headroom Gauge */
    int vy = y2 + 96;
    draw_round_box(dc, rx, vy, rw, 78, 10, COL_CARD, COL_BORDER, 1);
    draw_text_rc(dc, G.fH2, COL_TEXT, "RTX 4090 (24 GB) Single-GPU VRAM Headroom", rx + 14, vy + 10, rw - 160, 20, DT_LEFT | DT_SINGLELINE);
    int fits = (G.mstats.est_vram_gb <= 18.0);
    draw_badge(dc, rx + rw - 134, vy + 9, 120, 22, fits ? "Fits Comfortably" : (G.mstats.est_vram_gb <= 22.5 ? "Tight Fit" : "Enable Ckpt!"),
               fits ? COL_EMERALD : (G.mstats.est_vram_gb <= 22.5 ? COL_AMBER : COL_ROSE), COL_INPUT);
    char vtxt[128];
    snprintf(vtxt, sizeof(vtxt), "Estimated: %.2f GB / 24.0 GB  (Muon bf16 + FP32 Master + Chunked CE)", G.mstats.est_vram_gb);
    draw_text_rc(dc, G.fMonoSm, COL_MUTED, vtxt, rx + 14, vy + 34, rw - 28, 16, DT_LEFT | DT_SINGLELINE);
    int bw = rw - 28;
    draw_round_box(dc, rx + 14, vy + 54, bw, 12, 6, COL_INPUT, COL_BORDER, 1);
    double frac = G.mstats.est_vram_gb / 24.0;
    if (frac > 1.0) frac = 1.0;
    if (frac < 0.04) frac = 0.04;
    draw_round_box(dc, rx + 15, vy + 55, (int)((bw - 2) * frac), 10, 5, fits ? COL_EMERALD : COL_AMBER, fits ? COL_EMERALD : COL_AMBER, 0);

    /* Native Vector Architecture Topology Schematic */
    int sy = vy + 90, sh = h2 - 186;
    if (sh < 180) sh = 180;
    draw_round_box(dc, rx, sy, rw, sh, 10, COL_CARD, COL_BORDER, 1);
    draw_text_rc(dc, G.fH2, COL_TEXT, "Live Architecture Topology Schematic", rx + 14, sy + 10, rw - 230, 22, DT_LEFT | DT_SINGLELINE);
    char topo[64];
    snprintf(topo, sizeof(topo), "%d Core x %d Loop%s = %d Eff. Layers", G.mcfg.n_core, G.mcfg.n_loops, G.mcfg.n_loops > 1 ? "s" : "", G.mstats.effective_layers);
    draw_badge(dc, rx + rw - 224, sy + 10, 210, 22, topo, COL_VIOLET, COL_INPUT);

    int sx = rx + 14, ssy = sy + 40, ssw = rw - 28, ssh = sh - 54;
    draw_round_box(dc, sx, ssy, ssw, ssh, 8, COL_INPUT, COL_BORDER, 1);

    int midy = ssy + ssh / 2 - 8;
    int looped = (G.mcfg.n_loops > 1);
    COLORREF accent = (G.mcfg.n_loops == 3) ? COL_CYAN : (G.mcfg.n_loops >= 5 ? COL_VIOLET : COL_AMBER);

    int b1w = 122, b3w = 136;
    int corew = ssw - b1w - b3w - 88;
    if (corew < 260) corew = 260;
    int b1x = sx + 16;
    int corex = b1x + b1w + 28;
    int b3x = corex + corew + 28;

    /* Token Embed Box */
    draw_round_box(dc, b1x, midy - 38, b1w, 76, 8, COL_CARD2, COL_BORDER, 1);
    draw_text_rc(dc, G.fBold, COL_TEXT, "Token Embed", b1x + 4, midy - 30, b1w - 8, 18, DT_CENTER | DT_SINGLELINE);
    char eb[32]; snprintf(eb, sizeof(eb), "%d x %d", G.mcfg.vocab_size, G.mcfg.d_model);
    draw_text_rc(dc, G.fMonoSm, COL_MUTED, eb, b1x + 4, midy - 8, b1w - 8, 16, DT_CENTER | DT_SINGLELINE);
    draw_text_rc(dc, G.fMonoSm, COL_EMERALD, G.mcfg.tie_embeddings ? "Tied + RMSNorm" : "Untied", b1x + 4, midy + 12, b1w - 8, 16, DT_CENTER | DT_SINGLELINE);

    /* Core Outer Container */
    HPEN dpen = CreatePen(looped ? PS_DASH : PS_SOLID, 2, accent);
    HBRUSH cbr = CreateSolidBrush(RGB(14, 22, 38));
    HGDIOBJ op = SelectObject(dc, dpen);
    HGDIOBJ ob = SelectObject(dc, cbr);
    RoundRect(dc, corex, midy - 74, corex + corew, midy + 72, 12, 12);
    SelectObject(dc, op); SelectObject(dc, ob);
    DeleteObject(dpen); DeleteObject(cbr);

    char clbl[64];
    snprintf(clbl, sizeof(clbl), looped ? "RECURRENT CORE (%d blocks x %d loops)" : "DENSE STACK (%d unique blocks)", G.mcfg.n_core, G.mcfg.n_loops);
    draw_text_rc(dc, G.fMonoSm, accent, clbl, corex + 8, midy - 68, corew - 16, 18, DT_CENTER | DT_SINGLELINE);

    int subw = (corew - 46) / 2;
    int a_x = corex + 14, m_x = a_x + subw + 18;
    draw_round_box(dc, a_x, midy - 42, subw, 96, 8, COL_CARD2, COL_BORDER, 1);
    draw_text_rc(dc, G.fBold, COL_TEXT, "GQA + RoPE + Flash", a_x + 4, midy - 34, subw - 8, 18, DT_CENTER | DT_SINGLELINE);
    char gqa[40]; snprintf(gqa, sizeof(gqa), "Q:%d / KV:%d (hd=%d)", G.mcfg.n_heads, G.mcfg.n_kv_heads, G.mcfg.d_model / (G.mcfg.n_heads ? G.mcfg.n_heads : 1));
    draw_text_rc(dc, G.fMonoSm, COL_MUTED, gqa, a_x + 4, midy - 12, subw - 8, 16, DT_CENTER | DT_SINGLELINE);
    draw_text_rc(dc, G.fMonoSm, COL_CYAN, G.mcfg.qk_norm ? "QK-RMSNorm [OK]" : "No QK-Norm", a_x + 4, midy + 8, subw - 8, 16, DT_CENTER | DT_SINGLELINE);
    draw_text_rc(dc, G.fMonoSm, COL_EMERALD, G.mcfg.peri_ln ? "Peri-LN Sandwich" : "Pre-LN", a_x + 4, midy + 28, subw - 8, 16, DT_CENTER | DT_SINGLELINE);

    draw_round_box(dc, m_x, midy - 42, subw, 96, 8, COL_CARD2, COL_BORDER, 1);
    draw_text_rc(dc, G.fBold, COL_TEXT, "SwiGLU FFN", m_x + 4, midy - 34, subw - 8, 18, DT_CENTER | DT_SINGLELINE);
    char ffb[40]; snprintf(ffb, sizeof(ffb), "%d -> %d -> %d", G.mcfg.d_model, G.mcfg.d_ff, G.mcfg.d_model);
    draw_text_rc(dc, G.fMonoSm, COL_MUTED, ffb, m_x + 4, midy - 12, subw - 8, 16, DT_CENTER | DT_SINGLELINE);
    draw_text_rc(dc, G.fMonoSm, COL_VIOLET, (looped && G.mcfg.use_loop_embed) ? "Per-Loop Gates" : "Residual Add", m_x + 4, midy + 8, subw - 8, 16, DT_CENTER | DT_SINGLELINE);
    draw_text_rc(dc, G.fMonoSm, COL_AMBER, G.mcfg.grad_checkpointing ? "Grad Checkpoint" : "Full Acts (Fast)", m_x + 4, midy + 28, subw - 8, 16, DT_CENTER | DT_SINGLELINE);

    /* Final Norm + Head */
    draw_round_box(dc, b3x, midy - 38, b3w, 76, 8, COL_CARD2, COL_EMERALD, 1);
    draw_text_rc(dc, G.fBold, COL_TEXT, "RMSNorm + Head", b3x + 4, midy - 30, b3w - 8, 18, DT_CENTER | DT_SINGLELINE);
    draw_text_rc(dc, G.fMonoSm, COL_EMERALD, "Chunked Linear CE", b3x + 4, midy - 8, b3w - 8, 16, DT_CENTER | DT_SINGLELINE);
    char ef[32]; snprintf(ef, sizeof(ef), "%.1fM Eff Params", G.mstats.effective_params_m);
    draw_text_rc(dc, G.fMonoSm, COL_MUTED, ef, b3x + 4, midy + 12, b3w - 8, 16, DT_CENTER | DT_SINGLELINE);

    /* Connecting arrows */
    HPEN apen = CreatePen(PS_SOLID, 2, accent);
    HGDIOBJ oap = SelectObject(dc, apen);
    MoveToEx(dc, b1x + b1w, midy, NULL); LineTo(dc, corex, midy);
    MoveToEx(dc, a_x + subw, midy, NULL); LineTo(dc, m_x, midy);
    MoveToEx(dc, corex + corew, midy, NULL); LineTo(dc, b3x, midy);
    if (looped) {
        int ly = midy + 92;
        MoveToEx(dc, corex + corew - 36, midy + 72, NULL);
        LineTo(dc, corex + corew - 36, ly);
        LineTo(dc, corex + 36, ly);
        LineTo(dc, corex + 36, midy + 72);
        char lb[64];
        snprintf(lb, sizeof(lb), "LOOP x%d  %s", G.mcfg.n_loops, G.mcfg.use_input_injection ? "+ h0 Highway" : "");
        draw_badge(dc, corex + corew / 2 - 96, ly - 11, 192, 22, lb, accent, COL_CARD);
    }
    SelectObject(dc, oap);
    DeleteObject(apen);
}

static void paint_tab_datasets(HDC dc, int mx, int my, int mw, int mh) {
    draw_round_box(dc, mx, my, mw, 268, 10, COL_CARD, COL_BORDER, 1);
    draw_text_rc(dc, G.fH2, COL_TEXT, "Open-Source Pretraining & Evaluation Datasets (HuggingFace Hub)", mx + 14, my + 12, mw - 180, 22, DT_LEFT | DT_SINGLELINE);
    draw_button(dc, mx + mw - 140, my + 8, 126, 28, "Refresh Shards", ACT_DATA_REFRESH, 0, 0);

    int cy = my + 46;
    if (G.data_running || G.data_msg[0]) {
        draw_round_box(dc, mx + 14, cy, mw - 28, 38, 6, COL_INPUT, COL_CYAN, 1);
        char dm[300]; snprintf(dm, sizeof(dm), "%s  (%.0f%%)", G.data_msg, G.data_progress * 100.0);
        draw_text_rc(dc, G.fMonoSm, COL_CYAN, dm, mx + 24, cy + 4, mw - 48, 16, DT_LEFT | DT_SINGLELINE);
        int bw = mw - 48;
        draw_round_box(dc, mx + 24, cy + 23, bw, 8, 4, COL_CARD2, COL_BORDER, 1);
        draw_round_box(dc, mx + 25, cy + 24, (int)((bw - 2) * G.data_progress), 6, 3, COL_EMERALD, COL_EMERALD, 0);
        cy += 46;
    }

    int gap = 10;
    int cw = (mw - 28 - 4 * gap) / 5;
    int ch = (my + 256) - cy;
    for (int i = 0; i < 5; i++) {
        int cx = mx + 14 + i * (cw + gap);
        draw_round_box(dc, cx, cy, cw, ch, 8, COL_CARD2, COL_BORDER, 1);
        draw_text_rc(dc, G.fBold, COL_TEXT, DS_TITLES[i], cx + 10, cy + 10, cw - 20, 32, DT_LEFT | DT_WORDBREAK);
        draw_badge(dc, cx + 10, cy + 46, 86, 20, DS_LIC[i], COL_EMERALD, COL_INPUT);
        draw_text_rc(dc, G.fMonoSm, COL_CYAN, DS_REPOS[i], cx + 10, cy + 74, cw - 20, 28, DT_LEFT | DT_WORDBREAK);
        draw_button(dc, cx + 10, cy + ch - 38, cw - 20, 28, "Download & Tokenize", ACT_DATA_PREP_0 + i, 1, 0);
    }

    /* Local binary shards */
    int sy = my + 282, sh = mh - 282;
    draw_round_box(dc, mx, sy, mw, sh, 10, COL_CARD, COL_BORDER, 1);
    draw_text_rc(dc, G.fH2, COL_TEXT, "Local Tokenized Binary Shards (uint16 GPT-2 BPE Memmaps in data/)", mx + 14, sy + 12, mw - 28, 22, DT_LEFT | DT_SINGLELINE);

    if (G.n_shards == 0) {
        draw_text_rc(dc, G.fBody, COL_MUTED, "No .bin shards found yet. Click Download & Tokenize on FineWeb-Edu above.", mx + 16, sy + 56, mw - 32, 24, DT_LEFT | DT_SINGLELINE);
        return;
    }

    int cols = 2, sw = (mw - 42) / 2;
    for (int i = 0; i < G.n_shards && i < 8; i++) {
        int col = i % cols, row = i / cols;
        int sx = mx + 14 + col * (sw + 14);
        int rsy = sy + 46 + row * 72;
        if (rsy + 64 > sy + sh) break;
        draw_round_box(dc, sx, rsy, sw, 62, 8, COL_CARD2, COL_BORDER, 1);
        draw_text_rc(dc, G.fMono, COL_CYAN, G.shards[i].name, sx + 12, rsy + 10, sw - 180, 20, DT_LEFT | DT_SINGLELINE);
        char mb[64]; snprintf(mb, sizeof(mb), "%.2fM tok  |  %.1f MB", G.shards[i].tokens_m, G.shards[i].size_mb);
        draw_badge(dc, sx + sw - 166, rsy + 9, 154, 22, mb, COL_VIOLET, COL_INPUT);
        draw_text_rc(dc, G.fMonoSm, COL_MUTED, G.shards[i].path, sx + 12, rsy + 36, sw - 24, 16, DT_LEFT | DT_SINGLELINE);
    }
}

static void paint_tab_trainer(HDC dc, int mx, int my, int mw, int mh) {
    int lw = 380;
    draw_round_box(dc, mx, my, lw, mh, 10, COL_CARD, COL_BORDER, 1);
    draw_text_rc(dc, G.fH2, COL_TEXT, "End-to-End Trainer", mx + 14, my + 12, 200, 22, DT_LEFT | DT_SINGLELINE);
    char ap[96]; snprintf(ap, sizeof(ap), "%s (x%d)", G.mcfg.name, G.mcfg.n_loops);
    draw_badge(dc, mx + lw - 164, my + 11, 150, 22, ap, COL_CYAN, COL_INPUT);

    int ly = my + 44, lx = mx + 14, hw = 168;
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Run Name", lx, ly, 200, 15, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Train Shard (.bin)", lx, ly + 48, 200, 15, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Validation Shard (.bin)", lx, ly + 96, 200, 15, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fSmall, COL_MUTED, "HQ Annealing Shard (optional)", lx, ly + 144, 240, 15, DT_LEFT | DT_SINGLELINE);

    /* Optimizer & Schedule toggles */
    draw_button(dc, lx, ly + 196, hw, 30, G.tcfg.use_muon ? "Opt: Muon + AdamW" : "Opt: Fused AdamW", ACT_OPT_TOGGLE, 6, G.tcfg.use_muon);
    draw_button(dc, lx + hw + 16, ly + 196, hw, 30, G.tcfg.schedule_wsd ? "Sched: WSD + Cooldown" : "Sched: Cosine", ACT_SCHED_TOGGLE, 6, G.tcfg.schedule_wsd);

    draw_text_rc(dc, G.fSmall, COL_MUTED, "Micro-Batch Size", lx, ly + 234, hw, 15, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Grad Accum Steps", lx + hw + 16, ly + 234, hw, 15, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Max Steps", lx, ly + 282, hw, 15, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Eval Interval (steps)", lx + hw + 16, ly + 282, hw, 15, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Muon LR (2D Hidden)", lx, ly + 330, hw, 15, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fSmall, COL_MUTED, "AdamW LR (Embed/1D)", lx + hw + 16, ly + 330, hw, 15, DT_LEFT | DT_SINGLELINE);

    int tps = G.tcfg.micro_batch_size * G.tcfg.grad_accum_steps * G.tcfg.seq_len;
    char tps_txt[96];
    snprintf(tps_txt, sizeof(tps_txt), "Batch: %d tok/step  |  Total: %.2fM tok", tps, (double)tps * G.tcfg.max_steps / 1e6);
    draw_text_rc(dc, G.fMonoSm, COL_EMERALD, tps_txt, lx, ly + 382, 352, 18, DT_LEFT | DT_SINGLELINE);

    int by = ly + 408;
    draw_button(dc, lx, by, 170, 36, "> Launch Training", ACT_TRAIN_START, 1, 0);
    draw_button(dc, lx + 180, by, 82, 36, "Pause", ACT_TRAIN_PAUSE, 3, 0);
    draw_button(dc, lx + 270, by, 82, 36, "Stop", ACT_TRAIN_STOP, 4, 0);
    draw_button(dc, lx, by + 44, 352, 36, "Run 3-Way Shootout (330Mx3 / 200Mx5 / 1B Dense)", ACT_TRAIN_SHOOTOUT, 2, 0);

    /* Right panel: 4 live KPI cards + 2 charts + live log */
    int rx = mx + lw + 14, rw = mw - lw - 14;
    int tw = (rw - 30) / 4;
    LFMetricPoint last;
    memset(&last, 0, sizeof(last));
    if (G.n_live_pts > 0) last = G.live_pts[G.n_live_pts - 1];

    char v0[32], v1[32], v2[32], v3[32], s0[48], s1[48], s2[48], s3[48];
    if (G.n_live_pts > 0) {
        snprintf(v0, sizeof(v0), "%d/%d", last.step, G.live_max_steps);
        snprintf(s0, sizeof(s0), "%.2fM tok (%.0fs)", last.tokens_m, last.elapsed_s);
        snprintf(v1, sizeof(v1), "%.3f", last.train_loss);
        if (last.val_loss > 0) snprintf(s1, sizeof(s1), "Val %.3f (PPL %.1f)", last.val_loss, last.val_ppl);
        else snprintf(s1, sizeof(s1), "Live train loss");
        snprintf(v2, sizeof(v2), "%.0f t/s", last.tok_s);
        snprintf(s2, sizeof(s2), "MFU %.1f%%", last.mfu_pct);
        snprintf(v3, sizeof(v3), "%.4f", last.lr_muon);
        snprintf(s3, sizeof(s3), "GradNorm %.2f", last.grad_norm);
    } else {
        strcpy(v0, "--"); strcpy(s0, "Ready to launch");
        strcpy(v1, "--"); strcpy(s1, "Val PPL: --");
        strcpy(v2, "--"); strcpy(s2, "MFU: --%");
        strcpy(v3, "--"); strcpy(s3, "Zero-port Pipe IPC");
    }
    const char *kt[4] = { "STEP / TOKENS", "TRAIN / VAL LOSS", "THROUGHPUT", "LR / GRAD NORM" };
    const char *kv[4] = { v0, v1, v2, v3 };
    const char *ks[4] = { s0, s1, s2, s3 };
    COLORREF kc[4] = { COL_CYAN, COL_EMERALD, COL_VIOLET, COL_AMBER };
    for (int i = 0; i < 4; i++) {
        int kx = rx + i * (tw + 10);
        draw_round_box(dc, kx, my, tw, 82, 10, COL_CARD, COL_BORDER, 1);
        draw_text_rc(dc, G.fSmall, COL_MUTED, kt[i], kx + 10, my + 10, tw - 20, 14, DT_LEFT | DT_SINGLELINE);
        draw_text_rc(dc, G.fKpi, kc[i], kv[i], kx + 10, my + 28, tw - 20, 26, DT_LEFT | DT_SINGLELINE);
        draw_text_rc(dc, G.fMonoSm, COL_MUTED, ks[i], kx + 10, my + 58, tw - 20, 14, DT_LEFT | DT_SINGLELINE);
    }

    /* Live Charts */
    double xs_tr[LF_MAX_POINTS], ys_tr[LF_MAX_POINTS], xs_va[LF_MAX_POINTS], ys_va[LF_MAX_POINTS], ys_sp[LF_MAX_POINTS];
    int n_tr = 0, n_va = 0;
    for (int i = 0; i < G.n_live_pts; i++) {
        if (G.live_pts[i].step > 0) {
            xs_tr[n_tr] = (double)G.live_pts[i].step;
            ys_tr[n_tr] = G.live_pts[i].train_loss;
            ys_sp[n_tr] = G.live_pts[i].tok_s;
            n_tr++;
        }
        if (G.live_pts[i].val_loss > 0.0) {
            xs_va[n_va] = (double)G.live_pts[i].step;
            ys_va[n_va] = G.live_pts[i].val_loss;
            n_va++;
        }
    }
    int cw = (rw - 12) / 2;
    ChartSeries loss_s[2] = {
        { "Train Loss", COL_CYAN, xs_tr, ys_tr, n_tr },
        { "Val Loss", COL_EMERALD, xs_va, ys_va, n_va }
    };
    draw_chart_box(dc, rx, my + 94, cw, 266, "Live Train & Validation Loss", loss_s, 2, "", "Click Launch Training to stream live loss");

    ChartSeries spd_s[1] = { { "tok/s", COL_VIOLET, xs_tr, ys_sp, n_tr } };
    draw_chart_box(dc, rx + cw + 12, my + 94, cw, 266, "Live GPU Throughput (tok/s)", spd_s, 1, "", "Live throughput appears while training");

    int log_y = my + 372, log_h = mh - 372;
    draw_round_box(dc, rx, log_y, rw, log_h, 10, COL_CARD, COL_BORDER, 1);
    draw_text_rc(dc, G.fH2, COL_TEXT, "Live Zero-Port Pipe Stream Log", rx + 12, log_y + 8, rw - 24, 22, DT_LEFT | DT_SINGLELINE);
}

static void paint_tab_arena(HDC dc, int mx, int my, int mw, int mh) {
    /* Top card: Leaderboard table */
    int th = 276;
    draw_round_box(dc, mx, my, mw, th, 10, COL_CARD, COL_BORDER, 1);
    draw_text_rc(dc, G.fH2, COL_TEXT, "1B Architecture Shootout & Champion Leaderboard", mx + 14, my + 12, mw - 180, 22, DT_LEFT | DT_SINGLELINE);
    draw_button(dc, mx + mw - 148, my + 8, 134, 28, "Refresh Runs", ACT_ARENA_REFRESH, 0, 0);

    /* Find Champion (lowest FineWeb PPL) */
    int best_i = -1; double best_ppl = 1e18;
    for (int i = 0; i < G.n_runs; i++) {
        if (G.runs[i].fineweb_ppl > 0.0 && G.runs[i].fineweb_ppl < best_ppl) {
            best_ppl = G.runs[i].fineweb_ppl; best_i = i;
        }
    }

    /* Table headers */
    int ty = my + 46;
    int col_x[10] = { mx + 14, mx + 292, mx + 366, mx + 436, mx + 508, mx + 584, mx + 682, mx + 768, mx + 858, mx + mw - 134 };
    const char *hdr[10] = { "RUN / MODEL", "UNIQUE", "EFF.", "LOOPS", "TOKENS", "SPEED", "FW PPL", "WT103 PPL", "HS / ARC", "ACTIONS" };
    RECT hrc = { mx + 10, ty, mx + mw - 10, ty + 24 };
    HBRUSH hbr = CreateSolidBrush(COL_CARD2); FillRect(dc, &hrc, hbr); DeleteObject(hbr);
    for (int c = 0; c < 10; c++) {
        draw_text_rc(dc, G.fSmall, COL_MUTED, hdr[c], col_x[c], ty, 120, 24, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    }

    for (int i = 0; i < G.n_runs && i < 6; i++) {
        int ry = ty + 28 + i * 32;
        LFRunRecord *r = &G.runs[i];
        int is_best = (i == best_i);
        if (is_best) {
            RECT br = { mx + 10, ry, mx + mw - 10, ry + 30 };
            HBRUSH eb = CreateSolidBrush(RGB(14, 48, 42)); FillRect(dc, &br, eb); DeleteObject(eb);
        }
        char nm[80];
        if (is_best) snprintf(nm, sizeof(nm), "* %s [BEST]", r->run_name);
        else snprintf(nm, sizeof(nm), "%s", r->run_name);
        draw_text_rc(dc, is_best ? G.fBold : G.fBody, is_best ? COL_EMERALD : COL_TEXT, nm, col_x[0], ry, 274, 30, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

        char b[64];
        snprintf(b, sizeof(b), "%.1fM", r->unique_params_m); draw_text_rc(dc, G.fMonoSm, COL_TEXT, b, col_x[1], ry, 76, 30, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        snprintf(b, sizeof(b), "%.1fM", r->effective_params_m); draw_text_rc(dc, G.fMonoSm, COL_TEXT, b, col_x[2], ry, 70, 30, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        snprintf(b, sizeof(b), "x%d/%dL", r->n_loops, r->effective_layers); draw_text_rc(dc, G.fMonoSm, COL_CYAN, b, col_x[3], ry, 74, 30, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        snprintf(b, sizeof(b), "%.2fM", r->tokens_seen_m); draw_text_rc(dc, G.fMonoSm, COL_TEXT, b, col_x[4], ry, 74, 30, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        snprintf(b, sizeof(b), "%.0f t/s", r->avg_tok_s); draw_text_rc(dc, G.fMonoSm, COL_MUTED, b, col_x[5], ry, 98, 30, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        snprintf(b, sizeof(b), "%.2f", r->fineweb_ppl); draw_text_rc(dc, G.fBold, COL_EMERALD, b, col_x[6], ry, 86, 30, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        if (r->wikitext_ppl > 0) snprintf(b, sizeof(b), "%.1f", r->wikitext_ppl); else strcpy(b, "--");
        draw_text_rc(dc, G.fMonoSm, COL_TEXT, b, col_x[7], ry, 84, 30, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        if (r->hellaswag_norm > 0) snprintf(b, sizeof(b), "%.1f%% / %.1f%%", r->hellaswag_norm, r->arc_easy_raw); else strcpy(b, "--");
        draw_text_rc(dc, G.fMonoSm, COL_AMBER, b, col_x[8], ry, 108, 30, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        draw_button(dc, col_x[9], ry + 3, 54, 24, "Eval", ACT_ARENA_EVAL_BASE + i, 0, 0);
        draw_button(dc, col_x[9] + 60, ry + 3, 58, 24, "Chat", ACT_ARENA_CHAT_BASE + i, 1, 0);
    }

    /* Bottom Charts */
    int cy = my + th + 14, ch = mh - th - 14;
    int cw = (mw - 14) / 2;

    ChartSeries val_series[6];
    int n_vs = 0;
    for (int i = 0; i < G.n_runs && n_vs < 6; i++) {
        if (G.runs[i].n_val_pts <= 0) continue;
        val_series[n_vs].label = G.runs[i].run_name;
        val_series[n_vs].color = SERIES_COLS[n_vs % 6];
        val_series[n_vs].xs = G.arena_x_time ? G.runs[i].val_elapsed_s : G.runs[i].val_tok_m;
        val_series[n_vs].ys = G.runs[i].val_loss_pts;
        val_series[n_vs].n = G.runs[i].n_val_pts;
        n_vs++;
    }
    draw_chart_box(dc, mx, cy, cw, ch, "Multi-Run Validation Loss Comparison", val_series, n_vs,
                   G.arena_x_time ? "s" : "M", "Train runs to plot validation loss curves");
    draw_button(dc, mx + cw - 196, cy + 7, 92, 24, "Tokens (M)", ACT_ARENA_X_TOK, 6, !G.arena_x_time);
    draw_button(dc, mx + cw - 100, cy + 7, 88, 24, "Time (s)", ACT_ARENA_X_TIME, 6, G.arena_x_time);

    /* Right Chart: Test-Time Compute Loop Scaling */
    static double ls_x[6][LF_MAX_LOOPS], ls_y[6][LF_MAX_LOOPS];
    static char ls_lbl[6][48];
    ChartSeries ls_series[6];
    int n_ls = 0;
    for (int i = 0; i < G.n_runs && n_ls < 6; i++) {
        if (G.runs[i].n_loop_scale <= 0) continue;
        for (int j = 0; j < G.runs[i].n_loop_scale; j++) {
            ls_x[n_ls][j] = (double)G.runs[i].loop_scale[j].loops;
            double vl = G.runs[i].loop_scale[j].val_loss;
            ls_y[n_ls][j] = (vl > 16.0) ? 16.0 : vl;
        }
        snprintf(ls_lbl[n_ls], sizeof(ls_lbl[n_ls]), "%s (x%d)", G.runs[i].run_name, G.runs[i].n_loops);
        ls_series[n_ls].label = ls_lbl[n_ls];
        ls_series[n_ls].color = SERIES_COLS[n_ls % 6];
        ls_series[n_ls].xs = ls_x[n_ls];
        ls_series[n_ls].ys = ls_y[n_ls];
        ls_series[n_ls].n = G.runs[i].n_loop_scale;
        n_ls++;
    }
    draw_chart_box(dc, mx + cw + 14, cy, cw, ch, "Test-Time Loop Scaling (Loops K vs Val Loss)", ls_series, n_ls,
                   "x", "Run Eval on looped checkpoints to plot test-time K scaling");
}

static void paint_tab_playground(HDC dc, int mx, int my, int mw, int mh) {
    int lw = 374;
    draw_round_box(dc, mx, my, lw, mh, 10, COL_CARD, COL_BORDER, 1);
    draw_text_rc(dc, G.fH2, COL_TEXT, "Checkpoint & Test-Time Compute", mx + 14, my + 12, lw - 28, 22, DT_LEFT | DT_SINGLELINE);

    /* Clickable checkpoint list */
    int py = my + 42;
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Select Trained Model Checkpoint:", mx + 14, py, lw - 28, 16, DT_LEFT | DT_SINGLELINE);
    py += 20;
    for (int i = 0; i < G.n_runs && i < 5; i++) {
        int sel = (G.pg_selected_run == i);
        int act = ACT_PG_SEL_BASE + i;
        add_hit(mx + 14, py, lw - 28, 34, act, 5);
        int hov = (G.hover_action == act);
        draw_round_box(dc, mx + 14, py, lw - 28, 34, 7, sel ? RGB(18, 48, 66) : (hov ? COL_CARD2 : COL_INPUT), sel ? COL_CYAN : COL_BORDER, 1);
        char row[96];
        snprintf(row, sizeof(row), "%s  (%.0fM | x%d | PPL %.1f)", G.runs[i].run_name, G.runs[i].unique_params_m, G.runs[i].n_loops, G.runs[i].fineweb_ppl);
        draw_text_rc(dc, sel ? G.fBold : G.fMonoSm, sel ? COL_CYAN : COL_TEXT, row, mx + 22, py, lw - 44, 34, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        py += 38;
    }

    /* Test-Time Loop Depth clickable pills */
    int ly = my + 260;
    char lt[80];
    if (G.pg_loop_override == 0) snprintf(lt, sizeof(lt), "Test-Time Loop Depth: Auto (Trained K)");
    else snprintf(lt, sizeof(lt), "Test-Time Loop Depth: Override %dx Loops", G.pg_loop_override);
    draw_text_rc(dc, G.fSmall, COL_CYAN, lt, mx + 14, ly, lw - 28, 16, DT_LEFT | DT_SINGLELINE);
    int pw = 36;
    for (int k = 0; k <= 8; k++) {
        char kl[12];
        if (k == 0) strcpy(kl, "Auto"); else snprintf(kl, sizeof(kl), "%dx", k);
        int bw = (k == 0) ? 44 : pw;
        int bx = mx + 14 + (k == 0 ? 0 : (48 + (k - 1) * (pw + 2)));
        draw_button(dc, bx, ly + 22, bw, 28, kl, ACT_PG_LOOP_BASE + k, 6, G.pg_loop_override == k);
    }

    /* Sampling field labels */
    int sy = my + 332, hw = 164;
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Max New Tokens", mx + 14, sy, hw, 15, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Temperature", mx + 14 + hw + 14, sy, hw, 15, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Top-P", mx + 14, sy + 48, hw, 15, DT_LEFT | DT_SINGLELINE);
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Repetition Penalty", mx + 14 + hw + 14, sy + 48, hw, 15, DT_LEFT | DT_SINGLELINE);

    /* Curated prompt buttons */
    int qy = my + 444;
    draw_text_rc(dc, G.fSmall, COL_MUTED, "Quick Test Prompts:", mx + 14, qy, lw - 28, 16, DT_LEFT | DT_SINGLELINE);
    draw_button(dc, mx + 14, qy + 22, 168, 30, "Science (Bio)", ACT_PG_PROMPT_0, 0, 0);
    draw_button(dc, mx + 190, qy + 22, 168, 30, "CS / Hash Tables", ACT_PG_PROMPT_1, 0, 0);
    draw_button(dc, mx + 14, qy + 58, 168, 30, "History (18th C.)", ACT_PG_PROMPT_2, 0, 0);
    draw_button(dc, mx + 190, qy + 58, 168, 30, "Math Derivation", ACT_PG_PROMPT_3, 0, 0);

    /* Right column: Prompt card + Generate button + Output card */
    int rx = mx + lw + 14, rw = mw - lw - 14;
    draw_round_box(dc, rx, my, rw, 194, 10, COL_CARD, COL_BORDER, 1);
    draw_text_rc(dc, G.fH2, COL_TEXT, "Prompt Input", rx + 14, my + 12, 200, 22, DT_LEFT | DT_SINGLELINE);
    draw_button(dc, rx + 14, my + 148, 224, 34, G.pg_generating ? "Generating on RTX 4090..." : "Generate Completion (Zero-Port)", ACT_PG_GENERATE, 1, 0);
    draw_text_rc(dc, G.fMonoSm, COL_EMERALD, G.pg_stats_line, rx + 252, my + 156, rw - 266, 20, DT_RIGHT | DT_SINGLELINE);

    int oy = my + 206, oh = mh - 206;
    draw_round_box(dc, rx, oy, rw, oh, 10, COL_CARD, COL_BORDER, 1);
    draw_text_rc(dc, G.fH2, COL_TEXT, "Model Completion Output (Native GPU Inference)", rx + 14, oy + 10, rw - 28, 22, DT_LEFT | DT_SINGLELINE);
}

static void on_paint(HWND hwnd) {
    PAINTSTRUCT ps;
    HDC hdc = BeginPaint(hwnd, &ps);
    RECT cr; GetClientRect(hwnd, &cr);
    int W = cr.right, H = cr.bottom;
    if (W <= 0 || H <= 0) { EndPaint(hwnd, &ps); return; }

    HDC mem = CreateCompatibleDC(hdc);
    HBITMAP bmp = CreateCompatibleBitmap(hdc, W, H);
    HGDIOBJ obmp = SelectObject(mem, bmp);

    RECT full = { 0, 0, W, H };
    HBRUSH bgb = CreateSolidBrush(COL_BG);
    FillRect(mem, &full, bgb); DeleteObject(bgb);

    G.n_hits = 0;
    paint_header_and_sidebar(mem, W, H);

    int mx = 228, my = 66, mw = W - mx - 18, mh = H - my - 16;
    if (G.active_tab == 0) paint_tab_arch(mem, mx, my, mw, mh);
    else if (G.active_tab == 1) paint_tab_datasets(mem, mx, my, mw, mh);
    else if (G.active_tab == 2) paint_tab_trainer(mem, mx, my, mw, mh);
    else if (G.active_tab == 3) paint_tab_arena(mem, mx, my, mw, mh);
    else if (G.active_tab == 4) paint_tab_playground(mem, mx, my, mw, mh);

    if (G.toast_msg[0] && GetTickCount() < G.toast_until) {
        int tw = 380, th = 36;
        draw_round_box(mem, W - tw - 18, H - th - 16, tw, th, 8, RGB(22, 38, 64), COL_CYAN, 1);
        draw_text_rc(mem, G.fBody, RGB(255, 255, 255), G.toast_msg, W - tw - 6, H - th - 16, tw - 24, th, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    }

    BitBlt(hdc, 0, 0, W, H, mem, 0, 0, SRCCOPY);
    SelectObject(mem, obmp);
    DeleteObject(bmp);
    DeleteDC(mem);
    EndPaint(hwnd, &ps);
}

/* ---------- IPC Handling (Worker -> UI thread) ---------- */

static void ipc_bg_callback(const char *line, void *userdata) {
    HWND hwnd = (HWND)userdata;
    if (!hwnd || !line) return;
    char *dup = _strdup(line);
    if (dup) PostMessageA(hwnd, WM_APP_IPC_LINE, 0, (LPARAM)dup);
}

static void handle_ipc_json(const char *json) {
    size_t len = strlen(json);
    char typ[48] = {0};
    if (!jm_get_str(json, len, "type", typ, sizeof(typ))) return;

    if (strcmp(typ, "ready") == 0) {
        G.gpu.worker_connected = 1;
        append_log("Zero-port Python CUDA worker connected over OS anonymous pipes.");
    } else if (strcmp(typ, "telemetry") == 0) {
        jm_get_str(json, len, "status", G.gpu.status, sizeof(G.gpu.status));
        jm_get_str(json, len, "active_run", G.gpu.active_run, sizeof(G.gpu.active_run));
        jm_get_str(json, len, "gpu_name", G.gpu.gpu_name, sizeof(G.gpu.gpu_name));
        jm_get_int(json, len, "gpu_util_pct", &G.gpu.gpu_util_pct);
        jm_get_double(json, len, "vram_used_gb", &G.gpu.vram_used_gb);
        jm_get_double(json, len, "vram_total_gb", &G.gpu.vram_total_gb);
        jm_get_int(json, len, "temp_c", &G.gpu.temp_c);
        jm_get_double(json, len, "power_w", &G.gpu.power_w);
    } else if (strcmp(typ, "status") == 0) {
        jm_get_str(json, len, "status", G.gpu.status, sizeof(G.gpu.status));
        jm_get_str(json, len, "active_run", G.gpu.active_run, sizeof(G.gpu.active_run));
    } else if (strcmp(typ, "log") == 0) {
        char l[512] = {0};
        if (jm_get_str(json, len, "line", l, sizeof(l))) append_log(l);
    } else if (strcmp(typ, "error") == 0) {
        char m[320] = {0};
        if (jm_get_str(json, len, "message", m, sizeof(m))) {
            append_log(m);
            show_toast(m);
            G.pg_generating = 0;
        }
    } else if (strcmp(typ, "data_progress") == 0) {
        jm_get_bool(json, len, "running", &G.data_running);
        jm_get_double(json, len, "progress", &G.data_progress);
        jm_get_str(json, len, "message", G.data_msg, sizeof(G.data_msg));
        if (!G.data_running) {
            refresh_disk_state();
            show_toast(G.data_msg);
        }
    } else if (strcmp(typ, "metric") == 0) {
        if (G.n_live_pts >= LF_MAX_POINTS) {
            memmove(&G.live_pts[0], &G.live_pts[1], sizeof(LFMetricPoint) * (LF_MAX_POINTS - 1));
            G.n_live_pts = LF_MAX_POINTS - 1;
        }
        LFMetricPoint *pt = &G.live_pts[G.n_live_pts++];
        memset(pt, 0, sizeof(*pt));
        pt->val_loss = -1.0;
        jm_get_int(json, len, "step", &pt->step);
        jm_get_int(json, len, "max_steps", &G.live_max_steps);
        jm_get_double(json, len, "tokens_m", &pt->tokens_m);
        jm_get_double(json, len, "elapsed_s", &pt->elapsed_s);
        jm_get_double(json, len, "train_loss", &pt->train_loss);
        jm_get_double(json, len, "val_loss", &pt->val_loss);
        jm_get_double(json, len, "val_ppl", &pt->val_ppl);
        jm_get_double(json, len, "tok_s", &pt->tok_s);
        jm_get_double(json, len, "mfu_pct", &pt->mfu_pct);
        jm_get_double(json, len, "lr_muon", &pt->lr_muon);
        jm_get_double(json, len, "grad_norm", &pt->grad_norm);
    } else if (strcmp(typ, "done") == 0 || strcmp(typ, "eval_done") == 0) {
        refresh_disk_state();
        show_toast(strcmp(typ, "done") == 0 ? "Training complete & saved!" : "Evaluation complete!");
    } else if (strcmp(typ, "gen_start") == 0) {
        G.pg_generating = 1;
        snprintf(G.pg_stats_line, sizeof(G.pg_stats_line), "Running on GPU over pipe...");
    } else if (strcmp(typ, "gen_done") == 0) {
        G.pg_generating = 0;
        char full[8192] = {0};
        jm_get_str(json, len, "full_text", full, sizeof(full));
        /* Convert \n to \r\n for Win32 multiline EDIT */
        char crlf[12000];
        size_t j = 0;
        for (size_t i = 0; full[i] && j + 2 < sizeof(crlf); i++) {
            if (full[i] == '\n' && (i == 0 || full[i - 1] != '\r')) crlf[j++] = '\r';
            crlf[j++] = full[i];
        }
        crlf[j] = '\0';
        int wlen = MultiByteToWideChar(CP_UTF8, 0, crlf, -1, NULL, 0);
        if (wlen > 0) {
            WCHAR *wbuf = (WCHAR *)malloc((size_t)wlen * sizeof(WCHAR));
            if (wbuf) {
                MultiByteToWideChar(CP_UTF8, 0, crlf, -1, wbuf, wlen);
                SetWindowTextW(G.edP[5], wbuf);
                free(wbuf);
            }
        } else {
            SetWindowTextA(G.edP[5], crlf);
        }
        int gtok = 0, aloops = 1, elay = 0;
        double dtps = 0.0, pms = 0.0;
        jm_get_int(json, len, "generated_tokens", &gtok);
        jm_get_double(json, len, "decode_tok_s", &dtps);
        jm_get_double(json, len, "prefill_ms", &pms);
        jm_get_int(json, len, "active_loops", &aloops);
        jm_get_int(json, len, "effective_layers", &elay);
        snprintf(G.pg_stats_line, sizeof(G.pg_stats_line), "%d tok | %.1f tok/s | prefill %.0fms | %dx loops (%dL)", gtok, dtps, pms, aloops, elay);
    }

    InvalidateRect(G.hwnd, NULL, FALSE);
}

/* ---------- Action Dispatch ---------- */

static void switch_tab(int tab) {
    G.active_tab = tab;
    if (tab == 1 || tab == 3 || tab == 4) refresh_disk_state();
    RECT cr; GetClientRect(G.hwnd, &cr);
    position_child_controls(cr.right, cr.bottom);
    InvalidateRect(G.hwnd, NULL, FALSE);
}

static void handle_action(int act) {
    if (act >= ACT_TAB_0 && act <= ACT_TAB_4) {
        switch_tab(act - ACT_TAB_0);
        return;
    }
    if (act >= ACT_PRESET_0 && act <= ACT_PRESET_2) {
        G.selected_preset = act - ACT_PRESET_0;
        lf_get_preset(G.selected_preset, &G.mcfg);
        sync_arch_to_edits();
        InvalidateRect(G.hwnd, NULL, FALSE);
        return;
    }
    if (act >= ACT_TOGGLE_QK && act <= ACT_TOGGLE_CKPT) {
        if (act == ACT_TOGGLE_QK) G.mcfg.qk_norm = !G.mcfg.qk_norm;
        if (act == ACT_TOGGLE_PERI) G.mcfg.peri_ln = !G.mcfg.peri_ln;
        if (act == ACT_TOGGLE_INJ) G.mcfg.use_input_injection = !G.mcfg.use_input_injection;
        if (act == ACT_TOGGLE_LEMB) G.mcfg.use_loop_embed = !G.mcfg.use_loop_embed;
        if (act == ACT_TOGGLE_TIE) G.mcfg.tie_embeddings = !G.mcfg.tie_embeddings;
        if (act == ACT_TOGGLE_CKPT) G.mcfg.grad_checkpointing = !G.mcfg.grad_checkpointing;
        G.selected_preset = -1;
        lf_estimate_arch(&G.mcfg, G.tcfg.micro_batch_size, G.mcfg.max_seq_len, G.tcfg.use_muon, &G.mstats);
        InvalidateRect(G.hwnd, NULL, FALSE);
        return;
    }
    if (act == ACT_SEND_TO_TRAINER) {
        snprintf(G.tcfg.run_name, sizeof(G.tcfg.run_name), "native-%.50s", G.mcfg.name);
        G.tcfg.seq_len = G.mcfg.max_seq_len;
        sync_train_to_edits();
        show_toast("Loaded architecture into Trainer!");
        switch_tab(2);
        return;
    }
    if (act == ACT_DATA_REFRESH) {
        refresh_disk_state();
        show_toast("Refreshed local tokenized shards");
        return;
    }
    if (act >= ACT_DATA_PREP_0 && act <= ACT_DATA_PREP_4) {
        char cmd[512];
        lf_build_dataset_cmd(DS_KEYS[act - ACT_DATA_PREP_0], 40000000, 2000000, cmd, sizeof(cmd));
        if (lf_ipc_send(G.ipc, cmd)) show_toast("Downloading & tokenizing dataset over pipe...");
        else show_toast("Python worker offline — check LOOPFORGE_PYTHON");
        return;
    }
    if (act == ACT_OPT_TOGGLE) {
        G.tcfg.use_muon = !G.tcfg.use_muon;
        lf_estimate_arch(&G.mcfg, G.tcfg.micro_batch_size, G.mcfg.max_seq_len, G.tcfg.use_muon, &G.mstats);
        InvalidateRect(G.hwnd, NULL, FALSE);
        return;
    }
    if (act == ACT_SCHED_TOGGLE) {
        G.tcfg.schedule_wsd = !G.tcfg.schedule_wsd;
        InvalidateRect(G.hwnd, NULL, FALSE);
        return;
    }
    if (act == ACT_TRAIN_START) {
        read_edits_to_train();
        G.n_live_pts = 0;
        G.live_max_steps = G.tcfg.max_steps;
        char cmd[4096];
        lf_build_train_cmd(&G.mcfg, &G.tcfg, "", cmd, sizeof(cmd));
        if (lf_ipc_send(G.ipc, cmd)) show_toast("Training started over zero-port pipe!");
        else show_toast("Python worker offline!");
        return;
    }
    if (act == ACT_TRAIN_SHOOTOUT) {
        read_edits_to_train();
        G.n_live_pts = 0;
        char cmd[2048];
        lf_build_shootout_cmd(&G.tcfg, cmd, sizeof(cmd));
        if (lf_ipc_send(G.ipc, cmd)) show_toast("3-Way Shootout launched!");
        else show_toast("Python worker offline!");
        return;
    }
    if (act == ACT_TRAIN_PAUSE) {
        lf_ipc_send(G.ipc, "{\"cmd\":\"pause_train\"}");
        return;
    }
    if (act == ACT_TRAIN_STOP) {
        lf_ipc_send(G.ipc, "{\"cmd\":\"stop_train\"}");
        show_toast("Stopping after current step & saving...");
        return;
    }
    if (act == ACT_ARENA_REFRESH) {
        refresh_disk_state();
        InvalidateRect(G.hwnd, NULL, FALSE);
        return;
    }
    if (act == ACT_ARENA_X_TOK) { G.arena_x_time = 0; InvalidateRect(G.hwnd, NULL, FALSE); return; }
    if (act == ACT_ARENA_X_TIME) { G.arena_x_time = 1; InvalidateRect(G.hwnd, NULL, FALSE); return; }

    if (act >= ACT_ARENA_EVAL_BASE && act < ACT_ARENA_EVAL_BASE + G.n_runs) {
        int idx = act - ACT_ARENA_EVAL_BASE;
        char cmd[512];
        lf_build_eval_cmd(G.runs[idx].run_name, cmd, sizeof(cmd));
        if (lf_ipc_send(G.ipc, cmd)) show_toast("Running open-source eval suite...");
        return;
    }
    if (act >= ACT_ARENA_CHAT_BASE && act < ACT_ARENA_CHAT_BASE + G.n_runs) {
        G.pg_selected_run = act - ACT_ARENA_CHAT_BASE;
        switch_tab(4);
        return;
    }
    if (act >= ACT_PG_SEL_BASE && act < ACT_PG_SEL_BASE + G.n_runs) {
        G.pg_selected_run = act - ACT_PG_SEL_BASE;
        InvalidateRect(G.hwnd, NULL, FALSE);
        return;
    }
    if (act >= ACT_PG_LOOP_BASE && act <= ACT_PG_LOOP_BASE + 8) {
        G.pg_loop_override = act - ACT_PG_LOOP_BASE;
        InvalidateRect(G.hwnd, NULL, FALSE);
        return;
    }
    if (act >= ACT_PG_PROMPT_0 && act <= ACT_PG_PROMPT_3) {
        SetWindowTextA(G.edP[4], PG_PROMPTS[act - ACT_PG_PROMPT_0]);
        return;
    }
    if (act == ACT_PG_GENERATE) {
        if (G.pg_generating || G.pg_selected_run < 0 || G.pg_selected_run >= G.n_runs) return;
        char prompt[2048];
        GetWindowTextA(G.edP[4], prompt, sizeof(prompt));
        int max_tok = get_edit_int(G.edP[0], 140);
        double temp = get_edit_dbl(G.edP[1], 0.7);
        double top_p = get_edit_dbl(G.edP[2], 0.9);
        double rep = get_edit_dbl(G.edP[3], 1.10);
        char cmd[6144];
        lf_build_generate_cmd(G.runs[G.pg_selected_run].run_name, prompt, max_tok, temp, top_p, rep, G.pg_loop_override, cmd, sizeof(cmd));
        if (lf_ipc_send(G.ipc, cmd)) {
            G.pg_generating = 1;
            snprintf(G.pg_stats_line, sizeof(G.pg_stats_line), "Generating on RTX 4090...");
            InvalidateRect(G.hwnd, NULL, FALSE);
        } else {
            show_toast("Python worker offline!");
        }
    }
}

/* ---------- Window Procedure ---------- */

static HWND make_edit(HWND parent, int id, DWORD extra_style, HFONT font) {
    DWORD base = WS_CHILD | WS_BORDER | ((extra_style & ES_MULTILINE) ? 0 : ES_AUTOHSCROLL);
    HWND h = CreateWindowExW(
        0, L"EDIT", L"",
        base | extra_style,
        0, 0, 100, 24, parent, (HMENU)(INT_PTR)id, GetModuleHandle(NULL), NULL
    );
    SendMessageW(h, WM_SETFONT, (WPARAM)font, TRUE);
    return h;
}

static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
    case WM_CREATE: {
        G.hwnd = hwnd;
        /* Dark title bar on Windows 10/11 */
        BOOL dark = TRUE;
        DwmSetWindowAttribute(hwnd, 20, &dark, sizeof(dark));

        G.fTitle  = CreateFontA(-17, 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Segoe UI");
        G.fH2     = CreateFontA(-15, 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Segoe UI");
        G.fBold   = CreateFontA(-13, 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Segoe UI");
        G.fBody   = CreateFontA(-13, 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Segoe UI");
        G.fSmall  = CreateFontA(-11, 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Segoe UI");
        G.fMono   = CreateFontA(-13, 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, FIXED_PITCH, "Consolas");
        G.fMonoSm = CreateFontA(-11, 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, FIXED_PITCH, "Consolas");
        G.fKpi    = CreateFontA(-22, 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, FIXED_PITCH, "Consolas");
        G.brInput = CreateSolidBrush(COL_INPUT);
        G.brCard  = CreateSolidBrush(COL_CARD);

        for (int i = 0; i < 9; i++) G.edA[i] = make_edit(hwnd, IDC_A_DMODEL + i, 0, G.fMono);
        for (int i = 0; i < 10; i++) G.edT[i] = make_edit(hwnd, IDC_T_RUNNAME + i, 0, G.fMono);
        G.edT[10] = make_edit(hwnd, IDC_T_LOGBOX, ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY | WS_VSCROLL, G.fMonoSm);

        for (int i = 0; i < 4; i++) G.edP[i] = make_edit(hwnd, IDC_P_MAXTOK + i, 0, G.fMono);
        G.edP[4] = make_edit(hwnd, IDC_P_PROMPT, ES_MULTILINE | ES_AUTOVSCROLL | WS_VSCROLL, G.fBody);
        G.edP[5] = make_edit(hwnd, IDC_P_OUTPUT, ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY | WS_VSCROLL, G.fBody);

        /* Defaults */
        G.selected_preset = 0;
        lf_get_preset(0, &G.mcfg);
        lf_default_train_config(&G.tcfg);
        sync_arch_to_edits();
        sync_train_to_edits();

        set_edit_int(G.edP[0], 140);
        set_edit_dbl(G.edP[1], 0.70, "%.2f");
        set_edit_dbl(G.edP[2], 0.90, "%.2f");
        set_edit_dbl(G.edP[3], 1.10, "%.2f");
        SetWindowTextA(G.edP[4], PG_PROMPTS[0]);
        SetWindowTextA(G.edP[5], "Select any trained checkpoint on the left and click Generate Completion to run live GPU inference with zero network ports.");
        snprintf(G.pg_stats_line, sizeof(G.pg_stats_line), "Ready (Zero-Port Pipe IPC)");

        strcpy(G.gpu.status, "IDLE");
        refresh_disk_state();

        G.ipc = lf_ipc_start(G.python_exe, G.project_root, ipc_bg_callback, hwnd);
        if (G.ipc) {
            append_log("LoopForge-1B Native C Studio started (Zero TCP Ports). Connecting to worker...");
        } else {
            append_log("Native C Studio loaded. Python worker not found (set LOOPFORGE_PYTHON to enable GPU training/inference).");
        }

        SetTimer(hwnd, TIMER_UI_REFRESH, 1000, NULL);
        return 0;
    }

    case WM_SIZE:
        position_child_controls(LOWORD(lParam), HIWORD(lParam));
        InvalidateRect(hwnd, NULL, FALSE);
        return 0;

    case WM_ERASEBKGND:
        return 1;

    case WM_PAINT:
        on_paint(hwnd);
        return 0;

    case WM_CTLCOLOREDIT:
    case WM_CTLCOLORSTATIC: {
        HDC dc = (HDC)wParam;
        SetTextColor(dc, COL_TEXT);
        SetBkColor(dc, COL_INPUT);
        return (LRESULT)G.brInput;
    }

    case WM_COMMAND: {
        int id = LOWORD(wParam);
        int code = HIWORD(wParam);
        if (code == EN_CHANGE && !G.updating_edits) {
            if (id >= IDC_A_DMODEL && id <= IDC_A_SEQLEN) {
                G.selected_preset = -1;
                read_edits_to_arch();
            } else if (id >= IDC_T_RUNNAME && id <= IDC_T_EVALINT) {
                read_edits_to_train();
                InvalidateRect(hwnd, NULL, FALSE);
            }
        }
        return 0;
    }

    case WM_MOUSEMOVE: {
        POINT pt = { GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam) };
        int found = ACT_NONE;
        for (int i = G.n_hits - 1; i >= 0; i--) {
            if (PtInRect(&G.hits[i].rc, pt)) { found = G.hits[i].action; break; }
        }
        if (found != G.hover_action) {
            G.hover_action = found;
            InvalidateRect(hwnd, NULL, FALSE);
        }
        return 0;
    }

    case WM_SETCURSOR:
        if (LOWORD(lParam) == HTCLIENT && G.hover_action != ACT_NONE) {
            SetCursor(LoadCursor(NULL, IDC_HAND));
            return TRUE;
        }
        break;

    case WM_LBUTTONDOWN: {
        POINT pt = { GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam) };
        for (int i = G.n_hits - 1; i >= 0; i--) {
            if (PtInRect(&G.hits[i].rc, pt)) {
                handle_action(G.hits[i].action);
                break;
            }
        }
        return 0;
    }

    case WM_APP_IPC_LINE: {
        char *line = (char *)lParam;
        if (line) {
            handle_ipc_json(line);
            free(line);
        }
        return 0;
    }

    case WM_TIMER:
        if (G.toast_msg[0] && GetTickCount() >= G.toast_until) {
            G.toast_msg[0] = '\0';
            InvalidateRect(hwnd, NULL, FALSE);
        }
        return 0;

    case WM_DESTROY:
        KillTimer(hwnd, TIMER_UI_REFRESH);
        if (G.ipc) { lf_ipc_stop(G.ipc); G.ipc = NULL; }
        DeleteObject(G.fTitle); DeleteObject(G.fH2); DeleteObject(G.fBold);
        DeleteObject(G.fBody); DeleteObject(G.fSmall); DeleteObject(G.fMono);
        DeleteObject(G.fMonoSm); DeleteObject(G.fKpi);
        DeleteObject(G.brInput); DeleteObject(G.brCard);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcA(hwnd, msg, wParam, lParam);
}

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE hPrev, LPSTR lpCmdLine, int nCmdShow) {
    (void)hPrev;
    memset(&G, 0, sizeof(G));
    G.pg_selected_run = -1;

    /* Enable sharp per-monitor DPI awareness dynamically */
    HMODULE u32 = GetModuleHandleA("user32.dll");
    if (u32) {
        typedef BOOL (WINAPI *SetDpiCtxFn)(DPI_AWARENESS_CONTEXT);
        SetDpiCtxFn fn = (SetDpiCtxFn)(void *)GetProcAddress(u32, "SetProcessDpiAwarenessContext");
        if (fn) fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }

    lf_find_project_root(G.project_root, sizeof(G.project_root));
    lf_find_python_exe(G.project_root, G.python_exe, sizeof(G.python_exe));

    /* Optional --tab <0..4> CLI flag */
    int start_tab = 0;
    if (lpCmdLine) {
        const char *tp = strstr(lpCmdLine, "--tab");
        if (tp) {
            int t = atoi(tp + 5);
            if (t >= 0 && t <= 4) start_tab = t;
        }
    }

    WNDCLASSEXA wc;
    memset(&wc, 0, sizeof(wc));
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.hbrBackground = NULL;
    wc.lpszClassName = "LoopForge1BNativeStudioWnd";
    RegisterClassExA(&wc);

    HWND hwnd = CreateWindowExA(
        0, wc.lpszClassName, "LoopForge-1B Studio (Native C Desktop App - Zero Ports)",
        WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
        CW_USEDEFAULT, CW_USEDEFAULT, 1380, 860,
        NULL, NULL, hInst, NULL
    );
    if (!hwnd) return 1;

    switch_tab(start_tab);
    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    MSG msg;
    while (GetMessageA(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
    return (int)msg.wParam;
}

#endif /* _WIN32 */
