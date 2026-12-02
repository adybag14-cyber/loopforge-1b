#include "json_mini.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *skip_string(const char *p, const char *end) {
    if (p >= end || *p != '"') return p;
    p++;
    while (p < end) {
        if (*p == '\\') {
            p += 2;
        } else if (*p == '"') {
            return p + 1;
        } else {
            p++;
        }
    }
    return end;
}

size_t jm_span_len(const char *start, const char *end) {
    if (!start || start >= end) return 0;
    char open = *start;
    char close = (open == '{') ? '}' : (open == '[') ? ']' : 0;
    if (!close) return 0;
    int depth = 0;
    const char *p = start;
    while (p < end) {
        if (*p == '"') {
            p = skip_string(p, end);
            continue;
        }
        if (*p == open) depth++;
        else if (*p == close) {
            depth--;
            if (depth == 0) return (size_t)(p - start + 1);
        }
        p++;
    }
    return 0;
}

static const char *skip_value(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return end;
    if (*p == '"') return skip_string(p, end);
    if (*p == '{' || *p == '[') {
        size_t sl = jm_span_len(p, end);
        return sl ? p + sl : end;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

const char *jm_find_key(const char *json, size_t len, const char *key) {
    if (!json || !key || len < 2) return NULL;
    const char *end = json + len;
    const char *p = skip_ws(json, end);
    if (p >= end || *p != '{') return NULL;
    p++;
    size_t klen = strlen(key);
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') return NULL;
        if (*p == ',') { p++; continue; }
        if (*p != '"') return NULL;
        const char *ks = p + 1;
        const char *ke = skip_string(p, end);
        size_t actual_klen = (ke > ks) ? (size_t)(ke - ks - 1) : 0;
        p = skip_ws(ke, end);
        if (p >= end || *p != ':') return NULL;
        p = skip_ws(p + 1, end);
        if (actual_klen == klen && memcmp(ks, key, klen) == 0) {
            return p;
        }
        p = skip_value(p, end);
    }
    return NULL;
}

int jm_parse_string(const char *val, char *out, size_t out_sz) {
    if (!val || !out || out_sz == 0) return 0;
    while (*val && isspace((unsigned char)*val)) val++;
    if (*val != '"') return 0;
    val++;
    size_t j = 0;
    while (*val && *val != '"') {
        char c = *val++;
        if (c == '\\' && *val) {
            char e = *val++;
            if (e == 'n') c = '\n';
            else if (e == 'r') c = '\r';
            else if (e == 't') c = '\t';
            else if (e == '"' || e == '\\' || e == '/') c = e;
            else if (e == 'u' && val[0] && val[1] && val[2] && val[3]) {
                /* Simple ASCII/BMP skip */
                unsigned int code = 0;
                for (int k = 0; k < 4; k++) {
                    char h = val[k];
                    code <<= 4;
                    if (h >= '0' && h <= '9') code |= (unsigned int)(h - '0');
                    else if (h >= 'a' && h <= 'f') code |= (unsigned int)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') code |= (unsigned int)(h - 'A' + 10);
                }
                val += 4;
                if (code < 128) c = (char)code;
                else c = ' ';
            } else {
                c = e;
            }
        }
        if (j + 1 < out_sz) out[j++] = c;
    }
    out[j] = '\0';
    return 1;
}

int jm_parse_double(const char *val, double *out) {
    if (!val || !out) return 0;
    while (*val && isspace((unsigned char)*val)) val++;
    if (strncmp(val, "null", 4) == 0) return 0;
    char *ep = NULL;
    double v = strtod(val, &ep);
    if (ep == val) return 0;
    *out = v;
    return 1;
}

int jm_parse_int(const char *val, int *out) {
    double d = 0.0;
    if (!jm_parse_double(val, &d)) return 0;
    *out = (int)(d >= 0 ? d + 0.5 : d - 0.5);
    return 1;
}

int jm_parse_bool(const char *val, int *out) {
    if (!val || !out) return 0;
    while (*val && isspace((unsigned char)*val)) val++;
    if (strncmp(val, "true", 4) == 0) { *out = 1; return 1; }
    if (strncmp(val, "false", 5) == 0) { *out = 0; return 1; }
    return 0;
}

int jm_get_str(const char *json, size_t len, const char *key, char *out, size_t out_sz) {
    const char *v = jm_find_key(json, len, key);
    return v ? jm_parse_string(v, out, out_sz) : 0;
}

int jm_get_double(const char *json, size_t len, const char *key, double *out) {
    const char *v = jm_find_key(json, len, key);
    return v ? jm_parse_double(v, out) : 0;
}

int jm_get_int(const char *json, size_t len, const char *key, int *out) {
    const char *v = jm_find_key(json, len, key);
    return v ? jm_parse_int(v, out) : 0;
}

int jm_get_bool(const char *json, size_t len, const char *key, int *out) {
    const char *v = jm_find_key(json, len, key);
    return v ? jm_parse_bool(v, out) : 0;
}

const char *jm_get_obj(const char *json, size_t len, const char *key, size_t *out_len) {
    const char *v = jm_find_key(json, len, key);
    if (!v || *v != '{') return NULL;
    size_t sl = jm_span_len(v, json + len);
    if (!sl) return NULL;
    if (out_len) *out_len = sl;
    return v;
}

const char *jm_get_arr(const char *json, size_t len, const char *key, size_t *out_len) {
    const char *v = jm_find_key(json, len, key);
    if (!v || *v != '[') return NULL;
    size_t sl = jm_span_len(v, json + len);
    if (!sl) return NULL;
    if (out_len) *out_len = sl;
    return v;
}

void jm_escape_str(const char *src, char *dst, size_t dst_sz) {
    if (!dst || dst_sz == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t j = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && j + 2 < dst_sz; p++) {
        if (*p == '"' || *p == '\\') {
            dst[j++] = '\\';
            dst[j++] = (char)*p;
        } else if (*p == '\n') {
            dst[j++] = '\\'; dst[j++] = 'n';
        } else if (*p == '\r') {
            dst[j++] = '\\'; dst[j++] = 'r';
        } else if (*p == '\t') {
            dst[j++] = '\\'; dst[j++] = 't';
        } else if (*p < 0x20) {
            dst[j++] = ' ';
        } else {
            dst[j++] = (char)*p;
        }
    }
    dst[j] = '\0';
}
