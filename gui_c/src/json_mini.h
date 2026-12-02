#ifndef LOOPFORGE_JSON_MINI_H
#define LOOPFORGE_JSON_MINI_H

#include <stddef.h>

/* Find key inside JSON object span [json, json+len); returns pointer to value start or NULL. */
const char *jm_find_key(const char *json, size_t len, const char *key);

/* Extract string value at `val` (handles basic escapes); returns 1 on success. */
int jm_parse_string(const char *val, char *out, size_t out_sz);

/* Extract double value at `val`; returns 1 on success (0 if null/invalid). */
int jm_parse_double(const char *val, double *out);

/* Extract int value at `val`; returns 1 on success. */
int jm_parse_int(const char *val, int *out);

/* Extract bool value at `val` (0 or 1); returns 1 on success. */
int jm_parse_bool(const char *val, int *out);

/* Find matching closing bracket/brace for span starting at `{` or `[`. Returns length or 0. */
size_t jm_span_len(const char *start, const char *end);

/* Convenience getters on object span [json, json+len). */
int jm_get_str(const char *json, size_t len, const char *key, char *out, size_t out_sz);
int jm_get_double(const char *json, size_t len, const char *key, double *out);
int jm_get_int(const char *json, size_t len, const char *key, int *out);
int jm_get_bool(const char *json, size_t len, const char *key, int *out);
const char *jm_get_obj(const char *json, size_t len, const char *key, size_t *out_len);
const char *jm_get_arr(const char *json, size_t len, const char *key, size_t *out_len);

/* Escape UTF-8 string into JSON string literal contents (without surrounding quotes). */
void jm_escape_str(const char *src, char *dst, size_t dst_sz);

#endif /* LOOPFORGE_JSON_MINI_H */
