// Minimal JSON: a strict RFC 8259 parser into an arena-free tree (one malloc per node, freed with json_free) and a writer
// whose output matches Python's json.dumps(ensure_ascii=False) (what the chat template's `tojson` produces).
#ifndef JSON_H
#define JSON_H
#include <stddef.h>
#include <stdint.h>

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;

typedef struct jv jv;
struct jv {
  jtype t;
  int b;               // J_BOOL
  double num;          // J_NUM
  int is_int;          // J_NUM: the lexeme had no fraction or exponent
  char *s;             // J_STR: decoded UTF-8, NUL-terminated; J_NUM: the lexeme
  size_t n;            // J_STR: byte length; J_ARR / J_OBJ: element count
  jv **v;              // J_ARR: elements; J_OBJ: values
  char **k;            // J_OBJ: keys (document order, duplicates kept: the last one wins in jo_get)
};

// Parses a whole document (nesting depth <= 64). Returns NULL and a message in err when it is not valid JSON or not valid UTF-8.
jv *json_parse(const char *s, size_t n, char *err, size_t errn);
void json_free(jv *v);
const jv *jo_get(const jv *o, const char *key);   // NULL when absent or `o` is not an object

// An object's members as Python's dict holds them: each key once, at the place of its first occurrence with the value of its last; `sorted`: by key instead (code point
// order, which is strcmp's on UTF-8). `out` holds o->n of them; returns how many. A request may send tens of thousands of keys: n log n.
typedef struct {
  const char *k;
  const jv *v;
  size_t at;   // the first occurrence
} jo_item;
size_t jo_items(const jv *o, jo_item *out, int sorted);
// An index over any such items (call ids, say): sort them by key then `at`, and find the first of a key (`n` when there is none).
void jo_sort(jo_item *a, size_t n);
size_t jo_find(const jo_item *a, size_t n, const char *k);

// Growable output buffer.
typedef struct {
  char *p;
  size_t n, cap;
} jbuf;
void jb_put(jbuf *b, const char *s, size_t n);
void jb_puts(jbuf *b, const char *s);
void jb_putc(jbuf *b, char c);
void jb_printf(jbuf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
void jb_str(jbuf *b, const char *s, size_t n);   // a JSON string literal for the UTF-8 bytes
void jb_free(jbuf *b);
// json.dumps(v, ensure_ascii=False) with the default separators ", " and ": ".
void jb_dumps(jbuf *b, const jv *v);
// The same with separators=(",", ":") when `compact`, and sort_keys=True (at every level) when `sort_keys`.
void jb_dumps_with(jbuf *b, const jv *v, int compact, int sort_keys);

#endif
