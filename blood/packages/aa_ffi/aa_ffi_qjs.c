/*
 * aa_ffi_qjs.c — Sandboxed synchronous QuickJS-NG runtime for agent-android Blood port.
 *
 * Hard invariants:
 * - Synchronous-only execution: any Promise return or pending job fails with SCRIPT_ASYNC_UNSUPPORTED.
 * - Monotonic read-only allow_control clamping: when allow_control == 0, mutating android/phone
 *   methods throw CONTROL_DISABLED inside C before touching IPC.
 * - Hard resource bounds: memory limit, native stack limit, wall-clock interrupt handler, and
 *   host-bridge call cap (SCRIPT_BUDGET_EXCEEDED).
 * - Host bridge speaks single-line JSON-RPC 2.0 over a 0600 Unix Domain Socket (live daemon or
 *   ephemeral in-process mock/direct server).
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <time.h>
#include <errno.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/un.h>

#include "quickjs/quickjs.h"

/* =========================================================================
 * Dynamic byte buffer & JSON string escaping helpers
 * ========================================================================= */

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} QjsBuf;

static int qbuf_reserve(QjsBuf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return 1;
    size_t ncap = b->cap ? b->cap * 2 : 256;
    while (ncap < b->len + extra + 1) ncap *= 2;
    char *nd = (char *)realloc(b->data, ncap);
    if (!nd) return 0;
    b->data = nd;
    b->cap = ncap;
    return 1;
}

static void qbuf_push(QjsBuf *b, const char *s, size_t n) {
    if (!qbuf_reserve(b, n)) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void qbuf_push_str(QjsBuf *b, const char *s) {
    if (!s) return;
    qbuf_push(b, s, strlen(s));
}

static void qbuf_push_json_str(QjsBuf *b, const char *s) {
    qbuf_push(b, "\"", 1);
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            unsigned char c = *p;
            if (c == '"') qbuf_push_str(b, "\\\"");
            else if (c == '\\') qbuf_push_str(b, "\\\\");
            else if (c == '\n') qbuf_push_str(b, "\\n");
            else if (c == '\r') qbuf_push_str(b, "\\r");
            else if (c == '\t') qbuf_push_str(b, "\\t");
            else if (c < 0x20) {
                char esc[8];
                snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
                qbuf_push_str(b, esc);
            } else {
                qbuf_push(b, (const char *)&c, 1);
            }
        }
    }
    qbuf_push(b, "\"", 1);
}

static uint64_t now_monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

/* =========================================================================
 * Script execution context & sandbox interrupt handler
 * ========================================================================= */

typedef struct {
    char ipc_sock[512];
    int allow_control;
    uint64_t start_ms;
    uint64_t max_cpu_ms;
    uint32_t host_calls;
    uint32_t max_host_calls;
    int budget_exceeded;
    char policy_err_code[64];
    char policy_err_msg[512];
    QjsBuf logs_json;
    uint32_t log_count;
} AaQjsState;

static int aa_qjs_interrupt(JSContext *ctx, void *opaque) {
    (void)ctx;
    AaQjsState *st = (AaQjsState *)opaque;
    if (!st) return 0;
    if (st->max_cpu_ms > 0) {
        uint64_t elapsed = now_monotonic_ms() - st->start_ms;
        if (elapsed >= st->max_cpu_ms) {
            st->budget_exceeded = 1;
            return 1;
        }
    }
    return 0;
}

/* =========================================================================
 * Unix Domain Socket JSON-RPC 2.0 single-line client (host bridge)
 * ========================================================================= */

static int uds_rpc_call(
    const char *sock_path,
    const char *method,
    const char *params_json,
    uint32_t req_id,
    QjsBuf *resp_out
) {
    if (!sock_path || sock_path[0] == '\0') return -1;
    size_t plen = strlen(sock_path);
    if (plen >= sizeof(((struct sockaddr_un *)0)->sun_path)) return -2;

    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -3;

    struct timeval tv;
    tv.tv_sec = 10;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, sock_path, plen + 1);

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -4;
    }

    QjsBuf req = {0};
    char id_buf[32];
    snprintf(id_buf, sizeof(id_buf), "%u", (unsigned)req_id);
    qbuf_push_str(&req, "{\"jsonrpc\":\"2.0\",\"id\":");
    qbuf_push_str(&req, id_buf);
    qbuf_push_str(&req, ",\"method\":");
    qbuf_push_json_str(&req, method);
    qbuf_push_str(&req, ",\"params\":");
    qbuf_push_str(&req, (params_json && params_json[0]) ? params_json : "{}");
    qbuf_push_str(&req, "}\n");

    size_t sent = 0;
    while (sent < req.len) {
        ssize_t n = send(fd, req.data + sent, req.len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            free(req.data);
            close(fd);
            return -5;
        }
        sent += (size_t)n;
    }
    free(req.data);

    char chunk[4096];
    for (;;) {
        ssize_t n = recv(fd, chunk, sizeof(chunk), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -6;
        }
        if (n == 0) break;
        char *nl = (char *)memchr(chunk, '\n', (size_t)n);
        if (nl) {
            qbuf_push(resp_out, chunk, (size_t)(nl - chunk));
            break;
        }
        qbuf_push(resp_out, chunk, (size_t)n);
        if (resp_out->len > 16 * 1024 * 1024) break;
    }
    close(fd);
    return (resp_out->len > 0) ? 0 : -7;
}

/* =========================================================================
 * Native JS host functions: __aa_rpc, __aa_log, __aa_sleep
 * ========================================================================= */

static int is_mutating_rpc_method(const char *m) {
    if (!m) return 1;
    if (strcmp(m, "status") == 0 || strcmp(m, "android_status") == 0 ||
        strcmp(m, "observe") == 0 || strcmp(m, "android_observe") == 0 ||
        strcmp(m, "ax") == 0 || strcmp(m, "android_ax") == 0 ||
        strcmp(m, "read") == 0 || strcmp(m, "android_read") == 0 ||
        strcmp(m, "find") == 0 || strcmp(m, "android_find") == 0 ||
        strcmp(m, "apps") == 0 || strcmp(m, "android_apps") == 0 ||
        strcmp(m, "devices") == 0 || strcmp(m, "android_devices") == 0 ||
        strcmp(m, "capabilities") == 0 || strcmp(m, "android_capabilities") == 0 ||
        strcmp(m, "doctor") == 0 || strcmp(m, "android_doctor") == 0 ||
        strcmp(m, "qa") == 0 || strcmp(m, "android_qa") == 0 ||
        strcmp(m, "ping") == 0 || strcmp(m, "daemon_status") == 0) {
        return 0;
    }
    return 1;
}

static JSValue js_aa_log(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)this_val;
    AaQjsState *st = (AaQjsState *)JS_GetContextOpaque(ctx);
    if (!st) return JS_UNDEFINED;

    QjsBuf line = {0};
    for (int i = 0; i < argc; i++) {
        if (i > 0) qbuf_push(&line, " ", 1);
        const char *s = JS_ToCString(ctx, argv[i]);
        if (s) {
            qbuf_push_str(&line, s);
            JS_FreeCString(ctx, s);
        }
    }
    if (st->log_count > 0) qbuf_push(&st->logs_json, ",", 1);
    qbuf_push_json_str(&st->logs_json, line.data ? line.data : "");
    st->log_count++;
    free(line.data);
    return JS_UNDEFINED;
}

static JSValue js_aa_sleep(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)this_val;
    AaQjsState *st = (AaQjsState *)JS_GetContextOpaque(ctx);
    int64_t ms = 0;
    if (argc >= 1) JS_ToInt64(ctx, &ms, argv[0]);
    if (ms < 0) ms = 0;
    if (ms > 5000) ms = 5000;
    if (st && st->max_cpu_ms > 0) {
        uint64_t elapsed = now_monotonic_ms() - st->start_ms;
        if (elapsed + (uint64_t)ms >= st->max_cpu_ms) {
            st->budget_exceeded = 1;
            return JS_ThrowInternalError(ctx, "SCRIPT_BUDGET_EXCEEDED: sleep would exceed script timeout");
        }
    }
    if (ms > 0) {
        struct timespec req;
        req.tv_sec = ms / 1000;
        req.tv_nsec = (ms % 1000) * 1000000L;
        nanosleep(&req, NULL);
    }
    return JS_UNDEFINED;
}

static JSValue js_aa_rpc(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    (void)this_val;
    AaQjsState *st = (AaQjsState *)JS_GetContextOpaque(ctx);
    if (!st) return JS_ThrowInternalError(ctx, "SCRIPT_INTERNAL: missing state");
    if (argc < 1) return JS_ThrowTypeError(ctx, "method required");

    const char *method = JS_ToCString(ctx, argv[0]);
    if (!method) return JS_EXCEPTION;

    /* Operator-only latch methods are NEVER callable from scripts */
    if (strcmp(method, "resume") == 0 || strcmp(method, "estop_clear") == 0 ||
        strcmp(method, "quarantine_clear") == 0 || strcmp(method, "daemon_stop") == 0) {
        snprintf(st->policy_err_code, sizeof(st->policy_err_code), "OPERATOR_ONLY");
        snprintf(st->policy_err_msg, sizeof(st->policy_err_msg),
                 "Method '%s' is operator-only and forbidden in scripts.", method);
        JS_FreeCString(ctx, method);
        return JS_ThrowInternalError(ctx, "OPERATOR_ONLY");
    }

    /* Monotonic read-only clamping */
    if (!st->allow_control && is_mutating_rpc_method(method)) {
        snprintf(st->policy_err_code, sizeof(st->policy_err_code), "CONTROL_DISABLED");
        snprintf(st->policy_err_msg, sizeof(st->policy_err_msg),
                 "Mutating SDK call '%s' blocked in read-only script session (pass --allow-control).", method);
        JS_FreeCString(ctx, method);
        return JS_ThrowInternalError(ctx, "CONTROL_DISABLED");
    }

    /* Host call budget */
    if (st->max_host_calls > 0 && st->host_calls >= st->max_host_calls) {
        st->budget_exceeded = 1;
        JS_FreeCString(ctx, method);
        return JS_ThrowInternalError(ctx, "SCRIPT_BUDGET_EXCEEDED: host call limit reached");
    }
    st->host_calls++;

    const char *params_c = "{}";
    char *owned_params = NULL;
    if (argc >= 2 && !JS_IsUndefined(argv[1]) && !JS_IsNull(argv[1])) {
        JSValue jstr = JS_JSONStringify(ctx, argv[1], JS_UNDEFINED, JS_UNDEFINED);
        if (JS_IsException(jstr)) {
            JS_FreeCString(ctx, method);
            return JS_EXCEPTION;
        }
        const char *ps = JS_ToCString(ctx, jstr);
        if (ps) {
            owned_params = strdup(ps);
            params_c = owned_params ? owned_params : "{}";
            JS_FreeCString(ctx, ps);
        }
        JS_FreeValue(ctx, jstr);
    }

    QjsBuf resp = {0};
    int rc = uds_rpc_call(st->ipc_sock, method, params_c, st->host_calls, &resp);
    JS_FreeCString(ctx, method);
    free(owned_params);

    if (rc != 0 || !resp.data) {
        free(resp.data);
        return JS_ThrowInternalError(ctx, "IPC_FAILED: host RPC failed (rc=%d)", rc);
    }

    JSValue parsed = JS_ParseJSON(ctx, resp.data, resp.len, "<rpc>");
    free(resp.data);
    if (JS_IsException(parsed)) {
        return JS_ThrowInternalError(ctx, "IPC_BAD_JSON: failed to parse host RPC response");
    }

    JSValue err_val = JS_GetPropertyStr(ctx, parsed, "error");
    if (!JS_IsUndefined(err_val) && !JS_IsNull(err_val)) {
        JSValue msg_val = JS_GetPropertyStr(ctx, err_val, "message");
        const char *msg_c = JS_ToCString(ctx, msg_val);
        JSValue thrown = JS_ThrowInternalError(ctx, "%s", msg_c ? msg_c : "RPC error");
        if (msg_c) JS_FreeCString(ctx, msg_c);
        JS_FreeValue(ctx, msg_val);
        JS_FreeValue(ctx, err_val);
        JS_FreeValue(ctx, parsed);
        return thrown;
    }
    JS_FreeValue(ctx, err_val);

    JSValue res_val = JS_GetPropertyStr(ctx, parsed, "result");
    JS_FreeValue(ctx, parsed);
    return res_val;
}

static const char *k_sdk_bootstrap_js =
    "const __sdk = {\n"
    "  status: () => __aa_rpc('status', {}),\n"
    "  devices: () => __aa_rpc('devices', {}),\n"
    "  capabilities: () => __aa_rpc('capabilities', {}),\n"
    "  observe: (opts) => __aa_rpc('observe', opts || {}),\n"
    "  ax: () => __aa_rpc('ax', {}),\n"
    "  read: (opts) => __aa_rpc('read', opts || {}),\n"
    "  find: (sel) => __aa_rpc('find', typeof sel === 'string' ? { selector: sel } : (sel || {})),\n"
    "  apps: (q) => __aa_rpc('apps', typeof q === 'string' ? { query: q } : (q || {})),\n"
    "  doctor: (opts) => __aa_rpc('doctor', opts || {}),\n"
    "  qa: () => __aa_rpc('qa', { read_only: true }),\n"
    "  act: (p) => __aa_rpc('act', p || {}),\n"
    "  tap: (a, b) => {\n"
    "    if (typeof a === 'string') return __aa_rpc('act', a.startsWith('@') ? { action: 'tap', ref: a } : { action: 'tap', selector: a });\n"
    "    if (typeof a === 'object' && a !== null) return __aa_rpc('act', Object.assign({ action: 'tap' }, a));\n"
    "    return __aa_rpc('act', { action: 'tap', x: a | 0, y: b | 0 });\n"
    "  },\n"
    "  type: (text, target) => {\n"
    "    const p = { action: 'type', text: String(text == null ? '' : text) };\n"
    "    if (typeof target === 'string') { if (target.startsWith('@')) p.ref = target; else p.selector = target; }\n"
    "    return __aa_rpc('act', p);\n"
    "  },\n"
    "  swipe: (x1, y1, x2, y2, dur) => __aa_rpc('act', { action: 'swipe', x: x1|0, y: y1|0, x2: x2|0, y2: y2|0, duration_ms: dur || 250 }),\n"
    "  scroll: (dir) => __aa_rpc('act', { action: 'scroll', direction: dir || 'down' }),\n"
    "  key: (k) => __aa_rpc('act', { action: 'press', key: String(k) }),\n"
    "  button: (k) => __aa_rpc('act', { action: 'press', key: String(k) }),\n"
    "  home: () => __aa_rpc('act', { action: 'home' }),\n"
    "  back: () => __aa_rpc('act', { action: 'back' }),\n"
    "  launch: (pkg) => __aa_rpc('act', { action: 'open_app', package: String(pkg) }),\n"
    "  sleep: (ms) => __aa_sleep(ms | 0),\n"
    "  log: (...xs) => __aa_log(...xs)\n"
    "};\n"
    "globalThis.android = __sdk;\n"
    "globalThis.phone = __sdk;\n"
    "globalThis.console = { log: (...xs) => __aa_log(...xs), info: (...xs) => __aa_log(...xs), warn: (...xs) => __aa_log(...xs), error: (...xs) => __aa_log(...xs) };\n"
    "if (typeof globalThis.__state !== 'object' || globalThis.__state === null) globalThis.__state = {};\n";

/* =========================================================================
 * Public C-FFI exports
 * ========================================================================= */

int32_t aa_qjs_version(uint8_t *out, size_t out_len) {
    const char *v = JS_GetVersion();
    if (!v || !out || out_len == 0) return -1;
    size_t n = strlen(v);
    if (n > out_len) n = out_len;
    memcpy(out, v, n);
    return (int32_t)n;
}

static int32_t write_out_buf(const QjsBuf *src, uint8_t *out, size_t out_len) {
    if (!out || out_len == 0 || !src || !src->data) return -1;
    size_t n = src->len;
    if (n > out_len) return -2;
    memcpy(out, src->data, n);
    return (int32_t)n;
}

int32_t aa_qjs_eval(
    const uint8_t *code, size_t code_len,
    const uint8_t *args_json, size_t args_len,
    const uint8_t *ipc_sock, size_t ipc_sock_len,
    uint32_t allow_control,
    uint64_t max_mem_bytes,
    uint64_t max_stack_bytes,
    uint64_t max_cpu_ms,
    uint32_t max_host_calls,
    uint8_t *out, size_t out_len
) {
    if (!code || !out || out_len < 64) return -1;

    JSRuntime *rt = JS_NewRuntime();
    if (!rt) return -2;

    if (max_mem_bytes == 0) max_mem_bytes = 16ULL * 1024ULL * 1024ULL;
    if (max_stack_bytes == 0) max_stack_bytes = 256ULL * 1024ULL;
    if (max_cpu_ms == 0) max_cpu_ms = 15000ULL;
    if (max_host_calls == 0) max_host_calls = 128U;

    JS_SetMemoryLimit(rt, (size_t)max_mem_bytes);
    JS_SetMaxStackSize(rt, (size_t)max_stack_bytes);

    AaQjsState st;
    memset(&st, 0, sizeof(st));
    if (ipc_sock && ipc_sock_len > 0 && ipc_sock_len < sizeof(st.ipc_sock)) {
        memcpy(st.ipc_sock, ipc_sock, ipc_sock_len);
        st.ipc_sock[ipc_sock_len] = '\0';
    }
    st.allow_control = allow_control ? 1 : 0;
    st.start_ms = now_monotonic_ms();
    st.max_cpu_ms = max_cpu_ms;
    st.max_host_calls = max_host_calls;

    JS_SetInterruptHandler(rt, aa_qjs_interrupt, &st);

    JSContext *ctx = JS_NewContext(rt);
    if (!ctx) {
        JS_FreeRuntime(rt);
        return -3;
    }
    JS_SetContextOpaque(ctx, &st);

    JSValue global = JS_GetGlobalObject(ctx);
    JS_SetPropertyStr(ctx, global, "__aa_rpc", JS_NewCFunction(ctx, js_aa_rpc, "__aa_rpc", 2));
    JS_SetPropertyStr(ctx, global, "__aa_log", JS_NewCFunction(ctx, js_aa_log, "__aa_log", 1));
    JS_SetPropertyStr(ctx, global, "__aa_sleep", JS_NewCFunction(ctx, js_aa_sleep, "__aa_sleep", 1));

    /* Parse and attach `args` global */
    JSValue args_val = JS_UNDEFINED;
    if (args_json && args_len > 0) {
        char *abuf = (char *)malloc(args_len + 1);
        if (abuf) {
            memcpy(abuf, args_json, args_len);
            abuf[args_len] = '\0';
            args_val = JS_ParseJSON(ctx, abuf, args_len, "<args>");
            free(abuf);
        }
    }
    if (JS_IsException(args_val) || JS_IsUndefined(args_val)) {
        JSValue exc = JS_GetException(ctx);
        JS_FreeValue(ctx, exc);
        args_val = JS_NewObject(ctx);
    }
    JS_SetPropertyStr(ctx, global, "args", args_val);
    JS_FreeValue(ctx, global);

    /* Bootstrap android / phone / console SDK */
    JSValue boot = JS_Eval(ctx, k_sdk_bootstrap_js, strlen(k_sdk_bootstrap_js), "<sdk>", JS_EVAL_TYPE_GLOBAL);
    if (JS_IsException(boot)) {
        JS_FreeValue(ctx, boot);
        JS_FreeContext(ctx);
        JS_FreeRuntime(rt);
        free(st.logs_json.data);
        return -4;
    }
    JS_FreeValue(ctx, boot);

    /* Copy script source as NUL-terminated buffer and execute synchronously */
    char *src = (char *)malloc(code_len + 1);
    if (!src) {
        JS_FreeContext(ctx);
        JS_FreeRuntime(rt);
        free(st.logs_json.data);
        return -5;
    }
    memcpy(src, code, code_len);
    src[code_len] = '\0';

    JSValue val = JS_Eval(ctx, src, code_len, "<script>", JS_EVAL_TYPE_GLOBAL);
    free(src);

    uint64_t elapsed_ms = now_monotonic_ms() - st.start_ms;
    QjsBuf res = {0};

    if (JS_IsException(val)) {
        JSValue exc = JS_GetException(ctx);
        const char *emsg = JS_ToCString(ctx, exc);
        const char *code_str = "SCRIPT_ERROR";
        const char *msg_str = emsg ? emsg : "QuickJS exception";
        if (st.policy_err_code[0] != '\0') {
            code_str = st.policy_err_code;
            msg_str = st.policy_err_msg;
        } else if (st.budget_exceeded) {
            code_str = "SCRIPT_BUDGET_EXCEEDED";
            msg_str = "Script exceeded CPU/wall-clock or host-call budget.";
        }
        qbuf_push_str(&res, "{\"ok\":false,\"code\":");
        qbuf_push_json_str(&res, code_str);
        qbuf_push_str(&res, ",\"message\":");
        qbuf_push_json_str(&res, msg_str);
        qbuf_push_str(&res, ",\"logs\":[");
        if (st.logs_json.data) qbuf_push(&res, st.logs_json.data, st.logs_json.len);
        char tail[128];
        snprintf(tail, sizeof(tail), "],\"host_calls\":%u,\"elapsed_ms\":%llu}",
                 (unsigned)st.host_calls, (unsigned long long)elapsed_ms);
        qbuf_push_str(&res, tail);
        if (emsg) JS_FreeCString(ctx, emsg);
        JS_FreeValue(ctx, exc);
    } else if (JS_IsPromise(val) || JS_IsJobPending(rt)) {
        /* Reject async/Promise return or queued microtask jobs */
        qbuf_push_str(&res, "{\"ok\":false,\"code\":\"SCRIPT_ASYNC_UNSUPPORTED\",\"message\":\"QuickJS Code Mode scripts are synchronous; Promise results and async jobs are not supported.\",\"logs\":[");
        if (st.logs_json.data) qbuf_push(&res, st.logs_json.data, st.logs_json.len);
        char tail[128];
        snprintf(tail, sizeof(tail), "],\"host_calls\":%u,\"elapsed_ms\":%llu}",
                 (unsigned)st.host_calls, (unsigned long long)elapsed_ms);
        qbuf_push_str(&res, tail);
    } else {
        qbuf_push_str(&res, "{\"ok\":true,\"value\":");
        if (JS_IsUndefined(val)) {
            qbuf_push_str(&res, "null");
        } else {
            JSValue jv = JS_JSONStringify(ctx, val, JS_UNDEFINED, JS_UNDEFINED);
            if (JS_IsException(jv) || JS_IsUndefined(jv)) {
                JSValue exc = JS_GetException(ctx);
                JS_FreeValue(ctx, exc);
                const char *s = JS_ToCString(ctx, val);
                qbuf_push_json_str(&res, s ? s : "");
                if (s) JS_FreeCString(ctx, s);
            } else {
                const char *s = JS_ToCString(ctx, jv);
                qbuf_push_str(&res, s ? s : "null");
                if (s) JS_FreeCString(ctx, s);
            }
            JS_FreeValue(ctx, jv);
        }
        qbuf_push_str(&res, ",\"logs\":[");
        if (st.logs_json.data) qbuf_push(&res, st.logs_json.data, st.logs_json.len);
        char tail[128];
        snprintf(tail, sizeof(tail), "],\"host_calls\":%u,\"elapsed_ms\":%llu}",
                 (unsigned)st.host_calls, (unsigned long long)elapsed_ms);
        qbuf_push_str(&res, tail);
    }

    JS_FreeValue(ctx, val);
    JS_FreeContext(ctx);
    JS_FreeRuntime(rt);
    free(st.logs_json.data);

    int32_t written = write_out_buf(&res, out, out_len);
    free(res.data);
    return written;
}

/* =========================================================================
 * Persistent QuickJS-NG REPL Sessions (process-resident, mutex-protected)
 * ========================================================================= */

#define MAX_QJS_SESSIONS 32

typedef struct {
    int in_use;
    char session_id[128];
    JSRuntime *rt;
    JSContext *ctx;
    AaQjsState state;
    int allow_control;
    uint64_t eval_count;
    uint64_t created_ms;
    uint64_t last_used_ms;
} AaQjsSession;

static pthread_mutex_t g_qjs_sessions_mu = PTHREAD_MUTEX_INITIALIZER;
static AaQjsSession g_qjs_sessions[MAX_QJS_SESSIONS];

static void qjs_session_destroy_slot(AaQjsSession *sess) {
    if (!sess || !sess->in_use) return;
    if (sess->ctx) {
        JS_FreeContext(sess->ctx);
        sess->ctx = NULL;
    }
    if (sess->rt) {
        JS_FreeRuntime(sess->rt);
        sess->rt = NULL;
    }
    free(sess->state.logs_json.data);
    memset(sess, 0, sizeof(*sess));
}

static int qjs_session_find_locked(const char *sid) {
    for (int i = 0; i < MAX_QJS_SESSIONS; i++) {
        if (g_qjs_sessions[i].in_use && strcmp(g_qjs_sessions[i].session_id, sid) == 0) {
            return i;
        }
    }
    return -1;
}

static int qjs_session_alloc_slot_locked(void) {
    int lru_idx = 0;
    uint64_t lru_ms = UINT64_MAX;
    for (int i = 0; i < MAX_QJS_SESSIONS; i++) {
        if (!g_qjs_sessions[i].in_use) return i;
        if (g_qjs_sessions[i].last_used_ms < lru_ms) {
            lru_ms = g_qjs_sessions[i].last_used_ms;
            lru_idx = i;
        }
    }
    qjs_session_destroy_slot(&g_qjs_sessions[lru_idx]);
    return lru_idx;
}

static int qjs_session_init_slot_locked(
    AaQjsSession *sess,
    const char *sid,
    int allow_control,
    uint64_t max_mem_bytes,
    uint64_t max_stack_bytes
) {
    memset(sess, 0, sizeof(*sess));
    snprintf(sess->session_id, sizeof(sess->session_id), "%s", sid);

    JSRuntime *rt = JS_NewRuntime();
    if (!rt) return -2;

    if (max_mem_bytes == 0) max_mem_bytes = 16ULL * 1024ULL * 1024ULL;
    if (max_stack_bytes == 0) max_stack_bytes = 256ULL * 1024ULL;
    JS_SetMemoryLimit(rt, (size_t)max_mem_bytes);
    JS_SetMaxStackSize(rt, (size_t)max_stack_bytes);
    JS_SetInterruptHandler(rt, aa_qjs_interrupt, &sess->state);

    JSContext *ctx = JS_NewContext(rt);
    if (!ctx) {
        JS_FreeRuntime(rt);
        return -3;
    }
    JS_SetContextOpaque(ctx, &sess->state);

    JSValue global = JS_GetGlobalObject(ctx);
    JS_SetPropertyStr(ctx, global, "__aa_rpc", JS_NewCFunction(ctx, js_aa_rpc, "__aa_rpc", 2));
    JS_SetPropertyStr(ctx, global, "__aa_log", JS_NewCFunction(ctx, js_aa_log, "__aa_log", 1));
    JS_SetPropertyStr(ctx, global, "__aa_sleep", JS_NewCFunction(ctx, js_aa_sleep, "__aa_sleep", 1));
    JS_SetPropertyStr(ctx, global, "args", JS_NewObject(ctx));
    JS_SetPropertyStr(ctx, global, "__state", JS_NewObject(ctx));
    JS_FreeValue(ctx, global);

    JSValue boot = JS_Eval(ctx, k_sdk_bootstrap_js, strlen(k_sdk_bootstrap_js), "<sdk>", JS_EVAL_TYPE_GLOBAL);
    if (JS_IsException(boot)) {
        JSValue exc = JS_GetException(ctx);
        JS_FreeValue(ctx, exc);
        JS_FreeValue(ctx, boot);
        JS_FreeContext(ctx);
        JS_FreeRuntime(rt);
        return -4;
    }
    JS_FreeValue(ctx, boot);

    uint64_t now = now_monotonic_ms();
    sess->in_use = 1;
    sess->rt = rt;
    sess->ctx = ctx;
    sess->allow_control = allow_control ? 1 : 0;
    sess->state.allow_control = sess->allow_control;
    sess->eval_count = 0;
    sess->created_ms = now;
    sess->last_used_ms = now;
    return 0;
}

static void qjs_session_set_args(JSContext *ctx, const uint8_t *args_json, size_t args_len) {
    JSValue global = JS_GetGlobalObject(ctx);
    JSValue args_val = JS_UNDEFINED;
    if (args_json && args_len > 0) {
        char *abuf = (char *)malloc(args_len + 1);
        if (abuf) {
            memcpy(abuf, args_json, args_len);
            abuf[args_len] = '\0';
            args_val = JS_ParseJSON(ctx, abuf, args_len, "<args>");
            free(abuf);
        }
    }
    if (JS_IsException(args_val) || JS_IsUndefined(args_val)) {
        JSValue exc = JS_GetException(ctx);
        JS_FreeValue(ctx, exc);
        args_val = JS_NewObject(ctx);
    }
    JS_SetPropertyStr(ctx, global, "args", args_val);
    JS_FreeValue(ctx, global);
}

static void qjs_session_drain_pending_jobs(AaQjsSession *sess) {
    if (!sess || !sess->rt) return;
    int saved_allow = sess->state.allow_control;
    uint32_t saved_max_calls = sess->state.max_host_calls;
    uint32_t saved_calls = sess->state.host_calls;
    /* Block any host RPCs while draining rejected microtasks */
    sess->state.allow_control = 0;
    sess->state.max_host_calls = 1;
    sess->state.host_calls = 1;

    int guard = 0;
    while (JS_IsJobPending(sess->rt) && guard < 128) {
        JSContext *jctx = NULL;
        int jrc = JS_ExecutePendingJob(sess->rt, &jctx);
        if (jrc < 0 && jctx) {
            JSValue jexc = JS_GetException(jctx);
            JS_FreeValue(jctx, jexc);
        }
        if (jrc == 0) break;
        guard++;
    }

    sess->state.allow_control = saved_allow;
    sess->state.max_host_calls = saved_max_calls;
    sess->state.host_calls = saved_calls;
}

int32_t aa_qjs_session_eval(
    const uint8_t *session_id, size_t sid_len,
    const uint8_t *code, size_t code_len,
    const uint8_t *args_json, size_t args_len,
    const uint8_t *ipc_sock, size_t ipc_sock_len,
    uint32_t allow_control,
    uint64_t max_mem_bytes,
    uint64_t max_stack_bytes,
    uint64_t max_cpu_ms,
    uint32_t max_host_calls,
    uint32_t reset,
    uint8_t *out, size_t out_len
) {
    if (!session_id || sid_len == 0 || sid_len >= sizeof(((AaQjsSession *)0)->session_id)) return -1;
    if (!out || out_len < 64) return -1;
    if (code_len > 0 && !code) return -1;

    char sid[128];
    memcpy(sid, session_id, sid_len);
    sid[sid_len] = '\0';

    if (max_mem_bytes == 0) max_mem_bytes = 16ULL * 1024ULL * 1024ULL;
    if (max_stack_bytes == 0) max_stack_bytes = 256ULL * 1024ULL;
    if (max_cpu_ms == 0) max_cpu_ms = 15000ULL;
    if (max_host_calls == 0) max_host_calls = 128U;

    pthread_mutex_lock(&g_qjs_sessions_mu);

    int idx = qjs_session_find_locked(sid);
    AaQjsSession *sess = NULL;

    if (reset != 0) {
        if (idx >= 0) {
            qjs_session_destroy_slot(&g_qjs_sessions[idx]);
        } else {
            idx = qjs_session_alloc_slot_locked();
        }
        int init_rc = qjs_session_init_slot_locked(
            &g_qjs_sessions[idx], sid, allow_control ? 1 : 0, max_mem_bytes, max_stack_bytes
        );
        if (init_rc != 0) {
            pthread_mutex_unlock(&g_qjs_sessions_mu);
            return init_rc;
        }
        sess = &g_qjs_sessions[idx];

        if (code_len == 0) {
            QjsBuf res = {0};
            qbuf_push_str(&res, "{\"ok\":true,\"session_id\":");
            qbuf_push_json_str(&res, sess->session_id);
            qbuf_push_str(&res, ",\"reset\":true,\"eval_count\":0,\"value\":null,\"logs\":[],\"host_calls\":0,\"elapsed_ms\":0,\"allow_control\":");
            qbuf_push_str(&res, sess->allow_control ? "true}" : "false}");
            pthread_mutex_unlock(&g_qjs_sessions_mu);
            int32_t written = write_out_buf(&res, out, out_len);
            free(res.data);
            return written;
        }
    } else if (idx < 0) {
        idx = qjs_session_alloc_slot_locked();
        int init_rc = qjs_session_init_slot_locked(
            &g_qjs_sessions[idx], sid, allow_control ? 1 : 0, max_mem_bytes, max_stack_bytes
        );
        if (init_rc != 0) {
            pthread_mutex_unlock(&g_qjs_sessions_mu);
            return init_rc;
        }
        sess = &g_qjs_sessions[idx];
    } else {
        sess = &g_qjs_sessions[idx];
        /* Monotonic read-only clamping: once read-only, never re-escalate */
        sess->allow_control = (sess->allow_control && allow_control) ? 1 : 0;
        JS_SetMemoryLimit(sess->rt, (size_t)max_mem_bytes);
        JS_SetMaxStackSize(sess->rt, (size_t)max_stack_bytes);
    }

    /* Update stack top for cross-call/cross-thread safety */
    JS_UpdateStackTop(sess->rt);

    /* Reset per-turn execution state while preserving JS heap */
    sess->state.ipc_sock[0] = '\0';
    if (ipc_sock && ipc_sock_len > 0 && ipc_sock_len < sizeof(sess->state.ipc_sock)) {
        memcpy(sess->state.ipc_sock, ipc_sock, ipc_sock_len);
        sess->state.ipc_sock[ipc_sock_len] = '\0';
    }
    sess->state.allow_control = sess->allow_control;
    sess->state.start_ms = now_monotonic_ms();
    sess->state.max_cpu_ms = max_cpu_ms;
    sess->state.host_calls = 0;
    sess->state.max_host_calls = max_host_calls;
    sess->state.budget_exceeded = 0;
    sess->state.policy_err_code[0] = '\0';
    sess->state.policy_err_msg[0] = '\0';
    sess->state.logs_json.len = 0;
    if (sess->state.logs_json.data) sess->state.logs_json.data[0] = '\0';
    sess->state.log_count = 0;
    sess->last_used_ms = sess->state.start_ms;

    qjs_session_set_args(sess->ctx, args_json, args_len);

    char *src = (char *)malloc(code_len + 1);
    if (!src) {
        pthread_mutex_unlock(&g_qjs_sessions_mu);
        return -5;
    }
    if (code_len > 0) memcpy(src, code, code_len);
    src[code_len] = '\0';

    JSValue val = JS_Eval(sess->ctx, src, code_len, "<repl>", JS_EVAL_TYPE_GLOBAL);
    free(src);

    uint64_t elapsed_ms = now_monotonic_ms() - sess->state.start_ms;
    QjsBuf res = {0};

    if (JS_IsException(val)) {
        JSValue exc = JS_GetException(sess->ctx);
        const char *emsg = JS_ToCString(sess->ctx, exc);
        const char *code_str = "SCRIPT_ERROR";
        const char *msg_str = emsg ? emsg : "QuickJS exception";
        if (sess->state.policy_err_code[0] != '\0') {
            code_str = sess->state.policy_err_code;
            msg_str = sess->state.policy_err_msg;
        } else if (sess->state.budget_exceeded) {
            code_str = "SCRIPT_BUDGET_EXCEEDED";
            msg_str = "Script exceeded CPU/wall-clock or host-call budget.";
        }
        qbuf_push_str(&res, "{\"ok\":false,\"session_id\":");
        qbuf_push_json_str(&res, sess->session_id);
        qbuf_push_str(&res, ",\"persistent\":true,\"code\":");
        qbuf_push_json_str(&res, code_str);
        qbuf_push_str(&res, ",\"message\":");
        qbuf_push_json_str(&res, msg_str);
        qbuf_push_str(&res, ",\"logs\":[");
        if (sess->state.logs_json.data) {
            qbuf_push(&res, sess->state.logs_json.data, sess->state.logs_json.len);
        }
        char tail[192];
        snprintf(tail, sizeof(tail), "],\"host_calls\":%u,\"elapsed_ms\":%llu,\"eval_count\":%llu,\"allow_control\":%s}",
                 (unsigned)sess->state.host_calls,
                 (unsigned long long)elapsed_ms,
                 (unsigned long long)sess->eval_count,
                 sess->allow_control ? "true" : "false");
        qbuf_push_str(&res, tail);
        if (emsg) JS_FreeCString(sess->ctx, emsg);
        JS_FreeValue(sess->ctx, exc);
        JS_FreeValue(sess->ctx, val);
        if (JS_IsJobPending(sess->rt)) {
            qjs_session_drain_pending_jobs(sess);
        }
    } else if (JS_IsPromise(val) || JS_IsJobPending(sess->rt)) {
        JS_FreeValue(sess->ctx, val);
        qjs_session_drain_pending_jobs(sess);
        qbuf_push_str(&res, "{\"ok\":false,\"session_id\":");
        qbuf_push_json_str(&res, sess->session_id);
        qbuf_push_str(&res, ",\"persistent\":true,\"code\":\"SCRIPT_ASYNC_UNSUPPORTED\",\"message\":\"QuickJS Code Mode scripts are synchronous; Promise results and async jobs are not supported.\",\"logs\":[");
        if (sess->state.logs_json.data) {
            qbuf_push(&res, sess->state.logs_json.data, sess->state.logs_json.len);
        }
        char tail[192];
        snprintf(tail, sizeof(tail), "],\"host_calls\":%u,\"elapsed_ms\":%llu,\"eval_count\":%llu,\"allow_control\":%s}",
                 (unsigned)sess->state.host_calls,
                 (unsigned long long)elapsed_ms,
                 (unsigned long long)sess->eval_count,
                 sess->allow_control ? "true" : "false");
        qbuf_push_str(&res, tail);
    } else {
        sess->eval_count++;
        char head[128];
        qbuf_push_str(&res, "{\"ok\":true,\"session_id\":");
        qbuf_push_json_str(&res, sess->session_id);
        snprintf(head, sizeof(head), ",\"persistent\":true,\"eval_count\":%llu,\"value\":",
                 (unsigned long long)sess->eval_count);
        qbuf_push_str(&res, head);
        if (JS_IsUndefined(val)) {
            qbuf_push_str(&res, "null");
        } else {
            JSValue jv = JS_JSONStringify(sess->ctx, val, JS_UNDEFINED, JS_UNDEFINED);
            if (JS_IsException(jv) || JS_IsUndefined(jv)) {
                JSValue exc = JS_GetException(sess->ctx);
                JS_FreeValue(sess->ctx, exc);
                const char *s = JS_ToCString(sess->ctx, val);
                qbuf_push_json_str(&res, s ? s : "");
                if (s) JS_FreeCString(sess->ctx, s);
            } else {
                const char *s = JS_ToCString(sess->ctx, jv);
                qbuf_push_str(&res, s ? s : "null");
                if (s) JS_FreeCString(sess->ctx, s);
            }
            JS_FreeValue(sess->ctx, jv);
        }
        qbuf_push_str(&res, ",\"logs\":[");
        if (sess->state.logs_json.data) {
            qbuf_push(&res, sess->state.logs_json.data, sess->state.logs_json.len);
        }
        char tail[160];
        snprintf(tail, sizeof(tail), "],\"host_calls\":%u,\"elapsed_ms\":%llu,\"allow_control\":%s}",
                 (unsigned)sess->state.host_calls,
                 (unsigned long long)elapsed_ms,
                 sess->allow_control ? "true" : "false");
        qbuf_push_str(&res, tail);
        JS_FreeValue(sess->ctx, val);
    }

    sess->last_used_ms = now_monotonic_ms();
    pthread_mutex_unlock(&g_qjs_sessions_mu);

    int32_t written = write_out_buf(&res, out, out_len);
    free(res.data);
    return written;
}

int32_t aa_qjs_session_reset(const uint8_t *session_id, size_t sid_len) {
    if (!session_id || sid_len == 0 || sid_len >= sizeof(((AaQjsSession *)0)->session_id)) return 0;
    char sid[128];
    memcpy(sid, session_id, sid_len);
    sid[sid_len] = '\0';

    pthread_mutex_lock(&g_qjs_sessions_mu);
    int idx = qjs_session_find_locked(sid);
    int existed = 0;
    if (idx >= 0) {
        qjs_session_destroy_slot(&g_qjs_sessions[idx]);
        existed = 1;
    }
    pthread_mutex_unlock(&g_qjs_sessions_mu);
    return existed;
}

int32_t aa_qjs_session_list_json(uint8_t *out, size_t out_len) {
    if (!out || out_len < 4) return -1;
    QjsBuf res = {0};
    qbuf_push(&res, "[", 1);

    pthread_mutex_lock(&g_qjs_sessions_mu);
    int emitted = 0;
    for (int i = 0; i < MAX_QJS_SESSIONS; i++) {
        if (!g_qjs_sessions[i].in_use) continue;
        if (emitted > 0) qbuf_push(&res, ",", 1);
        qbuf_push_str(&res, "{\"session_id\":");
        qbuf_push_json_str(&res, g_qjs_sessions[i].session_id);
        char meta[128];
        snprintf(meta, sizeof(meta), ",\"eval_count\":%llu,\"allow_control\":%s,\"persistent\":true}",
                 (unsigned long long)g_qjs_sessions[i].eval_count,
                 g_qjs_sessions[i].allow_control ? "true" : "false");
        qbuf_push_str(&res, meta);
        emitted++;
    }
    pthread_mutex_unlock(&g_qjs_sessions_mu);

    qbuf_push(&res, "]", 1);
    int32_t written = write_out_buf(&res, out, out_len);
    free(res.data);
    return written;
}
