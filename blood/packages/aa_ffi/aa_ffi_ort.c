/*
 * aa_ffi_ort.c — Lazy dlopen ONNX Runtime C API shim for agent-android Blood port.
 *
 * Uses dlopen(..., RTLD_LAZY | RTLD_LOCAL) so agent-android / agent-android-mcp keep zero
 * eager link dependency on libonnxruntime.so (preserving 7-8 shared libs & ~3 MiB daemon PSS).
 * Uses the strictly append-only ONNX Runtime C API vtable (ORT_API_VERSION = 17, supported by
 * ONNX Runtime 1.17 through 1.23+).
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <dlfcn.h>
#include <pthread.h>

/* Minimal exact ONNX Runtime C ABI types (ORT_API_VERSION = 17) */
#define AA_ORT_API_VERSION 17u
#define AA_ORT_LOGGING_WARNING 2
#define AA_ORT_ENABLE_ALL 99
#define AA_ORT_TENSOR_FLOAT 1
#define AA_ORT_ARENA_ALLOCATOR 1
#define AA_ORT_MEM_TYPE_DEFAULT 0

typedef struct OrtApiBase {
    const void *(*GetApi)(uint32_t version);
    const char *(*GetVersionString)(void);
} OrtApiBase;

typedef const OrtApiBase *(*fn_OrtGetApiBase)(void);

/* Exact Linux x86_64 vtable slot indices verified against ort-sys 2.0.0-rc.15 */
typedef int (*fn_GetErrorCode)(const void *status);
typedef const char *(*fn_GetErrorMessage)(const void *status);
typedef void *(*fn_CreateEnv)(int log_level, const char *logid, void **out_env);
typedef void *(*fn_CreateSession)(const void *env, const char *model_path, const void *opts, void **out_sess);
typedef void *(*fn_Run)(
    void *sess, const void *run_opts,
    const char *const *in_names, const void *const *in_vals, size_t in_len,
    const char *const *out_names, size_t out_len, void **out_vals
);
typedef void *(*fn_CreateSessionOptions)(void **out_opts);
typedef void *(*fn_SetGraphOptLevel)(void *opts, int level);
typedef void *(*fn_SetIntraOpNumThreads)(void *opts, int threads);
typedef void *(*fn_SessionGetCount)(const void *sess, size_t *out);
typedef void *(*fn_SessionGetTypeInfo)(const void *sess, size_t idx, void **out_info);
typedef void *(*fn_SessionGetName)(const void *sess, size_t idx, void *alloc, char **out_name);
typedef void *(*fn_CreateTensorWithData)(
    const void *mem_info, void *data, size_t data_len,
    const int64_t *shape, size_t shape_len, int elem_type, void **out_val
);
typedef void *(*fn_GetTensorMutableData)(void *val, void **out_data);
typedef void *(*fn_CastTypeInfoToTensorInfo)(const void *type_info, const void **out_tensor_info);
typedef void *(*fn_GetTensorElementType)(const void *info, int *out_type);
typedef void *(*fn_GetDimensionsCount)(const void *info, size_t *out_count);
typedef void *(*fn_GetDimensions)(const void *info, int64_t *dims, size_t dims_len);
typedef void *(*fn_GetTensorShapeElementCount)(const void *info, size_t *out_count);
typedef void *(*fn_GetTensorTypeAndShape)(const void *val, void **out_info);
typedef void *(*fn_CreateCpuMemoryInfo)(int alloc_type, int mem_type, void **out_mem);
typedef void *(*fn_AllocatorFree)(void *alloc, void *p);
typedef void *(*fn_GetAllocatorDefault)(void **out_alloc);
typedef void (*fn_ReleasePtr)(void *p);

typedef struct {
    void *so;
    const OrtApiBase *base;
    void *const *vtable;
    void *env;
    void *mem_info;
    void *allocator;
    int lib_ok;
    int env_ok;
} AaOrtState;

static AaOrtState g_ort;
static pthread_once_t g_ort_lib_once = PTHREAD_ONCE_INIT;
static pthread_once_t g_ort_env_once = PTHREAD_ONCE_INIT;

static void ort_release_status(void *st) {
    if (st && g_ort.vtable) {
        ((fn_ReleasePtr)g_ort.vtable[93])(st);
    }
}

static void aa_ort_load_lib_once(void) {
    const char *env_path = getenv("AGENT_ANDROID_ORT_LIB");
    static const char *const k_ort_names[] = {
        "libonnxruntime.so",
        "libonnxruntime.so.1.23",
        "libonnxruntime.so.1.22",
        "libonnxruntime.so.1.21",
        "libonnxruntime.so.1.20",
        "libonnxruntime.so.1.19",
        "libonnxruntime.so.1.18",
        "libonnxruntime.so.1.17",
        "libonnxruntime.so.1",
        NULL
    };

    void *h = NULL;
    if (env_path && env_path[0] != '\0') {
        h = dlopen(env_path, RTLD_LAZY | RTLD_GLOBAL);
    }
    for (int i = 0; !h && k_ort_names[i] != NULL; i++) {
        h = dlopen(k_ort_names[i], RTLD_LAZY | RTLD_GLOBAL);
    }
    if (!h) return;

    fn_OrtGetApiBase get_base = (fn_OrtGetApiBase)dlsym(h, "OrtGetApiBase");
    if (!get_base) return;

    const OrtApiBase *base = get_base();
    if (!base || !base->GetApi || !base->GetVersionString) return;

    void *const *vt = (void *const *)base->GetApi(AA_ORT_API_VERSION);
    if (!vt) return;

    g_ort.so = h;
    g_ort.base = base;
    g_ort.vtable = vt;
    g_ort.lib_ok = 1;
}

static int aa_ort_lib_ready(void) {
    pthread_once(&g_ort_lib_once, aa_ort_load_lib_once);
    return g_ort.lib_ok;
}

static void aa_ort_init_env_once(void) {
    if (!aa_ort_lib_ready()) return;
    void *const *vt = g_ort.vtable;

    void *env = NULL;
    void *st = ((fn_CreateEnv)vt[3])(3 /* ORT_LOGGING_LEVEL_ERROR */, "agent-android-blood", &env);
    if (st || !env) {
        ort_release_status(st);
        return;
    }

    void *mem_info = NULL;
    st = ((fn_CreateCpuMemoryInfo)vt[69])(AA_ORT_ARENA_ALLOCATOR, AA_ORT_MEM_TYPE_DEFAULT, &mem_info);
    if (st || !mem_info) {
        ort_release_status(st);
        ((fn_ReleasePtr)vt[92])(env);
        return;
    }

    void *alloc = NULL;
    st = ((fn_GetAllocatorDefault)vt[78])(&alloc);
    if (st || !alloc) {
        ort_release_status(st);
        ((fn_ReleasePtr)vt[94])(mem_info);
        ((fn_ReleasePtr)vt[92])(env);
        return;
    }

    g_ort.env = env;
    g_ort.mem_info = mem_info;
    g_ort.allocator = alloc;
    g_ort.env_ok = 1;
}

static int aa_ort_ready(void) {
    pthread_once(&g_ort_env_once, aa_ort_init_env_once);
    return g_ort.env_ok;
}

static void put_i64_le(uint8_t *p, int64_t v) {
    uint64_t u = (uint64_t)v;
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)((u >> (i * 8)) & 0xFFu);
}

static int64_t get_i64_le(const uint8_t *p) {
    uint64_t u = 0;
    for (int i = 0; i < 8; i++) u |= ((uint64_t)p[i]) << (i * 8);
    return (int64_t)u;
}

/* =========================================================================
 * Public C-FFI exports
 * ========================================================================= */

int32_t aa_ort_version(uint8_t *out, size_t out_len) {
    if (!out || out_len == 0) return -1;
    if (!aa_ort_lib_ready()) return 0;
    const char *v = g_ort.base->GetVersionString();
    if (!v) return 0;
    size_t n = strlen(v);
    if (n > out_len) n = out_len;
    memcpy(out, v, n);
    return (int32_t)n;
}

uint64_t aa_ort_session_new(const uint8_t *model_path, size_t path_len, uint32_t intra_threads) {
    if (!model_path || path_len == 0 || !aa_ort_ready()) return 0;
    char *path_c = (char *)malloc(path_len + 1);
    if (!path_c) return 0;
    memcpy(path_c, model_path, path_len);
    path_c[path_len] = '\0';

    void *opts = NULL;
    void *st = ((fn_CreateSessionOptions)g_ort.vtable[10])(&opts);
    if (st || !opts) {
        ort_release_status(st);
        free(path_c);
        return 0;
    }

    int threads = (intra_threads >= 1 && intra_threads <= 16) ? (int)intra_threads : 4;
    st = ((fn_SetIntraOpNumThreads)g_ort.vtable[24])(opts, threads);
    if (st) { ort_release_status(st); }
    st = ((fn_SetGraphOptLevel)g_ort.vtable[23])(opts, AA_ORT_ENABLE_ALL);
    if (st) { ort_release_status(st); }

    void *sess = NULL;
    st = ((fn_CreateSession)g_ort.vtable[7])(g_ort.env, path_c, opts, &sess);
    ((fn_ReleasePtr)g_ort.vtable[100])(opts);
    free(path_c);

    if (st || !sess) {
        ort_release_status(st);
        return 0;
    }
    return (uint64_t)(uintptr_t)sess;
}

void aa_ort_session_free(uint64_t handle) {
    void *sess = (void *)(uintptr_t)handle;
    if (!sess || !aa_ort_ready()) return;
    ((fn_ReleasePtr)g_ort.vtable[95])(sess);
}

static size_t append_io_list_json(
    void *sess, int is_input, char *buf, size_t pos, size_t cap
) {
    size_t count = 0;
    void *st = ((fn_SessionGetCount)g_ort.vtable[is_input ? 30 : 31])(sess, &count);
    if (st) { ort_release_status(st); return pos; }

    for (size_t i = 0; i < count; i++) {
        char *name = NULL;
        st = ((fn_SessionGetName)g_ort.vtable[is_input ? 36 : 37])(sess, i, g_ort.allocator, &name);
        if (st || !name) { ort_release_status(st); continue; }

        int elem_type = 0;
        int64_t dims[16];
        size_t ndims = 0;
        void *tinfo = NULL;
        st = ((fn_SessionGetTypeInfo)g_ort.vtable[is_input ? 33 : 34])(sess, i, &tinfo);
        if (!st && tinfo) {
            const void *tensor_info = NULL;
            void *st2 = ((fn_CastTypeInfoToTensorInfo)g_ort.vtable[55])(tinfo, &tensor_info);
            if (!st2 && tensor_info) {
                void *st3 = ((fn_GetTensorElementType)g_ort.vtable[60])(tensor_info, &elem_type);
                ort_release_status(st3);
                st3 = ((fn_GetDimensionsCount)g_ort.vtable[61])(tensor_info, &ndims);
                ort_release_status(st3);
                if (ndims > 16) ndims = 16;
                if (ndims > 0) {
                    st3 = ((fn_GetDimensions)g_ort.vtable[62])(tensor_info, dims, ndims);
                    ort_release_status(st3);
                }
            } else {
                ort_release_status(st2);
            }
            ((fn_ReleasePtr)g_ort.vtable[98])(tinfo);
        } else {
            ort_release_status(st);
        }

        if (i > 0 && pos + 2 < cap) buf[pos++] = ',';
        int w = snprintf(buf + pos, (pos < cap) ? (cap - pos) : 0,
                         "{\"name\":\"%s\",\"elem_type\":%d,\"shape\":[", name, elem_type);
        if (w > 0 && pos + (size_t)w < cap) pos += (size_t)w;

        for (size_t d = 0; d < ndims; d++) {
            int dw = snprintf(buf + pos, (pos < cap) ? (cap - pos) : 0,
                              "%s%lld", d ? "," : "", (long long)dims[d]);
            if (dw > 0 && pos + (size_t)dw < cap) pos += (size_t)dw;
        }
        int tw = snprintf(buf + pos, (pos < cap) ? (cap - pos) : 0, "]}");
        if (tw > 0 && pos + (size_t)tw < cap) pos += (size_t)tw;

        ((fn_AllocatorFree)g_ort.vtable[76])(g_ort.allocator, name);
    }
    return pos;
}

int32_t aa_ort_session_info_json(uint64_t handle, uint8_t *out, size_t out_len) {
    void *sess = (void *)(uintptr_t)handle;
    if (!sess || !out || out_len < 32 || !aa_ort_ready()) return -1;
    char *buf = (char *)out;
    size_t pos = 0;
    const char *ver = g_ort.base->GetVersionString();
    int w = snprintf(buf, out_len, "{\"ort_version\":\"%s\",\"inputs\":[", ver ? ver : "");
    if (w < 0 || (size_t)w >= out_len) return -2;
    pos = (size_t)w;
    pos = append_io_list_json(sess, 1, buf, pos, out_len);
    w = snprintf(buf + pos, (pos < out_len) ? (out_len - pos) : 0, "],\"outputs\":[");
    if (w < 0 || pos + (size_t)w >= out_len) return -2;
    pos += (size_t)w;
    pos = append_io_list_json(sess, 0, buf, pos, out_len);
    w = snprintf(buf + pos, (pos < out_len) ? (out_len - pos) : 0, "]}");
    if (w < 0 || pos + (size_t)w >= out_len) return -2;
    pos += (size_t)w;
    return (int32_t)pos;
}

/*
 * Run single-input single-output FP32 inference.
 * - in_shape_le: rank * 8 bytes (i64 LE dimensions)
 * - in_data_bytes: raw IEEE-754 little-endian f32 bytes (num_elems * 4)
 * - out_shape_le: receives output rank (first 8B = rank) followed by dims (up to 7 dims = 64B total)
 * - out_data_bytes: receives raw IEEE-754 little-endian f32 output bytes
 * Returns output byte count (>0) on success, or negative error code.
 */
int32_t aa_ort_run_f32(
    uint64_t handle,
    const uint8_t *in_name, size_t in_name_len,
    const uint8_t *in_shape_le, size_t in_shape_len,
    const uint8_t *in_data_bytes, size_t in_data_len,
    const uint8_t *out_name, size_t out_name_len,
    uint8_t *out_shape_le, size_t out_shape_cap,
    uint8_t *out_data_bytes, size_t out_data_cap
) {
    void *sess = (void *)(uintptr_t)handle;
    if (!sess || !in_name || !in_shape_le || !in_data_bytes || !out_name || !out_data_bytes || !aa_ort_ready()) {
        return -1;
    }
    if (in_shape_len == 0 || (in_shape_len % 8) != 0 || (in_data_len % 4) != 0) return -2;
    size_t rank = in_shape_len / 8;
    if (rank > 8) return -3;

    int64_t shape[8];
    for (size_t i = 0; i < rank; i++) {
        shape[i] = get_i64_le(in_shape_le + i * 8);
    }

    char *in_name_c = (char *)malloc(in_name_len + 1);
    char *out_name_c = (char *)malloc(out_name_len + 1);
    if (!in_name_c || !out_name_c) {
        free(in_name_c); free(out_name_c);
        return -4;
    }
    memcpy(in_name_c, in_name, in_name_len); in_name_c[in_name_len] = '\0';
    memcpy(out_name_c, out_name, out_name_len); out_name_c[out_name_len] = '\0';

    /* Create aligned copy of input float buffer */
    float *in_copy = (float *)malloc(in_data_len > 0 ? in_data_len : 4);
    if (!in_copy) {
        free(in_name_c); free(out_name_c);
        return -5;
    }
    memcpy(in_copy, in_data_bytes, in_data_len);

    void *in_val = NULL;
    void *st = ((fn_CreateTensorWithData)g_ort.vtable[49])(
        g_ort.mem_info, in_copy, in_data_len, shape, rank, AA_ORT_TENSOR_FLOAT, &in_val
    );
    if (st || !in_val) {
        ort_release_status(st);
        free(in_copy); free(in_name_c); free(out_name_c);
        return -6;
    }

    const char *in_names[1] = { in_name_c };
    const void *in_vals[1] = { in_val };
    const char *out_names[1] = { out_name_c };
    void *out_vals[1] = { NULL };

    st = ((fn_Run)g_ort.vtable[9])(sess, NULL, in_names, in_vals, 1, out_names, 1, out_vals);
    ((fn_ReleasePtr)g_ort.vtable[96])(in_val);
    free(in_copy);
    free(in_name_c);
    free(out_name_c);

    if (st || !out_vals[0]) {
        ort_release_status(st);
        return -7;
    }

    void *out_info = NULL;
    st = ((fn_GetTensorTypeAndShape)g_ort.vtable[65])(out_vals[0], &out_info);
    if (st || !out_info) {
        ort_release_status(st);
        ((fn_ReleasePtr)g_ort.vtable[96])(out_vals[0]);
        return -8;
    }

    size_t elem_count = 0;
    st = ((fn_GetTensorShapeElementCount)g_ort.vtable[64])(out_info, &elem_count);
    if (st) {
        ort_release_status(st);
        ((fn_ReleasePtr)g_ort.vtable[99])(out_info);
        ((fn_ReleasePtr)g_ort.vtable[96])(out_vals[0]);
        return -9;
    }

    if (out_shape_le && out_shape_cap >= 16) {
        size_t out_rank = 0;
        void *st2 = ((fn_GetDimensionsCount)g_ort.vtable[61])(out_info, &out_rank);
        ort_release_status(st2);
        size_t max_dims = (out_shape_cap / 8) - 1;
        if (out_rank > max_dims) out_rank = max_dims;
        put_i64_le(out_shape_le, (int64_t)out_rank);
        if (out_rank > 0) {
            int64_t odims[16];
            if (out_rank > 16) out_rank = 16;
            st2 = ((fn_GetDimensions)g_ort.vtable[62])(out_info, odims, out_rank);
            ort_release_status(st2);
            for (size_t i = 0; i < out_rank; i++) {
                put_i64_le(out_shape_le + (i + 1) * 8, odims[i]);
            }
        }
    }

    ((fn_ReleasePtr)g_ort.vtable[99])(out_info);

    size_t out_bytes = elem_count * 4;
    if (out_bytes > out_data_cap) {
        ((fn_ReleasePtr)g_ort.vtable[96])(out_vals[0]);
        return -10;
    }

    void *raw_out = NULL;
    st = ((fn_GetTensorMutableData)g_ort.vtable[51])(out_vals[0], &raw_out);
    if (st || !raw_out) {
        ort_release_status(st);
        ((fn_ReleasePtr)g_ort.vtable[96])(out_vals[0]);
        return -11;
    }

    memcpy(out_data_bytes, raw_out, out_bytes);
    ((fn_ReleasePtr)g_ort.vtable[96])(out_vals[0]);
    return (int32_t)out_bytes;
}
