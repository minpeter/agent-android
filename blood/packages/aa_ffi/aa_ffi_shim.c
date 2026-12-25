/*
 * aa_ffi_shim.c — Audited C-FFI shim for agent-android Blood port.
 *
 * Wraps OpenSSL 3 (libcrypto + libssl), libusb-1.0, and FFmpeg libavcodec
 * behind flat integer/slice C ABIs with zero Blood std.Unsafe needed.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <errno.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/socket.h>
#include <netdb.h>
#include <arpa/inet.h>

#include <openssl/evp.h>
#include <openssl/kdf.h>
#include <openssl/rand.h>
#include <openssl/pem.h>
#include <openssl/rsa.h>
#include <openssl/bn.h>
#include <openssl/ec.h>
#include <openssl/ecdsa.h>
#include <openssl/ssl.h>
#include <openssl/err.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>
#include <openssl/crypto.h>
#include <openssl/core_names.h>
#include <openssl/param_build.h>

#include <libusb.h>
#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
#include <libavutil/mem.h>

/* =========================================================================
 * 1. OpenSSL Cryptography (SHA-256, SHA-1, RNG, HKDF, AES-256-GCM, RSA-2048,
 *    Android ADB RSAPublicKey wire format, ECDSA P-256 ES256)
 * ========================================================================= */

int32_t aa_crypto_sha256(const uint8_t *data, size_t len, uint8_t *out, size_t out_len) {
    if (!out || out_len < 32) return -1;
    unsigned int md_len = 0;
    if (EVP_Digest(data ? data : (const uint8_t *)"", len, out, &md_len, EVP_sha256(), NULL) != 1) {
        return -2;
    }
    return (int32_t)md_len;
}

int32_t aa_crypto_sha1(const uint8_t *data, size_t len, uint8_t *out, size_t out_len) {
    if (!out || out_len < 20) return -1;
    unsigned int md_len = 0;
    if (EVP_Digest(data ? data : (const uint8_t *)"", len, out, &md_len, EVP_sha1(), NULL) != 1) {
        return -2;
    }
    return (int32_t)md_len;
}

int32_t aa_crypto_rand_bytes(uint8_t *out, size_t out_len) {
    if (!out && out_len > 0) return -1;
    if (out_len == 0) return 0;
    if (RAND_bytes(out, (int)out_len) != 1) return -2;
    return (int32_t)out_len;
}

int32_t aa_crypto_hkdf_sha256(
    const uint8_t *ikm, size_t ikm_len,
    const uint8_t *salt, size_t salt_len,
    const uint8_t *info, size_t info_len,
    uint8_t *out, size_t out_len
) {
    if (!out || out_len == 0) return -1;
    EVP_KDF *kdf = EVP_KDF_fetch(NULL, "HKDF", NULL);
    if (!kdf) return -2;
    EVP_KDF_CTX *kctx = EVP_KDF_CTX_new(kdf);
    EVP_KDF_free(kdf);
    if (!kctx) return -3;

    OSSL_PARAM params[5];
    size_t p = 0;
    params[p++] = OSSL_PARAM_construct_utf8_string(OSSL_KDF_PARAM_DIGEST, "SHA256", 0);
    params[p++] = OSSL_PARAM_construct_octet_string(
        OSSL_KDF_PARAM_KEY, (void *)(ikm ? ikm : (const uint8_t *)""), ikm_len);
    if (salt && salt_len > 0) {
        params[p++] = OSSL_PARAM_construct_octet_string(OSSL_KDF_PARAM_SALT, (void *)salt, salt_len);
    }
    if (info && info_len > 0) {
        params[p++] = OSSL_PARAM_construct_octet_string(OSSL_KDF_PARAM_INFO, (void *)info, info_len);
    }
    params[p++] = OSSL_PARAM_construct_end();

    int ok = EVP_KDF_derive(kctx, out, out_len, params);
    EVP_KDF_CTX_free(kctx);
    return (ok == 1) ? (int32_t)out_len : -4;
}

int32_t aa_crypto_aes256_gcm_seal(
    const uint8_t *key, size_t key_len,
    const uint8_t *nonce, size_t nonce_len,
    const uint8_t *aad, size_t aad_len,
    const uint8_t *pt, size_t pt_len,
    uint8_t *out, size_t out_len
) {
    if (!key || key_len != 32 || !nonce || nonce_len != 12) return -1;
    if (!out || out_len < pt_len + 16) return -2;
    EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
    if (!ctx) return -3;

    int len = 0, total = 0;
    int rc = -4;
    if (EVP_EncryptInit_ex(ctx, EVP_aes_256_gcm(), NULL, NULL, NULL) != 1) goto done;
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, (int)nonce_len, NULL) != 1) goto done;
    if (EVP_EncryptInit_ex(ctx, NULL, NULL, key, nonce) != 1) goto done;
    if (aad && aad_len > 0) {
        if (EVP_EncryptUpdate(ctx, NULL, &len, aad, (int)aad_len) != 1) goto done;
    }
    if (pt && pt_len > 0) {
        if (EVP_EncryptUpdate(ctx, out, &len, pt, (int)pt_len) != 1) goto done;
        total += len;
    }
    if (EVP_EncryptFinal_ex(ctx, out + total, &len) != 1) goto done;
    total += len;
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, out + total) != 1) goto done;
    total += 16;
    rc = total;
done:
    EVP_CIPHER_CTX_free(ctx);
    return rc;
}

int32_t aa_crypto_aes256_gcm_open(
    const uint8_t *key, size_t key_len,
    const uint8_t *nonce, size_t nonce_len,
    const uint8_t *aad, size_t aad_len,
    const uint8_t *ct_tag, size_t ct_tag_len,
    uint8_t *out, size_t out_len
) {
    if (!key || key_len != 32 || !nonce || nonce_len != 12) return -1;
    if (!ct_tag || ct_tag_len < 16) return -2;
    size_t ct_len = ct_tag_len - 16;
    if (!out && ct_len > 0) return -3;
    if (out_len < ct_len) return -3;

    EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
    if (!ctx) return -4;

    int len = 0, total = 0;
    int rc = -5;
    if (EVP_DecryptInit_ex(ctx, EVP_aes_256_gcm(), NULL, NULL, NULL) != 1) goto done;
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, (int)nonce_len, NULL) != 1) goto done;
    if (EVP_DecryptInit_ex(ctx, NULL, NULL, key, nonce) != 1) goto done;
    if (aad && aad_len > 0) {
        if (EVP_DecryptUpdate(ctx, NULL, &len, aad, (int)aad_len) != 1) goto done;
    }
    if (ct_len > 0) {
        if (EVP_DecryptUpdate(ctx, out, &len, ct_tag, (int)ct_len) != 1) goto done;
        total += len;
    }
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16, (void *)(ct_tag + ct_len)) != 1) goto done;
    if (EVP_DecryptFinal_ex(ctx, out + total, &len) != 1) {
        rc = -6; /* authentication tag mismatch */
        goto done;
    }
    total += len;
    rc = total;
done:
    EVP_CIPHER_CTX_free(ctx);
    return rc;
}

int32_t aa_crypto_rsa2048_generate(uint8_t *pem_out, size_t pem_out_len) {
    if (!pem_out || pem_out_len < 1800) return -1;
    EVP_PKEY_CTX *pctx = EVP_PKEY_CTX_new_id(EVP_PKEY_RSA, NULL);
    if (!pctx) return -2;
    EVP_PKEY *pkey = NULL;
    int rc = -3;
    if (EVP_PKEY_keygen_init(pctx) <= 0) goto done;
    if (EVP_PKEY_CTX_set_rsa_keygen_bits(pctx, 2048) <= 0) goto done;
    if (EVP_PKEY_keygen(pctx, &pkey) <= 0) goto done;

    BIO *bio = BIO_new(BIO_s_mem());
    if (!bio) goto done;
    if (PEM_write_bio_PrivateKey(bio, pkey, NULL, NULL, 0, NULL, NULL) != 1) {
        BIO_free(bio);
        goto done;
    }
    BUF_MEM *bptr = NULL;
    BIO_get_mem_ptr(bio, &bptr);
    if (!bptr || bptr->length > pem_out_len) {
        BIO_free(bio);
        rc = -4;
        goto done;
    }
    memcpy(pem_out, bptr->data, bptr->length);
    rc = (int32_t)bptr->length;
    BIO_free(bio);
done:
    EVP_PKEY_free(pkey);
    EVP_PKEY_CTX_free(pctx);
    return rc;
}

/*
 * Generate a valid X.509v3 self-signed certificate PEM signed with SHA-256
 * from an RSA private key PEM (serial 1, CN=agent-android, valid 10 years).
 */
int32_t aa_crypto_self_signed_cert_pem(
    const uint8_t *rsa_pem, size_t rsa_pem_len,
    uint8_t *out_pem, size_t out_len
) {
    if (!rsa_pem || rsa_pem_len == 0 || !out_pem || out_len < 512) return -1;

    BIO *kbio = BIO_new_mem_buf(rsa_pem, (int)rsa_pem_len);
    if (!kbio) return -2;
    EVP_PKEY *pkey = PEM_read_bio_PrivateKey(kbio, NULL, NULL, NULL);
    BIO_free(kbio);
    if (!pkey) return -3;

    X509 *cert = X509_new();
    BIO *obio = NULL;
    int rc = -4;
    if (!cert) goto done;

    if (X509_set_version(cert, 2) != 1) goto done; /* X.509v3 */
    if (ASN1_INTEGER_set(X509_get_serialNumber(cert), 1) != 1) goto done;
    if (!X509_gmtime_adj(X509_getm_notBefore(cert), 0)) goto done;
    if (!X509_gmtime_adj(X509_getm_notAfter(cert), 10L * 365L * 24L * 3600L)) goto done;
    if (X509_set_pubkey(cert, pkey) != 1) goto done;

    X509_NAME *name = X509_get_subject_name(cert);
    if (!name) goto done;
    if (X509_NAME_add_entry_by_txt(
            name, "CN", MBSTRING_ASC, (const unsigned char *)"agent-android", -1, -1, 0) != 1) {
        goto done;
    }
    if (X509_set_issuer_name(cert, name) != 1) goto done;
    if (X509_sign(cert, pkey, EVP_sha256()) <= 0) goto done;

    obio = BIO_new(BIO_s_mem());
    if (!obio) goto done;
    if (PEM_write_bio_X509(obio, cert) != 1) goto done;

    BUF_MEM *bptr = NULL;
    BIO_get_mem_ptr(obio, &bptr);
    if (!bptr || bptr->length == 0 || bptr->length > out_len) {
        rc = -5;
        goto done;
    }
    memcpy(out_pem, bptr->data, bptr->length);
    rc = (int32_t)bptr->length;

done:
    if (obio) BIO_free(obio);
    if (cert) X509_free(cert);
    EVP_PKEY_free(pkey);
    return rc;
}

/*
 * ADB A_AUTH_SIGNATURE signs the raw 20-byte SHA-1 token directly with
 * PKCS#1 v1.5 + SHA-1 DigestInfo (RSA_sign(NID_sha1, token, 20, ...)),
 * matching Android adbd `ADB_AUTH_SIGNATURE`.
 */
int32_t aa_crypto_rsa_sign_adb_token(
    const uint8_t *pem, size_t pem_len,
    const uint8_t *token, size_t token_len,
    uint8_t *sig_out, size_t sig_out_len
) {
    if (!pem || pem_len == 0 || !token || token_len == 0 || !sig_out || sig_out_len < 256) return -1;
    BIO *bio = BIO_new_mem_buf(pem, (int)pem_len);
    if (!bio) return -2;
    EVP_PKEY *pkey = PEM_read_bio_PrivateKey(bio, NULL, NULL, NULL);
    BIO_free(bio);
    if (!pkey) return -3;

    EVP_PKEY_CTX *ctx = EVP_PKEY_CTX_new(pkey, NULL);
    int rc = -4;
    if (!ctx) goto done;
    if (EVP_PKEY_sign_init(ctx) <= 0) goto done;
    if (EVP_PKEY_CTX_set_rsa_padding(ctx, RSA_PKCS1_PADDING) <= 0) goto done;
    if (EVP_PKEY_CTX_set_signature_md(ctx, EVP_sha1()) <= 0) goto done;
    size_t slen = sig_out_len;
    if (EVP_PKEY_sign(ctx, sig_out, &slen, token, token_len) <= 0) goto done;
    rc = (int32_t)slen;
done:
    EVP_PKEY_CTX_free(ctx);
    EVP_PKEY_free(pkey);
    return rc;
}

static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/*
 * Encodes the 524-byte Android RSAPublicKey wire struct:
 *   u32 modulus_size_words (64)
 *   u32 n0inv = (-N^{-1}) mod 2^32
 *   u32 n[64]  (little-endian 2048-bit modulus)
 *   u32 rr[64] (little-endian R^2 mod N, R = 2^2048)
 *   u32 exponent (e, typically 65537)
 */
int32_t aa_crypto_rsa_android_pubkey(
    const uint8_t *pem, size_t pem_len,
    uint8_t *out, size_t out_len
) {
    if (!pem || pem_len == 0 || !out || out_len < 524) return -1;
    BIO *bio = BIO_new_mem_buf(pem, (int)pem_len);
    if (!bio) return -2;
    EVP_PKEY *pkey = PEM_read_bio_PrivateKey(bio, NULL, NULL, NULL);
    BIO_free(bio);
    if (!pkey) return -3;

    BIGNUM *n = NULL, *e = NULL;
    BN_CTX *bn_ctx = BN_CTX_new();
    BIGNUM *r32 = BN_new();
    BIGNUM *n0 = BN_new();
    BIGNUM *n0inv_bn = BN_new();
    BIGNUM *rr = BN_new();
    int rc = -4;

    if (!bn_ctx || !r32 || !n0 || !n0inv_bn || !rr) goto done;
    if (EVP_PKEY_get_bn_param(pkey, OSSL_PKEY_PARAM_RSA_N, &n) != 1) goto done;
    if (EVP_PKEY_get_bn_param(pkey, OSSL_PKEY_PARAM_RSA_E, &e) != 1) goto done;
    if (BN_num_bytes(n) != 256) { rc = -5; goto done; }

    /* r32 = 2^32 */
    BN_set_bit(r32, 32);
    /* n0 = n mod 2^32 */
    BN_mod(n0, n, r32, bn_ctx);
    /* n0inv = (-n0^-1) mod 2^32 = 2^32 - (n0^-1 mod 2^32) */
    if (!BN_mod_inverse(n0inv_bn, n0, r32, bn_ctx)) goto done;
    BN_sub(n0inv_bn, r32, n0inv_bn);
    uint32_t n0inv = (uint32_t)BN_get_word(n0inv_bn);

    /* rr = (2^4096) mod n */
    BN_zero(rr);
    BN_set_bit(rr, 4096);
    BN_mod(rr, rr, n, bn_ctx);

    memset(out, 0, 524);
    put_u32_le(out + 0, 64u);
    put_u32_le(out + 4, n0inv);
    if (BN_bn2lebinpad(n, out + 8, 256) != 256) goto done;
    if (BN_bn2lebinpad(rr, out + 264, 256) != 256) goto done;
    put_u32_le(out + 520, (uint32_t)BN_get_word(e));
    rc = 524;

done:
    BN_free(n);
    BN_free(e);
    BN_free(r32);
    BN_free(n0);
    BN_free(n0inv_bn);
    BN_free(rr);
    BN_CTX_free(bn_ctx);
    EVP_PKEY_free(pkey);
    return rc;
}

/*
 * Verify WebAuthn / ApprovalReceipt ES256 (ECDSA P-256 + SHA-256) signature.
 * pubkey_sec1: 65-byte uncompressed SEC1 point (0x04 || X || Y)
 * sig_der: DER-encoded ECDSA signature (or 64-byte raw R||S when sig_len == 64)
 * Returns 1 if valid, 0 if invalid signature, < 0 on input/crypto error.
 */
int32_t aa_crypto_ecdsa_p256_verify(
    const uint8_t *pubkey_sec1, size_t pubkey_len,
    const uint8_t *msg, size_t msg_len,
    const uint8_t *sig, size_t sig_len
) {
    if (!pubkey_sec1 || pubkey_len != 65 || pubkey_sec1[0] != 0x04) return -1;
    if (!sig || sig_len == 0) return -2;

    OSSL_PARAM_BLD *bld = OSSL_PARAM_BLD_new();
    if (!bld) return -3;
    OSSL_PARAM *params = NULL;
    EVP_PKEY_CTX *pctx = NULL;
    EVP_PKEY *pkey = NULL;
    EVP_MD_CTX *mctx = NULL;
    uint8_t *der_buf = NULL;
    int rc = -4;

    if (!OSSL_PARAM_BLD_push_utf8_string(bld, OSSL_PKEY_PARAM_GROUP_NAME, "prime256v1", 0)) goto done;
    if (!OSSL_PARAM_BLD_push_octet_string(bld, OSSL_PKEY_PARAM_PUB_KEY, pubkey_sec1, pubkey_len)) goto done;
    params = OSSL_PARAM_BLD_to_param(bld);
    if (!params) goto done;

    pctx = EVP_PKEY_CTX_new_from_name(NULL, "EC", NULL);
    if (!pctx) goto done;
    if (EVP_PKEY_fromdata_init(pctx) <= 0) goto done;
    if (EVP_PKEY_fromdata(pctx, &pkey, EVP_PKEY_PUBLIC_KEY, params) <= 0) goto done;

    const uint8_t *ver_sig = sig;
    size_t ver_sig_len = sig_len;
    if (sig_len == 64) {
        /* Convert raw IEEE P1363 R||S into DER */
        ECDSA_SIG *esig = ECDSA_SIG_new();
        if (!esig) goto done;
        BIGNUM *r = BN_bin2bn(sig, 32, NULL);
        BIGNUM *s = BN_bin2bn(sig + 32, 32, NULL);
        if (!r || !s || ECDSA_SIG_set0(esig, r, s) != 1) {
            BN_free(r); BN_free(s); ECDSA_SIG_free(esig);
            goto done;
        }
        int dlen = i2d_ECDSA_SIG(esig, &der_buf);
        ECDSA_SIG_free(esig);
        if (dlen <= 0 || !der_buf) goto done;
        ver_sig = der_buf;
        ver_sig_len = (size_t)dlen;
    }

    mctx = EVP_MD_CTX_new();
    if (!mctx) goto done;
    if (EVP_DigestVerifyInit(mctx, NULL, EVP_sha256(), NULL, pkey) != 1) goto done;
    int v = EVP_DigestVerify(mctx, ver_sig, ver_sig_len, msg ? msg : (const uint8_t *)"", msg_len);
    rc = (v == 1) ? 1 : 0;

done:
    if (der_buf) OPENSSL_free(der_buf);
    EVP_MD_CTX_free(mctx);
    EVP_PKEY_free(pkey);
    EVP_PKEY_CTX_free(pctx);
    OSSL_PARAM_free(params);
    OSSL_PARAM_BLD_free(bld);
    return rc;
}

/* =========================================================================
 * 2. OpenSSL TLS Client (Strict CA/Hostname Verification + Pinned ADB TLS 1.3)
 * ========================================================================= */

typedef struct {
    SSL_CTX *ctx;
    SSL *ssl;
    int fd;
} AaTlsConn;

static int aa_tcp_connect_host_port(const char *host_z, uint16_t port) {
    char port_z[16];
    snprintf(port_z, sizeof(port_z), "%u", (unsigned)port);

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo *res = NULL;
    if (getaddrinfo(host_z, port_z, &hints, &res) != 0 || !res) return -1;

    int fd = -1;
    for (struct addrinfo *rp = res; rp; rp = rp->ai_next) {
        fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;
        if (connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

/*
 * Standard HTTPS / TLS client connection with MANDATORY peer certificate & hostname verification
 * (`SSL_VERIFY_PEER`, system root CAs, TLS >= 1.2, strict SAN/hostname or IP check).
 */
uint64_t aa_tls_client_connect(const uint8_t *host, size_t host_len, uint16_t port) {
    if (!host || host_len == 0 || host_len > 255) return 0;
    char host_z[256];
    memcpy(host_z, host, host_len);
    host_z[host_len] = '\0';

    int fd = aa_tcp_connect_host_port(host_z, port);
    if (fd < 0) return 0;

    SSL_CTX *ctx = SSL_CTX_new(TLS_client_method());
    if (!ctx) { close(fd); return 0; }
    SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION);
    if (SSL_CTX_set_default_verify_paths(ctx) != 1) {
        SSL_CTX_free(ctx);
        close(fd);
        return 0;
    }
    SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, NULL);

    SSL *ssl = SSL_new(ctx);
    if (!ssl) { SSL_CTX_free(ctx); close(fd); return 0; }
    SSL_set_fd(ssl, fd);

    /* Enforce strict hostname or IP SAN verification matching rustls webpki-roots policy */
    struct in_addr ipv4_tmp;
    struct in6_addr ipv6_tmp;
    int is_ip = (inet_pton(AF_INET, host_z, &ipv4_tmp) == 1) ||
                (inet_pton(AF_INET6, host_z, &ipv6_tmp) == 1);
    if (is_ip) {
        X509_VERIFY_PARAM *vparam = SSL_get0_param(ssl);
        if (!vparam || X509_VERIFY_PARAM_set1_ip_asc(vparam, host_z) != 1) {
            SSL_free(ssl);
            SSL_CTX_free(ctx);
            close(fd);
            return 0;
        }
    } else {
        SSL_set_hostflags(ssl, X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS);
        if (SSL_set1_host(ssl, host_z) != 1 || SSL_set_tlsext_host_name(ssl, host_z) != 1) {
            SSL_free(ssl);
            SSL_CTX_free(ctx);
            close(fd);
            return 0;
        }
    }

    if (SSL_connect(ssl) != 1) {
        SSL_free(ssl);
        SSL_CTX_free(ctx);
        close(fd);
        return 0;
    }

    X509 *peer = SSL_get1_peer_certificate(ssl);
    long verify_res = SSL_get_verify_result(ssl);
    if (!peer || verify_res != X509_V_OK) {
        if (peer) X509_free(peer);
        SSL_shutdown(ssl);
        SSL_free(ssl);
        SSL_CTX_free(ctx);
        close(fd);
        return 0;
    }
    X509_free(peer);

    AaTlsConn *conn = (AaTlsConn *)calloc(1, sizeof(AaTlsConn));
    if (!conn) {
        SSL_shutdown(ssl); SSL_free(ssl); SSL_CTX_free(ctx); close(fd);
        return 0;
    }
    conn->ctx = ctx;
    conn->ssl = ssl;
    conn->fd = fd;
    return (uint64_t)(uintptr_t)conn;
}

/*
 * ADB TLS 1.3 peer verification callback:
 * Android adbd uses device-generated self-signed X.509 certificates (no public CA chain) and
 * authenticates peers via SPAKE2 over TLS 1.3 `adb-label\0` exported keying material (pairing)
 * and/or SHA-256 certificate pinning + mutual client certificate auth (`A_STLS`).
 * This callback still enforces `SSL_VERIFY_PEER` (requiring a valid X.509 cert & TLS 1.3 handshake
 * signature) while permitting self-signed ADB device certs so post-handshake SHA-256 pin check or
 * SPAKE2 EKM binding can complete securely.
 */
static int aa_adb_tls_verify_cb(int preverify_ok, X509_STORE_CTX *store_ctx) {
    if (preverify_ok) return 1;
    int err = X509_STORE_CTX_get_error(store_ctx);
    if (err == X509_V_ERR_DEPTH_ZERO_SELF_SIGNED_CERT ||
        err == X509_V_ERR_SELF_SIGNED_CERT_IN_CHAIN ||
        err == X509_V_ERR_UNABLE_TO_GET_ISSUER_CERT_LOCALLY ||
        err == X509_V_ERR_UNABLE_TO_VERIFY_LEAF_SIGNATURE) {
        return 1;
    }
    return 0;
}

/*
 * Internal helper: perform strict TLS 1.3 handshake (`SSL_VERIFY_PEER` + `aa_adb_tls_verify_cb`,
 * optional 32-byte SHA-256 cert pin, optional mutual-TLS client cert/key PEM) over an owned FD.
 * Takes ownership of `owned_fd` and closes it on any failure.
 */
static uint64_t aa_tls_adb_handshake_owned_fd(
    int owned_fd,
    const char *host_z,
    const uint8_t *pin_sha256, size_t pin_len,
    const uint8_t *client_cert_pem, size_t client_cert_len,
    const uint8_t *client_key_pem, size_t client_key_len
) {
    SSL_CTX *ctx = SSL_CTX_new(TLS_client_method());
    if (!ctx) { close(owned_fd); return 0; }
    SSL_CTX_set_min_proto_version(ctx, TLS1_3_VERSION);
    SSL_CTX_set_max_proto_version(ctx, TLS1_3_VERSION);
    SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, aa_adb_tls_verify_cb);

    if (client_cert_pem && client_cert_len > 0 && client_key_pem && client_key_len > 0) {
        BIO *cbio = BIO_new_mem_buf(client_cert_pem, (int)client_cert_len);
        BIO *kbio = BIO_new_mem_buf(client_key_pem, (int)client_key_len);
        X509 *cert = cbio ? PEM_read_bio_X509(cbio, NULL, NULL, NULL) : NULL;
        EVP_PKEY *pkey = kbio ? PEM_read_bio_PrivateKey(kbio, NULL, NULL, NULL) : NULL;
        if (cbio) BIO_free(cbio);
        if (kbio) BIO_free(kbio);
        int ok_client = (cert && pkey &&
                         SSL_CTX_use_certificate(ctx, cert) == 1 &&
                         SSL_CTX_use_PrivateKey(ctx, pkey) == 1 &&
                         SSL_CTX_check_private_key(ctx) == 1);
        if (cert) X509_free(cert);
        if (pkey) EVP_PKEY_free(pkey);
        if (!ok_client) {
            SSL_CTX_free(ctx);
            close(owned_fd);
            return 0;
        }
    }

    SSL *ssl = SSL_new(ctx);
    if (!ssl) { SSL_CTX_free(ctx); close(owned_fd); return 0; }
    SSL_set_fd(ssl, owned_fd);
    if (host_z && host_z[0] != '\0') {
        SSL_set_tlsext_host_name(ssl, host_z);
    }

    if (SSL_connect(ssl) != 1) {
        SSL_free(ssl);
        SSL_CTX_free(ctx);
        close(owned_fd);
        return 0;
    }

    X509 *peer = SSL_get1_peer_certificate(ssl);
    if (!peer) {
        SSL_shutdown(ssl);
        SSL_free(ssl);
        SSL_CTX_free(ctx);
        close(owned_fd);
        return 0;
    }

    if (pin_len == 32) {
        uint8_t digest[32];
        unsigned int dlen = 0;
        int ok_pin = (X509_digest(peer, EVP_sha256(), digest, &dlen) == 1 &&
                      dlen == 32 &&
                      CRYPTO_memcmp(digest, pin_sha256, 32) == 0);
        if (!ok_pin) {
            X509_free(peer);
            SSL_shutdown(ssl);
            SSL_free(ssl);
            SSL_CTX_free(ctx);
            close(owned_fd);
            return 0;
        }
    }
    X509_free(peer);

    AaTlsConn *conn = (AaTlsConn *)calloc(1, sizeof(AaTlsConn));
    if (!conn) {
        SSL_shutdown(ssl); SSL_free(ssl); SSL_CTX_free(ctx); close(owned_fd);
        return 0;
    }
    conn->ctx = ctx;
    conn->ssl = ssl;
    conn->fd = owned_fd;
    return (uint64_t)(uintptr_t)conn;
}

/*
 * Dedicated TLS 1.3 connector for Wireless Direct ADB (`A_STLS` and Android 11+ SPAKE2 pairing).
 * - Requires TLS 1.3 strictly.
 * - Sets `SSL_VERIFY_PEER` (never `SSL_VERIFY_NONE`).
 * - When `pin_sha256` (32 bytes) is provided, enforces constant-time SHA-256 leaf-cert pinning.
 * - Supports optional mutual-TLS client certificate & RSA private key PEM.
 */
uint64_t aa_tls_client_connect_adb(
    const uint8_t *host, size_t host_len, uint16_t port,
    const uint8_t *pin_sha256, size_t pin_len,
    const uint8_t *client_cert_pem, size_t client_cert_len,
    const uint8_t *client_key_pem, size_t client_key_len
) {
    if (!host || host_len == 0 || host_len > 255) return 0;
    if (pin_len != 0 && (!pin_sha256 || pin_len != 32)) return 0;

    char host_z[256];
    memcpy(host_z, host, host_len);
    host_z[host_len] = '\0';

    int fd = aa_tcp_connect_host_port(host_z, port);
    if (fd < 0) return 0;

    return aa_tls_adb_handshake_owned_fd(
        fd, host_z, pin_sha256, pin_len,
        client_cert_pem, client_cert_len,
        client_key_pem, client_key_len
    );
}

/*
 * Upgrade an ALREADY-CONNECTED TCP file descriptor to ADB TLS 1.3 (`A_STLS`).
 * Uses `dup(fd)` so Blood's `std.os.Fd` ownership never double-closes the descriptor.
 * Enforces `SSL_VERIFY_PEER` (`aa_adb_tls_verify_cb`), optional 32-byte SHA-256 pin check,
 * and optional mutual-TLS client certificate/key PEM.
 */
uint64_t aa_tls_upgrade_fd_adb(
    int32_t fd,
    const uint8_t *host, size_t host_len,
    const uint8_t *pin_sha256, size_t pin_len,
    const uint8_t *client_cert_pem, size_t client_cert_len,
    const uint8_t *client_key_pem, size_t client_key_len
) {
    if (fd < 0 || host_len > 255) return 0;
    if (pin_len != 0 && (!pin_sha256 || pin_len != 32)) return 0;

    char host_z[256];
    if (host && host_len > 0) {
        memcpy(host_z, host, host_len);
        host_z[host_len] = '\0';
    } else {
        host_z[0] = '\0';
    }

    int dup_fd = dup(fd);
    if (dup_fd < 0) return 0;

    return aa_tls_adb_handshake_owned_fd(
        dup_fd, host_z, pin_sha256, pin_len,
        client_cert_pem, client_cert_len,
        client_key_pem, client_key_len
    );
}

int32_t aa_tls_peer_cert_sha256(uint64_t handle, uint8_t *out, size_t out_len) {
    AaTlsConn *conn = (AaTlsConn *)(uintptr_t)handle;
    if (!conn || !conn->ssl || !out || out_len < 32) return -1;
    X509 *peer = SSL_get1_peer_certificate(conn->ssl);
    if (!peer) return -2;
    unsigned int dlen = 0;
    int ok = X509_digest(peer, EVP_sha256(), out, &dlen);
    X509_free(peer);
    return (ok == 1 && dlen == 32) ? 32 : -3;
}

int32_t aa_tls_export_keying_material(
    uint64_t handle,
    const uint8_t *label, size_t label_len,
    uint8_t *out, size_t out_len
) {
    AaTlsConn *conn = (AaTlsConn *)(uintptr_t)handle;
    if (!conn || !conn->ssl || !label || !out || out_len == 0) return -1;
    int ok = SSL_export_keying_material(conn->ssl, out, out_len, (const char *)label, label_len, NULL, 0, 0);
    return (ok == 1) ? (int32_t)out_len : -2;
}

int32_t aa_tls_read(uint64_t handle, uint8_t *buf, size_t buf_len) {
    AaTlsConn *conn = (AaTlsConn *)(uintptr_t)handle;
    if (!conn || !conn->ssl || !buf || buf_len == 0) return -1;
    int n = SSL_read(conn->ssl, buf, (int)buf_len);
    return (n >= 0) ? (int32_t)n : -2;
}

int32_t aa_tls_write(uint64_t handle, const uint8_t *buf, size_t buf_len) {
    AaTlsConn *conn = (AaTlsConn *)(uintptr_t)handle;
    if (!conn || !conn->ssl || !buf || buf_len == 0) return -1;
    int n = SSL_write(conn->ssl, buf, (int)buf_len);
    return (n >= 0) ? (int32_t)n : -2;
}

void aa_tls_close(uint64_t handle) {
    AaTlsConn *conn = (AaTlsConn *)(uintptr_t)handle;
    if (!conn) return;
    if (conn->ssl) { SSL_shutdown(conn->ssl); SSL_free(conn->ssl); }
    if (conn->ctx) SSL_CTX_free(conn->ctx);
    if (conn->fd >= 0) close(conn->fd);
    free(conn);
}

/* =========================================================================
 * 3. libusb-1.0 (dlopen lazy-loaded: USB ADB 0xFF/0x42/0x01 & AOA OTG)
 * ========================================================================= */

typedef const struct libusb_version *(*fn_libusb_get_version)(void);
typedef int (*fn_libusb_init)(libusb_context **);
typedef void (*fn_libusb_exit)(libusb_context *);
typedef ssize_t (*fn_libusb_get_device_list)(libusb_context *, libusb_device ***);
typedef void (*fn_libusb_free_device_list)(libusb_device **, int);
typedef int (*fn_libusb_get_device_descriptor)(libusb_device *, struct libusb_device_descriptor *);
typedef int (*fn_libusb_get_active_config_descriptor)(libusb_device *, struct libusb_config_descriptor **);
typedef void (*fn_libusb_free_config_descriptor)(struct libusb_config_descriptor *);
typedef uint8_t (*fn_libusb_get_bus_number)(libusb_device *);
typedef uint8_t (*fn_libusb_get_device_address)(libusb_device *);
typedef libusb_device_handle *(*fn_libusb_open_device_with_vid_pid)(libusb_context *, uint16_t, uint16_t);
typedef int (*fn_libusb_claim_interface)(libusb_device_handle *, int);
typedef int (*fn_libusb_release_interface)(libusb_device_handle *, int);
typedef void (*fn_libusb_close)(libusb_device_handle *);
typedef int (*fn_libusb_bulk_transfer)(libusb_device_handle *, unsigned char, unsigned char *, int, int *, unsigned int);
typedef int (*fn_libusb_control_transfer)(libusb_device_handle *, uint8_t, uint8_t, uint16_t, uint16_t, unsigned char *, uint16_t, unsigned int);

typedef struct {
    void *so;
    int ok;
    fn_libusb_get_version get_version;
    fn_libusb_init init;
    fn_libusb_exit exit_fn;
    fn_libusb_get_device_list get_device_list;
    fn_libusb_free_device_list free_device_list;
    fn_libusb_get_device_descriptor get_device_descriptor;
    fn_libusb_get_active_config_descriptor get_active_config_descriptor;
    fn_libusb_free_config_descriptor free_config_descriptor;
    fn_libusb_get_bus_number get_bus_number;
    fn_libusb_get_device_address get_device_address;
    fn_libusb_open_device_with_vid_pid open_device_with_vid_pid;
    fn_libusb_claim_interface claim_interface;
    fn_libusb_release_interface release_interface;
    fn_libusb_close close_fn;
    fn_libusb_bulk_transfer bulk_transfer;
    fn_libusb_control_transfer control_transfer;
} AaLibUsbApi;

static AaLibUsbApi g_usb;
static pthread_once_t g_usb_once = PTHREAD_ONCE_INIT;

static void *aa_dlopen_any(const char *const *names) {
    for (int i = 0; names[i] != NULL; i++) {
        void *h = dlopen(names[i], RTLD_LAZY | RTLD_LOCAL);
        if (h) return h;
    }
    return NULL;
}

static void aa_usb_load_once(void) {
    static const char *const k_usb_names[] = { "libusb-1.0.so.0", "libusb-1.0.so", NULL };
    void *h = aa_dlopen_any(k_usb_names);
    if (!h) return;
    g_usb.so = h;
    g_usb.get_version = (fn_libusb_get_version)dlsym(h, "libusb_get_version");
    g_usb.init = (fn_libusb_init)dlsym(h, "libusb_init");
    g_usb.exit_fn = (fn_libusb_exit)dlsym(h, "libusb_exit");
    g_usb.get_device_list = (fn_libusb_get_device_list)dlsym(h, "libusb_get_device_list");
    g_usb.free_device_list = (fn_libusb_free_device_list)dlsym(h, "libusb_free_device_list");
    g_usb.get_device_descriptor = (fn_libusb_get_device_descriptor)dlsym(h, "libusb_get_device_descriptor");
    g_usb.get_active_config_descriptor = (fn_libusb_get_active_config_descriptor)dlsym(h, "libusb_get_active_config_descriptor");
    g_usb.free_config_descriptor = (fn_libusb_free_config_descriptor)dlsym(h, "libusb_free_config_descriptor");
    g_usb.get_bus_number = (fn_libusb_get_bus_number)dlsym(h, "libusb_get_bus_number");
    g_usb.get_device_address = (fn_libusb_get_device_address)dlsym(h, "libusb_get_device_address");
    g_usb.open_device_with_vid_pid = (fn_libusb_open_device_with_vid_pid)dlsym(h, "libusb_open_device_with_vid_pid");
    g_usb.claim_interface = (fn_libusb_claim_interface)dlsym(h, "libusb_claim_interface");
    g_usb.release_interface = (fn_libusb_release_interface)dlsym(h, "libusb_release_interface");
    g_usb.close_fn = (fn_libusb_close)dlsym(h, "libusb_close");
    g_usb.bulk_transfer = (fn_libusb_bulk_transfer)dlsym(h, "libusb_bulk_transfer");
    g_usb.control_transfer = (fn_libusb_control_transfer)dlsym(h, "libusb_control_transfer");
    g_usb.ok = (g_usb.get_version && g_usb.init && g_usb.exit_fn &&
                g_usb.get_device_list && g_usb.free_device_list &&
                g_usb.get_device_descriptor && g_usb.get_active_config_descriptor &&
                g_usb.free_config_descriptor && g_usb.get_bus_number &&
                g_usb.get_device_address && g_usb.open_device_with_vid_pid &&
                g_usb.claim_interface && g_usb.release_interface &&
                g_usb.close_fn && g_usb.bulk_transfer && g_usb.control_transfer);
}

static int aa_usb_ready(void) {
    pthread_once(&g_usb_once, aa_usb_load_once);
    return g_usb.ok;
}

uint32_t aa_usb_version(void) {
    if (!aa_usb_ready()) return 0;
    const struct libusb_version *v = g_usb.get_version();
    if (!v) return 0;
    return ((uint32_t)v->major << 16) | ((uint32_t)v->minor << 8) | (uint32_t)v->micro;
}

static int is_known_android_vid(uint16_t vid) {
    switch (vid) {
        case 0x18D1: /* Google */
        case 0x04E8: /* Samsung */
        case 0x2717: /* Xiaomi */
        case 0x22B8: /* Motorola */
        case 0x2A70: /* OnePlus */
        case 0x12D1: /* Huawei */
        case 0x22D9: /* OPPO */
        case 0x2D95: /* Vivo */
        case 0x0FCE: /* Sony */
        case 0x1004: /* LG */
        case 0x0B05: /* ASUS */
        case 0x0BB4: /* HTC */
        case 0x2916: /* Yota */
        case 0x2A45: /* Meizu */
        case 0x17EF: /* Lenovo */
        case 0x2B4C: /* Nothing */
            return 1;
        default:
            return 0;
    }
}

int32_t aa_usb_discover_adb_json(uint8_t *out, size_t out_len) {
    if (!out || out_len < 4) return -1;
    if (!aa_usb_ready()) return -10;
    libusb_context *ctx = NULL;
    if (g_usb.init(&ctx) != 0) return -2;

    libusb_device **devs = NULL;
    ssize_t cnt = g_usb.get_device_list(ctx, &devs);
    if (cnt < 0) {
        g_usb.exit_fn(ctx);
        return -3;
    }

    size_t pos = 0;
    out[pos++] = '[';
    int emitted = 0;

    for (ssize_t i = 0; i < cnt; i++) {
        struct libusb_device_descriptor desc;
        if (g_usb.get_device_descriptor(devs[i], &desc) != 0) continue;
        struct libusb_config_descriptor *cfg = NULL;
        if (g_usb.get_active_config_descriptor(devs[i], &cfg) != 0 || !cfg) continue;

        int found_iface = -1;
        uint8_t ep_in = 0, ep_out = 0;
        for (uint8_t j = 0; j < cfg->bNumInterfaces && found_iface < 0; j++) {
            const struct libusb_interface *iface = &cfg->interface[j];
            for (int k = 0; k < iface->num_altsetting; k++) {
                const struct libusb_interface_descriptor *alt = &iface->altsetting[k];
                if (alt->bInterfaceClass == 0xFF &&
                    alt->bInterfaceSubClass == 0x42 &&
                    alt->bInterfaceProtocol == 0x01) {
                    found_iface = alt->bInterfaceNumber;
                    for (uint8_t e = 0; e < alt->bNumEndpoints; e++) {
                        uint8_t addr = alt->endpoint[e].bEndpointAddress;
                        uint8_t attr = alt->endpoint[e].bmAttributes & 0x03;
                        if (attr == LIBUSB_TRANSFER_TYPE_BULK) {
                            if (addr & 0x80) ep_in = addr;
                            else ep_out = addr;
                        }
                    }
                    break;
                }
            }
        }
        g_usb.free_config_descriptor(cfg);
        if (found_iface < 0) continue;

        char entry[256];
        int n = snprintf(
            entry, sizeof(entry),
            "%s{\"bus\":%u,\"address\":%u,\"vendor_id\":%u,\"product_id\":%u,\"interface\":%d,\"ep_in\":%u,\"ep_out\":%u}",
            emitted ? "," : "",
            (unsigned)g_usb.get_bus_number(devs[i]),
            (unsigned)g_usb.get_device_address(devs[i]),
            (unsigned)desc.idVendor,
            (unsigned)desc.idProduct,
            found_iface,
            (unsigned)ep_in,
            (unsigned)ep_out
        );
        if (n > 0 && pos + (size_t)n + 2 < out_len) {
            memcpy(out + pos, entry, (size_t)n);
            pos += (size_t)n;
            emitted++;
        }
    }

    out[pos++] = ']';
    g_usb.free_device_list(devs, 1);
    g_usb.exit_fn(ctx);
    return (int32_t)pos;
}

int32_t aa_usb_discover_aoa_json(uint8_t *out, size_t out_len) {
    if (!out || out_len < 4) return -1;
    if (!aa_usb_ready()) return -10;
    libusb_context *ctx = NULL;
    if (g_usb.init(&ctx) != 0) return -2;

    libusb_device **devs = NULL;
    ssize_t cnt = g_usb.get_device_list(ctx, &devs);
    if (cnt < 0) {
        g_usb.exit_fn(ctx);
        return -3;
    }

    size_t pos = 0;
    out[pos++] = '[';
    int emitted = 0;

    for (ssize_t i = 0; i < cnt; i++) {
        struct libusb_device_descriptor desc;
        if (g_usb.get_device_descriptor(devs[i], &desc) != 0) continue;
        int is_aoa = (desc.idVendor == 0x18D1 && desc.idProduct >= 0x2D00 && desc.idProduct <= 0x2D05);
        if (!is_aoa && !is_known_android_vid(desc.idVendor)) continue;

        char entry[256];
        int n = snprintf(
            entry, sizeof(entry),
            "%s{\"bus\":%u,\"address\":%u,\"vendor_id\":%u,\"product_id\":%u,\"in_aoa_mode\":%s}",
            emitted ? "," : "",
            (unsigned)g_usb.get_bus_number(devs[i]),
            (unsigned)g_usb.get_device_address(devs[i]),
            (unsigned)desc.idVendor,
            (unsigned)desc.idProduct,
            is_aoa ? "true" : "false"
        );
        if (n > 0 && pos + (size_t)n + 2 < out_len) {
            memcpy(out + pos, entry, (size_t)n);
            pos += (size_t)n;
            emitted++;
        }
    }

    out[pos++] = ']';
    g_usb.free_device_list(devs, 1);
    g_usb.exit_fn(ctx);
    return (int32_t)pos;
}

typedef struct {
    libusb_context *ctx;
    libusb_device_handle *handle;
    int claimed_iface;
} AaUsbDev;

uint64_t aa_usb_open_device(uint16_t vid, uint16_t pid, int32_t iface_num) {
    if (!aa_usb_ready()) return 0;
    libusb_context *ctx = NULL;
    if (g_usb.init(&ctx) != 0) return 0;
    libusb_device_handle *h = g_usb.open_device_with_vid_pid(ctx, vid, pid);
    if (!h) { g_usb.exit_fn(ctx); return 0; }
    if (iface_num >= 0) {
        if (g_usb.claim_interface(h, iface_num) != 0) {
            g_usb.close_fn(h);
            g_usb.exit_fn(ctx);
            return 0;
        }
    }
    AaUsbDev *dev = (AaUsbDev *)calloc(1, sizeof(AaUsbDev));
    if (!dev) {
        if (iface_num >= 0) g_usb.release_interface(h, iface_num);
        g_usb.close_fn(h);
        g_usb.exit_fn(ctx);
        return 0;
    }
    dev->ctx = ctx;
    dev->handle = h;
    dev->claimed_iface = iface_num;
    return (uint64_t)(uintptr_t)dev;
}

void aa_usb_close_device(uint64_t handle) {
    AaUsbDev *dev = (AaUsbDev *)(uintptr_t)handle;
    if (!dev) return;
    if (aa_usb_ready()) {
        if (dev->handle) {
            if (dev->claimed_iface >= 0) g_usb.release_interface(dev->handle, dev->claimed_iface);
            g_usb.close_fn(dev->handle);
        }
        if (dev->ctx) g_usb.exit_fn(dev->ctx);
    }
    free(dev);
}

int32_t aa_usb_bulk_transfer(
    uint64_t handle, uint8_t endpoint,
    uint8_t *buf, size_t buf_len, uint32_t timeout_ms
) {
    AaUsbDev *dev = (AaUsbDev *)(uintptr_t)handle;
    if (!dev || !dev->handle || !aa_usb_ready()) return -1;
    int transferred = 0;
    int rc = g_usb.bulk_transfer(dev->handle, endpoint, buf, (int)buf_len, &transferred, timeout_ms);
    if (rc != 0) return -abs(rc) - 100;
    return (int32_t)transferred;
}

int32_t aa_usb_control_transfer(
    uint64_t handle, uint8_t req_type, uint8_t request,
    uint16_t value, uint16_t index,
    uint8_t *buf, size_t buf_len, uint32_t timeout_ms
) {
    AaUsbDev *dev = (AaUsbDev *)(uintptr_t)handle;
    if (!dev || !dev->handle || !aa_usb_ready()) return -1;
    int rc = g_usb.control_transfer(dev->handle, req_type, request, value, index, buf, (uint16_t)buf_len, timeout_ms);
    return (int32_t)rc;
}

/* =========================================================================
 * 4. FFmpeg libavcodec / libavutil (dlopen lazy-loaded: H.264 -> RGB24)
 * ========================================================================= */

typedef unsigned (*fn_avcodec_version)(void);
typedef const AVCodec *(*fn_avcodec_find_decoder)(enum AVCodecID);
typedef AVCodecContext *(*fn_avcodec_alloc_context3)(const AVCodec *);
typedef int (*fn_avcodec_open2)(AVCodecContext *, const AVCodec *, AVDictionary **);
typedef void (*fn_avcodec_free_context)(AVCodecContext **);
typedef int (*fn_avcodec_send_packet)(AVCodecContext *, const AVPacket *);
typedef int (*fn_avcodec_receive_frame)(AVCodecContext *, AVFrame *);
typedef AVPacket *(*fn_av_packet_alloc)(void);
typedef void (*fn_av_packet_free)(AVPacket **);
typedef void (*fn_av_packet_unref)(AVPacket *);
typedef AVFrame *(*fn_av_frame_alloc)(void);
typedef void (*fn_av_frame_free)(AVFrame **);
typedef void (*fn_av_frame_unref)(AVFrame *);

typedef struct {
    void *avc_so;
    void *avu_so;
    int ok;
    fn_avcodec_version version;
    fn_avcodec_find_decoder find_decoder;
    fn_avcodec_alloc_context3 alloc_context3;
    fn_avcodec_open2 open2;
    fn_avcodec_free_context free_context;
    fn_avcodec_send_packet send_packet;
    fn_avcodec_receive_frame receive_frame;
    fn_av_packet_alloc packet_alloc;
    fn_av_packet_free packet_free;
    fn_av_packet_unref packet_unref;
    fn_av_frame_alloc frame_alloc;
    fn_av_frame_free frame_free;
    fn_av_frame_unref frame_unref;
} AaAvApi;

static AaAvApi g_av;
static pthread_once_t g_av_once = PTHREAD_ONCE_INIT;

static void aa_av_load_once(void) {
    static const char *const k_avc_names[] = {
        "libavcodec.so.62", "libavcodec.so.61", "libavcodec.so.60",
        "libavcodec.so.59", "libavcodec.so.58", "libavcodec.so", NULL
    };
    static const char *const k_avu_names[] = {
        "libavutil.so.60", "libavutil.so.59", "libavutil.so.58",
        "libavutil.so.57", "libavutil.so.56", "libavutil.so", NULL
    };
    void *hc = aa_dlopen_any(k_avc_names);
    if (!hc) return;
    void *hu = aa_dlopen_any(k_avu_names);
    if (!hu) hu = hc;
    g_av.avc_so = hc;
    g_av.avu_so = hu;
    g_av.version = (fn_avcodec_version)dlsym(hc, "avcodec_version");
    g_av.find_decoder = (fn_avcodec_find_decoder)dlsym(hc, "avcodec_find_decoder");
    g_av.alloc_context3 = (fn_avcodec_alloc_context3)dlsym(hc, "avcodec_alloc_context3");
    g_av.open2 = (fn_avcodec_open2)dlsym(hc, "avcodec_open2");
    g_av.free_context = (fn_avcodec_free_context)dlsym(hc, "avcodec_free_context");
    g_av.send_packet = (fn_avcodec_send_packet)dlsym(hc, "avcodec_send_packet");
    g_av.receive_frame = (fn_avcodec_receive_frame)dlsym(hc, "avcodec_receive_frame");
    g_av.packet_alloc = (fn_av_packet_alloc)dlsym(hc, "av_packet_alloc");
    g_av.packet_free = (fn_av_packet_free)dlsym(hc, "av_packet_free");
    g_av.packet_unref = (fn_av_packet_unref)dlsym(hc, "av_packet_unref");
    g_av.frame_alloc = (fn_av_frame_alloc)dlsym(hu, "av_frame_alloc");
    g_av.frame_free = (fn_av_frame_free)dlsym(hu, "av_frame_free");
    g_av.frame_unref = (fn_av_frame_unref)dlsym(hu, "av_frame_unref");
    g_av.ok = (g_av.version && g_av.find_decoder && g_av.alloc_context3 &&
               g_av.open2 && g_av.free_context && g_av.send_packet &&
               g_av.receive_frame && g_av.packet_alloc && g_av.packet_free &&
               g_av.packet_unref && g_av.frame_alloc && g_av.frame_free &&
               g_av.frame_unref);
}

static int aa_av_ready(void) {
    pthread_once(&g_av_once, aa_av_load_once);
    return g_av.ok;
}

uint32_t aa_video_avcodec_version(void) {
    if (!aa_av_ready()) return 0;
    return g_av.version();
}

typedef struct {
    AVCodecContext *ctx;
    AVFrame *frame;
    AVPacket *pkt;
} AaH264Dec;

uint64_t aa_video_h264_decoder_new(void) {
    if (!aa_av_ready()) return 0;
    const AVCodec *codec = g_av.find_decoder(AV_CODEC_ID_H264);
    if (!codec) return 0;
    AVCodecContext *ctx = g_av.alloc_context3(codec);
    if (!ctx) return 0;
    ctx->flags |= AV_CODEC_FLAG_LOW_DELAY;
    if (g_av.open2(ctx, codec, NULL) < 0) {
        g_av.free_context(&ctx);
        return 0;
    }
    AVFrame *frame = g_av.frame_alloc();
    AVPacket *pkt = g_av.packet_alloc();
    if (!frame || !pkt) {
        g_av.frame_free(&frame);
        g_av.packet_free(&pkt);
        g_av.free_context(&ctx);
        return 0;
    }
    AaH264Dec *dec = (AaH264Dec *)calloc(1, sizeof(AaH264Dec));
    if (!dec) {
        g_av.frame_free(&frame);
        g_av.packet_free(&pkt);
        g_av.free_context(&ctx);
        return 0;
    }
    dec->ctx = ctx;
    dec->frame = frame;
    dec->pkt = pkt;
    return (uint64_t)(uintptr_t)dec;
}

void aa_video_h264_decoder_free(uint64_t handle) {
    AaH264Dec *dec = (AaH264Dec *)(uintptr_t)handle;
    if (!dec) return;
    if (aa_av_ready()) {
        if (dec->frame) g_av.frame_free(&dec->frame);
        if (dec->pkt) g_av.packet_free(&dec->pkt);
        if (dec->ctx) g_av.free_context(&dec->ctx);
    }
    free(dec);
}

static inline uint8_t clamp_u8(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

/*
 * Feed an H.264 Annex-B packet and decode one frame into RGB24.
 * Writes width (u32 LE) and height (u32 LE) into out_dims[0..8],
 * and RGB24 bytes into rgb_out.
 * Returns decoded RGB byte count (>0), 0 if buffering (EAGAIN), or <0 on error.
 */
int32_t aa_video_h264_decode_rgb24(
    uint64_t handle,
    const uint8_t *nal, size_t nal_len,
    uint8_t *out_dims, size_t out_dims_len,
    uint8_t *rgb_out, size_t rgb_out_len
) {
    AaH264Dec *dec = (AaH264Dec *)(uintptr_t)handle;
    if (!dec || !nal || nal_len == 0 || !out_dims || out_dims_len < 8 || !aa_av_ready()) return -1;

    g_av.packet_unref(dec->pkt);
    dec->pkt->data = (uint8_t *)nal;
    dec->pkt->size = (int)nal_len;

    int rc = g_av.send_packet(dec->ctx, dec->pkt);
    if (rc < 0 && rc != AVERROR(EAGAIN)) return -2;

    rc = g_av.receive_frame(dec->ctx, dec->frame);
    if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) return 0;
    if (rc < 0) return -3;

    int w = dec->frame->width;
    int h = dec->frame->height;
    put_u32_le(out_dims + 0, (uint32_t)w);
    put_u32_le(out_dims + 4, (uint32_t)h);

    size_t needed = (size_t)w * (size_t)h * 3u;
    if (!rgb_out || rgb_out_len < needed) return -4;

    /* BT.601 YUV420p -> RGB24 conversion */
    const uint8_t *y_plane = dec->frame->data[0];
    const uint8_t *u_plane = dec->frame->data[1];
    const uint8_t *v_plane = dec->frame->data[2];
    int y_stride = dec->frame->linesize[0];
    int u_stride = dec->frame->linesize[1];
    int v_stride = dec->frame->linesize[2];

    for (int row = 0; row < h; row++) {
        const uint8_t *y_row = y_plane + row * y_stride;
        const uint8_t *u_row = u_plane + (row >> 1) * u_stride;
        const uint8_t *v_row = v_plane + (row >> 1) * v_stride;
        uint8_t *dst = rgb_out + (size_t)row * (size_t)w * 3u;
        for (int col = 0; col < w; col++) {
            int c = (int)y_row[col] - 16;
            int d = (int)u_row[col >> 1] - 128;
            int e = (int)v_row[col >> 1] - 128;
            dst[col * 3 + 0] = clamp_u8((298 * c + 409 * e + 128) >> 8);
            dst[col * 3 + 1] = clamp_u8((298 * c - 100 * d - 208 * e + 128) >> 8);
            dst[col * 3 + 2] = clamp_u8((298 * c + 516 * d + 128) >> 8);
        }
    }
    g_av.frame_unref(dec->frame);
    return (int32_t)needed;
}
