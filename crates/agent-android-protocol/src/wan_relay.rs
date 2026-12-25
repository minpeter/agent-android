//! Pure-Rust zero-knowledge E2EE WAN relay protocol (`X25519` + `HKDF-SHA256` + `AES-256-GCM`).
//!
//! Designed for untrusted WAN relays and Tailnet peers:
//! - Ephemeral or static X25519 key agreement (`curve25519-dalek` `MontgomeryPoint`) rejecting
//!   low-order / all-zero shared secrets.
//! - Directional `HKDF-SHA256` key derivation binding both peer public keys and session context
//!   into distinct send/receive `AES-256-GCM` keys and 32-bit nonce salts.
//! - Monotonic 64-bit nonce counter with 64-frame sliding replay window that only advances
//!   *after* AEAD authentication succeeds (preventing replay-window poisoning DoS).
//! - Fail-closed endpoint validation rejecting non-TLS WAN URLs unless loopback or Tailnet.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use curve25519_dalek::constants::X25519_BASEPOINT;
use curve25519_dalek::montgomery::MontgomeryPoint;
use getrandom::{SysRng, rand_core::TryRng as _};
use hkdf::Hkdf;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{ProtocolError, ProtocolResult};

/// Wire format magic header for [`RelayFrame`].
pub const RELAY_FRAME_MAGIC: [u8; 4] = *b"AWR1";
/// Current wire format version.
pub const RELAY_PROTOCOL_VERSION: u8 = 1;
/// Header length in bytes: `magic(4) + version(1) + flags(1) + channel_id(4) + seq(8) + len(4)`.
pub const RELAY_FRAME_HEADER_LEN: usize = 22;
/// Maximum encrypted frame payload size (4 MiB) to bound allocations.
pub const MAX_RELAY_FRAME_BYTES: usize = 4 * 1024 * 1024;
/// Sliding anti-replay window width in sequence numbers.
pub const RELAY_REPLAY_WINDOW_SIZE: u64 = 64;

const HKDF_INFO_I2R_KEY: &[u8] = b"agent-android-wan-relay-v1/i2r-key";
const HKDF_INFO_R2I_KEY: &[u8] = b"agent-android-wan-relay-v1/r2i-key";
const HKDF_INFO_I2R_SALT: &[u8] = b"agent-android-wan-relay-v1/i2r-salt";
const HKDF_INFO_R2I_SALT: &[u8] = b"agent-android-wan-relay-v1/r2i-salt";
const HKDF_INFO_SESSION_ID: &[u8] = b"agent-android-wan-relay-v1/session-id";

/// Handshake role determining directional key assignment so neither peer can decrypt
/// its own transmitted frames (reflection/directional isolation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelayRole {
    Initiator,
    Responder,
}

/// X25519 keypair for WAN relay zero-knowledge E2EE handshakes.
pub struct RelayKeypair {
    secret: [u8; 32],
    public: [u8; 32],
}

impl std::fmt::Debug for RelayKeypair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RelayKeypair")
            .field("public_b64", &self.public_base64())
            .finish_non_exhaustive()
    }
}

impl Drop for RelayKeypair {
    fn drop(&mut self) {
        self.secret.fill(0);
    }
}

impl RelayKeypair {
    /// Generate a fresh X25519 keypair using OS CSPRNG entropy (`getrandom::SysRng`).
    pub fn generate() -> ProtocolResult<Self> {
        let mut raw = [0u8; 32];
        SysRng.try_fill_bytes(&mut raw).map_err(|e| {
            ProtocolError::coded(
                "WAN_RELAY_CRYPTO_ERROR",
                format!("OS CSPRNG entropy failure: {e}"),
            )
        })?;
        Ok(Self::from_secret_bytes(raw))
    }

    /// Construct a keypair from 32 raw scalar bytes (RFC 7748 clamping applied on multiply).
    pub fn from_secret_bytes(secret: [u8; 32]) -> Self {
        let public = X25519_BASEPOINT.mul_clamped(secret).to_bytes();
        Self { secret, public }
    }

    /// Public X25519 Montgomery u-coordinate (32 bytes).
    pub fn public_bytes(&self) -> [u8; 32] {
        self.public
    }

    /// Base64-encoded public key suitable for configuration files and handshake headers.
    pub fn public_base64(&self) -> String {
        B64.encode(self.public)
    }

    /// Decode a base64-encoded 32-byte X25519 peer public key.
    pub fn decode_public_base64(encoded: &str) -> ProtocolResult<[u8; 32]> {
        let trimmed = encoded.trim();
        let bytes = B64.decode(trimmed).map_err(|e| {
            ProtocolError::coded(
                "WAN_RELAY_INVALID_KEY",
                format!("Invalid base64 X25519 public key: {e}"),
            )
        })?;
        if bytes.len() != 32 {
            return Err(ProtocolError::coded(
                "WAN_RELAY_INVALID_KEY",
                format!(
                    "X25519 public key must be exactly 32 bytes, got {}.",
                    bytes.len()
                ),
            ));
        }
        let mut out = [0u8; 32];
        out.copy_from_slice(&bytes);
        if out.iter().all(|&b| b == 0) {
            return Err(ProtocolError::coded(
                "WAN_RELAY_WEAK_KEY",
                "Rejected all-zero X25519 public key.",
            ));
        }
        Ok(out)
    }

    /// Perform X25519 Diffie-Hellman with `peer_public`, rejecting low-order points whose
    /// shared secret collapses to all zeroes.
    pub fn diffie_hellman(&self, peer_public: &[u8; 32]) -> ProtocolResult<[u8; 32]> {
        let shared = MontgomeryPoint(*peer_public)
            .mul_clamped(self.secret)
            .to_bytes();
        // Constant-time-style fold check so all-zero low-order points fail closed.
        let mut acc = 0u8;
        for b in &shared {
            acc |= *b;
        }
        if acc == 0 {
            return Err(ProtocolError::coded(
                "WAN_RELAY_WEAK_KEY",
                "Rejected low-order X25519 peer public key (all-zero shared secret).",
            ));
        }
        Ok(shared)
    }
}

/// Directional E2EE session keys derived from X25519 + HKDF-SHA256.
pub struct RelaySessionKeys {
    pub send_key: [u8; 32],
    pub recv_key: [u8; 32],
    pub send_nonce_salt: [u8; 4],
    pub recv_nonce_salt: [u8; 4],
    pub session_id: [u8; 16],
    pub role: RelayRole,
}

impl std::fmt::Debug for RelaySessionKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RelaySessionKeys")
            .field("role", &self.role)
            .field("session_id_b64", &B64.encode(self.session_id))
            .finish_non_exhaustive()
    }
}

impl Drop for RelaySessionKeys {
    fn drop(&mut self) {
        self.send_key.fill(0);
        self.recv_key.fill(0);
        self.send_nonce_salt.fill(0);
        self.recv_nonce_salt.fill(0);
    }
}

/// Derive directional `AES-256-GCM` keys and nonce salts via X25519 + `HKDF-SHA256`.
///
/// Both peer public keys (in canonical `(initiator, responder)` order) and `context` are hashed
/// into the HKDF salt so every key is cryptographically bound to both identities and the
/// session transcript.
pub fn derive_session_keys(
    local: &RelayKeypair,
    peer_public: &[u8; 32],
    role: RelayRole,
    psk_salt: Option<&[u8]>,
    context: &[u8],
) -> ProtocolResult<RelaySessionKeys> {
    let mut shared = local.diffie_hellman(peer_public)?;
    let (init_pub, resp_pub) = match role {
        RelayRole::Initiator => (local.public_bytes(), *peer_public),
        RelayRole::Responder => (*peer_public, local.public_bytes()),
    };

    let mut transcript = Sha256::new();
    transcript.update(b"agent-android-wan-relay-transcript-v1");
    transcript.update(init_pub);
    transcript.update(resp_pub);
    if let Some(psk) = psk_salt {
        transcript.update((psk.len() as u32).to_be_bytes());
        transcript.update(psk);
    }
    transcript.update((context.len() as u32).to_be_bytes());
    transcript.update(context);
    let salt_digest = transcript.finalize();

    let hk = Hkdf::<Sha256>::new(Some(&salt_digest), &shared);
    shared.fill(0);

    let mut i2r_key = [0u8; 32];
    let mut r2i_key = [0u8; 32];
    let mut i2r_salt = [0u8; 4];
    let mut r2i_salt = [0u8; 4];
    let mut session_id = [0u8; 16];

    let expand_err = |_| {
        ProtocolError::coded(
            "WAN_RELAY_CRYPTO_ERROR",
            "HKDF-SHA256 expand failed while deriving WAN relay keys.",
        )
    };
    hk.expand(HKDF_INFO_I2R_KEY, &mut i2r_key)
        .map_err(expand_err)?;
    hk.expand(HKDF_INFO_R2I_KEY, &mut r2i_key)
        .map_err(expand_err)?;
    hk.expand(HKDF_INFO_I2R_SALT, &mut i2r_salt)
        .map_err(expand_err)?;
    hk.expand(HKDF_INFO_R2I_SALT, &mut r2i_salt)
        .map_err(expand_err)?;
    hk.expand(HKDF_INFO_SESSION_ID, &mut session_id)
        .map_err(expand_err)?;

    let (send_key, recv_key, send_nonce_salt, recv_nonce_salt) = match role {
        RelayRole::Initiator => (i2r_key, r2i_key, i2r_salt, r2i_salt),
        RelayRole::Responder => (r2i_key, i2r_key, r2i_salt, i2r_salt),
    };

    Ok(RelaySessionKeys {
        send_key,
        recv_key,
        send_nonce_salt,
        recv_nonce_salt,
        session_id,
        role,
    })
}

/// Authenticated encrypted wire frame transported over an untrusted WAN relay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelayFrame {
    pub version: u8,
    pub flags: u8,
    pub channel_id: u32,
    pub seq: u64,
    pub ciphertext: Vec<u8>,
}

impl RelayFrame {
    /// Header bytes (`magic || version || flags || channel_id || seq`) authenticated via AEAD AAD.
    pub fn header_aad_bytes(&self) -> [u8; 18] {
        let mut out = [0u8; 18];
        out[0..4].copy_from_slice(&RELAY_FRAME_MAGIC);
        out[4] = self.version;
        out[5] = self.flags;
        out[6..10].copy_from_slice(&self.channel_id.to_be_bytes());
        out[10..18].copy_from_slice(&self.seq.to_be_bytes());
        out
    }

    /// Encode this frame into its binary wire representation.
    pub fn encode(&self) -> ProtocolResult<Vec<u8>> {
        if self.version != RELAY_PROTOCOL_VERSION {
            return Err(ProtocolError::coded(
                "WAN_RELAY_BAD_VERSION",
                format!(
                    "Unsupported WAN relay frame version {} (expected {}).",
                    self.version, RELAY_PROTOCOL_VERSION
                ),
            ));
        }
        if self.ciphertext.len() > MAX_RELAY_FRAME_BYTES {
            return Err(ProtocolError::coded(
                "WAN_RELAY_FRAME_TOO_LARGE",
                format!(
                    "WAN relay frame ciphertext {} bytes exceeds max {}.",
                    self.ciphertext.len(),
                    MAX_RELAY_FRAME_BYTES
                ),
            ));
        }
        let mut buf = Vec::with_capacity(RELAY_FRAME_HEADER_LEN + self.ciphertext.len());
        buf.extend_from_slice(&self.header_aad_bytes());
        buf.extend_from_slice(&(self.ciphertext.len() as u32).to_be_bytes());
        buf.extend_from_slice(&self.ciphertext);
        Ok(buf)
    }

    /// Decode a binary wire frame, validating magic, version, and exact length bounds.
    pub fn decode(raw: &[u8]) -> ProtocolResult<Self> {
        if raw.len() < RELAY_FRAME_HEADER_LEN {
            return Err(ProtocolError::coded(
                "WAN_RELAY_MALFORMED_FRAME",
                format!(
                    "WAN relay frame too short: {} bytes (need at least {}).",
                    raw.len(),
                    RELAY_FRAME_HEADER_LEN
                ),
            ));
        }
        if raw[0..4] != RELAY_FRAME_MAGIC {
            return Err(ProtocolError::coded(
                "WAN_RELAY_MALFORMED_FRAME",
                "Invalid WAN relay frame magic header.",
            ));
        }
        let version = raw[4];
        if version != RELAY_PROTOCOL_VERSION {
            return Err(ProtocolError::coded(
                "WAN_RELAY_BAD_VERSION",
                format!(
                    "Unsupported WAN relay frame version {version} (expected {RELAY_PROTOCOL_VERSION})."
                ),
            ));
        }
        let flags = raw[5];
        let channel_id = u32::from_be_bytes([raw[6], raw[7], raw[8], raw[9]]);
        let seq = u64::from_be_bytes([
            raw[10], raw[11], raw[12], raw[13], raw[14], raw[15], raw[16], raw[17],
        ]);
        let payload_len = u32::from_be_bytes([raw[18], raw[19], raw[20], raw[21]]) as usize;
        if payload_len > MAX_RELAY_FRAME_BYTES {
            return Err(ProtocolError::coded(
                "WAN_RELAY_FRAME_TOO_LARGE",
                format!(
                    "WAN relay frame length {payload_len} exceeds max {MAX_RELAY_FRAME_BYTES}."
                ),
            ));
        }
        let expected_total = RELAY_FRAME_HEADER_LEN + payload_len;
        if raw.len() != expected_total {
            return Err(ProtocolError::coded(
                "WAN_RELAY_MALFORMED_FRAME",
                format!(
                    "WAN relay frame size mismatch: got {} bytes, header declared {expected_total}.",
                    raw.len()
                ),
            ));
        }
        Ok(Self {
            version,
            flags,
            channel_id,
            seq,
            ciphertext: raw[RELAY_FRAME_HEADER_LEN..].to_vec(),
        })
    }
}

/// Stateful directional `AES-256-GCM` cipher with monotonic send sequence and 64-frame
/// anti-replay receive window.
pub struct RelayCipher {
    send_cipher: Aes256Gcm,
    recv_cipher: Aes256Gcm,
    send_nonce_salt: [u8; 4],
    recv_nonce_salt: [u8; 4],
    session_id: [u8; 16],
    next_send_seq: u64,
    highest_recv_seq: u64,
    replay_bitmap: u64,
}

impl std::fmt::Debug for RelayCipher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RelayCipher")
            .field("session_id_b64", &B64.encode(self.session_id))
            .field("next_send_seq", &self.next_send_seq)
            .field("highest_recv_seq", &self.highest_recv_seq)
            .finish_non_exhaustive()
    }
}

impl RelayCipher {
    /// Initialize a [`RelayCipher`] from derived [`RelaySessionKeys`].
    pub fn from_session_keys(keys: &RelaySessionKeys) -> ProtocolResult<Self> {
        let send_cipher = Aes256Gcm::new_from_slice(&keys.send_key).map_err(|_| {
            ProtocolError::coded(
                "WAN_RELAY_CRYPTO_ERROR",
                "AES-256-GCM send key init failed.",
            )
        })?;
        let recv_cipher = Aes256Gcm::new_from_slice(&keys.recv_key).map_err(|_| {
            ProtocolError::coded(
                "WAN_RELAY_CRYPTO_ERROR",
                "AES-256-GCM recv key init failed.",
            )
        })?;
        Ok(Self {
            send_cipher,
            recv_cipher,
            send_nonce_salt: keys.send_nonce_salt,
            recv_nonce_salt: keys.recv_nonce_salt,
            session_id: keys.session_id,
            next_send_seq: 1,
            highest_recv_seq: 0,
            replay_bitmap: 0,
        })
    }

    pub fn session_id(&self) -> [u8; 16] {
        self.session_id
    }

    pub fn next_send_seq(&self) -> u64 {
        self.next_send_seq
    }

    pub fn highest_recv_seq(&self) -> u64 {
        self.highest_recv_seq
    }

    fn build_nonce(salt: [u8; 4], seq: u64) -> [u8; 12] {
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(&salt);
        nonce[4..12].copy_from_slice(&seq.to_be_bytes());
        nonce
    }

    fn build_aad(&self, frame_header_aad: &[u8; 18], extra_aad: &[u8]) -> Vec<u8> {
        let mut aad = Vec::with_capacity(16 + 18 + extra_aad.len());
        aad.extend_from_slice(&self.session_id);
        aad.extend_from_slice(frame_header_aad);
        aad.extend_from_slice(extra_aad);
        aad
    }

    fn check_replay_window(&self, seq: u64) -> ProtocolResult<()> {
        if seq == 0 {
            return Err(ProtocolError::coded(
                "WAN_RELAY_REPLAY_DETECTED",
                "Rejected WAN relay frame with invalid sequence number 0.",
            ));
        }
        if seq > self.highest_recv_seq {
            return Ok(());
        }
        let diff = self.highest_recv_seq - seq;
        if diff >= RELAY_REPLAY_WINDOW_SIZE {
            return Err(ProtocolError::coded(
                "WAN_RELAY_REPLAY_DETECTED",
                format!(
                    "Rejected stale WAN relay frame seq={seq} outside replay window (highest={}).",
                    self.highest_recv_seq
                ),
            ));
        }
        let bit = 1u64 << diff;
        if (self.replay_bitmap & bit) != 0 {
            return Err(ProtocolError::coded(
                "WAN_RELAY_REPLAY_DETECTED",
                format!("Rejected duplicate/replayed WAN relay frame seq={seq}."),
            ));
        }
        Ok(())
    }

    fn record_accepted_seq(&mut self, seq: u64) {
        if seq > self.highest_recv_seq {
            let shift = seq - self.highest_recv_seq;
            if shift >= RELAY_REPLAY_WINDOW_SIZE {
                self.replay_bitmap = 1;
            } else {
                self.replay_bitmap = (self.replay_bitmap << shift) | 1;
            }
            self.highest_recv_seq = seq;
        } else {
            let diff = self.highest_recv_seq - seq;
            if diff < RELAY_REPLAY_WINDOW_SIZE {
                self.replay_bitmap |= 1u64 << diff;
            }
        }
    }

    /// Encrypt and authenticate `plaintext` with a fresh monotonic sequence number and
    /// AAD binding `(session_id, frame header, extra_aad)`.
    pub fn seal_frame(
        &mut self,
        channel_id: u32,
        flags: u8,
        plaintext: &[u8],
        extra_aad: &[u8],
    ) -> ProtocolResult<RelayFrame> {
        if self.next_send_seq == u64::MAX {
            return Err(ProtocolError::coded(
                "WAN_RELAY_NONCE_EXHAUSTED",
                "WAN relay sequence space exhausted; re-key session before sending more frames.",
            ));
        }
        if plaintext.len() + 16 > MAX_RELAY_FRAME_BYTES {
            return Err(ProtocolError::coded(
                "WAN_RELAY_FRAME_TOO_LARGE",
                format!(
                    "Plaintext length {} exceeds WAN relay max frame budget.",
                    plaintext.len()
                ),
            ));
        }
        let seq = self.next_send_seq;
        let mut frame = RelayFrame {
            version: RELAY_PROTOCOL_VERSION,
            flags,
            channel_id,
            seq,
            ciphertext: Vec::new(),
        };
        let header_aad = frame.header_aad_bytes();
        let aad = self.build_aad(&header_aad, extra_aad);
        let nonce_bytes = Self::build_nonce(self.send_nonce_salt, seq);
        let nonce = Nonce::from(nonce_bytes);
        let ciphertext = self
            .send_cipher
            .encrypt(
                &nonce,
                Payload {
                    msg: plaintext,
                    aad: &aad,
                },
            )
            .map_err(|_| {
                ProtocolError::coded("WAN_RELAY_CRYPTO_ERROR", "AES-256-GCM seal failed.")
            })?;
        self.next_send_seq = seq + 1;
        frame.ciphertext = ciphertext;
        Ok(frame)
    }

    /// Verify version, anti-replay window, and AEAD tag for `frame` before returning plaintext.
    ///
    /// The replay window is only updated *after* GCM tag verification succeeds, preventing
    /// unauthenticated spoofed packets from poisoning or advancing the receive window.
    pub fn open_frame(&mut self, frame: &RelayFrame, extra_aad: &[u8]) -> ProtocolResult<Vec<u8>> {
        if frame.version != RELAY_PROTOCOL_VERSION {
            return Err(ProtocolError::coded(
                "WAN_RELAY_BAD_VERSION",
                format!(
                    "Unsupported WAN relay frame version {} (expected {}).",
                    frame.version, RELAY_PROTOCOL_VERSION
                ),
            ));
        }
        self.check_replay_window(frame.seq)?;
        let header_aad = frame.header_aad_bytes();
        let aad = self.build_aad(&header_aad, extra_aad);
        let nonce_bytes = Self::build_nonce(self.recv_nonce_salt, frame.seq);
        let nonce = Nonce::from(nonce_bytes);
        let plaintext = self
            .recv_cipher
            .decrypt(
                &nonce,
                Payload {
                    msg: &frame.ciphertext,
                    aad: &aad,
                },
            )
            .map_err(|_| {
                ProtocolError::coded(
                    "WAN_RELAY_AUTH_FAILED",
                    "WAN relay frame authentication failed (tampered payload, header, or wrong key).",
                )
            })?;
        self.record_accepted_seq(frame.seq);
        Ok(plaintext)
    }
}

/// Validated remote host / WAN relay endpoint descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteHostEndpoint {
    pub url: String,
    pub scheme: String,
    pub host: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    pub is_tls: bool,
    pub is_loopback: bool,
    pub is_tailnet: bool,
    pub e2ee_required: bool,
}

/// Returns `true` when `host` is a loopback hostname or IP (`localhost`, `127.0.0.0/8`, `::1`).
pub fn is_loopback_host(host: &str) -> bool {
    let clean = host.trim().trim_start_matches('[').trim_end_matches(']');
    if clean.eq_ignore_ascii_case("localhost") {
        return true;
    }
    clean.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Returns `true` when `host` belongs to a Tailscale/Tailnet overlay (`*.ts.net`, CGNAT
/// `100.64.0.0/10`, or Tailscale IPv6 ULA `fd7a:115c:a1e0::/48`).
pub fn is_tailnet_host(host: &str) -> bool {
    let clean = host
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.');
    let lower = clean.to_ascii_lowercase();
    if lower.ends_with(".ts.net") || lower.ends_with(".minpeter.internal") {
        return true;
    }
    match clean.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => is_tailscale_cgnat_v4(v4),
        Ok(IpAddr::V6(v6)) => is_tailscale_ula_v6(v6),
        Err(_) => false,
    }
}

fn is_tailscale_cgnat_v4(ip: Ipv4Addr) -> bool {
    let [a, b, _, _] = ip.octets();
    a == 100 && (64..=127).contains(&b)
}

fn is_tailscale_ula_v6(ip: Ipv6Addr) -> bool {
    let segs = ip.segments();
    segs[0] == 0xfd7a && segs[1] == 0x115c && segs[2] == 0xa1e0
}

fn split_authority_host_port(authority: &str) -> ProtocolResult<(String, Option<u16>)> {
    if authority.is_empty() {
        return Err(ProtocolError::coded(
            "WAN_RELAY_INVALID_ENDPOINT",
            "Endpoint authority/host is empty.",
        ));
    }
    if authority.contains('@') {
        return Err(ProtocolError::coded(
            "WAN_RELAY_INVALID_ENDPOINT",
            "Embedded userinfo (`user@host`) is not permitted in relay endpoints.",
        ));
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let Some(end) = rest.find(']') else {
            return Err(ProtocolError::coded(
                "WAN_RELAY_INVALID_ENDPOINT",
                format!("Unclosed IPv6 bracket in endpoint authority '{authority}'."),
            ));
        };
        let host = rest[..end].to_string();
        let after = &rest[end + 1..];
        let port = if after.is_empty() {
            None
        } else if let Some(p) = after.strip_prefix(':') {
            Some(p.parse::<u16>().map_err(|_| {
                ProtocolError::coded(
                    "WAN_RELAY_INVALID_ENDPOINT",
                    format!("Invalid port '{p}' in endpoint '{authority}'."),
                )
            })?)
        } else {
            return Err(ProtocolError::coded(
                "WAN_RELAY_INVALID_ENDPOINT",
                format!("Unexpected suffix '{after}' after IPv6 host in '{authority}'."),
            ));
        };
        return Ok((host, port));
    }
    if let Some((h, p)) = authority.rsplit_once(':') {
        if !h.is_empty() && !h.contains(':') {
            let port = p.parse::<u16>().map_err(|_| {
                ProtocolError::coded(
                    "WAN_RELAY_INVALID_ENDPOINT",
                    format!("Invalid port '{p}' in endpoint '{authority}'."),
                )
            })?;
            return Ok((h.to_string(), Some(port)));
        }
    }
    Ok((authority.to_string(), None))
}

impl RemoteHostEndpoint {
    /// Parse and validate a remote host or WAN relay URL.
    ///
    /// Rejects non-TLS WAN URLs (`http://`, `ws://`, `tcp://`) with `WAN_RELAY_TLS_REQUIRED`
    /// unless the host is loopback or (when `allow_tailnet_plaintext` is true) on a Tailnet.
    pub fn parse_and_validate(
        raw_url: &str,
        allow_tailnet_plaintext: bool,
    ) -> ProtocolResult<Self> {
        let trimmed = raw_url.trim();
        let Some((scheme_raw, rest)) = trimmed.split_once("://") else {
            return Err(ProtocolError::coded(
                "WAN_RELAY_INVALID_ENDPOINT",
                format!(
                    "Endpoint '{raw_url}' must include a URL scheme (e.g. https:// or wss://)."
                ),
            ));
        };
        let scheme = scheme_raw.to_ascii_lowercase();
        let is_tls = match scheme.as_str() {
            "https" | "wss" | "tls" => true,
            "http" | "ws" | "tcp" => false,
            _ => {
                return Err(ProtocolError::coded(
                    "WAN_RELAY_INVALID_ENDPOINT",
                    format!("Unsupported WAN relay endpoint scheme '{scheme}'."),
                ));
            }
        };
        let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
        let (host, port) = split_authority_host_port(authority)?;
        if host.trim().is_empty() || host.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(ProtocolError::coded(
                "WAN_RELAY_INVALID_ENDPOINT",
                format!("Invalid hostname in endpoint '{raw_url}'."),
            ));
        }
        let is_loopback = is_loopback_host(&host);
        let is_tailnet = is_tailnet_host(&host);
        if !is_tls && !is_loopback && !(allow_tailnet_plaintext && is_tailnet) {
            return Err(ProtocolError::with_hint(
                "WAN_RELAY_TLS_REQUIRED",
                format!(
                    "Refusing non-TLS WAN endpoint '{trimmed}': only loopback or Tailnet hosts may omit TLS."
                ),
                "Switch the endpoint to https://, wss://, or tls://, or route over a Tailnet host.",
            ));
        }
        let e2ee_required = !is_loopback;
        Ok(Self {
            url: trimmed.to_string(),
            scheme,
            host,
            port,
            is_tls,
            is_loopback,
            is_tailnet,
            e2ee_required,
        })
    }
}

/// Tailnet / WAN relay peer configuration with pinned X25519 peer public key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TailnetPeerConfig {
    pub peer_name: String,
    pub endpoint: String,
    pub peer_public_key_b64: String,
    #[serde(default = "default_true")]
    pub allow_tailnet_plaintext: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relay_url: Option<String>,
}

const fn default_true() -> bool {
    true
}

impl TailnetPeerConfig {
    /// Validate endpoint URL, optional WAN relay URL, and pinned X25519 peer public key.
    pub fn validate(&self) -> ProtocolResult<(RemoteHostEndpoint, [u8; 32])> {
        if self.peer_name.trim().is_empty() {
            return Err(ProtocolError::coded(
                "WAN_RELAY_INVALID_CONFIG",
                "TailnetPeerConfig.peer_name must not be empty.",
            ));
        }
        let primary =
            RemoteHostEndpoint::parse_and_validate(&self.endpoint, self.allow_tailnet_plaintext)?;
        if let Some(ref relay) = self.relay_url {
            // WAN relay URLs must ALWAYS use TLS unless loopback.
            let _ = RemoteHostEndpoint::parse_and_validate(relay, false)?;
        }
        let pub_key = RelayKeypair::decode_public_base64(&self.peer_public_key_b64)?;
        Ok((primary, pub_key))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pair() -> (RelayCipher, RelayCipher) {
        let init_kp = RelayKeypair::generate().unwrap();
        let resp_kp = RelayKeypair::generate().unwrap();
        let ctx = b"device:PIXEL9:fleet-east";
        let psk = Some(&b"cluster-salt-v1"[..]);

        let init_keys = derive_session_keys(
            &init_kp,
            &resp_kp.public_bytes(),
            RelayRole::Initiator,
            psk,
            ctx,
        )
        .unwrap();
        let resp_keys = derive_session_keys(
            &resp_kp,
            &init_kp.public_bytes(),
            RelayRole::Responder,
            psk,
            ctx,
        )
        .unwrap();

        assert_eq!(init_keys.session_id, resp_keys.session_id);
        assert_eq!(init_keys.send_key, resp_keys.recv_key);
        assert_eq!(init_keys.recv_key, resp_keys.send_key);
        assert_ne!(init_keys.send_key, init_keys.recv_key);

        (
            RelayCipher::from_session_keys(&init_keys).unwrap(),
            RelayCipher::from_session_keys(&resp_keys).unwrap(),
        )
    }

    #[test]
    fn handshake_bidirectional_roundtrip_and_wire_codec() {
        let (mut init, mut resp) = make_pair();

        let f1 = init
            .seal_frame(7, 0x01, b"hello from initiator", b"route:a")
            .unwrap();
        let wire = f1.encode().unwrap();
        let decoded = RelayFrame::decode(&wire).unwrap();
        assert_eq!(decoded, f1);

        let pt1 = resp.open_frame(&decoded, b"route:a").unwrap();
        assert_eq!(pt1, b"hello from initiator");

        let f2 = resp
            .seal_frame(7, 0x02, b"reply from responder", b"route:b")
            .unwrap();
        let pt2 = init.open_frame(&f2, b"route:b").unwrap();
        assert_eq!(pt2, b"reply from responder");
    }

    #[test]
    fn tamper_rejection_covers_ciphertext_header_and_extra_aad() {
        let (mut init, mut resp) = make_pair();
        let frame = init
            .seal_frame(3, 0, b"sensitive command", b"aad-1")
            .unwrap();

        // 1. Ciphertext bit flip
        let mut bad_ct = frame.clone();
        bad_ct.ciphertext[0] ^= 0x80;
        assert_eq!(
            resp.open_frame(&bad_ct, b"aad-1").unwrap_err().code(),
            "WAN_RELAY_AUTH_FAILED"
        );

        // 2. Header channel_id tampering (covered by AAD)
        let mut bad_ch = frame.clone();
        bad_ch.channel_id = 999;
        assert_eq!(
            resp.open_frame(&bad_ch, b"aad-1").unwrap_err().code(),
            "WAN_RELAY_AUTH_FAILED"
        );

        // 3. Header flags tampering
        let mut bad_flags = frame.clone();
        bad_flags.flags = 0xFF;
        assert_eq!(
            resp.open_frame(&bad_flags, b"aad-1").unwrap_err().code(),
            "WAN_RELAY_AUTH_FAILED"
        );

        // 4. Extra AAD mismatch
        assert_eq!(
            resp.open_frame(&frame, b"aad-wrong").unwrap_err().code(),
            "WAN_RELAY_AUTH_FAILED"
        );

        // Original authentic frame still opens cleanly (failed opens did NOT poison replay window).
        assert_eq!(
            resp.open_frame(&frame, b"aad-1").unwrap(),
            b"sensitive command"
        );
    }

    #[test]
    fn replay_and_nonce_reuse_rejection_and_window_dos_protection() {
        let (mut init, mut resp) = make_pair();

        let f1 = init.seal_frame(1, 0, b"m1", b"").unwrap();
        let f2 = init.seal_frame(1, 0, b"m2", b"").unwrap();
        let f3 = init.seal_frame(1, 0, b"m3", b"").unwrap();

        // Spoofed high-seq frame fails auth and MUST NOT advance highest_recv_seq.
        let mut forged_high = f1.clone();
        forged_high.seq = 10_000;
        assert_eq!(
            resp.open_frame(&forged_high, b"").unwrap_err().code(),
            "WAN_RELAY_AUTH_FAILED"
        );
        assert_eq!(resp.highest_recv_seq(), 0);

        // Out-of-order within window works once: f3, then f1, then f2.
        assert_eq!(resp.open_frame(&f3, b"").unwrap(), b"m3");
        assert_eq!(resp.open_frame(&f1, b"").unwrap(), b"m1");
        assert_eq!(resp.open_frame(&f2, b"").unwrap(), b"m2");

        // Replaying any of them fails closed with WAN_RELAY_REPLAY_DETECTED.
        for dup in [&f1, &f2, &f3] {
            assert_eq!(
                resp.open_frame(dup, b"").unwrap_err().code(),
                "WAN_RELAY_REPLAY_DETECTED"
            );
        }

        // Sequence 0 is always rejected.
        let mut zero_seq = f1.clone();
        zero_seq.seq = 0;
        assert_eq!(
            resp.open_frame(&zero_seq, b"").unwrap_err().code(),
            "WAN_RELAY_REPLAY_DETECTED"
        );

        // Advance past the 64-frame window and verify older seq is rejected as stale.
        let old_frame = init.seal_frame(1, 0, b"old", b"").unwrap();
        for _ in 0..70 {
            let f = init.seal_frame(1, 0, b"advance", b"").unwrap();
            let _ = resp.open_frame(&f, b"").unwrap();
        }
        assert_eq!(
            resp.open_frame(&old_frame, b"").unwrap_err().code(),
            "WAN_RELAY_REPLAY_DETECTED"
        );
    }

    #[test]
    fn directional_key_isolation_blocks_reflection() {
        let (mut init, mut resp) = make_pair();
        let init_frame = init.seal_frame(1, 0, b"ping", b"").unwrap();
        // Initiator cannot decrypt its own sealed frame (uses distinct recv_key).
        assert_eq!(
            init.open_frame(&init_frame, b"").unwrap_err().code(),
            "WAN_RELAY_AUTH_FAILED"
        );
        // Responder cannot decrypt its own sealed frame either.
        let resp_frame = resp.seal_frame(1, 0, b"pong", b"").unwrap();
        assert_eq!(
            resp.open_frame(&resp_frame, b"").unwrap_err().code(),
            "WAN_RELAY_AUTH_FAILED"
        );
    }

    #[test]
    fn low_order_x25519_key_rejected() {
        let kp = RelayKeypair::generate().unwrap();
        let low_order = [0u8; 32];
        assert_eq!(
            kp.diffie_hellman(&low_order).unwrap_err().code(),
            "WAN_RELAY_WEAK_KEY"
        );
    }

    #[test]
    fn endpoint_validation_enforces_tls_for_wan_and_allows_loopback_and_tailnet() {
        // Non-TLS WAN rejected
        assert_eq!(
            RemoteHostEndpoint::parse_and_validate("http://relay.example.com:8443", true)
                .unwrap_err()
                .code(),
            "WAN_RELAY_TLS_REQUIRED"
        );
        assert_eq!(
            RemoteHostEndpoint::parse_and_validate("ws://203.0.113.10:9000", true)
                .unwrap_err()
                .code(),
            "WAN_RELAY_TLS_REQUIRED"
        );

        // TLS WAN accepted
        let wan =
            RemoteHostEndpoint::parse_and_validate("wss://relay.example.com/v1", false).unwrap();
        assert!(wan.is_tls && !wan.is_loopback && !wan.is_tailnet && wan.e2ee_required);

        // Loopback http allowed
        let lo = RemoteHostEndpoint::parse_and_validate("http://127.0.0.1:8787", false).unwrap();
        assert!(lo.is_loopback && !lo.e2ee_required);

        // Tailnet CGNAT & *.ts.net allowed when allow_tailnet_plaintext=true, rejected when false
        let ts = RemoteHostEndpoint::parse_and_validate("http://100.100.10.5:8787", true).unwrap();
        assert!(ts.is_tailnet && ts.e2ee_required);
        let ts_dns =
            RemoteHostEndpoint::parse_and_validate("ws://workstation.tail1234.ts.net:8787", true)
                .unwrap();
        assert!(ts_dns.is_tailnet);
        assert_eq!(
            RemoteHostEndpoint::parse_and_validate("http://100.100.10.5:8787", false)
                .unwrap_err()
                .code(),
            "WAN_RELAY_TLS_REQUIRED"
        );

        // TailnetPeerConfig validates both endpoint and relay_url + pubkey
        let peer_kp = RelayKeypair::generate().unwrap();
        let cfg = TailnetPeerConfig {
            peer_name: "lab-rig-1".into(),
            endpoint: "http://lab-rig-1.tailnet.ts.net:8787".into(),
            peer_public_key_b64: peer_kp.public_base64(),
            allow_tailnet_plaintext: true,
            relay_url: Some("wss://relay.example.com/ws".into()),
        };
        let (ep, pk) = cfg.validate().unwrap();
        assert!(ep.is_tailnet);
        assert_eq!(pk, peer_kp.public_bytes());

        // Insecure relay_url inside TailnetPeerConfig fails closed
        let mut bad_cfg = cfg;
        bad_cfg.relay_url = Some("ws://relay.example.com/ws".into());
        assert_eq!(
            bad_cfg.validate().unwrap_err().code(),
            "WAN_RELAY_TLS_REQUIRED"
        );
    }
}
