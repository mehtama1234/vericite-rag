# TLS 1.3 (RFC 8446) Handshake and Security Architecture

## 1-RTT Handshake and Latency Reduction

TLS 1.3 (RFC 8446, published August 2018) redesigned the Transport Layer Security handshake to cut latency and eliminate legacy cryptographic downgrade surfaces. While TLS 1.2 required two full round trips (2-RTT) before application data could be sent, TLS 1.3 completes a full handshake in **1-RTT**:

1. The client sends a `ClientHello` containing supported cipher suites, key-share parameters (`key_share` extension for ephemeral Diffie-Hellman), and supported groups in its very first flight.
2. The server responds in a single flight with `ServerHello`, its `key_share`, `EncryptedExtensions`, `Certificate`, `CertificateVerify`, and `Finished`. Everything after `ServerHello` is already encrypted under handshake traffic keys, protecting server certificates from passive eavesdroppers.
3. The client verifies the certificate chain and `Finished` MAC, sends its own `Finished` message, and can immediately begin transmitting encrypted HTTP application data.

## 0-RTT Early Data and Replay Risk

For repeat connections using a pre-shared key (PSK) established in a prior session, TLS 1.3 supports **0-RTT early data**, allowing the client to send encrypted application data in the very first flight alongside `ClientHello`. However, 0-RTT early data lacks full forward secrecy and is **vulnerable to replay attacks** by a network attacker who captures and resends the initial packet. Consequently, RFC 8446 mandates that servers only accept 0-RTT early data for strictly idempotent, side-effect-free requests (such as safe HTTP `GET` queries without state mutation) and implement anti-replay defenses.

## Mandatory Forward Secrecy and Removed Legacy Algorithms

TLS 1.3 enforces **Perfect Forward Secrecy (PFS)** on all full handshakes by removing static RSA key transport and static Diffie-Hellman key exchange. Every handshake uses ephemeral key agreement (ECDHE or finite-field DHE), ensuring that compromise of a server's long-term private key cannot decrypt previously recorded traffic.

TLS 1.3 also removes insecure legacy primitives—including RC4, 3DES, CBC-mode block ciphers (eliminating Lucky13 and BEAST padding oracle classes), MD5, SHA-1, static RSA, and TLS-level compression (eliminating CRIME)—allowing only **AEAD** (Authenticated Encryption with Associated Data) cipher suites such as `TLS_AES_128_GCM_SHA256`, `TLS_AES_256_GCM_SHA384`, and `TLS_CHACHA20_POLY1305_SHA256`.
