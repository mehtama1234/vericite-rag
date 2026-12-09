# OAuth 2.0 and PKCE (RFC 6749 and RFC 7636)

## Authorization Code Flow

OAuth 2.0 (RFC 6749) delegates limited access to protected resources without exposing user credentials to third-party applications. In the Authorization Code grant flow, the client redirects the user-agent to the authorization server, the user authenticates and consents, and the authorization server returns a short-lived single-use `code` via redirect URI. The client then exchanges that authorization code at the token endpoint for an access token and optional refresh token.

## Proof Key for Code Exchange (PKCE, RFC 7636)

Public clients—such as native mobile applications and single-page browser apps (SPAs)—cannot safely store a static `client_secret`. Without additional protection, a malicious app on the same device can intercept the authorization `code` from the custom URI redirect and redeem it for tokens.

PKCE (RFC 7636) mitigates authorization code interception using a dynamic per-request cryptographic proof:

1. The client generates a high-entropy random string called the **`code_verifier`** (43 to 128 characters from `[A-Z] / [a-z] / [0-9] / "-" / "." / "_" / "~"`).
2. The client derives a **`code_challenge`** using the `S256` method: `BASE64URL-ENCODE(SHA256(ASCII(code_verifier)))` and sends `code_challenge` plus `code_challenge_method=S256` in the authorization request.
3. When exchanging the authorization `code` at the token endpoint, the client sends the original `code_verifier`.
4. The authorization server hashes the received `code_verifier` with SHA-256 and verifies it matches the previously stored `code_challenge` before issuing tokens.

RFC 7636 defines a `plain` method only for constrained environments; production OAuth 2.1 profiles mandate `S256` exclusively and deprecate the Implicit grant (`response_type=token`) and Resource Owner Password Credentials grant.

## Token Lifetimes and Refresh Token Rotation

Access tokens should be short-lived (typically 5 to 15 minutes) to minimize blast radius if leaked. Refresh tokens enable long-lived sessions, and for public clients, authorization servers should implement **refresh token rotation** with reuse detection: every refresh issues a new refresh token and invalidates the old one; if a previously rotated token is replayed, the server revokes the entire token family immediately.
