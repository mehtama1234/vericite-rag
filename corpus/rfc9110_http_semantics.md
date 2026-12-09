# RFC 9110: HTTP Semantics Reference

## Request Methods: Safe and Idempotent Properties

RFC 9110 standardizes core HTTP semantics across HTTP/1.1, HTTP/2, and HTTP/3. Two foundational method properties govern retries, caching, and proxy behavior:

- **Safe methods** (`GET`, `HEAD`, `OPTIONS`, `TRACE`) are defined as read-only: the client does not request, and does not expect, any state change on the origin server as a result of applying a safe method.
- **Idempotent methods** (`GET`, `HEAD`, `OPTIONS`, `TRACE`, `PUT`, `DELETE`) guarantee that multiple identical requests have the same intended effect on server state as a single request. Note that `POST` is neither safe nor idempotent, whereas `PUT` and `DELETE` are idempotent but not safe. Because `PUT` is idempotent, automated clients may safely retry a `PUT` request after a network timeout if the response was lost.

## Status Code Classes

HTTP status codes are three-digit integers grouped into five classes:

- **1xx (Informational)**: The request was received and processing continues (e.g., `100 Continue`, `101 Switching Protocols`).
- **2xx (Successful)**: The request was successfully received, understood, and accepted (e.g., `200 OK`, `201 Created`, `204 No Content`).
- **3xx (Redirection)**: Further action is required to complete the request (e.g., `301 Moved Permanently`, `304 Not Modified`, `307 Temporary Redirect`).
- **4xx (Client Error)**: The request contains invalid syntax or cannot be fulfilled due to client state (e.g., `400 Bad Request`, `401 Unauthorized`, `403 Forbidden`, `404 Not Found`, `409 Conflict`, `429 Too Many Requests`).
- **5xx (Server Error)**: The server failed to fulfill an apparently valid request (e.g., `500 Internal Server Error`, `502 Bad Gateway`, `503 Service Unavailable`, `504 Gateway Timeout`).

## Conditional Requests and Validators

RFC 9110 defines strong and weak validators to support efficient caching and optimistic concurrency control.

An `ETag` (entity tag) is an opaque identifier assigned by the server to a specific representation of a resource. Strong ETags (e.g., `"a1b2c3"`) indicate byte-for-byte equivalence, whereas weak ETags (prefixed with `W/`, e.g., `W/"v2"`) indicate semantic equivalence without guaranteeing identical bytes.

Clients perform conditional `GET` requests using `If-None-Match` with a cached `ETag`. If the representation has not changed, the origin server responds with `304 Not Modified` and an empty body, saving bandwidth. For safe updates without lost-update races, clients send `If-Match` on `PUT` or `PATCH` requests; if the current ETag no longer matches, the server rejects the write with `412 Precondition Failed`.

## Rate Limiting and Retry Semantics

When a client exceeds a rate quota, servers return `429 Too Many Requests` (defined in RFC 6585 and referenced alongside RFC 9110) and optionally include a `Retry-After` header specifying either a delay in integer seconds or an HTTP-date timestamp. Similarly, `503 Service Unavailable` may carry `Retry-After` to signal temporary overload or maintenance. Well-behaved clients respect `Retry-After` and apply exponential backoff with jitter rather than hammering overloaded origins.
