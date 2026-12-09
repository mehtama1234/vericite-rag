# OpenTelemetry Observability Specification

## Core Telemetry Signals

OpenTelemetry (OTel) is a vendor-neutral observability framework standardizing the collection and export of three primary telemetry signals:

- **Traces**: Represent the end-to-end execution path of a distributed request as a directed acyclic graph of **spans**. Each span records a `trace_id`, `span_id`, `parent_span_id`, start/end timestamps, attributes, events, and status code.
- **Metrics**: Quantitative numerical measurements aggregated over time intervals. Standard instrument types include **Counter** (monotonically increasing), **UpDownCounter** (bidirectional), **Histogram** (value distributions such as request latency buckets), and **Gauge** (point-in-time readings like memory utilization).
- **Logs**: Structured timestamped event records that can carry `trace_id` and `span_id` correlation fields so engineers can jump directly from an error log line to the exact distributed trace.

## W3C Trace Context Propagation

To correlate spans across microservice boundaries, OpenTelemetry uses the **W3C Trace Context** HTTP header standard by default. The primary header is `traceparent`, formatted as:

`version-trace-id-parent-id-trace-flags` (for example, `00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01`).

Here `00` is the version, the 32-hex-character segment is the 128-bit `trace-id`, the 16-hex-character segment is the 64-bit `parent-id`, and `01` indicates the sampled flag is enabled. An optional `tracestate` header carries vendor-specific key-value routing metadata.

## OTLP and Sampling Strategies

Telemetry is exported using the **OpenTelemetry Protocol (OTLP)** over gRPC (default port `4317`) or HTTP/protobuf (default port `4318`) to an OpenTelemetry Collector.

Because exporting 100% of traces at high traffic volume is cost-prohibitive, teams combine two sampling strategies:

- **Head-based sampling**: Makes the keep/drop decision at the root span when a request begins (e.g., 1% probabilistic sampling). It has low overhead but cannot selectively retain rare error traces that fail downstream.
- **Tail-based sampling**: Buffers complete traces in the Collector until all spans arrive, then applies policy rules—such as keeping 100% of traces with HTTP 5xx errors or latency exceeding p99 thresholds while downsampling healthy requests.
