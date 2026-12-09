# Kubernetes Pod Scheduling, Probes, and Lifecycle

## kube-scheduler Filtering and Scoring

When a Pod is created without a `nodeName`, `kube-scheduler` assigns it to a worker node in a two-phase scheduling cycle:

1. **Filtering (Predicates)**: Eliminates nodes that cannot run the Pod—checking insufficient CPU/memory requests, node selectors, affinity/anti-affinity rules, taints and tolerations, and persistent volume topology constraints.
2. **Scoring (Priorities)**: Ranks the remaining feasible nodes using weighted scoring plugins (such as `LeastAllocated`, `ImageLocality`, and `PodTopologySpread`) and binds the Pod to the highest-scoring node.

## Resource Requests, Limits, and QoS Classes

Container CPU and memory specifications control both scheduling and runtime enforcement:

- **Requests** reserve capacity during scheduling.
- **CPU limits** are enforced via Linux CFS (Completely Fair Scheduler) quotas: exceeding a CPU limit causes **CPU throttling**, increasing tail latency without terminating the container.
- **Memory limits** are incompressible: exceeding a container's memory limit triggers the Linux kernel **OOMKiller**, terminating the process with exit code `137` (`OOMKilled`).

Kubernetes assigns Quality of Service (QoS) classes—`Guaranteed` (requests equal limits for all containers), `Burstable`, or `BestEffort`—which determine eviction order under node memory pressure.

## Startup, Readiness, and Liveness Probes

Kubelet monitors container health through three distinct probe types:

- **Startup probe**: Runs first during slow container initialization; disables liveness and readiness checks until it succeeds, preventing premature restarts of slow-booting services.
- **Readiness probe**: Controls whether the Pod's IP is included in Kubernetes Service endpoints. A failing readiness probe removes the Pod from load-balancer rotation without restarting the container.
- **Liveness probe**: Detects deadlocked or wedge states; when consecutive liveness checks fail past `failureThreshold`, kubelet restarts the container according to `restartPolicy`.

## Graceful Termination and PodDisruptionBudgets

When a Pod is deleted, Kubernetes removes it from Service endpoints asynchronously and sends `SIGTERM` to PID 1 (after executing any configured `preStop` lifecycle hook). If the process does not exit within `terminationGracePeriodSeconds` (default 30 seconds), kubelet sends `SIGKILL`. During voluntary disruptions such as node drains or rolling upgrades, a **PodDisruptionBudget (PDB)** specifies `minAvailable` or `maxUnavailable` replicas to protect service availability.
