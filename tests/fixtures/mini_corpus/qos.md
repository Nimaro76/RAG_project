# Quality of Service settings

ROS 2 offers a rich variety of quality of service policies that let you tune
communication between nodes. Setting the right policy matters more on a lossy
wireless link than on a wired network.

## Durability

Transient local durability means the publisher keeps samples so that
late-joining subscriptions still receive them. Volatile durability makes no
attempt to persist samples, so a subscription only receives messages published
after it joined.

## Reliability

Best effort delivery attempts to deliver samples but may lose them if the
network is not robust. Reliable delivery retries until the sample arrives,
which may block the publisher.

## History

Keep last stores only the most recent N samples, configured by the queue depth.
Keep all stores every sample, subject to the resource limits of the underlying
middleware.
