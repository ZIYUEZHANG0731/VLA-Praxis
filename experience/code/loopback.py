"""Use the existing loopback interface for local Ray jobs."""

import socket


def ray_loopback_only():
    # Ray's default localhost mapper consults the real host's hostname even
    # after we removed access to every network device except private lo.
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("Refusing a Ray override outside a loopback-only namespace")
    from ray._private import services

    services.node_ip_address_from_perspective = lambda address=None: "127.0.0.1"
