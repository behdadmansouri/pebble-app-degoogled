package com.anopticlabs.gravel.network

import java.net.NetworkInterface
import java.util.Enumeration

/**
 * The first non-loopback IPv4 and IPv6 address of [interfaces], IPv6 without its scope. Both are
 * null for a null list, which is what Android returns where the UDP filter is installed.
 */
internal fun firstLanAddresses(interfaces: Enumeration<NetworkInterface>?): Pair<String?, String?> {
    val addresses = interfaces?.asSequence().orEmpty()
        .flatMap { it.inetAddresses.asSequence() }
        .filter { !it.isLoopbackAddress }
        .toList()
    return Pair(
        addresses.firstOrNull { it.address.size == 4 }?.hostAddress,
        addresses.firstOrNull { it.address.size == 16 }?.hostAddress?.substringBefore("%"),
    )
}
